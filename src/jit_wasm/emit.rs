//! WebAssembly bytecode emitter for PowerPC basic blocks and hot regions.
//!
//! Compiles a [`crate::jit_region::RegionSpec`] (shared with the Cranelift JIT)
//! into a standalone WebAssembly module exporting `run(state: i32, ctx: i32) -> i32`.
//!
//! Referenced GPRs, SPRs (`cr`, `lr`, `ctr`, `xer`), and `time_base` are kept
//! in WebAssembly locals across the entire region loop and flushed back to
//! [`WasmCpuState`] only around fallback `step` calls and on region exit.

use wasm_encoder::{
    BlockType, CodeSection, EntityType, ExportKind, ExportSection, Function, FunctionSection,
    ImportSection, InstructionSink, MemArg, MemoryType, Module, TypeSection, ValType,
};

use super::abi::{
    WASM_DIRECT_ENTRIES, WASM_DIRECT_PAGE_SHIFT, WASM_FAULT_BIT, WASM_STOPPED, WasmCpuState,
    WasmDirectTlb, WasmExecCtx,
};
use super::fp_emit::{
    FpHelperIndices, FpHelpersNeeded, G_FP_OK, G_FPSCR, build_fp_globals, emit_fp_helper_functions,
    plan_fp_helpers,
};
use crate::jit_region::RegionSpec;
use crate::{PPC_MSR_FP_AVAILABLE_MASK, PpcCpu, PpcInstr, decode};

// PowerPC branch-option bits (BO).
const BO_IGNORE_CTR: u8 = 0x04;
const BO_CTR_ZERO: u8 = 0x02;
const BO_IGNORE_CONDITION: u8 = 0x10;
const BO_CONDITION_TRUE: u8 = 0x08;

const CA_MASK: u32 = 1 << 29;

// Imported host helper function indices in `"env"`.
const FN_LBZ: u32 = 0;
const FN_LHZ: u32 = 1;
const FN_LHA: u32 = 2;
const FN_LWZ: u32 = 3;
const FN_STB: u32 = 4;
const FN_STH: u32 = 5;
const FN_STW: u32 = 6;
const FN_STEP: u32 = 7;
const FN_CODE_CHANGED: u32 = 8;
const FN_RUN: u32 = 9;

// Fixed locals of exported `run(state: i32, ctx: i32) -> i32`.
const L_STATE: u32 = 0;
const L_CTX: u32 = 1;
const L_DONE: u32 = 2;
const L_RET: u32 = 3;
const L_NEXT_PC: u32 = 4;
const L_BLOCK_ID: u32 = 5;
const L_TLB_PTR: u32 = 6;
const L_TMP0: u32 = 7;
const L_TMP1: u32 = 8;
const L_TMP2: u32 = 9;
const L_TMP3: u32 = 10;
const L_BUDGET: u32 = 11; // i64
const L_TIME_BASE: u32 = 12; // i64
const L_TMP64: u32 = 13; // i64
const FIRST_REG_LOCAL: u32 = 14;

#[derive(Clone, Copy)]
enum LoadKind {
    Byte,
    Half,
    HalfAlgebraic,
    Word,
}

impl LoadKind {
    fn size(self) -> u32 {
        match self {
            LoadKind::Byte => 1,
            LoadKind::Half | LoadKind::HalfAlgebraic => 2,
            LoadKind::Word => 4,
        }
    }

    fn helper(self) -> u32 {
        match self {
            LoadKind::Byte => FN_LBZ,
            LoadKind::Half => FN_LHZ,
            LoadKind::HalfAlgebraic => FN_LHA,
            LoadKind::Word => FN_LWZ,
        }
    }
}

#[derive(Clone, Copy)]
enum StoreKind {
    Byte,
    Half,
    Word,
}

impl StoreKind {
    fn size(self) -> u32 {
        match self {
            StoreKind::Byte => 1,
            StoreKind::Half => 2,
            StoreKind::Word => 4,
        }
    }

    fn helper(self) -> u32 {
        match self {
            StoreKind::Byte => FN_STB,
            StoreKind::Half => FN_STH,
            StoreKind::Word => FN_STW,
        }
    }
}

#[derive(Clone, Copy)]
enum Special {
    Cr = 0,
    Lr = 1,
    Ctr = 2,
    Xer = 3,
}

impl Special {
    const ALL: [Special; 4] = [Special::Cr, Special::Lr, Special::Ctr, Special::Xer];

    fn offset(self) -> u64 {
        match self {
            Special::Cr => WasmCpuState::OFF_CR,
            Special::Lr => WasmCpuState::OFF_LR,
            Special::Ctr => WasmCpuState::OFF_CTR,
            Special::Xer => WasmCpuState::OFF_XER,
        }
    }

    fn mask(self) -> u8 {
        1u8 << (self as u8)
    }

    fn from_spr(spr: u16) -> Option<Self> {
        match spr {
            1 => Some(Special::Xer),
            8 => Some(Special::Lr),
            9 => Some(Special::Ctr),
            _ => None,
        }
    }
}

#[derive(Default)]
struct RegUsage {
    read_gpr: u32,
    write_gpr: u32,
    read_sp: u8,
    write_sp: u8,
    read_fpr: u32,
    write_fpr: u32,
    uses_fp: bool,
    read_fpscr: bool,
    write_fpscr: bool,
    fp_helpers: FpHelpersNeeded,
}

impl RegUsage {
    fn r_gpr(&mut self, r: u8) {
        self.read_gpr |= 1u32 << r;
    }

    fn w_gpr(&mut self, r: u8) {
        self.write_gpr |= 1u32 << r;
    }

    fn r_gpr_nz(&mut self, r: u8) {
        if r != 0 {
            self.r_gpr(r);
        }
    }

    fn r_fpr(&mut self, fr: u8) {
        self.read_fpr |= 1u32 << fr;
        self.uses_fp = true;
    }

    fn w_fpr(&mut self, fr: u8) {
        self.write_fpr |= 1u32 << fr;
        self.uses_fp = true;
    }

    fn record_cr1(&mut self, rc: bool) {
        if rc {
            self.read_fpscr = true;
            self.r_sp(Special::Cr);
            self.w_sp(Special::Cr);
        }
    }

    fn touch_fpscr(&mut self, rc: bool) {
        self.uses_fp = true;
        self.read_fpscr = true;
        self.write_fpscr = true;
        self.record_cr1(rc);
    }

    fn r_sp(&mut self, s: Special) {
        self.read_sp |= s.mask();
    }

    fn w_sp(&mut self, s: Special) {
        self.write_sp |= s.mask();
    }

    fn record_cr0(&mut self, rc: bool) {
        if rc {
            self.r_sp(Special::Cr);
            self.r_sp(Special::Xer);
            self.w_sp(Special::Cr);
        }
    }

    fn record_ca(&mut self) {
        self.r_sp(Special::Xer);
        self.w_sp(Special::Xer);
    }

    fn record_branch(&mut self, bo: u8, lk: bool) {
        if bo & BO_IGNORE_CTR == 0 {
            self.r_sp(Special::Ctr);
            self.w_sp(Special::Ctr);
        }
        if bo & BO_IGNORE_CONDITION == 0 {
            self.r_sp(Special::Cr);
        }
        if lk {
            self.w_sp(Special::Lr);
        }
    }

    fn scan_instr(&mut self, word: u32) {
        let Ok(instr) = decode(word) else {
            return;
        };
        match instr {
            PpcInstr::Addi { rt, ra, .. } | PpcInstr::Addis { rt, ra, .. } => {
                self.r_gpr_nz(ra);
                self.w_gpr(rt);
            }
            PpcInstr::Ori { ra, rs, .. }
            | PpcInstr::Oris { ra, rs, .. }
            | PpcInstr::Xori { ra, rs, .. }
            | PpcInstr::Xoris { ra, rs, .. } => {
                self.r_gpr(rs);
                self.w_gpr(ra);
            }
            PpcInstr::AndiDot { ra, rs, .. } | PpcInstr::AndisDot { ra, rs, .. } => {
                self.r_gpr(rs);
                self.w_gpr(ra);
                self.record_cr0(true);
            }
            PpcInstr::Mulli { rt, ra, .. } => {
                self.r_gpr(ra);
                self.w_gpr(rt);
            }
            PpcInstr::Addic { rt, ra, .. } => {
                self.r_gpr(ra);
                self.w_gpr(rt);
                self.record_ca();
            }
            PpcInstr::AddicDot { rt, ra, .. } => {
                self.r_gpr(ra);
                self.w_gpr(rt);
                self.record_ca();
                self.record_cr0(true);
            }
            PpcInstr::Subfic { rt, ra, .. } => {
                self.r_gpr(ra);
                self.w_gpr(rt);
                self.record_ca();
            }
            PpcInstr::Add {
                rt,
                ra,
                rb,
                oe: false,
                rc,
            }
            | PpcInstr::Subf {
                rt,
                ra,
                rb,
                oe: false,
                rc,
            }
            | PpcInstr::Mullw {
                rt,
                ra,
                rb,
                oe: false,
                rc,
            }
            | PpcInstr::Mulhw { rt, ra, rb, rc }
            | PpcInstr::Mulhwu { rt, ra, rb, rc }
            | PpcInstr::Divw {
                rt,
                ra,
                rb,
                oe: false,
                rc,
            }
            | PpcInstr::Divwu {
                rt,
                ra,
                rb,
                oe: false,
                rc,
            } => {
                self.r_gpr(ra);
                self.r_gpr(rb);
                self.w_gpr(rt);
                self.record_cr0(rc);
            }
            PpcInstr::Addc {
                rt,
                ra,
                rb,
                oe: false,
                rc,
            }
            | PpcInstr::Adde {
                rt,
                ra,
                rb,
                oe: false,
                rc,
            }
            | PpcInstr::Subfc {
                rt,
                ra,
                rb,
                oe: false,
                rc,
            }
            | PpcInstr::Subfe {
                rt,
                ra,
                rb,
                oe: false,
                rc,
            } => {
                self.r_gpr(ra);
                self.r_gpr(rb);
                self.w_gpr(rt);
                self.record_ca();
                self.record_cr0(rc);
            }
            PpcInstr::Addze {
                rt,
                ra,
                oe: false,
                rc,
            }
            | PpcInstr::Addme {
                rt,
                ra,
                oe: false,
                rc,
            } => {
                self.r_gpr(ra);
                self.w_gpr(rt);
                self.record_ca();
                self.record_cr0(rc);
            }
            PpcInstr::Neg {
                rt,
                ra,
                oe: false,
                rc,
            } => {
                self.r_gpr(ra);
                self.w_gpr(rt);
                self.record_cr0(rc);
            }
            PpcInstr::And { ra, rs, rb, rc }
            | PpcInstr::Or { ra, rs, rb, rc }
            | PpcInstr::Xor { ra, rs, rb, rc }
            | PpcInstr::Nor { ra, rs, rb, rc }
            | PpcInstr::Nand { ra, rs, rb, rc }
            | PpcInstr::Andc { ra, rs, rb, rc }
            | PpcInstr::Orc { ra, rs, rb, rc }
            | PpcInstr::Eqv { ra, rs, rb, rc }
            | PpcInstr::Slw { ra, rs, rb, rc }
            | PpcInstr::Srw { ra, rs, rb, rc }
            | PpcInstr::Rlwnm { ra, rs, rb, rc, .. } => {
                self.r_gpr(rs);
                self.r_gpr(rb);
                self.w_gpr(ra);
                self.record_cr0(rc);
            }
            PpcInstr::Sraw { ra, rs, rb, rc } => {
                self.r_gpr(rs);
                self.r_gpr(rb);
                self.w_gpr(ra);
                self.record_ca();
                self.record_cr0(rc);
            }
            PpcInstr::Srawi { ra, rs, rc, .. } => {
                self.r_gpr(rs);
                self.w_gpr(ra);
                self.record_ca();
                self.record_cr0(rc);
            }
            PpcInstr::Rlwinm { ra, rs, rc, .. }
            | PpcInstr::Extsb { ra, rs, rc }
            | PpcInstr::Extsh { ra, rs, rc }
            | PpcInstr::Cntlzw { ra, rs, rc } => {
                self.r_gpr(rs);
                self.w_gpr(ra);
                self.record_cr0(rc);
            }
            PpcInstr::Rlwimi { ra, rs, rc, .. } => {
                self.r_gpr(rs);
                self.r_gpr(ra);
                self.w_gpr(ra);
                self.record_cr0(rc);
            }
            PpcInstr::Cmp {
                l: false, ra, rb, ..
            }
            | PpcInstr::Cmpl {
                l: false, ra, rb, ..
            } => {
                self.r_gpr(ra);
                self.r_gpr(rb);
                self.r_sp(Special::Cr);
                self.r_sp(Special::Xer);
                self.w_sp(Special::Cr);
            }
            PpcInstr::Cmpi { l: false, ra, .. } | PpcInstr::Cmpli { l: false, ra, .. } => {
                self.r_gpr(ra);
                self.r_sp(Special::Cr);
                self.r_sp(Special::Xer);
                self.w_sp(Special::Cr);
            }
            PpcInstr::Mfcr { rt } => {
                self.r_sp(Special::Cr);
                self.w_gpr(rt);
            }
            PpcInstr::Mtcrf { rs, .. } => {
                self.r_gpr(rs);
                self.r_sp(Special::Cr);
                self.w_sp(Special::Cr);
            }
            PpcInstr::Mcrf { .. }
            | PpcInstr::Crand { .. }
            | PpcInstr::Cror { .. }
            | PpcInstr::Crxor { .. }
            | PpcInstr::Crnand { .. }
            | PpcInstr::Crnor { .. }
            | PpcInstr::Creqv { .. }
            | PpcInstr::Crandc { .. }
            | PpcInstr::Crorc { .. } => {
                self.r_sp(Special::Cr);
                self.w_sp(Special::Cr);
            }
            PpcInstr::Mfspr { rt, spr } => {
                if let Some(sp) = Special::from_spr(spr) {
                    self.r_sp(sp);
                    self.w_gpr(rt);
                }
            }
            PpcInstr::Mtspr { spr, rs } => {
                if let Some(sp) = Special::from_spr(spr) {
                    self.r_gpr(rs);
                    self.w_sp(sp);
                }
            }
            PpcInstr::B { lk, .. } => {
                if lk {
                    self.w_sp(Special::Lr);
                }
            }
            PpcInstr::Bc { bo, lk, .. } => {
                self.record_branch(bo, lk);
            }
            PpcInstr::Bclr { bo, lk, .. } => {
                self.record_branch(bo, lk);
                self.r_sp(Special::Lr);
            }
            PpcInstr::Bcctr { bo, lk, .. } if bo & BO_IGNORE_CTR != 0 => {
                self.record_branch(bo, lk);
                self.r_sp(Special::Ctr);
            }
            PpcInstr::Lbz { rt, ra, .. }
            | PpcInstr::Lhz { rt, ra, .. }
            | PpcInstr::Lha { rt, ra, .. }
            | PpcInstr::Lwz { rt, ra, .. } => {
                self.r_gpr_nz(ra);
                self.w_gpr(rt);
            }
            PpcInstr::Lbzx { rt, ra, rb }
            | PpcInstr::Lhzx { rt, ra, rb }
            | PpcInstr::Lhax { rt, ra, rb }
            | PpcInstr::Lwzx { rt, ra, rb } => {
                self.r_gpr_nz(ra);
                self.r_gpr(rb);
                self.w_gpr(rt);
            }
            PpcInstr::Lbzu { rt, ra, .. }
            | PpcInstr::Lhzu { rt, ra, .. }
            | PpcInstr::Lhau { rt, ra, .. }
            | PpcInstr::Lwzu { rt, ra, .. }
                if ra != 0 && ra != rt =>
            {
                self.r_gpr(ra);
                self.w_gpr(rt);
                self.w_gpr(ra);
            }
            PpcInstr::Lbzux { rt, ra, rb }
            | PpcInstr::Lhzux { rt, ra, rb }
            | PpcInstr::Lhaux { rt, ra, rb }
            | PpcInstr::Lwzux { rt, ra, rb }
                if ra != 0 && ra != rt =>
            {
                self.r_gpr(ra);
                self.r_gpr(rb);
                self.w_gpr(rt);
                self.w_gpr(ra);
            }
            PpcInstr::Stb { rs, ra, .. }
            | PpcInstr::Sth { rs, ra, .. }
            | PpcInstr::Stw { rs, ra, .. } => {
                self.r_gpr_nz(ra);
                self.r_gpr(rs);
            }
            PpcInstr::Stbx { rs, ra, rb }
            | PpcInstr::Sthx { rs, ra, rb }
            | PpcInstr::Stwx { rs, ra, rb } => {
                self.r_gpr_nz(ra);
                self.r_gpr(rb);
                self.r_gpr(rs);
            }
            PpcInstr::Stbu { rs, ra, .. }
            | PpcInstr::Sthu { rs, ra, .. }
            | PpcInstr::Stwu { rs, ra, .. }
                if ra != 0 =>
            {
                self.r_gpr(ra);
                self.r_gpr(rs);
                self.w_gpr(ra);
            }
            PpcInstr::Stbux { rs, ra, rb }
            | PpcInstr::Sthux { rs, ra, rb }
            | PpcInstr::Stwux { rs, ra, rb }
                if ra != 0 =>
            {
                self.r_gpr(ra);
                self.r_gpr(rb);
                self.r_gpr(rs);
                self.w_gpr(ra);
            }
            PpcInstr::Lmw { rt, ra, .. } if ra < rt => {
                self.r_gpr_nz(ra);
                for r in rt..=31 {
                    self.w_gpr(r);
                }
            }
            PpcInstr::Stmw { rs, ra, .. } => {
                self.r_gpr_nz(ra);
                for r in rs..=31 {
                    self.r_gpr(r);
                }
            }
            PpcInstr::Lfs { frt, ra, .. } | PpcInstr::Lfd { frt, ra, .. } => {
                self.r_gpr_nz(ra);
                self.w_fpr(frt);
            }
            PpcInstr::Lfsx { frt, ra, rb } | PpcInstr::Lfdx { frt, ra, rb } => {
                self.r_gpr_nz(ra);
                self.r_gpr(rb);
                self.w_fpr(frt);
            }
            PpcInstr::Lfsu { frt, ra, .. } | PpcInstr::Lfdu { frt, ra, .. } if ra != 0 => {
                self.r_gpr(ra);
                self.w_gpr(ra);
                self.w_fpr(frt);
            }
            PpcInstr::Lfsux { frt, ra, rb } | PpcInstr::Lfdux { frt, ra, rb } if ra != 0 => {
                self.r_gpr(ra);
                self.r_gpr(rb);
                self.w_gpr(ra);
                self.w_fpr(frt);
            }
            PpcInstr::Stfs { frs, ra, .. } | PpcInstr::Stfd { frs, ra, .. } => {
                self.r_gpr_nz(ra);
                self.r_fpr(frs);
            }
            PpcInstr::Stfsx { frs, ra, rb } | PpcInstr::Stfdx { frs, ra, rb } => {
                self.r_gpr_nz(ra);
                self.r_gpr(rb);
                self.r_fpr(frs);
            }
            PpcInstr::Stfsu { frs, ra, .. } | PpcInstr::Stfdu { frs, ra, .. } if ra != 0 => {
                self.r_gpr(ra);
                self.w_gpr(ra);
                self.r_fpr(frs);
            }
            PpcInstr::Stfsux { frs, ra, rb } | PpcInstr::Stfdux { frs, ra, rb } if ra != 0 => {
                self.r_gpr(ra);
                self.r_gpr(rb);
                self.w_gpr(ra);
                self.r_fpr(frs);
            }
            PpcInstr::Fmr { frt, frb, rc }
            | PpcInstr::Fneg { frt, frb, rc }
            | PpcInstr::Fabs { frt, frb, rc }
            | PpcInstr::Fnabs { frt, frb, rc } => {
                self.r_fpr(frb);
                self.w_fpr(frt);
                self.record_cr1(rc);
            }
            PpcInstr::Fcmpu { fra, frb, .. } | PpcInstr::Fcmpo { fra, frb, .. } => {
                self.r_fpr(fra);
                self.r_fpr(frb);
                self.touch_fpscr(false);
                self.r_sp(Special::Cr);
                self.w_sp(Special::Cr);
            }
            PpcInstr::Fadds { frt, fra, frb, rc }
            | PpcInstr::Fsubs { frt, fra, frb, rc }
            | PpcInstr::Fdivs { frt, fra, frb, rc }
            | PpcInstr::Fmuls {
                frt,
                fra,
                frc: frb,
                rc,
            } => {
                self.r_fpr(fra);
                self.r_fpr(frb);
                self.w_fpr(frt);
                self.touch_fpscr(rc);
                self.fp_helpers.single_binary = true;
            }
            PpcInstr::Fmadds {
                frt,
                fra,
                frc,
                frb,
                rc,
            }
            | PpcInstr::Fmsubs {
                frt,
                fra,
                frc,
                frb,
                rc,
            }
            | PpcInstr::Fnmadds {
                frt,
                fra,
                frc,
                frb,
                rc,
            }
            | PpcInstr::Fnmsubs {
                frt,
                fra,
                frc,
                frb,
                rc,
            } => {
                self.r_fpr(fra);
                self.r_fpr(frc);
                self.r_fpr(frb);
                self.w_fpr(frt);
                self.touch_fpscr(rc);
                self.fp_helpers.single_mul_add = true;
            }
            PpcInstr::Frsp { frt, frb, rc } => {
                self.r_fpr(frb);
                self.w_fpr(frt);
                self.touch_fpscr(rc);
                self.fp_helpers.frsp = true;
            }
            PpcInstr::Fadd { frt, fra, frb, rc }
            | PpcInstr::Fsub { frt, fra, frb, rc }
            | PpcInstr::Fdiv { frt, fra, frb, rc }
            | PpcInstr::Fmul {
                frt,
                fra,
                frc: frb,
                rc,
            } => {
                self.r_fpr(fra);
                self.r_fpr(frb);
                self.w_fpr(frt);
                self.touch_fpscr(rc);
                self.fp_helpers.double_binary = true;
            }
            PpcInstr::Fctiw { frt, frb, rc } | PpcInstr::Fctiwz { frt, frb, rc } => {
                self.r_fpr(frb);
                self.w_fpr(frt);
                self.touch_fpscr(rc);
                self.fp_helpers.fctiw = true;
            }
            _ => {}
        }
    }
}

fn memarg(offset: u64, align: u32) -> MemArg {
    MemArg {
        offset,
        align,
        target: wasm_encoder::MemArgTarget::Memory(0),
        ordering: None,
    }
}

struct RegMap {
    gpr_local: [Option<u32>; 32],
    sp_local: [Option<u32>; 4],
    fpr_local: [Option<u32>; 32],
    fpscr_local: Option<u32>,
    msr_fp_local: Option<u32>,
    ftmp0_local: Option<u32>,
    write_gpr: u32,
    write_sp: u8,
    write_fpr: u32,
    write_fpscr: bool,
    total_i32_reg_locals: u32,
    total_i64_reg_locals: u32,
}

impl RegMap {
    fn from_usage(usage: &RegUsage) -> Self {
        let mut next = FIRST_REG_LOCAL;
        let mut gpr_local = [None; 32];
        let used_gpr = usage.read_gpr | usage.write_gpr;
        for (reg, slot) in gpr_local.iter_mut().enumerate() {
            if (used_gpr & (1u32 << reg)) != 0 {
                *slot = Some(next);
                next += 1;
            }
        }
        let mut sp_local = [None; 4];
        let used_sp = usage.read_sp | usage.write_sp;
        for sp in Special::ALL {
            if (used_sp & sp.mask()) != 0 {
                sp_local[sp as usize] = Some(next);
                next += 1;
            }
        }
        let fpscr_local = if usage.read_fpscr || usage.write_fpscr {
            let local = next;
            next += 1;
            Some(local)
        } else {
            None
        };
        let msr_fp_local = if usage.uses_fp {
            let local = next;
            next += 1;
            Some(local)
        } else {
            None
        };
        let total_i32_reg_locals = next - FIRST_REG_LOCAL;

        let i64_start = next;
        let mut fpr_local = [None; 32];
        let used_fpr = usage.read_fpr | usage.write_fpr;
        for (reg, slot) in fpr_local.iter_mut().enumerate() {
            if (used_fpr & (1u32 << reg)) != 0 {
                *slot = Some(next);
                next += 1;
            }
        }
        let ftmp0_local = if usage.uses_fp {
            let local = next;
            next += 1;
            Some(local)
        } else {
            None
        };
        let total_i64_reg_locals = next - i64_start;

        Self {
            gpr_local,
            sp_local,
            fpr_local,
            fpscr_local,
            msr_fp_local,
            ftmp0_local,
            write_gpr: usage.write_gpr,
            write_sp: usage.write_sp,
            write_fpr: usage.write_fpr,
            write_fpscr: usage.write_fpscr,
            total_i32_reg_locals,
            total_i64_reg_locals,
        }
    }
}

struct Emitter<'a> {
    f: InstructionSink<'a>,
    regs: &'a RegMap,
    fp_helpers: FpHelperIndices,
    emulate_data: bool,
    pending_cycles: u32,
    pc_written: bool,
    may_change_code: bool,
    /// Whether `MSR[FP]` has already been verified non-zero in the current basic block.
    fp_available: bool,
    /// Branch depth to `$exit_flush` at the current block's top level.
    exit_depth: u32,
    /// Branch depth to `$dispatch` loop at the current block's top level (`None` if no loop).
    dispatch_depth: Option<u32>,
    /// Extra nesting from currently open `if`/`block` scopes inside the block body.
    extra_depth: u32,
}

impl<'a> Emitter<'a> {
    fn load_cached_regs(&mut self) {
        for (reg, slot) in self.regs.gpr_local.iter().enumerate() {
            if let Some(local) = *slot {
                self.f
                    .local_get(L_STATE)
                    .i32_load(memarg(WasmCpuState::OFF_GPR + (reg as u64) * 4, 2))
                    .local_set(local);
            }
        }
        for sp in Special::ALL {
            if let Some(local) = self.regs.sp_local[sp as usize] {
                self.f
                    .local_get(L_STATE)
                    .i32_load(memarg(sp.offset(), 2))
                    .local_set(local);
            }
        }
        if let Some(local) = self.regs.fpscr_local {
            self.f
                .local_get(L_STATE)
                .i32_load(memarg(WasmCpuState::OFF_FPSCR, 2))
                .local_set(local);
        }
        if let Some(local) = self.regs.msr_fp_local {
            self.f
                .local_get(L_STATE)
                .i32_load(memarg(WasmCpuState::OFF_MSR, 2))
                .i32_const(PPC_MSR_FP_AVAILABLE_MASK as i32)
                .i32_and()
                .local_set(local);
        }
        for (reg, slot) in self.regs.fpr_local.iter().enumerate() {
            if let Some(local) = *slot {
                self.f
                    .local_get(L_STATE)
                    .i64_load(memarg(WasmCpuState::OFF_FPR + (reg as u64) * 8, 3))
                    .local_set(local);
            }
        }
    }

    fn store_written_regs(&mut self) {
        for (reg, slot) in self.regs.gpr_local.iter().enumerate() {
            if (self.regs.write_gpr & (1u32 << reg)) != 0 {
                let local = slot.expect("written GPR must have a local");
                self.f
                    .local_get(L_STATE)
                    .local_get(local)
                    .i32_store(memarg(WasmCpuState::OFF_GPR + (reg as u64) * 4, 2));
            }
        }
        for sp in Special::ALL {
            if (self.regs.write_sp & sp.mask()) != 0 {
                let local = self.regs.sp_local[sp as usize].expect("written SPR must have a local");
                self.f
                    .local_get(L_STATE)
                    .local_get(local)
                    .i32_store(memarg(sp.offset(), 2));
            }
        }
        if self.regs.write_fpscr {
            let local = self
                .regs
                .fpscr_local
                .expect("written FPSCR must have a local");
            self.f
                .local_get(L_STATE)
                .local_get(local)
                .i32_store(memarg(WasmCpuState::OFF_FPSCR, 2));
        }
        for (reg, slot) in self.regs.fpr_local.iter().enumerate() {
            if (self.regs.write_fpr & (1u32 << reg)) != 0 {
                let local = slot.expect("written FPR must have a local");
                self.f
                    .local_get(L_STATE)
                    .local_get(local)
                    .i64_store(memarg(WasmCpuState::OFF_FPR + (reg as u64) * 8, 3));
            }
        }
    }

    fn get_fpr(&mut self, reg: u8) {
        let local = self.regs.fpr_local[usize::from(reg)].expect("read FPR missing local");
        self.f.local_get(local);
    }

    fn set_fpr(&mut self, reg: u8) {
        debug_assert!((self.regs.write_fpr & (1u32 << reg)) != 0);
        let local = self.regs.fpr_local[usize::from(reg)].expect("write FPR missing local");
        self.f.local_set(local);
    }

    fn get_fpscr(&mut self) {
        let local = self.regs.fpscr_local.expect("FPSCR missing local");
        self.f.local_get(local);
    }

    fn set_fpscr(&mut self) {
        debug_assert!(self.regs.write_fpscr);
        let local = self.regs.fpscr_local.expect("FPSCR missing local");
        self.f.local_set(local);
    }

    fn get_msr_fp(&mut self) {
        let local = self.regs.msr_fp_local.expect("MSR_FP missing local");
        self.f.local_get(local);
    }

    fn ftmp0(&self) -> u32 {
        self.regs.ftmp0_local.expect("ftmp0 missing local")
    }

    /// Update CR1 (bits 4..=7) from FPSCR bits 0..=3 when `rc == true`.
    fn record_cr1_from_fpscr(&mut self, rc: bool) {
        if rc {
            self.get_fpscr();
            self.f.i32_const(28).i32_shr_u();
            self.set_cr_field_from_stack(1);
        }
    }

    fn get_gpr(&mut self, reg: u8) {
        let local = self.regs.gpr_local[usize::from(reg)].expect("read GPR missing local");
        self.f.local_get(local);
    }

    fn set_gpr(&mut self, reg: u8) {
        debug_assert!((self.regs.write_gpr & (1u32 << reg)) != 0);
        let local = self.regs.gpr_local[usize::from(reg)].expect("write GPR missing local");
        self.f.local_set(local);
    }

    fn tee_gpr(&mut self, reg: u8) {
        debug_assert!((self.regs.write_gpr & (1u32 << reg)) != 0);
        let local = self.regs.gpr_local[usize::from(reg)].expect("write GPR missing local");
        self.f.local_tee(local);
    }

    fn get_sp(&mut self, sp: Special) {
        let local = self.regs.sp_local[sp as usize].expect("read SPR missing local");
        self.f.local_get(local);
    }

    fn set_sp(&mut self, sp: Special) {
        debug_assert!((self.regs.write_sp & sp.mask()) != 0);
        let local = self.regs.sp_local[sp as usize].expect("write SPR missing local");
        self.f.local_set(local);
    }

    fn flush_time_base(&mut self) {
        if self.pending_cycles > 0 {
            self.f
                .local_get(L_TIME_BASE)
                .i64_const(i64::from(self.pending_cycles))
                .i64_add()
                .local_set(L_TIME_BASE);
            self.pending_cycles = 0;
        }
    }

    fn br_exit(&mut self) {
        self.f.br(self.exit_depth + self.extra_depth);
    }

    fn br_dispatch(&mut self) {
        let base = self.dispatch_depth.expect("dispatch loop required");
        self.f.br(base + self.extra_depth);
    }

    /// Emit `if (L_TMP64 >> 32) != 0` fault exit for a memory helper at `index`/`pc`.
    fn check_mem_helper_fault(&mut self, index: u32, pc: u32) {
        self.f
            .local_get(L_TMP64)
            .i64_const(i64::from(WASM_FAULT_BIT))
            .i64_shr_u()
            .i64_const(0)
            .i64_ne()
            .if_(BlockType::Empty);
        self.extra_depth += 1;
        if self.pending_cycles > 0 {
            self.f
                .local_get(L_TIME_BASE)
                .i64_const(i64::from(self.pending_cycles))
                .i64_add()
                .local_set(L_TIME_BASE);
        }
        self.f
            .i32_const(pc as i32)
            .local_set(L_NEXT_PC)
            .local_get(L_DONE)
            .i32_const(index as i32)
            .i32_add()
            .i32_const(WASM_STOPPED as i32)
            .i32_or()
            .local_set(L_RET);
        self.br_exit();
        self.extra_depth -= 1;
        self.f.end();
    }

    /// Emit `env.step(ctx, word, pc)` fallback, flushing state before and
    /// reloading state on success.
    fn emit_step_fallback(&mut self, index: u32, pc: u32, word: u32) {
        self.flush_time_base();
        self.store_written_regs();
        self.f
            .local_get(L_STATE)
            .local_get(L_TIME_BASE)
            .i64_store(memarg(WasmCpuState::OFF_TIME_BASE, 3))
            .local_get(L_STATE)
            .i32_const(pc as i32)
            .i32_store(memarg(WasmCpuState::OFF_PC, 2))
            .local_get(L_CTX)
            .i32_const(word as i32)
            .i32_const(pc as i32)
            .call(FN_STEP)
            .local_set(L_TMP64);

        // If `step` faulted, it already wrote the exact final state into
        // `WasmCpuState`; return directly without running `$exit_flush`.
        self.f
            .local_get(L_TMP64)
            .i64_const(i64::from(WASM_FAULT_BIT))
            .i64_shr_u()
            .i64_const(0)
            .i64_ne()
            .if_(BlockType::Empty)
            .local_get(L_DONE)
            .i32_const(index as i32)
            .i32_add()
            .i32_const(WASM_STOPPED as i32)
            .i32_or()
            .return_()
            .end();

        // Reload architectural state updated by `step`.
        self.load_cached_regs();
        self.f
            .local_get(L_STATE)
            .i64_load(memarg(WasmCpuState::OFF_TIME_BASE, 3))
            .local_set(L_TIME_BASE)
            .local_get(L_STATE)
            .i32_load(memarg(WasmCpuState::OFF_PC, 2))
            .local_set(L_NEXT_PC);
        self.pc_written = true;
        self.may_change_code = true;
        self.fp_available = false;
    }

    /// Emit a conditional cold `env.step(ctx, word, pc)` fallback for a
    /// non-branching inline instruction (such as an FP op, `lmw`, or `stmw`).
    ///
    /// Preserves the `L_TIME_BASE + self.pending_cycles` invariant across the
    /// fast/cold merge so the caller can still apply `self.pending_cycles += 1`
    /// unconditionally after the instruction.
    fn emit_cold_step_fallback(&mut self, index: u32, pc: u32, word: u32) {
        let pending = self.pending_cycles;
        self.store_written_regs();
        self.f.local_get(L_STATE).local_get(L_TIME_BASE);
        if pending > 0 {
            self.f.i64_const(i64::from(pending)).i64_add();
        }
        self.f
            .i64_store(memarg(WasmCpuState::OFF_TIME_BASE, 3))
            .local_get(L_STATE)
            .i32_const(pc as i32)
            .i32_store(memarg(WasmCpuState::OFF_PC, 2))
            .local_get(L_CTX)
            .i32_const(word as i32)
            .i32_const(pc as i32)
            .call(FN_STEP)
            .local_set(L_TMP64);

        // On fault, `WasmCpuState` already holds the exact pre-instruction state.
        self.f
            .local_get(L_TMP64)
            .i64_const(i64::from(WASM_FAULT_BIT))
            .i64_shr_u()
            .i64_const(0)
            .i64_ne()
            .if_(BlockType::Empty)
            .local_get(L_DONE)
            .i32_const(index as i32)
            .i32_add()
            .i32_const(WASM_STOPPED as i32)
            .i32_or()
            .return_()
            .end();

        // Reload updated state and adjust `L_TIME_BASE` by `-(pending + 1)` so
        // `L_TIME_BASE + (pending + 1)` matches `state.time_base` after merge.
        self.load_cached_regs();
        self.f
            .local_get(L_STATE)
            .i64_load(memarg(WasmCpuState::OFF_TIME_BASE, 3))
            .i64_const(i64::from(pending + 1))
            .i64_sub()
            .local_set(L_TIME_BASE);
        self.may_change_code = true;
    }

    // ---- Flags & Condition Register ----------------------------------------

    /// Push CR nibble (`LT/GT/EQ || XER.SO`) given top-of-stack `gt` (i32 0/1)
    /// and `lt` in `L_TMP1` (i32 0/1).
    fn emit_compare_nibble(&mut self) {
        // Expects: L_TMP1 = lt (0/1), L_TMP2 = gt (0/1).
        // not_lt = select(4, 2, gt); ordering = select(8, not_lt, lt);
        self.f
            .i32_const(8)
            .i32_const(4)
            .i32_const(2)
            .local_get(L_TMP2)
            .select()
            .local_get(L_TMP1)
            .select();
        self.get_sp(Special::Xer);
        self.f.i32_const(31).i32_shr_u().i32_or();
    }

    /// Store 4-bit nibble (currently on stack) into CR field `field` (0..=7).
    fn set_cr_field_from_stack(&mut self, field: u8) {
        let shift = 28 - 4 * u32::from(field);
        self.f.local_set(L_TMP3);
        self.get_sp(Special::Cr);
        self.f
            .i32_const((!(0xfu32 << shift)) as i32)
            .i32_and()
            .local_get(L_TMP3);
        if shift != 0 {
            self.f.i32_const(shift as i32).i32_shl();
        }
        self.f.i32_or();
        self.set_sp(Special::Cr);
    }

    /// Update CR0 from signed 32-bit value in `L_TMP0`.
    fn cr0_from_tmp0(&mut self) {
        self.f
            .local_get(L_TMP0)
            .i32_const(0)
            .i32_lt_s()
            .local_set(L_TMP1)
            .local_get(L_TMP0)
            .i32_const(0)
            .i32_gt_s()
            .local_set(L_TMP2);
        self.emit_compare_nibble();
        self.set_cr_field_from_stack(0);
    }

    fn record_tmp0(&mut self, rc: bool) {
        if rc {
            self.cr0_from_tmp0();
        }
    }

    /// Update XER.CA from boolean (0/1) on top of stack.
    fn set_ca_from_stack(&mut self) {
        self.f.local_set(L_TMP3);
        self.get_sp(Special::Xer);
        self.f
            .i32_const((!CA_MASK) as i32)
            .i32_and()
            .local_get(L_TMP3)
            .i32_const(29)
            .i32_shl()
            .i32_or();
        self.set_sp(Special::Xer);
    }

    /// Push `1` if `XER.CA` is set, else `0`.
    fn push_xer_ca(&mut self) {
        self.get_sp(Special::Xer);
        self.f.i32_const(29).i32_shr_u().i32_const(1).i32_and();
    }

    // ---- Effective Address & Direct-TLB Memory -----------------------------

    /// Compute D-form effective address `(ra == 0 ? 0 : gpr[ra]) + sext(d)` into `L_TMP0`.
    fn compute_d_ea(&mut self, ra: u8, d: i16) {
        if ra == 0 {
            self.f.i32_const(i32::from(d)).local_set(L_TMP0);
        } else {
            self.get_gpr(ra);
            if d != 0 {
                self.f.i32_const(i32::from(d)).i32_add();
            }
            self.f.local_set(L_TMP0);
        }
    }

    /// Compute X-form effective address `(ra == 0 ? 0 : gpr[ra]) + gpr[rb]` into `L_TMP0`.
    fn compute_x_ea(&mut self, ra: u8, rb: u8) {
        if ra == 0 {
            self.get_gpr(rb);
            self.f.local_set(L_TMP0);
        } else {
            self.get_gpr(ra);
            self.get_gpr(rb);
            self.f.i32_add().local_set(L_TMP0);
        }
    }

    /// Emit 32-bit byte swap of top-of-stack `i32` (uses `L_TMP2`).
    fn emit_bswap32(&mut self) {
        // ((x.rotl(8)) & 0x00ff_00ff) | ((x.rotr(8)) & 0xff00_ff00)
        self.f
            .local_tee(L_TMP2)
            .i32_const(8)
            .i32_rotl()
            .i32_const(0x00ff_00ff)
            .i32_and()
            .local_get(L_TMP2)
            .i32_const(8)
            .i32_rotr()
            .i32_const(0xff00_ff00u32 as i32)
            .i32_and()
            .i32_or();
    }

    /// Emit 16-bit byte swap of low 16 bits of top-of-stack `i32` (uses `L_TMP2`).
    fn emit_bswap16(&mut self) {
        self.f
            .local_tee(L_TMP2)
            .i32_const(0xff)
            .i32_and()
            .i32_const(8)
            .i32_shl()
            .local_get(L_TMP2)
            .i32_const(8)
            .i32_shr_u()
            .i32_const(0xff)
            .i32_and()
            .i32_or();
    }

    /// Push `1` iff EA in `L_TMP0` hits `WasmDirectTlb` and fits alignment/page
    /// rules; leaves `slot << 2` in `L_TMP1` when `L_TLB_PTR != 0`.
    /// Preserves `L_TMP0` (EA).
    fn emit_direct_tlb_hit_check(&mut self, size: u32, is_write: bool) {
        let tags_off = if is_write {
            WasmDirectTlb::OFF_WRITE_TAGS
        } else {
            WasmDirectTlb::OFF_TAGS
        };
        let page_mask = (1u32 << WASM_DIRECT_PAGE_SHIFT) - 1;
        let slot_mask = (WASM_DIRECT_ENTRIES - 1) as u32;

        // First check `L_TLB_PTR != 0` and alignment/page-fit so we never read
        // memory address 0 when TLB is disabled.
        self.f.local_get(L_TLB_PTR).i32_const(0).i32_ne();
        if size > 1 {
            if self.emulate_data {
                let page_bytes = 1u32 << WASM_DIRECT_PAGE_SHIFT;
                self.f
                    .local_get(L_TMP0)
                    .i32_const(page_mask as i32)
                    .i32_and()
                    .i32_const((page_bytes - size) as i32)
                    .i32_le_u()
                    .i32_and();
            } else {
                self.f
                    .local_get(L_TMP0)
                    .i32_const((size - 1) as i32)
                    .i32_and()
                    .i32_eqz()
                    .i32_and();
            }
        }
        self.f.if_(BlockType::Result(ValType::I32));
        // L_TMP2 = page = ea >> 12
        // L_TMP1 = (page & 255) << 2
        self.f
            .local_get(L_TMP0)
            .i32_const(WASM_DIRECT_PAGE_SHIFT as i32)
            .i32_shr_u()
            .local_tee(L_TMP2)
            .i32_const(slot_mask as i32)
            .i32_and()
            .i32_const(2)
            .i32_shl()
            .local_tee(L_TMP1)
            .local_get(L_TLB_PTR)
            .i32_add()
            .i32_load(memarg(tags_off, 2))
            .local_get(L_TMP2)
            .i32_const(1)
            .i32_add()
            .i32_eq()
            .else_()
            .i32_const(0)
            .end();
    }

    /// Emit direct-TLB load with helper fallback. EA is in `L_TMP0` and is
    /// preserved so update forms can write `gpr[ra] = L_TMP0` afterward.
    fn emit_load(&mut self, kind: LoadKind, index: u32, pc: u32, rt: u8) {
        let page_mask = (1u32 << WASM_DIRECT_PAGE_SHIFT) - 1;
        self.emit_direct_tlb_hit_check(kind.size(), false);
        self.f.if_(BlockType::Result(ValType::I32));
        self.extra_depth += 1;
        // Fast path: linear_addr = tlb.bases[slot] + (ea & 0xfff)
        self.f
            .local_get(L_TLB_PTR)
            .local_get(L_TMP1)
            .i32_add()
            .i32_load(memarg(WasmDirectTlb::OFF_BASES, 2))
            .local_get(L_TMP0)
            .i32_const(page_mask as i32)
            .i32_and()
            .i32_add();
        match kind {
            LoadKind::Byte => {
                self.f.i32_load8_u(memarg(0, 0));
            }
            LoadKind::Half => {
                self.f.i32_load16_u(memarg(0, 0));
                self.emit_bswap16();
            }
            LoadKind::HalfAlgebraic => {
                self.f.i32_load16_u(memarg(0, 0));
                self.emit_bswap16();
                self.f.i32_const(16).i32_shl().i32_const(16).i32_shr_s();
            }
            LoadKind::Word => {
                self.f.i32_load(memarg(0, 0));
                self.emit_bswap32();
            }
        }
        self.f.else_();
        // Slow path: call host load helper `(ctx, ea, pc) -> i64`.
        self.f
            .local_get(L_CTX)
            .local_get(L_TMP0)
            .i32_const(pc as i32)
            .call(kind.helper())
            .local_set(L_TMP64);
        self.check_mem_helper_fault(index, pc);
        self.f.local_get(L_TMP64).i32_wrap_i64();
        self.extra_depth -= 1;
        self.f.end();
        self.set_gpr(rt);
        self.may_change_code = true;
    }

    /// Emit direct-TLB store with helper fallback. EA is in `L_TMP0` and is
    /// preserved for update forms. Value to store is read from `gpr[rs]`.
    fn emit_store(&mut self, kind: StoreKind, index: u32, pc: u32, rs: u8) {
        let page_mask = (1u32 << WASM_DIRECT_PAGE_SHIFT) - 1;
        self.emit_direct_tlb_hit_check(kind.size(), true);
        self.f.if_(BlockType::Empty);
        self.extra_depth += 1;
        // Fast path: linear_addr = tlb.write_bases[slot] + (ea & 0xfff)
        self.f
            .local_get(L_TLB_PTR)
            .local_get(L_TMP1)
            .i32_add()
            .i32_load(memarg(WasmDirectTlb::OFF_WRITE_BASES, 2))
            .local_get(L_TMP0)
            .i32_const(page_mask as i32)
            .i32_and()
            .i32_add();
        self.get_gpr(rs);
        match kind {
            StoreKind::Byte => {
                self.f.i32_store8(memarg(0, 0));
            }
            StoreKind::Half => {
                self.emit_bswap16();
                self.f.i32_store16(memarg(0, 0));
            }
            StoreKind::Word => {
                self.emit_bswap32();
                self.f.i32_store(memarg(0, 0));
            }
        }
        self.f.else_();
        // Slow path: call host store helper `(ctx, ea, val, pc) -> i64`.
        self.f.local_get(L_CTX).local_get(L_TMP0);
        self.get_gpr(rs);
        self.f
            .i32_const(pc as i32)
            .call(kind.helper())
            .local_set(L_TMP64);
        self.check_mem_helper_fault(index, pc);
        self.extra_depth -= 1;
        self.f.end();
        self.may_change_code = true;
    }

    /// Push `1` iff EA in `L_TMP0` hits `WasmDirectTlb` for a multi-word span
    /// of `total_bytes` with required element alignment `elem_align` (4) under
    /// `Trap` policy, fitting inside a single 4 KiB page. Leaves `slot << 2` in
    /// `L_TMP1` when returning `1`. Preserves `L_TMP0`.
    fn emit_direct_tlb_span_hit_check(
        &mut self,
        total_bytes: u32,
        elem_align: u32,
        is_write: bool,
    ) {
        let tags_off = if is_write {
            WasmDirectTlb::OFF_WRITE_TAGS
        } else {
            WasmDirectTlb::OFF_TAGS
        };
        let page_bytes = 1u32 << WASM_DIRECT_PAGE_SHIFT;
        let page_mask = page_bytes - 1;
        let slot_mask = (WASM_DIRECT_ENTRIES - 1) as u32;

        // Check `L_TLB_PTR != 0`, single-page fit, and optional alignment.
        self.f
            .local_get(L_TLB_PTR)
            .i32_const(0)
            .i32_ne()
            .local_get(L_TMP0)
            .i32_const(page_mask as i32)
            .i32_and()
            .i32_const((page_bytes - total_bytes) as i32)
            .i32_le_u()
            .i32_and();
        if !self.emulate_data && elem_align > 1 {
            self.f
                .local_get(L_TMP0)
                .i32_const((elem_align - 1) as i32)
                .i32_and()
                .i32_eqz()
                .i32_and();
        }
        self.f.if_(BlockType::Result(ValType::I32));
        self.f
            .local_get(L_TMP0)
            .i32_const(WASM_DIRECT_PAGE_SHIFT as i32)
            .i32_shr_u()
            .local_tee(L_TMP2)
            .i32_const(slot_mask as i32)
            .i32_and()
            .i32_const(2)
            .i32_shl()
            .local_tee(L_TMP1)
            .local_get(L_TLB_PTR)
            .i32_add()
            .i32_load(memarg(tags_off, 2))
            .local_get(L_TMP2)
            .i32_const(1)
            .i32_add()
            .i32_eq()
            .else_()
            .i32_const(0)
            .end();
    }

    /// Emit `lmw rt, d(ra)` (with `ra < rt`): single-page direct-TLB fast path,
    /// clean pre-mutation cold fallback otherwise. EA is in `L_TMP0`.
    fn emit_lmw(&mut self, index: u32, pc: u32, word: u32, rt: u8) {
        let count = u32::from(32 - rt);
        let total_bytes = count * 4;
        let page_mask = (1u32 << WASM_DIRECT_PAGE_SHIFT) - 1;
        self.emit_direct_tlb_span_hit_check(total_bytes, 4, false);
        self.f.if_(BlockType::Empty);
        self.extra_depth += 1;
        self.f
            .local_get(L_TLB_PTR)
            .local_get(L_TMP1)
            .i32_add()
            .i32_load(memarg(WasmDirectTlb::OFF_BASES, 2))
            .local_get(L_TMP0)
            .i32_const(page_mask as i32)
            .i32_and()
            .i32_add()
            .local_set(L_TMP3);
        for i in 0..count {
            self.f
                .local_get(L_TMP3)
                .i32_load(memarg(u64::from(i * 4), 0));
            self.emit_bswap32();
            self.set_gpr(rt + i as u8);
        }
        self.f.else_();
        self.emit_cold_step_fallback(index, pc, word);
        self.extra_depth -= 1;
        self.f.end();
        self.may_change_code = true;
    }

    /// Emit `stmw rs, d(ra)`: single-page direct-TLB fast path, clean
    /// pre-mutation cold fallback otherwise. EA is in `L_TMP0`.
    fn emit_stmw(&mut self, index: u32, pc: u32, word: u32, rs: u8) {
        let count = u32::from(32 - rs);
        let total_bytes = count * 4;
        let page_mask = (1u32 << WASM_DIRECT_PAGE_SHIFT) - 1;
        self.emit_direct_tlb_span_hit_check(total_bytes, 4, true);
        self.f.if_(BlockType::Empty);
        self.extra_depth += 1;
        self.f
            .local_get(L_TLB_PTR)
            .local_get(L_TMP1)
            .i32_add()
            .i32_load(memarg(WasmDirectTlb::OFF_WRITE_BASES, 2))
            .local_get(L_TMP0)
            .i32_const(page_mask as i32)
            .i32_and()
            .i32_add()
            .local_set(L_TMP3);
        for i in 0..count {
            self.f.local_get(L_TMP3);
            self.get_gpr(rs + i as u8);
            self.emit_bswap32();
            self.f.i32_store(memarg(u64::from(i * 4), 0));
        }
        self.f.else_();
        self.emit_cold_step_fallback(index, pc, word);
        self.extra_depth -= 1;
        self.f.end();
        self.may_change_code = true;
    }

    // ---- Native Floating-Point Lowering ------------------------------------

    /// Emit `lfs*` (`double == false`) or `lfd*` (`double == true`).
    /// EA is in `L_TMP0`. `update_ra` updates `gpr[ra]` on the inline path only.
    #[allow(clippy::too_many_arguments)]
    fn emit_fp_load(
        &mut self,
        double: bool,
        index: u32,
        pc: u32,
        word: u32,
        frt: u8,
        update_ra: Option<u8>,
    ) {
        let page_mask = (1u32 << WASM_DIRECT_PAGE_SHIFT) - 1;
        let check_msr = !self.fp_available;
        if check_msr {
            self.get_msr_fp();
            self.f.if_(BlockType::Empty);
            self.extra_depth += 1;
        }
        if !double {
            // Single-precision load (`lfs`/`lfsu`/`lfsx`/`lfsux`).
            self.emit_direct_tlb_hit_check(4, false);
            self.f.if_(BlockType::Result(ValType::I32));
            self.extra_depth += 1;
            self.f
                .local_get(L_TLB_PTR)
                .local_get(L_TMP1)
                .i32_add()
                .i32_load(memarg(WasmDirectTlb::OFF_BASES, 2))
                .local_get(L_TMP0)
                .i32_const(page_mask as i32)
                .i32_and()
                .i32_add()
                .i32_load(memarg(0, 0));
            self.emit_bswap32();
            self.f.else_();
            self.f
                .local_get(L_CTX)
                .local_get(L_TMP0)
                .i32_const(pc as i32)
                .call(FN_LWZ)
                .local_set(L_TMP64);
            self.check_mem_helper_fault(index, pc);
            self.f.local_get(L_TMP64).i32_wrap_i64();
            self.extra_depth -= 1;
            self.f.end();
            // Promote IEEE-754 single bits in `L_TMP2` to double bits:
            // use `f64.promote_f32` for non-NaN and exact quiet-NaN bit widening
            // for NaN so NaN sign & payload match Rust `f32 as f64`.
            self.f
                .local_tee(L_TMP2)
                .i32_const(0x7fff_ffff)
                .i32_and()
                .i32_const(0x7f80_0000)
                .i32_le_u()
                .if_(BlockType::Result(ValType::I64))
                .local_get(L_TMP2)
                .f32_reinterpret_i32()
                .f64_promote_f32()
                .i64_reinterpret_f64()
                .else_()
                .local_get(L_TMP2)
                .i32_const(0x8000_0000u32 as i32)
                .i32_and()
                .i64_extend_i32_u()
                .i64_const(32)
                .i64_shl()
                .i64_const(0x7ff8_0000_0000_0000u64 as i64)
                .i64_or()
                .local_get(L_TMP2)
                .i32_const(0x007f_ffff)
                .i32_and()
                .i64_extend_i32_u()
                .i64_const(29)
                .i64_shl()
                .i64_or()
                .end();
            self.set_fpr(frt);
            if let Some(ra) = update_ra {
                self.f.local_get(L_TMP0);
                self.set_gpr(ra);
            }
        } else {
            // Double-precision load (`lfd`/`lfdu`/`lfdx`/`lfdux`).
            let ftmp0 = self.ftmp0();
            self.emit_direct_tlb_hit_check(8, false);
            self.f.if_(BlockType::Empty);
            self.extra_depth += 1;
            self.f
                .local_get(L_TLB_PTR)
                .local_get(L_TMP1)
                .i32_add()
                .i32_load(memarg(WasmDirectTlb::OFF_BASES, 2))
                .local_get(L_TMP0)
                .i32_const(page_mask as i32)
                .i32_and()
                .i32_add()
                .local_tee(L_TMP3)
                .i32_load(memarg(0, 0));
            self.emit_bswap32();
            self.f
                .i64_extend_i32_u()
                .i64_const(32)
                .i64_shl()
                .local_get(L_TMP3)
                .i32_load(memarg(4, 0));
            self.emit_bswap32();
            self.f.i64_extend_i32_u().i64_or();
            self.set_fpr(frt);
            if let Some(ra) = update_ra {
                self.f.local_get(L_TMP0);
                self.set_gpr(ra);
            }
            self.f.else_();
            if !self.emulate_data {
                self.f
                    .local_get(L_TMP0)
                    .i32_const(7)
                    .i32_and()
                    .i32_eqz()
                    .if_(BlockType::Empty);
                self.extra_depth += 1;
            }
            // Aligned (or EmulateData): two `FN_LWZ` calls warm the read TLB
            // without mutating any architectural state on fault.
            self.f
                .local_get(L_CTX)
                .local_get(L_TMP0)
                .i32_const(pc as i32)
                .call(FN_LWZ)
                .local_set(L_TMP64);
            self.check_mem_helper_fault(index, pc);
            self.f
                .local_get(L_TMP64)
                .i64_const(32)
                .i64_shl()
                .local_set(ftmp0)
                .local_get(L_CTX)
                .local_get(L_TMP0)
                .i32_const(4)
                .i32_add()
                .i32_const(pc as i32)
                .call(FN_LWZ)
                .local_set(L_TMP64);
            self.check_mem_helper_fault(index, pc);
            self.f
                .local_get(ftmp0)
                .local_get(L_TMP64)
                .i64_const(0xffff_ffff)
                .i64_and()
                .i64_or();
            self.set_fpr(frt);
            if let Some(ra) = update_ra {
                self.f.local_get(L_TMP0);
                self.set_gpr(ra);
            }
            if !self.emulate_data {
                self.f.else_();
                self.emit_cold_step_fallback(index, pc, word);
                self.extra_depth -= 1;
                self.f.end();
            }
            self.extra_depth -= 1;
            self.f.end();
        }
        if check_msr {
            self.f.else_();
            self.emit_cold_step_fallback(index, pc, word);
            self.extra_depth -= 1;
            self.f.end();
            self.fp_available = true;
        }
        self.may_change_code = true;
    }

    /// Emit `stfs*` (`double == false`) or `stfd*` (`double == true`).
    /// EA is in `L_TMP0`. `update_ra` updates `gpr[ra]` on the inline path only.
    #[allow(clippy::too_many_arguments)]
    fn emit_fp_store(
        &mut self,
        double: bool,
        index: u32,
        pc: u32,
        word: u32,
        frs: u8,
        update_ra: Option<u8>,
    ) {
        let page_mask = (1u32 << WASM_DIRECT_PAGE_SHIFT) - 1;
        let check_msr = !self.fp_available;
        if !double {
            let ftmp0 = self.ftmp0();
            if check_msr {
                self.get_msr_fp();
                self.f.if_(BlockType::Empty);
                self.extra_depth += 1;
            }
            // Fast exact single repack check (matches `PpcCpu::fp_single_bits`):
            // normal single (exp in 897..=1150 && low 29 bits == 0) || ±0.0.
            self.get_fpr(frs);
            self.f
                .local_tee(ftmp0)
                .i64_const(52)
                .i64_shr_u()
                .i32_wrap_i64()
                .i32_const(0x7ff)
                .i32_and()
                .local_tee(L_TMP1)
                .i32_const(897)
                .i32_sub()
                .i32_const(254)
                .i32_lt_u()
                .local_get(ftmp0)
                .i32_wrap_i64()
                .i32_const(0x1fff_ffff)
                .i32_and()
                .i32_eqz()
                .i32_and()
                .local_get(ftmp0)
                .i64_const(0x7fff_ffff_ffff_ffffu64 as i64)
                .i64_and()
                .i64_eqz()
                .local_tee(L_TMP2)
                .i32_or()
                .if_(BlockType::Empty);
            self.extra_depth += 1;
            // Pack exact 32-bit IEEE single bits into `L_TMP3` (preserved across TLB check).
            // sign = (bits >> 32) & 0x8000_0000
            // normal = sign | ((exp - 896) << 23) | ((bits >> 29) & 0x7f_ffff)
            // single = select(sign, normal, is_zero)
            self.f
                .local_get(ftmp0)
                .i64_const(32)
                .i64_shr_u()
                .i32_wrap_i64()
                .i32_const(0x8000_0000u32 as i32)
                .i32_and()
                .local_tee(L_TMP3)
                .local_get(L_TMP3)
                .local_get(L_TMP1)
                .i32_const(896)
                .i32_sub()
                .i32_const(23)
                .i32_shl()
                .i32_or()
                .local_get(ftmp0)
                .i64_const(29)
                .i64_shr_u()
                .i32_wrap_i64()
                .i32_const(0x7f_ffff)
                .i32_and()
                .i32_or()
                .local_get(L_TMP2)
                .select()
                .local_set(L_TMP3);

            self.emit_direct_tlb_hit_check(4, true);
            self.f.if_(BlockType::Empty);
            self.extra_depth += 1;
            self.f
                .local_get(L_TLB_PTR)
                .local_get(L_TMP1)
                .i32_add()
                .i32_load(memarg(WasmDirectTlb::OFF_WRITE_BASES, 2))
                .local_get(L_TMP0)
                .i32_const(page_mask as i32)
                .i32_and()
                .i32_add()
                .local_get(L_TMP3);
            self.emit_bswap32();
            self.f.i32_store(memarg(0, 0));
            self.f.else_();
            self.f
                .local_get(L_CTX)
                .local_get(L_TMP0)
                .local_get(L_TMP3)
                .i32_const(pc as i32)
                .call(FN_STW)
                .local_set(L_TMP64);
            self.check_mem_helper_fault(index, pc);
            self.extra_depth -= 1;
            self.f.end();
            if let Some(ra) = update_ra {
                self.f.local_get(L_TMP0);
                self.set_gpr(ra);
            }
            self.f.else_();
            self.emit_cold_step_fallback(index, pc, word);
            self.extra_depth -= 1;
            self.f.end();
            if check_msr {
                self.f.else_();
                self.emit_cold_step_fallback(index, pc, word);
                self.extra_depth -= 1;
                self.f.end();
                self.fp_available = true;
            }
        } else {
            // Double-precision store (`stfd`/`stfdu`/`stfdx`/`stfdux`):
            // direct-TLB fast path, clean atomic fallback to `env.step` on miss or !MSR[FP].
            if check_msr {
                self.get_msr_fp();
                self.f.if_(BlockType::Result(ValType::I32));
                self.emit_direct_tlb_hit_check(8, true);
                self.f.else_().i32_const(0).end();
            } else {
                self.emit_direct_tlb_hit_check(8, true);
            }
            self.f.if_(BlockType::Empty);
            self.extra_depth += 1;
            self.f
                .local_get(L_TLB_PTR)
                .local_get(L_TMP1)
                .i32_add()
                .i32_load(memarg(WasmDirectTlb::OFF_WRITE_BASES, 2))
                .local_get(L_TMP0)
                .i32_const(page_mask as i32)
                .i32_and()
                .i32_add()
                .local_tee(L_TMP3);
            self.get_fpr(frs);
            self.f.i64_const(32).i64_shr_u().i32_wrap_i64();
            self.emit_bswap32();
            self.f.i32_store(memarg(0, 0)).local_get(L_TMP3);
            self.get_fpr(frs);
            self.f.i32_wrap_i64();
            self.emit_bswap32();
            self.f.i32_store(memarg(4, 0));
            if let Some(ra) = update_ra {
                self.f.local_get(L_TMP0);
                self.set_gpr(ra);
            }
            self.f.else_();
            self.emit_cold_step_fallback(index, pc, word);
            self.extra_depth -= 1;
            self.f.end();
            self.fp_available = true;
        }
        self.may_change_code = true;
    }

    /// Emit `fmr`/`fneg`/`fabs`/`fnabs` (`op`: 0=fmr, 1=fneg, 2=fabs, 3=fnabs).
    #[allow(clippy::too_many_arguments)]
    fn emit_fp_move(&mut self, index: u32, pc: u32, word: u32, frt: u8, frb: u8, op: u8, rc: bool) {
        let check_msr = !self.fp_available;
        if check_msr {
            self.get_msr_fp();
            self.f.if_(BlockType::Empty);
            self.extra_depth += 1;
        }
        self.get_fpr(frb);
        match op {
            0 => {}
            1 => {
                self.f.i64_const((1u64 << 63) as i64).i64_xor();
            }
            2 => {
                self.f.i64_const((!(1u64 << 63)) as i64).i64_and();
            }
            _ => {
                self.f.i64_const((1u64 << 63) as i64).i64_or();
            }
        }
        self.set_fpr(frt);
        self.record_cr1_from_fpscr(rc);
        if check_msr {
            self.f.else_();
            self.emit_cold_step_fallback(index, pc, word);
            self.extra_depth -= 1;
            self.f.end();
            self.fp_available = true;
            self.may_change_code = true;
        }
    }

    /// Emit `fcmpu`/`fcmpo`: inline for non-NaN operands when `MSR[FP] != 0`,
    /// cold `env.step` fallback for NaN or `!MSR[FP]`.
    fn emit_fp_compare(&mut self, index: u32, pc: u32, word: u32, bf: u8, fra: u8, frb: u8) {
        let check_msr = !self.fp_available;
        self.f.i32_const(0).local_set(L_TMP0);
        if check_msr {
            self.get_msr_fp();
            self.f.if_(BlockType::Empty);
            self.extra_depth += 1;
        }
        // Both non-NaN iff `(a == a) && (b == b)`.
        self.get_fpr(fra);
        self.f.f64_reinterpret_i64();
        self.get_fpr(fra);
        self.f.f64_reinterpret_i64().f64_eq();
        self.get_fpr(frb);
        self.f.f64_reinterpret_i64();
        self.get_fpr(frb);
        self.f.f64_reinterpret_i64().f64_eq().i32_and();
        self.f.if_(BlockType::Empty);
        self.extra_depth += 1;
        // L_TMP1 = (a < b), L_TMP2 = (a > b), L_TMP0 = nibble = select(8, select(4, 2, gt), lt)
        self.get_fpr(fra);
        self.f.f64_reinterpret_i64();
        self.get_fpr(frb);
        self.f.f64_reinterpret_i64().f64_lt().local_set(L_TMP1);
        self.get_fpr(fra);
        self.f.f64_reinterpret_i64();
        self.get_fpr(frb);
        self.f.f64_reinterpret_i64().f64_gt().local_set(L_TMP2);
        self.f
            .i32_const(8)
            .i32_const(4)
            .i32_const(2)
            .local_get(L_TMP2)
            .select()
            .local_get(L_TMP1)
            .select()
            .local_tee(L_TMP0);
        self.set_cr_field_from_stack(bf);
        // Update FPSCR[FPCC] (bits 16..=19 = mask 0x0000_f000, shift 12).
        self.get_fpscr();
        self.f
            .i32_const((!0x0000_f000u32) as i32)
            .i32_and()
            .local_get(L_TMP0)
            .i32_const(12)
            .i32_shl()
            .i32_or();
        self.set_fpscr();
        self.f.i32_const(1).local_set(L_TMP0);
        self.extra_depth -= 1;
        self.f.end();
        if check_msr {
            self.extra_depth -= 1;
            self.f.end();
        }
        self.f.local_get(L_TMP0).i32_eqz().if_(BlockType::Empty);
        self.extra_depth += 1;
        self.emit_cold_step_fallback(index, pc, word);
        self.extra_depth -= 1;
        self.f.end();
        self.fp_available = true;
        self.may_change_code = true;
    }

    /// Call an internal FP arithmetic/conversion helper returning `i64` (setting
    /// `G_FP_OK` and `G_FPSCR`), commit `frt`/`fpscr`/`CR1` on success, or fall
    /// back to `emit_cold_step_fallback` if `!MSR[FP]` or `G_FP_OK == 0`.
    fn emit_fp_helper_op(
        &mut self,
        index: u32,
        pc: u32,
        word: u32,
        frt: u8,
        rc: bool,
        emit_call: impl FnOnce(&mut Self),
    ) {
        let ftmp0 = self.ftmp0();
        let check_msr = !self.fp_available;
        if check_msr {
            self.f.i32_const(0).local_set(L_TMP0);
            self.get_msr_fp();
            self.f.if_(BlockType::Empty);
            self.extra_depth += 1;
        }
        emit_call(self);
        self.f
            .local_set(ftmp0)
            .global_get(G_FP_OK)
            .if_(BlockType::Empty);
        self.extra_depth += 1;
        self.f.local_get(ftmp0);
        self.set_fpr(frt);
        self.f.global_get(G_FPSCR);
        self.set_fpscr();
        self.record_cr1_from_fpscr(rc);
        if check_msr {
            self.f.i32_const(1).local_set(L_TMP0);
        } else {
            self.f.else_();
            self.emit_cold_step_fallback(index, pc, word);
        }
        self.extra_depth -= 1;
        self.f.end();
        if check_msr {
            self.extra_depth -= 1;
            self.f.end();
            self.f.local_get(L_TMP0).i32_eqz().if_(BlockType::Empty);
            self.extra_depth += 1;
            self.emit_cold_step_fallback(index, pc, word);
            self.extra_depth -= 1;
            self.f.end();
        }
        self.fp_available = true;
        self.may_change_code = true;
    }

    // ---- Branches ----------------------------------------------------------

    /// Evaluate BO/BI condition. Returns `true` if a condition boolean (0/1)
    /// was pushed onto the Wasm stack, or `false` if unconditionally taken.
    fn emit_branch_condition(&mut self, bo: u8, bi: u8) -> bool {
        let mut has_cond = false;
        if bo & BO_IGNORE_CTR == 0 {
            self.get_sp(Special::Ctr);
            self.f.i32_const(1).i32_sub().local_tee(L_TMP0);
            self.set_sp(Special::Ctr);
            self.f.local_get(L_TMP0);
            if bo & BO_CTR_ZERO != 0 {
                self.f.i32_eqz();
            } else {
                self.f.i32_const(0).i32_ne();
            }
            has_cond = true;
        }
        if bo & BO_IGNORE_CONDITION == 0 {
            self.get_sp(Special::Cr);
            self.f
                .i32_const((31 - u32::from(bi)) as i32)
                .i32_shr_u()
                .i32_const(1)
                .i32_and();
            if bo & BO_CONDITION_TRUE == 0 {
                self.f.i32_eqz();
            }
            if has_cond {
                self.f.i32_and();
            }
            has_cond = true;
        }
        has_cond
    }

    /// Finish a branch: target is in `L_TMP1`, condition (if `conditional`) is
    /// in `L_TMP2`.
    fn finish_branch(&mut self, pc: u32, conditional: bool, lk: bool) {
        let fallthrough = pc.wrapping_add(4);
        if lk {
            self.f.i32_const(fallthrough as i32);
            self.set_sp(Special::Lr);
        }
        if conditional {
            self.f
                .local_get(L_TMP1)
                .i32_const(fallthrough as i32)
                .local_get(L_TMP2)
                .select()
                .local_set(L_NEXT_PC);
        } else {
            self.f.local_get(L_TMP1).local_set(L_NEXT_PC);
        }
        self.pc_written = true;
    }

    // ---- Inline Instruction Lowering ---------------------------------------

    fn inline_instr(&mut self, index: u32, pc: u32, word: u32) -> bool {
        let Ok(instr) = decode(word) else {
            return false;
        };
        let prev_pc_written = self.pc_written;
        self.pc_written = false;
        match instr {
            PpcInstr::Addi { rt, ra, si } => {
                if ra == 0 {
                    self.f.i32_const(i32::from(si));
                } else {
                    self.get_gpr(ra);
                    if si != 0 {
                        self.f.i32_const(i32::from(si)).i32_add();
                    }
                }
                self.set_gpr(rt);
            }
            PpcInstr::Addis { rt, ra, si } => {
                let imm = i32::from(si) << 16;
                if ra == 0 {
                    self.f.i32_const(imm);
                } else {
                    self.get_gpr(ra);
                    if imm != 0 {
                        self.f.i32_const(imm).i32_add();
                    }
                }
                self.set_gpr(rt);
            }
            PpcInstr::Ori { ra, rs, ui } => {
                self.get_gpr(rs);
                if ui != 0 {
                    self.f.i32_const(i32::from(ui)).i32_or();
                }
                self.set_gpr(ra);
            }
            PpcInstr::Oris { ra, rs, ui } => {
                self.get_gpr(rs);
                if ui != 0 {
                    self.f.i32_const((u32::from(ui) << 16) as i32).i32_or();
                }
                self.set_gpr(ra);
            }
            PpcInstr::Xori { ra, rs, ui } => {
                self.get_gpr(rs);
                if ui != 0 {
                    self.f.i32_const(i32::from(ui)).i32_xor();
                }
                self.set_gpr(ra);
            }
            PpcInstr::Xoris { ra, rs, ui } => {
                self.get_gpr(rs);
                if ui != 0 {
                    self.f.i32_const((u32::from(ui) << 16) as i32).i32_xor();
                }
                self.set_gpr(ra);
            }
            PpcInstr::AndiDot { ra, rs, ui } => {
                self.get_gpr(rs);
                self.f.i32_const(i32::from(ui)).i32_and().local_tee(L_TMP0);
                self.set_gpr(ra);
                self.cr0_from_tmp0();
            }
            PpcInstr::AndisDot { ra, rs, ui } => {
                self.get_gpr(rs);
                self.f
                    .i32_const((u32::from(ui) << 16) as i32)
                    .i32_and()
                    .local_tee(L_TMP0);
                self.set_gpr(ra);
                self.cr0_from_tmp0();
            }
            PpcInstr::Mulli { rt, ra, si } => {
                self.get_gpr(ra);
                self.f.i32_const(i32::from(si)).i32_mul();
                self.set_gpr(rt);
            }
            PpcInstr::Addic { rt, ra, si } | PpcInstr::AddicDot { rt, ra, si } => {
                self.get_gpr(ra);
                self.f
                    .local_tee(L_TMP1)
                    .i32_const(i32::from(si))
                    .i32_add()
                    .local_tee(L_TMP0);
                self.set_gpr(rt);
                self.f.local_get(L_TMP0).local_get(L_TMP1).i32_lt_u();
                self.set_ca_from_stack();
                if matches!(instr, PpcInstr::AddicDot { .. }) {
                    self.cr0_from_tmp0();
                }
            }
            PpcInstr::Subfic { rt, ra, si } => {
                let imm = i32::from(si);
                self.get_gpr(ra);
                self.f
                    .local_set(L_TMP1)
                    .i32_const(imm)
                    .local_get(L_TMP1)
                    .i32_sub();
                self.set_gpr(rt);
                self.f.i32_const(imm).local_get(L_TMP1).i32_ge_u();
                self.set_ca_from_stack();
            }
            PpcInstr::Add {
                rt,
                ra,
                rb,
                oe: false,
                rc,
            } => {
                self.get_gpr(ra);
                self.get_gpr(rb);
                self.f.i32_add().local_tee(L_TMP0);
                self.set_gpr(rt);
                self.record_tmp0(rc);
            }
            PpcInstr::Addc {
                rt,
                ra,
                rb,
                oe: false,
                rc,
            } => {
                self.get_gpr(ra);
                self.f.local_tee(L_TMP1);
                self.get_gpr(rb);
                self.f.i32_add().local_tee(L_TMP0);
                self.set_gpr(rt);
                self.f.local_get(L_TMP0).local_get(L_TMP1).i32_lt_u();
                self.set_ca_from_stack();
                self.record_tmp0(rc);
            }
            PpcInstr::Adde {
                rt,
                ra,
                rb,
                oe: false,
                rc,
            } => {
                // s1 = a + b; c1 = s1 <u a; s2 = s1 + ca; c2 = s2 <u s1; ca = c1 | c2
                self.get_gpr(ra);
                self.f.local_tee(L_TMP1);
                self.get_gpr(rb);
                self.f.i32_add().local_tee(L_TMP2);
                self.f.local_get(L_TMP1).i32_lt_u().local_set(L_TMP1);
                self.f.local_get(L_TMP2);
                self.push_xer_ca();
                self.f.i32_add().local_tee(L_TMP0);
                self.set_gpr(rt);
                self.f
                    .local_get(L_TMP0)
                    .local_get(L_TMP2)
                    .i32_lt_u()
                    .local_get(L_TMP1)
                    .i32_or();
                self.set_ca_from_stack();
                self.record_tmp0(rc);
            }
            PpcInstr::Addze {
                rt,
                ra,
                oe: false,
                rc,
            } => {
                self.get_gpr(ra);
                self.f.local_tee(L_TMP1);
                self.push_xer_ca();
                self.f.i32_add().local_tee(L_TMP0);
                self.set_gpr(rt);
                self.f.local_get(L_TMP0).local_get(L_TMP1).i32_lt_u();
                self.set_ca_from_stack();
                self.record_tmp0(rc);
            }
            PpcInstr::Addme {
                rt,
                ra,
                oe: false,
                rc,
            } => {
                self.get_gpr(ra);
                self.f
                    .local_tee(L_TMP1)
                    .i32_const(-1)
                    .i32_add()
                    .local_tee(L_TMP2)
                    .local_get(L_TMP1)
                    .i32_lt_u()
                    .local_set(L_TMP1)
                    .local_get(L_TMP2);
                self.push_xer_ca();
                self.f.i32_add().local_tee(L_TMP0);
                self.set_gpr(rt);
                self.f
                    .local_get(L_TMP0)
                    .local_get(L_TMP2)
                    .i32_lt_u()
                    .local_get(L_TMP1)
                    .i32_or();
                self.set_ca_from_stack();
                self.record_tmp0(rc);
            }
            PpcInstr::Subf {
                rt,
                ra,
                rb,
                oe: false,
                rc,
            } => {
                self.get_gpr(rb);
                self.get_gpr(ra);
                self.f.i32_sub().local_tee(L_TMP0);
                self.set_gpr(rt);
                self.record_tmp0(rc);
            }
            PpcInstr::Subfc {
                rt,
                ra,
                rb,
                oe: false,
                rc,
            } => {
                self.get_gpr(rb);
                self.f.local_tee(L_TMP1);
                self.get_gpr(ra);
                self.f.local_tee(L_TMP2).i32_sub().local_tee(L_TMP0);
                self.set_gpr(rt);
                self.f.local_get(L_TMP1).local_get(L_TMP2).i32_ge_u();
                self.set_ca_from_stack();
                self.record_tmp0(rc);
            }
            PpcInstr::Subfe {
                rt,
                ra,
                rb,
                oe: false,
                rc,
            } => {
                // na = !a; s1 = na + b; c1 = s1 <u na; s2 = s1 + ca; c2 = s2 <u s1
                self.get_gpr(ra);
                self.f.i32_const(-1).i32_xor().local_tee(L_TMP1);
                self.get_gpr(rb);
                self.f
                    .i32_add()
                    .local_tee(L_TMP2)
                    .local_get(L_TMP1)
                    .i32_lt_u()
                    .local_set(L_TMP1)
                    .local_get(L_TMP2);
                self.push_xer_ca();
                self.f.i32_add().local_tee(L_TMP0);
                self.set_gpr(rt);
                self.f
                    .local_get(L_TMP0)
                    .local_get(L_TMP2)
                    .i32_lt_u()
                    .local_get(L_TMP1)
                    .i32_or();
                self.set_ca_from_stack();
                self.record_tmp0(rc);
            }
            PpcInstr::Neg {
                rt,
                ra,
                oe: false,
                rc,
            } => {
                self.f.i32_const(0);
                self.get_gpr(ra);
                self.f.i32_sub().local_tee(L_TMP0);
                self.set_gpr(rt);
                self.record_tmp0(rc);
            }
            PpcInstr::Mullw {
                rt,
                ra,
                rb,
                oe: false,
                rc,
            } => {
                self.get_gpr(ra);
                self.get_gpr(rb);
                self.f.i32_mul().local_tee(L_TMP0);
                self.set_gpr(rt);
                self.record_tmp0(rc);
            }
            PpcInstr::Mulhw { rt, ra, rb, rc } => {
                self.get_gpr(ra);
                self.f.i64_extend_i32_s();
                self.get_gpr(rb);
                self.f
                    .i64_extend_i32_s()
                    .i64_mul()
                    .i64_const(32)
                    .i64_shr_u()
                    .i32_wrap_i64()
                    .local_tee(L_TMP0);
                self.set_gpr(rt);
                self.record_tmp0(rc);
            }
            PpcInstr::Mulhwu { rt, ra, rb, rc } => {
                self.get_gpr(ra);
                self.f.i64_extend_i32_u();
                self.get_gpr(rb);
                self.f
                    .i64_extend_i32_u()
                    .i64_mul()
                    .i64_const(32)
                    .i64_shr_u()
                    .i32_wrap_i64()
                    .local_tee(L_TMP0);
                self.set_gpr(rt);
                self.record_tmp0(rc);
            }
            PpcInstr::Divw {
                rt,
                ra,
                rb,
                oe: false,
                rc,
            } => {
                self.get_gpr(ra);
                self.f.local_set(L_TMP1);
                self.get_gpr(rb);
                self.f.local_set(L_TMP2);
                // invalid = (b == 0) | ((a == i32::MIN) & (b == -1))
                self.f
                    .local_get(L_TMP2)
                    .i32_eqz()
                    .local_get(L_TMP1)
                    .i32_const(i32::MIN)
                    .i32_eq()
                    .local_get(L_TMP2)
                    .i32_const(-1)
                    .i32_eq()
                    .i32_and()
                    .i32_or()
                    .local_set(L_TMP3);
                // result = select(0, a /s select(1, b, invalid), invalid)
                self.f
                    .i32_const(0)
                    .local_get(L_TMP1)
                    .i32_const(1)
                    .local_get(L_TMP2)
                    .local_get(L_TMP3)
                    .select()
                    .i32_div_s()
                    .local_get(L_TMP3)
                    .select()
                    .local_tee(L_TMP0);
                self.set_gpr(rt);
                self.record_tmp0(rc);
            }
            PpcInstr::Divwu {
                rt,
                ra,
                rb,
                oe: false,
                rc,
            } => {
                self.get_gpr(ra);
                self.f.local_set(L_TMP1);
                self.get_gpr(rb);
                self.f
                    .local_tee(L_TMP2)
                    .i32_eqz()
                    .local_set(L_TMP3)
                    .i32_const(0)
                    .local_get(L_TMP1)
                    .i32_const(1)
                    .local_get(L_TMP2)
                    .local_get(L_TMP3)
                    .select()
                    .i32_div_u()
                    .local_get(L_TMP3)
                    .select()
                    .local_tee(L_TMP0);
                self.set_gpr(rt);
                self.record_tmp0(rc);
            }
            PpcInstr::And { ra, rs, rb, rc } => {
                self.get_gpr(rs);
                self.get_gpr(rb);
                self.f.i32_and().local_tee(L_TMP0);
                self.set_gpr(ra);
                self.record_tmp0(rc);
            }
            PpcInstr::Or { ra, rs, rb, rc } => {
                self.get_gpr(rs);
                self.get_gpr(rb);
                self.f.i32_or().local_tee(L_TMP0);
                self.set_gpr(ra);
                self.record_tmp0(rc);
            }
            PpcInstr::Xor { ra, rs, rb, rc } => {
                self.get_gpr(rs);
                self.get_gpr(rb);
                self.f.i32_xor().local_tee(L_TMP0);
                self.set_gpr(ra);
                self.record_tmp0(rc);
            }
            PpcInstr::Nor { ra, rs, rb, rc } => {
                self.get_gpr(rs);
                self.get_gpr(rb);
                self.f.i32_or().i32_const(-1).i32_xor().local_tee(L_TMP0);
                self.set_gpr(ra);
                self.record_tmp0(rc);
            }
            PpcInstr::Nand { ra, rs, rb, rc } => {
                self.get_gpr(rs);
                self.get_gpr(rb);
                self.f.i32_and().i32_const(-1).i32_xor().local_tee(L_TMP0);
                self.set_gpr(ra);
                self.record_tmp0(rc);
            }
            PpcInstr::Andc { ra, rs, rb, rc } => {
                self.get_gpr(rs);
                self.get_gpr(rb);
                self.f.i32_const(-1).i32_xor().i32_and().local_tee(L_TMP0);
                self.set_gpr(ra);
                self.record_tmp0(rc);
            }
            PpcInstr::Orc { ra, rs, rb, rc } => {
                self.get_gpr(rs);
                self.get_gpr(rb);
                self.f.i32_const(-1).i32_xor().i32_or().local_tee(L_TMP0);
                self.set_gpr(ra);
                self.record_tmp0(rc);
            }
            PpcInstr::Eqv { ra, rs, rb, rc } => {
                self.get_gpr(rs);
                self.get_gpr(rb);
                self.f.i32_xor().i32_const(-1).i32_xor().local_tee(L_TMP0);
                self.set_gpr(ra);
                self.record_tmp0(rc);
            }
            PpcInstr::Slw { ra, rs, rb, rc } | PpcInstr::Srw { ra, rs, rb, rc } => {
                self.get_gpr(rb);
                self.f.i32_const(0x3f).i32_and().local_set(L_TMP1);
                // result = select(0, shifted, n >=u 32)
                self.f.i32_const(0);
                self.get_gpr(rs);
                self.f.local_get(L_TMP1);
                if matches!(instr, PpcInstr::Slw { .. }) {
                    self.f.i32_shl();
                } else {
                    self.f.i32_shr_u();
                }
                self.f
                    .local_get(L_TMP1)
                    .i32_const(32)
                    .i32_ge_u()
                    .select()
                    .local_tee(L_TMP0);
                self.set_gpr(ra);
                self.record_tmp0(rc);
            }
            PpcInstr::Srawi { ra, rs, sh, rc } => {
                self.get_gpr(rs);
                self.f.local_set(L_TMP1);
                if sh == 0 {
                    self.f.local_get(L_TMP1).local_tee(L_TMP0);
                    self.set_gpr(ra);
                    self.f.i32_const(0);
                    self.set_ca_from_stack();
                } else {
                    self.f
                        .local_get(L_TMP1)
                        .i32_const(i32::from(sh))
                        .i32_shr_s()
                        .local_tee(L_TMP0);
                    self.set_gpr(ra);
                    let lost_mask = ((1u32 << sh) - 1) as i32;
                    self.f
                        .local_get(L_TMP1)
                        .i32_const(0)
                        .i32_lt_s()
                        .local_get(L_TMP1)
                        .i32_const(lost_mask)
                        .i32_and()
                        .i32_const(0)
                        .i32_ne()
                        .i32_and();
                    self.set_ca_from_stack();
                }
                self.record_tmp0(rc);
            }
            PpcInstr::Sraw { ra, rs, rb, rc } => {
                self.get_gpr(rs);
                self.f.local_set(L_TMP1);
                self.get_gpr(rb);
                self.f
                    .i32_const(63)
                    .i32_and()
                    .local_tee(L_TMP2)
                    .i32_const(32)
                    .i32_ge_u()
                    .local_set(L_TMP3);
                // shifted = source >>s n
                self.f
                    .local_get(L_TMP1)
                    .local_get(L_TMP2)
                    .i32_shr_s()
                    .local_set(L_TMP0);
                // value = select(source >>s 31, shifted, too_far)
                self.f
                    .local_get(L_TMP1)
                    .i32_const(31)
                    .i32_shr_s()
                    .local_get(L_TMP0)
                    .local_get(L_TMP3)
                    .select();
                self.tee_gpr(ra);
                // carry = (source <s 0) & ((source != (shifted << n)) | too_far)
                self.f
                    .local_get(L_TMP1)
                    .i32_const(0)
                    .i32_lt_s()
                    .local_get(L_TMP1)
                    .local_get(L_TMP0)
                    .local_get(L_TMP2)
                    .i32_shl()
                    .i32_ne()
                    .local_get(L_TMP3)
                    .i32_or()
                    .i32_and();
                // Save result in L_TMP0 for record_tmp0 before set_ca uses L_TMP3.
                // Stack currently has: [result, carry].
                // Store carry first using a local, then pop result into L_TMP0.
                self.f.local_set(L_TMP2).local_set(L_TMP0).local_get(L_TMP2);
                self.set_ca_from_stack();
                self.record_tmp0(rc);
            }
            PpcInstr::Rlwinm {
                ra,
                rs,
                sh,
                mb,
                me,
                rc,
            } => {
                let mask = PpcCpu::mask32(mb, me);
                self.get_gpr(rs);
                if sh != 0 {
                    self.f.i32_const(i32::from(sh)).i32_rotl();
                }
                self.f.i32_const(mask as i32).i32_and().local_tee(L_TMP0);
                self.set_gpr(ra);
                self.record_tmp0(rc);
            }
            PpcInstr::Rlwimi {
                ra,
                rs,
                sh,
                mb,
                me,
                rc,
            } => {
                let mask = PpcCpu::mask32(mb, me);
                self.get_gpr(rs);
                if sh != 0 {
                    self.f.i32_const(i32::from(sh)).i32_rotl();
                }
                self.f.i32_const(mask as i32).i32_and();
                self.get_gpr(ra);
                self.f
                    .i32_const((!mask) as i32)
                    .i32_and()
                    .i32_or()
                    .local_tee(L_TMP0);
                self.set_gpr(ra);
                self.record_tmp0(rc);
            }
            PpcInstr::Rlwnm {
                ra,
                rs,
                rb,
                mb,
                me,
                rc,
            } => {
                let mask = PpcCpu::mask32(mb, me);
                self.get_gpr(rs);
                self.get_gpr(rb);
                self.f
                    .i32_rotl()
                    .i32_const(mask as i32)
                    .i32_and()
                    .local_tee(L_TMP0);
                self.set_gpr(ra);
                self.record_tmp0(rc);
            }
            PpcInstr::Extsb { ra, rs, rc } => {
                self.get_gpr(rs);
                self.f
                    .i32_const(24)
                    .i32_shl()
                    .i32_const(24)
                    .i32_shr_s()
                    .local_tee(L_TMP0);
                self.set_gpr(ra);
                self.record_tmp0(rc);
            }
            PpcInstr::Extsh { ra, rs, rc } => {
                self.get_gpr(rs);
                self.f
                    .i32_const(16)
                    .i32_shl()
                    .i32_const(16)
                    .i32_shr_s()
                    .local_tee(L_TMP0);
                self.set_gpr(ra);
                self.record_tmp0(rc);
            }
            PpcInstr::Cntlzw { ra, rs, rc } => {
                self.get_gpr(rs);
                self.f.i32_clz().local_tee(L_TMP0);
                self.set_gpr(ra);
                self.record_tmp0(rc);
            }
            PpcInstr::Cmp {
                bf,
                l: false,
                ra,
                rb,
            } => {
                self.get_gpr(ra);
                self.get_gpr(rb);
                self.f.i32_lt_s().local_set(L_TMP1);
                self.get_gpr(ra);
                self.get_gpr(rb);
                self.f.i32_gt_s().local_set(L_TMP2);
                self.emit_compare_nibble();
                self.set_cr_field_from_stack(bf);
            }
            PpcInstr::Cmpl {
                bf,
                l: false,
                ra,
                rb,
            } => {
                self.get_gpr(ra);
                self.get_gpr(rb);
                self.f.i32_lt_u().local_set(L_TMP1);
                self.get_gpr(ra);
                self.get_gpr(rb);
                self.f.i32_gt_u().local_set(L_TMP2);
                self.emit_compare_nibble();
                self.set_cr_field_from_stack(bf);
            }
            PpcInstr::Cmpi {
                bf,
                l: false,
                ra,
                si,
            } => {
                self.get_gpr(ra);
                self.f.i32_const(i32::from(si)).i32_lt_s().local_set(L_TMP1);
                self.get_gpr(ra);
                self.f.i32_const(i32::from(si)).i32_gt_s().local_set(L_TMP2);
                self.emit_compare_nibble();
                self.set_cr_field_from_stack(bf);
            }
            PpcInstr::Cmpli {
                bf,
                l: false,
                ra,
                ui,
            } => {
                self.get_gpr(ra);
                self.f.i32_const(i32::from(ui)).i32_lt_u().local_set(L_TMP1);
                self.get_gpr(ra);
                self.f.i32_const(i32::from(ui)).i32_gt_u().local_set(L_TMP2);
                self.emit_compare_nibble();
                self.set_cr_field_from_stack(bf);
            }
            PpcInstr::Mfcr { rt } => {
                self.get_sp(Special::Cr);
                self.set_gpr(rt);
            }
            PpcInstr::Mtcrf { fxm, rs } => {
                let mut mask = 0u32;
                for field in 0..8u8 {
                    if (fxm & (1 << (7 - field))) != 0 {
                        mask |= 0xfu32 << (28 - 4 * u32::from(field));
                    }
                }
                self.get_sp(Special::Cr);
                self.f.i32_const((!mask) as i32).i32_and();
                self.get_gpr(rs);
                self.f.i32_const(mask as i32).i32_and().i32_or();
                self.set_sp(Special::Cr);
            }
            PpcInstr::Mcrf { bf, bfa } => {
                let src_shift = 28 - 4 * u32::from(bfa);
                self.get_sp(Special::Cr);
                if src_shift != 0 {
                    self.f.i32_const(src_shift as i32).i32_shr_u();
                }
                self.f.i32_const(0xf).i32_and();
                self.set_cr_field_from_stack(bf);
            }
            PpcInstr::Crand { bt, ba, bb }
            | PpcInstr::Cror { bt, ba, bb }
            | PpcInstr::Crxor { bt, ba, bb }
            | PpcInstr::Crnand { bt, ba, bb }
            | PpcInstr::Crnor { bt, ba, bb }
            | PpcInstr::Creqv { bt, ba, bb }
            | PpcInstr::Crandc { bt, ba, bb }
            | PpcInstr::Crorc { bt, ba, bb } => {
                self.get_sp(Special::Cr);
                self.f
                    .i32_const((31 - u32::from(ba)) as i32)
                    .i32_shr_u()
                    .i32_const(1)
                    .i32_and();
                self.get_sp(Special::Cr);
                self.f
                    .i32_const((31 - u32::from(bb)) as i32)
                    .i32_shr_u()
                    .i32_const(1)
                    .i32_and();
                match instr {
                    PpcInstr::Crand { .. } => {
                        self.f.i32_and();
                    }
                    PpcInstr::Cror { .. } => {
                        self.f.i32_or();
                    }
                    PpcInstr::Crxor { .. } => {
                        self.f.i32_xor();
                    }
                    PpcInstr::Crnand { .. } => {
                        self.f.i32_and().i32_const(1).i32_xor();
                    }
                    PpcInstr::Crnor { .. } => {
                        self.f.i32_or().i32_const(1).i32_xor();
                    }
                    PpcInstr::Creqv { .. } => {
                        self.f.i32_xor().i32_const(1).i32_xor();
                    }
                    PpcInstr::Crandc { .. } => {
                        self.f.i32_const(1).i32_xor().i32_and();
                    }
                    PpcInstr::Crorc { .. } => {
                        self.f.i32_const(1).i32_xor().i32_or();
                    }
                    _ => unreachable!(),
                }
                let dst_shift = 31 - u32::from(bt);
                self.f.local_set(L_TMP3);
                self.get_sp(Special::Cr);
                self.f
                    .i32_const((!(1u32 << dst_shift)) as i32)
                    .i32_and()
                    .local_get(L_TMP3);
                if dst_shift != 0 {
                    self.f.i32_const(dst_shift as i32).i32_shl();
                }
                self.f.i32_or();
                self.set_sp(Special::Cr);
            }
            PpcInstr::Mfspr { rt, spr } => {
                let Some(sp) = Special::from_spr(spr) else {
                    self.pc_written = prev_pc_written;
                    return false;
                };
                self.get_sp(sp);
                self.set_gpr(rt);
            }
            PpcInstr::Mtspr { spr, rs } => {
                let Some(sp) = Special::from_spr(spr) else {
                    self.pc_written = prev_pc_written;
                    return false;
                };
                self.get_gpr(rs);
                self.set_sp(sp);
            }
            PpcInstr::B {
                displacement,
                aa,
                lk,
            } => {
                let target = if aa {
                    displacement as u32
                } else {
                    pc.wrapping_add(displacement as u32)
                };
                self.f.i32_const(target as i32).local_set(L_TMP1);
                self.finish_branch(pc, false, lk);
            }
            PpcInstr::Bc {
                bo,
                bi,
                displacement,
                aa,
                lk,
            } => {
                let cond = self.emit_branch_condition(bo, bi);
                if cond {
                    self.f.local_set(L_TMP2);
                }
                let target = if aa {
                    displacement as u32
                } else {
                    pc.wrapping_add(displacement as u32)
                };
                self.f.i32_const(target as i32).local_set(L_TMP1);
                self.finish_branch(pc, cond, lk);
            }
            PpcInstr::Bclr { bo, bi, lk } => {
                let cond = self.emit_branch_condition(bo, bi);
                if cond {
                    self.f.local_set(L_TMP2);
                }
                self.get_sp(Special::Lr);
                self.f.i32_const(!3i32).i32_and().local_set(L_TMP1);
                self.finish_branch(pc, cond, lk);
            }
            PpcInstr::Bcctr { bo, bi, lk } if bo & BO_IGNORE_CTR != 0 => {
                let cond = self.emit_branch_condition(bo, bi);
                if cond {
                    self.f.local_set(L_TMP2);
                }
                self.get_sp(Special::Ctr);
                self.f.i32_const(!3i32).i32_and().local_set(L_TMP1);
                self.finish_branch(pc, cond, lk);
            }
            PpcInstr::Lbz { rt, ra, d } => {
                self.compute_d_ea(ra, d);
                self.emit_load(LoadKind::Byte, index, pc, rt);
            }
            PpcInstr::Lhz { rt, ra, d } => {
                self.compute_d_ea(ra, d);
                self.emit_load(LoadKind::Half, index, pc, rt);
            }
            PpcInstr::Lha { rt, ra, d } => {
                self.compute_d_ea(ra, d);
                self.emit_load(LoadKind::HalfAlgebraic, index, pc, rt);
            }
            PpcInstr::Lwz { rt, ra, d } => {
                self.compute_d_ea(ra, d);
                self.emit_load(LoadKind::Word, index, pc, rt);
            }
            PpcInstr::Lbzx { rt, ra, rb } => {
                self.compute_x_ea(ra, rb);
                self.emit_load(LoadKind::Byte, index, pc, rt);
            }
            PpcInstr::Lhzx { rt, ra, rb } => {
                self.compute_x_ea(ra, rb);
                self.emit_load(LoadKind::Half, index, pc, rt);
            }
            PpcInstr::Lhax { rt, ra, rb } => {
                self.compute_x_ea(ra, rb);
                self.emit_load(LoadKind::HalfAlgebraic, index, pc, rt);
            }
            PpcInstr::Lwzx { rt, ra, rb } => {
                self.compute_x_ea(ra, rb);
                self.emit_load(LoadKind::Word, index, pc, rt);
            }
            PpcInstr::Lbzu { rt, ra, d }
            | PpcInstr::Lhzu { rt, ra, d }
            | PpcInstr::Lhau { rt, ra, d }
            | PpcInstr::Lwzu { rt, ra, d }
                if ra != 0 && ra != rt =>
            {
                let kind = match instr {
                    PpcInstr::Lbzu { .. } => LoadKind::Byte,
                    PpcInstr::Lhzu { .. } => LoadKind::Half,
                    PpcInstr::Lhau { .. } => LoadKind::HalfAlgebraic,
                    _ => LoadKind::Word,
                };
                self.compute_d_ea(ra, d);
                self.emit_load(kind, index, pc, rt);
                self.f.local_get(L_TMP0);
                self.set_gpr(ra);
            }
            PpcInstr::Lbzux { rt, ra, rb }
            | PpcInstr::Lhzux { rt, ra, rb }
            | PpcInstr::Lhaux { rt, ra, rb }
            | PpcInstr::Lwzux { rt, ra, rb }
                if ra != 0 && ra != rt =>
            {
                let kind = match instr {
                    PpcInstr::Lbzux { .. } => LoadKind::Byte,
                    PpcInstr::Lhzux { .. } => LoadKind::Half,
                    PpcInstr::Lhaux { .. } => LoadKind::HalfAlgebraic,
                    _ => LoadKind::Word,
                };
                self.compute_x_ea(ra, rb);
                self.emit_load(kind, index, pc, rt);
                self.f.local_get(L_TMP0);
                self.set_gpr(ra);
            }
            PpcInstr::Stb { rs, ra, d } => {
                self.compute_d_ea(ra, d);
                self.emit_store(StoreKind::Byte, index, pc, rs);
            }
            PpcInstr::Sth { rs, ra, d } => {
                self.compute_d_ea(ra, d);
                self.emit_store(StoreKind::Half, index, pc, rs);
            }
            PpcInstr::Stw { rs, ra, d } => {
                self.compute_d_ea(ra, d);
                self.emit_store(StoreKind::Word, index, pc, rs);
            }
            PpcInstr::Stbx { rs, ra, rb } => {
                self.compute_x_ea(ra, rb);
                self.emit_store(StoreKind::Byte, index, pc, rs);
            }
            PpcInstr::Sthx { rs, ra, rb } => {
                self.compute_x_ea(ra, rb);
                self.emit_store(StoreKind::Half, index, pc, rs);
            }
            PpcInstr::Stwx { rs, ra, rb } => {
                self.compute_x_ea(ra, rb);
                self.emit_store(StoreKind::Word, index, pc, rs);
            }
            PpcInstr::Stbu { rs, ra, d }
            | PpcInstr::Sthu { rs, ra, d }
            | PpcInstr::Stwu { rs, ra, d }
                if ra != 0 =>
            {
                let kind = match instr {
                    PpcInstr::Stbu { .. } => StoreKind::Byte,
                    PpcInstr::Sthu { .. } => StoreKind::Half,
                    _ => StoreKind::Word,
                };
                self.compute_d_ea(ra, d);
                self.emit_store(kind, index, pc, rs);
                self.f.local_get(L_TMP0);
                self.set_gpr(ra);
            }
            PpcInstr::Stbux { rs, ra, rb }
            | PpcInstr::Sthux { rs, ra, rb }
            | PpcInstr::Stwux { rs, ra, rb }
                if ra != 0 =>
            {
                let kind = match instr {
                    PpcInstr::Stbux { .. } => StoreKind::Byte,
                    PpcInstr::Sthux { .. } => StoreKind::Half,
                    _ => StoreKind::Word,
                };
                self.compute_x_ea(ra, rb);
                self.emit_store(kind, index, pc, rs);
                self.f.local_get(L_TMP0);
                self.set_gpr(ra);
            }
            PpcInstr::Lmw { rt, ra, d } if ra < rt => {
                self.compute_d_ea(ra, d);
                self.emit_lmw(index, pc, word, rt);
            }
            PpcInstr::Stmw { rs, ra, d } => {
                self.compute_d_ea(ra, d);
                self.emit_stmw(index, pc, word, rs);
            }
            // Floating-point loads & stores.
            PpcInstr::Lfs { frt, ra, d } => {
                self.compute_d_ea(ra, d);
                self.emit_fp_load(false, index, pc, word, frt, None);
            }
            PpcInstr::Lfd { frt, ra, d } => {
                self.compute_d_ea(ra, d);
                self.emit_fp_load(true, index, pc, word, frt, None);
            }
            PpcInstr::Lfsx { frt, ra, rb } => {
                self.compute_x_ea(ra, rb);
                self.emit_fp_load(false, index, pc, word, frt, None);
            }
            PpcInstr::Lfdx { frt, ra, rb } => {
                self.compute_x_ea(ra, rb);
                self.emit_fp_load(true, index, pc, word, frt, None);
            }
            PpcInstr::Lfsu { frt, ra, d } if ra != 0 => {
                self.compute_d_ea(ra, d);
                self.emit_fp_load(false, index, pc, word, frt, Some(ra));
            }
            PpcInstr::Lfdu { frt, ra, d } if ra != 0 => {
                self.compute_d_ea(ra, d);
                self.emit_fp_load(true, index, pc, word, frt, Some(ra));
            }
            PpcInstr::Lfsux { frt, ra, rb } if ra != 0 => {
                self.compute_x_ea(ra, rb);
                self.emit_fp_load(false, index, pc, word, frt, Some(ra));
            }
            PpcInstr::Lfdux { frt, ra, rb } if ra != 0 => {
                self.compute_x_ea(ra, rb);
                self.emit_fp_load(true, index, pc, word, frt, Some(ra));
            }
            PpcInstr::Stfs { frs, ra, d } => {
                self.compute_d_ea(ra, d);
                self.emit_fp_store(false, index, pc, word, frs, None);
            }
            PpcInstr::Stfd { frs, ra, d } => {
                self.compute_d_ea(ra, d);
                self.emit_fp_store(true, index, pc, word, frs, None);
            }
            PpcInstr::Stfsx { frs, ra, rb } => {
                self.compute_x_ea(ra, rb);
                self.emit_fp_store(false, index, pc, word, frs, None);
            }
            PpcInstr::Stfdx { frs, ra, rb } => {
                self.compute_x_ea(ra, rb);
                self.emit_fp_store(true, index, pc, word, frs, None);
            }
            PpcInstr::Stfsu { frs, ra, d } if ra != 0 => {
                self.compute_d_ea(ra, d);
                self.emit_fp_store(false, index, pc, word, frs, Some(ra));
            }
            PpcInstr::Stfdu { frs, ra, d } if ra != 0 => {
                self.compute_d_ea(ra, d);
                self.emit_fp_store(true, index, pc, word, frs, Some(ra));
            }
            PpcInstr::Stfsux { frs, ra, rb } if ra != 0 => {
                self.compute_x_ea(ra, rb);
                self.emit_fp_store(false, index, pc, word, frs, Some(ra));
            }
            PpcInstr::Stfdux { frs, ra, rb } if ra != 0 => {
                self.compute_x_ea(ra, rb);
                self.emit_fp_store(true, index, pc, word, frs, Some(ra));
            }
            // Floating-point moves.
            PpcInstr::Fmr { frt, frb, rc } => {
                self.emit_fp_move(index, pc, word, frt, frb, 0, rc);
            }
            PpcInstr::Fneg { frt, frb, rc } => {
                self.emit_fp_move(index, pc, word, frt, frb, 1, rc);
            }
            PpcInstr::Fabs { frt, frb, rc } => {
                self.emit_fp_move(index, pc, word, frt, frb, 2, rc);
            }
            PpcInstr::Fnabs { frt, frb, rc } => {
                self.emit_fp_move(index, pc, word, frt, frb, 3, rc);
            }
            // Floating-point comparisons.
            PpcInstr::Fcmpu { bf, fra, frb } | PpcInstr::Fcmpo { bf, fra, frb } => {
                self.emit_fp_compare(index, pc, word, bf, fra, frb);
            }
            // Single-precision floating-point binary arithmetic.
            PpcInstr::Fadds { frt, fra, frb, rc }
            | PpcInstr::Fsubs { frt, fra, frb, rc }
            | PpcInstr::Fdivs { frt, fra, frb, rc }
            | PpcInstr::Fmuls {
                frt,
                fra,
                frc: frb,
                rc,
            } => {
                let op = match instr {
                    PpcInstr::Fadds { .. } => 0,
                    PpcInstr::Fsubs { .. } => 1,
                    PpcInstr::Fmuls { .. } => 2,
                    _ => 3,
                };
                let helper = self
                    .fp_helpers
                    .single_binary
                    .expect("single_binary helper missing");
                self.emit_fp_helper_op(index, pc, word, frt, rc, |e| {
                    e.get_fpr(fra);
                    e.get_fpr(frb);
                    e.get_fpscr();
                    e.f.i32_const(op).call(helper);
                });
            }
            // Single-precision floating-point fused multiply-add.
            PpcInstr::Fmadds {
                frt,
                fra,
                frc,
                frb,
                rc,
            }
            | PpcInstr::Fmsubs {
                frt,
                fra,
                frc,
                frb,
                rc,
            }
            | PpcInstr::Fnmadds {
                frt,
                fra,
                frc,
                frb,
                rc,
            }
            | PpcInstr::Fnmsubs {
                frt,
                fra,
                frc,
                frb,
                rc,
            } => {
                let subtract_b = i32::from(matches!(
                    instr,
                    PpcInstr::Fmsubs { .. } | PpcInstr::Fnmsubs { .. }
                ));
                let negate_res = i32::from(matches!(
                    instr,
                    PpcInstr::Fnmadds { .. } | PpcInstr::Fnmsubs { .. }
                ));
                let flags = subtract_b | (negate_res << 1);
                let helper = self
                    .fp_helpers
                    .single_mul_add
                    .expect("single_mul_add helper missing");
                self.emit_fp_helper_op(index, pc, word, frt, rc, |e| {
                    e.get_fpr(fra);
                    e.get_fpr(frc);
                    e.get_fpr(frb);
                    e.get_fpscr();
                    e.f.i32_const(flags).call(helper);
                });
            }
            PpcInstr::Frsp { frt, frb, rc } => {
                let helper = self.fp_helpers.frsp.expect("frsp helper missing");
                self.emit_fp_helper_op(index, pc, word, frt, rc, |e| {
                    e.get_fpr(frb);
                    e.get_fpscr();
                    e.f.call(helper);
                });
            }
            // Double-precision floating-point binary arithmetic.
            PpcInstr::Fadd { frt, fra, frb, rc }
            | PpcInstr::Fsub { frt, fra, frb, rc }
            | PpcInstr::Fdiv { frt, fra, frb, rc }
            | PpcInstr::Fmul {
                frt,
                fra,
                frc: frb,
                rc,
            } => {
                let op = match instr {
                    PpcInstr::Fadd { .. } => 0,
                    PpcInstr::Fsub { .. } => 1,
                    PpcInstr::Fmul { .. } => 2,
                    _ => 3,
                };
                let helper = self
                    .fp_helpers
                    .double_binary
                    .expect("double_binary helper missing");
                self.emit_fp_helper_op(index, pc, word, frt, rc, |e| {
                    e.get_fpr(fra);
                    e.get_fpr(frb);
                    e.get_fpscr();
                    e.f.i32_const(op).call(helper);
                });
            }
            // Floating-point to integer conversions.
            PpcInstr::Fctiw { frt, frb, rc } | PpcInstr::Fctiwz { frt, frb, rc } => {
                let toward_zero = i32::from(matches!(instr, PpcInstr::Fctiwz { .. }));
                let helper = self.fp_helpers.fctiw.expect("fctiw helper missing");
                self.emit_fp_helper_op(index, pc, word, frt, rc, |e| {
                    e.get_fpr(frb);
                    e.get_fpscr();
                    e.f.i32_const(toward_zero).call(helper);
                });
            }
            _ => {
                self.pc_written = prev_pc_written;
                return false;
            }
        }
        self.pending_cycles += 1;
        true
    }

    fn emit_block_body(
        &mut self,
        start_pc: u32,
        words: &[u32],
        successors: &[(usize, u32, u32)],
        multi_block: bool,
    ) {
        self.pending_cycles = 0;
        self.pc_written = false;
        self.may_change_code = false;
        self.fp_available = false;

        for (offset, &word) in words.iter().enumerate() {
            let pc = start_pc.wrapping_add(offset as u32 * 4);
            if !self.inline_instr(offset as u32, pc, word) {
                self.emit_step_fallback(offset as u32, pc, word);
            }
        }

        self.flush_time_base();
        let len = words.len() as u32;
        if !self.pc_written {
            self.f
                .i32_const(start_pc.wrapping_add(len * 4) as i32)
                .local_set(L_NEXT_PC);
        }
        self.f
            .local_get(L_DONE)
            .i32_const(len as i32)
            .i32_add()
            .local_tee(L_DONE)
            .local_set(L_RET);

        if successors.is_empty() {
            self.br_exit();
            return;
        }

        if self.may_change_code {
            self.f
                .local_get(L_CTX)
                .i32_load(memarg(WasmExecCtx::OFF_CALLED_MEMORY, 2))
                .if_(BlockType::Empty);
            self.extra_depth += 1;
            self.f
                .local_get(L_CTX)
                .call(FN_CODE_CHANGED)
                .if_(BlockType::Empty);
            self.extra_depth += 1;
            self.br_exit();
            self.extra_depth -= 1;
            self.f.end();
            self.extra_depth -= 1;
            self.f.end();
        }

        // Compute `u64(done)` into `L_TMP64` once for successor budget checks.
        self.f
            .local_get(L_DONE)
            .i64_extend_i32_u()
            .local_set(L_TMP64);
        for &(succ_idx, succ_pc, succ_len) in successors {
            self.f
                .local_get(L_NEXT_PC)
                .i32_const(succ_pc as i32)
                .i32_eq()
                .local_get(L_TMP64)
                .i64_const(i64::from(succ_len))
                .i64_add()
                .local_get(L_BUDGET)
                .i64_le_u()
                .i32_and()
                .if_(BlockType::Empty);
            self.extra_depth += 1;
            if multi_block {
                self.f.i32_const(succ_idx as i32).local_set(L_BLOCK_ID);
            }
            self.br_dispatch();
            self.extra_depth -= 1;
            self.f.end();
        }
        self.br_exit();
    }
}

/// Compile a region of PowerPC basic blocks into a WebAssembly module.
///
/// The emitted module imports linear memory and runtime helpers from `"env"`
/// and exports `run(state: i32, ctx: i32) -> i32`.
///
/// Returns `None` if `spec` is empty or contains an empty block.
pub fn compile_region(spec: &RegionSpec, emulate_data: bool) -> Option<Vec<u8>> {
    if spec.is_empty() || spec.iter().any(|(_, words, _)| words.is_empty()) {
        return None;
    }

    let mut usage = RegUsage::default();
    for (_, words, _) in spec {
        for &word in words {
            usage.scan_instr(word);
        }
    }
    let regs = RegMap::from_usage(&usage);

    let mut types = TypeSection::new();
    // Type 0: run(state: i32, ctx: i32) -> i32
    types
        .ty()
        .function([ValType::I32, ValType::I32], [ValType::I32]);
    // Type 1: lbz/lhz/lha/lwz/step(ctx: i32, a: i32, b: i32) -> i64
    types
        .ty()
        .function([ValType::I32, ValType::I32, ValType::I32], [ValType::I64]);
    // Type 2: stb/sth/stw(ctx: i32, ea: i32, val: i32, pc: i32) -> i64
    types.ty().function(
        [ValType::I32, ValType::I32, ValType::I32, ValType::I32],
        [ValType::I64],
    );
    // Type 3: code_changed(ctx: i32) -> i32
    types.ty().function([ValType::I32], [ValType::I32]);

    let (fp_helpers, fp_func_type_indices) =
        plan_fp_helpers(usage.fp_helpers, &mut types, 4, FN_RUN + 1);
    let fp_globals = build_fp_globals(usage.fp_helpers);

    let mut imports = ImportSection::new();
    imports.import(
        "env",
        "memory",
        MemoryType {
            minimum: 1,
            maximum: None,
            memory64: false,
            shared: false,
            page_size_log2: None,
        },
    );
    imports.import("env", "lbz", EntityType::Function(1));
    imports.import("env", "lhz", EntityType::Function(1));
    imports.import("env", "lha", EntityType::Function(1));
    imports.import("env", "lwz", EntityType::Function(1));
    imports.import("env", "stb", EntityType::Function(2));
    imports.import("env", "sth", EntityType::Function(2));
    imports.import("env", "stw", EntityType::Function(2));
    imports.import("env", "step", EntityType::Function(1));
    imports.import("env", "code_changed", EntityType::Function(3));

    let mut functions = FunctionSection::new();
    functions.function(0);
    for ty_idx in fp_func_type_indices {
        functions.function(ty_idx);
    }

    let mut exports = ExportSection::new();
    exports.export("run", ExportKind::Func, FN_RUN);

    // Fixed scratch locals: 9 i32 (indices 2..11), 3 i64 (indices 11..14),
    // followed by cached i32 register locals and optional i64 FPR locals.
    let mut locals = vec![(9u32, ValType::I32), (3u32, ValType::I64)];
    if regs.total_i32_reg_locals > 0 {
        locals.push((regs.total_i32_reg_locals, ValType::I32));
    }
    if regs.total_i64_reg_locals > 0 {
        locals.push((regs.total_i64_reg_locals, ValType::I64));
    }

    let mut func = Function::new(locals);
    let mut emitter = Emitter {
        f: func.instructions(),
        regs: &regs,
        fp_helpers,
        emulate_data,
        pending_cycles: 0,
        pc_written: false,
        may_change_code: false,
        fp_available: false,
        exit_depth: 0,
        dispatch_depth: None,
        extra_depth: 0,
    };

    // Load budget and ensure the entry block fits before modifying any state.
    let entry_len = spec[0].1.len() as u64;
    emitter
        .f
        .local_get(L_CTX)
        .i64_load(memarg(WasmExecCtx::OFF_BUDGET, 3))
        .local_tee(L_BUDGET)
        .i64_const(entry_len as i64)
        .i64_lt_u()
        .if_(BlockType::Empty)
        .i32_const(0)
        .return_()
        .end();

    // Load TLB pointer, time_base, and cached architectural registers once.
    emitter
        .f
        .local_get(L_CTX)
        .i32_load(memarg(WasmExecCtx::OFF_TLB_PTR, 2))
        .local_set(L_TLB_PTR)
        .local_get(L_STATE)
        .i64_load(memarg(WasmCpuState::OFF_TIME_BASE, 3))
        .local_set(L_TIME_BASE);
    emitter.load_cached_regs();

    let n = spec.len();
    let single_self_loop = n == 1 && !spec[0].2.is_empty();

    // Outer `$exit_flush` block.
    emitter.f.block(BlockType::Empty);

    if n == 1 && !single_self_loop {
        emitter.exit_depth = 0;
        emitter.dispatch_depth = None;
        let (pc, words, _) = &spec[0];
        emitter.emit_block_body(*pc, words, &[], false);
    } else if single_self_loop {
        emitter.f.loop_(BlockType::Empty);
        emitter.exit_depth = 1;
        emitter.dispatch_depth = Some(0);
        let (pc, words, succs) = &spec[0];
        let succ_info: Vec<(usize, u32, u32)> = succs
            .iter()
            .filter_map(|&idx| spec.get(idx).map(|(p, w, _)| (idx, *p, w.len() as u32)))
            .collect();
        emitter.emit_block_body(*pc, words, &succ_info, false);
        emitter.f.end(); // end loop
    } else {
        // Multi-block structured dispatch:
        //   block $exit_flush
        //     loop $dispatch
        //       block $after_all
        //         block $case_{n-1} ... block $case_0
        //           local.get $block_id
        //           br_table 0 1 ... n-1 n
        //         end ;; body 0 (dispatch = n, exit = n + 1)
        //         ...
        //       end ;; $after_all
        //       br 1 ;; $exit_flush
        //     end ;; $dispatch
        //   end ;; $exit_flush
        emitter.f.i32_const(0).local_set(L_BLOCK_ID);
        emitter.f.loop_(BlockType::Empty); // $dispatch
        emitter.f.block(BlockType::Empty); // $after_all
        for _ in 0..n {
            emitter.f.block(BlockType::Empty); // $case_{n-1} .. $case_0
        }
        let targets: Vec<u32> = (0..n as u32).collect();
        emitter.f.local_get(L_BLOCK_ID).br_table(targets, n as u32);

        for (k, (pc, words, succs)) in spec.iter().enumerate() {
            emitter.f.end(); // close $case_k
            emitter.dispatch_depth = Some((n - k) as u32);
            emitter.exit_depth = (n - k + 1) as u32;
            let succ_info: Vec<(usize, u32, u32)> = succs
                .iter()
                .filter_map(|&idx| spec.get(idx).map(|(p, w, _)| (idx, *p, w.len() as u32)))
                .collect();
            emitter.emit_block_body(*pc, words, &succ_info, true);
        }
        emitter.f.end(); // close $after_all
        emitter.f.br(1); // break out of $exit_flush
        emitter.f.end(); // close $dispatch
    }

    // End `$exit_flush`: flush modified registers, time_base, and pc.
    emitter.f.end();
    emitter.store_written_regs();
    emitter
        .f
        .local_get(L_STATE)
        .local_get(L_TIME_BASE)
        .i64_store(memarg(WasmCpuState::OFF_TIME_BASE, 3))
        .local_get(L_STATE)
        .local_get(L_NEXT_PC)
        .i32_store(memarg(WasmCpuState::OFF_PC, 2))
        .local_get(L_RET)
        .end();

    let mut codes = CodeSection::new();
    codes.function(&func);
    for helper_fn in emit_fp_helper_functions(fp_helpers) {
        codes.function(&helper_fn);
    }

    let mut module = Module::new();
    module.section(&types);
    module.section(&imports);
    module.section(&functions);
    if let Some(globals) = fp_globals {
        module.section(&globals);
    }
    module.section(&exports);
    module.section(&codes);
    Some(module.finish())
}
