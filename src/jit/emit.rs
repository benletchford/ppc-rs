//! CLIF generation for basic blocks and regions.
//!
//! Registers live in the `PpcCpu` struct; the block receives `(cpu, ctx)` and
//! reads/writes them with plain loads and stores (write-through, with a small
//! per-block value cache that is dropped whenever a helper might have changed
//! architectural state).
//!
//! Bookkeeping the interpreter does per instruction is batched:
//!
//! * `time_base` is advanced once per run of inline instructions
//!   (`pending_cycles`), flushed before any helper that reads it or at block exit.
//! * `cpu.pc` is written only at block exit (or by helpers), tracked by
//!   `pc_in_sync`.

use std::mem::offset_of;

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{
    AbiParam, Block, BlockArg, InstBuilder, MemFlags, SigRef, Signature, SourceLoc, Type, Value,
    types,
};
use cranelift_codegen::isa::CallConv;
use cranelift_frontend::FunctionBuilder;

use super::helpers;
use crate::{PpcCpu, PpcInstr, decode};

// PowerPC branch-option bits (BO).
const BO_IGNORE_CTR: u8 = 0x04;
const BO_CTR_ZERO: u8 = 0x02;
const BO_IGNORE_CONDITION: u8 = 0x10;
const BO_CONDITION_TRUE: u8 = 0x08;

const CA_MASK: u32 = 1 << 29;

/// Address of a helper, for `Emitter::call`.
macro_rules! helper {
    ($name:ident) => {
        helpers::$name as *const () as usize
    };
}

#[derive(Clone, Copy)]
enum Load {
    Byte,
    Half,
    HalfAlgebraic,
    Word,
}

impl Load {
    fn size(self) -> u32 {
        match self {
            Load::Byte => 1,
            Load::Half | Load::HalfAlgebraic => 2,
            Load::Word => 4,
        }
    }

    fn helper(self) -> usize {
        match self {
            Load::Byte => helper!(lbz),
            Load::Half => helper!(lhz),
            Load::HalfAlgebraic => helper!(lha),
            Load::Word => helper!(lwz),
        }
    }
}

#[derive(Clone, Copy)]
enum FpAccess {
    LoadSingle,
    LoadDouble,
    StoreSingle,
    StoreDouble,
}

impl FpAccess {
    fn size(self) -> u32 {
        match self {
            FpAccess::LoadSingle | FpAccess::StoreSingle => 4,
            FpAccess::LoadDouble | FpAccess::StoreDouble => 8,
        }
    }

    fn is_write(self) -> bool {
        matches!(self, FpAccess::StoreSingle | FpAccess::StoreDouble)
    }

    fn helper(self) -> usize {
        match self {
            FpAccess::LoadSingle => helper!(lfs),
            FpAccess::LoadDouble => helper!(lfd),
            FpAccess::StoreSingle => helper!(stfs),
            FpAccess::StoreDouble => helper!(stfd),
        }
    }
}

#[derive(Clone, Copy)]
enum Special {
    Cr,
    Lr,
    Ctr,
    Xer,
}

impl Special {
    fn offset(self) -> i32 {
        (match self {
            Special::Cr => offset_of!(PpcCpu, cr),
            Special::Lr => offset_of!(PpcCpu, lr),
            Special::Ctr => offset_of!(PpcCpu, ctr),
            Special::Xer => offset_of!(PpcCpu, xer),
        }) as i32
    }

    fn slot(self) -> usize {
        self as usize
    }
}

struct Emitter<'a, 'f> {
    b: &'a mut FunctionBuilder<'f>,
    cpu: Value,
    ctx: Value,
    tlb: Value,
    ptr: Type,
    sig3: SigRef,
    sig4: SigRef,
    sig1: SigRef,
    gpr: [Option<Value>; 32],
    special: [Option<Value>; 4],
    /// Whether `MSR[FP]` has already been verified enabled in the current block.
    fp_available: bool,
    pending_cycles: u32,
    pc_in_sync: bool,
    /// `cpu.pc` as last written by a branch in this block, if any.
    next_pc: Option<Value>,
    /// Instructions completed by earlier blocks of the region.
    done: Value,
    may_change_code: bool,
    /// Compiling for `PpcAlignmentPolicy::EmulateData`; see `direct_access_fits`.
    emulate_data: bool,
    fault: Block,
    normal_exit: Block,
    /// `(exit block, pending cycles, instruction index, prior completed count)`.
    fault_exits: Vec<(Block, u32, u32, Value)>,
}

/// One block of a region: its guest code and the region blocks it may be
/// followed by (indices into the region).
pub(super) struct RegionBlock<'a> {
    pub(super) pc: u32,
    pub(super) words: &'a [u32],
    pub(super) successors: Vec<usize>,
}

/// Build the function for one block.
pub(super) fn build(
    b: &mut FunctionBuilder<'_>,
    call_conv: CallConv,
    ptr: Type,
    start_pc: u32,
    words: &[u32],
    emulate_data: bool,
) {
    let block = RegionBlock {
        pc: start_pc,
        words,
        successors: Vec::new(),
    };
    build_region(
        b,
        call_conv,
        ptr,
        std::slice::from_ref(&block),
        emulate_data,
    );
}

/// Build one function for a region of blocks. Control enters at the first
/// block; at the end of each block it continues directly into a successor
/// whose start matches the new `pc` (while the cycle budget in
/// [`JitCtx::budget`](super::JitCtx) allows and, after a block that may have
/// changed code mappings, the code epoch is unchanged) and otherwise returns the
/// instructions completed so far. Faults return the same count plus
/// [`STOPPED`](super::STOPPED), exactly like a single block.
pub(super) fn build_region(
    b: &mut FunctionBuilder<'_>,
    call_conv: CallConv,
    ptr: Type,
    blocks: &[RegionBlock<'_>],
    emulate_data: bool,
) {
    let entry = b.create_block();
    b.switch_to_block(entry);
    b.append_block_params_for_function_params(entry);
    let [cpu, ctx] = b.block_params(entry).try_into().unwrap();
    let fault = b.create_block();
    b.append_block_param(fault, types::I32);
    b.set_cold_block(fault);
    let normal_exit = b.create_block();
    b.append_block_param(normal_exit, types::I32);

    let mut sig = |params: usize| {
        let mut signature = Signature::new(call_conv);
        signature.params.push(AbiParam::new(ptr));
        for _ in 1..params {
            signature.params.push(AbiParam::new(types::I32));
        }
        signature.returns.push(AbiParam::new(types::I64));
        b.import_signature(signature)
    };
    let (sig1, sig3, sig4) = (sig(1), sig(3), sig(4));

    let tlb = b.ins().load(
        ptr,
        MemFlags::trusted(),
        ctx,
        std::mem::offset_of!(super::JitCtx, tlb) as i32,
    );
    let has_edges = blocks.iter().any(|block| !block.successors.is_empty());
    let budget = has_edges.then(|| {
        b.ins().load(
            types::I64,
            MemFlags::trusted(),
            ctx,
            std::mem::offset_of!(super::JitCtx, budget) as i32,
        )
    });
    // The first block is emitted inline in the entry block unless another
    // block of the region jumps back to it.
    let targeted: Vec<bool> = (0..blocks.len())
        .map(|index| blocks.iter().any(|block| block.successors.contains(&index)))
        .collect();
    let heads: Vec<Option<Block>> = targeted
        .iter()
        .enumerate()
        .map(|(index, &targeted)| {
            (index > 0 || targeted).then(|| {
                let head = b.create_block();
                b.append_block_param(head, types::I32);
                head
            })
        })
        .collect();
    let zero = b.ins().iconst(types::I32, 0);
    if let Some(head) = heads[0] {
        b.ins().jump(head, &[BlockArg::Value(zero)]);
    }

    let mut e = Emitter {
        b,
        cpu,
        ctx,
        tlb,
        ptr,
        sig3,
        sig4,
        sig1,
        gpr: [None; 32],
        special: [None; 4],
        fp_available: false,
        pending_cycles: 0,
        pc_in_sync: true,
        next_pc: None,
        done: zero,
        may_change_code: false,
        fault,
        normal_exit,
        fault_exits: Vec::new(),
        emulate_data,
    };
    let mut line = 1;
    for (index, block) in blocks.iter().enumerate() {
        if let Some(head) = heads[index] {
            e.b.switch_to_block(head);
            e.done = e.b.block_params(head)[0];
        }
        e.invalidate();
        e.pending_cycles = 0;
        e.pc_in_sync = true;
        e.next_pc = None;
        e.may_change_code = false;
        for (offset, &word) in block.words.iter().enumerate() {
            let pc = block.pc.wrapping_add(offset as u32 * 4);
            e.b.set_srcloc(SourceLoc::new(line));
            line += 1;
            if !e.inline(offset as u32, pc, word) {
                e.step(offset as u32, pc, word);
            }
        }
        e.b.set_srcloc(SourceLoc::default());
        let successors: Vec<(u32, u32, Block)> = block
            .successors
            .iter()
            .map(|&next| {
                let target = &blocks[next];
                (target.pc, target.words.len() as u32, heads[next].unwrap())
            })
            .collect();
        e.end_block(block.pc, block.words.len() as u32, &successors, budget);
    }
    e.finish();
}

impl Emitter<'_, '_> {
    // ---- plumbing -------------------------------------------------------

    fn flags() -> MemFlags {
        MemFlags::trusted()
    }

    /// `hit` narrowed to accesses of `size` bytes at `ea` that may use a
    /// direct-table pointer. Under `Trap`, as before, a naturally aligned one
    /// (which also stays within its page); under `EmulateData`, which lets
    /// the helper take misaligned accesses too, any one that ends within its
    /// page. The policy is fixed when the engine is made, so this costs the
    /// same one mask and comparison either way.
    fn direct_access_fits(&mut self, ea: Value, size: u32, hit: Value) -> Value {
        let fits = if self.emulate_data {
            let page_bytes = 1u32 << super::direct::DIRECT_PAGE_SHIFT;
            let within = self.b.ins().band_imm(ea, i64::from(page_bytes - 1));
            self.b.ins().icmp_imm(
                IntCC::UnsignedLessThanOrEqual,
                within,
                i64::from(page_bytes - size),
            )
        } else {
            let low = self.b.ins().band_imm(ea, i64::from(size - 1));
            self.b.ins().icmp_imm(IntCC::Equal, low, 0)
        };
        self.b.ins().band(hit, fits)
    }

    fn c32(&mut self, value: u32) -> Value {
        self.b.ins().iconst(types::I32, i64::from(value as i32))
    }

    fn gpr_offset(register: u8) -> i32 {
        (offset_of!(PpcCpu, gpr) + 4 * usize::from(register)) as i32
    }

    fn fpr_offset(register: u8) -> i32 {
        (offset_of!(PpcCpu, fpr) + 8 * usize::from(register)) as i32
    }

    fn get(&mut self, register: u8) -> Value {
        if let Some(value) = self.gpr[usize::from(register)] {
            return value;
        }
        let value = self.b.ins().load(
            types::I32,
            Self::flags(),
            self.cpu,
            Self::gpr_offset(register),
        );
        self.gpr[usize::from(register)] = Some(value);
        value
    }

    fn set(&mut self, register: u8, value: Value) {
        self.b
            .ins()
            .store(Self::flags(), value, self.cpu, Self::gpr_offset(register));
        self.gpr[usize::from(register)] = Some(value);
    }

    fn sp(&mut self, special: Special) -> Value {
        if let Some(value) = self.special[special.slot()] {
            return value;
        }
        let value = self
            .b
            .ins()
            .load(types::I32, Self::flags(), self.cpu, special.offset());
        self.special[special.slot()] = Some(value);
        value
    }

    fn set_sp(&mut self, special: Special, value: Value) {
        self.b
            .ins()
            .store(Self::flags(), value, self.cpu, special.offset());
        self.special[special.slot()] = Some(value);
    }

    fn set_pc(&mut self, value: Value) {
        self.b.ins().store(
            Self::flags(),
            value,
            self.cpu,
            offset_of!(PpcCpu, pc) as i32,
        );
    }

    fn invalidate(&mut self) {
        self.gpr = [None; 32];
        self.special = [None; 4];
        self.fp_available = false;
    }

    /// Ensure `MSR[FP]` is set before an inline FP instruction, caching the
    /// proven availability for the rest of the current basic block.
    fn ensure_fp_available(&mut self, index: u32, pc: u32) {
        if self.fp_available {
            return;
        }
        let msr = self.b.ins().load(
            types::I32,
            Self::flags(),
            self.cpu,
            offset_of!(PpcCpu, msr) as i32,
        );
        let fp = self
            .b
            .ins()
            .band_imm(msr, i64::from(crate::PPC_MSR_FP_AVAILABLE_MASK));
        let ok = self.b.create_block();
        let fault = self.b.create_block();
        self.b.set_cold_block(fault);
        self.b.ins().brif(fp, ok, &[], fault, &[]);

        self.b.switch_to_block(fault);
        let zero = self.c32(0);
        let pc_value = self.c32(pc);
        let result = self.call(helper!(fp_unavailable), false, &[zero, pc_value]);
        self.check_fault(result, index);
        self.b.ins().jump(ok, &[]);

        self.b.switch_to_block(ok);
        self.fp_available = true;
    }

    fn flush_time_base(&mut self) {
        if self.pending_cycles == 0 {
            return;
        }
        let offset = offset_of!(PpcCpu, time_base) as i32;
        let current = self
            .b
            .ins()
            .load(types::I64, Self::flags(), self.cpu, offset);
        let next = self
            .b
            .ins()
            .iadd_imm(current, i64::from(self.pending_cycles));
        self.b.ins().store(Self::flags(), next, self.cpu, offset);
        self.pending_cycles = 0;
    }

    fn call(&mut self, helper: usize, four: bool, args: &[Value]) -> Value {
        let callee = self.b.ins().iconst(self.ptr, helper as i64);
        let signature = if four { self.sig4 } else { self.sig3 };
        let mut all = Vec::with_capacity(args.len() + 1);
        all.push(self.ctx);
        all.extend_from_slice(args);
        let call = self.b.ins().call_indirect(signature, callee, &all);
        self.b.inst_results(call)[0]
    }

    /// Branch to a cold fault exit, flushing pending time-base increments there.
    fn check_fault(&mut self, result: Value, index: u32) {
        let tramp = self.b.create_block();
        self.b.set_cold_block(tramp);
        let next = self.b.create_block();
        let faulted = self.b.ins().ushr_imm(result, i64::from(helpers::FAULT_BIT));
        self.b.ins().brif(faulted, tramp, &[], next, &[]);
        self.fault_exits
            .push((tramp, self.pending_cycles, index, self.done));
        self.b.switch_to_block(next);
    }

    /// End the current block: continue into the successor (`(pc, len,
    /// head)`) matching the new `pc` if the budget allows, else return the
    /// instructions completed so far.
    fn end_block(
        &mut self,
        start_pc: u32,
        len: u32,
        successors: &[(u32, u32, Block)],
        budget: Option<Value>,
    ) {
        self.flush_time_base();
        let next_pc = if self.pc_in_sync {
            self.next_pc
        } else {
            let next = self.c32(start_pc.wrapping_add(len * 4));
            self.set_pc(next);
            Some(next)
        };
        let total = self.b.ins().iadd_imm(self.done, i64::from(len));
        let Some(budget) = budget.filter(|_| !successors.is_empty()) else {
            self.b
                .ins()
                .jump(self.normal_exit, &[BlockArg::Value(total)]);
            return;
        };
        let next_pc = next_pc.unwrap_or_else(|| {
            self.b.ins().load(
                types::I32,
                Self::flags(),
                self.cpu,
                offset_of!(PpcCpu, pc) as i32,
            )
        });
        let exit = self.b.create_block();
        if self.may_change_code {
            // A callback may have changed code later blocks were built from.
            // Only a helper that called into the memory can have: skip the
            // check when none has since the last one.
            let check = self.b.create_block();
            let same = self.b.create_block();
            let called = self.b.ins().load(
                types::I32,
                Self::flags(),
                self.ctx,
                offset_of!(super::JitCtx, called_memory) as i32,
            );
            self.b.ins().brif(called, check, &[], same, &[]);
            self.b.switch_to_block(check);
            let callee = self
                .b
                .ins()
                .iconst(self.ptr, helpers::code_changed as *const () as i64);
            let call = self.b.ins().call_indirect(self.sig1, callee, &[self.ctx]);
            let changed = self.b.inst_results(call)[0];
            self.b.ins().brif(changed, exit, &[], same, &[]);

            self.b.switch_to_block(same);
        }
        let total64 = self.b.ins().uextend(types::I64, total);
        for &(pc, len, head) in successors {
            let after = self.b.ins().iadd_imm(total64, i64::from(len));
            let fits = self
                .b
                .ins()
                .icmp(IntCC::UnsignedLessThanOrEqual, after, budget);
            let matches = self
                .b
                .ins()
                .icmp_imm(IntCC::Equal, next_pc, i64::from(pc as i32));
            let go = self.b.ins().band(fits, matches);
            let otherwise = self.b.create_block();
            self.b
                .ins()
                .brif(go, head, &[BlockArg::Value(total)], otherwise, &[]);
            self.b.switch_to_block(otherwise);
        }
        self.b.ins().jump(exit, &[]);
        self.b.switch_to_block(exit);
        self.b
            .ins()
            .jump(self.normal_exit, &[BlockArg::Value(total)]);
    }

    /// Emit the normal return and cold fault exits shared by every block.
    fn finish(mut self) {
        self.b.switch_to_block(self.normal_exit);
        let completed = self.b.block_params(self.normal_exit)[0];
        self.b.ins().return_(&[completed]);
        for (tramp, pending_cycles, index, done) in std::mem::take(&mut self.fault_exits) {
            self.b.switch_to_block(tramp);
            self.pending_cycles = pending_cycles;
            self.flush_time_base();
            let completed = self.b.ins().iadd_imm(done, i64::from(index));
            self.b.ins().jump(self.fault, &[BlockArg::Value(completed)]);
        }
        self.b.switch_to_block(self.fault);
        let completed = self.b.block_params(self.fault)[0];
        let stopped = self
            .b
            .ins()
            .bor_imm(completed, i64::from(super::STOPPED as i32));
        self.b.ins().return_(&[stopped]);
    }

    // ---- catch-all ------------------------------------------------------

    fn step(&mut self, index: u32, pc: u32, word: u32) {
        self.flush_time_base();
        let word_value = self.c32(word);
        let pc_value = self.c32(pc);
        let result = self.call(
            helpers::step as *const () as usize,
            false,
            &[word_value, pc_value],
        );
        self.check_fault(result, index);
        self.invalidate();
        self.pc_in_sync = true;
        self.next_pc = None;
        self.may_change_code = true;
    }

    // ---- flags ----------------------------------------------------------

    /// `nibble = LT/GT/EQ || XER.SO`.
    fn compare_nibble(&mut self, lt: Value, gt: Value) -> Value {
        let (eight, four, two) = (self.c32(8), self.c32(4), self.c32(2));
        let not_lt = self.b.ins().select(gt, four, two);
        let ordering = self.b.ins().select(lt, eight, not_lt);
        let xer = self.sp(Special::Xer);
        let so = self.b.ins().ushr_imm(xer, 31);
        self.b.ins().bor(ordering, so)
    }

    fn set_cr_field(&mut self, field: u8, nibble: Value) {
        let shift = 28 - 4 * u32::from(field);
        let cr = self.sp(Special::Cr);
        let kept = self
            .b
            .ins()
            .band_imm(cr, i64::from((!(0xfu32 << shift)) as i32));
        let placed = if shift == 0 {
            nibble
        } else {
            self.b.ins().ishl_imm(nibble, i64::from(shift))
        };
        let merged = self.b.ins().bor(kept, placed);
        self.set_sp(Special::Cr, merged);
    }

    fn cr0_from(&mut self, result: Value) {
        let lt = self.b.ins().icmp_imm(IntCC::SignedLessThan, result, 0);
        let gt = self.b.ins().icmp_imm(IntCC::SignedGreaterThan, result, 0);
        let nibble = self.compare_nibble(lt, gt);
        self.set_cr_field(0, nibble);
    }

    fn set_ca(&mut self, carry: Value) {
        let xer = self.sp(Special::Xer);
        let cleared = self.b.ins().band_imm(xer, i64::from((!CA_MASK) as i32));
        let bit = self.b.ins().uextend(types::I32, carry);
        let placed = self.b.ins().ishl_imm(bit, 29);
        let merged = self.b.ins().bor(cleared, placed);
        self.set_sp(Special::Xer, merged);
    }

    fn xer_ca(&mut self) -> Value {
        let xer = self.sp(Special::Xer);
        let shifted = self.b.ins().ushr_imm(xer, 29);
        self.b.ins().band_imm(shifted, 1)
    }

    fn cr_bit(&mut self, cr: Value, bit: u8) -> Value {
        let shift = 31 - u32::from(bit);
        let shifted = if shift == 0 {
            cr
        } else {
            self.b.ins().ushr_imm(cr, i64::from(shift))
        };
        self.b.ins().band_imm(shifted, 1)
    }

    fn cr_logical(
        &mut self,
        bt: u8,
        ba: u8,
        bb: u8,
        op: impl FnOnce(&mut FunctionBuilder<'_>, Value, Value) -> Value,
    ) {
        let cr = self.sp(Special::Cr);
        let a = self.cr_bit(cr, ba);
        let b = self.cr_bit(cr, bb);
        let raw = op(self.b, a, b);
        let bit = self.b.ins().band_imm(raw, 1);
        let shift = 31 - u32::from(bt);
        let kept = self
            .b
            .ins()
            .band_imm(cr, i64::from((!(1u32 << shift)) as i32));
        let placed = if shift == 0 {
            bit
        } else {
            self.b.ins().ishl_imm(bit, i64::from(shift))
        };
        let merged = self.b.ins().bor(kept, placed);
        self.set_sp(Special::Cr, merged);
    }

    fn record(&mut self, rc: bool, result: Value) {
        if rc {
            self.cr0_from(result);
        }
    }

    // ---- branches -------------------------------------------------------

    /// Evaluate BO/BI; `None` means "always taken". Mirrors
    /// `evaluate_branch_condition` including the CTR side effect.
    fn branch_taken(&mut self, bo: u8, bi: u8) -> Option<Value> {
        let mut taken: Option<Value> = None;
        if bo & BO_IGNORE_CTR == 0 {
            let ctr = self.sp(Special::Ctr);
            let decremented = self.b.ins().iadd_imm(ctr, -1);
            self.set_sp(Special::Ctr, decremented);
            let cc = if bo & BO_CTR_ZERO != 0 {
                IntCC::Equal
            } else {
                IntCC::NotEqual
            };
            taken = Some(self.b.ins().icmp_imm(cc, decremented, 0));
        }
        if bo & BO_IGNORE_CONDITION == 0 {
            let cr = self.sp(Special::Cr);
            let shifted = self.b.ins().ushr_imm(cr, i64::from(31 - u32::from(bi)));
            let bit = self.b.ins().band_imm(shifted, 1);
            let cc = if bo & BO_CONDITION_TRUE != 0 {
                IntCC::NotEqual
            } else {
                IntCC::Equal
            };
            let cond = self.b.ins().icmp_imm(cc, bit, 0);
            taken = Some(match taken {
                Some(ctr_ok) => self.b.ins().band(ctr_ok, cond),
                None => cond,
            });
        }
        taken
    }

    /// Finish a branch: write LR (if `lk`) and `cpu.pc`.
    fn finish_branch(&mut self, pc: u32, taken: Option<Value>, target: Value, lk: bool) {
        let fallthrough = self.c32(pc.wrapping_add(4));
        let next = match taken {
            Some(taken) => self.b.ins().select(taken, target, fallthrough),
            None => target,
        };
        if lk {
            self.set_sp(Special::Lr, fallthrough);
        }
        self.set_pc(next);
        self.pc_in_sync = true;
        self.next_pc = Some(next);
    }

    // ---- memory ---------------------------------------------------------

    /// Emit the inline direct-TLB hit check for a `size`-byte load or store at
    /// `ea`, switch into the fast-path block, and return `(host_address, slow_block)`.
    /// When `check_alignment` is `false` (used by byte-string `lswi`/`stswi`),
    /// the fast path checks only that all `size` bytes fit in one 4 KiB page.
    fn emit_direct_tlb_fast_address_checked(
        &mut self,
        ea: Value,
        size: u32,
        is_write: bool,
        check_alignment: bool,
    ) -> (Value, Block) {
        use super::direct::{DIRECT_ENTRIES, DIRECT_PAGE_SHIFT, DirectTlb};
        let fast = self.b.create_block();
        let slow = self.b.create_block();
        let (tags_offset, bases_offset) = if is_write {
            (
                offset_of!(DirectTlb, write_tags) as i32,
                offset_of!(DirectTlb, write_bases) as i32,
            )
        } else {
            (
                offset_of!(DirectTlb, tags) as i32,
                offset_of!(DirectTlb, bases) as i32,
            )
        };

        // An access to a page in the direct table that fits there (see
        // `direct_access_fits`) touches host memory directly; anything else
        // calls the helper, which may fill the table.
        let page = self.b.ins().ushr_imm(ea, i64::from(DIRECT_PAGE_SHIFT));
        let slot = self.b.ins().band_imm(page, (DIRECT_ENTRIES - 1) as i64);
        let slot = self.b.ins().uextend(self.ptr, slot);
        let tlb = self.tlb;
        let tag_offset = self.b.ins().ishl_imm(slot, 2);
        let tag_address = self.b.ins().iadd(tlb, tag_offset);
        let tag = self
            .b
            .ins()
            .load(types::I32, Self::flags(), tag_address, tags_offset);
        let wanted = self.b.ins().iadd_imm(page, 1);
        let mut hit = self.b.ins().icmp(IntCC::Equal, tag, wanted);
        if size > 1 {
            if check_alignment {
                hit = self.direct_access_fits(ea, size, hit);
            } else {
                let page_bytes = 1u32 << DIRECT_PAGE_SHIFT;
                let within = self.b.ins().band_imm(ea, i64::from(page_bytes - 1));
                let fits = self.b.ins().icmp_imm(
                    IntCC::UnsignedLessThanOrEqual,
                    within,
                    i64::from(page_bytes - size),
                );
                hit = self.b.ins().band(hit, fits);
            }
        }
        self.b.ins().brif(hit, fast, &[], slow, &[]);

        self.b.switch_to_block(fast);
        let base_offset = self
            .b
            .ins()
            .ishl_imm(slot, i64::from(self.ptr.bytes().trailing_zeros()));
        let base_address = self.b.ins().iadd(tlb, base_offset);
        let base = self
            .b
            .ins()
            .load(self.ptr, Self::flags(), base_address, bases_offset);
        let within = self
            .b
            .ins()
            .band_imm(ea, ((1u32 << DIRECT_PAGE_SHIFT) - 1) as i64);
        let within = self.b.ins().uextend(self.ptr, within);
        let address = self.b.ins().iadd(base, within);
        (address, slow)
    }

    fn emit_direct_tlb_fast_address(
        &mut self,
        ea: Value,
        size: u32,
        is_write: bool,
    ) -> (Value, Block) {
        self.emit_direct_tlb_fast_address_checked(ea, size, is_write, true)
    }

    fn load_string_imm(&mut self, index: u32, pc: u32, rt: u8, ra: u8, nb: u8) {
        let n = if nb == 0 { 32u32 } else { u32::from(nb) };
        let ea = if ra == 0 { self.c32(0) } else { self.get(ra) };
        let done = self.b.create_block();
        let (address, slow) = self.emit_direct_tlb_fast_address_checked(ea, n, false, false);
        let memory = MemFlags::new().with_notrap();
        let full_words = n / 4;
        for k in 0..full_words {
            let raw = self.b.ins().load(types::I32, memory, address, (k * 4) as i32);
            let value = self.b.ins().bswap(raw);
            let reg = (rt.wrapping_add(k as u8)) & 31;
            self.b
                .ins()
                .store(Self::flags(), value, self.cpu, Self::gpr_offset(reg));
        }
        let rem = n % 4;
        if rem != 0 {
            let off = (full_words * 4) as i32;
            let value = match rem {
                1 => {
                    let b0 = self.b.ins().uload8(types::I32, memory, address, off);
                    self.b.ins().ishl_imm(b0, 24)
                }
                2 => {
                    let raw = self.b.ins().load(types::I16, memory, address, off);
                    let swapped = self.b.ins().bswap(raw);
                    let wide = self.b.ins().uextend(types::I32, swapped);
                    self.b.ins().ishl_imm(wide, 16)
                }
                _ => {
                    let raw = self.b.ins().load(types::I16, memory, address, off);
                    let swapped = self.b.ins().bswap(raw);
                    let wide = self.b.ins().uextend(types::I32, swapped);
                    let hi = self.b.ins().ishl_imm(wide, 16);
                    let b2 = self.b.ins().uload8(types::I32, memory, address, off + 2);
                    let mid = self.b.ins().ishl_imm(b2, 8);
                    self.b.ins().bor(hi, mid)
                }
            };
            let reg = (rt.wrapping_add(full_words as u8)) & 31;
            self.b
                .ins()
                .store(Self::flags(), value, self.cpu, Self::gpr_offset(reg));
        }
        self.b.ins().jump(done, &[]);

        self.b.switch_to_block(slow);
        let packed = self.c32(u32::from(rt) | (n << 8));
        let pc_value = self.c32(pc);
        let result = self.call(helper!(lswi), true, &[ea, packed, pc_value]);
        self.check_fault(result, index);
        self.b.ins().jump(done, &[]);

        self.b.switch_to_block(done);
        self.may_change_code = true;
        let reg_count = n.div_ceil(4) as u8;
        for k in 0..reg_count {
            self.gpr[usize::from(rt.wrapping_add(k) & 31)] = None;
        }
    }

    fn store_string_imm(&mut self, index: u32, pc: u32, rs: u8, ra: u8, nb: u8) {
        let n = if nb == 0 { 32u32 } else { u32::from(nb) };
        let ea = if ra == 0 { self.c32(0) } else { self.get(ra) };
        let reg_count = n.div_ceil(4) as u8;
        let mut values = [ea; 8];
        for k in 0..reg_count {
            values[usize::from(k)] = self.get(rs.wrapping_add(k) & 31);
        }
        let done = self.b.create_block();
        let (address, slow) = self.emit_direct_tlb_fast_address_checked(ea, n, true, false);
        let memory = MemFlags::new().with_notrap();
        let full_words = n / 4;
        for k in 0..full_words {
            let swapped = self.b.ins().bswap(values[k as usize]);
            self.b
                .ins()
                .store(memory, swapped, address, (k * 4) as i32);
        }
        let rem = n % 4;
        if rem != 0 {
            let off = (full_words * 4) as i32;
            let v = values[full_words as usize];
            match rem {
                1 => {
                    let b0 = self.b.ins().ushr_imm(v, 24);
                    self.b.ins().istore8(memory, b0, address, off);
                }
                2 => {
                    let h = self.b.ins().ushr_imm(v, 16);
                    let h16 = self.b.ins().ireduce(types::I16, h);
                    let swapped = self.b.ins().bswap(h16);
                    self.b.ins().store(memory, swapped, address, off);
                }
                _ => {
                    let h = self.b.ins().ushr_imm(v, 16);
                    let h16 = self.b.ins().ireduce(types::I16, h);
                    let swapped = self.b.ins().bswap(h16);
                    self.b.ins().store(memory, swapped, address, off);
                    let b2 = self.b.ins().ushr_imm(v, 8);
                    self.b.ins().istore8(memory, b2, address, off + 2);
                }
            }
        }
        self.b.ins().jump(done, &[]);

        self.b.switch_to_block(slow);
        let packed = self.c32(u32::from(rs) | (n << 8));
        let pc_value = self.c32(pc);
        let result = self.call(helper!(stswi), true, &[ea, packed, pc_value]);
        self.check_fault(result, index);
        self.b.ins().jump(done, &[]);

        self.b.switch_to_block(done);
        self.may_change_code = true;
    }

    fn load(&mut self, kind: Load, index: u32, pc: u32, rt: u8, ea: Value) {
        let merge = self.b.create_block();
        self.b.append_block_param(merge, types::I32);
        let (address, slow) = self.emit_direct_tlb_fast_address(ea, kind.size(), false);
        // Host pointers into guest buffers need not be aligned.
        let memory = MemFlags::new().with_notrap();
        let value = match kind {
            Load::Byte => self.b.ins().uload8(types::I32, memory, address, 0),
            Load::Half | Load::HalfAlgebraic => {
                let raw = self.b.ins().load(types::I16, memory, address, 0);
                let swapped = self.b.ins().bswap(raw);
                if matches!(kind, Load::HalfAlgebraic) {
                    self.b.ins().sextend(types::I32, swapped)
                } else {
                    self.b.ins().uextend(types::I32, swapped)
                }
            }
            Load::Word => {
                let raw = self.b.ins().load(types::I32, memory, address, 0);
                self.b.ins().bswap(raw)
            }
        };
        self.b.ins().jump(merge, &[BlockArg::Value(value)]);

        self.b.switch_to_block(slow);
        let pc_value = self.c32(pc);
        let result = self.call(kind.helper(), false, &[ea, pc_value]);
        self.may_change_code = true;
        self.check_fault(result, index);
        let value = self.b.ins().ireduce(types::I32, result);
        self.b.ins().jump(merge, &[BlockArg::Value(value)]);

        self.b.switch_to_block(merge);
        let value = self.b.block_params(merge)[0];
        self.set(rt, value);
    }

    fn store(&mut self, helper: usize, index: u32, pc: u32, ea: Value, value: Value) {
        let size: u32 = if helper == helper!(stb) {
            1
        } else if helper == helper!(sth) {
            2
        } else {
            assert_eq!(helper, helper!(stw), "store helper without a direct form");
            4
        };
        let done = self.b.create_block();
        let (address, slow) = self.emit_direct_tlb_fast_address(ea, size, true);
        // Host pointers into guest buffers need not be aligned.
        let memory = MemFlags::new().with_notrap();
        match size {
            1 => {
                self.b.ins().istore8(memory, value, address, 0);
            }
            2 => {
                let half = self.b.ins().ireduce(types::I16, value);
                let swapped = self.b.ins().bswap(half);
                self.b.ins().store(memory, swapped, address, 0);
            }
            _ => {
                let swapped = self.b.ins().bswap(value);
                self.b.ins().store(memory, swapped, address, 0);
            }
        }
        self.b.ins().jump(done, &[]);

        self.b.switch_to_block(slow);
        let pc_value = self.c32(pc);
        let result = self.call(helper, true, &[ea, value, pc_value]);
        self.check_fault(result, index);
        self.b.ins().jump(done, &[]);

        self.b.switch_to_block(done);
        self.may_change_code = true;
    }

    fn fp_access(&mut self, kind: FpAccess, index: u32, pc: u32, fr: u8, ea: Value) {
        self.ensure_fp_available(index, pc);
        let done = self.b.create_block();
        let (address, slow) = self.emit_direct_tlb_fast_address(ea, kind.size(), kind.is_write());
        // Host pointers into guest buffers need not be aligned.
        let memory = MemFlags::new().with_notrap();
        let fpr_off = Self::fpr_offset(fr);
        match kind {
            FpAccess::LoadDouble => {
                let raw = self.b.ins().load(types::I64, memory, address, 0);
                let value = self.b.ins().bswap(raw);
                self.b.ins().store(Self::flags(), value, self.cpu, fpr_off);
                self.b.ins().jump(done, &[]);
            }
            FpAccess::LoadSingle => {
                let raw = self.b.ins().load(types::I32, memory, address, 0);
                let swapped = self.b.ins().bswap(raw);
                let single = self.b.ins().bitcast(types::F32, MemFlags::new(), swapped);
                let widened = self.b.ins().fpromote(types::F64, single);
                self.b
                    .ins()
                    .store(Self::flags(), widened, self.cpu, fpr_off);
                self.b.ins().jump(done, &[]);
            }
            FpAccess::StoreDouble => {
                let value = self
                    .b
                    .ins()
                    .load(types::I64, Self::flags(), self.cpu, fpr_off);
                let swapped = self.b.ins().bswap(value);
                self.b.ins().store(memory, swapped, address, 0);
                self.b.ins().jump(done, &[]);
            }
            FpAccess::StoreSingle => {
                let bits = self
                    .b
                    .ins()
                    .load(types::I64, Self::flags(), self.cpu, fpr_off);
                let exp_raw = self.b.ins().ushr_imm(bits, 52);
                let exp = self.b.ins().band_imm(exp_raw, 0x7ff);
                let exp_shifted = self.b.ins().iadd_imm(exp, -897);
                let exp_ok = self
                    .b
                    .ins()
                    .icmp_imm(IntCC::UnsignedLessThan, exp_shifted, 254);
                let low_mant = self.b.ins().band_imm(bits, 0x1fff_ffff);
                let low_zero = self.b.ins().icmp_imm(IntCC::Equal, low_mant, 0);
                let normal_single = self.b.ins().band(exp_ok, low_zero);
                let mag = self.b.ins().band_imm(bits, 0x7fff_ffff_ffff_ffffu64 as i64);
                let is_zero = self.b.ins().icmp_imm(IntCC::Equal, mag, 0);
                let can_repack = self.b.ins().bor(normal_single, is_zero);

                let store_fast = self.b.create_block();
                self.b.ins().brif(can_repack, store_fast, &[], slow, &[]);

                self.b.switch_to_block(store_fast);
                let sign_64 = self.b.ins().ushr_imm(bits, 32);
                let sign = self.b.ins().ireduce(types::I32, sign_64);
                let sign = self.b.ins().band_imm(sign, 0x8000_0000u32 as i64);
                let exp_out = self.b.ins().iadd_imm(exp, -896);
                let exp_out = self.b.ins().ireduce(types::I32, exp_out);
                let exp_out = self.b.ins().ishl_imm(exp_out, 23);
                let mant_64 = self.b.ins().ushr_imm(bits, 29);
                let mant = self.b.ins().ireduce(types::I32, mant_64);
                let mant = self.b.ins().band_imm(mant, 0x7f_ffff);
                let normal_bits = self.b.ins().bor(sign, exp_out);
                let normal_bits = self.b.ins().bor(normal_bits, mant);
                let raw = self.b.ins().select(is_zero, sign, normal_bits);
                let swapped = self.b.ins().bswap(raw);
                self.b.ins().store(memory, swapped, address, 0);
                self.b.ins().jump(done, &[]);
            }
        }

        self.b.switch_to_block(slow);
        let fr_value = self.c32(u32::from(fr));
        let pc_value = self.c32(pc);
        let result = self.call(kind.helper(), true, &[ea, fr_value, pc_value]);
        self.check_fault(result, index);
        self.b.ins().jump(done, &[]);

        self.b.switch_to_block(done);
        self.may_change_code = true;
    }

    #[allow(clippy::too_many_arguments)]
    fn double_op(&mut self, index: u32, pc: u32, dest: u8, fra: u8, frb: u8, op: u32, rc: bool) {
        let fields = helpers::fp_fields(dest, fra, frb, op, rc);
        let fields = self.c32(fields);
        let pc = self.c32(pc);
        let result = self.call(helper!(double_op), false, &[fields, pc]);
        self.check_fault(result, index);
        if rc || op == 2 || op == 4 {
            self.special[Special::Cr.slot()] = None;
        }
        self.fp_available = true;
    }

    fn fp_access_kind(instr: PpcInstr) -> FpAccess {
        match instr {
            PpcInstr::Lfs { .. }
            | PpcInstr::Lfsx { .. }
            | PpcInstr::Lfsu { .. }
            | PpcInstr::Lfsux { .. } => FpAccess::LoadSingle,
            PpcInstr::Lfd { .. }
            | PpcInstr::Lfdx { .. }
            | PpcInstr::Lfdu { .. }
            | PpcInstr::Lfdux { .. } => FpAccess::LoadDouble,
            PpcInstr::Stfs { .. }
            | PpcInstr::Stfsx { .. }
            | PpcInstr::Stfsu { .. }
            | PpcInstr::Stfsux { .. } => FpAccess::StoreSingle,
            _ => FpAccess::StoreDouble,
        }
    }

    fn d_ea(&mut self, ra: u8, d: i16) -> Value {
        if ra == 0 {
            return self.c32(i32::from(d) as u32);
        }
        let base = self.get(ra);
        self.b.ins().iadd_imm(base, i64::from(d))
    }

    fn x_ea(&mut self, ra: u8, rb: u8) -> Value {
        let index = self.get(rb);
        if ra == 0 {
            return index;
        }
        let base = self.get(ra);
        self.b.ins().iadd(base, index)
    }

    // ---- inline lowering ------------------------------------------------

    /// Lower `word` inline. Returns `false` (having emitted nothing) when the
    /// instruction must go through the catch-all helper.
    fn inline(&mut self, index: u32, pc: u32, word: u32) -> bool {
        let Ok(instr) = decode(word) else {
            return false;
        };
        let is_branch = matches!(
            instr,
            PpcInstr::B { .. }
                | PpcInstr::Bc { .. }
                | PpcInstr::Bclr { .. }
                | PpcInstr::Bcctr { .. }
        );
        // Instructions whose interpreter implementation can trap, surface an
        // unsupported SPR/OE/64-bit form, or report an invalid form return
        // `false` before emitting any IR so they go through the catch-all helper.
        match instr {
            PpcInstr::Fctiwz { frt: dest, frb, rc } => {
                self.double_op(index, pc, dest, 0, frb, 0, rc);
            }
            PpcInstr::Fctiw { frt: dest, frb, rc } => {
                self.double_op(index, pc, dest, 0, frb, 3, rc);
            }
            PpcInstr::Fadd {
                frt: dest,
                fra,
                frb,
                rc,
            } => {
                self.double_op(index, pc, dest, fra, frb, 5, rc);
            }
            PpcInstr::Fsub {
                frt: dest,
                fra,
                frb,
                rc,
            } => {
                self.double_op(index, pc, dest, fra, frb, 6, rc);
            }
            PpcInstr::Fmul {
                frt: dest,
                fra,
                frc,
                rc,
            } => {
                self.double_op(index, pc, dest, fra, frc, 7, rc);
            }
            PpcInstr::Fdiv {
                frt: dest,
                fra,
                frb,
                rc,
            } => {
                self.double_op(index, pc, dest, fra, frb, 1, rc);
            }
            PpcInstr::Frsp {
                frt: dest,
                frb,
                rc,
            } => {
                self.double_op(index, pc, dest, 0, frb, 8, rc);
            }
            PpcInstr::Fcmpo { bf, fra, frb } => {
                self.double_op(index, pc, bf, fra, frb, 2, false);
            }
            PpcInstr::Fcmpu { bf, fra, frb } => {
                self.double_op(index, pc, bf, fra, frb, 4, false);
            }
            PpcInstr::Fmr {
                frt,
                frb,
                rc: false,
            } => {
                self.ensure_fp_available(index, pc);
                let bits =
                    self.b
                        .ins()
                        .load(types::I64, Self::flags(), self.cpu, Self::fpr_offset(frb));
                self.b
                    .ins()
                    .store(Self::flags(), bits, self.cpu, Self::fpr_offset(frt));
            }
            PpcInstr::Fneg {
                frt,
                frb,
                rc: false,
            } => {
                self.ensure_fp_available(index, pc);
                let bits =
                    self.b
                        .ins()
                        .load(types::I64, Self::flags(), self.cpu, Self::fpr_offset(frb));
                let negated = self.b.ins().bxor_imm(bits, (1u64 << 63) as i64);
                self.b
                    .ins()
                    .store(Self::flags(), negated, self.cpu, Self::fpr_offset(frt));
            }
            PpcInstr::Fabs {
                frt,
                frb,
                rc: false,
            } => {
                self.ensure_fp_available(index, pc);
                let bits =
                    self.b
                        .ins()
                        .load(types::I64, Self::flags(), self.cpu, Self::fpr_offset(frb));
                let cleared = self.b.ins().band_imm(bits, (!(1u64 << 63)) as i64);
                self.b
                    .ins()
                    .store(Self::flags(), cleared, self.cpu, Self::fpr_offset(frt));
            }
            PpcInstr::Fnabs {
                frt,
                frb,
                rc: false,
            } => {
                self.ensure_fp_available(index, pc);
                let bits =
                    self.b
                        .ins()
                        .load(types::I64, Self::flags(), self.cpu, Self::fpr_offset(frb));
                let set = self.b.ins().bor_imm(bits, (1u64 << 63) as i64);
                self.b
                    .ins()
                    .store(Self::flags(), set, self.cpu, Self::fpr_offset(frt));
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
                let op = match instr {
                    PpcInstr::Fadds { .. } => 0,
                    PpcInstr::Fsubs { .. } => 1,
                    PpcInstr::Fmuls { .. } => 2,
                    _ => 3,
                };
                let fields = helpers::fp_fields(frt, fra, frb, op, rc);
                let fields = self.c32(fields);
                let pc_value = self.c32(pc);
                let result = self.call(helper!(single_binary), false, &[fields, pc_value]);
                self.check_fault(result, index);
                if rc {
                    self.special[Special::Cr.slot()] = None;
                }
                self.fp_available = true;
            }
            PpcInstr::Fmadd {
                frt,
                fra,
                frc,
                frb,
                rc,
            }
            | PpcInstr::Fmsub {
                frt,
                fra,
                frc,
                frb,
                rc,
            }
            | PpcInstr::Fnmadd {
                frt,
                fra,
                frc,
                frb,
                rc,
            }
            | PpcInstr::Fnmsub {
                frt,
                fra,
                frc,
                frb,
                rc,
            }
            | PpcInstr::Fmadds {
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
                let single = matches!(
                    instr,
                    PpcInstr::Fmadds { .. }
                        | PpcInstr::Fmsubs { .. }
                        | PpcInstr::Fnmadds { .. }
                        | PpcInstr::Fnmsubs { .. }
                );
                let subtract_b = matches!(
                    instr,
                    PpcInstr::Fmsub { .. }
                        | PpcInstr::Fnmsub { .. }
                        | PpcInstr::Fmsubs { .. }
                        | PpcInstr::Fnmsubs { .. }
                );
                let negate_result = matches!(
                    instr,
                    PpcInstr::Fnmadd { .. }
                        | PpcInstr::Fnmsub { .. }
                        | PpcInstr::Fnmadds { .. }
                        | PpcInstr::Fnmsubs { .. }
                );
                let fields = helpers::fp_mul_add_fields(
                    frt,
                    fra,
                    frc,
                    frb,
                    single,
                    subtract_b,
                    negate_result,
                    rc,
                );
                let fields = self.c32(fields);
                let pc_value = self.c32(pc);
                let result = self.call(helper!(fp_mul_add), false, &[fields, pc_value]);
                self.check_fault(result, index);
                if rc {
                    self.special[Special::Cr.slot()] = None;
                }
                self.fp_available = true;
            }
            PpcInstr::Addi { rt, ra, si } => {
                let value = if ra == 0 {
                    self.c32(i32::from(si) as u32)
                } else {
                    let base = self.get(ra);
                    self.b.ins().iadd_imm(base, i64::from(si))
                };
                self.set(rt, value);
            }
            PpcInstr::Addis { rt, ra, si } => {
                let imm = (i32::from(si) << 16) as u32;
                let value = if ra == 0 {
                    self.c32(imm)
                } else {
                    let base = self.get(ra);
                    self.b.ins().iadd_imm(base, i64::from(imm as i32))
                };
                self.set(rt, value);
            }
            PpcInstr::Ori { ra, rs, ui } => {
                let source = self.get(rs);
                let value = self.b.ins().bor_imm(source, i64::from(ui));
                self.set(ra, value);
            }
            PpcInstr::Oris { ra, rs, ui } => {
                let source = self.get(rs);
                let value = self
                    .b
                    .ins()
                    .bor_imm(source, i64::from((u32::from(ui) << 16) as i32));
                self.set(ra, value);
            }
            PpcInstr::Xori { ra, rs, ui } => {
                let source = self.get(rs);
                let value = self.b.ins().bxor_imm(source, i64::from(ui));
                self.set(ra, value);
            }
            PpcInstr::Xoris { ra, rs, ui } => {
                let source = self.get(rs);
                let value = self
                    .b
                    .ins()
                    .bxor_imm(source, i64::from((u32::from(ui) << 16) as i32));
                self.set(ra, value);
            }
            PpcInstr::AndiDot { ra, rs, ui } => {
                let source = self.get(rs);
                let value = self.b.ins().band_imm(source, i64::from(ui));
                self.set(ra, value);
                self.cr0_from(value);
            }
            PpcInstr::AndisDot { ra, rs, ui } => {
                let source = self.get(rs);
                let value = self
                    .b
                    .ins()
                    .band_imm(source, i64::from((u32::from(ui) << 16) as i32));
                self.set(ra, value);
                self.cr0_from(value);
            }
            PpcInstr::Mulli { rt, ra, si } => {
                let source = self.get(ra);
                let value = self.b.ins().imul_imm(source, i64::from(si));
                self.set(rt, value);
            }
            PpcInstr::Addic { rt, ra, si } | PpcInstr::AddicDot { rt, ra, si } => {
                let source = self.get(ra);
                let value = self.b.ins().iadd_imm(source, i64::from(si));
                let carry = self.b.ins().icmp(IntCC::UnsignedLessThan, value, source);
                self.set(rt, value);
                self.set_ca(carry);
                if matches!(instr, PpcInstr::AddicDot { .. }) {
                    self.cr0_from(value);
                }
            }
            PpcInstr::Subfic { rt, ra, si } => {
                let source = self.get(ra);
                let imm = self.c32(i32::from(si) as u32);
                let value = self.b.ins().isub(imm, source);
                let carry = self
                    .b
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThanOrEqual, imm, source);
                self.set(rt, value);
                self.set_ca(carry);
            }
            PpcInstr::Add {
                rt,
                ra,
                rb,
                oe: false,
                rc,
            } => {
                let (a, b) = (self.get(ra), self.get(rb));
                let value = self.b.ins().iadd(a, b);
                self.set(rt, value);
                self.record(rc, value);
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
            } => {
                let (a, b) = (self.get(ra), self.get(rb));
                let sum = self.b.ins().iadd(a, b);
                let carry1 = self.b.ins().icmp(IntCC::UnsignedLessThan, sum, a);
                let (value, carry) = if matches!(instr, PpcInstr::Adde { .. }) {
                    let xer = self.sp(Special::Xer);
                    let ca = self.b.ins().ushr_imm(xer, 29);
                    let ca = self.b.ins().band_imm(ca, 1);
                    let value = self.b.ins().iadd(sum, ca);
                    let carry2 = self.b.ins().icmp(IntCC::UnsignedLessThan, value, sum);
                    (value, self.b.ins().bor(carry1, carry2))
                } else {
                    (sum, carry1)
                };
                self.set(rt, value);
                self.set_ca(carry);
                self.record(rc, value);
            }
            PpcInstr::Subf {
                rt,
                ra,
                rb,
                oe: false,
                rc,
            } => {
                let (a, b) = (self.get(ra), self.get(rb));
                let value = self.b.ins().isub(b, a);
                self.set(rt, value);
                self.record(rc, value);
            }
            PpcInstr::Subfc {
                rt,
                ra,
                rb,
                oe: false,
                rc,
            } => {
                let (a, b) = (self.get(ra), self.get(rb));
                let value = self.b.ins().isub(b, a);
                let carry = self.b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, b, a);
                self.set(rt, value);
                self.set_ca(carry);
                self.record(rc, value);
            }
            PpcInstr::Subfe {
                rt,
                ra,
                rb,
                oe: false,
                rc,
            } => {
                let (a, b) = (self.get(ra), self.get(rb));
                let not_a = self.b.ins().bnot(a);
                let sum = self.b.ins().iadd(not_a, b);
                let carry1 = self.b.ins().icmp(IntCC::UnsignedLessThan, sum, not_a);
                let ca = self.xer_ca();
                let value = self.b.ins().iadd(sum, ca);
                let carry2 = self.b.ins().icmp(IntCC::UnsignedLessThan, value, sum);
                let carry = self.b.ins().bor(carry1, carry2);
                self.set(rt, value);
                self.set_ca(carry);
                self.record(rc, value);
            }
            PpcInstr::Addze {
                rt,
                ra,
                oe: false,
                rc,
            } => {
                let a = self.get(ra);
                let ca = self.xer_ca();
                let value = self.b.ins().iadd(a, ca);
                let carry = self.b.ins().icmp(IntCC::UnsignedLessThan, value, a);
                self.set(rt, value);
                self.set_ca(carry);
                self.record(rc, value);
            }
            PpcInstr::Addme {
                rt,
                ra,
                oe: false,
                rc,
            } => {
                let a = self.get(ra);
                let ca = self.xer_ca();
                let sum = self.b.ins().iadd_imm(a, -1);
                let carry1 = self.b.ins().icmp_imm(IntCC::NotEqual, a, 0);
                let value = self.b.ins().iadd(sum, ca);
                let carry2 = self.b.ins().icmp(IntCC::UnsignedLessThan, value, sum);
                let carry = self.b.ins().bor(carry1, carry2);
                self.set(rt, value);
                self.set_ca(carry);
                self.record(rc, value);
            }
            PpcInstr::Subfze {
                rt,
                ra,
                oe: false,
                rc,
            } => {
                let a = self.get(ra);
                let not_a = self.b.ins().bnot(a);
                let ca = self.xer_ca();
                let value = self.b.ins().iadd(not_a, ca);
                let carry = self.b.ins().icmp(IntCC::UnsignedLessThan, value, not_a);
                self.set(rt, value);
                self.set_ca(carry);
                self.record(rc, value);
            }
            PpcInstr::Subfme {
                rt,
                ra,
                oe: false,
                rc,
            } => {
                let a = self.get(ra);
                let not_a = self.b.ins().bnot(a);
                let ca = self.xer_ca();
                let sum = self.b.ins().iadd_imm(not_a, -1);
                let carry1 = self.b.ins().icmp_imm(IntCC::NotEqual, not_a, 0);
                let value = self.b.ins().iadd(sum, ca);
                let carry2 = self.b.ins().icmp(IntCC::UnsignedLessThan, value, sum);
                let carry = self.b.ins().bor(carry1, carry2);
                self.set(rt, value);
                self.set_ca(carry);
                self.record(rc, value);
            }
            PpcInstr::Neg {
                rt,
                ra,
                oe: false,
                rc,
            } => {
                let a = self.get(ra);
                let value = self.b.ins().ineg(a);
                self.set(rt, value);
                self.record(rc, value);
            }
            PpcInstr::Mullw {
                rt,
                ra,
                rb,
                oe: false,
                rc,
            } => {
                let (a, b) = (self.get(ra), self.get(rb));
                let value = self.b.ins().imul(a, b);
                self.set(rt, value);
                self.record(rc, value);
            }
            PpcInstr::Mulhw { rt, ra, rb, rc } => {
                let (a, b) = (self.get(ra), self.get(rb));
                let a64 = self.b.ins().sextend(types::I64, a);
                let b64 = self.b.ins().sextend(types::I64, b);
                let prod = self.b.ins().imul(a64, b64);
                let hi = self.b.ins().ushr_imm(prod, 32);
                let value = self.b.ins().ireduce(types::I32, hi);
                self.set(rt, value);
                self.record(rc, value);
            }
            PpcInstr::Mulhwu { rt, ra, rb, rc } => {
                let (a, b) = (self.get(ra), self.get(rb));
                let a64 = self.b.ins().uextend(types::I64, a);
                let b64 = self.b.ins().uextend(types::I64, b);
                let prod = self.b.ins().imul(a64, b64);
                let hi = self.b.ins().ushr_imm(prod, 32);
                let value = self.b.ins().ireduce(types::I32, hi);
                self.set(rt, value);
                self.record(rc, value);
            }
            PpcInstr::Divw {
                rt,
                ra,
                rb,
                oe: false,
                rc,
            } => {
                let (a, b) = (self.get(ra), self.get(rb));
                let zero_divisor = self.b.ins().icmp_imm(IntCC::Equal, b, 0);
                let min = self.b.ins().icmp_imm(IntCC::Equal, a, i64::from(i32::MIN));
                let minus_one = self.b.ins().icmp_imm(IntCC::Equal, b, -1);
                let overflow = self.b.ins().band(min, minus_one);
                let invalid = self.b.ins().bor(zero_divisor, overflow);
                let one = self.c32(1);
                let safe_b = self.b.ins().select(invalid, one, b);
                let quotient = self.b.ins().sdiv(a, safe_b);
                let zero = self.c32(0);
                let value = self.b.ins().select(invalid, zero, quotient);
                self.set(rt, value);
                self.record(rc, value);
            }
            PpcInstr::Divwu {
                rt,
                ra,
                rb,
                oe: false,
                rc,
            } => {
                let (a, b) = (self.get(ra), self.get(rb));
                let zero_divisor = self.b.ins().icmp_imm(IntCC::Equal, b, 0);
                let one = self.c32(1);
                let safe_b = self.b.ins().select(zero_divisor, one, b);
                let quotient = self.b.ins().udiv(a, safe_b);
                let zero = self.c32(0);
                let value = self.b.ins().select(zero_divisor, zero, quotient);
                self.set(rt, value);
                self.record(rc, value);
            }
            PpcInstr::And { ra, rs, rb, rc } => {
                self.logical(ra, rs, rb, rc, |b, l, r| b.ins().band(l, r))
            }
            PpcInstr::Or { ra, rs, rb, rc } => {
                self.logical(ra, rs, rb, rc, |b, l, r| b.ins().bor(l, r))
            }
            PpcInstr::Xor { ra, rs, rb, rc } => {
                self.logical(ra, rs, rb, rc, |b, l, r| b.ins().bxor(l, r))
            }
            PpcInstr::Nor { ra, rs, rb, rc } => self.logical(ra, rs, rb, rc, |b, l, r| {
                let or = b.ins().bor(l, r);
                b.ins().bnot(or)
            }),
            PpcInstr::Nand { ra, rs, rb, rc } => self.logical(ra, rs, rb, rc, |b, l, r| {
                let and = b.ins().band(l, r);
                b.ins().bnot(and)
            }),
            PpcInstr::Andc { ra, rs, rb, rc } => {
                self.logical(ra, rs, rb, rc, |b, l, r| b.ins().band_not(l, r))
            }
            PpcInstr::Orc { ra, rs, rb, rc } => {
                self.logical(ra, rs, rb, rc, |b, l, r| b.ins().bor_not(l, r))
            }
            PpcInstr::Eqv { ra, rs, rb, rc } => self.logical(ra, rs, rb, rc, |b, l, r| {
                let xor = b.ins().bxor(l, r);
                b.ins().bnot(xor)
            }),
            PpcInstr::Slw { ra, rs, rb, rc } | PpcInstr::Srw { ra, rs, rb, rc } => {
                let (source, amount) = (self.get(rs), self.get(rb));
                let n = self.b.ins().band_imm(amount, 0x3f);
                let shifted = if matches!(instr, PpcInstr::Slw { .. }) {
                    self.b.ins().ishl(source, n)
                } else {
                    self.b.ins().ushr(source, n)
                };
                let too_far = self
                    .b
                    .ins()
                    .icmp_imm(IntCC::UnsignedGreaterThanOrEqual, n, 32);
                let zero = self.c32(0);
                let value = self.b.ins().select(too_far, zero, shifted);
                self.set(ra, value);
                self.record(rc, value);
            }
            PpcInstr::Srawi { ra, rs, sh, rc } => {
                let source = self.get(rs);
                let carry = if sh == 0 {
                    self.b.ins().iconst(types::I8, 0)
                } else {
                    let lost = self.b.ins().band_imm(source, (1i64 << sh) - 1);
                    let negative = self.b.ins().icmp_imm(IntCC::SignedLessThan, source, 0);
                    let any = self.b.ins().icmp_imm(IntCC::NotEqual, lost, 0);
                    self.b.ins().band(negative, any)
                };
                let value = self.b.ins().sshr_imm(source, i64::from(sh));
                self.set(ra, value);
                self.set_ca(carry);
                self.record(rc, value);
            }
            PpcInstr::Sraw { ra, rs, rb, rc } => {
                let (source, amount) = (self.get(rs), self.get(rb));
                let n = self.b.ins().band_imm(amount, 63);
                let too_far = self
                    .b
                    .ins()
                    .icmp_imm(IntCC::UnsignedGreaterThanOrEqual, n, 32);
                let shifted = self.b.ins().sshr(source, n);
                let sign = self.b.ins().sshr_imm(source, 31);
                let value = self.b.ins().select(too_far, sign, shifted);
                let restored = self.b.ins().ishl(shifted, n);
                let lost = self.b.ins().icmp(IntCC::NotEqual, source, restored);
                let negative = self.b.ins().icmp_imm(IntCC::SignedLessThan, source, 0);
                let lost = self.b.ins().bor(lost, too_far);
                let carry = self.b.ins().band(negative, lost);
                self.set(ra, value);
                self.set_ca(carry);
                self.record(rc, value);
            }
            PpcInstr::Rlwinm {
                ra,
                rs,
                sh,
                mb,
                me,
                rc,
            } => {
                let source = self.get(rs);
                let rotated = self.b.ins().rotl_imm(source, i64::from(sh));
                let mask = PpcCpu::mask32(mb, me);
                let value = self.b.ins().band_imm(rotated, i64::from(mask as i32));
                self.set(ra, value);
                self.record(rc, value);
            }
            PpcInstr::Rlwimi {
                ra,
                rs,
                sh,
                mb,
                me,
                rc,
            } => {
                let source = self.get(rs);
                let rotated = self.b.ins().rotl_imm(source, i64::from(sh));
                let mask = i64::from(PpcCpu::mask32(mb, me) as i32);
                let inserted = self.b.ins().band_imm(rotated, mask);
                let old = self.get(ra);
                let kept = self.b.ins().band_imm(old, !mask);
                let value = self.b.ins().bor(inserted, kept);
                self.set(ra, value);
                self.record(rc, value);
            }
            PpcInstr::Rlwnm {
                ra,
                rs,
                rb,
                mb,
                me,
                rc,
            } => {
                let (source, amount) = (self.get(rs), self.get(rb));
                let n = self.b.ins().band_imm(amount, 0x1f);
                let rotated = self.b.ins().rotl(source, n);
                let mask = PpcCpu::mask32(mb, me);
                let value = self.b.ins().band_imm(rotated, i64::from(mask as i32));
                self.set(ra, value);
                self.record(rc, value);
            }
            PpcInstr::Extsb { ra, rs, rc } | PpcInstr::Extsh { ra, rs, rc } => {
                let source = self.get(rs);
                let narrow = if matches!(instr, PpcInstr::Extsb { .. }) {
                    types::I8
                } else {
                    types::I16
                };
                let low = self.b.ins().ireduce(narrow, source);
                let value = self.b.ins().sextend(types::I32, low);
                self.set(ra, value);
                self.record(rc, value);
            }
            PpcInstr::Cntlzw { ra, rs, rc } => {
                let source = self.get(rs);
                let value = self.b.ins().clz(source);
                self.set(ra, value);
                self.record(rc, value);
            }
            PpcInstr::Cmp {
                bf,
                l: false,
                ra,
                rb,
            }
            | PpcInstr::Cmpl {
                bf,
                l: false,
                ra,
                rb,
            } => {
                let (signed_lt, signed_gt) = if matches!(instr, PpcInstr::Cmp { .. }) {
                    (IntCC::SignedLessThan, IntCC::SignedGreaterThan)
                } else {
                    (IntCC::UnsignedLessThan, IntCC::UnsignedGreaterThan)
                };
                let (a, b) = (self.get(ra), self.get(rb));
                let lt = self.b.ins().icmp(signed_lt, a, b);
                let gt = self.b.ins().icmp(signed_gt, a, b);
                let nibble = self.compare_nibble(lt, gt);
                self.set_cr_field(bf, nibble);
            }
            PpcInstr::Cmpi {
                bf,
                l: false,
                ra,
                si,
            } => {
                let a = self.get(ra);
                let lt = self
                    .b
                    .ins()
                    .icmp_imm(IntCC::SignedLessThan, a, i64::from(si));
                let gt = self
                    .b
                    .ins()
                    .icmp_imm(IntCC::SignedGreaterThan, a, i64::from(si));
                let nibble = self.compare_nibble(lt, gt);
                self.set_cr_field(bf, nibble);
            }
            PpcInstr::Cmpli {
                bf,
                l: false,
                ra,
                ui,
            } => {
                let a = self.get(ra);
                let lt = self
                    .b
                    .ins()
                    .icmp_imm(IntCC::UnsignedLessThan, a, i64::from(ui));
                let gt = self
                    .b
                    .ins()
                    .icmp_imm(IntCC::UnsignedGreaterThan, a, i64::from(ui));
                let nibble = self.compare_nibble(lt, gt);
                self.set_cr_field(bf, nibble);
            }
            PpcInstr::Mfspr { rt, spr } => {
                let Some(special) = Self::spr(spr) else {
                    return false;
                };
                let value = self.sp(special);
                self.set(rt, value);
            }
            PpcInstr::Mtspr { spr, rs } => {
                let Some(special) = Self::spr(spr) else {
                    return false;
                };
                let value = self.get(rs);
                self.set_sp(special, value);
            }
            PpcInstr::Mfcr { rt } => {
                let cr = self.sp(Special::Cr);
                self.set(rt, cr);
            }
            PpcInstr::Mtcrf { fxm, rs } => {
                let mut mask = 0u32;
                for i in 0..8u8 {
                    if (fxm >> (7 - i)) & 1 != 0 {
                        mask |= 0x0Fu32 << (28 - u32::from(i) * 4);
                    }
                }
                if mask == u32::MAX {
                    let value = self.get(rs);
                    self.set_sp(Special::Cr, value);
                } else if mask != 0 {
                    let cr = self.sp(Special::Cr);
                    let value = self.get(rs);
                    let kept = self.b.ins().band_imm(cr, i64::from((!mask) as i32));
                    let inserted = self.b.ins().band_imm(value, i64::from(mask as i32));
                    let merged = self.b.ins().bor(kept, inserted);
                    self.set_sp(Special::Cr, merged);
                }
            }
            PpcInstr::Mcrf { bf, bfa } => {
                let cr = self.sp(Special::Cr);
                let shift = 28 - 4 * u32::from(bfa);
                let shifted = if shift == 0 {
                    cr
                } else {
                    self.b.ins().ushr_imm(cr, i64::from(shift))
                };
                let nibble = self.b.ins().band_imm(shifted, 0xf);
                self.set_cr_field(bf, nibble);
            }
            PpcInstr::Crand { bt, ba, bb } => {
                self.cr_logical(bt, ba, bb, |b, l, r| b.ins().band(l, r));
            }
            PpcInstr::Cror { bt, ba, bb } => {
                self.cr_logical(bt, ba, bb, |b, l, r| b.ins().bor(l, r));
            }
            PpcInstr::Crxor { bt, ba, bb } => {
                self.cr_logical(bt, ba, bb, |b, l, r| b.ins().bxor(l, r));
            }
            PpcInstr::Crnand { bt, ba, bb } => {
                self.cr_logical(bt, ba, bb, |b, l, r| {
                    let v = b.ins().band(l, r);
                    b.ins().bnot(v)
                });
            }
            PpcInstr::Crnor { bt, ba, bb } => {
                self.cr_logical(bt, ba, bb, |b, l, r| {
                    let v = b.ins().bor(l, r);
                    b.ins().bnot(v)
                });
            }
            PpcInstr::Creqv { bt, ba, bb } => {
                self.cr_logical(bt, ba, bb, |b, l, r| {
                    let v = b.ins().bxor(l, r);
                    b.ins().bnot(v)
                });
            }
            PpcInstr::Crandc { bt, ba, bb } => {
                self.cr_logical(bt, ba, bb, |b, l, r| b.ins().band_not(l, r));
            }
            PpcInstr::Crorc { bt, ba, bb } => {
                self.cr_logical(bt, ba, bb, |b, l, r| b.ins().bor_not(l, r));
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
                let target = self.c32(target);
                self.finish_branch(pc, None, target, lk);
            }
            PpcInstr::Bc {
                bo,
                bi,
                displacement,
                aa,
                lk,
            } => {
                let taken = self.branch_taken(bo, bi);
                let target = if aa {
                    displacement as u32
                } else {
                    pc.wrapping_add(displacement as u32)
                };
                let target = self.c32(target);
                self.finish_branch(pc, taken, target, lk);
            }
            PpcInstr::Bclr { bo, bi, lk } => {
                let taken = self.branch_taken(bo, bi);
                let lr = self.sp(Special::Lr);
                let target = self.b.ins().band_imm(lr, !3);
                self.finish_branch(pc, taken, target, lk);
            }
            PpcInstr::Bcctr { bo, bi, lk } if bo & BO_IGNORE_CTR != 0 => {
                let taken = self.branch_taken(bo, bi);
                let ctr = self.sp(Special::Ctr);
                let target = self.b.ins().band_imm(ctr, !3);
                self.finish_branch(pc, taken, target, lk);
            }
            PpcInstr::Lwz { rt, ra, d } => {
                let ea = self.d_ea(ra, d);
                self.load(Load::Word, index, pc, rt, ea);
            }
            PpcInstr::Lmw { rt, ra, d } if ra < rt => {
                let base = self.d_ea(ra, d);
                for reg in rt..=31 {
                    let ea = self.b.ins().iadd_imm(base, i64::from(reg - rt) * 4);
                    self.load(Load::Word, index, pc, reg, ea);
                }
            }
            PpcInstr::Stmw { rs, ra, d } => {
                let base = self.d_ea(ra, d);
                for reg in rs..=31 {
                    let ea = self.b.ins().iadd_imm(base, i64::from(reg - rs) * 4);
                    let value = self.get(reg);
                    self.store(helper!(stw), index, pc, ea, value);
                }
            }
            PpcInstr::Lswi { rt, ra, nb } => {
                self.load_string_imm(index, pc, rt, ra, nb);
            }
            PpcInstr::Stswi { rs, ra, nb } => {
                self.store_string_imm(index, pc, rs, ra, nb);
            }
            PpcInstr::Lbz { rt, ra, d } => {
                let ea = self.d_ea(ra, d);
                self.load(Load::Byte, index, pc, rt, ea);
            }
            PpcInstr::Lhz { rt, ra, d } => {
                let ea = self.d_ea(ra, d);
                self.load(Load::Half, index, pc, rt, ea);
            }
            PpcInstr::Lha { rt, ra, d } => {
                let ea = self.d_ea(ra, d);
                self.load(Load::HalfAlgebraic, index, pc, rt, ea);
            }
            PpcInstr::Lwzx { rt, ra, rb } => {
                let ea = self.x_ea(ra, rb);
                self.load(Load::Word, index, pc, rt, ea);
            }
            PpcInstr::Lbzx { rt, ra, rb } => {
                let ea = self.x_ea(ra, rb);
                self.load(Load::Byte, index, pc, rt, ea);
            }
            PpcInstr::Lhzx { rt, ra, rb } => {
                let ea = self.x_ea(ra, rb);
                self.load(Load::Half, index, pc, rt, ea);
            }
            PpcInstr::Stw { rs, ra, d } => {
                let (ea, value) = (self.d_ea(ra, d), self.get(rs));
                self.store(helper!(stw), index, pc, ea, value);
            }
            PpcInstr::Stb { rs, ra, d } => {
                let (ea, value) = (self.d_ea(ra, d), self.get(rs));
                self.store(helper!(stb), index, pc, ea, value);
            }
            PpcInstr::Sth { rs, ra, d } => {
                let (ea, value) = (self.d_ea(ra, d), self.get(rs));
                self.store(helper!(sth), index, pc, ea, value);
            }
            PpcInstr::Stwx { rs, ra, rb } => {
                let (ea, value) = (self.x_ea(ra, rb), self.get(rs));
                self.store(helper!(stw), index, pc, ea, value);
            }
            PpcInstr::Stbx { rs, ra, rb } => {
                let (ea, value) = (self.x_ea(ra, rb), self.get(rs));
                self.store(helper!(stb), index, pc, ea, value);
            }
            PpcInstr::Sthx { rs, ra, rb } => {
                let (ea, value) = (self.x_ea(ra, rb), self.get(rs));
                self.store(helper!(sth), index, pc, ea, value);
            }
            PpcInstr::Lhax { rt, ra, rb } => {
                let ea = self.x_ea(ra, rb);
                self.load(Load::HalfAlgebraic, index, pc, rt, ea);
            }
            // Update forms: RA receives the EA once the access succeeded.
            PpcInstr::Lbzu { rt, ra, d }
            | PpcInstr::Lhzu { rt, ra, d }
            | PpcInstr::Lhau { rt, ra, d }
            | PpcInstr::Lwzu { rt, ra, d }
                if ra != 0 && ra != rt =>
            {
                let ea = self.d_ea(ra, d);
                let function = match instr {
                    PpcInstr::Lbzu { .. } => Load::Byte,
                    PpcInstr::Lhzu { .. } => Load::Half,
                    PpcInstr::Lhau { .. } => Load::HalfAlgebraic,
                    _ => Load::Word,
                };
                self.load(function, index, pc, rt, ea);
                self.set(ra, ea);
            }
            PpcInstr::Lbzux { rt, ra, rb }
            | PpcInstr::Lhzux { rt, ra, rb }
            | PpcInstr::Lhaux { rt, ra, rb }
            | PpcInstr::Lwzux { rt, ra, rb }
                if ra != 0 && ra != rt =>
            {
                let ea = self.x_ea(ra, rb);
                let function = match instr {
                    PpcInstr::Lbzux { .. } => Load::Byte,
                    PpcInstr::Lhzux { .. } => Load::Half,
                    PpcInstr::Lhaux { .. } => Load::HalfAlgebraic,
                    _ => Load::Word,
                };
                self.load(function, index, pc, rt, ea);
                self.set(ra, ea);
            }
            PpcInstr::Stbu { rs, ra, d }
            | PpcInstr::Sthu { rs, ra, d }
            | PpcInstr::Stwu { rs, ra, d }
                if ra != 0 =>
            {
                let ea = self.d_ea(ra, d);
                let value = self.get(rs);
                let function = match instr {
                    PpcInstr::Stbu { .. } => helper!(stb),
                    PpcInstr::Sthu { .. } => helper!(sth),
                    _ => helper!(stw),
                };
                self.store(function, index, pc, ea, value);
                // RA is updated only once the store has succeeded.
                self.set(ra, ea);
            }
            PpcInstr::Stbux { rs, ra, rb }
            | PpcInstr::Sthux { rs, ra, rb }
            | PpcInstr::Stwux { rs, ra, rb }
                if ra != 0 =>
            {
                let ea = self.x_ea(ra, rb);
                let value = self.get(rs);
                let function = match instr {
                    PpcInstr::Stbux { .. } => helper!(stb),
                    PpcInstr::Sthux { .. } => helper!(sth),
                    _ => helper!(stw),
                };
                self.store(function, index, pc, ea, value);
                self.set(ra, ea);
            }
            PpcInstr::Stfiwx { frs, ra, rb } => {
                self.ensure_fp_available(index, pc);
                let ea = self.x_ea(ra, rb);
                let bits =
                    self.b
                        .ins()
                        .load(types::I64, Self::flags(), self.cpu, Self::fpr_offset(frs));
                let low = self.b.ins().ireduce(types::I32, bits);
                self.store(helper!(stw), index, pc, ea, low);
            }
            // Floating point: direct-TLB fast path with helper fallback.
            PpcInstr::Lfs { frt: fr, ra, d }
            | PpcInstr::Lfd { frt: fr, ra, d }
            | PpcInstr::Stfs { frs: fr, ra, d }
            | PpcInstr::Stfd { frs: fr, ra, d } => {
                let ea = self.d_ea(ra, d);
                self.fp_access(Self::fp_access_kind(instr), index, pc, fr, ea);
            }
            PpcInstr::Lfsx { frt: fr, ra, rb }
            | PpcInstr::Lfdx { frt: fr, ra, rb }
            | PpcInstr::Stfsx { frs: fr, ra, rb }
            | PpcInstr::Stfdx { frs: fr, ra, rb } => {
                let ea = self.x_ea(ra, rb);
                self.fp_access(Self::fp_access_kind(instr), index, pc, fr, ea);
            }
            PpcInstr::Lfsu { frt: fr, ra, d }
            | PpcInstr::Lfdu { frt: fr, ra, d }
            | PpcInstr::Stfsu { frs: fr, ra, d }
            | PpcInstr::Stfdu { frs: fr, ra, d }
                if ra != 0 =>
            {
                let ea = self.d_ea(ra, d);
                self.fp_access(Self::fp_access_kind(instr), index, pc, fr, ea);
                self.set(ra, ea);
            }
            PpcInstr::Lfsux { frt: fr, ra, rb }
            | PpcInstr::Lfdux { frt: fr, ra, rb }
            | PpcInstr::Stfsux { frs: fr, ra, rb }
            | PpcInstr::Stfdux { frs: fr, ra, rb }
                if ra != 0 =>
            {
                let ea = self.x_ea(ra, rb);
                self.fp_access(Self::fp_access_kind(instr), index, pc, fr, ea);
                self.set(ra, ea);
            }
            _ => return false,
        }
        self.pending_cycles += 1;
        if is_branch {
            // `finish_branch` already wrote `cpu.pc`.
        } else {
            self.pc_in_sync = false;
        }
        true
    }

    fn spr(spr: u16) -> Option<Special> {
        match spr {
            1 => Some(Special::Xer),
            8 => Some(Special::Lr),
            9 => Some(Special::Ctr),
            _ => None,
        }
    }

    fn logical(
        &mut self,
        ra: u8,
        rs: u8,
        rb: u8,
        rc: bool,
        op: impl FnOnce(&mut FunctionBuilder<'_>, Value, Value) -> Value,
    ) {
        let (lhs, rhs) = (self.get(rs), self.get(rb));
        let value = op(self.b, lhs, rhs);
        self.set(ra, value);
        self.record(rc, value);
    }
}
