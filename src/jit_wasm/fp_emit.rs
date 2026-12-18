//! Internal WebAssembly helper function emitters for native PowerPC floating-point
//! arithmetic and conversions.
//!
//! All helpers are private to the generated WebAssembly module (never imported
//! or exported), use core WebAssembly 1.0 instructions and two private module
//! globals (`G_FP_OK`, `G_FPSCR`), and are only emitted when a compiled region
//! actually uses them.
//!
//! Every helper implements an exact fast path matching `PpcCpu`'s interpreter
//! semantics (including `FPSCR` `FI`, `FR`, `XX`, `FX`, `FEX`, and `FPRF`) and
//! signals `G_FP_OK = 0` on any edge case (subnormal, infinity, NaN, overflow,
//! underflow, tininess, largest-finite directed-rounding boundary, divide-by-zero,
//! or unsupported rounding mode) so the caller falls back cleanly to `env.step`.

use wasm_encoder::{
    BlockType, ConstExpr, Function, GlobalSection, GlobalType, InstructionSink, TypeSection,
    ValType,
};

// Private module globals (only emitted when any FP arithmetic helper is used).
pub(super) const G_FP_OK: u32 = 0; // mut i32 (1 = fast path succeeded, 0 = fallback to env.step)
pub(super) const G_FPSCR: u32 = 1; // mut i32 (updated FPSCR when G_FP_OK == 1)

// PowerPC FPSCR bit masks (host u32 order: bit b in MSB=0 numbering is 1 << (31 - b)).
pub(super) const FPSCR_FX_MASK: i32 = (1u32 << 31) as i32;
pub(super) const FPSCR_FEX_MASK: i32 = (1u32 << 30) as i32;
pub(super) const FPSCR_XX_MASK: i32 = (1u32 << 25) as i32;
pub(super) const FPSCR_FR_MASK: i32 = (1u32 << 18) as i32;
pub(super) const FPSCR_FI_MASK: i32 = (1u32 << 17) as i32;
pub(super) const FPSCR_FPRF_MASK: i32 = 0x0001_f000u32 as i32;
pub(super) const FPSCR_ENABLE_BITS_MASK: i32 = 0x0000_00f8u32 as i32;

const SIGN_MASK_I64: i64 = (1u64 << 63) as i64;
const MAG_MASK_I64: i64 = 0x7fff_ffff_ffff_ffffu64 as i64;
const MAX_SINGLE_AS_F64_MAG: i64 = 0x47ef_ffff_e000_0000u64 as i64;
// Dekker split constant 2^27 + 1 = 134217729.0
const DEKKER_SPLIT: f64 = 134_217_729.0;

/// Which internal FP helper functions a compiled region requires.
#[derive(Default, Clone, Copy)]
pub(super) struct FpHelpersNeeded {
    pub(super) single_binary: bool,
    pub(super) single_mul_add: bool,
    pub(super) frsp: bool,
    pub(super) double_binary: bool,
    pub(super) fctiw: bool,
}

impl FpHelpersNeeded {
    pub(super) fn any(self) -> bool {
        self.single_binary
            || self.single_mul_add
            || self.frsp
            || self.double_binary
            || self.fctiw
    }
}

/// Assigned function indices (inside the module's function index space) for
/// whichever internal FP helpers were emitted.
#[derive(Default, Clone, Copy)]
pub(super) struct FpHelperIndices {
    pub(super) single_binary: Option<u32>,
    pub(super) single_mul_add: Option<u32>,
    pub(super) frsp: Option<u32>,
    pub(super) double_binary: Option<u32>,
    pub(super) fctiw: Option<u32>,
    // Internal sub-helpers used by the entry points above.
    apply_status_fprf: Option<u32>,
    fast_single_round: Option<u32>,
    two_sum_single: Option<u32>,
}

/// Assign type and function indices for needed internal FP helpers.
/// `first_type_idx` is the next unused index in `types`; `first_func_idx` is
/// the next unused index after `FN_RUN`.
pub(super) fn plan_fp_helpers(
    needed: FpHelpersNeeded,
    types: &mut TypeSection,
    first_type_idx: u32,
    first_func_idx: u32,
) -> (FpHelperIndices, Vec<u32>) {
    if !needed.any() {
        return (FpHelperIndices::default(), Vec::new());
    }

    let mut next_ty = first_type_idx;
    let mut hi = FpHelperIndices::default();
    let mut func_type_indices = Vec::new();
    let mut next_fn = first_func_idx;

    let need_apply_fprf =
        needed.single_binary || needed.single_mul_add || needed.frsp || needed.double_binary;
    let need_single_round = needed.single_binary || needed.single_mul_add || needed.frsp;
    let need_two_sum_single = needed.single_binary || needed.single_mul_add;

    if need_apply_fprf {
        let ty_apply_status_fprf = next_ty;
        next_ty += 1;
        types.ty().function(
            [ValType::I32, ValType::I64, ValType::I32, ValType::I32],
            [ValType::I32],
        );
        hi.apply_status_fprf = Some(next_fn);
        next_fn += 1;
        func_type_indices.push(ty_apply_status_fprf);
    }

    let ty_i64_i32_to_i64 = if need_single_round || needed.frsp {
        let ty = next_ty;
        next_ty += 1;
        types
            .ty()
            .function([ValType::I64, ValType::I32], [ValType::I64]);
        ty
    } else {
        0
    };

    if need_single_round {
        hi.fast_single_round = Some(next_fn);
        next_fn += 1;
        func_type_indices.push(ty_i64_i32_to_i64);
    }

    if need_two_sum_single {
        let ty_i64_i64_to_i64 = next_ty;
        next_ty += 1;
        types
            .ty()
            .function([ValType::I64, ValType::I64], [ValType::I64]);
        hi.two_sum_single = Some(next_fn);
        next_fn += 1;
        func_type_indices.push(ty_i64_i64_to_i64);
    }

    let ty_binary = if needed.single_binary || needed.double_binary {
        let ty = next_ty;
        next_ty += 1;
        types.ty().function(
            [ValType::I64, ValType::I64, ValType::I32, ValType::I32],
            [ValType::I64],
        );
        ty
    } else {
        0
    };

    if needed.single_binary {
        hi.single_binary = Some(next_fn);
        next_fn += 1;
        func_type_indices.push(ty_binary);
    }

    if needed.single_mul_add {
        let ty_mul_add = next_ty;
        next_ty += 1;
        types.ty().function(
            [
                ValType::I64,
                ValType::I64,
                ValType::I64,
                ValType::I32,
                ValType::I32,
            ],
            [ValType::I64],
        );
        hi.single_mul_add = Some(next_fn);
        next_fn += 1;
        func_type_indices.push(ty_mul_add);
    }

    if needed.frsp {
        hi.frsp = Some(next_fn);
        next_fn += 1;
        func_type_indices.push(ty_i64_i32_to_i64);
    }

    if needed.double_binary {
        hi.double_binary = Some(next_fn);
        next_fn += 1;
        func_type_indices.push(ty_binary);
    }

    if needed.fctiw {
        let ty_fctiw = next_ty;
        types.ty().function(
            [ValType::I64, ValType::I32, ValType::I32],
            [ValType::I64],
        );
        hi.fctiw = Some(next_fn);
        func_type_indices.push(ty_fctiw);
    }

    (hi, func_type_indices)
}

/// Build the private `GlobalSection` (`G_FP_OK`, `G_FPSCR`) when FP helpers are emitted.
pub(super) fn build_fp_globals(needed: FpHelpersNeeded) -> Option<GlobalSection> {
    if !needed.any() {
        return None;
    }
    let mut globals = GlobalSection::new();
    globals.global(
        GlobalType {
            val_type: ValType::I32,
            mutable: true,
            shared: false,
        },
        &ConstExpr::i32_const(0),
    );
    globals.global(
        GlobalType {
            val_type: ValType::I32,
            mutable: true,
            shared: false,
        },
        &ConstExpr::i32_const(0),
    );
    Some(globals)
}

/// Emit all planned internal FP helper function bodies in exact registration order.
pub(super) fn emit_fp_helper_functions(indices: FpHelperIndices) -> Vec<Function> {
    let mut out = Vec::new();
    if indices.apply_status_fprf.is_some() {
        out.push(emit_fn_apply_status_fprf());
    }
    if indices.fast_single_round.is_some() {
        out.push(emit_fn_fast_single_round());
    }
    if indices.two_sum_single.is_some() {
        out.push(emit_fn_two_sum_single());
    }
    if indices.single_binary.is_some() {
        out.push(emit_fn_single_binary(
            indices.apply_status_fprf.unwrap(),
            indices.fast_single_round.unwrap(),
            indices.two_sum_single.unwrap(),
        ));
    }
    if indices.single_mul_add.is_some() {
        out.push(emit_fn_single_mul_add(
            indices.apply_status_fprf.unwrap(),
            indices.fast_single_round.unwrap(),
            indices.two_sum_single.unwrap(),
        ));
    }
    if indices.frsp.is_some() {
        out.push(emit_fn_frsp(
            indices.apply_status_fprf.unwrap(),
            indices.fast_single_round.unwrap(),
        ));
    }
    if indices.double_binary.is_some() {
        out.push(emit_fn_double_binary(indices.apply_status_fprf.unwrap()));
    }
    if indices.fctiw.is_some() {
        out.push(emit_fn_fctiw());
    }
    out
}

/// Emit inline FPSCR status update (`FI`, `FR`, sticky `XX`, sticky `FX` on
/// `0 -> 1` transition of `XX`, and `FEX`) leaving updated `fpscr` on the stack.
/// `p_fpscr`, `p_inexact`, `p_inc`, `l_new` are `i32` local indices.
fn emit_update_fpscr_status(
    f: &mut InstructionSink<'_>,
    p_fpscr: u32,
    p_inexact: u32,
    p_inc: u32,
    l_new: u32,
) {
    // Clear FI and FR first.
    f.local_get(p_fpscr)
        .i32_const(!(FPSCR_FI_MASK | FPSCR_FR_MASK))
        .i32_and()
        .local_set(l_new);

    // If inexact != 0:
    //   set FI, optionally FR if p_inc != 0;
    //   if (p_fpscr & XX) == 0 -> set XX | FX;
    //   recompute FEX = ((l_new >> 22) & l_new & ENABLE_BITS_MASK) != 0.
    f.local_get(p_inexact).if_(BlockType::Empty);
    f.local_get(l_new)
        .i32_const(FPSCR_FI_MASK | FPSCR_XX_MASK)
        .i32_or()
        .local_set(l_new);
    f.local_get(p_inc).if_(BlockType::Empty);
    f.local_get(l_new)
        .i32_const(FPSCR_FR_MASK)
        .i32_or()
        .local_set(l_new);
    f.end();
    // FX transitions 0 -> 1 only when XX was previously 0.
    f.local_get(p_fpscr)
        .i32_const(FPSCR_XX_MASK)
        .i32_and()
        .i32_eqz()
        .if_(BlockType::Empty);
    f.local_get(l_new)
        .i32_const(FPSCR_FX_MASK)
        .i32_or()
        .local_set(l_new);
    f.end();
    f.end();

    // Recompute FEX (matches `recompute_fpscr_summaries`; VX is unchanged).
    f.local_get(l_new)
        .i32_const(!FPSCR_FEX_MASK)
        .i32_and()
        .local_get(l_new)
        .i32_const(22)
        .i32_shr_u()
        .local_get(l_new)
        .i32_and()
        .i32_const(FPSCR_ENABLE_BITS_MASK)
        .i32_and()
        .i32_const(0)
        .i32_ne()
        .i32_const(30)
        .i32_shl()
        .i32_or();
}

/// `fn apply_status_fprf(fpscr: i32, res_bits: i64, inexact: i32, inc: i32) -> i32`
///
/// Updates `FI`, `FR`, `XX`, `FX`, `FEX`, and `FPRF` for a proven normal or
/// `±0.0` double-precision result.
fn emit_fn_apply_status_fprf() -> Function {
    const P_FPSCR: u32 = 0;
    const P_RES: u32 = 1;
    const P_INEXACT: u32 = 2;
    const P_INC: u32 = 3;
    const L_NEW: u32 = 4; // i32
    const L_SIGN: u32 = 5; // i32

    let mut func = Function::new([(2, ValType::I32)]);
    let mut f = func.instructions();

    emit_update_fpscr_status(&mut f, P_FPSCR, P_INEXACT, P_INC, L_NEW);
    f.i32_const(!FPSCR_FPRF_MASK).i32_and().local_set(L_NEW);

    // sign = (res_bits >> 63) as i32 (0 or 1)
    f.local_get(P_RES)
        .i64_const(63)
        .i64_shr_u()
        .i32_wrap_i64()
        .local_set(L_SIGN);

    // is_zero = (res_bits & MAG_MASK) == 0
    // if zero: fprf = select(0b10010, 0b00010, sign)
    // else:    fprf = select(0b01000, 0b00100, sign)
    f.local_get(L_NEW)
        .i32_const(0b10010 << 12)
        .i32_const(0b00010 << 12)
        .local_get(L_SIGN)
        .select()
        .i32_const(0b01000 << 12)
        .i32_const(0b00100 << 12)
        .local_get(L_SIGN)
        .select()
        .local_get(P_RES)
        .i64_const(MAG_MASK_I64)
        .i64_and()
        .i64_eqz()
        .select()
        .i32_or()
        .end();

    func
}

/// `fn fast_single_round(bits: i64, mode: i32) -> i64`
///
/// Exact port of `PpcCpu::fast_single_round`:
/// - On success: returns `widened | (inexact as u64) | ((incremented as u64) << 1)`.
///   Since `widened` is a normal binary32 widened to binary64 or `±0.0`, its low
///   29 bits are guaranteed zero.
/// - On fallback: returns `4` (bit 2 set).
fn emit_fn_fast_single_round() -> Function {
    const P_BITS: u32 = 0; // i64
    const P_MODE: u32 = 1; // i32 (fpscr & 3)
    const L_EXP: u32 = 2; // i32
    const L_NEG: u32 = 3; // i32
    const L_DISC: u32 = 4; // i32
    const L_TRUNC: u32 = 5; // i32
    const L_INC: u32 = 6; // i32
    const L_ROUND: u32 = 7; // i32

    let mut func = Function::new([(6, ValType::I32)]);
    let mut f = func.instructions();

    // if (bits & MAG_MASK) == 0 { return bits; } (exact zero, bits[0..2] == 0)
    f.local_get(P_BITS)
        .i64_const(MAG_MASK_I64)
        .i64_and()
        .i64_eqz()
        .if_(BlockType::Empty)
        .local_get(P_BITS)
        .return_()
        .end();

    // exp = ((bits >> 52) & 0x7ff) as i32
    // if (exp - 897) >=u 254 { return 4; }
    f.local_get(P_BITS)
        .i64_const(52)
        .i64_shr_u()
        .i32_wrap_i64()
        .i32_const(0x7ff)
        .i32_and()
        .local_tee(L_EXP)
        .i32_const(897)
        .i32_sub()
        .i32_const(254)
        .i32_ge_u()
        .if_(BlockType::Empty)
        .i64_const(4)
        .return_()
        .end();

    // negative = (bits >> 63) as i32
    // discarded = (bits & 0x1fff_ffff) as i32
    // truncated = ((exp - 896) << 23) | (((bits >> 29) as i32) & 0x7f_ffff)
    f.local_get(P_BITS)
        .i64_const(63)
        .i64_shr_u()
        .i32_wrap_i64()
        .local_set(L_NEG)
        .local_get(P_BITS)
        .i32_wrap_i64()
        .i32_const(0x1fff_ffff)
        .i32_and()
        .local_set(L_DISC)
        .local_get(L_EXP)
        .i32_const(896)
        .i32_sub()
        .i32_const(23)
        .i32_shl()
        .local_get(P_BITS)
        .i64_const(29)
        .i64_shr_u()
        .i32_wrap_i64()
        .i32_const(0x7f_ffff)
        .i32_and()
        .i32_or()
        .local_set(L_TRUNC);

    // Compute `increment` based on `mode` (0=RN, 1=RZ, 2=RP, 3=RM).
    f.local_get(P_MODE).i32_eqz().if_(BlockType::Empty);
    // RN: discarded > 0x1000_0000 || (discarded == 0x1000_0000 && (truncated & 1) != 0)
    f.local_get(L_DISC)
        .i32_const(0x1000_0000)
        .i32_gt_u()
        .local_get(L_DISC)
        .i32_const(0x1000_0000)
        .i32_eq()
        .local_get(L_TRUNC)
        .i32_const(1)
        .i32_and()
        .i32_and()
        .i32_or()
        .local_set(L_INC);
    f.else_();
    f.local_get(P_MODE)
        .i32_const(1)
        .i32_eq()
        .if_(BlockType::Empty);
    // RZ: 0
    f.i32_const(0).local_set(L_INC);
    f.else_();
    f.local_get(P_MODE)
        .i32_const(2)
        .i32_eq()
        .if_(BlockType::Empty);
    // RP: !negative && discarded != 0
    f.local_get(L_NEG)
        .i32_eqz()
        .local_get(L_DISC)
        .i32_const(0)
        .i32_ne()
        .i32_and()
        .local_set(L_INC);
    f.else_();
    // RM: negative && discarded != 0
    f.local_get(L_NEG)
        .local_get(L_DISC)
        .i32_const(0)
        .i32_ne()
        .i32_and()
        .local_set(L_INC);
    f.end();
    f.end();
    f.end();

    // rounded = truncated + increment; if rounded >=u 0x7f80_0000 { return 4; }
    f.local_get(L_TRUNC)
        .local_get(L_INC)
        .i32_add()
        .local_tee(L_ROUND)
        .i32_const(0x7f80_0000)
        .i32_ge_u()
        .if_(BlockType::Empty)
        .i64_const(4)
        .return_()
        .end();

    // widened = (bits & SIGN_MASK)
    //         | ((u64(rounded >> 23) + 896) << 52)
    //         | (u64(rounded & 0x7f_ffff) << 29)
    //         | u64(discarded != 0)
    //         | (u64(increment) << 1)
    f.local_get(P_BITS)
        .i64_const(SIGN_MASK_I64)
        .i64_and()
        .local_get(L_ROUND)
        .i32_const(23)
        .i32_shr_u()
        .i32_const(896)
        .i32_add()
        .i64_extend_i32_u()
        .i64_const(52)
        .i64_shl()
        .i64_or()
        .local_get(L_ROUND)
        .i32_const(0x7f_ffff)
        .i32_and()
        .i64_extend_i32_u()
        .i64_const(29)
        .i64_shl()
        .i64_or()
        .local_get(L_DISC)
        .i32_const(0)
        .i32_ne()
        .local_get(L_INC)
        .i32_const(1)
        .i32_shl()
        .i32_or()
        .i64_extend_i32_u()
        .i64_or()
        .end();

    func
}

/// `fn two_sum_single(a_bits: i64, b_bits: i64) -> i64`
///
/// Exact port of `PpcCpu::fp_two_sum_single_bits`:
/// - Returns `0` on exact zero cancellation (`a + b == 0.0`).
/// - Returns `-1` (`u64::MAX`) on fallback.
/// - Otherwise returns adjusted `s_bits` with `exp in 898..=1150`.
fn emit_fn_two_sum_single() -> Function {
    const P_A_BITS: u32 = 0; // i64
    const P_B_BITS: u32 = 1; // i64
    const L_A: u32 = 2; // f64
    const L_B: u32 = 3; // f64
    const L_S: u32 = 4; // f64
    const L_V: u32 = 5; // f64
    const L_ERR: u32 = 6; // f64
    const L_S_BITS: u32 = 7; // i64
    const L_S_EXP: u32 = 8; // i32
    const L_DISC: u32 = 9; // i32

    let mut func = Function::new([
        (5, ValType::F64),
        (1, ValType::I64),
        (2, ValType::I32),
    ]);
    let mut f = func.instructions();

    f.local_get(P_A_BITS)
        .f64_reinterpret_i64()
        .local_tee(L_A)
        .local_get(P_B_BITS)
        .f64_reinterpret_i64()
        .local_tee(L_B)
        .f64_add()
        .local_tee(L_S)
        .f64_const(0.0f64.into())
        .f64_eq()
        .if_(BlockType::Empty)
        .i64_const(0)
        .return_()
        .end();

    // v = s - a; err = (a - (s - v)) + (b - v)
    f.local_get(L_S)
        .local_get(L_A)
        .f64_sub()
        .local_set(L_V)
        .local_get(L_A)
        .local_get(L_S)
        .local_get(L_V)
        .f64_sub()
        .f64_sub()
        .local_get(L_B)
        .local_get(L_V)
        .f64_sub()
        .f64_add()
        .local_set(L_ERR);

    // s_bits = i64.reinterpret_f64(s); s_exp = ((s_bits >> 52) & 0x7ff) as i32
    // if (s_exp - 898) >=u 253 { return -1; }
    f.local_get(L_S)
        .i64_reinterpret_f64()
        .local_tee(L_S_BITS)
        .i64_const(52)
        .i64_shr_u()
        .i32_wrap_i64()
        .i32_const(0x7ff)
        .i32_and()
        .local_tee(L_S_EXP)
        .i32_const(898)
        .i32_sub()
        .i32_const(253)
        .i32_ge_u()
        .if_(BlockType::Empty)
        .i64_const(-1)
        .return_()
        .end();

    // if err == 0.0 { return s_bits; }
    f.local_get(L_ERR)
        .f64_const(0.0f64.into())
        .f64_eq()
        .if_(BlockType::Empty)
        .local_get(L_S_BITS)
        .return_()
        .end();

    // discarded = (s_bits & 0x1fff_ffff) as i32
    // if discarded != 0 && discarded != 0x1000_0000 { return s_bits; }
    f.local_get(L_S_BITS)
        .i32_wrap_i64()
        .i32_const(0x1fff_ffff)
        .i32_and()
        .local_tee(L_DISC)
        .i32_const(0)
        .i32_ne()
        .local_get(L_DISC)
        .i32_const(0x1000_0000)
        .i32_ne()
        .i32_and()
        .if_(BlockType::Empty)
        .local_get(L_S_BITS)
        .return_()
        .end();

    // if ((err_bits ^ s_bits) & SIGN_MASK) == 0 { return s_bits + 1; }
    f.local_get(L_ERR)
        .i64_reinterpret_f64()
        .local_get(L_S_BITS)
        .i64_xor()
        .i64_const(SIGN_MASK_I64)
        .i64_and()
        .i64_eqz()
        .if_(BlockType::Empty)
        .local_get(L_S_BITS)
        .i64_const(1)
        .i64_add()
        .return_()
        .end();

    // if s_exp == 898 && (s_bits & 0x000f_ffff_ffff_ffff) == 0 { return -1; }
    f.local_get(L_S_EXP)
        .i32_const(898)
        .i32_eq()
        .local_get(L_S_BITS)
        .i64_const(0x000f_ffff_ffff_ffff)
        .i64_and()
        .i64_eqz()
        .i32_and()
        .if_(BlockType::Empty)
        .i64_const(-1)
        .return_()
        .end();

    // return s_bits - 1
    f.local_get(L_S_BITS).i64_const(1).i64_sub().end();
    func
}

/// Emit `is_exact_normal_single(bits)` onto the stack (`i32` 0/1).
fn emit_is_exact_normal_single(f: &mut InstructionSink<'_>, bits_local: u32) {
    f.local_get(bits_local)
        .i64_const(52)
        .i64_shr_u()
        .i32_wrap_i64()
        .i32_const(0x7ff)
        .i32_and()
        .i32_const(897)
        .i32_sub()
        .i32_const(254)
        .i32_lt_u()
        .local_get(bits_local)
        .i32_wrap_i64()
        .i32_const(0x1fff_ffff)
        .i32_and()
        .i32_eqz()
        .i32_and();
}

/// Emit `is_exact_normal_or_zero_single(bits)` onto the stack (`i32` 0/1).
fn emit_is_exact_normal_or_zero_single(f: &mut InstructionSink<'_>, bits_local: u32) {
    emit_is_exact_normal_single(f, bits_local);
    f.local_get(bits_local)
        .i64_const(MAG_MASK_I64)
        .i64_and()
        .i64_eqz()
        .i32_or();
}

/// Emit `fp_exact_zero_sum_bits(a_bits, b_bits, mode)` onto the stack (`i64`).
/// Assumes `a_bits` and `b_bits` are both `±0.0`.
fn emit_exact_zero_sum_bits(
    f: &mut InstructionSink<'_>,
    a_local: u32,
    b_local: u32,
    mode_local: u32,
) {
    // -0.0 if (a == -0.0 && b == -0.0) || ((a != b) && mode == 3), else +0.0.
    // Equivalently, since a, b in {0, SIGN_MASK}:
    //   sign_is_neg = ((a & b) != 0) || ((a != b) && (mode == 3))
    f.i64_const(SIGN_MASK_I64)
        .i64_const(0)
        .local_get(a_local)
        .local_get(b_local)
        .i64_and()
        .i64_const(0)
        .i64_ne()
        .local_get(a_local)
        .local_get(b_local)
        .i64_ne()
        .local_get(mode_local)
        .i32_const(3)
        .i32_eq()
        .i32_and()
        .i32_or()
        .select();
}

/// Emit exact-zero return sequence: `G_FP_OK = 1`, `G_FPSCR = apply_status_fprf(fpscr, res, 0, 0)`,
/// `return res`. Expects `res: i64` in `res_local`.
fn emit_return_exact_result(
    f: &mut InstructionSink<'_>,
    fn_apply_fprf: u32,
    fpscr_local: u32,
    res_local: u32,
) {
    f.i32_const(1)
        .global_set(G_FP_OK)
        .local_get(fpscr_local)
        .local_get(res_local)
        .i32_const(0)
        .i32_const(0)
        .call(fn_apply_fprf)
        .global_set(G_FPSCR)
        .local_get(res_local)
        .return_();
}

/// `fn single_binary(a_bits: i64, b_bits: i64, fpscr: i32, op: i32) -> i64`
/// (`op`: 0=Add, 1=Sub, 2=Mul, 3=Div).
///
/// Exact port of `PpcCpu::try_fast_single_binary`.
fn emit_fn_single_binary(
    fn_apply_fprf: u32,
    fn_single_round: u32,
    fn_two_sum_single: u32,
) -> Function {
    const P_A: u32 = 0; // i64
    const P_B: u32 = 1; // i64
    const P_FPSCR: u32 = 2; // i32
    const P_OP: u32 = 3; // i32
    const L_B_EFF: u32 = 4; // i64
    const L_BITS: u32 = 5; // i64
    const L_PACKED: u32 = 6; // i64
    const L_RES: u32 = 7; // i64
    const L_A_ZERO: u32 = 8; // i32
    const L_B_ZERO: u32 = 9; // i32
    const L_MODE: u32 = 10; // i32

    let mut func = Function::new([(4, ValType::I64), (3, ValType::I32)]);
    let mut f = func.instructions();

    // Default G_FP_OK = 0 (fallback).
    f.i32_const(0)
        .global_set(G_FP_OK)
        .local_get(P_A)
        .i64_const(MAG_MASK_I64)
        .i64_and()
        .i64_eqz()
        .local_set(L_A_ZERO)
        .local_get(P_B)
        .i64_const(MAG_MASK_I64)
        .i64_and()
        .i64_eqz()
        .local_set(L_B_ZERO)
        .local_get(P_FPSCR)
        .i32_const(3)
        .i32_and()
        .local_set(L_MODE);

    // if op <= 1 (Add / Sub)
    f.local_get(P_OP)
        .i32_const(1)
        .i32_le_u()
        .if_(BlockType::Empty);
    {
        // b_eff = if op == 1 { b ^ SIGN_MASK } else { b }
        f.local_get(P_B)
            .i64_const(SIGN_MASK_I64)
            .i64_xor()
            .local_get(P_B)
            .local_get(P_OP)
            .select()
            .local_set(L_B_EFF);

        // if a_zero && b_zero
        f.local_get(L_A_ZERO)
            .local_get(L_B_ZERO)
            .i32_and()
            .if_(BlockType::Empty);
        emit_exact_zero_sum_bits(&mut f, P_A, L_B_EFF, L_MODE);
        f.local_set(L_RES);
        emit_return_exact_result(&mut f, fn_apply_fprf, P_FPSCR, L_RES);
        f.end();

        // if a_zero
        f.local_get(L_A_ZERO).if_(BlockType::Empty);
        emit_is_exact_normal_single(&mut f, L_B_EFF);
        f.if_(BlockType::Empty);
        emit_return_exact_result(&mut f, fn_apply_fprf, P_FPSCR, L_B_EFF);
        f.end();
        f.local_get(L_B_EFF).local_set(L_BITS);
        f.else_();
        // else if b_zero
        f.local_get(L_B_ZERO).if_(BlockType::Empty);
        emit_is_exact_normal_single(&mut f, P_A);
        f.if_(BlockType::Empty);
        emit_return_exact_result(&mut f, fn_apply_fprf, P_FPSCR, P_A);
        f.end();
        f.local_get(P_A).local_set(L_BITS);
        f.else_();
        // Both nonzero: check exp_a in 1..=2045 and exp_b in 1..=2045
        f.local_get(P_A)
            .i64_const(52)
            .i64_shr_u()
            .i32_wrap_i64()
            .i32_const(0x7ff)
            .i32_and()
            .i32_const(1)
            .i32_sub()
            .i32_const(2045)
            .i32_ge_u()
            .local_get(L_B_EFF)
            .i64_const(52)
            .i64_shr_u()
            .i32_wrap_i64()
            .i32_const(0x7ff)
            .i32_and()
            .i32_const(1)
            .i32_sub()
            .i32_const(2045)
            .i32_ge_u()
            .i32_or()
            .if_(BlockType::Empty)
            .i64_const(0)
            .return_()
            .end();

        f.local_get(P_A)
            .local_get(L_B_EFF)
            .call(fn_two_sum_single)
            .local_tee(L_BITS)
            .i64_const(-1)
            .i64_eq()
            .if_(BlockType::Empty)
            .i64_const(0)
            .return_()
            .end();

        // Exact cancellation: sum_bits == 0
        f.local_get(L_BITS).i64_eqz().if_(BlockType::Empty);
        // mode == 3 -> -0.0, else +0.0
        f.i64_const(SIGN_MASK_I64)
            .i64_const(0)
            .local_get(L_MODE)
            .i32_const(3)
            .i32_eq()
            .select()
            .local_set(L_RES);
        emit_return_exact_result(&mut f, fn_apply_fprf, P_FPSCR, L_RES);
        f.end();
        f.end();
        f.end();
    }
    f.else_();
    {
        // Mul (op == 2) or Div (op == 3): both operands must be exact normal or zero single.
        emit_is_exact_normal_or_zero_single(&mut f, P_A);
        emit_is_exact_normal_or_zero_single(&mut f, P_B);
        f.i32_and().i32_eqz().if_(BlockType::Empty);
        f.i64_const(0).return_();
        f.end();

        f.local_get(P_OP)
            .i32_const(2)
            .i32_eq()
            .if_(BlockType::Empty);
        {
            // Multiply
            f.local_get(L_A_ZERO)
                .local_get(L_B_ZERO)
                .i32_or()
                .if_(BlockType::Empty);
            f.local_get(P_A)
                .local_get(P_B)
                .i64_xor()
                .i64_const(SIGN_MASK_I64)
                .i64_and()
                .local_set(L_RES);
            emit_return_exact_result(&mut f, fn_apply_fprf, P_FPSCR, L_RES);
            f.end();

            f.local_get(P_A)
                .f64_reinterpret_i64()
                .local_get(P_B)
                .f64_reinterpret_i64()
                .f64_mul()
                .i64_reinterpret_f64()
                .local_set(L_BITS);
        }
        f.else_();
        {
            // Divide
            f.local_get(L_B_ZERO).if_(BlockType::Empty);
            f.i64_const(0).return_();
            f.end();

            f.local_get(L_A_ZERO).if_(BlockType::Empty);
            f.local_get(P_A)
                .local_get(P_B)
                .i64_xor()
                .i64_const(SIGN_MASK_I64)
                .i64_and()
                .local_set(L_RES);
            emit_return_exact_result(&mut f, fn_apply_fprf, P_FPSCR, L_RES);
            f.end();

            f.local_get(P_A)
                .f64_reinterpret_i64()
                .local_get(P_B)
                .f64_reinterpret_i64()
                .f64_div()
                .i64_reinterpret_f64()
                .local_set(L_BITS);
        }
        f.end();
    }
    f.end();

    // Shared epilogue: require exp in 898..=1150, round, reject largest-finite single.
    f.local_get(L_BITS)
        .i64_const(52)
        .i64_shr_u()
        .i32_wrap_i64()
        .i32_const(0x7ff)
        .i32_and()
        .i32_const(898)
        .i32_sub()
        .i32_const(253)
        .i32_ge_u()
        .if_(BlockType::Empty)
        .i64_const(0)
        .return_()
        .end();

    f.local_get(L_BITS)
        .local_get(L_MODE)
        .call(fn_single_round)
        .local_tee(L_PACKED)
        .i64_const(4)
        .i64_and()
        .i64_const(0)
        .i64_ne()
        .if_(BlockType::Empty)
        .i64_const(0)
        .return_()
        .end();

    f.local_get(L_PACKED)
        .i64_const(!7i64)
        .i64_and()
        .local_tee(L_RES)
        .i64_const(MAG_MASK_I64)
        .i64_and()
        .i64_const(MAX_SINGLE_AS_F64_MAG)
        .i64_eq()
        .if_(BlockType::Empty)
        .i64_const(0)
        .return_()
        .end();

    f.i32_const(1)
        .global_set(G_FP_OK)
        .local_get(P_FPSCR)
        .local_get(L_RES)
        .local_get(L_PACKED)
        .i32_wrap_i64()
        .i32_const(1)
        .i32_and()
        .local_get(L_PACKED)
        .i32_wrap_i64()
        .i32_const(1)
        .i32_shr_u()
        .i32_const(1)
        .i32_and()
        .call(fn_apply_fprf)
        .global_set(G_FPSCR)
        .local_get(L_RES)
        .end();

    func
}

/// `fn single_mul_add(a: i64, c: i64, b: i64, fpscr: i32, flags: i32) -> i64`
/// (`flags`: bit 0 = `subtract_b`, bit 1 = `negate_result`).
///
/// Exact port of `PpcCpu::try_fast_single_mul_add`.
fn emit_fn_single_mul_add(
    fn_apply_fprf: u32,
    fn_single_round: u32,
    fn_two_sum_single: u32,
) -> Function {
    const P_A: u32 = 0; // i64
    const P_C: u32 = 1; // i64
    const P_B: u32 = 2; // i64
    const P_FPSCR: u32 = 3; // i32
    const P_FLAGS: u32 = 4; // i32
    const L_B_EFF: u32 = 5; // i64
    const L_NEGATE: u32 = 6; // i64
    const L_PROD_BITS: u32 = 7; // i64
    const L_BITS: u32 = 8; // i64
    const L_PACKED: u32 = 9; // i64
    const L_RES: u32 = 10; // i64
    const L_MODE: u32 = 11; // i32
    const L_B_ZERO: u32 = 12; // i32

    let mut func = Function::new([(6, ValType::I64), (2, ValType::I32)]);
    let mut f = func.instructions();

    f.i32_const(0).global_set(G_FP_OK);

    // Require all three operands to be exact normal singles or ±0.0.
    emit_is_exact_normal_or_zero_single(&mut f, P_A);
    emit_is_exact_normal_or_zero_single(&mut f, P_C);
    f.i32_and();
    emit_is_exact_normal_or_zero_single(&mut f, P_B);
    f.i32_and().i32_eqz().if_(BlockType::Empty);
    f.i64_const(0).return_();
    f.end();

    // b_eff = if (flags & 1) != 0 { b ^ SIGN_MASK } else { b }
    // negate = if (flags & 2) != 0 { SIGN_MASK } else { 0 }
    f.local_get(P_B)
        .i64_const(SIGN_MASK_I64)
        .i64_xor()
        .local_get(P_B)
        .local_get(P_FLAGS)
        .i32_const(1)
        .i32_and()
        .select()
        .local_set(L_B_EFF)
        .i64_const(SIGN_MASK_I64)
        .i64_const(0)
        .local_get(P_FLAGS)
        .i32_const(2)
        .i32_and()
        .select()
        .local_set(L_NEGATE)
        .local_get(P_FPSCR)
        .i32_const(3)
        .i32_and()
        .local_set(L_MODE)
        .local_get(L_B_EFF)
        .i64_const(MAG_MASK_I64)
        .i64_and()
        .i64_eqz()
        .local_set(L_B_ZERO);

    // If a == 0 || c == 0
    f.local_get(P_A)
        .i64_const(MAG_MASK_I64)
        .i64_and()
        .i64_eqz()
        .local_get(P_C)
        .i64_const(MAG_MASK_I64)
        .i64_and()
        .i64_eqz()
        .i32_or()
        .if_(BlockType::Empty);
    {
        f.local_get(P_A)
            .local_get(P_C)
            .i64_xor()
            .i64_const(SIGN_MASK_I64)
            .i64_and()
            .local_set(L_PROD_BITS);
        f.local_get(L_B_ZERO).if_(BlockType::Empty);
        emit_exact_zero_sum_bits(&mut f, L_PROD_BITS, L_B_EFF, L_MODE);
        f.local_get(L_NEGATE).i64_xor().local_set(L_RES);
        f.else_();
        f.local_get(L_B_EFF)
            .local_get(L_NEGATE)
            .i64_xor()
            .local_set(L_RES);
        f.end();
        emit_return_exact_result(&mut f, fn_apply_fprf, P_FPSCR, L_RES);
    }
    f.end();

    // prod = a * c (exact in binary64 since both have 24-bit significands)
    f.local_get(P_A)
        .f64_reinterpret_i64()
        .local_get(P_C)
        .f64_reinterpret_i64()
        .f64_mul()
        .i64_reinterpret_f64()
        .local_set(L_PROD_BITS);

    f.local_get(L_B_ZERO).if_(BlockType::Empty);
    {
        // Require exp(prod) in 898..=1150
        f.local_get(L_PROD_BITS)
            .i64_const(52)
            .i64_shr_u()
            .i32_wrap_i64()
            .i32_const(0x7ff)
            .i32_and()
            .i32_const(898)
            .i32_sub()
            .i32_const(253)
            .i32_ge_u()
            .if_(BlockType::Empty)
            .i64_const(0)
            .return_()
            .end();
        f.local_get(L_PROD_BITS).local_set(L_BITS);
    }
    f.else_();
    {
        f.local_get(L_PROD_BITS)
            .local_get(L_B_EFF)
            .call(fn_two_sum_single)
            .local_tee(L_BITS)
            .i64_const(-1)
            .i64_eq()
            .if_(BlockType::Empty)
            .i64_const(0)
            .return_()
            .end();
        f.local_get(L_BITS).i64_eqz().if_(BlockType::Empty);
        f.i64_const(SIGN_MASK_I64)
            .i64_const(0)
            .local_get(L_MODE)
            .i32_const(3)
            .i32_eq()
            .select()
            .local_get(L_NEGATE)
            .i64_xor()
            .local_set(L_RES);
        emit_return_exact_result(&mut f, fn_apply_fprf, P_FPSCR, L_RES);
        f.end();
    }
    f.end();

    // Round via fast_single_round and reject largest finite single.
    f.local_get(L_BITS)
        .local_get(L_MODE)
        .call(fn_single_round)
        .local_tee(L_PACKED)
        .i64_const(4)
        .i64_and()
        .i64_const(0)
        .i64_ne()
        .if_(BlockType::Empty)
        .i64_const(0)
        .return_()
        .end();

    f.local_get(L_PACKED)
        .i64_const(!7i64)
        .i64_and()
        .local_tee(L_RES)
        .i64_const(MAG_MASK_I64)
        .i64_and()
        .i64_const(MAX_SINGLE_AS_F64_MAG)
        .i64_eq()
        .if_(BlockType::Empty)
        .i64_const(0)
        .return_()
        .end();

    // Apply negate_result to the rounded value.
    f.local_get(L_RES)
        .local_get(L_NEGATE)
        .i64_xor()
        .local_set(L_RES);

    f.i32_const(1)
        .global_set(G_FP_OK)
        .local_get(P_FPSCR)
        .local_get(L_RES)
        .local_get(L_PACKED)
        .i32_wrap_i64()
        .i32_const(1)
        .i32_and()
        .local_get(L_PACKED)
        .i32_wrap_i64()
        .i32_const(1)
        .i32_shr_u()
        .i32_const(1)
        .i32_and()
        .call(fn_apply_fprf)
        .global_set(G_FPSCR)
        .local_get(L_RES)
        .end();

    func
}

/// `fn frsp(b_bits: i64, fpscr: i32) -> i64`
///
/// Exact port of `PpcCpu::try_fast_frsp`.
fn emit_fn_frsp(fn_apply_fprf: u32, fn_single_round: u32) -> Function {
    const P_B: u32 = 0; // i64
    const P_FPSCR: u32 = 1; // i32
    const L_PACKED: u32 = 2; // i64
    const L_RES: u32 = 3; // i64

    let mut func = Function::new([(2, ValType::I64)]);
    let mut f = func.instructions();

    f.i32_const(0)
        .global_set(G_FP_OK)
        .local_get(P_B)
        .local_get(P_FPSCR)
        .i32_const(3)
        .i32_and()
        .call(fn_single_round)
        .local_tee(L_PACKED)
        .i64_const(4)
        .i64_and()
        .i64_const(0)
        .i64_ne()
        .if_(BlockType::Empty)
        .i64_const(0)
        .return_()
        .end();

    f.local_get(L_PACKED)
        .i64_const(!7i64)
        .i64_and()
        .local_set(L_RES)
        .i32_const(1)
        .global_set(G_FP_OK)
        .local_get(P_FPSCR)
        .local_get(L_RES)
        .local_get(L_PACKED)
        .i32_wrap_i64()
        .i32_const(1)
        .i32_and()
        .local_get(L_PACKED)
        .i32_wrap_i64()
        .i32_const(1)
        .i32_shr_u()
        .i32_const(1)
        .i32_and()
        .call(fn_apply_fprf)
        .global_set(G_FPSCR)
        .local_get(L_RES)
        .end();

    func
}

/// Emit Dekker's `TwoProd(x, y)` into `(p_local, err_local)` where `x * y = p + err`
/// exactly (assuming `x, y, p` are safely within the non-overflowing, non-underflowing
/// normal exponent band).
#[allow(clippy::too_many_arguments)]
fn emit_dekker_two_prod(
    f: &mut InstructionSink<'_>,
    l_x: u32,
    l_y: u32,
    l_p: u32,
    l_err: u32,
    l_xhi: u32,
    l_xlo: u32,
    l_yhi: u32,
    l_ylo: u32,
    l_tmp: u32,
) {
    // p = x * y
    f.local_get(l_x).local_get(l_y).f64_mul().local_set(l_p);
    // tx = x * C; x_hi = tx - (tx - x); x_lo = x - x_hi
    f.local_get(l_x)
        .f64_const(DEKKER_SPLIT.into())
        .f64_mul()
        .local_tee(l_tmp)
        .local_get(l_tmp)
        .local_get(l_x)
        .f64_sub()
        .f64_sub()
        .local_set(l_xhi)
        .local_get(l_x)
        .local_get(l_xhi)
        .f64_sub()
        .local_set(l_xlo);
    // ty = y * C; y_hi = ty - (ty - y); y_lo = y - y_hi
    f.local_get(l_y)
        .f64_const(DEKKER_SPLIT.into())
        .f64_mul()
        .local_tee(l_tmp)
        .local_get(l_tmp)
        .local_get(l_y)
        .f64_sub()
        .f64_sub()
        .local_set(l_yhi)
        .local_get(l_y)
        .local_get(l_yhi)
        .f64_sub()
        .local_set(l_ylo);
    // err = (((x_hi * y_hi - p) + x_hi * y_lo) + x_lo * y_hi) + x_lo * y_lo
    f.local_get(l_xhi)
        .local_get(l_yhi)
        .f64_mul()
        .local_get(l_p)
        .f64_sub()
        .local_get(l_xhi)
        .local_get(l_ylo)
        .f64_mul()
        .f64_add()
        .local_get(l_xlo)
        .local_get(l_yhi)
        .f64_mul()
        .f64_add()
        .local_get(l_xlo)
        .local_get(l_ylo)
        .f64_mul()
        .f64_add()
        .local_set(l_err);
}

/// `fn double_binary(a_bits: i64, b_bits: i64, fpscr: i32, op: i32) -> i64`
/// (`op`: 0=Add, 1=Sub, 2=Mul, 3=Div).
///
/// Exact native `f64` fast path when `FPSCR[RN] == 0` (round-to-nearest-even):
/// - `Add`/`Sub`: Knuth's `TwoSum` for exact `FI`/`FR` over biased exponents `55..=2044` (+ exact `±0.0`).
/// - `Mul`: Dekker's `TwoProd` for exact `FI`/`FR` over `exp(a), exp(b) in 55..=1500` and `exp(p) in 108..=2044` (+ exact `±0.0`).
/// - `Div`: Dekker's `TwoProd(q, b)` + Sterbenz exact remainder `a - p` over `exp(a), exp(b), exp(q) in 108..=1500` (+ exact `±0.0 / nonzero`).
fn emit_fn_double_binary(fn_apply_fprf: u32) -> Function {
    const P_A: u32 = 0; // i64
    const P_B: u32 = 1; // i64
    const P_FPSCR: u32 = 2; // i32
    const P_OP: u32 = 3; // i32
    // i64 locals: 4..8
    const L_B_EFF: u32 = 4;
    const L_RES_BITS: u32 = 5;
    // i32 locals: 6..11
    const L_A_ZERO: u32 = 6;
    const L_B_ZERO: u32 = 7;
    const L_EXP_A: u32 = 8;
    const L_EXP_B: u32 = 9;
    const L_INEXACT: u32 = 10;
    const L_FR: u32 = 11;
    // f64 locals: 12..23
    const L_A: u32 = 12;
    const L_B: u32 = 13;
    const L_R: u32 = 14;
    const L_V: u32 = 15;
    const L_ERR: u32 = 16;
    const L_XHI: u32 = 17;
    const L_XLO: u32 = 18;
    const L_YHI: u32 = 19;
    const L_YLO: u32 = 20;
    const L_TMPF: u32 = 21;
    const L_PROD: u32 = 22;

    let mut func = Function::new([
        (2, ValType::I64),
        (6, ValType::I32),
        (11, ValType::F64),
    ]);
    let mut f = func.instructions();

    // Default fallback; require RN == 0 (nearest-ties-to-even).
    f.i32_const(0)
        .global_set(G_FP_OK)
        .local_get(P_FPSCR)
        .i32_const(3)
        .i32_and()
        .if_(BlockType::Empty)
        .i64_const(0)
        .return_()
        .end();

    f.local_get(P_A)
        .i64_const(MAG_MASK_I64)
        .i64_and()
        .i64_eqz()
        .local_set(L_A_ZERO)
        .local_get(P_B)
        .i64_const(MAG_MASK_I64)
        .i64_and()
        .i64_eqz()
        .local_set(L_B_ZERO)
        .local_get(P_A)
        .i64_const(52)
        .i64_shr_u()
        .i32_wrap_i64()
        .i32_const(0x7ff)
        .i32_and()
        .local_set(L_EXP_A)
        .local_get(P_B)
        .i64_const(52)
        .i64_shr_u()
        .i32_wrap_i64()
        .i32_const(0x7ff)
        .i32_and()
        .local_set(L_EXP_B);

    // Add (0) / Sub (1)
    f.local_get(P_OP)
        .i32_const(1)
        .i32_le_u()
        .if_(BlockType::Empty);
    {
        f.local_get(P_B)
            .i64_const(SIGN_MASK_I64)
            .i64_xor()
            .local_get(P_B)
            .local_get(P_OP)
            .select()
            .local_set(L_B_EFF);

        // Both zero under RN == 0: -0.0 iff both are -0.0.
        f.local_get(L_A_ZERO)
            .local_get(L_B_ZERO)
            .i32_and()
            .if_(BlockType::Empty);
        f.local_get(P_A)
            .local_get(L_B_EFF)
            .i64_and()
            .i64_const(SIGN_MASK_I64)
            .i64_and()
            .local_set(L_RES_BITS);
        emit_return_exact_result(&mut f, fn_apply_fprf, P_FPSCR, L_RES_BITS);
        f.end();

        // One zero and other normal (exp in 1..=2046).
        f.local_get(L_A_ZERO).if_(BlockType::Empty);
        f.local_get(L_EXP_B)
            .i32_const(1)
            .i32_sub()
            .i32_const(2046)
            .i32_lt_u()
            .if_(BlockType::Empty);
        emit_return_exact_result(&mut f, fn_apply_fprf, P_FPSCR, L_B_EFF);
        f.end();
        f.i64_const(0).return_();
        f.end();

        f.local_get(L_B_ZERO).if_(BlockType::Empty);
        f.local_get(L_EXP_A)
            .i32_const(1)
            .i32_sub()
            .i32_const(2046)
            .i32_lt_u()
            .if_(BlockType::Empty);
        emit_return_exact_result(&mut f, fn_apply_fprf, P_FPSCR, P_A);
        f.end();
        f.i64_const(0).return_();
        f.end();

        // Both nonzero: require exp_a, exp_b in 55..=2044.
        f.local_get(L_EXP_A)
            .i32_const(55)
            .i32_sub()
            .i32_const(2044 - 55 + 1)
            .i32_ge_u()
            .local_get(L_EXP_B)
            .i32_const(55)
            .i32_sub()
            .i32_const(2044 - 55 + 1)
            .i32_ge_u()
            .i32_or()
            .if_(BlockType::Empty)
            .i64_const(0)
            .return_()
            .end();

        // Knuth TwoSum: r = a + b_eff; v = r - a; err = (a - (r - v)) + (b_eff - v)
        f.local_get(P_A)
            .f64_reinterpret_i64()
            .local_tee(L_A)
            .local_get(L_B_EFF)
            .f64_reinterpret_i64()
            .local_tee(L_B)
            .f64_add()
            .local_tee(L_R)
            .f64_const(0.0f64.into())
            .f64_eq()
            .if_(BlockType::Empty);
        // Exact cancellation under RN == 0 produces +0.0.
        f.i64_const(0).local_set(L_RES_BITS);
        emit_return_exact_result(&mut f, fn_apply_fprf, P_FPSCR, L_RES_BITS);
        f.end();

        f.local_get(L_R)
            .i64_reinterpret_f64()
            .local_tee(L_RES_BITS)
            .i64_const(52)
            .i64_shr_u()
            .i32_wrap_i64()
            .i32_const(0x7ff)
            .i32_and()
            .i32_const(55)
            .i32_sub()
            .i32_const(2044 - 55 + 1)
            .i32_ge_u()
            .if_(BlockType::Empty)
            .i64_const(0)
            .return_()
            .end();

        f.local_get(L_R)
            .local_get(L_A)
            .f64_sub()
            .local_set(L_V)
            .local_get(L_A)
            .local_get(L_R)
            .local_get(L_V)
            .f64_sub()
            .f64_sub()
            .local_get(L_B)
            .local_get(L_V)
            .f64_sub()
            .f64_add()
            .local_tee(L_ERR)
            .f64_const(0.0f64.into())
            .f64_ne()
            .local_set(L_INEXACT);

        // fr = inexact && ((err_bits ^ res_bits) < 0)
        f.local_get(L_INEXACT)
            .local_get(L_ERR)
            .i64_reinterpret_f64()
            .local_get(L_RES_BITS)
            .i64_xor()
            .i64_const(SIGN_MASK_I64)
            .i64_and()
            .i64_const(0)
            .i64_ne()
            .i32_and()
            .local_set(L_FR);
    }
    f.else_();
    {
        f.local_get(P_OP)
            .i32_const(2)
            .i32_eq()
            .if_(BlockType::Empty);
        {
            // Multiply (op == 2)
            // Zero * finite = ±0.0 exact (both exponents <= 2046).
            f.local_get(L_A_ZERO)
                .local_get(L_B_ZERO)
                .i32_or()
                .if_(BlockType::Empty);
            f.local_get(L_EXP_A)
                .i32_const(2046)
                .i32_le_u()
                .local_get(L_EXP_B)
                .i32_const(2046)
                .i32_le_u()
                .i32_and()
                .if_(BlockType::Empty);
            f.local_get(P_A)
                .local_get(P_B)
                .i64_xor()
                .i64_const(SIGN_MASK_I64)
                .i64_and()
                .local_set(L_RES_BITS);
            emit_return_exact_result(&mut f, fn_apply_fprf, P_FPSCR, L_RES_BITS);
            f.end();
            f.i64_const(0).return_();
            f.end();

            // Require exp_a, exp_b in 55..=1500.
            f.local_get(L_EXP_A)
                .i32_const(55)
                .i32_sub()
                .i32_const(1500 - 55 + 1)
                .i32_ge_u()
                .local_get(L_EXP_B)
                .i32_const(55)
                .i32_sub()
                .i32_const(1500 - 55 + 1)
                .i32_ge_u()
                .i32_or()
                .if_(BlockType::Empty)
                .i64_const(0)
                .return_()
                .end();

            f.local_get(P_A)
                .f64_reinterpret_i64()
                .local_set(L_A)
                .local_get(P_B)
                .f64_reinterpret_i64()
                .local_set(L_B);

            // Check product exponent in 108..=2044 before Dekker split.
            f.local_get(L_A)
                .local_get(L_B)
                .f64_mul()
                .local_tee(L_R)
                .i64_reinterpret_f64()
                .local_tee(L_RES_BITS)
                .i64_const(52)
                .i64_shr_u()
                .i32_wrap_i64()
                .i32_const(0x7ff)
                .i32_and()
                .i32_const(108)
                .i32_sub()
                .i32_const(2044 - 108 + 1)
                .i32_ge_u()
                .if_(BlockType::Empty)
                .i64_const(0)
                .return_()
                .end();

            emit_dekker_two_prod(
                &mut f, L_A, L_B, L_R, L_ERR, L_XHI, L_XLO, L_YHI, L_YLO, L_TMPF,
            );
            f.local_get(L_ERR)
                .f64_const(0.0f64.into())
                .f64_ne()
                .local_set(L_INEXACT);
            f.local_get(L_INEXACT)
                .local_get(L_ERR)
                .i64_reinterpret_f64()
                .local_get(L_RES_BITS)
                .i64_xor()
                .i64_const(SIGN_MASK_I64)
                .i64_and()
                .i64_const(0)
                .i64_ne()
                .i32_and()
                .local_set(L_FR);
        }
        f.else_();
        {
            // Divide (op == 3)
            f.local_get(L_B_ZERO).if_(BlockType::Empty);
            f.i64_const(0).return_();
            f.end();

            // 0.0 / finite_nonzero = ±0.0 exact.
            f.local_get(L_A_ZERO).if_(BlockType::Empty);
            f.local_get(L_EXP_B)
                .i32_const(2046)
                .i32_le_u()
                .if_(BlockType::Empty);
            f.local_get(P_A)
                .local_get(P_B)
                .i64_xor()
                .i64_const(SIGN_MASK_I64)
                .i64_and()
                .local_set(L_RES_BITS);
            emit_return_exact_result(&mut f, fn_apply_fprf, P_FPSCR, L_RES_BITS);
            f.end();
            f.i64_const(0).return_();
            f.end();

            // Require exp_a, exp_b in 108..=1500 and exp(q) in 108..=1500.
            f.local_get(L_EXP_A)
                .i32_const(108)
                .i32_sub()
                .i32_const(1500 - 108 + 1)
                .i32_ge_u()
                .local_get(L_EXP_B)
                .i32_const(108)
                .i32_sub()
                .i32_const(1500 - 108 + 1)
                .i32_ge_u()
                .i32_or()
                .if_(BlockType::Empty)
                .i64_const(0)
                .return_()
                .end();

            f.local_get(P_A)
                .f64_reinterpret_i64()
                .local_tee(L_A)
                .local_get(P_B)
                .f64_reinterpret_i64()
                .local_tee(L_B)
                .f64_div()
                .local_tee(L_R)
                .i64_reinterpret_f64()
                .local_tee(L_RES_BITS)
                .i64_const(52)
                .i64_shr_u()
                .i32_wrap_i64()
                .i32_const(0x7ff)
                .i32_and()
                .i32_const(108)
                .i32_sub()
                .i32_const(1500 - 108 + 1)
                .i32_ge_u()
                .if_(BlockType::Empty)
                .i64_const(0)
                .return_()
                .end();

            // Dekker TwoProd(q, b) = (L_PROD, L_ERR); exact d = a - L_PROD (Sterbenz).
            emit_dekker_two_prod(
                &mut f, L_R, L_B, L_PROD, L_ERR, L_XHI, L_XLO, L_YHI, L_YLO, L_TMPF,
            );
            f.local_get(L_A)
                .local_get(L_PROD)
                .f64_sub()
                .local_tee(L_V)
                .local_get(L_ERR)
                .f64_ne()
                .local_set(L_INEXACT);

            // fr = inexact && ((a < 0) == (d > err))
            f.local_get(L_INEXACT)
                .local_get(P_A)
                .i64_const(63)
                .i64_shr_u()
                .i32_wrap_i64()
                .local_get(L_V)
                .local_get(L_ERR)
                .f64_gt()
                .i32_eq()
                .i32_and()
                .local_set(L_FR);
        }
        f.end();
    }
    f.end();

    f.i32_const(1)
        .global_set(G_FP_OK)
        .local_get(P_FPSCR)
        .local_get(L_RES_BITS)
        .local_get(L_INEXACT)
        .local_get(L_FR)
        .call(fn_apply_fprf)
        .global_set(G_FPSCR)
        .local_get(L_RES_BITS)
        .end();

    func
}

/// `fn fctiw(b_bits: i64, fpscr: i32, toward_zero: i32) -> i64`
///
/// Exact port of `PpcCpu::fast_convert_to_i32` for `fctiwz` (`toward_zero=1`)
/// and `fctiw` (`toward_zero=0`, all 4 `FPSCR[RN]` modes). Does NOT touch `FPRF`.
fn emit_fn_fctiw() -> Function {
    const P_B: u32 = 0; // i64
    const P_FPSCR: u32 = 1; // i32
    const P_TZ: u32 = 2; // i32
    const L_VAL: u32 = 3; // f64
    const L_TRUNC: u32 = 4; // f64
    const L_ROUND: u32 = 5; // f64
    const L_MODE: u32 = 6; // i32
    const L_INEXACT: u32 = 7; // i32
    const L_FR: u32 = 8; // i32
    const L_NEW_FPSCR: u32 = 9; // i32

    let mut func = Function::new([(3, ValType::F64), (4, ValType::I32)]);
    let mut f = func.instructions();

    f.i32_const(0)
        .global_set(G_FP_OK)
        .local_get(P_B)
        .f64_reinterpret_i64()
        .local_tee(L_VAL)
        .f64_trunc()
        .local_set(L_TRUNC);

    // Select rounded value according to toward_zero / FPSCR[RN].
    f.local_get(P_TZ).if_(BlockType::Empty);
    f.local_get(L_TRUNC).local_set(L_ROUND);
    f.else_();
    f.local_get(P_FPSCR)
        .i32_const(3)
        .i32_and()
        .local_tee(L_MODE)
        .i32_eqz()
        .if_(BlockType::Empty);
    f.local_get(L_VAL).f64_nearest().local_set(L_ROUND);
    f.else_();
    f.local_get(L_MODE)
        .i32_const(1)
        .i32_eq()
        .if_(BlockType::Empty);
    f.local_get(L_TRUNC).local_set(L_ROUND);
    f.else_();
    f.local_get(L_MODE)
        .i32_const(2)
        .i32_eq()
        .if_(BlockType::Empty);
    f.local_get(L_VAL).f64_ceil().local_set(L_ROUND);
    f.else_();
    f.local_get(L_VAL).f64_floor().local_set(L_ROUND);
    f.end();
    f.end();
    f.end();
    f.end();

    // Require rounded in [-2147483648.0, 2147483647.0] (also rejects NaN and ±Inf!).
    f.local_get(L_ROUND)
        .f64_const((-2_147_483_648.0f64).into())
        .f64_ge()
        .local_get(L_ROUND)
        .f64_const(2_147_483_647.0f64.into())
        .f64_le()
        .i32_and()
        .i32_eqz()
        .if_(BlockType::Empty)
        .i64_const(0)
        .return_()
        .end();

    // inexact = (rounded != val); fr = abs(rounded) > abs(truncated)
    f.local_get(L_ROUND)
        .local_get(L_VAL)
        .f64_ne()
        .local_set(L_INEXACT)
        .local_get(L_ROUND)
        .f64_abs()
        .local_get(L_TRUNC)
        .f64_abs()
        .f64_gt()
        .local_set(L_FR);

    emit_update_fpscr_status(&mut f, P_FPSCR, L_INEXACT, L_FR, L_NEW_FPSCR);
    f.global_set(G_FPSCR)
        .i32_const(1)
        .global_set(G_FP_OK)
        .local_get(L_ROUND)
        .i32_trunc_f64_s()
        .i64_extend_i32_u()
        .end();

    func
}
