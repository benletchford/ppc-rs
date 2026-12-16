//! `extern "C"` helpers called from generated code.
//!
//! Every helper returns a `u64`: the low 32 bits carry a loaded value (when
//! there is one) and bit 32 ([`FAULT`]) is set when the instruction stopped the
//! run. A stopping helper records the result in [`JitCtx`] and leaves
//! `cpu.pc` at the faulting instruction, exactly like the interpreter.
//! Panics are caught before crossing the C ABI, carried through a normal
//! native return, and resumed by the session. Guest instructions are not retried.

use super::JitCtx;
use crate::{
    ApDouble, ApRound, FPSCR_VXIDI, FPSCR_VXSOFT, FPSCR_VXZDZ, Float, FpBinaryOperation,
    FpMulAddControl, PpcAlignmentPolicy, PpcCpu, PpcException, PpcMemoryAccess, PpcStepResult,
};

pub(super) const FAULT_BIT: u32 = 32;
const FAULT: u64 = 1 << FAULT_BIT;

/// Catch inside the Rust helper, never across a generated frame. Mutable CPU
/// and host memory may be partially updated, so this only transports the panic;
/// the session resumes unwinding immediately instead of continuing execution.
fn guard(ctx: *mut JitCtx, pc: Option<u32>, body: impl FnOnce(&mut JitCtx) -> u64) -> u64 {
    // SAFETY: generated code passes its live session context, exclusively for
    // this helper call; no reference from the helper survives its return.
    let ctx = unsafe { &mut *ctx };
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| body(ctx))) {
        Ok(result) => result,
        Err(payload) => {
            ctx.panic = Some(payload);
            if let Some(pc) = pc {
                // SAFETY: the CPU is live and exclusively owned by the session.
                unsafe { (*ctx.cpu).pc = pc };
                FAULT
            } else {
                // The epoch helper returns a boolean: force a region exit.
                1
            }
        }
    }
}

// Compact argument shared by floating-point helpers and the emitter.
const FP_REGISTER_MASK: u32 = 31;
const FP_A_SHIFT: u32 = 5;
const FP_B_SHIFT: u32 = 10;
const FP_OPERATION_SHIFT: u32 = 15;
const FP_OPERATION_MASK: u32 = 7;
const FP_RECORD_BIT: u32 = 1 << 18;

// Compact argument for single-precision multiply-add (`fmadds`/`fmsubs`/
// `fnmadds`/`fnmsubs`).
const FP_FMA_C_SHIFT: u32 = 10;
const FP_FMA_B_SHIFT: u32 = 15;
const FP_FMA_SUBTRACT_B_BIT: u32 = 1 << 20;
const FP_FMA_NEGATE_BIT: u32 = 1 << 21;
const FP_FMA_RECORD_BIT: u32 = 1 << 22;

pub(super) fn fp_fields(dest: u8, a: u8, b: u8, operation: u32, record: bool) -> u32 {
    u32::from(dest)
        | (u32::from(a) << FP_A_SHIFT)
        | (u32::from(b) << FP_B_SHIFT)
        | (operation << FP_OPERATION_SHIFT)
        | if record { FP_RECORD_BIT } else { 0 }
}

pub(super) fn fp_mul_add_fields(
    frt: u8,
    fra: u8,
    frc: u8,
    frb: u8,
    subtract_b: bool,
    negate_result: bool,
    record: bool,
) -> u32 {
    u32::from(frt)
        | (u32::from(fra) << FP_A_SHIFT)
        | (u32::from(frc) << FP_FMA_C_SHIFT)
        | (u32::from(frb) << FP_FMA_B_SHIFT)
        | if subtract_b { FP_FMA_SUBTRACT_B_BIT } else { 0 }
        | if negate_result { FP_FMA_NEGATE_BIT } else { 0 }
        | if record { FP_FMA_RECORD_BIT } else { 0 }
}

/// Execute a decoded double-precision operation or ordered comparison.
pub(super) extern "C" fn double_op(ctx: *mut JitCtx, fields: u32, pc: u32) -> u64 {
    guard(ctx, Some(pc), |ctx| {
        let cpu = unsafe { &mut *ctx.cpu };
        if !cpu.msr_fp_available() {
            return stop(
                ctx,
                pc,
                PpcStepResult::Exception(PpcException::FloatingPointUnavailable),
            );
        }
        let dest = (fields & FP_REGISTER_MASK) as u8;
        let a = cpu.fpr[((fields >> FP_A_SHIFT) & FP_REGISTER_MASK) as usize];
        let b = cpu.fpr[((fields >> FP_B_SHIFT) & FP_REGISTER_MASK) as usize];
        let rc = fields & FP_RECORD_BIT != 0;
        match (fields >> FP_OPERATION_SHIFT) & FP_OPERATION_MASK {
            0 => {
                if let Some(value) = cpu
                    .fast_convert_to_i32(b, ApRound::TowardZero)
                    .or_else(|| cpu.fp_convert_to_i32(b, ApRound::TowardZero))
                {
                    cpu.fpr[dest as usize] = u64::from(value);
                }
                cpu.finish_fp_record(rc);
            }
            1 => {
                let mut result = ApDouble::from_bits(u128::from(a))
                    .div_r(ApDouble::from_bits(u128::from(b)), cpu.fp_rounding_mode());
                let truncated = ApDouble::from_bits(u128::from(a))
                    .div_r(ApDouble::from_bits(u128::from(b)), ApRound::TowardZero)
                    .value;
                let default = if PpcCpu::fp_is_zero(a) && PpcCpu::fp_is_zero(b) {
                    FPSCR_VXZDZ
                } else if PpcCpu::fp_is_infinite(a) && PpcCpu::fp_is_infinite(b) {
                    FPSCR_VXIDI
                } else {
                    FPSCR_VXSOFT
                };
                let invalid = PpcCpu::fp_invalid_flags(a, Some(b), default);
                let adjusted = cpu.fp_adjusted_binary_result(
                    a,
                    b,
                    FpBinaryOperation::Divide,
                    false,
                    &mut result,
                );
                cpu.finish_ap_double_result_adjusted(
                    dest, result, truncated, adjusted, invalid, rc,
                );
            }
            2 => {
                cpu.execute_fp_compare(dest, a, b, true);
            }
            3 => {
                let round = cpu.fp_rounding_mode();
                if let Some(value) = cpu
                    .fast_convert_to_i32(b, round)
                    .or_else(|| cpu.fp_convert_to_i32(b, round))
                {
                    cpu.fpr[dest as usize] = u64::from(value);
                }
                cpu.finish_fp_record(rc);
            }
            _ => {
                cpu.execute_fp_compare(dest, a, b, false);
            }
        }
        0
    })
}

/// Report a Floating-Point Unavailable exception at `pc`.
pub(super) extern "C" fn fp_unavailable(ctx: *mut JitCtx, _unused: u32, pc: u32) -> u64 {
    guard(ctx, Some(pc), |ctx| {
        stop(
            ctx,
            pc,
            PpcStepResult::Exception(PpcException::FloatingPointUnavailable),
        )
    })
}

/// Execute a decoded single-precision operation using the shared FPSCR logic.
pub(super) extern "C" fn single_binary(ctx: *mut JitCtx, fields: u32, pc: u32) -> u64 {
    guard(ctx, Some(pc), |ctx| {
        let cpu = unsafe { &mut *ctx.cpu };
        if !cpu.msr_fp_available() {
            return stop(
                ctx,
                pc,
                PpcStepResult::Exception(PpcException::FloatingPointUnavailable),
            );
        }
        let frt = (fields & FP_REGISTER_MASK) as u8;
        let a = cpu.fpr[((fields >> FP_A_SHIFT) & FP_REGISTER_MASK) as usize];
        let b = cpu.fpr[((fields >> FP_B_SHIFT) & FP_REGISTER_MASK) as usize];
        let operation = match (fields >> FP_OPERATION_SHIFT) & FP_OPERATION_MASK {
            0 => FpBinaryOperation::Add,
            1 => FpBinaryOperation::Subtract,
            2 => FpBinaryOperation::Multiply,
            _ => FpBinaryOperation::Divide,
        };
        let rc = fields & FP_RECORD_BIT != 0;
        cpu.execute_single_binary(frt, a, b, operation, rc);
        0
    })
}

/// Execute a decoded single-precision multiply-add using the shared FPSCR logic.
pub(super) extern "C" fn single_mul_add(ctx: *mut JitCtx, fields: u32, pc: u32) -> u64 {
    guard(ctx, Some(pc), |ctx| {
        let cpu = unsafe { &mut *ctx.cpu };
        if !cpu.msr_fp_available() {
            return stop(
                ctx,
                pc,
                PpcStepResult::Exception(PpcException::FloatingPointUnavailable),
            );
        }
        let frt = (fields & FP_REGISTER_MASK) as u8;
        let fra = ((fields >> FP_A_SHIFT) & FP_REGISTER_MASK) as u8;
        let frc = ((fields >> FP_FMA_C_SHIFT) & FP_REGISTER_MASK) as u8;
        let frb = ((fields >> FP_FMA_B_SHIFT) & FP_REGISTER_MASK) as u8;
        let control = FpMulAddControl {
            single: true,
            subtract_b: fields & FP_FMA_SUBTRACT_B_BIT != 0,
            negate_result: fields & FP_FMA_NEGATE_BIT != 0,
        };
        let rc = fields & FP_FMA_RECORD_BIT != 0;
        cpu.execute_fp_mul_add(frt, fra, frc, frb, control, rc);
        0
    })
}

#[cold]
fn stop(ctx: &mut JitCtx, pc: u32, result: PpcStepResult) -> u64 {
    // SAFETY: `ctx.cpu` is valid for the duration of the native call.
    unsafe { (*ctx.cpu).pc = pc };
    ctx.stop = Some(result);
    ctx.stop_pc = pc;
    FAULT
}

fn misaligned(cpu: &PpcCpu, ea: u32, size: u8) -> bool {
    cpu.alignment_policy == PpcAlignmentPolicy::Trap && (ea & (u32::from(size) - 1)) != 0
}

#[cold]
fn alignment(ctx: &mut JitCtx, pc: u32, ea: u32, size: u8, access: PpcMemoryAccess) -> u64 {
    stop(
        ctx,
        pc,
        PpcStepResult::Exception(PpcException::Alignment {
            addr: ea,
            size,
            access,
        }),
    )
}

/// Interpret one instruction with `cpu.pc` set to its address.
pub(super) extern "C" fn step(ctx: *mut JitCtx, word: u32, pc: u32) -> u64 {
    guard(ctx, Some(pc), |ctx| {
        ctx.called_memory = 1;
        // SAFETY: generated code passes the context it was invoked with.
        let (cpu, mem) = unsafe { (&mut *ctx.cpu, &mut *ctx.mem) };
        cpu.pc = pc;
        match cpu.step(mem, word) {
            PpcStepResult::Stepped => 0,
            other => stop(ctx, pc, other),
        }
    })
}

/// Whether the code epoch moved since the region was entered: generated
/// region code calls this after a block that may have changed code mappings.
pub(super) extern "C" fn code_changed(ctx: *mut JitCtx) -> u64 {
    guard(ctx, None, |ctx| {
        // SAFETY: see `step`.
        let mem = unsafe { &*ctx.mem };
        ctx.called_memory = 0;
        u64::from(mem.code_epoch().unwrap_or(0) != ctx.epoch)
    })
}

macro_rules! load_helper {
    ($name:ident, $size:expr, |$mem:ident, $ea:ident| $read:expr) => {
        pub(super) extern "C" fn $name(ctx: *mut JitCtx, $ea: u32, pc: u32) -> u64 {
            guard(ctx, Some(pc), |ctx| {
                ctx.called_memory = 1;
                // SAFETY: see `step`.
                let (cpu, $mem) = unsafe { (&*ctx.cpu, &mut *ctx.mem) };
                if $size > 1 && misaligned(cpu, $ea, $size) {
                    return alignment(ctx, pc, $ea, $size, PpcMemoryAccess::Load);
                }
                match $read {
                    Some(value) => {
                        // SAFETY: the session validated the table for this
                        // memory; nothing else holds it during the call.
                        unsafe { (*ctx.tlb).fill(&mut *ctx.mem, $ea) };
                        u64::from(value)
                    }
                    None => stop(
                        ctx,
                        pc,
                        PpcStepResult::MemoryFault {
                            addr: $ea,
                            was_write: false,
                        },
                    ),
                }
            })
        }
    };
}

load_helper!(lbz, 1, |mem, ea| mem.read_u8(ea).map(u32::from));
load_helper!(lhz, 2, |mem, ea| mem.read_u16_be(ea).map(u32::from));
load_helper!(lha, 2, |mem, ea| mem
    .read_u16_be(ea)
    .map(|value| value as i16 as i32 as u32));
load_helper!(lwz, 4, |mem, ea| mem.read_u32_be(ea));

macro_rules! store_helper {
    ($name:ident, $size:expr, |$mem:ident, $ea:ident, $value:ident| $write:expr) => {
        pub(super) extern "C" fn $name(ctx: *mut JitCtx, $ea: u32, $value: u32, pc: u32) -> u64 {
            guard(ctx, Some(pc), |ctx| {
                ctx.called_memory = 1;
                // SAFETY: see `step`.
                let (cpu, $mem) = unsafe { (&*ctx.cpu, &mut *ctx.mem) };
                if $size > 1 && misaligned(cpu, $ea, $size) {
                    return alignment(ctx, pc, $ea, $size, PpcMemoryAccess::Store);
                }
                match $write {
                    Some(()) => {
                        // SAFETY: see the load helpers.
                        unsafe { (*ctx.tlb).fill_write(&mut *ctx.mem, $ea) };
                        0
                    }
                    None => stop(
                        ctx,
                        pc,
                        PpcStepResult::MemoryFault {
                            addr: $ea,
                            was_write: true,
                        },
                    ),
                }
            })
        }
    };
}

store_helper!(stb, 1, |mem, ea, value| mem.write_u8(ea, value as u8));
store_helper!(sth, 2, |mem, ea, value| mem.write_u16_be(ea, value as u16));
store_helper!(stw, 4, |mem, ea, value| mem.write_u32_be(ea, value));

macro_rules! fp_helper {
    ($name:ident, $size:expr, $access:ident, $tlb_fill:ident, |$cpu:ident, $mem:ident, $ea:ident, $fr:ident| $body:expr) => {
        /// Floating-point load/store; the FPR is read or written in place.
        pub(super) extern "C" fn $name(ctx: *mut JitCtx, $ea: u32, $fr: u32, pc: u32) -> u64 {
            guard(ctx, Some(pc), |ctx| {
                // SAFETY: see `step`.
                let ($cpu, $mem) = unsafe { (&mut *ctx.cpu, &mut *ctx.mem) };
                if !$cpu.msr_fp_available() {
                    return stop(
                        ctx,
                        pc,
                        PpcStepResult::Exception(PpcException::FloatingPointUnavailable),
                    );
                }
                ctx.called_memory = 1;
                if misaligned($cpu, $ea, $size) {
                    return alignment(ctx, pc, $ea, $size, PpcMemoryAccess::$access);
                }
                let $fr = $fr as usize;
                match $body {
                    Some(()) => {
                        // SAFETY: see `load_helper!`.
                        unsafe { (*ctx.tlb).$tlb_fill(&mut *ctx.mem, $ea) };
                        0
                    }
                    None => stop(
                        ctx,
                        pc,
                        PpcStepResult::MemoryFault {
                            addr: $ea,
                            was_write: matches!(PpcMemoryAccess::$access, PpcMemoryAccess::Store),
                        },
                    ),
                }
            })
        }
    };
}

fp_helper!(lfs, 4, Load, fill, |cpu, mem, ea, fr| mem
    .read_u32_be(ea)
    .map(|bits| cpu.fpr[fr] = (f32::from_bits(bits) as f64).to_bits()));
fp_helper!(lfd, 8, Load, fill, |cpu, mem, ea, fr| mem
    .read_u64_be(ea)
    .map(|bits| cpu.fpr[fr] = bits));
fp_helper!(stfs, 4, Store, fill_write, |cpu, mem, ea, fr| mem
    .write_u32_be(ea, cpu.fp_single_bits(cpu.fpr[fr])));
fp_helper!(stfd, 8, Store, fill_write, |cpu, mem, ea, fr| mem
    .write_u64_be(ea, cpu.fpr[fr]));
