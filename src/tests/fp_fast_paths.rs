use super::*;

/// Operands biased towards the fast path's edges: normal singles with
/// few significant bits (exact results and ties), nearby and distant
/// exponents, the overflow/underflow binades, and arbitrary doubles.
fn fast_path_operand(state: &mut u64) -> u64 {
    let mut next = || {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    };
    let r = next();
    let sign = ((r >> 63) as u32) << 31;
    let exponent = match r % 8 {
        0 => 1 + (next() % 4) as u32,
        1 => 250 + (next() % 4) as u32,
        2 => (next() % 256) as u32,
        _ => 117 + (next() % 20) as u32,
    };
    let fraction = match (r >> 8) % 4 {
        0 => (next() as u32 & 0x7f_ffff) & !((1 << (next() % 23)) - 1),
        1 => 0,
        _ => next() as u32 & 0x7f_ffff,
    };
    match (r >> 16) % 16 {
        0 => next(),
        1 => ((next() % 4096) as f64).to_bits() ^ (next() & 0xffff),
        2 => f64::from(f32::from_bits(sign | fraction)).to_bits(),
        _ => f64::from(f32::from_bits(sign | (exponent.min(254) << 23) | fraction)).to_bits(),
    }
}

#[test]
fn fast_single_arithmetic_matches_the_software_reference() {
    let iterations: u64 = std::env::var("PPC_FP_FAST_ITERATIONS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(200_000);
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut fast_hits = 0u64;
    let (mut cpu, mut reference) = (PpcCpu::new(), PpcCpu::new());
    for i in 0..iterations {
        let a = fast_path_operand(&mut state);
        let b = fast_path_operand(&mut state);
        let operation = [
            FpBinaryOperation::Add,
            FpBinaryOperation::Subtract,
            FpBinaryOperation::Multiply,
            FpBinaryOperation::Divide,
        ][(i % 4) as usize];
        // Rounding mode, enable bits and sticky exception bits.
        for target in [&mut cpu, &mut reference] {
            target.fpscr = (state as u32) & 0x9ff8_00ff;
            target.fpr[3] = state;
            target.cr = 0;
            target.pc = 0;
        }
        let rc = state & (1 << 40) != 0;
        let fast = cpu.try_fast_single_binary(3, a, b, operation, rc);
        reference.single_binary_reference(3, a, b, operation, rc);
        if fast {
            fast_hits += 1;
            assert_eq!(
                (cpu.fpr[3], cpu.fpscr, cpu.cr, cpu.pc),
                (
                    reference.fpr[3],
                    reference.fpscr,
                    reference.cr,
                    reference.pc
                ),
                "op {} a {a:#018x} b {b:#018x} fpscr {:#010x}",
                i % 4,
                reference.fpscr
            );
        }
        // fctiwz and fctiw across all 4 IEEE rounding modes on the same operand.
        for round in [
            ApRound::TowardZero,
            ApRound::NearestTiesToEven,
            ApRound::TowardPositive,
            ApRound::TowardNegative,
        ] {
            for target in [&mut cpu, &mut reference] {
                target.fpscr = (state as u32 >> 3) & 0x9ff8_00ff;
            }
            let bits = if i % 3 == 0 {
                (f64::from_bits(a) * 2f64.powi((i % 40) as i32)).to_bits()
            } else {
                a
            };
            if let Some(value) = cpu.fast_convert_to_i32(bits, round) {
                let expected = reference.fp_convert_to_i32(bits, round);
                assert_eq!(
                    (Some(value), cpu.fpscr),
                    (expected, reference.fpscr),
                    "fctiw({round:?}) {bits:#018x}"
                );
            }
        }
    }
    assert!(
        fast_hits > iterations / 4,
        "fast path rarely taken: {fast_hits}"
    );
}

#[test]
fn fctiw_fast_path_and_jit_match_interpreter_across_all_rounding_modes_and_edges() {
    let edges: [u64; 28] = [
        0.0f64.to_bits(),
        (-0.0f64).to_bits(),
        1u64,                     // +min subnormal
        0x8000_0000_0000_0001u64, // -min subnormal
        0.25f64.to_bits(),
        (-0.25f64).to_bits(),
        0.5f64.to_bits(),
        (-0.5f64).to_bits(),
        1.5f64.to_bits(),
        (-1.5f64).to_bits(),
        2.5f64.to_bits(),
        (-2.5f64).to_bits(),
        0.49999999999999994f64.to_bits(),
        (-0.49999999999999994f64).to_bits(),
        0.5000000000000001f64.to_bits(),
        (-0.5000000000000001f64).to_bits(),
        2_147_483_647.0f64.to_bits(),
        2_147_483_647.5f64.to_bits(),
        2_147_483_648.0f64.to_bits(),
        (-2_147_483_648.0f64).to_bits(),
        (-2_147_483_648.5f64).to_bits(),
        (-2_147_483_648.6f64).to_bits(),
        (-2_147_483_649.0f64).to_bits(),
        f64::INFINITY.to_bits(),
        f64::NEG_INFINITY.to_bits(),
        0x7ff8_0000_0000_0000u64, // qNaN
        0x7ff0_0000_0000_0001u64, // sNaN
        (-12345.6789f64).to_bits(),
    ];
    for rn in 0u32..4 {
        let round = match rn {
            0 => ApRound::NearestTiesToEven,
            1 => ApRound::TowardZero,
            2 => ApRound::TowardPositive,
            _ => ApRound::TowardNegative,
        };
        for ve in [0u32, 1 << (31 - FPSCR_VE)] {
            for &bits in &edges {
                let mut fast = PpcCpu::new();
                let mut reference = PpcCpu::new();
                fast.fpscr = rn | ve;
                reference.fpscr = rn | ve;
                let got = fast
                    .fast_convert_to_i32(bits, round)
                    .or_else(|| fast.fp_convert_to_i32(bits, round));
                let expected = reference.fp_convert_to_i32(bits, round);
                assert_eq!(
                    (got, fast.fpscr),
                    (expected, reference.fpscr),
                    "rn={rn} ve={ve:#x} bits={bits:#018x}"
                );
            }
        }
    }

    #[cfg(feature = "jit")]
    {
        // End-to-end JIT vs interpreter parity for `fctiw` and `fctiw.` (rc=true),
        // including MSR.FP=0 exception delivery and all 4 rounding modes.
        let mut mem = PpcSectionMem::new();
        // Loop executing `fctiw f2, f1` (0xfc40_081c) and `fctiw. f3, f1` (0xfc60_081d),
        // repeated enough times to trigger JIT compilation via `bdnz`.
        let code: [u32; 5] = [
            0xfc40_081c, // fctiw f2, f1
            0xfc60_081d, // fctiw. f3, f1
            0x4200_fff8, // bdnz -8
            0x4e80_0020, // blr
            0x6000_0000, // nop
        ];
        mem.add_readonly_region(
            0x1000,
            code.into_iter().flat_map(u32::to_be_bytes).collect(),
        );

        for rn in 0u32..4 {
            for &bits in &[
                (-1.5f64).to_bits(),
                2.5f64.to_bits(),
                (-2_147_483_648.5f64).to_bits(),
                2_147_483_647.5f64.to_bits(),
                f64::NAN.to_bits(),
            ] {
                let mut interp = PpcCpu::new();
                let mut jit = PpcCpu::new();
                jit.enable_jit(PpcJitConfig {
                    threshold: 0,
                    background: false,
                    verify: true,
                    ..PpcJitConfig::default()
                })
                .unwrap();
                for cpu in [&mut interp, &mut jit] {
                    cpu.pc = 0x1000;
                    cpu.lr = 0;
                    cpu.ctr = 16;
                    cpu.fpr[1] = bits;
                    cpu.fpr[2] = 0xDEAD_BEEF_DEAD_BEEF;
                    cpu.fpr[3] = 0xCAFE_BABE_CAFE_BABE;
                    cpu.fpscr = rn;
                }
                let r_interp = interp.run(&mut mem, 200, 0);
                let r_jit = jit.run(&mut mem, 200, 0);
                assert_eq!(r_interp, r_jit, "rn={rn} bits={bits:#018x}");
                assert_eq!(
                    (interp.fpr[2], interp.fpr[3], interp.fpscr, interp.cr),
                    (jit.fpr[2], jit.fpr[3], jit.fpscr, jit.cr),
                    "rn={rn} bits={bits:#018x}"
                );
                assert!(jit.jit_stats().blocks_compiled > 0);
            }
        }

        // Verify MSR.FP = 0 raises FloatingPointUnavailable on JIT-lowered `fctiw`.
        let mut jit = PpcCpu::new();
        jit.enable_jit(PpcJitConfig {
            threshold: 0,
            background: false,
            verify: true,
            ..PpcJitConfig::default()
        })
        .unwrap();
        jit.pc = 0x1000;
        jit.lr = 0;
        jit.ctr = 4;
        jit.fpr[1] = 1.5f64.to_bits();
        assert_eq!(
            jit.run(&mut mem, 64, 0),
            PpcRunResult::Halted { pc: 0, cycles: 13 }
        );
        assert!(jit.jit_stats().blocks_compiled > 0);
        jit.pc = 0x1000;
        jit.lr = 0;
        jit.ctr = 4;
        jit.msr &= !PPC_MSR_FP_AVAILABLE_MASK;
        assert_eq!(
            jit.run(&mut mem, 64, 0),
            PpcRunResult::Exception {
                pc: 0x1000,
                exception: PpcException::FloatingPointUnavailable,
                cycles: 0,
            }
        );
    }
}

/// Tiny results must reach the software path, which sets UX for a tiny inexact
/// result even when rounding carries it up to the smallest normal number.
#[test]
fn fast_paths_decline_tiny_results_that_round_to_smallest_normal() {
    const BELOW_ONE: u64 = 0x3fef_ffff_e000_0000;
    const MIN_NORMAL: u64 = 0x3810_0000_0000_0000;
    let mut cpu = PpcCpu::new();
    assert!(!cpu.try_fast_single_binary(
        1,
        BELOW_ONE,
        MIN_NORMAL,
        FpBinaryOperation::Multiply,
        false
    ));
    assert!(!cpu.try_fast_single_binary(
        1,
        BELOW_ONE,
        0x47d0_0000_0000_0000,
        FpBinaryOperation::Divide,
        false
    ));
    assert!(!cpu.try_fast_frsp(1, 0x380f_ffff_ff80_0000, false));
}

#[test]
fn fast_single_binary_zeros_cancellations_and_large_gaps_match_reference() {
    let edges: [u64; 18] = [
        0.0f64.to_bits(),
        (-0.0f64).to_bits(),
        f64::from(f32::MIN_POSITIVE).to_bits(),
        (-f64::from(f32::MIN_POSITIVE)).to_bits(),
        f64::from(f32::MIN_POSITIVE * 2.0).to_bits(),
        f64::from(f32::MIN_POSITIVE * 4.0).to_bits(),
        f64::from(1.0f32).to_bits(),
        f64::from(-1.0f32).to_bits(),
        f64::from(2.0f32).to_bits(),
        f64::from(-2.0f32).to_bits(),
        f64::from(1.0f32 + f32::EPSILON).to_bits(),
        f64::from(2.0f32.powi(-40)).to_bits(),
        f64::from(-2.0f32.powi(-40)).to_bits(),
        f64::from(2.0f32.powi(126)).to_bits(),
        f64::from(-2.0f32.powi(126)).to_bits(),
        f64::from(f32::MAX).to_bits(),
        f64::from(-f32::MAX).to_bits(),
        f64::from(1.5f32).to_bits(),
    ];
    let ops = [
        FpBinaryOperation::Add,
        FpBinaryOperation::Subtract,
        FpBinaryOperation::Multiply,
        FpBinaryOperation::Divide,
    ];
    let mut fast_hits = 0usize;
    for rn in 0u32..4 {
        for &a in &edges {
            for &b in &edges {
                for (op_idx, &op) in ops.iter().enumerate() {
                    let (mut cpu, mut reference) = (PpcCpu::new(), PpcCpu::new());
                    cpu.fpscr = rn;
                    reference.fpscr = rn;
                    let fast = cpu.try_fast_single_binary(3, a, b, op, true);
                    reference.single_binary_reference(3, a, b, op, true);
                    if fast {
                        fast_hits += 1;
                        assert_eq!(
                            (cpu.fpr[3], cpu.fpscr, cpu.cr, cpu.pc),
                            (
                                reference.fpr[3],
                                reference.fpscr,
                                reference.cr,
                                reference.pc
                            ),
                            "rn={rn} op={op_idx} a={a:#018x} b={b:#018x}"
                        );
                    }
                }
            }
        }
    }
    assert!(
        fast_hits > 3_000,
        "expected high fast-path hit rate, got {fast_hits}"
    );
}

#[test]
fn fast_single_mul_add_matches_the_software_reference() {
    let iterations: u64 = std::env::var("PPC_FP_FAST_ITERATIONS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(200_000);
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut fast_hits = 0u64;
    let (mut cpu, mut reference) = (PpcCpu::new(), PpcCpu::new());

    // Targeted edge cases: zeros, exact cancellation, tiny product added to
    // clean single (discarded == 0 with err != 0), exact midpoint with err != 0,
    // binade 898 power-of-two with negative err, MIN_NORMAL, f32::MAX, overflow,
    // underflow, NaN, Inf.
    let targeted: [(u64, u64, u64); 18] = [
        (0.0f64.to_bits(), 0.0f64.to_bits(), 0.0f64.to_bits()),
        ((-0.0f64).to_bits(), 0.0f64.to_bits(), (-0.0f64).to_bits()),
        (
            (-0.0f64).to_bits(),
            (-0.0f64).to_bits(),
            (-0.0f64).to_bits(),
        ),
        (
            0.0f64.to_bits(),
            f64::from(f32::MAX).to_bits(),
            f64::from(f32::MAX).to_bits(),
        ),
        (
            0.0f64.to_bits(),
            f64::from(1.0f32).to_bits(),
            f64::from(f32::MIN_POSITIVE).to_bits(),
        ),
        (
            f64::from(2.0f32).to_bits(),
            f64::from(3.0f32).to_bits(),
            f64::from(-6.0f32).to_bits(),
        ),
        (
            f64::from(2.0f32).to_bits(),
            f64::from(3.0f32).to_bits(),
            f64::from(6.0f32).to_bits(),
        ),
        (
            f64::from(2.0f32.powi(-40)).to_bits(),
            f64::from(2.0f32.powi(-40)).to_bits(),
            f64::from(1.0f32).to_bits(),
        ),
        (
            f64::from(-2.0f32.powi(-40)).to_bits(),
            f64::from(2.0f32.powi(-40)).to_bits(),
            f64::from(1.0f32).to_bits(),
        ),
        (
            f64::from(2.0f32.powi(-40)).to_bits(),
            f64::from(2.0f32.powi(-40)).to_bits(),
            f64::from(-2.0f32).to_bits(),
        ),
        (
            f64::from(1.0f32 + f32::EPSILON).to_bits(),
            f64::from(1.0f32 + f32::EPSILON).to_bits(),
            f64::from(2.0f32.powi(-24)).to_bits(),
        ),
        (
            f64::from(2.0f32.powi(-100)).to_bits(),
            f64::from(-2.0f32.powi(-100)).to_bits(),
            f64::from(f32::MIN_POSITIVE * 2.0).to_bits(),
        ),
        (
            f64::from(2.0f32.powi(-100)).to_bits(),
            f64::from(2.0f32.powi(-100)).to_bits(),
            f64::from(f32::MAX).to_bits(),
        ),
        (
            f64::from(-2.0f32.powi(-100)).to_bits(),
            f64::from(2.0f32.powi(-100)).to_bits(),
            f64::from(f32::MAX).to_bits(),
        ),
        (
            f64::from(f32::MAX).to_bits(),
            f64::from(2.0f32).to_bits(),
            f64::from(-f32::MAX).to_bits(),
        ),
        (
            f64::from(f32::MIN_POSITIVE).to_bits(),
            f64::from(0.5f32).to_bits(),
            0.0f64.to_bits(),
        ),
        (
            f64::from(f32::INFINITY).to_bits(),
            0.0f64.to_bits(),
            f64::from(1.0f32).to_bits(),
        ),
        (
            f64::NAN.to_bits(),
            f64::from(1.0f32).to_bits(),
            f64::from(1.0f32).to_bits(),
        ),
    ];
    for &(a, c, b) in &targeted {
        for rn in 0u32..4 {
            for subtract_b in [false, true] {
                for negate_result in [false, true] {
                    let control = FpMulAddControl {
                        single: true,
                        subtract_b,
                        negate_result,
                    };
                    for target in [&mut cpu, &mut reference] {
                        target.fpscr = rn;
                        target.fpr[3] = 0x5555_5555_5555_5555;
                        target.cr = 0;
                        target.pc = 0;
                    }
                    let fast = cpu.try_fast_single_mul_add(3, a, c, b, control, true);
                    reference.fp_mul_add_reference(3, a, c, b, control, true);
                    if fast {
                        assert_eq!(
                            (cpu.fpr[3], cpu.fpscr, cpu.cr, cpu.pc),
                            (
                                reference.fpr[3],
                                reference.fpscr,
                                reference.cr,
                                reference.pc
                            ),
                            "targeted rn={rn} sub={subtract_b} neg={negate_result} a={a:#018x} c={c:#018x} b={b:#018x}"
                        );
                    }
                }
            }
        }
    }

    for i in 0..iterations {
        let a = fast_path_operand(&mut state);
        let c = fast_path_operand(&mut state);
        let b = if i % 16 == 0 {
            if state & 1 == 0 {
                0.0f64.to_bits()
            } else {
                (-0.0f64).to_bits()
            }
        } else {
            fast_path_operand(&mut state)
        };
        let control = FpMulAddControl {
            single: true,
            subtract_b: (i & 1) != 0,
            negate_result: (i & 2) != 0,
        };
        for target in [&mut cpu, &mut reference] {
            target.fpscr = (state as u32) & 0x9ff8_00ff;
            target.fpr[3] = state;
            target.cr = 0;
            target.pc = 0;
        }
        let rc = state & (1 << 40) != 0;
        let fast = cpu.try_fast_single_mul_add(3, a, c, b, control, rc);
        reference.fp_mul_add_reference(3, a, c, b, control, rc);
        if fast {
            fast_hits += 1;
            assert_eq!(
                (cpu.fpr[3], cpu.fpscr, cpu.cr, cpu.pc),
                (
                    reference.fpr[3],
                    reference.fpscr,
                    reference.cr,
                    reference.pc
                ),
                "iter={i} sub={} neg={} a={a:#018x} c={c:#018x} b={b:#018x}",
                control.subtract_b,
                control.negate_result,
            );
        }
    }
    assert!(
        fast_hits > iterations / 4,
        "single FMA fast path rarely taken: {fast_hits}"
    );
}

#[cfg(feature = "jit")]
#[test]
fn jit_single_mul_add_matches_interpreter_and_checks_msr_fp() {
    // A-form opcode 59: fmadds (29), fmsubs (28), fnmadds (31), fnmsubs (30)
    // frt=f4, fra=f1, frb=f2, frc=f3
    let encode_a = |xo: u32, frt: u32, fra: u32, frb: u32, frc: u32, rc: u32| -> u32 {
        (59 << 26) | (frt << 21) | (fra << 16) | (frb << 11) | (frc << 6) | (xo << 1) | rc
    };
    let code: [u32; 7] = [
        encode_a(29, 4, 1, 2, 3, 0), // fmadds  f4, f1, f3, f2
        encode_a(28, 5, 1, 2, 3, 1), // fmsubs. f5, f1, f3, f2
        encode_a(31, 6, 1, 2, 3, 0), // fnmadds f6, f1, f3, f2
        encode_a(30, 7, 1, 2, 3, 1), // fnmsubs. f7, f1, f3, f2
        0x4200_fff0,                 // bdnz -16
        0x4e80_0020,                 // blr
        0x6000_0000,                 // nop
    ];
    let mut mem = PpcSectionMem::new();
    mem.add_readonly_region(
        0x1000,
        code.into_iter().flat_map(u32::to_be_bytes).collect(),
    );

    let cases: [(u64, u64, u64); 4] = [
        (
            f64::from(1.25f32).to_bits(),
            f64::from(-2.5f32).to_bits(),
            f64::from(3.75f32).to_bits(),
        ),
        (
            f64::from(2.0f32).to_bits(),
            f64::from(-6.0f32).to_bits(),
            f64::from(3.0f32).to_bits(),
        ),
        (0.0f64.to_bits(), (-0.0f64).to_bits(), (-0.0f64).to_bits()),
        (
            f64::from(f32::MAX).to_bits(),
            f64::from(f32::MAX).to_bits(),
            f64::from(2.0f32).to_bits(),
        ),
    ];
    for rn in 0u32..4 {
        for &(a, b, c) in &cases {
            let mut interp = PpcCpu::new();
            let mut jit = PpcCpu::new();
            jit.enable_jit(PpcJitConfig {
                threshold: 0,
                background: false,
                verify: true,
                ..PpcJitConfig::default()
            })
            .unwrap();
            for cpu in [&mut interp, &mut jit] {
                cpu.pc = 0x1000;
                cpu.lr = 0;
                cpu.ctr = 8;
                cpu.fpr[1] = a;
                cpu.fpr[2] = b;
                cpu.fpr[3] = c;
                cpu.fpscr = rn;
            }
            let r_interp = interp.run(&mut mem, 200, 0);
            let r_jit = jit.run(&mut mem, 200, 0);
            assert_eq!(
                r_interp, r_jit,
                "rn={rn} a={a:#018x} b={b:#018x} c={c:#018x}"
            );
            assert_eq!(
                (&interp.fpr[4..8], interp.fpscr, interp.cr),
                (&jit.fpr[4..8], jit.fpscr, jit.cr),
                "rn={rn} a={a:#018x} b={b:#018x} c={c:#018x}"
            );
            assert!(jit.jit_stats().blocks_compiled > 0);
        }
    }

    // Verify MSR.FP = 0 raises FloatingPointUnavailable on JIT-lowered `fmadds`.
    let mut jit = PpcCpu::new();
    jit.enable_jit(PpcJitConfig {
        threshold: 0,
        background: false,
        verify: true,
        ..PpcJitConfig::default()
    })
    .unwrap();
    jit.pc = 0x1000;
    jit.lr = 0;
    jit.ctr = 2;
    jit.fpr[1] = f64::from(1.0f32).to_bits();
    jit.fpr[2] = f64::from(2.0f32).to_bits();
    jit.fpr[3] = f64::from(3.0f32).to_bits();
    assert_eq!(
        jit.run(&mut mem, 64, 0),
        PpcRunResult::Halted { pc: 0, cycles: 11 }
    );
    assert!(jit.jit_stats().blocks_compiled > 0);
    jit.pc = 0x1000;
    jit.lr = 0;
    jit.ctr = 2;
    jit.msr &= !PPC_MSR_FP_AVAILABLE_MASK;
    assert_eq!(
        jit.run(&mut mem, 64, 0),
        PpcRunResult::Exception {
            pc: 0x1000,
            exception: PpcException::FloatingPointUnavailable,
            cycles: 0,
        }
    );
}

#[test]
fn quad_adjustment_early_out_matches_unguarded_quad_path() {
    let mut state = 0xd1b5_4a32_d192_ed03u64;
    let ops = [
        FpBinaryOperation::Add,
        FpBinaryOperation::Subtract,
        FpBinaryOperation::Multiply,
        FpBinaryOperation::Divide,
    ];
    let special_doubles: [u64; 14] = [
        0.0f64.to_bits(),
        (-0.0f64).to_bits(),
        0x000f_ffff_ffff_ffff, // max double subnormal
        0x0010_0000_0000_0000, // min double normal (2^-1022)
        0x7fef_ffff_ffff_ffff, // max double finite
        0x3810_0000_0000_0000, // min single normal (2^-126)
        0x380f_ffff_ff80_0000, // just below min single normal
        0x47ef_ffff_e000_0000, // max single finite
        // Non-single double near 2^-100 that cancels in single to tiny in double
        (2.0f64.powi(-100) + 2.0f64.powi(-124) + 2.0f64.powi(-150)).to_bits(),
        (-(2.0f64.powi(-100) + 2.0f64.powi(-124))).to_bits(),
        f64::INFINITY.to_bits(),
        f64::NEG_INFINITY.to_bits(),
        f64::NAN.to_bits(),
        1.0f64.to_bits(),
    ];
    let mut cpu = PpcCpu::new();
    for i in 0..8_000u64 {
        let a = if i % 4 == 0 {
            special_doubles[(i as usize / 4) % special_doubles.len()]
        } else {
            fast_path_operand(&mut state)
        };
        let b = if i % 5 == 0 {
            special_doubles[(i as usize / 5) % special_doubles.len()]
        } else {
            fast_path_operand(&mut state)
        };
        let c = fast_path_operand(&mut state);
        cpu.fpscr = (state as u32) & 0x9ff8_00ff;
        let single = (i & 1) != 0;
        let op = ops[((i >> 1) & 3) as usize];

        let mut res_guarded = if single {
            cpu.fp_binary_single(a, b, op).0
        } else {
            let av = ApDouble::from_bits(u128::from(a));
            let bv = ApDouble::from_bits(u128::from(b));
            let r = cpu.fp_rounding_mode();
            match op {
                FpBinaryOperation::Add => av.add_r(bv, r),
                FpBinaryOperation::Subtract => av.sub_r(bv, r),
                FpBinaryOperation::Multiply => av.mul_r(bv, r),
                FpBinaryOperation::Divide => av.div_r(bv, r),
            }
        };
        let mut res_quad = res_guarded;
        let adj_guarded = cpu.fp_adjusted_binary_result(a, b, op, single, &mut res_guarded);
        let adj_quad = cpu.fp_adjusted_binary_result_quad(a, b, op, single, &mut res_quad);
        assert_eq!(
            (
                res_guarded.status,
                adj_guarded.map(|v| (v.bits, v.inexact, v.fraction_incremented))
            ),
            (
                res_quad.status,
                adj_quad.map(|v| (v.bits, v.inexact, v.fraction_incremented))
            ),
            "binary quad mismatch single={single} op={} a={a:#018x} b={b:#018x} fpscr={:#010x}",
            (i >> 1) & 3,
            cpu.fpscr
        );

        let control = FpMulAddControl {
            single,
            subtract_b: (i & 8) != 0,
            negate_result: (i & 16) != 0,
        };
        let mut fma_guarded = if single {
            cpu.fp_mul_add_single(a, c, b, control.subtract_b, control.negate_result)
                .0
        } else {
            cpu.fp_mul_add(a, c, b, control.subtract_b, control.negate_result)
                .0
        };
        let mut fma_quad = fma_guarded;
        let fma_adj_guarded = cpu.fp_adjusted_mul_add_result(a, c, b, control, &mut fma_guarded);
        let fma_adj_quad = cpu.fp_adjusted_mul_add_result_quad(a, c, b, control, &mut fma_quad);
        assert_eq!(
            (
                fma_guarded.status,
                fma_adj_guarded.map(|v| (v.bits, v.inexact, v.fraction_incremented))
            ),
            (
                fma_quad.status,
                fma_adj_quad.map(|v| (v.bits, v.inexact, v.fraction_incremented))
            ),
            "fma quad mismatch single={single} a={a:#018x} c={c:#018x} b={b:#018x} fpscr={:#010x}",
            cpu.fpscr
        );
    }
}

#[test]
fn fsubs_int32_to_float_idiom_operates_on_full_double_operands() {
    // Standard PowerPC compiler idiom for converting `i32` to `f32`:
    //   `fsubs f3, (2^52 + 2^31 + n), (2^52 + 2^31)`
    // Both operands require >24 bits of double precision; pre-narrowing them
    // to binary32 before subtracting collapses small integers to 0.0.
    let bias: u64 = 0x4330_0000_8000_0000;
    let ints: [i32; 9] = [
        0,
        1,
        -1,
        10_000,
        -10_000,
        (1 << 24) + 1,
        -((1 << 24) + 1),
        i32::MAX,
        i32::MIN,
    ];
    for rn in 0u32..4 {
        for n in ints {
            let a = 0x4330_0000_0000_0000u64 | u64::from((n as u32) ^ 0x8000_0000);
            let mut fast = PpcCpu::new();
            let mut reference = PpcCpu::new();
            fast.fpscr = rn;
            reference.fpscr = rn;
            assert!(
                fast.try_fast_single_binary(3, a, bias, FpBinaryOperation::Subtract, true),
                "expected fast path for int32->f32 n={n} rn={rn}"
            );
            reference.single_binary_reference(3, a, bias, FpBinaryOperation::Subtract, true);
            assert_eq!(
                (fast.fpr[3], fast.fpscr, fast.cr, fast.pc),
                (
                    reference.fpr[3],
                    reference.fpscr,
                    reference.cr,
                    reference.pc
                ),
                "rn={rn} n={n}"
            );
            if rn == 0 {
                assert_eq!(
                    f64::from_bits(fast.fpr[3]),
                    f64::from(n as f32),
                    "RN result for n={n}"
                );
            }
        }
    }
}

/// Operands biased toward double-precision fast-path edges: normal doubles
/// across wide exponents, exact zeros, near-cancellation pairs, half-ULP ties,
/// exponent boundaries (54/55, 107/108, 199/200, 1800/1801, 2044/2045),
/// subnormals, infinities, and NaNs.
fn double_fast_path_operand(state: &mut u64) -> u64 {
    let mut next = || {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    };
    let r = next();
    let sign = r & (1u64 << 63);
    let exp = match (r >> 3) % 16 {
        0 => 0,                                       // zero or subnormal
        1 => 2047,                                    // inf or NaN
        2 => 1 + (next() % 4),                        // min normal
        3 => 53 + (next() % 5),                       // TwoSum / mul lower boundary
        4 => 106 + (next() % 5),                      // mul product lower boundary
        5 => 198 + (next() % 5),                      // FMA lower boundary
        6 => 1798 + (next() % 5),                     // FMA upper boundary
        7 => 2043 + (next() % 4),                     // upper normal boundary
        8 => 1020 + (next() % 8),                     // small exponent cluster (cancellation/ties)
        _ => 200 + (next() % 1600),                   // broad normal range
    };
    let frac = match (r >> 11) % 6 {
        0 => 0,                                       // exact power of two or zero/inf
        1 => 1,                                       // minimal ULP
        2 => (1u64 << 52) - 1,                        // all ones
        3 => (next() & 0x000f_ffff_ffff_ffff) & !((1u64 << (next() % 52)) - 1),
        4 => (next() & 0xff) << 44,                   // few significant bits (exact/half-ULP ties)
        _ => next() & 0x000f_ffff_ffff_ffff,
    };
    sign | (exp << 52) | frac
}

#[test]
fn fast_double_binary_matches_the_software_reference() {
    let iterations: u64 = std::env::var("PPC_FP_FAST_ITERATIONS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(200_000);
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut fast_hits = 0u64;
    let (mut cpu, mut reference) = (PpcCpu::new(), PpcCpu::new());
    for i in 0..iterations {
        let a = double_fast_path_operand(&mut state);
        let b = if i % 7 == 0 {
            // Bias toward exact or near cancellation.
            a ^ (1u64 << 63) ^ (state & 0x3)
        } else {
            double_fast_path_operand(&mut state)
        };
        let operation = [
            FpBinaryOperation::Add,
            FpBinaryOperation::Subtract,
            FpBinaryOperation::Multiply,
        ][(i % 3) as usize];
        // Exercise RN=0 frequently (fast path) plus non-zero modes (fallback).
        let rn = if i % 8 == 0 { (state as u32) & 3 } else { 0 };
        let fpscr = ((state as u32) & 0x9ff8_00fc) | rn;
        for target in [&mut cpu, &mut reference] {
            target.fpscr = fpscr;
            target.fpr[3] = state;
            target.cr = 0;
            target.pc = 0;
        }
        let rc = state & (1 << 40) != 0;
        let fast = cpu.try_fast_double_binary(3, a, b, operation, rc);
        reference.double_binary_reference(3, a, b, operation, rc);
        if fast {
            fast_hits += 1;
            assert_eq!(
                (cpu.fpr[3], cpu.fpscr, cpu.cr, cpu.pc),
                (
                    reference.fpr[3],
                    reference.fpscr,
                    reference.cr,
                    reference.pc
                ),
                "double binary op={} a={a:#018x} b={b:#018x} init_fpscr={fpscr:#010x}",
                i % 3
            );
        }
    }
    assert!(
        fast_hits > iterations / 3,
        "double binary fast path rarely taken: {fast_hits}/{iterations}"
    );
}

#[test]
fn fast_double_mul_add_matches_the_software_reference() {
    let iterations: u64 = std::env::var("PPC_FP_FAST_ITERATIONS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(200_000);
    let mut state = 0xd1b5_4a32_d192_ed03u64;
    let mut fast_hits = 0u64;
    let (mut cpu, mut reference) = (PpcCpu::new(), PpcCpu::new());
    for i in 0..iterations {
        let a = double_fast_path_operand(&mut state);
        let c = double_fast_path_operand(&mut state);
        let b = if i % 7 == 0 {
            // Near-cancellation against a*c to exercise d_lo / error cancellation guards.
            let p = f64::from_bits(a) * f64::from_bits(c);
            if p.is_finite() {
                (-p).to_bits() ^ (state & 0x7)
            } else {
                double_fast_path_operand(&mut state)
            }
        } else {
            double_fast_path_operand(&mut state)
        };
        let control = FpMulAddControl {
            single: false,
            subtract_b: (i & 1) != 0,
            negate_result: (i & 2) != 0,
        };
        let rn = if i % 8 == 0 { (state as u32) & 3 } else { 0 };
        let fpscr = ((state as u32) & 0x9ff8_00fc) | rn;
        for target in [&mut cpu, &mut reference] {
            target.fpscr = fpscr;
            target.fpr[3] = state;
            target.cr = 0;
            target.pc = 0;
        }
        let rc = state & (1 << 40) != 0;
        let fast = cpu.try_fast_double_mul_add(3, a, c, b, control, rc);
        reference.fp_mul_add_reference(3, a, c, b, control, rc);
        if fast {
            fast_hits += 1;
            assert_eq!(
                (cpu.fpr[3], cpu.fpscr, cpu.cr, cpu.pc),
                (
                    reference.fpr[3],
                    reference.fpscr,
                    reference.cr,
                    reference.pc
                ),
                "double fma sub={} neg={} a={a:#018x} c={c:#018x} b={b:#018x} init_fpscr={fpscr:#010x}",
                control.subtract_b,
                control.negate_result
            );
        }
    }
    assert!(
        fast_hits > iterations / 10,
        "double fma fast path rarely taken: {fast_hits}/{iterations}"
    );
}
