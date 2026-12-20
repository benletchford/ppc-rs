//! Differential test: random programs must behave identically in the
//! interpreter and the Cranelift JIT.
#![cfg(all(feature = "jit", not(target_family = "wasm")))]

use ppc::{PpcAlignmentPolicy, PpcCpu, PpcJitConfig, PpcRunResult, PpcSectionMem};

const CODE: u32 = 0x1000;
const DATA: u32 = 0x2000;
const DATA_LEN: usize = 8192;

static NATIVE_RUNS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static REGIONS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u32) -> u32 {
        (self.next() % u64::from(n)) as u32
    }
    fn reg(&mut self) -> u32 {
        self.below(32)
    }
    /// A register likely to be a valid data pointer.
    fn base(&mut self) -> u32 {
        if self.below(8) == 0 {
            self.reg()
        } else {
            5 + self.below(2)
        }
    }
    fn imm16(&mut self) -> u32 {
        match self.below(4) {
            0 => 0,
            1 => self.below(64),
            2 => 0xffff - self.below(4),
            _ => self.next() as u32 & 0xffff,
        }
    }
}

fn d_form(op: u32, a: u32, b: u32, imm: u32) -> u32 {
    (op << 26) | (a << 21) | (b << 16) | (imm & 0xffff)
}

fn x_form(op: u32, a: u32, b: u32, c: u32, xo: u32, rc: u32) -> u32 {
    (op << 26) | (a << 21) | (b << 16) | (c << 11) | (xo << 1) | rc
}

fn random_word(rng: &mut Rng) -> u32 {
    let (a, b, c) = (rng.reg(), rng.reg(), rng.reg());
    let rc = rng.below(2);
    match rng.below(91) {
        0 => d_form(14, a, b, rng.imm16()),
        1 => d_form(15, a, b, rng.imm16()),
        2 => d_form(24, a, b, rng.imm16()),
        3 => d_form(25, a, b, rng.imm16()),
        4 => d_form(26, a, b, rng.imm16()),
        5 => d_form(27, a, b, rng.imm16()),
        6 => d_form(28, a, b, rng.imm16()),
        7 => d_form(29, a, b, rng.imm16()),
        8 => d_form(7, a, b, rng.imm16()),
        9 => d_form(12, a, b, rng.imm16()),
        10 => d_form(13, a, b, rng.imm16()),
        11 => d_form(8, a, b, rng.imm16()),
        12 => d_form(11, rng.below(8) << 2, b, rng.imm16()),
        13 => d_form(10, rng.below(8) << 2, b, rng.imm16()),
        // Loads and stores (D-form).
        14 => d_form(32, a, rng.base(), rng.below(64)),
        15 => d_form(34, a, rng.base(), rng.below(64)),
        16 => d_form(40, a, rng.base(), rng.below(64)),
        17 => d_form(42, a, rng.base(), rng.below(64)),
        18 => d_form(36, a, rng.base(), rng.below(64)),
        19 => d_form(38, a, rng.base(), rng.below(64)),
        20 => d_form(44, a, rng.base(), rng.below(64)),
        21 => d_form(37, a, rng.base(), rng.below(64)),
        // Loads and stores (indexed).
        22 => x_form(31, a, rng.base(), 7, 23, 0),
        23 => x_form(31, a, rng.base(), 7, 87, 0),
        24 => x_form(31, a, rng.base(), 7, 279, 0),
        25 => x_form(31, a, rng.base(), 7, 151, 0),
        26 => x_form(31, a, rng.base(), 7, 215, 0),
        27 => x_form(31, a, rng.base(), 7, 407, 0),
        // Logical / arithmetic X-forms.
        28 => x_form(31, a, b, c, 28, rc),
        29 => x_form(31, a, b, c, 444, rc),
        30 => x_form(31, a, b, c, 316, rc),
        31 => x_form(31, a, b, c, 124, rc),
        32 => x_form(31, a, b, c, 476, rc),
        33 => x_form(31, a, b, c, 60, rc),
        34 => x_form(31, a, b, c, 412, rc),
        35 => x_form(31, a, b, c, 284, rc),
        36 => x_form(31, a, b, c, 24, rc),
        37 => x_form(31, a, b, c, 536, rc),
        38 => x_form(31, a, b, c, 824, rc),
        39 => x_form(31, a, b, 0, 954, rc),
        40 => x_form(31, a, b, 0, 922, rc),
        41 => x_form(31, a, b, 0, 26, rc),
        42 => x_form(31, a, b, c, 266, rc),
        43 => x_form(31, a, b, c, 40, rc),
        44 => x_form(31, a, b, 0, 104, rc),
        45 => x_form(31, a, b, c, 235, rc),
        46 => x_form(31, rng.below(8) << 2, b, c, 0, 0),
        47 => x_form(31, rng.below(8) << 2, b, c, 32, 0),
        // Rotates.
        48 => {
            (21 << 26)
                | (a << 21)
                | (b << 16)
                | (rng.below(32) << 11)
                | (rng.below(32) << 6)
                | (rng.below(32) << 1)
                | rc
        }
        49 => {
            (20 << 26)
                | (a << 21)
                | (b << 16)
                | (rng.below(32) << 11)
                | (rng.below(32) << 6)
                | (rng.below(32) << 1)
                | rc
        }
        50 => {
            (23 << 26)
                | (a << 21)
                | (b << 16)
                | (c << 11)
                | (rng.below(32) << 6)
                | (rng.below(32) << 1)
                | rc
        }
        // SPR moves: XER(1), LR(8), CTR(9), plus one unsupported.
        51 => x_form(31, a, [1, 8, 9, 8][rng.below(4) as usize], 0, 339, 0),
        52 => x_form(31, a, [1, 8, 9, 9][rng.below(4) as usize], 0, 467, 0),
        // Instructions that always go through the catch-all helper.
        53 => x_form(31, a, b, c, 10, rc),
        54 => x_form(31, a, b, c, 75, rc),
        55 => x_form(31, a, b, c, 491, rc),
        56 => x_form(31, a, 0, 0, 19, 0),
        57 => x_form(31, a, b, c, 792, rc),
        88 => x_form(31, a, b, c, 138, rc),
        89 => d_form(46, a, rng.base(), rng.below(64)),
        90 => d_form(47, a, rng.base(), rng.below(64)),
        // Forward conditional branches (bc), possibly with CTR and link.
        58 => {
            (16 << 26)
                | (rng.below(32) << 21)
                | (rng.below(32) << 16)
                | ((1 + rng.below(3)) << 2)
                | rng.below(2)
        }
        // Update-form, algebraic and floating-point loads/stores.
        59 => d_form(
            [35, 41, 43, 33, 39, 45][rng.below(6) as usize],
            a,
            rng.base(),
            rng.below(64),
        ),
        60..=67 => d_form(48 + rng.below(8), a, rng.base(), rng.below(64)),
        68..=80 => x_form(
            31,
            a,
            rng.base(),
            7,
            [
                119, 311, 375, 55, 247, 439, 183, 343, 535, 567, 599, 631, 663, 695, 727, 759,
            ][rng.below(16) as usize],
            0,
        ),
        // Backward `bdnz`/`bdz` loops, so chained blocks and their
        // successor links run many times.
        81..=83 => {
            let back = (rng.below(8) + 1) * 4;
            (16 << 26) | ([16, 18][rng.below(2) as usize] << 21) | ((back.wrapping_neg()) & 0xfffc)
        }
        // bclr/bcctr/b
        _ => match rng.below(3) {
            0 => {
                (19 << 26)
                    | (rng.below(32) << 21)
                    | (rng.below(32) << 16)
                    | (16 << 1)
                    | rng.below(2)
            }
            1 => {
                (19 << 26)
                    | (rng.below(32) << 21)
                    | (rng.below(32) << 16)
                    | (528 << 1)
                    | rng.below(2)
            }
            _ => (18 << 26) | ((1 + rng.below(3)) << 2) | rng.below(2),
        },
    }
}

#[derive(Debug, PartialEq)]
struct Outcome {
    result: PpcRunResult,
    gpr: [u32; 32],
    cr: u32,
    lr: u32,
    ctr: u32,
    xer: u32,
    fpr: [u64; 32],
    fpscr: u32,
    pc: u32,
    time_base: u64,
    data: Vec<u8>,
}

fn run(
    words: &[u32],
    seed: u64,
    policy: PpcAlignmentPolicy,
    budget: u64,
    jit: bool,
    ctr: Option<u32>,
) -> Outcome {
    run_fp(words, seed, policy, budget, jit, ctr, 0, true)
}

#[allow(clippy::too_many_arguments)]
fn run_fp(
    words: &[u32],
    seed: u64,
    policy: PpcAlignmentPolicy,
    budget: u64,
    jit: bool,
    ctr: Option<u32>,
    fpscr: u32,
    fp_available: bool,
) -> Outcome {
    let mut rng = Rng(seed | 1);
    let mut code: Vec<u8> = words.iter().flat_map(|w| w.to_be_bytes()).collect();
    for _ in 0..4 {
        code.extend_from_slice(&0x6000_0000u32.to_be_bytes());
    }
    code.extend_from_slice(&0x4e80_0020u32.to_be_bytes());
    let mut memory = PpcSectionMem::new();
    memory.add_readonly_region(CODE, code);
    memory.add_region(DATA, (0..DATA_LEN).map(|i| (i * 7) as u8).collect());
    let mut cpu = PpcCpu::new();
    cpu.fpscr = fpscr;
    cpu.set_msr_fp_available(fp_available);
    cpu.alignment_policy = policy;
    cpu.pc = CODE;
    for r in 0..32 {
        cpu.gpr[r] = match rng.below(4) {
            0 => 0,
            1 => rng.next() as u32,
            2 => rng.below(300),
            _ => 0x8000_0000 | rng.below(4),
        };
    }
    for r in 0..32 {
        cpu.fpr[r] = match rng.below(6) {
            0 => 0,
            1 => rng.next(),
            // Exactly representable as a single.
            2 => f64::from(f32::from_bits(rng.next() as u32)).to_bits(),
            3 => (rng.below(1000) as f64 / 7.0).to_bits(),
            4 => 0x7ff0_0000_0000_0001 | (rng.next() & 0x8007_ffff_ffff_ffff),
            _ => rng.next() & 0x800f_ffff_ffff_ffff,
        };
    }
    cpu.gpr[7] = rng.below(96);
    cpu.gpr[5] = DATA + 16 * rng.below(4);
    cpu.gpr[6] = DATA + 64 + rng.below(8);
    cpu.cr = rng.next() as u32;
    cpu.xer = (rng.next() as u32) & 0xe000_0000;
    cpu.ctr = rng.below(5);
    if let Some(ctr) = ctr {
        cpu.ctr = ctr;
    }
    cpu.lr = 0;
    if jit {
        cpu.enable_jit(PpcJitConfig {
            threshold: 0,
            verify: true,
            jitdump: false,
            background: false,
            hot_threshold: 0,
        })
        .unwrap();
    }
    let result = cpu.run_with_imports(&mut memory, budget, 0, 0, 0, |_, _, _| unreachable!());
    let mut data = vec![0; DATA_LEN];
    memory.read_bytes_into(DATA, &mut data).unwrap();
    if jit {
        NATIVE_RUNS.fetch_add(
            cpu.jit_stats().block_runs,
            std::sync::atomic::Ordering::Relaxed,
        );
        REGIONS.fetch_add(
            cpu.jit_stats().regions_compiled,
            std::sync::atomic::Ordering::Relaxed,
        );
    }
    Outcome {
        result,
        gpr: cpu.gpr,
        cr: cpu.cr,
        lr: cpu.lr,
        ctr: cpu.ctr,
        xer: cpu.xer,
        fpr: cpu.fpr,
        fpscr: cpu.fpscr,
        pc: cpu.pc,
        time_base: cpu.time_base(),
        data,
    }
}

#[test]
fn double_precision_operations_match() {
    for seed in 1..=150 {
        for word in [
            x_form(63, 3, 0, 4, 15, 0),
            x_form(63, 3, 0, 4, 15, 1),
            x_form(63, 3, 2, 4, 18, 0),
            x_form(63, 3, 2, 4, 18, 1),
            x_form(63, 2 << 2, 2, 4, 32, 0),
        ] {
            let expected = run(&[word], seed, PpcAlignmentPolicy::Trap, 100, false, None);
            let actual = run(&[word], seed, PpcAlignmentPolicy::Trap, 100, true, None);
            assert_eq!(expected.fpr, actual.fpr, "seed={seed} word={word:#x}");
            assert_eq!(expected.fpscr, actual.fpscr, "seed={seed} word={word:#x}");
            assert_eq!(expected.cr, actual.cr, "seed={seed} word={word:#x}");
            assert_eq!(expected, actual, "seed={seed} word={word:#x}");
        }
    }
}

#[test]
fn double_precision_rounding_and_unavailable_match() {
    for word in [
        x_form(63, 3, 0, 4, 15, 1),
        x_form(63, 3, 2, 4, 18, 1),
        x_form(63, 2 << 2, 2, 4, 32, 0),
    ] {
        for fpscr in [0, 1, 2, 3, 0x80, 0x4000_00f3] {
            for fp_available in [true, false] {
                for seed in 1..=12 {
                    let expected = run_fp(
                        &[word],
                        seed,
                        PpcAlignmentPolicy::Trap,
                        100,
                        false,
                        None,
                        fpscr,
                        fp_available,
                    );
                    let actual = run_fp(
                        &[word],
                        seed,
                        PpcAlignmentPolicy::Trap,
                        100,
                        true,
                        None,
                        fpscr,
                        fp_available,
                    );
                    assert_eq!(
                        expected.fpr, actual.fpr,
                        "seed={seed} word={word:#x} fpscr={fpscr:#x} available={fp_available}"
                    );
                    assert_eq!(
                        expected.fpscr, actual.fpscr,
                        "seed={seed} word={word:#x} fpscr={fpscr:#x} available={fp_available}"
                    );
                    assert_eq!(
                        expected, actual,
                        "seed={seed} word={word:#x} fpscr={fpscr:#x} available={fp_available}"
                    );
                }
            }
        }
    }
}

#[test]
fn single_precision_arithmetic_matches() {
    for seed in 1..=100 {
        for &xo in &[18u32, 20, 21, 25] {
            for rc in 0..=1 {
                let operand = if xo == 25 { 4 << 6 } else { 4 << 11 };
                let word = (59 << 26) | (3 << 21) | (2 << 16) | operand | (xo << 1) | rc;
                let expected = run(&[word], seed, PpcAlignmentPolicy::Trap, 100, false, None);
                let actual = run(&[word], seed, PpcAlignmentPolicy::Trap, 100, true, None);
                assert_eq!(expected.fpr, actual.fpr, "seed={seed} xo={xo} rc={rc}");
                assert_eq!(expected.fpscr, actual.fpscr, "seed={seed} xo={xo} rc={rc}");
                assert_eq!(expected, actual, "seed={seed} xo={xo} rc={rc}");
            }
        }
    }
}

#[test]
fn multiple_word_transfers_match_on_partial_faults() {
    for &op in &[46, 47] {
        for &offset in &[0u32, 1, 4, 8, 12, 16] {
            for &policy in &[PpcAlignmentPolicy::Trap, PpcAlignmentPolicy::EmulateData] {
                let address = DATA + DATA_LEN as u32 - offset;
                let words = [
                    d_form(15, 5, 0, address >> 16),
                    d_form(24, 5, 5, address),
                    d_form(op, 28, 5, 0),
                ];
                let expected = run(&words, 7, policy, 100, false, None);
                let actual = run(&words, 7, policy, 100, true, None);
                assert_eq!(
                    expected, actual,
                    "op={op} offset={offset} policy={policy:?}"
                );
            }
        }
    }
}

#[test]
fn division_and_arithmetic_shift_edges_match() {
    for &a in &[0u32, 1, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff, 0x8000_0001] {
        for &b in &[0u32, 1, 31, 32, 33, 63, 64, 0xffff_ffff] {
            for &xo in &[491, 792] {
                let words = [
                    d_form(15, 3, 0, a >> 16),
                    d_form(24, 3, 3, a),
                    d_form(15, 4, 0, b >> 16),
                    d_form(24, 4, 4, b),
                    x_form(31, 3, 4, 4, xo, 1),
                ];
                let expected = run(&words, 1, PpcAlignmentPolicy::Trap, 100, false, None);
                let actual = run(&words, 1, PpcAlignmentPolicy::Trap, 100, true, None);
                assert_eq!(expected, actual, "a={a:#x} b={b:#x} xo={xo}");
            }
        }
    }
}

#[test]
fn random_programs_match_the_interpreter() {
    let iterations: u64 = std::env::var("PPC_JIT_FUZZ_ITERATIONS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4000);
    for seed in 1..=iterations {
        let mut rng = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
        let len = 1 + rng.below(14) as usize;
        let words: Vec<u32> = (0..len).map(|_| random_word(&mut rng)).collect();
        let policy = if rng.below(2) == 0 {
            PpcAlignmentPolicy::Trap
        } else {
            PpcAlignmentPolicy::EmulateData
        };
        let budget = if rng.below(4) == 0 {
            1 + u64::from(rng.below(6))
        } else {
            1000
        };
        let expected = run(&words, seed, policy, budget, false, None);
        let actual = run(&words, seed, policy, budget, true, None);
        assert_eq!(
            expected, actual,
            "seed {seed}, policy {policy:?}, budget {budget}, words {:08x?}",
            words
        );
    }
    let runs = NATIVE_RUNS.load(std::sync::atomic::Ordering::Relaxed);
    eprintln!("native block runs: {runs}");
    assert!(runs > iterations, "JIT barely ran: {runs}");
    let regions = REGIONS.load(std::sync::atomic::Ordering::Relaxed);
    eprintln!("regions compiled: {regions}");
    assert!(regions > 0, "no regions formed");
}

/// Background compilation only changes when native code takes over: the
/// loop keeps running in the interpreter until the worker finishes, then
/// switches without changing the result.
#[test]
fn background_compilation_installs_code_without_changing_results() {
    // r3 = 0; loop: r3 += 1; cmpwi r3, 30000; blt loop; nop
    let words = [
        0x3860_0000,
        0x3863_0001,
        0x2c03_7530,
        0x4180_fff8,
        0x6000_0000,
    ];
    let halt = CODE + 16;
    let run = |background: Option<bool>| {
        let code: Vec<u8> = words.iter().flat_map(|w: &u32| w.to_be_bytes()).collect();
        let mut memory = PpcSectionMem::new();
        memory.add_readonly_region(CODE, code);
        let mut cpu = PpcCpu::new();
        cpu.pc = CODE;
        if let Some(background) = background {
            cpu.enable_jit(PpcJitConfig {
                threshold: 2,
                verify: true,
                jitdump: false,
                background,
                hot_threshold: 2,
            })
            .unwrap();
        }
        let mut slices = 0;
        while cpu.pc != halt {
            cpu.run_with_imports(&mut memory, 50, halt, 0, 0, |_, _, _| unreachable!());
            // Give the worker a chance (block, then region) before the loop finishes.
            if background == Some(true) && cpu.jit_stats().regions_compiled == 0 {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            slices += 1;
            assert!(slices < 1_000_000);
        }
        (cpu.gpr[3], cpu.cr, cpu.time_base(), cpu.jit_stats())
    };
    let interpreted = run(None);
    for background in [false, true] {
        let jitted = run(Some(background));
        assert_eq!(jitted.0, interpreted.0);
        assert_eq!(jitted.1, interpreted.1);
        assert_eq!(jitted.2, interpreted.2);
        assert!(jitted.3.blocks_compiled > 0, "background={background}");
        assert!(jitted.3.block_runs > 0, "background={background}");
        assert!(jitted.3.regions_compiled > 0, "background={background}");
    }
}

/// Loops whose bodies span several blocks run long enough to form regions,
/// enter them, follow their internal edges and leave them mid-way (faults,
/// budget, exits).
#[test]
fn random_loops_match_the_interpreter() {
    let iterations: u64 = std::env::var("PPC_JIT_FUZZ_ITERATIONS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1500);
    let regions_before = REGIONS.load(std::sync::atomic::Ordering::Relaxed);
    for seed in 1..=iterations {
        let mut rng = Rng(seed.wrapping_mul(0xd1b5_4a32_d192_ed03) | 1);
        let len = 2 + rng.below(12) as usize;
        let mut words: Vec<u32> = (0..len).map(|_| random_word(&mut rng)).collect();
        // bdnz back to the start of the body.
        let back = (len as u32 * 4).wrapping_neg() & 0xfffc;
        words.push((16 << 26) | (16 << 21) | back);
        let policy = if rng.below(2) == 0 {
            PpcAlignmentPolicy::Trap
        } else {
            PpcAlignmentPolicy::EmulateData
        };
        let budget = [1000, 3000, 1 + u64::from(rng.below(200))][rng.below(3) as usize];
        let ctr = Some(20 + rng.below(300));
        let expected = run(&words, seed, policy, budget, false, ctr);
        let actual = run(&words, seed, policy, budget, true, ctr);
        assert_eq!(
            expected, actual,
            "loop seed {seed}, policy {policy:?}, budget {budget}, ctr {ctr:?}, words {:08x?}",
            words
        );
    }
    let regions = REGIONS.load(std::sync::atomic::Ordering::Relaxed) - regions_before;
    eprintln!("loop regions compiled: {regions}");
    assert!(regions > iterations / 4, "regions barely formed: {regions}");
}

/// Two copies of a routine 256 KiB apart share an interpreter cache slot and
/// keep evicting each other's entry there; their compiled code and regions
/// live in the JIT table and survive that: no block compiles twice (running
/// twice as long compiles nothing more) and each entry forms one region.
#[test]
fn routines_sharing_an_interpreter_cache_slot_keep_their_regions() {
    const TWIN: u32 = 0x4_0000;
    let routine = [
        0x3880_0000, // li r4, 0
        0x3884_0001, // loop: addi r4, r4, 1
        0x7080_0001, // andi. r0, r4, 1
        0x4182_0008, // beq skip
        0x3863_0001, // addi r3, r3, 1
        0x2c04_0032, // skip: cmpwi r4, 50
        0x4180_ffec, // blt loop
        0x4e80_0020, // blr
    ];
    let first = CODE + 0x1000;
    let second = first + TWIN;
    let bl = |from: u32, to: u32| (18 << 26) | (to.wrapping_sub(from) & 0x03ff_fffc) | 1;
    let driver = [
        bl(CODE, first),
        bl(CODE + 4, second),
        0x4200_fff8, // bdnz -8
        0x6000_0000, // halt
    ];
    let halt = CODE + 12;
    let mut code = vec![0u8; (second - CODE) as usize + routine.len() * 4];
    let mut place = |at: u32, words: &[u32]| {
        for (index, word) in words.iter().enumerate() {
            let offset = (at - CODE) as usize + index * 4;
            code[offset..offset + 4].copy_from_slice(&word.to_be_bytes());
        }
    };
    place(CODE, &driver);
    place(first, &routine);
    place(second, &routine);
    let run = |jit: bool, calls: u32| {
        let mut memory = PpcSectionMem::new();
        memory.add_readonly_region(CODE, code.clone());
        let mut cpu = PpcCpu::new();
        cpu.pc = CODE;
        cpu.ctr = calls;
        if jit {
            cpu.enable_jit(PpcJitConfig {
                threshold: 2,
                verify: false,
                jitdump: false,
                background: false,
                hot_threshold: 20,
            })
            .unwrap();
        }
        let mut slices = 0;
        while cpu.pc != halt {
            cpu.run_with_imports(&mut memory, 1000, halt, 0, 0, |_, _, _| unreachable!());
            slices += 1;
            assert!(slices < 1_000_000);
        }
        let stats = jit.then(|| cpu.jit_stats());
        ((cpu.gpr[3], cpu.cr, cpu.time_base()), stats)
    };
    let (interpreted, _) = run(false, 300);
    let (jitted, short) = run(true, 300);
    assert_eq!(jitted, interpreted);
    let (_, long) = run(true, 600);
    let (short, long) = (short.unwrap(), long.unwrap());
    eprintln!("{short:?}\n{long:?}");
    assert!(short.regions_compiled > 0, "no regions formed");
    assert_eq!(
        long.blocks_compiled, short.blocks_compiled,
        "blocks compiled again"
    );
    assert!(
        long.regions_compiled <= long.blocks_compiled,
        "regions formed again: {long:?}"
    );
}

#[test]
fn memory_remapping_during_a_native_block_matches_interpreter() {
    use ppc::PpcMemory;

    struct RemappingBus {
        code: PpcSectionMem,
        data: Box<[u8; 4096]>,
    }
    impl PpcMemory for RemappingBus {
        fn read_u8(&mut self, addr: u32) -> Option<u8> {
            if (DATA..DATA + 4096).contains(&addr) {
                Some(self.data[(addr - DATA) as usize])
            } else {
                self.code.read_u8(addr)
            }
        }
        #[allow(clippy::replace_box)] // Replacing the allocation simulates memory remapping.
        fn write_u8(&mut self, addr: u32, value: u8) -> Option<()> {
            if addr != DATA {
                return None;
            }
            self.data = Box::new([value; 4096]);
            Some(())
        }
        fn instruction_cache_token(&mut self, addr: u32) -> Option<u64> {
            self.code.instruction_cache_token(addr)
        }
        fn global_instruction_cache_token(&self) -> Option<u64> {
            self.code.global_instruction_cache_token()
        }
        fn code_epoch(&self) -> Option<u64> {
            self.code.code_epoch()
        }
    }
    let words = [
        d_form(34, 3, 5, 0),
        d_form(38, 4, 5, 0),
        d_form(34, 6, 5, 0),
        0x48000000,
    ];
    let code: Vec<_> = words.into_iter().flat_map(u32::to_be_bytes).collect();
    let run = |jit| {
        let mut code_mem = PpcSectionMem::new();
        code_mem.add_readonly_region(CODE, code.clone());
        let mut mem = RemappingBus {
            code: code_mem,
            data: Box::new([1; 4096]),
        };
        let mut cpu = PpcCpu::new();
        cpu.pc = CODE;
        cpu.gpr[4] = 7;
        cpu.gpr[5] = DATA;
        if jit {
            cpu.enable_jit(PpcJitConfig {
                threshold: 0,
                background: false,
                ..Default::default()
            })
            .unwrap();
        }
        cpu.run_with_imports(&mut mem, 3, 0, 0, 0, |_, _, _| unreachable!());
        if jit {
            assert!(cpu.jit_stats().block_runs > 0);
        }
        (cpu.gpr[3], cpu.gpr[6])
    };
    assert_eq!(run(false), (1, 7));
    assert_eq!(run(true), run(false));
}

#[test]
fn load_remapping_code_exits_a_hot_region() {
    use ppc::PpcMemory;

    struct BankSwitchingBus {
        memory: PpcSectionMem,
        switch_on_read: bool,
    }
    impl PpcMemory for BankSwitchingBus {
        fn read_u8(&mut self, addr: u32) -> Option<u8> {
            if (DATA..DATA + 8).contains(&addr) {
                if std::mem::take(&mut self.switch_on_read) {
                    self.memory
                        .add_readonly_region(CODE + 8, d_form(14, 3, 3, 7).to_be_bytes().to_vec());
                }
                Some(0)
            } else {
                self.memory.read_u8(addr)
            }
        }
        fn write_u8(&mut self, addr: u32, value: u8) -> Option<()> {
            self.memory.write_u8(addr, value)
        }
        fn instruction_cache_token(&mut self, addr: u32) -> Option<u64> {
            self.memory.instruction_cache_token(addr)
        }
        fn global_instruction_cache_token(&self) -> Option<u64> {
            self.memory.global_instruction_cache_token()
        }
        fn code_epoch(&self) -> Option<u64> {
            self.memory.code_epoch()
        }
    }

    // Two blocks: load and branch; increment and branch back.
    let run = |jit, load_opcode| {
        let words = [
            d_form(load_opcode, 4, 5, 0),
            0x4800_0004,
            d_form(14, 3, 3, 1),
            0x4bff_fff4,
        ];
        let mut memory = PpcSectionMem::new();
        memory.add_readonly_region(CODE, words.into_iter().flat_map(u32::to_be_bytes).collect());
        let mut bus = BankSwitchingBus {
            memory,
            switch_on_read: false,
        };
        let mut cpu = PpcCpu::new();
        cpu.pc = CODE;
        cpu.gpr[5] = DATA;
        if jit {
            cpu.enable_jit(PpcJitConfig {
                threshold: 0,
                hot_threshold: 2,
                background: false,
                verify: true,
                jitdump: false,
            })
            .unwrap();
        }
        cpu.run_with_imports(&mut bus, 400, 0, 0, 0, |_, _, _| unreachable!());
        assert_eq!(cpu.pc, CODE);
        if jit {
            assert!(cpu.jit_stats().regions_compiled > 0);
        }
        let before = cpu.gpr[3];
        bus.switch_on_read = true;
        cpu.run_with_imports(&mut bus, 4, 0, 0, 0, |_, _, _| unreachable!());
        (cpu.gpr[3] - before, cpu.pc, cpu.time_base())
    };
    for load_opcode in [34, 48, 50] {
        // lbz, lfs, lfd
        let interpreted = run(false, load_opcode);
        assert_eq!(interpreted.0, 7);
        assert_eq!(run(true, load_opcode), interpreted);
    }
}

#[test]
fn a_region_mapped_between_runs_is_read_instead_of_a_stale_direct_page() {
    // lbz r3,0(r5); stb r3,1(r5); b .
    let words = [d_form(34, 3, 5, 0), d_form(38, 3, 5, 1), 0x48000000];
    let code: Vec<_> = words.into_iter().flat_map(u32::to_be_bytes).collect();
    let run = |jit| {
        let mut memory = PpcSectionMem::new();
        memory.add_readonly_region(CODE, code.clone());
        memory.add_region(DATA, vec![1; 4096]);
        let mut cpu = PpcCpu::new();
        cpu.gpr[5] = DATA;
        if jit {
            cpu.enable_jit(PpcJitConfig {
                threshold: 0,
                background: false,
                ..Default::default()
            })
            .unwrap();
        }
        let mut seen = Vec::new();
        // The first run compiles the block, the second runs it natively and
        // fills the direct-access table, the third follows a remapping.
        for value in [1, 1, 7] {
            if value == 7 {
                // The host maps a new page over the data between runs. Its
                // byte at 1 differs from the one the program stores there,
                // so a store to the old page would show.
                let mut page = vec![7; 4096];
                page[1] = 9;
                memory.add_region(DATA, page);
            }
            cpu.pc = CODE;
            cpu.run_with_imports(&mut memory, 20, 0, 0, 0, |_, _, _| unreachable!());
            let mut byte = [0];
            memory.read_bytes_into(DATA + 1, &mut byte).unwrap();
            seen.push((cpu.gpr[3], byte[0]));
        }
        if jit {
            assert!(cpu.jit_stats().instructions > 0);
        }
        seen
    };
    assert_eq!(run(false), [(1, 1), (1, 1), (7, 7)]);
    assert_eq!(run(true), run(false));
}

#[test]
fn direct_page_loads_and_stores_match_the_interpreter_and_skip_the_bus() {
    use ppc::PpcMemory;

    /// A plain memory that counts the accesses it serves through its methods
    /// and offers its data page for direct reads and writes.
    struct CountingBus {
        memory: PpcSectionMem,
        method_accesses: u64,
    }
    impl PpcMemory for CountingBus {
        fn read_u8(&mut self, addr: u32) -> Option<u8> {
            self.method_accesses += u64::from(addr >= DATA);
            self.memory.read_u8(addr)
        }
        fn write_u8(&mut self, addr: u32, value: u8) -> Option<()> {
            self.method_accesses += 1;
            self.memory.write_u8(addr, value)
        }
        fn direct_read_page(&mut self, page: u32) -> Option<*const u8> {
            self.memory.direct_read_page(page)
        }
        fn direct_read_epoch(&self) -> Option<[u64; 2]> {
            self.memory.direct_read_epoch()
        }
        fn direct_write_page(&mut self, page: u32) -> Option<*mut u8> {
            self.memory.direct_write_page(page)
        }
        fn direct_write_epoch(&self) -> Option<[u64; 4]> {
            self.memory.direct_write_epoch()
        }
        fn instruction_cache_token(&mut self, addr: u32) -> Option<u64> {
            self.memory.instruction_cache_token(addr)
        }
        fn global_instruction_cache_token(&self) -> Option<u64> {
            self.memory.global_instruction_cache_token()
        }
        fn code_epoch(&self) -> Option<u64> {
            self.memory.code_epoch()
        }
    }
    // A loop over every access width, aligned and not:
    //   lwz r3,0(r5); lhz r4,6(r5); lha r6,10(r5); lbz r7,13(r5)
    //   stw r3,64(r5); sth r4,70(r5); stb r6,77(r5); stw r7,81(r5) (misaligned)
    //   lwz r8,1(r5) (misaligned); addi r5,r5,96; bdnz loop; b .
    let words = [
        d_form(32, 3, 5, 0),
        d_form(40, 4, 5, 6),
        d_form(42, 6, 5, 10),
        d_form(34, 7, 5, 13),
        d_form(36, 3, 5, 64),
        d_form(44, 4, 5, 70),
        d_form(38, 6, 5, 77),
        d_form(36, 7, 5, 81),
        d_form(32, 8, 5, 1),
        d_form(14, 5, 5, 96),
        0x4200_ffd8,
        0x4800_0000,
    ];
    let code: Vec<_> = words.into_iter().flat_map(u32::to_be_bytes).collect();
    let data: Vec<u8> = (0..DATA_LEN).map(|i| (i * 37 + 11) as u8).collect();
    let run = |jit| {
        let mut memory = PpcSectionMem::new();
        memory.add_readonly_region(CODE, code.clone());
        memory.add_region(DATA, data.clone());
        let mut bus = CountingBus {
            memory,
            method_accesses: 0,
        };
        let mut cpu = PpcCpu::new();
        cpu.alignment_policy = PpcAlignmentPolicy::EmulateData;
        cpu.pc = CODE;
        cpu.gpr[5] = DATA;
        cpu.ctr = 60;
        if jit {
            cpu.enable_jit(PpcJitConfig {
                threshold: 0,
                background: false,
                ..Default::default()
            })
            .unwrap();
        }
        cpu.run_with_imports(&mut bus, 2000, 0, 0, 0, |_, _, _| unreachable!());
        let mut bytes = vec![0; DATA_LEN];
        bus.memory.read_bytes_into(DATA, &mut bytes).unwrap();
        ((cpu.gpr, bytes), bus.method_accesses)
    };
    let (interpreted, interpreted_accesses) = run(false);
    let (jitted, jitted_accesses) = run(true);
    assert!(interpreted == jitted, "direct accesses changed the result");
    // No access crosses a page, so with misaligned accesses allowed only
    // table misses (once per page and epoch) may use the methods.
    assert!(
        jitted_accesses * 20 < interpreted_accesses,
        "{jitted_accesses} of {interpreted_accesses} accesses used the methods"
    );
}

#[test]
fn misaligned_direct_accesses_match_the_interpreter_at_page_ends() {
    use ppc::PpcMemory;

    struct CountingBus {
        memory: PpcSectionMem,
        method_accesses: u64,
    }
    impl PpcMemory for CountingBus {
        fn read_u8(&mut self, addr: u32) -> Option<u8> {
            self.method_accesses += u64::from(addr >= DATA);
            self.memory.read_u8(addr)
        }
        fn write_u8(&mut self, addr: u32, value: u8) -> Option<()> {
            self.method_accesses += u64::from(addr >= DATA);
            self.memory.write_u8(addr, value)
        }
        fn direct_read_page(&mut self, page: u32) -> Option<*const u8> {
            self.memory.direct_read_page(page)
        }
        fn direct_read_epoch(&self) -> Option<[u64; 2]> {
            self.memory.direct_read_epoch()
        }
        fn direct_write_page(&mut self, page: u32) -> Option<*mut u8> {
            self.memory.direct_write_page(page)
        }
        fn direct_write_epoch(&self) -> Option<[u64; 4]> {
            self.memory.direct_write_epoch()
        }
        fn instruction_cache_token(&mut self, addr: u32) -> Option<u64> {
            self.memory.instruction_cache_token(addr)
        }
        fn global_instruction_cache_token(&self) -> Option<u64> {
            self.memory.global_instruction_cache_token()
        }
        fn code_epoch(&self) -> Option<u64> {
            self.memory.code_epoch()
        }
    }
    // Three one-page regions. r5 walks one byte at a time across the end of
    // the first page, so every load width meets every offset near it; the
    // stores, 4 KiB further on, cross the end of the second page:
    //   lwz r3,0(r5); lhz r4,1(r5); lha r6,2(r5)
    //   stw r3,0x1000(r5); sth r4,0x1005(r5)
    //   add r7,r7,r3; add r7,r7,r4; add r7,r7,r6 (every value loaded counts)
    //   addi r5,r5,1; bdnz loop; b .
    let words = [
        d_form(32, 3, 5, 0),
        d_form(40, 4, 5, 1),
        d_form(42, 6, 5, 2),
        d_form(36, 3, 5, 0x1000),
        d_form(44, 4, 5, 0x1005),
        x_form(31, 7, 7, 3, 266, 0),
        x_form(31, 7, 7, 4, 266, 0),
        x_form(31, 7, 7, 6, 266, 0),
        d_form(14, 5, 5, 1),
        0x4200_ffdc,
        0x4800_0000,
    ];
    let code: Vec<_> = words.into_iter().flat_map(u32::to_be_bytes).collect();
    const LEN: usize = 0x3000;
    let data: Vec<u8> = (0..LEN).map(|i| (i * 37 + 11) as u8).collect();
    let run = |jit, policy| {
        // Each page is its own region, so the host bytes after a page are
        // not the next page: they are spare capacity holding a sentinel,
        // which an access running past the page would read or overwrite.
        let mut memory = PpcSectionMem::new();
        memory.add_readonly_region(CODE, code.clone());
        for page in 0..3 {
            let mut bytes = data[page * 0x1000..(page + 1) * 0x1000].to_vec();
            bytes.resize(0x1000 + 16, 0xa5);
            bytes.truncate(0x1000);
            memory.add_region(DATA + page as u32 * 0x1000, bytes);
        }
        let mut bus = CountingBus {
            memory,
            method_accesses: 0,
        };
        let mut cpu = PpcCpu::new();
        cpu.alignment_policy = policy;
        cpu.pc = CODE;
        // Under `Trap`, the first pass's word load is the last aligned one
        // in the page, and its halfword load, one byte into that word, traps.
        cpu.gpr[5] = DATA + 0x1000
            - if policy == PpcAlignmentPolicy::Trap {
                4
            } else {
                48
            };
        cpu.ctr = 64;
        if jit {
            cpu.enable_jit(PpcJitConfig {
                threshold: 0,
                background: false,
                ..Default::default()
            })
            .unwrap();
        }
        let result = cpu.run_with_imports(&mut bus, 2000, 0, 0, 0, |_, _, _| unreachable!());
        let mut bytes = vec![0; LEN];
        bus.memory.read_bytes_into(DATA, &mut bytes).unwrap();
        (
            (format!("{result:?}"), cpu.pc, cpu.gpr, cpu.ctr, bytes),
            bus.method_accesses,
        )
    };
    for policy in [PpcAlignmentPolicy::Trap, PpcAlignmentPolicy::EmulateData] {
        let (interpreted, interpreted_accesses) = run(false, policy);
        let (jitted, jitted_accesses) = run(true, policy);
        assert!(
            interpreted == jitted,
            "{policy:?}: direct accesses changed the result"
        );
        if policy == PpcAlignmentPolicy::EmulateData {
            assert_eq!(interpreted.3, 0, "the loop must finish");
            // Only accesses that cross into the second page (and table
            // misses) may use the methods.
            assert!(
                jitted_accesses * 10 < interpreted_accesses,
                "{jitted_accesses} of {interpreted_accesses} accesses used the methods"
            );
        } else {
            assert!(interpreted.0.contains("Alignment"), "{}", interpreted.0);
            assert_eq!(
                interpreted.2[3],
                u32::from_be_bytes(data[0xffc..0x1000].try_into().unwrap())
            );
        }
    }
}

#[test]
fn a_page_first_executed_between_chained_blocks_leaves_the_direct_write_table() {
    use ppc::PpcMemory;

    /// Writable memory that, once `marking` is set, marks a page executed
    /// the first time its instruction token is asked for, moving its code
    /// and direct-write epochs. It counts the stores that reach `write_u8`
    /// on executed pages.
    struct MarkingBus {
        memory: PpcSectionMem,
        marking: bool,
        generation: u64,
        executed: std::collections::BTreeSet<u32>,
        writes_to_executed: u64,
    }
    impl PpcMemory for MarkingBus {
        fn read_u8(&mut self, addr: u32) -> Option<u8> {
            self.memory.read_u8(addr)
        }
        fn write_u8(&mut self, addr: u32, value: u8) -> Option<()> {
            if self.executed.contains(&(addr >> 12)) {
                self.writes_to_executed += 1;
            }
            self.memory.write_u8(addr, value)
        }
        fn instruction_cache_token(&mut self, addr: u32) -> Option<u64> {
            if self.marking {
                self.executed.insert(addr >> 12);
            }
            Some(1 + u64::from(addr >> 12))
        }
        fn code_epoch(&self) -> Option<u64> {
            Some(self.generation + self.executed.len() as u64)
        }
        fn direct_write_page(&mut self, page: u32) -> Option<*mut u8> {
            if self.executed.contains(&page) {
                return None;
            }
            self.memory.direct_write_page(page)
        }
        fn direct_write_epoch(&self) -> Option<[u64; 4]> {
            let [identity, mapping, ..] = self.memory.direct_write_epoch()?;
            Some([identity, mapping, self.executed.len() as u64, 0])
        }
    }
    const SECOND: u32 = CODE + 0x1000;
    // First page: stw r4,0(r5); b SECOND. Second page, where r5 points:
    // stw r4,0(r5); b CODE. Running the second block marks its page
    // executed, so later stores to it must reach the memory.
    let mut code = vec![0u8; 0x2000];
    for (at, word) in [
        (0, d_form(36, 4, 5, 0)),
        (4, 0x4800_0000 | (SECOND - CODE - 4)),
        (0x1000, d_form(36, 4, 5, 0)),
        (
            0x1004,
            0x4800_0000 | ((CODE.wrapping_sub(SECOND + 4)) & 0x03ff_fffc),
        ),
    ] {
        code[at..at + 4].copy_from_slice(&word.to_be_bytes());
    }
    let run = |jit| {
        let mut memory = PpcSectionMem::new();
        memory.add_region(CODE, code.clone());
        let mut bus = MarkingBus {
            memory,
            marking: false,
            generation: 0,
            executed: Default::default(),
            writes_to_executed: 0,
        };
        let mut cpu = PpcCpu::new();
        cpu.pc = CODE;
        cpu.gpr[4] = 0x6000_0000;
        cpu.gpr[5] = SECOND + 0x800;
        if jit {
            cpu.enable_jit(PpcJitConfig {
                threshold: 0,
                background: false,
                ..Default::default()
            })
            .unwrap();
        }
        // Both blocks compile and chain while no page counts as executed.
        cpu.run_with_imports(&mut bus, 400, 0, 0, 0, |_, _, _| unreachable!());
        // The host turns marking on and moves the code epoch, so the next
        // run checks the blocks' tokens again, from inside the chaining loop
        // for the second block.
        bus.marking = true;
        bus.generation += 100;
        cpu.run_with_imports(&mut bus, 400, 0, 0, 0, |_, _, _| unreachable!());
        if jit {
            assert!(cpu.jit_stats().instructions > 600, "{:?}", cpu.jit_stats());
        }
        bus.writes_to_executed
    };
    let interpreted = run(false);
    assert!(interpreted > 0);
    assert_eq!(run(true), interpreted);
}

#[test]
fn a_cpu_with_its_direct_access_table_is_send_and_sync() {
    fn shareable<T: Send + Sync>() {}
    shareable::<PpcCpu>();
}

#[test]
fn store_remapping_code_exits_a_hot_region() {
    use ppc::PpcMemory;

    // As `load_remapping_code_exits_a_hot_region`, with the remapping done by
    // a store: one the JIT lowers (`stb`, `stw`) and one it interprets
    // (`stwbrx`).
    struct BankSwitchingBus {
        memory: PpcSectionMem,
        switch_on_write: bool,
    }
    impl PpcMemory for BankSwitchingBus {
        fn read_u8(&mut self, addr: u32) -> Option<u8> {
            self.memory.read_u8(addr)
        }
        fn write_u8(&mut self, addr: u32, value: u8) -> Option<()> {
            if (DATA..DATA + 8).contains(&addr) {
                if std::mem::take(&mut self.switch_on_write) {
                    self.memory
                        .add_readonly_region(CODE + 8, d_form(14, 3, 3, 7).to_be_bytes().to_vec());
                }
                let _ = value;
                Some(())
            } else {
                self.memory.write_u8(addr, value)
            }
        }
        fn instruction_cache_token(&mut self, addr: u32) -> Option<u64> {
            self.memory.instruction_cache_token(addr)
        }
        fn global_instruction_cache_token(&self) -> Option<u64> {
            self.memory.global_instruction_cache_token()
        }
        fn code_epoch(&self) -> Option<u64> {
            self.memory.code_epoch()
        }
    }

    let run = |jit, store: u32| {
        let words = [store, 0x4800_0004, d_form(14, 3, 3, 1), 0x4bff_fff4];
        let mut memory = PpcSectionMem::new();
        memory.add_readonly_region(CODE, words.into_iter().flat_map(u32::to_be_bytes).collect());
        let mut bus = BankSwitchingBus {
            memory,
            switch_on_write: false,
        };
        let mut cpu = PpcCpu::new();
        cpu.pc = CODE;
        cpu.gpr[5] = DATA;
        cpu.gpr[6] = 0;
        if jit {
            cpu.enable_jit(PpcJitConfig {
                threshold: 0,
                hot_threshold: 2,
                background: false,
                verify: true,
                jitdump: false,
            })
            .unwrap();
        }
        cpu.run_with_imports(&mut bus, 400, 0, 0, 0, |_, _, _| unreachable!());
        assert_eq!(cpu.pc, CODE);
        if jit {
            assert!(cpu.jit_stats().regions_compiled > 0);
        }
        let before = cpu.gpr[3];
        bus.switch_on_write = true;
        cpu.run_with_imports(&mut bus, 4, 0, 0, 0, |_, _, _| unreachable!());
        (cpu.gpr[3] - before, cpu.pc, cpu.time_base())
    };
    for store in [
        d_form(38, 4, 5, 0),         // stb r4,0(r5)
        d_form(36, 4, 5, 0),         // stw r4,0(r5)
        x_form(31, 4, 5, 6, 662, 0), // stwbrx r4,r5,r6
    ] {
        let interpreted = run(false, store);
        assert_eq!(interpreted.0, 7, "{store:#010x}");
        assert_eq!(run(true, store), interpreted, "{store:#010x}");
    }
}

#[test]
fn code_compiled_for_misaligned_access_is_not_run_after_the_policy_traps() {
    // A loop of misaligned loads, hot under `EmulateData`, then run again
    // under `Trap`: the first load must raise the alignment exception.
    //   lwz r3,1(r5); bdnz loop; b .
    let words = [d_form(32, 3, 5, 1), 0x4200_fffc, 0x4800_0000];
    let code: Vec<_> = words.into_iter().flat_map(u32::to_be_bytes).collect();
    let run = |jit| {
        let mut memory = PpcSectionMem::new();
        memory.add_readonly_region(CODE, code.clone());
        memory.add_region(DATA, (0..DATA_LEN).map(|i| i as u8).collect());
        let mut cpu = PpcCpu::new();
        cpu.alignment_policy = PpcAlignmentPolicy::EmulateData;
        cpu.pc = CODE;
        cpu.gpr[5] = DATA;
        cpu.ctr = 1000;
        if jit {
            cpu.enable_jit(PpcJitConfig {
                threshold: 0,
                hot_threshold: 2,
                background: false,
                verify: true,
                jitdump: false,
            })
            .unwrap();
        }
        cpu.run_with_imports(&mut memory, 400, 0, 0, 0, |_, _, _| unreachable!());
        if jit {
            assert!(cpu.jit_stats().regions_compiled > 0);
        }
        cpu.alignment_policy = PpcAlignmentPolicy::Trap;
        cpu.pc = CODE;
        let result = cpu.run_with_imports(&mut memory, 400, 0, 0, 0, |_, _, _| unreachable!());
        (format!("{result:?}"), cpu.pc, cpu.gpr[3], cpu.ctr)
    };
    let interpreted = run(false);
    assert!(interpreted.0.contains("Alignment"), "{}", interpreted.0);
    assert_eq!(run(true), interpreted);
}

#[test]
fn repeated_alignment_policy_switches_reuse_compiled_engines_and_match_interpreter() {
    // Switch between `EmulateData` and `Trap` multiple times on the same CPU:
    // every run matches the interpreter, and once both policy engines have
    // compiled the hot loop, later switches reuse them without recompiling.
    //   lwz r3,1(r5); bdnz loop; b .
    let words = [d_form(32, 3, 5, 1), 0x4200_fffc, 0x4800_0000];
    let code: Vec<_> = words.into_iter().flat_map(u32::to_be_bytes).collect();
    let policies = [
        PpcAlignmentPolicy::EmulateData,
        PpcAlignmentPolicy::Trap,
        PpcAlignmentPolicy::EmulateData,
        PpcAlignmentPolicy::Trap,
        PpcAlignmentPolicy::EmulateData,
        PpcAlignmentPolicy::Trap,
    ];
    let run = |jit| {
        let mut memory = PpcSectionMem::new();
        memory.add_readonly_region(CODE, code.clone());
        memory.add_region(DATA, (0..DATA_LEN).map(|i| i as u8).collect());
        let mut cpu = PpcCpu::new();
        cpu.alignment_policy = PpcAlignmentPolicy::EmulateData;
        cpu.gpr[5] = DATA;
        if jit {
            cpu.enable_jit(PpcJitConfig {
                threshold: 0,
                hot_threshold: 2,
                background: false,
                verify: true,
                jitdump: false,
            })
            .unwrap();
        }
        let mut outcomes = Vec::new();
        let mut compiled_after_first_pair = None;
        for (step, policy) in policies.into_iter().enumerate() {
            cpu.alignment_policy = policy;
            cpu.pc = CODE;
            cpu.ctr = 200;
            let result = cpu.run_with_imports(&mut memory, 400, 0, 0, 0, |_, _, _| unreachable!());
            outcomes.push((format!("{result:?}"), cpu.pc, cpu.gpr[3], cpu.ctr));
            if jit && step == 1 {
                let stats = cpu.jit_stats();
                assert!(stats.blocks_compiled > 0);
                assert!(stats.regions_compiled > 0);
                compiled_after_first_pair = Some((stats.blocks_compiled, stats.regions_compiled));
            }
        }
        if jit {
            let stats = cpu.jit_stats();
            assert_eq!(
                Some((stats.blocks_compiled, stats.regions_compiled)),
                compiled_after_first_pair,
                "later policy switches must reuse the retained engines without recompiling"
            );
        }
        outcomes
    };
    let interpreted = run(false);
    assert!(interpreted[1].0.contains("Alignment"));
    assert!(interpreted[3].0.contains("Alignment"));
    assert!(interpreted[5].0.contains("Alignment"));
    assert_eq!(run(true), interpreted);
}

#[test]
fn word_copy_blocks_compile_and_join_hot_regions() {
    use ppc::PpcMemory;
    const CODE: u32 = 0x1000;
    const DATA: u32 = 0x2000;
    // Block 0: lwz r3, 0(r5); stw r3, 4(r5) (`word_copy` shape, 2 instructions).
    // Block 1: addi r3, r3, 1; stw r3, 0(r5) (2 instructions).
    // Block 2: bdnz CODE (loops across the `word_copy` block).
    let words = [
        d_form(32, 3, 5, 0),
        d_form(36, 3, 5, 4),
        d_form(14, 3, 3, 1),
        d_form(36, 3, 5, 0),
        0x4200_fff0, // bdnz -16 -> CODE
        0x4e80_0020, // blr -> halt_pc = 0
    ];
    let run = |jit| {
        let mut memory = PpcSectionMem::new();
        memory.add_readonly_region(CODE, words.into_iter().flat_map(u32::to_be_bytes).collect());
        let mut data = vec![0u8; 4096];
        data[0..4].copy_from_slice(&10u32.to_be_bytes());
        memory.add_region(DATA, data);

        let mut cpu = PpcCpu::new();
        cpu.alignment_policy = PpcAlignmentPolicy::EmulateData;
        cpu.pc = CODE;
        cpu.lr = 0;
        cpu.ctr = 64;
        cpu.gpr[5] = DATA;
        if jit {
            cpu.enable_jit(PpcJitConfig {
                threshold: 2,
                hot_threshold: 4,
                background: false,
                verify: true,
                jitdump: false,
            })
            .unwrap();
        }
        let result = cpu.run_with_imports(&mut memory, 1000, 0, 0, 0, |_, _, _| unreachable!());
        if jit {
            let stats = cpu.jit_stats();
            assert_eq!(stats.blocks_compiled, 3, "{stats:?}");
            assert!(stats.regions_compiled >= 1, "{stats:?}");
        }
        (
            result,
            cpu.gpr[3],
            memory.read_u32_be(DATA),
            memory.read_u32_be(DATA + 4),
            cpu.time_base(),
        )
    };
    let expected = run(false);
    assert_eq!(expected.2, Some(74));
    assert_eq!(expected.3, Some(73));
    assert_eq!(run(true), expected);
}

#[test]
fn jit_fp_direct_tlb_moves_and_fcmpu_match_interpreter() {
    use ppc::PpcMemory;
    const CODE: u32 = 0x0010_0000;
    const DATA: u32 = 0x0020_0000;
    const HALT: u32 = 0x0030_0000;

    let d_form = |op: u32, rt: u32, ra: u32, d: i16| -> u32 {
        (op << 26) | (rt << 21) | (ra << 16) | ((d as u16) as u32)
    };
    let x_fp = |rt: u32, ra: u32, rb: u32, xo: u32, rc: u32| -> u32 {
        (63 << 26) | (rt << 21) | (ra << 16) | (rb << 11) | (xo << 1) | rc
    };
    let a_single = |rt: u32, ra: u32, rb: u32, rc_reg: u32, xo: u32, rc: u32| -> u32 {
        (59 << 26) | (rt << 21) | (ra << 16) | (rb << 11) | (rc_reg << 6) | (xo << 1) | rc
    };
    let blr = 0x4e80_0020u32;

    // Exercise:
    // - lfs (48), lfd (50), stfs (52), stfd (54), lfsu (49), stfsu (53)
    // - fmr (72), fneg (40), fabs (264), fnabs (136)
    // - fcmpu (0) on cr3
    // - live GPR r5 + CR0 preserved across fadds/fmadds
    let program: Vec<u32> = vec![
        d_form(14, 5, 0, 123),       // addi r5, 0, 123
        d_form(48, 1, 3, 0),         // lfs f1, 0(r3)
        d_form(48, 2, 3, 4),         // lfs f2, 4(r3)
        a_single(3, 1, 2, 0, 21, 0), // fadds f3, f1, f2 (rc=0; r5 stays cached)
        d_form(52, 3, 4, 0),         // stfs f3, 0(r4)
        x_fp(4, 0, 1, 72, 0),        // fmr f4, f1
        x_fp(5, 0, 1, 40, 0),        // fneg f5, f1
        x_fp(6, 0, 5, 264, 0),       // fabs f6, f5
        x_fp(7, 0, 6, 136, 0),       // fnabs f7, f6
        x_fp(3 << 2, 1, 2, 0, 0),    // fcmpu cr3, f1, f2
        d_form(50, 8, 3, 8),         // lfd f8, 8(r3)
        d_form(54, 8, 4, 8),         // stfd f8, 8(r4)
        d_form(52, 8, 4, 16),        // stfs f8, 16(r4) (double -> single slow path when non-exact)
        d_form(49, 9, 3, 16),        // lfsu f9, 16(r3)
        d_form(53, 9, 4, 20),        // stfsu f9, 20(r4)
        d_form(14, 5, 5, 1),         // addi r5, r5, 1 (uses cached r5!)
        blr,
    ];

    let mut code_bytes = Vec::with_capacity(program.len() * 4);
    for w in &program {
        code_bytes.extend_from_slice(&w.to_be_bytes());
    }

    // Diverse single + double test vectors including normals, ±0.0, subnormals,
    // infinities, qNaN, sNaN, and non-exact doubles requiring rounding in stfs.
    let test_cases: &[(u32, u32, u64, u32)] = &[
        (
            1.5f32.to_bits(),
            (-2.25f32).to_bits(),
            std::f64::consts::PI.to_bits(),
            0x0000_0000,
        ),
        (0x8000_0000, 0x0000_0000, 0x8000_0000_0000_0000, 0x3f80_0000),
        (0x0000_0001, 0x007f_ffff, 0x380f_ffff_e000_0000, 0x7f7f_ffff),
        (0x7f80_0000, 0xff80_0000, 0x47f0_0000_0000_0000, 0x7f80_0001),
        (0x7fc0_1234, 0xff80_0001, 0x3ff0_0000_0000_0001, 0x0080_0000),
    ];

    for policy in [
        ppc::PpcAlignmentPolicy::Trap,
        ppc::PpcAlignmentPolicy::EmulateData,
    ] {
        let mut interp = PpcCpu::new();
        interp.alignment_policy = policy;
        let mut jit = PpcCpu::new();
        jit.alignment_policy = policy;
        jit.enable_jit(PpcJitConfig {
            threshold: 1,
            background: false,
            ..Default::default()
        })
        .unwrap();

        let mut interp_mem = PpcSectionMem::new();
        interp_mem.add_readonly_region(CODE, code_bytes.clone());
        interp_mem.add_region(DATA, vec![0u8; 4096]);
        let mut jit_mem = PpcSectionMem::new();
        jit_mem.add_readonly_region(CODE, code_bytes.clone());
        jit_mem.add_region(DATA, vec![0u8; 4096]);

        // Run every case twice so pass 0 populates direct TLB and pass 1 hits direct TLB.
        for pass in 0..2 {
            for (ci, &(s0, s1, d0, s2)) in test_cases.iter().enumerate() {
                for mem in [&mut interp_mem, &mut jit_mem] {
                    mem.write_u32_be(DATA, s0).unwrap();
                    mem.write_u32_be(DATA + 4, s1).unwrap();
                    mem.write_u64_be(DATA + 8, d0).unwrap();
                    mem.write_u32_be(DATA + 16, s2).unwrap();
                    for off in (0..32u32).step_by(4) {
                        mem.write_u32_be(DATA + 64 + off, 0).unwrap();
                    }
                }
                for cpu in [&mut interp, &mut jit] {
                    cpu.pc = CODE;
                    cpu.lr = HALT;
                    cpu.gpr[3] = DATA;
                    cpu.gpr[4] = DATA + 64;
                    cpu.cr = 0;
                    cpu.fpscr = 0;
                }
                let r_i = interp.run_with_imports(
                    &mut interp_mem,
                    64,
                    HALT,
                    0,
                    0,
                    |_, _, _| unreachable!(),
                );
                let r_j =
                    jit.run_with_imports(&mut jit_mem, 64, HALT, 0, 0, |_, _, _| unreachable!());
                assert_eq!(r_i, r_j, "policy={policy:?} pass={pass} case={ci}");
                assert_eq!(
                    interp.gpr, jit.gpr,
                    "gpr mismatch policy={policy:?} pass={pass} case={ci}"
                );
                assert_eq!(
                    interp.fpr, jit.fpr,
                    "fpr mismatch policy={policy:?} pass={pass} case={ci}"
                );
                assert_eq!(
                    interp.cr, jit.cr,
                    "cr mismatch policy={policy:?} pass={pass} case={ci}"
                );
                assert_eq!(
                    interp.fpscr, jit.fpscr,
                    "fpscr mismatch policy={policy:?} pass={pass} case={ci}"
                );
                for off in (0..32u32).step_by(4) {
                    assert_eq!(
                        interp_mem.read_u32_be(DATA + 64 + off),
                        jit_mem.read_u32_be(DATA + 64 + off),
                        "mem+{off} mismatch policy={policy:?} pass={pass} case={ci}"
                    );
                }
            }
        }
    }

    // Verify MSR[FP] == 0 traps with FloatingPointUnavailable on both lfs and fmr
    // without modifying ra (for lfsu) or fpr.
    let fp_disabled_prog = vec![
        d_form(49, 1, 3, 4), // lfsu f1, 4(r3) on unaligned/unmapped addr: FP unavailable must win!
        x_fp(2, 0, 1, 72, 0),
        blr,
    ];
    let mut fp_code = Vec::new();
    for w in fp_disabled_prog {
        fp_code.extend_from_slice(&w.to_be_bytes());
    }
    let mut mem = PpcSectionMem::new();
    mem.add_readonly_region(CODE, fp_code);
    let mut cpu = PpcCpu::new();
    cpu.enable_jit(PpcJitConfig {
        threshold: 1,
        background: false,
        ..Default::default()
    })
    .unwrap();
    for pass in 0..2 {
        cpu.msr &= !ppc::PPC_MSR_FP_AVAILABLE_MASK;
        cpu.pc = CODE;
        cpu.lr = HALT;
        cpu.gpr[3] = 0xDEAD_BEE1; // unaligned & unmapped
        let res = cpu.run_with_imports(&mut mem, 16, HALT, 0, 0, |_, _, _| unreachable!());
        assert_eq!(
            res,
            PpcRunResult::Exception {
                pc: CODE,
                exception: ppc::PpcException::FloatingPointUnavailable,
                cycles: 0,
            },
            "pass={pass}"
        );
        assert_eq!(cpu.gpr[3], 0xDEAD_BEE1, "ra must not update on fault");
    }
}

#[test]
fn fp_load_store_helpers_check_msr_fp_available() {
    use ppc::{PpcException, PpcMemory};
    const CODE: u32 = 0x1000;
    const DATA: u32 = 0x2000;
    // Cover all four FP load/store helpers (`lfs`, `lfd`, `stfs`, `stfd`) in
    // both plain and update forms, including a misaligned address under Trap
    // policy where `FloatingPointUnavailable` must take precedence over
    // `Alignment`.
    let cases = [
        ("lfs", d_form(48, 1, 5, 0), 0u32),
        ("lfsu", d_form(49, 1, 5, 8), 0u32),
        ("lfd", d_form(50, 1, 5, 0), 0u32),
        ("lfdu", d_form(51, 1, 5, 8), 0u32),
        ("stfs", d_form(52, 1, 5, 0), 0u32),
        ("stfsu", d_form(53, 1, 5, 8), 0u32),
        ("stfd", d_form(54, 1, 5, 0), 0u32),
        ("stfdu", d_form(55, 1, 5, 8), 0u32),
        ("lfs_misaligned", d_form(48, 1, 5, 1), 0u32),
        ("stfd_misaligned", d_form(54, 1, 5, 3), 0u32),
    ];

    for (name, instr, _) in cases {
        let words = [
            instr,
            0x4e80_0020, // blr -> halt_pc = 0
        ];
        let run = |jit| {
            let mut memory = PpcSectionMem::new();
            memory
                .add_readonly_region(CODE, words.into_iter().flat_map(u32::to_be_bytes).collect());
            let mut data = vec![0x5Au8; 64];
            data[0..8].copy_from_slice(&3.5f64.to_bits().to_be_bytes());
            data[8..16].copy_from_slice(&7.25f64.to_bits().to_be_bytes());
            memory.add_region(DATA, data);

            let mut cpu = PpcCpu::new();
            cpu.alignment_policy = PpcAlignmentPolicy::Trap;
            if jit {
                cpu.enable_jit(PpcJitConfig {
                    threshold: 1,
                    hot_threshold: 4,
                    background: false,
                    verify: true,
                    jitdump: false,
                })
                .unwrap();
            }

            // Warm the block twice with MSR[FP] enabled so the JIT compiles
            // and runs it before MSR[FP] is cleared.
            if name.ends_with("misaligned") {
                cpu.alignment_policy = PpcAlignmentPolicy::EmulateData;
            }
            for _ in 0..2 {
                cpu.pc = CODE;
                cpu.lr = 0;
                cpu.gpr[5] = DATA;
                cpu.fpr[1] = 1.25f64.to_bits();
                cpu.set_msr_fp_available(true);
                let _ = cpu.run_with_imports(&mut memory, 16, 0, 0, 0, |_, _, _| unreachable!());
            }
            if jit {
                assert!(cpu.jit_stats().blocks_compiled >= 1, "{name}: not compiled");
            }
            cpu.alignment_policy = PpcAlignmentPolicy::Trap;

            // Now reset observable state, disable MSR[FP], and execute the
            // compiled block.
            let sentinel_fpr = 9.5f64.to_bits();
            memory.write_u64_be(DATA, 0x1122_3344_5566_7788);
            memory.write_u64_be(DATA + 8, 0x8877_6655_4433_2211);
            cpu.pc = CODE;
            cpu.lr = 0;
            cpu.gpr[5] = DATA;
            cpu.fpr[1] = sentinel_fpr;
            cpu.set_msr_fp_available(false);

            let result = cpu.run_with_imports(&mut memory, 16, 0, 0, 0, |_, _, _| unreachable!());
            (
                result,
                cpu.pc,
                cpu.gpr[5],
                cpu.fpr[1],
                memory.read_u64_be(DATA),
                memory.read_u64_be(DATA + 8),
            )
        };

        let expected = run(false);
        assert_eq!(
            expected.0,
            PpcRunResult::Exception {
                pc: CODE,
                exception: PpcException::FloatingPointUnavailable,
                cycles: 0,
            },
            "{name}: interpreter must raise FloatingPointUnavailable"
        );
        assert_eq!(
            expected.1, CODE,
            "{name}: pc must stay at faulting instruction"
        );
        assert_eq!(expected.2, DATA, "{name}: gpr[ra] must not update on fault");
        assert_eq!(
            expected.3,
            9.5f64.to_bits(),
            "{name}: fpr must not change on fault"
        );
        assert_eq!(
            expected.4,
            Some(0x1122_3344_5566_7788),
            "{name}: RAM[0..8] must not change"
        );
        assert_eq!(
            expected.5,
            Some(0x8877_6655_4433_2211),
            "{name}: RAM[8..16] must not change"
        );
        assert_eq!(run(true), expected, "{name}: JIT must match interpreter");
    }
}

#[test]
fn plain_run_uses_cached_blocks_and_jit() {
    const CODE: u32 = 0x1000;
    // Loop: addi r3, r3, 1; bdnz CODE; blr
    let words = [
        d_form(14, 3, 3, 1),
        0x4200_fffc, // bdnz -4 -> CODE
        0x4e80_0020, // blr -> halt_pc = 0
    ];
    let exec = |jit| {
        let mut memory = PpcSectionMem::new();
        memory.add_readonly_region(CODE, words.into_iter().flat_map(u32::to_be_bytes).collect());
        let mut cpu = PpcCpu::new();
        cpu.pc = CODE;
        cpu.lr = 0;
        cpu.ctr = 32;
        if jit {
            cpu.enable_jit(PpcJitConfig {
                threshold: 2,
                hot_threshold: 4,
                background: false,
                verify: true,
                jitdump: false,
            })
            .unwrap();
        }
        let result = cpu.run(&mut memory, 200, 0);
        if jit {
            let stats = cpu.jit_stats();
            assert!(stats.blocks_compiled >= 1, "{stats:?}");
            assert!(stats.block_runs >= 1, "{stats:?}");
        }
        (result, cpu.gpr[3], cpu.time_base())
    };
    let expected = exec(false);
    assert_eq!(expected.1, 32);
    assert_eq!(exec(true), expected);
}

#[test]
fn fp_and_malformed_parity_across_step_blocks_and_jit() {
    const CODE: u32 = 0x1000;
    const BLR: u32 = 0x4e80_0020;

    // 1. Valid FP cases where `step_fast_unobserved_inner` and the old JIT
    // helpers previously diverged from canonical `PpcCpu::step`:
    //   - `fcmpo`/`fcmpu` NaN FPSCR flags (`VXSNAN`, `VXVC`, `VX`, `FX`)
    //   - `fadds`/`fsubs`/`fmuls` under round-toward--inf (`FPSCR[RN] = 3`)
    //   - `fmr` leaving pre-existing `FPSCR[FPRF]` untouched
    let qnan = 0x7ff8_0000_0000_0000u64;
    let snan = 0x7ff0_0000_0000_0001u64;
    let one = 1.0f64.to_bits();
    let third = f64::from(1.0f32 / 3.0f32).to_bits();
    let fcmpo_cr2 = (63 << 26) | (2 << 23) | (1 << 16) | (2 << 11) | (32 << 1);
    let fcmpu_cr2 = (63 << 26) | (2 << 23) | (1 << 16) | (2 << 11);
    let fadds = (59 << 26) | (3 << 21) | (1 << 16) | (2 << 11) | (21 << 1);
    let fsubs = (59 << 26) | (3 << 21) | (1 << 16) | (2 << 11) | (20 << 1);
    let fmuls = (59 << 26) | (3 << 21) | (1 << 16) | (2 << 6) | (25 << 1);
    let fmr = (63 << 26) | (3 << 21) | (1 << 11) | (72 << 1);

    let fp_cases: [(&str, u32, u64, u64, u32); 7] = [
        ("fcmpo qnan", fcmpo_cr2, qnan, one, 0),
        ("fcmpo snan", fcmpo_cr2, snan, one, 0),
        ("fcmpu snan", fcmpu_cr2, snan, one, 0),
        ("fadds rn=-inf", fadds, one, third, 3),
        ("fsubs rn=-inf", fsubs, one, third, 3),
        ("fmuls rn=-inf", fmuls, third, third, 3),
        ("fmr preserves fprf", fmr, one, 0, 0x0001_5000),
    ];

    for (name, word, f1, f2, init_fpscr) in fp_cases {
        let init_cpu = |jit: bool| {
            let mut cpu = PpcCpu::new();
            cpu.pc = CODE;
            cpu.lr = 0;
            cpu.fpr[1] = f1;
            cpu.fpr[2] = f2;
            cpu.fpscr = init_fpscr;
            if jit {
                cpu.enable_jit(PpcJitConfig {
                    threshold: 1,
                    background: false,
                    ..Default::default()
                })
                .unwrap();
            }
            cpu
        };

        let mut mem = PpcSectionMem::new();
        mem.add_readonly_region(
            CODE,
            [word, BLR].into_iter().flat_map(u32::to_be_bytes).collect(),
        );

        let mut step_cpu = init_cpu(false);
        assert_eq!(
            step_cpu.step(&mut mem, word),
            ppc::PpcStepResult::Stepped,
            "{name}"
        );
        assert_eq!(
            step_cpu.step(&mut mem, BLR),
            ppc::PpcStepResult::Stepped,
            "{name}"
        );
        let expected = (
            step_cpu.pc,
            step_cpu.cr,
            step_cpu.fpscr,
            step_cpu.fpr[3],
            step_cpu.time_base(),
        );

        for jit in [false, true] {
            let mut cpu = init_cpu(jit);
            for _ in 0..2 {
                cpu.pc = CODE;
                cpu.lr = 0;
                cpu.fpr[1] = f1;
                cpu.fpr[2] = f2;
                cpu.fpr[3] = 0;
                cpu.cr = 0;
                cpu.fpscr = init_fpscr;
                cpu.set_time_base(0);
                let result = cpu.run_with_imports(&mut mem, 10, 0, 0, 0, |_, _, _| unreachable!());
                assert_eq!(
                    result,
                    PpcRunResult::Halted { pc: 0, cycles: 2 },
                    "{name} jit={jit}"
                );
                assert_eq!(
                    (cpu.pc, cpu.cr, cpu.fpscr, cpu.fpr[3], cpu.time_base()),
                    expected,
                    "{name} jit={jit}"
                );
            }
            if jit {
                assert!(
                    cpu.jit_stats().block_runs > 0,
                    "{name}: expected native block run"
                );
            }
        }
        if name == "fcmpo qnan" {
            // Confirm `VXVC` (bit 12 in PPC MSB=0 -> 1 << 19) is actually set.
            assert_ne!(expected.2 & (1 << 19), 0, "{name}: expected VXVC set");
        }
        if name == "fmr preserves fprf" {
            assert_eq!(expected.2, init_fpscr, "{name}: FPRF must be unchanged");
        }
    }

    // 2. Malformed reserved-bit encodings must raise `IllegalInstruction` in
    // `step`, cached basic blocks, and JIT alike.
    let malformed_cases: [(&str, u32); 5] = [
        (
            "fmr nonzero fra",
            (63 << 26) | (3 << 21) | (1 << 16) | (2 << 11) | (72 << 1),
        ),
        ("fcmpu rc=1", (63 << 26) | (1 << 16) | (2 << 11) | 1),
        (
            "fcmpo reserved rt",
            (63 << 26) | (1 << 21) | (1 << 16) | (2 << 11) | (32 << 1),
        ),
        (
            "cmp reserved bit",
            (31 << 26) | (2 << 21) | (3 << 16) | (4 << 11),
        ),
        (
            "cntlzw nonzero rb",
            (31 << 26) | (3 << 21) | (4 << 16) | (1 << 11) | (26 << 1),
        ),
    ];
    for (name, word) in malformed_cases {
        let mut mem = PpcSectionMem::new();
        mem.add_readonly_region(CODE, word.to_be_bytes().to_vec());

        let mut step_cpu = PpcCpu::new();
        step_cpu.pc = CODE;
        let expected_exception = match step_cpu.step(&mut mem, word) {
            ppc::PpcStepResult::Exception(exc) => exc,
            other => panic!("{name}: expected exception from step(), got {other:?}"),
        };

        for jit in [false, true] {
            let mut cpu = PpcCpu::new();
            if jit {
                cpu.enable_jit(PpcJitConfig {
                    threshold: 1,
                    background: false,
                    ..Default::default()
                })
                .unwrap();
            }
            for _ in 0..2 {
                cpu.pc = CODE;
                let result = cpu.run_with_imports(&mut mem, 10, 0, 0, 0, |_, _, _| unreachable!());
                assert_eq!(
                    result,
                    PpcRunResult::Exception {
                        pc: CODE,
                        exception: expected_exception,
                        cycles: 0,
                    },
                    "{name} jit={jit}"
                );
            }
        }
    }
}

#[test]
fn retired_jit_modules_remain_executable_after_module_rotation() {
    // Compile 150 distinct blocks (exceeding FUNCTIONS_PER_MODULE = 64 twice)
    // and then re-execute blocks from the earliest retired module alongside the
    // newest active module to verify retired JITModule executable pages remain
    // valid for the lifetime of the engine.
    const BLOCK_COUNT: u32 = 150;
    const CODE: u32 = 0x0010_0000;
    const HALT: u32 = 0x0020_0000;

    let mut code = Vec::with_capacity(BLOCK_COUNT as usize * 8);
    for i in 0..BLOCK_COUNT {
        // addi r3, r3, (i + 1); blr
        let addi = (14u32 << 26) | (3 << 21) | (3 << 16) | ((i + 1) & 0xffff);
        let blr = 0x4e80_0020u32;
        code.extend_from_slice(&addi.to_be_bytes());
        code.extend_from_slice(&blr.to_be_bytes());
    }

    let mut mem = PpcSectionMem::new();
    mem.add_readonly_region(CODE, code);

    let mut cpu = PpcCpu::new();
    cpu.enable_jit(PpcJitConfig {
        threshold: 0,
        jitdump: false,
        background: false,
        ..Default::default()
    })
    .unwrap();

    // Pass 0: compile and execute all 150 blocks across multiple rotated modules.
    // Pass 1: re-execute all 150 blocks (including blocks 0..128 in retired modules).
    for pass in 0..2 {
        for i in 0..BLOCK_COUNT {
            cpu.gpr[3] = 1000;
            cpu.lr = HALT;
            cpu.pc = CODE + i * 8;
            let result = cpu.run_with_imports(&mut mem, 16, HALT, 0, 0, |_, _, _| unreachable!());
            assert_eq!(
                result,
                PpcRunResult::Halted {
                    pc: HALT,
                    cycles: 2
                },
                "pass={pass} block={i}"
            );
            assert_eq!(cpu.gpr[3], 1000 + i + 1, "pass={pass} block={i}");
        }
    }
    let stats = cpu.jit_stats();
    assert_eq!(stats.blocks_compiled, u64::from(BLOCK_COUNT));
    assert_eq!(stats.block_runs, 2 * u64::from(BLOCK_COUNT));
}

fn a_form(op: u32, frt: u32, fra: u32, frb: u32, frc: u32, xo: u32, rc: u32) -> u32 {
    (op << 26) | (frt << 21) | (fra << 16) | (frb << 11) | (frc << 6) | (xo << 1) | rc
}

#[test]
fn extended_integer_cr_string_and_double_fp_instructions_match_interpreter() {
    // 1. Carry/extended arithmetic (`subfc`, `subfe`, `addze`, `addme`, `subfze`,
    //    `subfme`), high-word multiplies (`mulhw`, `mulhwu`), and `divwu`.
    let int_words = [
        x_form(31, 3, 4, 8, 8, 0),    // subfc r3, r4, r8
        x_form(31, 3, 4, 8, 8, 1),    // subfc. r3, r4, r8
        x_form(31, 9, 4, 8, 136, 0),  // subfe r9, r4, r8
        x_form(31, 9, 4, 8, 136, 1),  // subfe. r9, r4, r8
        x_form(31, 10, 4, 0, 202, 0), // addze r10, r4
        x_form(31, 10, 4, 0, 202, 1), // addze. r10, r4
        x_form(31, 11, 4, 0, 234, 0), // addme r11, r4
        x_form(31, 11, 4, 0, 234, 1), // addme. r11, r4
        x_form(31, 12, 4, 0, 200, 0), // subfze r12, r4
        x_form(31, 12, 4, 0, 200, 1), // subfze. r12, r4
        x_form(31, 13, 4, 0, 232, 0), // subfme r13, r4
        x_form(31, 13, 4, 0, 232, 1), // subfme. r13, r4
        x_form(31, 14, 4, 8, 75, 0),  // mulhw r14, r4, r8
        x_form(31, 14, 4, 8, 75, 1),  // mulhw. r14, r4, r8
        x_form(31, 15, 4, 8, 11, 0),  // mulhwu r15, r4, r8
        x_form(31, 15, 4, 8, 11, 1),  // mulhwu. r15, r4, r8
        x_form(31, 16, 4, 8, 459, 0), // divwu r16, r4, r8
        x_form(31, 16, 4, 8, 459, 1), // divwu. r16, r4, r8
    ];
    for seed in 1..=80 {
        for &w in &int_words {
            let expected = run(&[w], seed, PpcAlignmentPolicy::Trap, 100, false, None);
            let actual = run(&[w], seed, PpcAlignmentPolicy::Trap, 100, true, None);
            assert_eq!(expected, actual, "int seed={seed} word={w:#010x}");
        }
    }
    // Exhaustive edge values for carry/divide/mulhw boundaries — run each
    // instruction individually so `ca` reaches carry-in instructions unmodified.
    let edges: [u32; 6] = [0, 1, 2, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff];
    let mut mem = PpcSectionMem::new();
    let mut code = Vec::with_capacity(int_words.len() * 8);
    for &w in &int_words {
        code.extend_from_slice(&w.to_be_bytes());
        code.extend_from_slice(&0x4e80_0020u32.to_be_bytes());
    }
    mem.add_readonly_region(CODE, code);
    let mut interp = PpcCpu::new();
    let mut jit = PpcCpu::new();
    jit.enable_jit(PpcJitConfig {
        threshold: 0,
        verify: true,
        background: false,
        ..Default::default()
    })
    .unwrap();
    for (idx, &w) in int_words.iter().enumerate() {
        let pc = CODE + (idx as u32) * 8;
        for &va in &edges {
            for &vb in &edges {
                for ca in [0u32, 1u32 << 29] {
                    for cpu in [&mut interp, &mut jit] {
                        cpu.pc = pc;
                        cpu.lr = 0;
                        cpu.cr = 0;
                        cpu.gpr[4] = va;
                        cpu.gpr[8] = vb;
                        cpu.xer = ca;
                        let r =
                            cpu.run_with_imports(&mut mem, 20, 0, 0, 0, |_, _, _| unreachable!());
                        assert_eq!(r, PpcRunResult::Halted { pc: 0, cycles: 2 });
                    }
                    assert_eq!(
                        (interp.gpr, interp.cr, interp.xer),
                        (jit.gpr, jit.cr, jit.xer),
                        "edge word={w:#010x} va={va:#x} vb={vb:#x} ca={ca:#x}"
                    );
                }
            }
        }
    }

    // 2. Condition Register ops: `mfcr`, `mtcrf`, `mcrf`, and all 8 CR logical ops.
    let cr_words = [
        x_form(31, 3, 0, 0, 19, 0),                         // mfcr r3
        (31 << 26) | (4 << 21) | (144 << 1),                // mtcrf 0x00, r4
        (31 << 26) | (4 << 21) | (0xff << 12) | (144 << 1), // mtcrf 0xff, r4
        (31 << 26) | (4 << 21) | (0x5a << 12) | (144 << 1), // mtcrf 0x5a, r4
        (19 << 26) | (7 << 18),                             // mcrf cr0, cr7
        (19 << 26) | (7 << 23),                             // mcrf cr7, cr0
        (19 << 26) | (3 << 23) | (5 << 18),                 // mcrf cr3, cr5
        x_form(19, 0, 1, 31, 257, 0),                       // crand
        x_form(19, 31, 0, 15, 449, 0),                      // cror
        x_form(19, 12, 3, 29, 193, 0),                      // crxor
        x_form(19, 5, 5, 31, 225, 0),                       // crnand
        x_form(19, 30, 0, 31, 33, 0),                       // crnor
        x_form(19, 7, 14, 21, 289, 0),                      // creqv
        x_form(19, 18, 2, 19, 129, 0),                      // crandc
        x_form(19, 25, 31, 0, 417, 0),                      // crorc
    ];
    for seed in 1..=60 {
        let expected = run(&cr_words, seed, PpcAlignmentPolicy::Trap, 200, false, None);
        let actual = run(&cr_words, seed, PpcAlignmentPolicy::Trap, 200, true, None);
        assert_eq!(expected, actual, "cr seed={seed}");
    }

    // 3. `lswi` and `stswi`: direct-TLB fast path (including unaligned under Trap),
    //    register wraparound past r31->r0, `ra` overlap, page-crossing, and partial faults.
    for nb in [0u32, 1, 2, 3, 4, 5, 6, 7, 11, 16, 29, 31] {
        for policy in [PpcAlignmentPolicy::Trap, PpcAlignmentPolicy::EmulateData] {
            // Prime direct-TLB on DATA page via a warm loop (3 iterations):
            // iteration 0 fills TLB via slow path, iterations 1..2 execute direct-TLB fast path.
            let prog = [
                // lswi r29, r5, nb (wraps r29->r30->r31->r0.. for nb >= 13)
                x_form(31, 29, 5, nb, 597, 0),
                // stswi r29, r6, nb
                x_form(31, 29, 6, nb, 725, 0),
                // bdnz -8 (loop 3 times)
                (16 << 26) | (16 << 21) | (0xfff8 & 0xffff),
            ];
            for seed in 1..=8 {
                let expected = run(&prog, seed, policy, 200, false, Some(3));
                let actual = run(&prog, seed, policy, 200, true, Some(3));
                assert_eq!(
                    expected, actual,
                    "lswi/stswi nb={nb} policy={policy:?} seed={seed}"
                );
            }
        }
    }
    // Page-crossing, `ra` overlap (warm direct-TLB fast path), `ra == 0`,
    // and partial fault at end of DATA region.
    for &(start_ea, rt, ra, nb, warm_tlb) in &[
        (DATA + 4096 - 3, 10u32, 5u32, 11u32, false), // page crossing
        (DATA + 17, 5u32, 5u32, 12u32, true), // rt == ra overlap on warm direct-TLB fast path
        (0u32, 10u32, 0u32, 8u32, false),     // ra == 0 (EA = 0, unmapped fault)
        (DATA + DATA_LEN as u32 - 5, 10u32, 5u32, 16u32, false), // partial fault mid-lswi/stswi
    ] {
        for xo in [597u32, 725u32] {
            let word = x_form(31, rt, ra, nb, xo, 0);
            let mut words = Vec::new();
            if warm_tlb {
                // Prime direct-read and direct-write TLB entries for DATA page first.
                words.push(d_form(32, 3, 6, 0)); // lwz r3, 0(r6)
                words.push(d_form(36, 3, 6, 0)); // stw r3, 0(r6)
            }
            words.push(word);
            words.push(0x4e80_0020u32);
            let mut code: Vec<u8> = words.iter().flat_map(|w| w.to_be_bytes()).collect();
            code.extend_from_slice(&0x6000_0000u32.to_be_bytes());
            let mut mem_i = PpcSectionMem::new();
            let mut mem_j = PpcSectionMem::new();
            for m in [&mut mem_i, &mut mem_j] {
                m.add_readonly_region(CODE, code.clone());
                m.add_region(DATA, (0..DATA_LEN).map(|i| (i * 13 + 5) as u8).collect());
            }
            let mut interp = PpcCpu::new();
            let mut jit = PpcCpu::new();
            jit.enable_jit(PpcJitConfig {
                threshold: 0,
                verify: true,
                background: false,
                ..Default::default()
            })
            .unwrap();
            for cpu in [&mut interp, &mut jit] {
                cpu.pc = CODE;
                cpu.gpr[5] = start_ea;
                cpu.gpr[6] = DATA;
                for r in 10..20 {
                    cpu.gpr[r] = 0x1122_3344u32.wrapping_add(r as u32);
                }
            }
            let ri = interp.run_with_imports(&mut mem_i, 50, 0, 0, 0, |_, _, _| unreachable!());
            let rj = jit.run_with_imports(&mut mem_j, 50, 0, 0, 0, |_, _, _| unreachable!());
            let mut di = vec![0u8; DATA_LEN];
            let mut dj = vec![0u8; DATA_LEN];
            mem_i.read_bytes_into(DATA, &mut di).unwrap();
            mem_j.read_bytes_into(DATA, &mut dj).unwrap();
            assert_eq!(
                (ri, interp.gpr, interp.pc, di),
                (rj, jit.gpr, jit.pc, dj),
                "string edge ea={start_ea:#x} rt={rt} ra={ra} nb={nb} xo={xo}"
            );
        }
    }

    // 4. `stfiwx`: direct-TLB aligned store, alignment trap, EmulateData, and MSR[FP]=0.
    let stfiwx_loop = [
        x_form(31, 3, 5, 7, 983, 0),                 // stfiwx f3, r5, r7
        (16 << 26) | (16 << 21) | (0xfffc & 0xffff), // bdnz -4
    ];
    for policy in [PpcAlignmentPolicy::Trap, PpcAlignmentPolicy::EmulateData] {
        for fp_avail in [true, false] {
            for seed in 1..=12 {
                let expected = run_fp(&stfiwx_loop, seed, policy, 100, false, Some(3), 0, fp_avail);
                let actual = run_fp(&stfiwx_loop, seed, policy, 100, true, Some(3), 0, fp_avail);
                assert_eq!(
                    expected, actual,
                    "stfiwx policy={policy:?} fp={fp_avail} seed={seed}"
                );
            }
        }
    }

    // 5. Double-precision arithmetic (`fadd`, `fsub`, `fmul`, `fmadd`, `fmsub`,
    //    `fnmadd`, `fnmsub`) and `frsp` across all rounding modes, `Rc`, and MSR[FP]=0.
    let fp_words = [
        a_form(63, 3, 2, 4, 0, 21, 0), // fadd
        a_form(63, 3, 2, 4, 0, 21, 1), // fadd.
        a_form(63, 3, 2, 4, 0, 20, 0), // fsub
        a_form(63, 3, 2, 4, 0, 20, 1), // fsub.
        a_form(63, 3, 2, 0, 4, 25, 0), // fmul
        a_form(63, 3, 2, 0, 4, 25, 1), // fmul.
        a_form(63, 3, 2, 4, 5, 29, 0), // fmadd
        a_form(63, 3, 2, 4, 5, 29, 1), // fmadd.
        a_form(63, 3, 2, 4, 5, 28, 0), // fmsub
        a_form(63, 3, 2, 4, 5, 28, 1), // fmsub.
        a_form(63, 3, 2, 4, 5, 31, 0), // fnmadd
        a_form(63, 3, 2, 4, 5, 31, 1), // fnmadd.
        a_form(63, 3, 2, 4, 5, 30, 0), // fnmsub
        a_form(63, 3, 2, 4, 5, 30, 1), // fnmsub.
        x_form(63, 3, 0, 4, 12, 0),    // frsp
        x_form(63, 3, 0, 4, 12, 1),    // frsp.
    ];
    for &w in &fp_words {
        for fpscr in [0u32, 1, 2, 3] {
            for seed in 1..=20 {
                let expected = run_fp(
                    &[w],
                    seed,
                    PpcAlignmentPolicy::Trap,
                    100,
                    false,
                    None,
                    fpscr,
                    true,
                );
                let actual = run_fp(
                    &[w],
                    seed,
                    PpcAlignmentPolicy::Trap,
                    100,
                    true,
                    None,
                    fpscr,
                    true,
                );
                assert_eq!(
                    expected, actual,
                    "fp word={w:#010x} fpscr={fpscr} seed={seed}"
                );
            }
        }
        let expected = run_fp(
            &[w],
            1,
            PpcAlignmentPolicy::Trap,
            100,
            false,
            None,
            0,
            false,
        );
        let actual = run_fp(&[w], 1, PpcAlignmentPolicy::Trap, 100, true, None, 0, false);
        assert_eq!(expected, actual, "fp unavailable word={w:#010x}");
    }
}

#[test]
fn inline_fp_deferred_fpscr_side_exits_and_faults_match_interpreter() {
    // Multi-instruction chains exercising:
    //  1) Coalesced sticky XX/FX across inexact-then-exact ops + preserved FPRF across fctiw/fctiwz
    //  2) Mid-block FP side-exit (overflow / NaN / non-RN0 / out-of-range fctiw) flushing deferred FPSCR
    //  3) Mid-block memory fault (unmapped store / alignment trap) flushing deferred FPSCR
    //  4) Exact-single provenance through fmr/fneg/fabs/fnabs/stfs and fsubs int32->f32 Sterbenz idiom
    //  5) fcmpu/fcmpo NaN side-exit advancing pc by 4 and matching CR/FPSCR/time_base
    let programs: [&[u32]; 7] = [
        // Chain: inexact fdivs -> exact fadds -> fctiw -> stfs -> fmadds -> fmr -> fneg -> stfs
        &[
            a_form(59, 4, 1, 2, 0, 18, 0), // fdivs f4, f1, f2 (inexact)
            a_form(59, 5, 4, 3, 0, 21, 0), // fadds f5, f4, f3
            x_form(63, 6, 0, 5, 14, 0),    // fctiw f6, f5 (preserves FPRF from f5)
            d_form(52, 5, 5, 0),           // stfs f5, 0(r5) (proven single)
            a_form(59, 7, 4, 5, 3, 29, 0), // fmadds f7, f4, f3, f5
            x_form(63, 8, 0, 7, 72, 0),    // fmr f8, f7
            x_form(63, 9, 0, 8, 40, 0),    // fneg f9, f8
            d_form(52, 9, 5, 4),           // stfs f9, 4(r5)
        ],
        // Inexact op followed by a mid-block side-exit (overflow or NaN in fadds/fmadds) then tail op
        &[
            a_form(59, 4, 1, 2, 0, 18, 0), // fdivs f4, f1, f2 (sets deferred XX/FX)
            a_form(59, 5, 10, 11, 0, 21, 0), // fadds f5, f10, f11 (side-exits on Inf/NaN/overflow)
            a_form(59, 6, 4, 3, 0, 20, 0), // fsubs f6, f4, f3
        ],
        // Inexact op followed by a faulting store (unmapped address in r8)
        &[
            a_form(59, 4, 1, 2, 0, 18, 0), // fdivs f4, f1, f2 (sets deferred XX/FX/FPRF)
            a_form(59, 5, 4, 0, 3, 25, 0), // fmuls f5, f4, f3
            d_form(36, 3, 8, 0),           // stw r3, 0(r8) -> MemoryFault
            a_form(59, 6, 5, 3, 0, 21, 0), // fadds f6, f5, f3 (must not run)
        ],
        // Deferred inexact followed by fcmpu & fcmpo (including NaN side-exit) and conditional branch
        &[
            a_form(59, 4, 1, 2, 0, 18, 0),     // fdivs f4, f1, f2
            x_form(63, 1 << 2, 4, 10, 0, 0),   // fcmpu cr1, f4, f10
            x_form(63, 2 << 2, 10, 11, 32, 0), // fcmpo cr2, f10, f11
            a_form(59, 5, 4, 3, 0, 21, 0),     // fadds f5, f4, f3
        ],
        // Sterbenz fsubs (int32 -> f32 idiom) + frsp + double fadd/fsub + fctiwz
        &[
            a_form(59, 4, 12, 13, 0, 20, 0), // fsubs f4, f12, f13 (int32->f32 double pair)
            x_form(63, 5, 0, 12, 12, 0),     // frsp f5, f12
            a_form(63, 6, 12, 13, 0, 21, 0), // fadd f6, f12, f13
            a_form(63, 7, 6, 13, 0, 20, 0),  // fsub f7, f6, f13
            x_form(63, 8, 0, 4, 15, 0),      // fctiwz f8, f4
        ],
        // Single FMA variants (fmadds, fmsubs, fnmadds, fnmsubs) with zero/sign/midpoint combinations
        &[
            a_form(59, 4, 1, 3, 2, 29, 0),   // fmadds f4, f1, f2, f3
            a_form(59, 5, 1, 3, 2, 28, 0),   // fmsubs f5, f1, f2, f3
            a_form(59, 6, 4, 14, 15, 31, 0), // fnmadds f6, f4, f15, f14
            a_form(59, 7, 5, 14, 15, 30, 0), // fnmsubs f7, f5, f15, f14
            d_form(52, 7, 5, 8),             // stfs f7, 8(r5)
        ],
        // Deferred inexact op followed by faulting stfs (unmapped address in r8)
        &[
            a_form(59, 4, 1, 2, 0, 18, 0), // fdivs f4, f1, f2 (sets deferred XX/FX/FPRF)
            d_form(52, 4, 8, 0),           // stfs f4, 0(r8) -> MemoryFault via fp_access slow path
            a_form(59, 6, 4, 3, 0, 21, 0), // fadds f6, f4, f3 (must not run)
        ],
    ];

    let special_fprs: [[u64; 16]; 5] = [
        // Normal singles + Inf/NaN in f10/f11 + int32->f32 pair in f12/f13 + ±0.0 in f14/f15
        [
            0,
            f64::from(1.0f32).to_bits(),
            f64::from(3.0f32).to_bits(),
            f64::from(2.0f32).to_bits(),
            0,
            0,
            0,
            0,
            0,
            0,
            f64::from(f32::MAX).to_bits(),
            f64::from(f32::MAX).to_bits(),
            0x4330_0000_8000_1234,
            0x4330_0000_8000_0000,
            0.0f64.to_bits(),
            (-0.0f64).to_bits(),
        ],
        // qNaN + sNaN in f10/f11 + exact cancellation + -0.0
        [
            0,
            f64::from(-7.0f32).to_bits(),
            f64::from(11.0f32).to_bits(),
            f64::from(0.5f32).to_bits(),
            0,
            0,
            0,
            0,
            0,
            0,
            0x7ff8_0000_0000_0001, // qNaN
            0x7ff0_0000_0000_0001, // sNaN
            (-2_147_483_648.5f64).to_bits(),
            (2_147_483_647.5f64).to_bits(),
            (-0.0f64).to_bits(),
            (-0.0f64).to_bits(),
        ],
        // Large exponent gap (single + tiny single) + subnormal single
        [
            0,
            f64::from(1.0f32).to_bits(),
            f64::from(7.0f32).to_bits(),
            f64::from(1.0e-20f32).to_bits(),
            0,
            0,
            0,
            0,
            0,
            0,
            f64::from(f32::from_bits(1)).to_bits(), // smallest f32 subnormal
            f64::from(1.0f32).to_bits(),
            0x4330_0000_7fff_ffff,
            0x4330_0000_8000_0000,
            f64::from(1.5f32).to_bits(),
            f64::from(-1.5f32).to_bits(),
        ],
        // Exact powers of two (exact ops followed by exact ops)
        [
            0,
            f64::from(4.0f32).to_bits(),
            f64::from(2.0f32).to_bits(),
            f64::from(-2.0f32).to_bits(),
            0,
            0,
            0,
            0,
            0,
            0,
            f64::from(-4.0f32).to_bits(),
            f64::from(0.0f32).to_bits(),
            (-0.0f64).to_bits(),
            0.0f64.to_bits(),
            f64::from(2.0f32).to_bits(),
            f64::from(0.0f32).to_bits(),
        ],
        // FMA double-rounding boundary: f1*f2 + f3 = (2^-24 - 2^-54) + (1 + 2^-23)
        // fma_f64 rounds to exact f32 midpoint (low28 == 0), exercising fma_safe == false side-exit.
        [
            0,
            f64::from((1.0f32 + 2.0f32.powi(-15)) * 2.0f32.powi(-12)).to_bits(),
            f64::from((1.0f32 - 2.0f32.powi(-15)) * 2.0f32.powi(-12)).to_bits(),
            f64::from(1.0f32 + 2.0f32.powi(-23)).to_bits(),
            0,
            0,
            0,
            0,
            0,
            0,
            f64::from(1.0f32).to_bits(),
            f64::from(3.0f32).to_bits(),
            f64::from(2.0f32).to_bits(),
            f64::from(1.0f32).to_bits(),
            f64::from(1.0f32).to_bits(),
            f64::from(-1.0f32).to_bits(),
        ],
    ];

    for (prog_idx, words) in programs.iter().enumerate() {
        for (case_idx, fprs) in special_fprs.iter().enumerate() {
            for fpscr in [
                0u32,
                1,
                2,
                3,
                1 << 3,               // XE
                1 << 25,              // XX
                (1 << 24) | (1 << 7), // VXSNAN | VE (VX initially 0 -> must set VX & FEX)
                (1 << 29) | (1 << 7), // VX | VE (no VX_* bits -> must clear VX & FEX)
            ] {
                let run_one = |jit: bool| -> Outcome {
                    let mut code: Vec<u8> = words.iter().flat_map(|w| w.to_be_bytes()).collect();
                    code.extend_from_slice(&0x4e80_0020u32.to_be_bytes()); // blr
                    let mut memory = PpcSectionMem::new();
                    memory.add_readonly_region(CODE, code);
                    memory.add_region(DATA, vec![0u8; DATA_LEN as usize]);
                    let mut cpu = PpcCpu::new();
                    cpu.fpscr = fpscr;
                    cpu.set_msr_fp_available(true);
                    cpu.pc = CODE;
                    cpu.lr = 0;
                    cpu.gpr[5] = DATA + 16;
                    cpu.gpr[8] = 0xdead_0000; // unmapped for MemoryFault test
                    for (r, &bits) in fprs.iter().enumerate() {
                        cpu.fpr[r] = bits;
                    }
                    if jit {
                        cpu.enable_jit(PpcJitConfig {
                            threshold: 0,
                            verify: true,
                            jitdump: false,
                            background: false,
                            hot_threshold: 0,
                        })
                        .expect("enable_jit");
                    }
                    let result =
                        cpu.run_with_imports(&mut memory, 200, 0, 0, 0, |_, _, _| unreachable!());
                    if jit {
                        assert!(
                            cpu.jit_stats().block_runs > 0,
                            "expected JIT to run native block for prog={prog_idx} case={case_idx}"
                        );
                    }
                    let mut mem_slice = vec![0u8; 32];
                    memory.read_bytes_into(DATA + 16, &mut mem_slice).unwrap();
                    Outcome {
                        result,
                        pc: cpu.pc,
                        gpr: cpu.gpr,
                        fpr: cpu.fpr,
                        cr: cpu.cr,
                        xer: cpu.xer,
                        lr: cpu.lr,
                        ctr: cpu.ctr,
                        fpscr: cpu.fpscr,
                        time_base: cpu.time_base(),
                        data: mem_slice,
                    }
                };
                let expected = run_one(false);
                let actual = run_one(true);
                assert_eq!(
                    expected, actual,
                    "prog={prog_idx} case={case_idx} fpscr={fpscr:#010x}"
                );
            }
        }
    }
}
