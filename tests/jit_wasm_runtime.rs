#![cfg(feature = "jit-wasm")]

use std::collections::HashMap;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

use ppc::jit_wasm::{
    WasmCpuState, WasmInstallOutcome, WasmJitConfig, WasmJitManager, WasmRegionHandle,
    compile_region,
};
use ppc::{PpcAlignmentPolicy, PpcCpu, PpcMemory, PpcRunResult, PpcSectionMem};

fn to_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0xf) as usize] as char);
    }
    out
}

fn from_hex(hex: &str) -> Vec<u8> {
    let bytes = hex.as_bytes();
    assert_eq!(bytes.len() % 2, 0);
    let nibble = |c: u8| match c {
        b'0'..=b'9' => c - b'0',
        b'a'..=b'f' => c - b'a' + 10,
        b'A'..=b'F' => c - b'A' + 10,
        _ => panic!("invalid hex char: {}", c as char),
    };
    (0..bytes.len())
        .step_by(2)
        .map(|i| (nibble(bytes[i]) << 4) | nibble(bytes[i + 1]))
        .collect()
}

fn run_node(mode: &str, json_payload: &str) -> HashMap<String, String> {
    let script = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/jit_wasm_runtime.mjs");
    let mut child = Command::new("node")
        .arg(script)
        .arg(mode)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("Node.js is required to execute generated WebAssembly in jit-wasm tests");
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(json_payload.as_bytes())
        .unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "node {mode} failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    let mut map = HashMap::new();
    for line in stdout.lines() {
        if let Some((k, v)) = line.split_once('=') {
            map.insert(k.to_string(), v.to_string());
        }
    }
    map
}

// Minimal self-contained SHA-256 (FIPS 180-4) to compare per-frame replay
// hashes directly against Node.js `node:crypto`.
fn sha256_hex(chunks: &[&[u8]]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut data = Vec::new();
    for chunk in chunks {
        data.extend_from_slice(chunk);
    }
    let bit_len = (data.len() as u64) * 8;
    data.push(0x80);
    while (data.len() % 64) != 56 {
        data.push(0);
    }
    data.extend_from_slice(&bit_len.to_be_bytes());
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    for block in data.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(block[i * 4..i * 4 + 4].try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (slot, delta) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(delta);
        }
    }
    let digest: Vec<u8> = h.iter().flat_map(|w| w.to_be_bytes()).collect();
    to_hex(&digest)
}

fn assert_state_eq(actual: &WasmCpuState, expected: &PpcCpu, label: &str) {
    let expected_state = WasmCpuState::from_cpu(expected);
    for r in 0..32 {
        assert_eq!(actual.gpr(r), expected.gpr[r], "{label}: GPR[{r}] mismatch");
    }
    assert_eq!(actual.pc(), expected.pc, "{label}: PC mismatch");
    assert_eq!(actual.lr(), expected.lr, "{label}: LR mismatch");
    assert_eq!(actual.ctr(), expected.ctr, "{label}: CTR mismatch");
    assert_eq!(actual.cr(), expected.cr, "{label}: CR mismatch");
    assert_eq!(actual.xer(), expected.xer, "{label}: XER mismatch");
    assert_eq!(
        actual.time_base(),
        expected.time_base(),
        "{label}: time_base mismatch"
    );
    assert_eq!(
        actual.as_bytes(),
        expected_state.as_bytes(),
        "{label}: full WasmCpuState mismatch"
    );
}

#[test]
fn wasm_regions_match_interpreter_across_isa_and_memory_modes() {
    // Multi-block loop exercising arithmetic, carries, multiplies, divides
    // (including divide-by-zero & INT32_MIN/-1), shifts, rotates (rlwinm/rlwimi/rlwnm),
    // sraw/srawi negative carry, sign extensions, cntlzw, CR ops, direct-TLB
    // loads/stores (byte/half/signed-half/word, indexed, update), and step fallback!
    // Helpers for encoding PPC X/XO/M/D-form test instructions cleanly.
    let x_form = |rs_or_rt: u32, ra: u32, rb: u32, xo: u32, rc: u32| -> u32 {
        (31 << 26) | (rs_or_rt << 21) | (ra << 16) | (rb << 11) | (xo << 1) | rc
    };

    let block0: Vec<u32> = vec![
        0x84a3_0004,               // lwzu r5, 4(r3)
        x_form(6, 5, 6, 235, 0),   // mullw r6, r5, r6
        x_form(7, 5, 6, 75, 0),    // mulhw r7, r5, r6
        x_form(8, 5, 6, 11, 0),    // mulhwu r8, r5, r6
        0x54c9_183e,               // rlwinm r9, r6, 3, 0, 31
        0x50e9_2216,               // rlwimi r9, r7, 4, 8, 11
        0x5d0a_4a3e,               // rlwnm r10, r8, r9, 8, 31
        x_form(5, 11, 9, 24, 0),   // slw r11, r5, r9
        x_form(5, 12, 9, 536, 0),  // srw r12, r5, r9
        x_form(5, 0, 0, 26, 0),    // cntlzw r0, r5
        x_form(5, 0, 0, 954, 0),   // extsb r0, r5
        x_form(5, 0, 0, 922, 0),   // extsh r0, r5
        x_form(14, 5, 7, 491, 0),  // divw r14, r5, r7 (tests /0 and normal div)
        x_form(15, 5, 7, 459, 0),  // divwu r15, r5, r7
        x_form(8, 5, 15, 10, 0),   // addc r8, r5, r15
        x_form(9, 8, 14, 138, 0),  // adde r9, r8, r14
        x_form(10, 9, 0, 202, 0),  // addze r10, r9
        x_form(11, 10, 0, 234, 0), // addme r11, r10
        x_form(12, 5, 11, 8, 0),   // subfc r12, r5, r11
        x_form(13, 5, 12, 136, 0), // subfe r13, r5, r12
        x_form(6, 6, 7, 824, 0),   // srawi r6, r6, 7
        x_form(7, 7, 12, 792, 0),  // sraw r7, r7, r12
        0x94c4_0004,               // stwu r6, 4(r4)
    ];
    let block1: Vec<u32> = vec![
        0x8803_0000, // lbz r0, 0(r3)
        0xa823_0002, // lha r1, 2(r3)
        0xa043_0000, // lhz r2, 0(r3)
        0x7c00_0a14, // add r0, r0, r1
        0x7c00_1214, // add r0, r0, r2
        0x9804_0000, // stb r0, 0(r4)
        0xb004_0002, // sth r0, 2(r4)
        0x7c06_3800, // cmp cr0, r6, r7
        0x7c86_3840, // cmpl cr1, r6, r7
        0x4ca1_2a02, // crand 5, 1, 5
        0x4cc2_3382, // cror 6, 2, 6
        0x4ce3_3982, // crxor 7, 3, 7
        0x7e00_0026, // mfcr r16
        0x7e0f_f120, // mtcrf 0xff, r16
        0x3a31_0001, // addi r17, r17, 1
        // Step fallback (fadd f1, f1, f2) followed by inline addi + bdnz!
        0xfc21_102a, // fadd f1, f1, f2
        0x3a52_0003, // addi r18, r18, 3
        0x4200_ff60, // bdnz 0x1000 (pc=0x109c, disp=-0x9c => 0x1000)
    ];
    let b0_pc = 0x1000u32;
    let b1_pc = b0_pc + (block0.len() as u32) * 4;
    let halt_pc = b1_pc + (block1.len() as u32) * 4;
    // Patch bdnz displacement cleanly so it targets b0_pc exactly.
    let mut block1 = block1;
    let bdnz_pc = halt_pc - 4;
    let disp = b0_pc.wrapping_sub(bdnz_pc) & 0xfffc;
    *block1.last_mut().unwrap() = (16u32 << 26) | (16 << 21) | disp;

    let spec = vec![
        (b0_pc, block0.clone(), vec![1]),
        (b1_pc, block1.clone(), vec![0]),
    ];
    let wasm_bytes = compile_region(&spec, false).expect("compile multi-block region");
    wasmparser::Validator::new()
        .validate_all(&wasm_bytes)
        .expect("wasmparser validate");

    // Prepare 8 KiB guest RAM (2 pages) starting at 0x10000:
    //   0x10000..0x11000: source words (including negatives, 0, i32::MIN)
    //   0x11000..0x12000: destination buffer
    let guest_base = 0x10000u32;
    let mut guest_init = vec![0u8; 8192];
    let sample_words: [u32; 8] = [
        0x8000_0000,
        0xffff_ffff,
        0x0000_0000,
        0x1234_5678,
        0xdead_beef,
        0x7fff_ffff,
        0x8000_0001,
        0x0102_80ff,
    ];
    for i in 0..64usize {
        let w = sample_words[i % sample_words.len()].wrapping_add(i as u32 * 0x0101_0003);
        let off = 4 + i * 4;
        guest_init[off..off + 4].copy_from_slice(&w.to_be_bytes());
    }

    let make_cpu = || {
        let mut cpu = PpcCpu::new();
        cpu.pc = b0_pc;
        cpu.gpr[3] = guest_base; // lwzu adds 4 before first load -> 0x10004
        cpu.gpr[4] = guest_base + 0x1000; // stwu adds 4 -> 0x11004
        cpu.gpr[6] = 0xffff_fffe;
        cpu.gpr[7] = 0; // triggers divw/divwu divide-by-zero on iter 0!
        cpu.gpr[17] = 10;
        cpu.gpr[18] = 20;
        cpu.ctr = 32;
        cpu.cr = 0x1234_5678;
        cpu.xer = 0xa000_0000; // SO=1, CA=1
        cpu.fpr[1] = 1.5f64.to_bits();
        cpu.fpr[2] = 0.25f64.to_bits();
        cpu.set_time_base(1000);
        cpu
    };

    // Golden reference run on Rust PpcCpu interpreter.
    let mut ref_mem = PpcSectionMem::new();
    let mut code_bytes = Vec::new();
    for &w in block0.iter().chain(block1.iter()) {
        code_bytes.extend_from_slice(&w.to_be_bytes());
    }
    ref_mem.add_readonly_region(b0_pc, code_bytes);
    ref_mem.add_region(guest_base, guest_init.clone());

    let mut ref_cpu = make_cpu();
    let budget = (block0.len() + block1.len()) as u64 * 32;
    let res = ref_cpu.run(&mut ref_mem, budget + 1, halt_pc);
    assert_eq!(
        res,
        PpcRunResult::Halted {
            pc: halt_pc,
            cycles: budget
        }
    );
    let mut ref_guest = vec![0u8; guest_init.len()];
    for (i, byte) in ref_guest.iter_mut().enumerate() {
        *byte = ref_mem.read_u8(guest_base + i as u32).unwrap();
    }

    // Run in Node.js V8 under BOTH direct-TLB auto-fill ("auto") and
    // direct-TLB disabled ("off", 100% helper/observer path).
    for tlb_mode in ["auto", "off"] {
        let init_state = WasmCpuState::from_cpu(&make_cpu());
        let payload = format!(
            "{{\"wasmHex\":\"{}\",\"stateHex\":\"{}\",\"guestHex\":\"{}\",\"guestBase\":{},\"budget\":{},\"emulateData\":false,\"tlbMode\":\"{}\"}}",
            to_hex(&wasm_bytes),
            to_hex(init_state.as_bytes()),
            to_hex(&guest_init),
            guest_base,
            budget,
            tlb_mode,
        );
        let resp = run_node("run-once", &payload);
        assert_eq!(resp["stopped"], "0", "tlb_mode={tlb_mode}");
        assert_eq!(resp["completed"].parse::<u64>().unwrap(), budget);
        assert_eq!(resp["stepCalls"].parse::<u64>().unwrap(), 32);

        let mut actual_state = WasmCpuState::from_cpu(&PpcCpu::new());
        actual_state
            .as_bytes_mut()
            .copy_from_slice(&from_hex(&resp["stateHex"]));
        assert_state_eq(&actual_state, &ref_cpu, tlb_mode);
        assert_eq!(
            from_hex(&resp["guestHex"]),
            ref_guest,
            "guest RAM mismatch in tlb_mode={tlb_mode}"
        );

        let helper_calls: u64 = resp["helperCalls"].parse().unwrap();
        if tlb_mode == "auto" {
            // Only 2 cold misses (1 read page + 1 write page) across 32*7 = 224 accesses!
            assert_eq!(
                helper_calls, 2,
                "direct TLB should absorb all accesses after cold page fills"
            );
        } else {
            // All 32 * 7 = 224 memory operations go through helpers when TLB is disabled.
            assert_eq!(helper_calls, 32 * 7);
        }
    }

    // Also test short budget (< entry block len): must return 0 and leave state untouched.
    let init_state = WasmCpuState::from_cpu(&make_cpu());
    let payload = format!(
        "{{\"wasmHex\":\"{}\",\"stateHex\":\"{}\",\"guestHex\":\"{}\",\"guestBase\":{},\"budget\":5,\"emulateData\":false,\"tlbMode\":\"auto\"}}",
        to_hex(&wasm_bytes),
        to_hex(init_state.as_bytes()),
        to_hex(&guest_init),
        guest_base,
    );
    let resp = run_node("run-once", &payload);
    assert_eq!(resp["completed"], "0");
    assert_eq!(resp["stopped"], "0");
    assert_eq!(from_hex(&resp["stateHex"]), init_state.as_bytes());
}

#[test]
fn alignment_policy_fault_prefix_and_code_epoch_exit_match_interpreter() {
    // 3-instruction self-loop:
    //   0x1000: addi r3, r3, 1
    //   0x1004: lwzu r5, 4(r4)   <-- unaligned when r4 = 0x10001!
    //   0x1008: bdnz 0x1000
    let words = vec![0x3863_0001u32, 0x84a4_0004, 0x4200_fff8];
    let spec = vec![(0x1000u32, words.clone(), vec![0])];
    let guest_base = 0x10000u32;
    let mut guest = vec![0u8; 8192];
    for (i, b) in guest.iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(37).wrapping_add(5);
    }

    // 1. Under Trap policy, unaligned lwzu at index 1 must:
    //    - execute addi (index 0), advance time_base by 1, return completed=1 | STOPPED
    //    - leave pc=0x1004, r3 incremented once, and r4/r5 UNCHANGED!
    let wasm_trap = compile_region(&spec, false).unwrap();
    let mut cpu_trap = PpcCpu::new();
    cpu_trap.alignment_policy = PpcAlignmentPolicy::Trap;
    cpu_trap.pc = 0x1000;
    cpu_trap.gpr[3] = 10;
    cpu_trap.gpr[4] = guest_base + 1; // unaligned (+4 = 0x10005)
    cpu_trap.gpr[5] = 0xaaaa_bbbb;
    cpu_trap.ctr = 4;
    cpu_trap.set_time_base(50);

    let init_trap = WasmCpuState::from_cpu(&cpu_trap);
    let mut mem_trap = PpcSectionMem::new();
    mem_trap.add_readonly_region(0x1000, words.iter().flat_map(|w| w.to_be_bytes()).collect());
    mem_trap.add_region(guest_base, guest.clone());
    let ref_res = cpu_trap.run(&mut mem_trap, 100, 0x100c);
    assert!(matches!(
        ref_res,
        PpcRunResult::Exception {
            pc: 0x1004,
            cycles: 1,
            ..
        }
    ));

    let payload = format!(
        "{{\"wasmHex\":\"{}\",\"stateHex\":\"{}\",\"guestHex\":\"{}\",\"guestBase\":{},\"budget\":100,\"emulateData\":false,\"tlbMode\":\"prewarm\"}}",
        to_hex(&wasm_trap),
        to_hex(init_trap.as_bytes()),
        to_hex(&guest),
        guest_base,
    );
    let resp = run_node("run-once", &payload);
    assert_eq!(resp["stopped"], "1");
    assert_eq!(resp["completed"], "1");
    assert_eq!(resp["stopKind"], "alignment");
    let mut actual_trap = WasmCpuState::from_cpu(&PpcCpu::new());
    actual_trap
        .as_bytes_mut()
        .copy_from_slice(&from_hex(&resp["stateHex"]));
    assert_state_eq(&actual_trap, &cpu_trap, "alignment Trap");

    // 2. Under EmulateData policy, unaligned lwzu across a 4 KiB page boundary
    //    (0x10ffd + 4 = 0x11001, starting at 0x10ff9 -> 0x10ffd crosses 0x11000!)
    //    must succeed via helper on the crossing access and via direct TLB inside pages.
    let wasm_emul = compile_region(&spec, true).unwrap();
    let mut cpu_emul = PpcCpu::new();
    cpu_emul.alignment_policy = PpcAlignmentPolicy::EmulateData;
    cpu_emul.pc = 0x1000;
    cpu_emul.gpr[3] = 10;
    cpu_emul.gpr[4] = guest_base + 0x0ff5; // +4=0x10ff9 (in page), +4=0x10ffd (crosses!), +4=0x11001 (in page 1)
    cpu_emul.ctr = 4;
    cpu_emul.set_time_base(50);
    let init_emul = WasmCpuState::from_cpu(&cpu_emul);
    let ref_res = cpu_emul.run(&mut mem_trap, 100, 0x100c);
    assert_eq!(
        ref_res,
        PpcRunResult::Halted {
            pc: 0x100c,
            cycles: 12
        }
    );

    let payload = format!(
        "{{\"wasmHex\":\"{}\",\"stateHex\":\"{}\",\"guestHex\":\"{}\",\"guestBase\":{},\"budget\":100,\"emulateData\":true,\"tlbMode\":\"prewarm\"}}",
        to_hex(&wasm_emul),
        to_hex(init_emul.as_bytes()),
        to_hex(&guest),
        guest_base,
    );
    let resp = run_node("run-once", &payload);
    assert_eq!(resp["stopped"], "0");
    assert_eq!(resp["completed"], "12");
    // Only the 1 page-crossing access at 0x10ffd should hit the helper!
    assert_eq!(resp["helperCalls"], "1");
    let mut actual_emul = WasmCpuState::from_cpu(&PpcCpu::new());
    actual_emul
        .as_bytes_mut()
        .copy_from_slice(&from_hex(&resp["stateHex"]));
    assert_state_eq(&actual_emul, &cpu_emul, "EmulateData page crossing");

    // 3. Code-epoch change on a slow-path store forces immediate exit at block end!
    let store_loop = vec![
        0x3863_0001u32, // addi r3, r3, 1
        0x9064_0000,    // stw r3, 0(r4)
        0x4200_fff8,    // bdnz 0x1000
    ];
    let wasm_store = compile_region(&vec![(0x1000, store_loop, vec![0])], false).unwrap();
    let mut cpu_epoch = PpcCpu::new();
    cpu_epoch.pc = 0x1000;
    cpu_epoch.gpr[3] = 0;
    cpu_epoch.gpr[4] = guest_base;
    cpu_epoch.ctr = 10;
    let init_epoch = WasmCpuState::from_cpu(&cpu_epoch);
    let payload = format!(
        "{{\"wasmHex\":\"{}\",\"stateHex\":\"{}\",\"guestHex\":\"{}\",\"guestBase\":{},\"budget\":100,\"emulateData\":false,\"tlbMode\":\"auto\",\"bumpEpochOnWrite\":{}}}",
        to_hex(&wasm_store),
        to_hex(init_epoch.as_bytes()),
        to_hex(&guest),
        guest_base,
        guest_base,
    );
    let resp = run_node("run-once", &payload);
    assert_eq!(resp["stopped"], "0");
    // Must exit after 1 iteration (3 instructions) because code_changed returned 1!
    assert_eq!(resp["completed"], "3");
    assert_eq!(resp["codeChangedCalls"], "1");
}

#[test]
fn async_compile_continues_interpreting_and_discards_stale_module_in_node() {
    // Ben's Milestone 1 experiment end-to-end:
    //   1. Warm up a hot PPC loop (with stores + multiplies + rotates that
    //      `trace-wasm` cannot compile) through PpcCpu + WasmJitManager.
    //   2. Launch real async WebAssembly.compile() in Node.js V8.
    //   3. Continue interpreting iterations on PpcCpu while compile is in flight.
    //   4. Mutate an instruction in the loop before installation.
    //   5. Verify WasmJitManager::complete_compile discards the stale module.
    //   6. Recompile the mutated loop, install it, execute it in Node.js V8,
    //      and verify bit-exact match with a pure PpcCpu reference run!
    let loop_v1: [u32; 5] = [
        0x80a4_0000, // lwz r5, 0(r4)
        0x7ca5_31d6, // mullw r5, r5, r6
        0x38a5_0001, // addi r5, r5, 1   <-- mutated to +7 in v2!
        0x90a4_0000, // stw r5, 0(r4)
        0x4200_fff0, // bdnz 0x1000
    ];
    let loop_v2: [u32; 5] = [
        0x80a4_0000,
        0x7ca5_31d6,
        0x38a5_0007, // addi r5, r5, 7
        0x90a4_0000,
        0x4200_fff0,
    ];
    let entry_pc = 0x1000u32;
    let halt_pc = 0x1014u32;
    let data_addr = 0x10000u32;

    let setup_cpu = || {
        let mut cpu = PpcCpu::new();
        cpu.pc = entry_pc;
        cpu.gpr[4] = data_addr;
        cpu.gpr[6] = 3;
        cpu.ctr = 40;
        cpu.set_time_base(10);
        cpu
    };

    // Reference pure-interpreter run with the exact same mid-run mutation at iter 12.
    let mut ref_mem = PpcSectionMem::new();
    ref_mem.add_readonly_region(
        entry_pc,
        loop_v1.iter().flat_map(|w| w.to_be_bytes()).collect(),
    );
    ref_mem.add_region(data_addr, {
        let mut buf = vec![0u8; 4096];
        buf[0..4].copy_from_slice(&5u32.to_be_bytes());
        buf
    });
    let mut ref_cpu = setup_cpu();
    assert_eq!(
        ref_cpu.run(&mut ref_mem, 12 * 5, halt_pc),
        PpcRunResult::CycleLimit { cycles: 60 }
    );
    ref_mem.add_readonly_region(
        entry_pc,
        loop_v2.iter().flat_map(|w| w.to_be_bytes()).collect(),
    );
    assert_eq!(
        ref_cpu.run(&mut ref_mem, 200, halt_pc),
        PpcRunResult::Halted {
            pc: halt_pc,
            cycles: 28 * 5
        }
    );

    // JIT-managed run with real Node.js async WebAssembly.compile().
    let mut mem = PpcSectionMem::new();
    mem.add_readonly_region(
        entry_pc,
        loop_v1.iter().flat_map(|w| w.to_be_bytes()).collect(),
    );
    mem.add_region(data_addr, {
        let mut buf = vec![0u8; 4096];
        buf[0..4].copy_from_slice(&5u32.to_be_bytes());
        buf
    });
    let mut cpu = setup_cpu();
    let mut mgr = WasmJitManager::new(WasmJitConfig {
        hot_threshold: 4,
        max_pending: 4,
    });

    // Warm up 6 iterations -> queues v1 region for async compile.
    let r1 = cpu.run_with_imports_and_cycle_handler_and_trace(
        &mut mem,
        6 * 5,
        halt_pc,
        0,
        0,
        |_, _, _, _| unreachable!(),
        |cpu, mem, rem, halt, trap, imp| {
            mgr.trace_hook(cpu, mem, rem, halt, trap, imp, |_, _, _, _, _| {
                unreachable!("not installed yet")
            })
        },
    );
    assert_eq!(r1, PpcRunResult::CycleLimit { cycles: 30 });
    let jobs_v1 = mgr.take_pending_compiles();
    assert_eq!(jobs_v1.len(), 1);

    // Verify async WebAssembly.compile() succeeds in Node.js V8 for the queued job.
    let async_resp = run_node(
        "async-compile-verify",
        &format!("{{\"wasmHex\":\"{}\"}}", to_hex(&jobs_v1[0].wasm_bytes)),
    );
    assert_eq!(async_resp["ok"], "1");

    // Continue interpreting 6 more iterations while v1 compile is in flight.
    let r2 = cpu.run_with_imports_and_cycle_handler_and_trace(
        &mut mem,
        6 * 5,
        halt_pc,
        0,
        0,
        |_, _, _, _| unreachable!(),
        |cpu, mem, rem, halt, trap, imp| {
            mgr.trace_hook(cpu, mem, rem, halt, trap, imp, |_, _, _, _, _| {
                unreachable!("still in flight")
            })
        },
    );
    assert_eq!(r2, PpcRunResult::CycleLimit { cycles: 30 });

    // Mutate loop to v2 BEFORE v1 installs!
    mem.add_readonly_region(
        entry_pc,
        loop_v2.iter().flat_map(|w| w.to_be_bytes()).collect(),
    );

    // Attempt to install v1 -> MUST be discarded as stale!
    assert_eq!(
        mgr.complete_compile(jobs_v1[0].id, WasmRegionHandle(0), &mut mem, false),
        WasmInstallOutcome::DiscardedStale
    );
    assert_eq!(mgr.stats().stale_discarded, 1);
    assert_eq!(mgr.installed_count(), 0);

    // Interpret 6 iterations of v2 -> re-queues v2 for async compile.
    let r3 = cpu.run_with_imports_and_cycle_handler_and_trace(
        &mut mem,
        6 * 5,
        halt_pc,
        0,
        0,
        |_, _, _, _| unreachable!(),
        |cpu, mem, rem, halt, trap, imp| {
            mgr.trace_hook(cpu, mem, rem, halt, trap, imp, |_, _, _, _, _| {
                unreachable!("v2 not installed yet")
            })
        },
    );
    assert_eq!(r3, PpcRunResult::CycleLimit { cycles: 30 });
    let jobs_v2 = mgr.take_pending_compiles();
    assert_eq!(jobs_v2.len(), 1);

    // Install v2 cleanly and execute remaining 22 iterations in Node.js V8!
    assert_eq!(
        mgr.complete_compile(jobs_v2[0].id, WasmRegionHandle(1), &mut mem, false),
        WasmInstallOutcome::Installed {
            entry_pc,
            handle: WasmRegionHandle(1),
            replaced: None,
        }
    );
    let v2_wasm = jobs_v2[0].wasm_bytes.clone();
    let r4 = cpu.run_with_imports_and_cycle_handler_and_trace(
        &mut mem,
        200,
        halt_pc,
        0,
        0,
        |_, _, _, _| unreachable!(),
        |cpu, mem, rem, halt, trap, imp| {
            mgr.trace_hook(cpu, mem, rem, halt, trap, imp, |handle, state, ctx, _, mem| {
                assert_eq!(handle, WasmRegionHandle(1));
                let mut guest = vec![0u8; 4096];
                for (i, b) in guest.iter_mut().enumerate() {
                    *b = mem.read_u8(data_addr + i as u32).unwrap();
                }
                let budget = u64::from_le_bytes(ctx.as_bytes()[0..8].try_into().unwrap());
                let payload = format!(
                    "{{\"wasmHex\":\"{}\",\"stateHex\":\"{}\",\"guestHex\":\"{}\",\"guestBase\":{},\"budget\":{},\"emulateData\":false,\"tlbMode\":\"auto\"}}",
                    to_hex(&v2_wasm),
                    to_hex(state.as_bytes()),
                    to_hex(&guest),
                    data_addr,
                    budget,
                );
                let resp = run_node("run-once", &payload);
                state
                    .as_bytes_mut()
                    .copy_from_slice(&from_hex(&resp["stateHex"]));
                for (i, &b) in from_hex(&resp["guestHex"]).iter().enumerate() {
                    mem.write_u8(data_addr + i as u32, b).unwrap();
                }
                let completed: u32 = resp["completed"].parse().unwrap();
                let stopped = resp["stopped"] == "1";
                if stopped {
                    completed | ppc::jit_wasm::WASM_STOPPED
                } else {
                    completed
                }
            })
        },
    );
    assert_eq!(
        r4,
        PpcRunResult::Halted {
            pc: halt_pc,
            cycles: 22 * 5
        }
    );
    assert_eq!(mgr.stats().region_runs, 1);
    assert_eq!(mgr.stats().region_instructions, 22 * 5);
    assert_state_eq(&WasmCpuState::from_cpu(&cpu), &ref_cpu, "final async v2");
    assert_eq!(
        mem.read_u32_be(data_addr),
        ref_mem.read_u32_be(data_addr),
        "final guest memory word mismatch"
    );
}

#[test]
fn cold_vs_warm_frame_times_and_replay_hashes_match_interpreter() {
    // Realistic EV Nova–style 4096-pixel integer transform + store loop
    // (2 blocks separated by `stw`, using `lwzu`, `mullw`, `rlwinm`, `xor`,
    // `add`, `stwu`, `bdnz` — shapes `trace-wasm` declines).
    let block0: Vec<u32> = vec![
        0x84c3_0004, // lwzu r6, 4(r3)
        0x7ce6_29d6, // mullw r7, r6, r5
        0x54e8_383e, // rlwinm r8, r7, 7, 0, 31
        0x7ce7_4278, // xor r7, r7, r8
        0x7ce7_3214, // add r7, r7, r6
        0x94e4_0004, // stwu r7, 4(r4)
    ];
    let block1: Vec<u32> = vec![
        0x38a5_0001, // addi r5, r5, 1
        0x4200_ffe4, // bdnz 0x1000
    ];
    let entry_pc = 0x1000u32;
    let b1_pc = entry_pc + (block0.len() as u32) * 4;
    let halt_pc = b1_pc + (block1.len() as u32) * 4;
    let mut block1 = block1;
    let disp = entry_pc.wrapping_sub(halt_pc - 4) & 0xfffc;
    *block1.last_mut().unwrap() = (16u32 << 26) | (16 << 21) | disp;

    let spec = vec![
        (entry_pc, block0.clone(), vec![1]),
        (b1_pc, block1.clone(), vec![0]),
    ];
    let wasm_bytes = compile_region(&spec, false).expect("compile kernel");

    // 32 KiB guest RAM: 16 KiB src (4096 words) + 16 KiB dst (4096 words)
    let guest_base = 0x20000u32;
    let src_base = guest_base; // lwzu adds 4 first -> reads words 1..=4095
    let dst_base = guest_base + 0x4000;
    let iterations = 4095u32;
    let frames = 20usize;
    let frame_seed = 0x1357_9bdfu32;
    let insns_per_frame = u64::from(iterations) * (block0.len() + block1.len()) as u64;

    let mut guest_init = vec![0u8; 32768];
    for i in 0..4096usize {
        let val = (i as u32).wrapping_mul(0x9e37_79b9).wrapping_add(0x12345);
        guest_init[i * 4..i * 4 + 4].copy_from_slice(&val.to_be_bytes());
    }

    // 1. Reference Rust interpreter run across all frames with SHA-256 replay hashes.
    let mut ref_mem = PpcSectionMem::new();
    let mut code_bytes = Vec::new();
    for &w in block0.iter().chain(block1.iter()) {
        code_bytes.extend_from_slice(&w.to_be_bytes());
    }
    ref_mem.add_readonly_region(entry_pc, code_bytes);
    ref_mem.add_region(guest_base, guest_init.clone());

    let mut ref_cpu = PpcCpu::new();
    ref_cpu.set_time_base(0);
    let init_state = WasmCpuState::from_cpu(&ref_cpu);

    let mut ref_hashes = Vec::with_capacity(frames);
    let mut ref_frame_ms = Vec::with_capacity(frames);
    for f in 0..frames {
        ref_cpu.pc = entry_pc;
        ref_cpu.gpr[3] = src_base;
        ref_cpu.gpr[4] = dst_base;
        ref_cpu.gpr[5] = frame_seed.wrapping_add(f as u32);
        ref_cpu.ctr = iterations;
        let t0 = std::time::Instant::now();
        let res = ref_cpu.run(&mut ref_mem, insns_per_frame + 1, halt_pc);
        ref_frame_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        assert_eq!(
            res,
            PpcRunResult::Halted {
                pc: halt_pc,
                cycles: insns_per_frame
            }
        );
        let mut guest_now = vec![0u8; guest_init.len()];
        for (i, b) in guest_now.iter_mut().enumerate() {
            *b = ref_mem.read_u8(guest_base + i as u32).unwrap();
        }
        let state_now = WasmCpuState::from_cpu(&ref_cpu);
        ref_hashes.push(sha256_hex(&[&guest_now, state_now.as_bytes()]));
    }

    // 2. Node.js V8 jit-wasm run across all frames (cold compile + warm frames).
    let payload = format!(
        "{{\"wasmHex\":\"{}\",\"stateHex\":\"{}\",\"guestHex\":\"{}\",\"guestBase\":{},\"entryPc\":{},\"srcBase\":{},\"dstBase\":{},\"frameSeed\":{},\"iterations\":{},\"frames\":{},\"budgetPerFrame\":{},\"emulateData\":false,\"tlbMode\":\"auto\"}}",
        to_hex(&wasm_bytes),
        to_hex(init_state.as_bytes()),
        to_hex(&guest_init),
        guest_base,
        entry_pc,
        src_base,
        dst_base,
        frame_seed,
        iterations,
        frames,
        insns_per_frame,
    );
    let resp = run_node("bench-frames", &payload);
    let wasm_hashes: Vec<&str> = resp["frameHashes"].split(',').collect();
    assert_eq!(wasm_hashes.len(), frames);
    for f in 0..frames {
        assert_eq!(
            wasm_hashes[f], ref_hashes[f],
            "frame {f} replay SHA-256 hash mismatch"
        );
    }
    assert_eq!(
        resp["totalInstructions"].parse::<u64>().unwrap(),
        insns_per_frame * frames as u64
    );
    // Only 8 cold TLB page fills (4 src + 4 dst pages) across 20 * 4095 * 2 = 163,800 accesses!
    assert_eq!(resp["helperCalls"].parse::<u64>().unwrap(), 8);

    let compile_ms: f64 = resp["compileMs"].parse().unwrap();
    let wasm_times: Vec<f64> = resp["frameTimesMs"]
        .split(',')
        .map(|s| s.parse().unwrap())
        .collect();
    let cold_frame_ms = compile_ms + wasm_times[0];
    let warm_median_ms = {
        let mut warm = wasm_times[1..].to_vec();
        warm.sort_by(|a, b| a.total_cmp(b));
        warm[warm.len() / 2]
    };
    let ref_median_ms = {
        let mut sorted = ref_frame_ms.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        sorted[sorted.len() / 2]
    };
    eprintln!(
        "jit-wasm Node.js V8 benchmark ({frames} frames x {insns_per_frame} PPC insns, {} B wasm): interp_median={ref_median_ms:.3}ms compile={compile_ms:.3}ms cold_frame={cold_frame_ms:.3}ms warm_median={warm_median_ms:.3}ms speedup={:.1}x helpers={}",
        wasm_bytes.len(),
        ref_median_ms / warm_median_ms.max(1e-6),
        resp["helperCalls"]
    );
}

#[test]
fn trace_hook_mid_block_fault_surfaces_exact_ppc_run_result() {
    // End-to-end test through `PpcCpu::run_with_imports_and_cycle_handler_and_trace`
    // + `WasmJitManager::trace_hook`: a compiled self-loop faults on iteration 3
    // (alignment exception at instruction index 1). `trace_hook` must apply the
    // completed prefix, set `skip_pc_once`, and let `PpcCpu` surface the exact
    // `PpcRunResult::Exception` without re-entering the faulting Wasm region.
    let words: [u32; 3] = [
        0x3863_0001, // addi r3, r3, 1
        0x84a4_0004, // lwzu r5, 4(r4)
        0x4200_fff8, // bdnz 0x1000
    ];
    let entry_pc = 0x1000u32;
    let halt_pc = 0x100cu32;
    let guest_base = 0x10000u32;
    let guest = vec![0x11u8; 4096];

    let mut mem = PpcSectionMem::new();
    mem.add_readonly_region(
        entry_pc,
        words.iter().flat_map(|w| w.to_be_bytes()).collect(),
    );
    mem.add_region(guest_base, guest.clone());

    let mut ref_cpu = PpcCpu::new();
    ref_cpu.alignment_policy = PpcAlignmentPolicy::Trap;
    ref_cpu.pc = entry_pc;
    ref_cpu.gpr[3] = 0;
    ref_cpu.gpr[4] = guest_base + 1; // unaligned -> faults immediately at pc=0x1004, cycles=1
    ref_cpu.ctr = 5;
    ref_cpu.set_time_base(100);
    let mut ref_mem = mem.clone();
    let expected_res = ref_cpu.run(&mut ref_mem, 100, halt_pc);
    assert!(matches!(
        expected_res,
        PpcRunResult::Exception {
            pc: 0x1004,
            cycles: 1,
            ..
        }
    ));

    // Warm up with an aligned pointer first so the loop compiles & installs.
    let mut cpu = PpcCpu::new();
    cpu.alignment_policy = PpcAlignmentPolicy::Trap;
    cpu.pc = entry_pc;
    cpu.gpr[3] = 0;
    cpu.gpr[4] = guest_base;
    cpu.ctr = 6;
    let mut mgr = WasmJitManager::new(WasmJitConfig {
        hot_threshold: 3,
        max_pending: 4,
    });
    let warm = cpu.run_with_imports_and_cycle_handler_and_trace(
        &mut mem,
        100,
        halt_pc,
        0,
        0,
        |_, _, _, _| unreachable!(),
        |cpu, mem, rem, halt, trap, imp| {
            mgr.trace_hook(cpu, mem, rem, halt, trap, imp, |_, _, _, _, _| {
                unreachable!("not installed yet")
            })
        },
    );
    assert_eq!(
        warm,
        PpcRunResult::Halted {
            pc: halt_pc,
            cycles: 18
        }
    );
    let jobs = mgr.take_pending_compiles();
    assert_eq!(jobs.len(), 1);
    assert_eq!(
        mgr.complete_compile(jobs[0].id, WasmRegionHandle(0), &mut mem, false),
        WasmInstallOutcome::Installed {
            entry_pc,
            handle: WasmRegionHandle(0),
            replaced: None,
        }
    );
    let wasm = jobs[0].wasm_bytes.clone();

    // Now re-enter the installed Wasm region with an unaligned pointer!
    cpu.pc = entry_pc;
    cpu.gpr[3] = 0;
    cpu.gpr[4] = guest_base + 1;
    cpu.gpr[5] = 0;
    cpu.ctr = 5;
    cpu.set_time_base(100);
    let mut wasm_calls = 0usize;
    let actual_res = cpu.run_with_imports_and_cycle_handler_and_trace(
        &mut mem,
        100,
        halt_pc,
        0,
        0,
        |_, _, _, _| unreachable!(),
        |cpu, mem, rem, halt, trap, imp| {
            mgr.trace_hook(cpu, mem, rem, halt, trap, imp, |_, state, ctx, _, _| {
                wasm_calls += 1;
                let budget = u64::from_le_bytes(ctx.as_bytes()[0..8].try_into().unwrap());
                let payload = format!(
                    "{{\"wasmHex\":\"{}\",\"stateHex\":\"{}\",\"guestHex\":\"{}\",\"guestBase\":{},\"budget\":{},\"emulateData\":false,\"tlbMode\":\"prewarm\"}}",
                    to_hex(&wasm),
                    to_hex(state.as_bytes()),
                    to_hex(&guest),
                    guest_base,
                    budget,
                );
                let resp = run_node("run-once", &payload);
                state
                    .as_bytes_mut()
                    .copy_from_slice(&from_hex(&resp["stateHex"]));
                let completed: u32 = resp["completed"].parse().unwrap();
                if resp["stopped"] == "1" {
                    completed | ppc::jit_wasm::WASM_STOPPED
                } else {
                    completed
                }
            })
        },
    );
    assert_eq!(wasm_calls, 1, "must not re-enter faulting region");
    assert_eq!(actual_res, expected_res);
    assert_state_eq(&WasmCpuState::from_cpu(&cpu), &ref_cpu, "trace_hook fault");
}

#[test]
fn cancelled_compile_releases_slot_and_ignores_late_completion() {
    let mut mgr = WasmJitManager::new(WasmJitConfig {
        hot_threshold: 1,
        max_pending: 1,
    });
    let mut mem = PpcSectionMem::new();
    let words = [0x3863_0001u32, 0x4200_fffcu32];
    let pc = 0x1000;
    mem.add_readonly_region(pc, words.iter().flat_map(|w| w.to_be_bytes()).collect());
    let mut observe =
        |mgr: &mut WasmJitManager| mgr.observe_block(&mut mem, pc, 0, &words, pc, Some(2), false);
    observe(&mut mgr);
    let first = mgr.take_pending_compiles().pop().unwrap();
    assert!(mgr.cancel_compile(first.id));
    assert!(!mgr.cancel_compile(first.id));
    assert_eq!(mgr.pending_count(), 0);
    for _ in 0..64 {
        observe(&mut mgr);
    }
    let retry = mgr.take_pending_compiles().pop().unwrap();
    assert_eq!(
        mgr.complete_compile(first.id, WasmRegionHandle(1), &mut mem, false),
        WasmInstallOutcome::UnknownJob
    );
    assert_eq!(mgr.pending_count(), 1);
    assert!(matches!(
        mgr.complete_compile(retry.id, WasmRegionHandle(2), &mut mem, false),
        WasmInstallOutcome::Installed { .. }
    ));
}
