//! Opt-in WebAssembly region JIT backend (cargo feature `jit-wasm`).
//!
//! Shares hot-region discovery and code-version validation with the native
//! Cranelift JIT via `crate::jit_region`, emits standalone WebAssembly modules
//! via `wasm-encoder`, and manages asynchronous compilation with pre-install
//! stale-result invalidation so host Web Workers can compile regions with
//! `WebAssembly.compile` while the interpreter keeps running.

mod abi;
mod emit;
mod fp_emit;
mod manager;

pub use abi::{
    WASM_DIRECT_ENTRIES, WASM_DIRECT_PAGE_SHIFT, WASM_FAULT_BIT, WASM_STOPPED, WasmCpuState,
    WasmDirectTlb, WasmExecCtx,
};
pub use emit::compile_region;
pub use manager::{
    WasmCompileJob, WasmDispatch, WasmInstallOutcome, WasmJitConfig, WasmJitManager, WasmJitStats,
    WasmRegionHandle,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{PpcCpu, PpcMemory, PpcRunResult, PpcSectionMem};

    #[test]
    fn emitted_single_and_multi_block_regions_pass_wasmparser_validation() {
        // Single-block self-loop: lwzu, add, bdnz -8
        let self_loop = vec![(
            0x1000u32,
            vec![
                0x84a4_0004, // lwzu r5, 4(r4)
                0x7c63_2a14, // add r3, r3, r5
                0x4200_fff8, // bdnz 0x1000
            ],
            vec![0],
        )];
        let bytes = compile_region(&self_loop, false).expect("compile self-loop");
        wasmparser::Validator::new()
            .validate_all(&bytes)
            .expect("single-block loop module must validate");
        // Pure-integer regions must not emit any FP globals or extra helper functions.
        let mut defined_funcs = 0u32;
        let mut has_globals = false;
        for payload in wasmparser::Parser::new(0).parse_all(&bytes) {
            match payload.expect("valid wasm payload") {
                wasmparser::Payload::FunctionSection(reader) => {
                    defined_funcs += reader.count();
                }
                wasmparser::Payload::GlobalSection(_) => {
                    has_globals = true;
                }
                _ => {}
            }
        }
        assert_eq!(
            defined_funcs, 1,
            "pure-integer region must emit only FN_RUN"
        );
        assert!(!has_globals, "pure-integer region must emit zero globals");

        // Multi-block loop with stores, multiplies, rotates, comparisons, and step fallback:
        let multi = vec![
            (
                0x2000u32,
                vec![
                    0x80a4_0000, // lwz r5, 0(r4)
                    0x7ca5_31d6, // mullw r5, r5, r6
                    0x54a5_083e, // rlwinm r5, r5, 1, 0, 31
                    0x90a7_0000, // stw r5, 0(r7)
                ],
                vec![1],
            ),
            (
                0x2010u32,
                vec![
                    0x3884_0004, // addi r4, r4, 4
                    0x38e7_0004, // addi r7, r7, 4
                    0xfc21_102a, // fadd f1, f1, f2 (step fallback!)
                    0x4200_fff0, // bdnz 0x2000
                ],
                vec![0],
            ),
        ];
        for emulate_data in [false, true] {
            let bytes = compile_region(&multi, emulate_data).expect("compile multi-block");
            wasmparser::Validator::new()
                .validate_all(&bytes)
                .expect("multi-block region module must validate");
        }
    }

    #[test]
    fn stale_async_compile_is_discarded_when_code_changes_before_install() {
        // A hot self-loop that adds 1 to r3 while decrementing CTR.
        let loop_v1: [u32; 2] = [
            0x3863_0001, // addi r3, r3, 1
            0x4200_fffc, // bdnz 0x1000
        ];
        let mut mem = PpcSectionMem::new();
        mem.add_readonly_region(
            0x1000,
            loop_v1.iter().flat_map(|w| w.to_be_bytes()).collect(),
        );

        let mut cpu = PpcCpu::new();
        cpu.pc = 0x1000;
        cpu.gpr[3] = 0;
        cpu.ctr = 20;

        let mut mgr = WasmJitManager::new(WasmJitConfig {
            hot_threshold: 4,
            max_pending: 4,
        });

        // Warm up until the hot loop is queued for async compilation.
        let res = cpu.run_with_imports_and_cycle_handler_and_trace(
            &mut mem,
            14, // 7 iterations = 14 instructions
            0x1008,
            0,
            0,
            |_, _, _, _| unreachable!(),
            |cpu, mem, rem, halt, trap, imp| {
                mgr.trace_hook(cpu, mem, rem, halt, trap, imp, |_, _, _, _, _| {
                    unreachable!("no region installed yet")
                })
            },
        );
        assert_eq!(res, PpcRunResult::CycleLimit { cycles: 14 });
        assert_eq!(cpu.gpr[3], 7);
        assert_eq!(mgr.pending_count(), 1);
        let jobs = mgr.take_pending_compiles();
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].entry_pc, 0x1000);
        wasmparser::Validator::new()
            .validate_all(&jobs[0].wasm_bytes)
            .expect("queued job must be valid Wasm");

        // Continue interpreting while async compilation is in flight.
        let res = cpu.run_with_imports_and_cycle_handler_and_trace(
            &mut mem,
            6, // 3 more iterations
            0x1008,
            0,
            0,
            |_, _, _, _| unreachable!(),
            |cpu, mem, rem, halt, trap, imp| {
                mgr.trace_hook(cpu, mem, rem, halt, trap, imp, |_, _, _, _, _| {
                    unreachable!("still compiling")
                })
            },
        );
        assert_eq!(res, PpcRunResult::CycleLimit { cycles: 6 });
        assert_eq!(cpu.gpr[3], 10);

        // Mutate the loop instruction before installation: addi r3, r3, 2!
        let loop_v2: [u32; 2] = [
            0x3863_0002, // addi r3, r3, 2
            0x4200_fffc, // bdnz 0x1000
        ];
        mem.add_readonly_region(
            0x1000,
            loop_v2.iter().flat_map(|w| w.to_be_bytes()).collect(),
        );

        // Async compile finishes now — must be discarded as stale!
        let outcome = mgr.complete_compile(jobs[0].id, WasmRegionHandle(0), &mut mem, false);
        assert_eq!(outcome, WasmInstallOutcome::DiscardedStale);
        assert_eq!(mgr.stats().stale_discarded, 1);
        assert_eq!(mgr.installed_count(), 0);
        assert!(
            mgr.lookup_dispatch(0x1000, &mut mem, 0x1008, 0, 0, None, false)
                .is_none()
        );

        // Finish the remaining 10 iterations on the mutated code: +20 => 30.
        let res = cpu.run_with_imports_and_cycle_handler_and_trace(
            &mut mem,
            100,
            0x1008,
            0,
            0,
            |_, _, _, _| unreachable!(),
            |cpu, mem, rem, halt, trap, imp| {
                mgr.trace_hook(cpu, mem, rem, halt, trap, imp, |_, _, _, _, _| {
                    unreachable!("stale compile was discarded")
                })
            },
        );
        assert_eq!(
            res,
            PpcRunResult::Halted {
                pc: 0x1008,
                cycles: 20
            }
        );
        assert_eq!(cpu.gpr[3], 30);
    }

    #[test]
    fn alignment_policy_change_discards_pending_and_invalidates_installed_region() {
        let loop_words: [u32; 2] = [0x3863_0001, 0x4200_fffc];
        let mut mem = PpcSectionMem::new();
        mem.add_readonly_region(
            0x1000,
            loop_words.iter().flat_map(|w| w.to_be_bytes()).collect(),
        );
        let token = mem.instruction_cache_token(0x1000).unwrap();
        let mut mgr = WasmJitManager::new(WasmJitConfig {
            hot_threshold: 2,
            max_pending: 4,
        });
        for _ in 0..2 {
            mgr.observe_block(&mut mem, 0x1000, token, &loop_words, 0x1000, Some(2), false);
        }
        let jobs = mgr.take_pending_compiles();
        assert_eq!(jobs.len(), 1);
        // Completing under the opposite alignment policy must discard as stale.
        assert_eq!(
            mgr.complete_compile(jobs[0].id, WasmRegionHandle(1), &mut mem, true),
            WasmInstallOutcome::DiscardedStale
        );
        assert_eq!(mgr.stats().stale_discarded, 1);

        // Queue and install under Trap (emulate_data = false), then dispatch under EmulateData (true).
        for _ in 0..2 {
            mgr.observe_block(&mut mem, 0x1000, token, &loop_words, 0x1000, Some(2), false);
        }
        let jobs = mgr.take_pending_compiles();
        assert_eq!(jobs.len(), 1);
        assert_eq!(
            mgr.complete_compile(jobs[0].id, WasmRegionHandle(2), &mut mem, false),
            WasmInstallOutcome::Installed {
                entry_pc: 0x1000,
                handle: WasmRegionHandle(2),
                replaced: None,
            }
        );
        assert!(
            mgr.lookup_dispatch(0x1000, &mut mem, 0x1008, 0, 0, None, true)
                .is_none()
        );
        assert_eq!(mgr.stats().regions_invalidated, 1);
        assert_eq!(mgr.take_retired_handles(), vec![WasmRegionHandle(2)]);
    }

    #[test]
    fn uncacheable_writable_section_mem_code_is_never_queued_for_wasm_jit() {
        // `PpcSectionMem::add_region` creates a writable region whose
        // `instruction_cache_token` returns `None` (even though
        // `global_instruction_cache_token` is `Some`). `WasmJitManager` must
        // refuse to cache or compile it.
        let loop_words: [u32; 2] = [0x3863_0001, 0x4200_fffc];
        let mut mem = PpcSectionMem::new();
        mem.add_region(
            0x1000,
            loop_words.iter().flat_map(|w| w.to_be_bytes()).collect(),
        );
        let mut cpu = PpcCpu::new();
        cpu.pc = 0x1000;
        cpu.ctr = 10;
        let mut mgr = WasmJitManager::new(WasmJitConfig {
            hot_threshold: 2,
            max_pending: 4,
        });
        let res = cpu.run_with_imports_and_cycle_handler_and_trace(
            &mut mem,
            100,
            0x1008,
            0,
            0,
            |_, _, _, _| unreachable!(),
            |cpu, mem, rem, halt, trap, imp| {
                mgr.trace_hook(cpu, mem, rem, halt, trap, imp, |_, _, _, _, _| {
                    unreachable!("uncacheable writable code must never compile")
                })
            },
        );
        assert_eq!(
            res,
            PpcRunResult::Halted {
                pc: 0x1008,
                cycles: 20
            }
        );
        assert_eq!(cpu.gpr[3], 10);
        assert_eq!(mgr.stats().regions_queued, 0);
        assert!(mgr.take_pending_compiles().is_empty());
    }

    #[test]
    fn diamond_if_else_loop_compiles_both_arms_into_one_region() {
        // Loop with an alternating if/else diamond:
        // 0x1000: andi. r0, r4, 1
        // 0x1004: beq   +12 (0x1010)
        // 0x1008: addi  r3, r3, 1
        // 0x100c: b     +8  (0x1014)
        // 0x1010: addi  r3, r3, 2
        // 0x1014: addi  r4, r4, 1
        // 0x1018: bdnz  -24 (0x1000)
        let words: [u32; 7] = [
            0x7080_0001, // andi. r0, r4, 1
            0x4182_000c, // beq 0x1010
            0x3863_0001, // addi r3, r3, 1
            0x4800_0008, // b 0x1014
            0x3863_0002, // addi r3, r3, 2
            0x3884_0001, // addi r4, r4, 1
            0x4200_ffe8, // bdnz 0x1000
        ];
        let mut mem = PpcSectionMem::new();
        mem.add_readonly_region(0x1000, words.iter().flat_map(|w| w.to_be_bytes()).collect());
        let mut cpu = PpcCpu::new();
        cpu.pc = 0x1000;
        cpu.ctr = 20;
        let mut mgr = WasmJitManager::new(WasmJitConfig {
            hot_threshold: 4,
            max_pending: 8,
        });
        let res = cpu.run_with_imports_and_cycle_handler_and_trace(
            &mut mem,
            1000,
            0x101c,
            0,
            0,
            |_, _, _, _| unreachable!(),
            |cpu, mem, rem, halt, trap, imp| {
                mgr.trace_hook(cpu, mem, rem, halt, trap, imp, |_, _, _, _, _| {
                    unreachable!("not installed during profiling")
                })
            },
        );
        assert!(matches!(res, PpcRunResult::Halted { pc: 0x101c, .. }));
        assert_eq!(cpu.gpr[3], 30); // 10 * 2 + 10 * 1
        let jobs = mgr.take_pending_compiles();
        assert_eq!(
            jobs.len(),
            1,
            "both arms of the diamond loop must be folded into a single region"
        );
        wasmparser::Validator::new()
            .validate_all(&jobs[0].wasm_bytes)
            .expect("diamond region must validate");
    }

    #[test]
    fn acyclic_straight_line_blocks_are_skipped_by_cycle_gate() {
        // Straight-line 2-block sequence with no loop back-edge:
        // 0x1000: addi r3, r3, 1; b 0x1008
        // 0x1008: addi r3, r3, 2; blr
        let words: [u32; 4] = [0x3863_0001, 0x4800_0004, 0x3863_0002, 0x4e80_0020];
        let mut mem = PpcSectionMem::new();
        mem.add_readonly_region(0x1000, words.iter().flat_map(|w| w.to_be_bytes()).collect());
        let token = mem.instruction_cache_token(0x1000).unwrap();
        let mut mgr = WasmJitManager::new(WasmJitConfig {
            hot_threshold: 2,
            max_pending: 4,
        });
        for _ in 0..8 {
            mgr.observe_block(
                &mut mem,
                0x1000,
                token,
                &words[0..2],
                0x1008,
                Some(2),
                false,
            );
            mgr.observe_block(&mut mem, 0x1008, token, &words[2..4], 0x2000, None, false);
        }
        assert_eq!(mgr.stats().regions_queued, 0);
        assert!(mgr.take_pending_compiles().is_empty());
    }

    #[test]
    fn trace_hook_chains_adjacent_installed_regions_under_one_transfer() {
        let loop1: [u32; 2] = [0x3863_0001, 0x4200_fffc];
        let loop2: [u32; 2] = [0x3884_0001, 0x4200_fffc];
        let mut mem = PpcSectionMem::new();
        mem.add_readonly_region(0x1000, loop1.iter().flat_map(|w| w.to_be_bytes()).collect());
        mem.add_readonly_region(0x2000, loop2.iter().flat_map(|w| w.to_be_bytes()).collect());
        let tok1 = mem.instruction_cache_token(0x1000).unwrap();
        let tok2 = mem.instruction_cache_token(0x2000).unwrap();
        let mut mgr = WasmJitManager::new(WasmJitConfig {
            hot_threshold: 1,
            max_pending: 4,
        });
        mgr.observe_block(&mut mem, 0x1000, tok1, &loop1, 0x1000, Some(2), false);
        mgr.observe_block(&mut mem, 0x2000, tok2, &loop2, 0x2000, Some(2), false);
        let jobs = mgr.take_pending_compiles();
        assert_eq!(jobs.len(), 2);
        assert!(matches!(
            mgr.complete_compile(jobs[0].id, WasmRegionHandle(1), &mut mem, false),
            WasmInstallOutcome::Installed {
                entry_pc: 0x1000,
                ..
            }
        ));
        assert!(matches!(
            mgr.complete_compile(jobs[1].id, WasmRegionHandle(2), &mut mem, false),
            WasmInstallOutcome::Installed {
                entry_pc: 0x2000,
                ..
            }
        ));

        let mut cpu = PpcCpu::new();
        cpu.pc = 0x1000;
        let mut dispatched = Vec::new();
        let completed = mgr.trace_hook(
            &mut cpu,
            &mut mem,
            100,
            0x3000,
            0,
            0,
            |handle, state, _, _, _| {
                dispatched.push(handle);
                let bytes = state.as_bytes_mut();
                match handle {
                    WasmRegionHandle(1) => {
                        bytes[WasmCpuState::OFF_PC as usize..WasmCpuState::OFF_PC as usize + 4]
                            .copy_from_slice(&0x2000u32.to_le_bytes());
                        bytes[3 * 4..3 * 4 + 4].copy_from_slice(&5u32.to_le_bytes());
                        10
                    }
                    WasmRegionHandle(2) => {
                        bytes[WasmCpuState::OFF_PC as usize..WasmCpuState::OFF_PC as usize + 4]
                            .copy_from_slice(&0x3000u32.to_le_bytes());
                        bytes[4 * 4..4 * 4 + 4].copy_from_slice(&7u32.to_le_bytes());
                        14
                    }
                    _ => unreachable!(),
                }
            },
        );
        assert_eq!(completed, Some(24));
        assert_eq!(dispatched, vec![WasmRegionHandle(1), WasmRegionHandle(2)]);
        assert_eq!(cpu.pc, 0x3000);
        assert_eq!(cpu.gpr[3], 5);
        assert_eq!(cpu.gpr[4], 7);
        assert_eq!(mgr.stats().region_runs, 2);
        assert_eq!(mgr.stats().region_instructions, 24);
    }

    #[test]
    fn declined_acyclic_slot_skips_reprobe_and_rearms_on_new_edge_or_invalidation() {
        // Straight-line block `0x1000 -> 0x1008 -> 0x2000` is acyclic and gets
        // declined once. Repeated observations of the same edge must not re-scan,
        // while a newly observed back-edge `0x1008 -> 0x1000` must re-arm and
        // compile the newly formed loop.
        let words: [u32; 4] = [
            0x3863_0001, // addi r3, r3, 1
            0x4800_0004, // b 0x1008
            0x3863_0002, // addi r3, r3, 2
            0x4182_fff4, // beq 0x1000 (falls through to 0x1010 or loops to 0x1000)
        ];
        let mut mem = PpcSectionMem::new();
        mem.add_readonly_region(0x1000, words.iter().flat_map(|w| w.to_be_bytes()).collect());
        let token = mem.instruction_cache_token(0x1000).unwrap();
        let mut mgr = WasmJitManager::new(WasmJitConfig {
            hot_threshold: 2,
            max_pending: 4,
        });

        // Observe only the acyclic exit path 32 times (well past 8x hot_threshold).
        for _ in 0..32 {
            mgr.observe_block(
                &mut mem,
                0x1000,
                token,
                &words[0..2],
                0x1008,
                Some(2),
                false,
            );
            mgr.observe_block(&mut mem, 0x1008, token, &words[2..4], 0x1010, None, false);
        }
        assert_eq!(mgr.stats().regions_queued, 0);

        // Now observe the back-edge `0x1008 -> 0x1000`: must re-arm `0x1008` and
        // discover the cycle `(0x1008 -> 0x1000 -> 0x1008)`.
        for _ in 0..4 {
            mgr.observe_block(
                &mut mem,
                0x1000,
                token,
                &words[0..2],
                0x1008,
                Some(2),
                false,
            );
            mgr.observe_block(
                &mut mem,
                0x1008,
                token,
                &words[2..4],
                0x1000,
                Some(2),
                false,
            );
        }
        assert_eq!(mgr.stats().regions_queued, 1);
        let jobs = mgr.take_pending_compiles();
        assert_eq!(jobs.len(), 1);
        wasmparser::Validator::new()
            .validate_all(&jobs[0].wasm_bytes)
            .expect("re-armed loop must validate");

        // Also verify `invalidate_range` and `invalidate_all` reset `Declined`
        // slots when code at the exact same PC/edge is later patched into a loop.
        let mut mgr2 = WasmJitManager::new(WasmJitConfig {
            hot_threshold: 2,
            max_pending: 4,
        });
        let acyclic: [u32; 2] = [0x3863_0001, 0x4800_0004]; // addi r3,r3,1; b 0x2008
        let mut mem2 = PpcSectionMem::new();
        mem2.add_readonly_region(
            0x2000,
            acyclic.iter().flat_map(|w| w.to_be_bytes()).collect(),
        );
        let tok2 = mem2.instruction_cache_token(0x2000).unwrap();
        for _ in 0..8 {
            mgr2.observe_block(&mut mem2, 0x2000, tok2, &acyclic, 0x2008, None, false);
        }
        assert_eq!(mgr2.stats().regions_queued, 0);

        // Patch 0x2000 into a self-loop (`bdnz 0x2000`) and invalidate its range.
        let cyclic: [u32; 2] = [0x3863_0001, 0x4200_fffc];
        mem2.add_readonly_region(
            0x2000,
            cyclic.iter().flat_map(|w| w.to_be_bytes()).collect(),
        );
        let tok2_new = mem2.instruction_cache_token(0x2000).unwrap();
        mgr2.invalidate_range(0x2000, 8);
        for _ in 0..2 {
            mgr2.observe_block(&mut mem2, 0x2000, tok2_new, &cyclic, 0x2000, Some(2), false);
        }
        assert_eq!(mgr2.stats().regions_queued, 1);
        let _ = mgr2.take_pending_compiles();

        // Also verify `invalidate_all` clears declined state on another declined slot.
        let mut mgr3 = WasmJitManager::new(WasmJitConfig {
            hot_threshold: 2,
            max_pending: 4,
        });
        let mut mem3 = PpcSectionMem::new();
        mem3.add_readonly_region(
            0x3000,
            acyclic.iter().flat_map(|w| w.to_be_bytes()).collect(),
        );
        let tok3 = mem3.instruction_cache_token(0x3000).unwrap();
        for _ in 0..8 {
            mgr3.observe_block(&mut mem3, 0x3000, tok3, &acyclic, 0x3008, None, false);
        }
        assert_eq!(mgr3.stats().regions_queued, 0);
        mem3.add_readonly_region(
            0x3000,
            cyclic.iter().flat_map(|w| w.to_be_bytes()).collect(),
        );
        let tok3_new = mem3.instruction_cache_token(0x3000).unwrap();
        mgr3.invalidate_all();
        for _ in 0..2 {
            mgr3.observe_block(&mut mem3, 0x3000, tok3_new, &cyclic, 0x3000, Some(2), false);
        }
        assert_eq!(mgr3.stats().regions_queued, 1);
    }
}
