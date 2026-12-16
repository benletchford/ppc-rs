//! Opt-in WebAssembly region JIT backend (cargo feature `jit-wasm`).
//!
//! Shares hot-region discovery and code-version validation with the native
//! Cranelift JIT via `crate::jit_region`, emits standalone WebAssembly modules
//! via `wasm-encoder`, and manages asynchronous compilation with pre-install
//! stale-result invalidation so host Web Workers can compile regions with
//! `WebAssembly.compile` while the interpreter keeps running.

mod abi;
mod emit;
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
                mgr.trace_hook(cpu, mem, rem, halt, trap, imp, |_, _, _, _| {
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
                mgr.trace_hook(cpu, mem, rem, halt, trap, imp, |_, _, _, _| {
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
                mgr.trace_hook(cpu, mem, rem, halt, trap, imp, |_, _, _, _| {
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
                mgr.trace_hook(cpu, mem, rem, halt, trap, imp, |_, _, _, _| {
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
}
