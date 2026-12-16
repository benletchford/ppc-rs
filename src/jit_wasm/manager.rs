//! Asynchronous WebAssembly region compilation, stale-result invalidation, and
//! dispatch lifecycle.
//!
//! Shares region discovery (`build_region`), code-version validation
//! (`region_blocks_current`), and run-loop boundary checks (`region_clear`)
//! with the native Cranelift JIT via [`crate::jit_region`].

use std::collections::HashMap;

use super::abi::{WASM_STOPPED, WasmCpuState, WasmExecCtx};
use super::emit::compile_region;
use crate::jit_region::{self, BuiltRegion};
use crate::{PpcAlignmentPolicy, PpcCpu, PpcMemory};

const DEFAULT_WASM_HOT_THRESHOLD: u32 = 64;
const DEFAULT_WASM_MAX_PENDING: usize = 8;
const COVERED_HOT_FACTOR: u32 = 8;

/// Configuration for [`WasmJitManager`].
#[derive(Debug, Clone)]
pub struct WasmJitConfig {
    /// Dynamic outgoing-edge observations before a block forms a WebAssembly
    /// region and queues asynchronous compilation. `u32::MAX` disables
    /// automatic region queueing.
    pub hot_threshold: u32,
    /// Maximum number of concurrent in-flight WebAssembly compilations.
    pub max_pending: usize,
}

impl Default for WasmJitConfig {
    fn default() -> Self {
        Self {
            hot_threshold: DEFAULT_WASM_HOT_THRESHOLD,
            max_pending: DEFAULT_WASM_MAX_PENDING,
        }
    }
}

/// Counters describing WebAssembly JIT activity.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WasmJitStats {
    /// Regions queued for asynchronous WebAssembly compilation.
    pub regions_queued: u64,
    /// Regions successfully compiled to WebAssembly bytecode.
    pub regions_compiled: u64,
    /// Compiled regions installed after passing pre-install validation.
    pub regions_installed: u64,
    /// Regions declined during bytecode emission.
    pub regions_declined: u64,
    /// Asynchronous compilation results discarded because code, epoch, or
    /// alignment policy changed before installation.
    pub stale_discarded: u64,
    /// Previously installed regions dropped after code invalidation or policy
    /// change.
    pub regions_invalidated: u64,
    /// Dispatched WebAssembly region executions.
    pub region_runs: u64,
    /// Guest PowerPC instructions retired by WebAssembly regions.
    pub region_instructions: u64,
}

/// Opaque host handle identifying an instantiated WebAssembly region module
/// (for example, an index into a JavaScript array of instances in a Web Worker).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WasmRegionHandle(pub u32);

/// One asynchronously compiling WebAssembly region handed to the host runtime.
#[derive(Debug, Clone)]
pub struct WasmCompileJob {
    pub id: u64,
    pub entry_pc: u32,
    pub epoch: u64,
    pub emulate_data: bool,
    pub wasm_bytes: Vec<u8>,
}

/// Outcome of [`WasmJitManager::complete_compile`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WasmInstallOutcome {
    /// Code and policy are still current; `handle` is now active at `entry_pc`.
    Installed {
        entry_pc: u32,
        handle: WasmRegionHandle,
        replaced: Option<WasmRegionHandle>,
    },
    /// Code, epoch, or alignment policy changed before installation (or the
    /// job was explicitly invalidated); the host must discard `handle`.
    DiscardedStale,
    /// Unknown or already-completed job id; the host must discard `handle`.
    UnknownJob,
}

/// Validated region entry ready to dispatch at the current `pc`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WasmDispatch {
    pub handle: WasmRegionHandle,
    pub epoch: u64,
    pub entry_len: u32,
}

#[derive(Debug, Clone)]
struct BlockProfile {
    pc: u32,
    len: u32,
    token: u64,
    epoch: u64,
    words: Vec<u32>,
    /// Recent outgoing successors `(pc, len)`, newest first.
    links: [(u32, u32); 2],
    /// Observed outgoing edges `(target_pc, count)`.
    edges: [(u32, u32); 2],
    covered: bool,
}

#[derive(Debug, Clone)]
struct PendingRegion {
    entry_pc: u32,
    emulate_data: bool,
    lo: u32,
    hi: u32,
    spans: Vec<(u32, u32)>,
    blocks: Vec<(u32, u64, Vec<u32>)>,
    entry_len: u32,
    invalidated: bool,
}

#[derive(Debug, Clone)]
struct InstalledRegion {
    handle: WasmRegionHandle,
    epoch: u64,
    emulate_data: bool,
    lo: u32,
    hi: u32,
    spans: Vec<(u32, u32)>,
    blocks: Vec<(u32, u64, Vec<u32>)>,
    entry_len: u32,
}

#[derive(Debug, Clone, Copy)]
struct ObservedBlock {
    pc: u32,
    len: u32,
    time_base: u64,
}

/// Manages hot-region discovery, asynchronous WebAssembly compilation jobs,
/// pre-install stale-result invalidation, and dispatch of installed regions.
#[derive(Debug, Clone)]
pub struct WasmJitManager {
    config: WasmJitConfig,
    stats: WasmJitStats,
    next_job_id: u64,
    blocks: HashMap<u32, BlockProfile>,
    pending: HashMap<u64, PendingRegion>,
    pending_by_entry: HashMap<u32, u64>,
    ready_jobs: Vec<WasmCompileJob>,
    installed: HashMap<u32, InstalledRegion>,
    retired_handles: Vec<WasmRegionHandle>,
    last_observed: Option<ObservedBlock>,
    skip_pc_once: Option<u32>,
}

impl Default for WasmJitManager {
    fn default() -> Self {
        Self::new(WasmJitConfig::default())
    }
}

impl WasmJitManager {
    pub fn new(config: WasmJitConfig) -> Self {
        Self {
            config,
            stats: WasmJitStats::default(),
            next_job_id: 1,
            blocks: HashMap::new(),
            pending: HashMap::new(),
            pending_by_entry: HashMap::new(),
            ready_jobs: Vec::new(),
            installed: HashMap::new(),
            retired_handles: Vec::new(),
            last_observed: None,
            skip_pc_once: None,
        }
    }

    pub fn config(&self) -> &WasmJitConfig {
        &self.config
    }

    pub fn stats(&self) -> WasmJitStats {
        self.stats
    }

    /// Number of compilations currently awaiting [`Self::complete_compile`].
    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }

    /// Number of currently installed WebAssembly regions.
    pub fn installed_count(&self) -> usize {
        self.installed.len()
    }

    /// Drain newly emitted WebAssembly compilation jobs for the host to compile
    /// asynchronously (for example with `WebAssembly.compile(job.wasm_bytes)`).
    pub fn take_pending_compiles(&mut self) -> Vec<WasmCompileJob> {
        std::mem::take(&mut self.ready_jobs)
    }

    /// Drain handles of previously installed regions that were invalidated or
    /// replaced, so the host can release their JS/Wasm references.
    pub fn take_retired_handles(&mut self) -> Vec<WasmRegionHandle> {
        std::mem::take(&mut self.retired_handles)
    }

    /// Explicitly invalidate all installed and in-flight regions (for example
    /// on guest cache flush or code remapping). Any in-flight compilation will
    /// return [`WasmInstallOutcome::DiscardedStale`] when it completes.
    pub fn invalidate_all(&mut self) {
        for pending in self.pending.values_mut() {
            pending.invalidated = true;
        }
        let old = std::mem::take(&mut self.installed);
        for (_, region) in old {
            self.retired_handles.push(region.handle);
            self.stats.regions_invalidated += 1;
        }
        self.last_observed = None;
    }

    /// Explicitly invalidate any installed or in-flight region overlapping
    /// guest address range `[start, start.saturating_add(len))`.
    pub fn invalidate_range(&mut self, start: u32, len: u32) {
        if len == 0 {
            return;
        }
        let end = start.saturating_add(len);
        let overlaps = |lo: u32, hi: u32, spans: &[(u32, u32)]| {
            start < hi && end > lo && spans.iter().any(|&(s_lo, s_hi)| start < s_hi && end > s_lo)
        };
        for pending in self.pending.values_mut() {
            if overlaps(pending.lo, pending.hi, &pending.spans) {
                pending.invalidated = true;
            }
        }
        let mut stale_entries = Vec::new();
        for (&entry_pc, region) in &self.installed {
            if overlaps(region.lo, region.hi, &region.spans) {
                stale_entries.push(entry_pc);
            }
        }
        for entry_pc in stale_entries {
            if let Some(region) = self.installed.remove(&entry_pc) {
                self.retired_handles.push(region.handle);
                self.stats.regions_invalidated += 1;
            }
        }
        self.last_observed = None;
    }

    /// Record a basic block and an observed outgoing edge `start_pc -> next_pc`.
    /// When the edge reaches `config.hot_threshold`, queues an asynchronous
    /// WebAssembly region compilation via the shared `jit_region::build_region`.
    #[allow(clippy::too_many_arguments)]
    pub fn observe_block<M: PpcMemory + ?Sized>(
        &mut self,
        mem: &mut M,
        start_pc: u32,
        token: u64,
        words: &[u32],
        next_pc: u32,
        next_len: Option<u32>,
        emulate_data: bool,
    ) {
        if words.is_empty() {
            return;
        }
        let epoch = mem.code_epoch().unwrap_or(0);
        self.record_block(start_pc, token, epoch, words);
        let next_len = next_len.or_else(|| self.blocks.get(&next_pc).map(|b| b.len));
        self.record_edge_and_maybe_queue(mem, start_pc, next_pc, next_len, emulate_data);
    }

    /// Attempt to validate and install a finished asynchronous compilation.
    ///
    /// Revalidates alignment policy, explicit invalidation flags, `code_epoch`,
    /// and every block's instruction words against `mem` before installing.
    /// If anything changed while compiling, returns
    /// [`WasmInstallOutcome::DiscardedStale`] and increments
    /// `stats.stale_discarded`.
    pub fn complete_compile<M: PpcMemory + ?Sized>(
        &mut self,
        job_id: u64,
        handle: WasmRegionHandle,
        mem: &mut M,
        current_emulate_data: bool,
    ) -> WasmInstallOutcome {
        let Some(mut pending) = self.pending.remove(&job_id) else {
            return WasmInstallOutcome::UnknownJob;
        };
        if self.pending_by_entry.get(&pending.entry_pc) == Some(&job_id) {
            self.pending_by_entry.remove(&pending.entry_pc);
        }

        let current_epoch = mem.code_epoch().unwrap_or(0);
        let valid = !pending.invalidated
            && pending.emulate_data == current_emulate_data
            && current_epoch != 0
            && jit_region::region_blocks_current(mem, &mut pending.blocks, current_epoch)
            && mem.code_epoch().unwrap_or(0) == current_epoch;

        if !valid {
            self.stats.stale_discarded += 1;
            if let Some(entry) = self.blocks.get_mut(&pending.entry_pc) {
                entry.covered = false;
                entry.edges = [(0, 0); 2];
            }
            return WasmInstallOutcome::DiscardedStale;
        }

        let entry_pc = pending.entry_pc;
        let replaced = self
            .installed
            .insert(
                entry_pc,
                InstalledRegion {
                    handle,
                    epoch: current_epoch,
                    emulate_data: current_emulate_data,
                    lo: pending.lo,
                    hi: pending.hi,
                    spans: pending.spans,
                    blocks: pending.blocks,
                    entry_len: pending.entry_len,
                },
            )
            .map(|old| {
                self.retired_handles.push(old.handle);
                old.handle
            });
        self.stats.regions_installed += 1;
        WasmInstallOutcome::Installed {
            entry_pc,
            handle,
            replaced,
        }
    }

    /// Look up an installed, current, boundary-clear region at `pc`.
    ///
    /// If `code_epoch` moved since the region was validated, revalidates every
    /// block via `jit_region::region_blocks_current`; drops the region and
    /// increments `stats.regions_invalidated` if any block changed.
    #[allow(clippy::too_many_arguments)]
    pub fn lookup_dispatch<M: PpcMemory + ?Sized>(
        &mut self,
        pc: u32,
        mem: &mut M,
        halt_pc: u32,
        trap_base: u32,
        import_count: u32,
        return_pc: Option<u32>,
        current_emulate_data: bool,
    ) -> Option<WasmDispatch> {
        let epoch0 = mem.code_epoch().unwrap_or(0);
        let needs_drop = {
            let region = self.installed.get_mut(&pc)?;
            if region.emulate_data != current_emulate_data || epoch0 == 0 {
                true
            } else if region.epoch != epoch0 {
                let current = jit_region::region_blocks_current(mem, &mut region.blocks, epoch0)
                    && mem.code_epoch().unwrap_or(0) == epoch0;
                if current {
                    region.epoch = epoch0;
                    false
                } else {
                    true
                }
            } else {
                false
            }
        };
        if needs_drop {
            if let Some(old) = self.installed.remove(&pc) {
                self.retired_handles.push(old.handle);
                self.stats.regions_invalidated += 1;
            }
            if let Some(entry) = self.blocks.get_mut(&pc) {
                entry.covered = false;
                entry.edges = [(0, 0); 2];
            }
            return None;
        }
        let region = self.installed.get(&pc)?;
        if !jit_region::region_clear(
            region.lo,
            region.hi,
            &region.spans,
            halt_pc,
            trap_base,
            import_count,
            return_pc,
        ) {
            return None;
        }
        Some(WasmDispatch {
            handle: region.handle,
            epoch: region.epoch,
            entry_len: region.entry_len,
        })
    }

    /// Trace hook compatible with
    /// [`PpcCpu::run_with_imports_and_cycle_handler_and_trace`].
    ///
    /// - Profiles executed basic-block edges and queues hot regions for
    ///   asynchronous WebAssembly compilation while the interpreter keeps
    ///   running.
    /// - Dispatches installed, current, boundary-clear WebAssembly regions via
    ///   `run_region` and applies updated architectural state back to `cpu`.
    /// - If a region stops mid-execution due to a fault/exception, applies the
    ///   exact completed prefix and returns so `PpcCpu` surfaces the exact
    ///   `PpcRunResult` on the next instruction.
    #[allow(clippy::too_many_arguments)]
    pub fn trace_hook<M, Run>(
        &mut self,
        cpu: &mut PpcCpu,
        mem: &mut M,
        remaining: u64,
        halt_pc: u32,
        trap_base: u32,
        import_count: u32,
        run_region: Run,
    ) -> Option<u64>
    where
        M: PpcMemory + ?Sized,
        Run: FnOnce(WasmRegionHandle, &mut WasmCpuState, &mut WasmExecCtx, &mut M) -> u32,
    {
        let emulate_data = cpu.alignment_policy == PpcAlignmentPolicy::EmulateData;
        let pc = cpu.pc;

        // First scan/cache the incoming block if not yet known under current epoch
        // so edge links from `last_observed -> pc` have `pc`'s length ready.
        let current_len = self.ensure_block_profiled(mem, pc, import_count);

        if let Some(prev) = self.last_observed.take()
            && cpu.time_base() == prev.time_base.wrapping_add(u64::from(prev.len))
        {
            self.record_edge_and_maybe_queue(mem, prev.pc, pc, current_len, emulate_data);
        }

        if self.skip_pc_once.take() == Some(pc) {
            return None;
        }

        if let Some(dispatch) = self.lookup_dispatch(
            pc,
            mem,
            halt_pc,
            trap_base,
            import_count,
            None,
            emulate_data,
        ) && remaining >= u64::from(dispatch.entry_len)
        {
            let mut state = WasmCpuState::from_cpu(cpu);
            let mut ctx = WasmExecCtx::new(remaining, 0, dispatch.epoch);
            let raw = run_region(dispatch.handle, &mut state, &mut ctx, mem);
            let stopped = (raw & WASM_STOPPED) != 0;
            let completed = u64::from(raw & !WASM_STOPPED);
            if stopped {
                if completed == 0 {
                    return None;
                }
                self.skip_pc_once = Some(state.pc());
            } else if completed == 0 {
                return None;
            }
            state.apply_to_cpu(cpu);
            self.stats.region_runs += 1;
            self.stats.region_instructions += completed;
            return Some(completed);
        }

        if let Some(len) = current_len {
            self.last_observed = Some(ObservedBlock {
                pc,
                len,
                time_base: cpu.time_base(),
            });
        }
        None
    }

    fn ensure_block_profiled<M: PpcMemory + ?Sized>(
        &mut self,
        mem: &mut M,
        pc: u32,
        import_count: u32,
    ) -> Option<u32> {
        let epoch0 = mem.code_epoch().unwrap_or(0);
        if epoch0 != 0
            && let Some(existing) = self.blocks.get(&pc)
            && existing.epoch == epoch0
        {
            return Some(existing.len);
        }
        let (token, epoch, words) = PpcCpu::scan_basic_block(mem, pc, import_count)?;
        let len = words.len() as u32;
        self.record_block(pc, token, epoch, &words);
        Some(len)
    }

    fn record_block(&mut self, start_pc: u32, token: u64, epoch: u64, words: &[u32]) {
        let len = words.len() as u32;
        if let Some(existing) = self.blocks.get_mut(&start_pc) {
            if existing.len == len && existing.words.as_slice() == words {
                existing.token = token;
                existing.epoch = epoch;
                return;
            }
            *existing = BlockProfile {
                pc: start_pc,
                len,
                token,
                epoch,
                words: words.to_vec(),
                links: [(0, 0); 2],
                edges: [(0, 0); 2],
                covered: false,
            };
            return;
        }
        self.blocks.insert(
            start_pc,
            BlockProfile {
                pc: start_pc,
                len,
                token,
                epoch,
                words: words.to_vec(),
                links: [(0, 0); 2],
                edges: [(0, 0); 2],
                covered: false,
            },
        );
    }

    fn record_edge_and_maybe_queue<M: PpcMemory + ?Sized>(
        &mut self,
        mem: &mut M,
        from_pc: u32,
        to_pc: u32,
        to_len: Option<u32>,
        emulate_data: bool,
    ) {
        let hot_threshold = self.config.hot_threshold;
        let should_queue = {
            let Some(slot) = self.blocks.get_mut(&from_pc) else {
                return;
            };
            if let Some(len) = to_len
                && len > 0
            {
                if slot.links[0].0 == to_pc {
                    slot.links[0].1 = len;
                } else {
                    slot.links[1] = slot.links[0];
                    slot.links[0] = (to_pc, len);
                }
            }

            let edge = if let Some(edge) = slot
                .edges
                .iter_mut()
                .find(|edge| edge.1 != 0 && edge.0 == to_pc)
            {
                edge
            } else {
                let replace = usize::from(slot.edges[1].1 < slot.edges[0].1);
                slot.edges[replace] = (to_pc, 0);
                &mut slot.edges[replace]
            };
            edge.1 = edge.1.saturating_add(1);
            let trigger = if hot_threshold == u32::MAX {
                0
            } else if slot.covered {
                hot_threshold.saturating_mul(COVERED_HOT_FACTOR).max(1)
            } else {
                hot_threshold.max(1)
            };
            trigger != 0 && edge.1 >= trigger
        };

        if should_queue
            && !self.installed.contains_key(&from_pc)
            && !self.pending_by_entry.contains_key(&from_pc)
            && self.pending.len() < self.config.max_pending
        {
            self.try_queue_region(mem, from_pc, emulate_data);
        }
    }

    fn try_queue_region<M: PpcMemory + ?Sized>(
        &mut self,
        mem: &mut M,
        root_pc: u32,
        emulate_data: bool,
    ) {
        let epoch0 = mem.code_epoch().unwrap_or(0);
        if epoch0 == 0 {
            if let Some(slot) = self.blocks.get_mut(&root_pc) {
                slot.edges = [(0, 0); 2];
            }
            return;
        }
        let current = |blocks: &HashMap<u32, BlockProfile>, mem: &mut M, pc: u32| {
            let slot = blocks.get(&pc)?;
            let token = jit_region::words_current(mem, slot.pc, slot.token, &slot.words)?;
            Some((token, slot.words.clone()))
        };
        let Some((root_token, root_words)) = current(&self.blocks, mem, root_pc) else {
            if let Some(slot) = self.blocks.get_mut(&root_pc) {
                slot.edges = [(0, 0); 2];
            }
            return;
        };

        let built: Option<BuiltRegion<u32>> = jit_region::build_region(
            root_pc,
            root_pc,
            root_token,
            root_words,
            |pc| {
                let slot = self.blocks.get(&pc)?;
                let dominant = slot
                    .edges
                    .iter()
                    .filter(|edge| edge.1 > 0)
                    .max_by_key(|edge| edge.1)?;
                slot.links.into_iter().find_map(|(link_pc, link_len)| {
                    if link_len == 0 || link_pc != dominant.0 {
                        return None;
                    }
                    let target = self.blocks.get(&link_pc)?;
                    (target.len == link_len).then_some((link_pc, link_pc, link_len))
                })
            },
            |pc, emit| {
                if let Some(slot) = self.blocks.get(&pc) {
                    for (link_pc, link_len) in slot.links {
                        emit(link_pc, link_len);
                    }
                }
            },
            |pc, mem| current(&self.blocks, mem, pc),
            mem,
        );

        let Some(built) = built else {
            if let Some(slot) = self.blocks.get_mut(&root_pc) {
                slot.edges = [(0, 0); 2];
            }
            return;
        };

        // Ensure code_epoch did not move while scanning the region's blocks.
        if mem.code_epoch().unwrap_or(0) != epoch0 {
            if let Some(slot) = self.blocks.get_mut(&root_pc) {
                slot.edges = [(0, 0); 2];
            }
            return;
        }

        for &pc in &built.keys {
            if let Some(slot) = self.blocks.get_mut(&pc) {
                slot.covered = true;
                slot.edges = [(0, 0); 2];
            }
        }

        let Some(wasm_bytes) = compile_region(&built.spec, emulate_data) else {
            self.stats.regions_declined += 1;
            return;
        };

        let entry_len = built.spec[0].1.len() as u32;
        let id = self.next_job_id;
        self.next_job_id += 1;
        self.stats.regions_queued += 1;
        self.stats.regions_compiled += 1;

        self.pending.insert(
            id,
            PendingRegion {
                entry_pc: root_pc,
                emulate_data,
                lo: built.lo,
                hi: built.hi,
                spans: built.spans,
                blocks: built.blocks,
                entry_len,
                invalidated: false,
            },
        );
        self.pending_by_entry.insert(root_pc, id);
        self.ready_jobs.push(WasmCompileJob {
            id,
            entry_pc: root_pc,
            epoch: epoch0,
            emulate_data,
            wasm_bytes,
        });
    }
}
