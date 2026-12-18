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
use crate::{PPC_BASIC_BLOCK_MAX_INSTRUCTIONS, PpcAlignmentPolicy, PpcCpu, PpcMemory};

const DEFAULT_WASM_HOT_THRESHOLD: u32 = 64;
const DEFAULT_WASM_MAX_PENDING: usize = 32;
const COVERED_HOT_FACTOR: u32 = 8;

/// L1-resident direct-mapped filter for installed region entry PCs
/// (8,192 × 4 B = 32 KiB, allocated lazily when the first region installs).
const INSTALLED_FILTER_ENTRIES: usize = 1 << 13;
const INSTALLED_FILTER_MASK: usize = INSTALLED_FILTER_ENTRIES - 1;
const FILTER_EMPTY: u32 = 0;
const FILTER_COLLISION: u32 = 1;

/// Compact direct-mapped edge profiler table (16,384 × 20 B = 320 KiB,
/// allocated lazily on first profiled block).
const PROFILE_TABLE_ENTRIES: usize = 1 << 14;
const PROFILE_TABLE_MASK: usize = PROFILE_TABLE_ENTRIES - 1;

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

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum ProfileState {
    #[default]
    Counting,
    Covered,
    Declined,
}

#[derive(Debug, Clone, Copy, Default)]
struct ProfileSlot {
    pc: u32,
    edge_pc: [u32; 2],
    edge_cnt: [u16; 2],
    len: u8,
    state: ProfileState,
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
    time_base: u64,
}

/// Manages hot-region discovery, asynchronous WebAssembly compilation jobs,
/// pre-install stale-result invalidation, and dispatch of installed regions.
#[derive(Debug, Clone)]
pub struct WasmJitManager {
    config: WasmJitConfig,
    stats: WasmJitStats,
    next_job_id: u64,
    profile: Vec<ProfileSlot>,
    installed_filter: Vec<u32>,
    installed: HashMap<u32, InstalledRegion>,
    pending: HashMap<u64, PendingRegion>,
    pending_by_entry: HashMap<u32, u64>,
    ready_jobs: Vec<WasmCompileJob>,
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
            profile: Vec::new(),
            installed_filter: Vec::new(),
            installed: HashMap::new(),
            pending: HashMap::new(),
            pending_by_entry: HashMap::new(),
            ready_jobs: Vec::new(),
            retired_handles: Vec::new(),
            last_observed: None,
            skip_pc_once: None,
        }
    }

    #[inline]
    fn profile_index(pc: u32) -> usize {
        (((pc >> 2) ^ (pc >> 16)) as usize) & PROFILE_TABLE_MASK
    }

    #[inline]
    fn filter_index(pc: u32) -> usize {
        (((pc >> 2) ^ (pc >> 15)) as usize) & INSTALLED_FILTER_MASK
    }

    #[inline]
    fn filter_tag(pc: u32) -> u32 {
        // Valid PowerPC instruction addresses are 4-byte aligned, so `pc | 2`
        // never collides with `FILTER_EMPTY` (0) or `FILTER_COLLISION` (1).
        pc | 2
    }

    #[inline]
    fn ensure_profile(&mut self) {
        if self.profile.is_empty() {
            self.profile = vec![ProfileSlot::default(); PROFILE_TABLE_ENTRIES];
        }
    }

    fn record_installed_filter(&mut self, entry_pc: u32) {
        if self.installed_filter.is_empty() {
            self.installed_filter = vec![FILTER_EMPTY; INSTALLED_FILTER_ENTRIES];
        }
        let idx = Self::filter_index(entry_pc);
        let tag = Self::filter_tag(entry_pc);
        let slot = &mut self.installed_filter[idx];
        if *slot == FILTER_EMPTY || *slot == tag {
            *slot = tag;
        } else {
            *slot = FILTER_COLLISION;
        }
    }

    fn rebuild_installed_filter(&mut self) {
        if self.installed_filter.is_empty() {
            return;
        }
        self.installed_filter.fill(FILTER_EMPTY);
        for &entry_pc in self.installed.keys() {
            let idx = Self::filter_index(entry_pc);
            let tag = Self::filter_tag(entry_pc);
            let slot = &mut self.installed_filter[idx];
            if *slot == FILTER_EMPTY || *slot == tag {
                *slot = tag;
            } else {
                *slot = FILTER_COLLISION;
            }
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
        for (_, old) in self.installed.drain() {
            self.retired_handles.push(old.handle);
            self.stats.regions_invalidated += 1;
        }
        if !self.installed_filter.is_empty() {
            self.installed_filter.fill(FILTER_EMPTY);
        }
        for slot in &mut self.profile {
            if slot.state != ProfileState::Counting {
                slot.state = ProfileState::Counting;
                slot.edge_cnt = [0; 2];
            }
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
        let mut removed_any = false;
        self.installed.retain(|_, region| {
            if overlaps(region.lo, region.hi, &region.spans) {
                self.retired_handles.push(region.handle);
                self.stats.regions_invalidated += 1;
                removed_any = true;
                false
            } else {
                true
            }
        });
        if removed_any {
            self.rebuild_installed_filter();
        }
        for slot in &mut self.profile {
            if slot.state != ProfileState::Counting {
                let slot_hi = slot.pc.saturating_add(u32::from(slot.len) * 4);
                if start < slot_hi && end > slot.pc {
                    slot.state = ProfileState::Counting;
                    slot.edge_cnt = [0; 2];
                }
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
        _token: u64,
        words: &[u32],
        next_pc: u32,
        next_len: Option<u32>,
        emulate_data: bool,
    ) {
        if words.is_empty() || words.len() > PPC_BASIC_BLOCK_MAX_INSTRUCTIONS {
            return;
        }
        self.ensure_profile();
        if let Some(len) = next_len
            && len > 0
            && len <= PPC_BASIC_BLOCK_MAX_INSTRUCTIONS as u32
        {
            let next_idx = Self::profile_index(next_pc);
            let next_slot = &mut self.profile[next_idx];
            if next_slot.pc != next_pc || next_slot.len == 0 {
                *next_slot = ProfileSlot {
                    pc: next_pc,
                    edge_pc: [0; 2],
                    edge_cnt: [0; 2],
                    len: len as u8,
                    state: ProfileState::Counting,
                };
            }
        }
        self.record_edge_and_maybe_queue(
            mem,
            start_pc,
            words.len() as u8,
            next_pc,
            0,
            emulate_data,
        );
    }

    /// Release a failed or cancelled compile without installing a handle.
    /// Late completions return [`WasmInstallOutcome::UnknownJob`].
    pub fn cancel_compile(&mut self, job_id: u64) -> bool {
        let Some(job) = self.pending.remove(&job_id) else {
            return false;
        };
        if self.pending_by_entry.get(&job.entry_pc) == Some(&job_id) {
            self.pending_by_entry.remove(&job.entry_pc);
        }
        self.ready_jobs.retain(|job| job.id != job_id);
        true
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

        let entry_pc = pending.entry_pc;
        if !valid {
            self.stats.stale_discarded += 1;
            if let Some(slot) = self.profile.get_mut(Self::profile_index(entry_pc))
                && slot.pc == entry_pc
            {
                slot.state = ProfileState::Counting;
                slot.edge_cnt = [0; 2];
            }
            return WasmInstallOutcome::DiscardedStale;
        }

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
        self.record_installed_filter(entry_pc);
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
        if self.installed.is_empty() || (pc & 3) != 0 {
            return None;
        }
        let filter_tag = self.installed_filter[Self::filter_index(pc)];
        if filter_tag != Self::filter_tag(pc) && filter_tag != FILTER_COLLISION {
            return None;
        }
        self.lookup_dispatch_hit(
            pc,
            mem,
            halt_pc,
            trap_base,
            import_count,
            return_pc,
            current_emulate_data,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn lookup_dispatch_hit<M: PpcMemory + ?Sized>(
        &mut self,
        pc: u32,
        mem: &mut M,
        halt_pc: u32,
        trap_base: u32,
        import_count: u32,
        return_pc: Option<u32>,
        current_emulate_data: bool,
    ) -> Option<WasmDispatch> {
        let region = self.installed.get_mut(&pc)?;
        let epoch0 = mem.code_epoch().unwrap_or(0);
        let needs_drop = if region.emulate_data != current_emulate_data || epoch0 == 0 {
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
        };
        if needs_drop {
            if let Some(old) = self.installed.remove(&pc) {
                self.retired_handles.push(old.handle);
                self.stats.regions_invalidated += 1;
            }
            self.rebuild_installed_filter();
            if let Some(slot) = self.profile.get_mut(Self::profile_index(pc))
                && slot.pc == pc
            {
                slot.state = ProfileState::Counting;
                slot.edge_cnt = [0; 2];
            }
            return None;
        }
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
    /// - Profiles executed basic-block edges using `PpcCpu`'s already-populated
    ///   basic-block cache (zero duplicate guest memory scans on cold code) and
    ///   queues hot regions for asynchronous WebAssembly compilation while the
    ///   interpreter keeps running.
    /// - Dispatches and chains installed, current, boundary-clear WebAssembly
    ///   regions via `run_region` and applies updated architectural state back
    ///   to `cpu`.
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
        mut run_region: Run,
    ) -> Option<u64>
    where
        M: PpcMemory + ?Sized,
        Run: FnMut(
            WasmRegionHandle,
            &mut WasmCpuState,
            &mut WasmExecCtx,
            &mut PpcCpu,
            &mut M,
        ) -> u32,
    {
        let pc = cpu.pc;
        let emulate_data = cpu.alignment_policy == PpcAlignmentPolicy::EmulateData;

        // Fast dispatch check: single L1-resident filter load on cold blocks.
        let skip = self.skip_pc_once.is_some() && self.skip_pc_once.take() == Some(pc);
        if !skip
            && !self.installed.is_empty()
            && let Some(first) = self.lookup_dispatch(
                pc,
                mem,
                halt_pc,
                trap_base,
                import_count,
                None,
                emulate_data,
            )
            && remaining >= u64::from(first.entry_len)
        {
            self.last_observed = None;
            let mut state = WasmCpuState::from_cpu(cpu);
            let mut ctx = WasmExecCtx::new(remaining, 0, first.epoch);
            let mut dispatch = first;
            let mut total = 0u64;
            let mut runs = 0u64;
            loop {
                ctx.set_budget(remaining - total);
                ctx.set_epoch(dispatch.epoch);
                ctx.set_called_memory(false);
                let raw = run_region(dispatch.handle, &mut state, &mut ctx, cpu, mem);
                let stopped = (raw & WASM_STOPPED) != 0;
                let completed = u64::from(raw & !WASM_STOPPED);
                if completed > 0 {
                    total += completed;
                    runs += 1;
                }
                if stopped {
                    if total == 0 {
                        return None;
                    }
                    self.skip_pc_once = Some(state.pc());
                    break;
                }
                if completed == 0 || total >= remaining {
                    break;
                }
                let next_pc = state.pc();
                if (next_pc & 3) != 0
                    || next_pc == halt_pc
                    || (import_count > 0
                        && u64::from(next_pc.wrapping_sub(trap_base)) < u64::from(import_count) * 4)
                {
                    break;
                }
                let Some(next) = self.lookup_dispatch(
                    next_pc,
                    mem,
                    halt_pc,
                    trap_base,
                    import_count,
                    None,
                    emulate_data,
                ) else {
                    break;
                };
                if remaining - total < u64::from(next.entry_len) {
                    break;
                }
                dispatch = next;
            }
            if total == 0 {
                return None;
            }
            state.apply_to_cpu(cpu);
            self.stats.region_runs += runs;
            self.stats.region_instructions += total;
            return Some(total);
        }

        // Interpreter profiling path: reuse `PpcCpu`'s just-populated basic
        // block length (zero duplicate guest memory reads or epoch checks).
        let tb = cpu.time_base();
        if let Some(prev) = self.last_observed.take()
            && let Some(prev_len) = cpu.cached_basic_block_len(prev.pc)
            && prev_len > 0
            && tb == prev.time_base.wrapping_add(u64::from(prev_len))
        {
            self.ensure_profile();
            self.record_edge_and_maybe_queue(
                mem,
                prev.pc,
                prev_len,
                pc,
                import_count,
                emulate_data,
            );
        }

        self.last_observed = Some(ObservedBlock { pc, time_base: tb });
        None
    }

    #[inline]
    fn record_edge_and_maybe_queue<M: PpcMemory + ?Sized>(
        &mut self,
        mem: &mut M,
        from_pc: u32,
        from_len: u8,
        to_pc: u32,
        import_count: u32,
        emulate_data: bool,
    ) {
        let hot_threshold = self.config.hot_threshold;
        let from_index = Self::profile_index(from_pc);
        let slot = &mut self.profile[from_index];
        if slot.pc != from_pc {
            *slot = ProfileSlot {
                pc: from_pc,
                edge_pc: [to_pc, 0],
                edge_cnt: [1, 0],
                len: from_len,
                state: ProfileState::Counting,
            };
            if hot_threshold > 1 {
                return;
            }
        } else {
            if slot.state == ProfileState::Declined {
                // Fast zero-write skip for stable declined (e.g. acyclic) heads;
                // re-arm only if a previously unseen outgoing edge appears or
                // the block length changed.
                if slot.len == from_len
                    && ((slot.edge_cnt[0] != 0 && slot.edge_pc[0] == to_pc)
                        || (slot.edge_cnt[1] != 0 && slot.edge_pc[1] == to_pc))
                {
                    return;
                }
                slot.state = ProfileState::Counting;
                slot.edge_cnt = [0; 2];
            }
            slot.len = from_len;
            let idx = if slot.edge_cnt[0] != 0 && slot.edge_pc[0] == to_pc {
                0
            } else if slot.edge_cnt[1] != 0 && slot.edge_pc[1] == to_pc {
                1
            } else {
                let replace = usize::from(slot.edge_cnt[1] < slot.edge_cnt[0]);
                slot.edge_pc[replace] = to_pc;
                slot.edge_cnt[replace] = 0;
                replace
            };
            slot.edge_cnt[idx] = slot.edge_cnt[idx].saturating_add(1);
            let count = u32::from(slot.edge_cnt[idx]);
            let trigger = if hot_threshold == u32::MAX {
                0
            } else if slot.state == ProfileState::Covered {
                hot_threshold.saturating_mul(COVERED_HOT_FACTOR).max(1)
            } else {
                hot_threshold.max(1)
            };
            if trigger == 0 || count < trigger {
                return;
            }
        }

        if self.pending.len() < self.config.max_pending
            && !self.installed.contains_key(&from_pc)
            && !self.pending_by_entry.contains_key(&from_pc)
        {
            self.try_queue_region(mem, from_pc, import_count, emulate_data);
        }
    }

    #[cold]
    #[inline(never)]
    fn try_queue_region<M: PpcMemory + ?Sized>(
        &mut self,
        mem: &mut M,
        root_pc: u32,
        import_count: u32,
        emulate_data: bool,
    ) {
        let root_index = Self::profile_index(root_pc);
        let epoch0 = mem.code_epoch().unwrap_or(0);
        if epoch0 == 0 {
            self.profile[root_index].edge_cnt = [0; 2];
            return;
        }
        let scan_block = |mem: &mut M, pc: u32| -> Option<(u64, Vec<u32>)> {
            let mut words = [0u32; PPC_BASIC_BLOCK_MAX_INSTRUCTIONS];
            let (token, _epoch, len) = PpcCpu::scan_basic_block(mem, pc, import_count, &mut words)?;
            Some((token, words[..usize::from(len)].to_vec()))
        };
        let Some((root_token, root_words)) = scan_block(mem, root_pc) else {
            self.profile[root_index].edge_cnt = [0; 2];
            return;
        };

        let built: Option<BuiltRegion<u32>> = jit_region::build_region(
            root_pc,
            root_pc,
            root_token,
            root_words,
            |block_pc, emit| {
                let slot = self.profile[Self::profile_index(block_pc)];
                if slot.pc != block_pc {
                    return;
                }
                // Follow all observed hot outgoing links (both arms of an
                // if/else diamond inside a loop!), ordered hottest-first so
                // dominant paths get priority under the 32-block cap.
                let mut order = [
                    (slot.edge_pc[0], slot.edge_cnt[0]),
                    (slot.edge_pc[1], slot.edge_cnt[1]),
                ];
                if order[1].1 > order[0].1 {
                    order.swap(0, 1);
                }
                for (edge_pc, count) in order {
                    if count == 0 {
                        continue;
                    }
                    let target = self.profile[Self::profile_index(edge_pc)];
                    if target.pc == edge_pc && target.len > 0 {
                        emit(edge_pc, edge_pc, u32::from(target.len));
                    }
                }
            },
            |block_pc, emit| {
                let slot = self.profile[Self::profile_index(block_pc)];
                if slot.pc != block_pc {
                    return;
                }
                for i in 0..2 {
                    if slot.edge_cnt[i] == 0 {
                        continue;
                    }
                    let edge_pc = slot.edge_pc[i];
                    let target = self.profile[Self::profile_index(edge_pc)];
                    if target.pc == edge_pc && target.len > 0 {
                        emit(edge_pc, u32::from(target.len));
                    }
                }
            },
            |block_pc, mem| scan_block(mem, block_pc),
            mem,
        );

        let Some(built) = built else {
            let root = &mut self.profile[root_index];
            root.state = ProfileState::Declined;
            root.edge_cnt = [
                u16::from(root.edge_cnt[0] != 0),
                u16::from(root.edge_cnt[1] != 0),
            ];
            return;
        };

        // WebAssembly region dispatch crosses a JS/Wasm boundary and copies
        // `WasmCpuState`, which only pays off when execution loops inside the
        // region. Skip acyclic straight-line fragments so hot helper stubs
        // stay in the interpreter's cached basic-block loop.
        if !region_has_cycle(&built.spec) {
            let root = &mut self.profile[root_index];
            root.state = ProfileState::Declined;
            root.edge_cnt = [
                u16::from(root.edge_cnt[0] != 0),
                u16::from(root.edge_cnt[1] != 0),
            ];
            return;
        }

        // Ensure code_epoch did not move while scanning the region's blocks.
        if mem.code_epoch().unwrap_or(0) != epoch0 {
            self.profile[root_index].edge_cnt = [0; 2];
            return;
        }

        let Some(wasm_bytes) = compile_region(&built.spec, emulate_data) else {
            let root = &mut self.profile[root_index];
            root.state = ProfileState::Declined;
            root.edge_cnt = [
                u16::from(root.edge_cnt[0] != 0),
                u16::from(root.edge_cnt[1] != 0),
            ];
            self.stats.regions_declined += 1;
            return;
        };

        for &block_pc in &built.keys {
            let slot = &mut self.profile[Self::profile_index(block_pc)];
            if slot.pc == block_pc {
                slot.state = ProfileState::Covered;
                slot.edge_cnt = [0; 2];
            }
        }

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

/// Returns `true` if the region's in-region CFG contains at least one cycle
/// (self-loop or multi-block loop).
fn region_has_cycle(spec: &jit_region::RegionSpec) -> bool {
    let n = spec.len().min(jit_region::REGION_MAX_BLOCKS);
    if n == 0 {
        return false;
    }
    let mut color = [0u8; jit_region::REGION_MAX_BLOCKS];
    let mut stack = [(0usize, 0usize); jit_region::REGION_MAX_BLOCKS];
    for start in 0..n {
        if color[start] != 0 {
            continue;
        }
        color[start] = 1;
        stack[0] = (start, 0);
        let mut sp = 1usize;
        while sp > 0 {
            let (node, edge_i) = stack[sp - 1];
            let succs = &spec[node].2;
            if edge_i < succs.len() {
                stack[sp - 1].1 = edge_i + 1;
                let next = succs[edge_i];
                if next < n {
                    if color[next] == 1 {
                        return true;
                    }
                    if color[next] == 0 {
                        color[next] = 1;
                        stack[sp] = (next, 0);
                        sp += 1;
                    }
                }
            } else {
                color[node] = 2;
                sp -= 1;
            }
        }
    }
    false
}
