//! Linear-memory ABI shared between the host and generated WebAssembly regions.
//!
//! All structures use explicit little-endian byte layouts independent of host
//! pointer width so generated modules run identically in browser WebAssembly
//! (`wasm32-unknown-unknown`) and native-host Node.js/Wasmtime differential
//! harnesses.

use crate::PpcCpu;

/// Set in a generated region's `u32` return value when a helper stopped the
/// run (fault or exception); the low 31 bits carry the completed instruction
/// count. Matches `jit::STOPPED`.
pub const WASM_STOPPED: u32 = 1 << 31;

/// Bit set in a helper's `u64` return value when it stopped the run. Matches
/// `jit::helpers::FAULT_BIT`.
pub const WASM_FAULT_BIT: u32 = 32;

/// Guest page shift (4 KiB) for [`WasmDirectTlb`].
pub const WASM_DIRECT_PAGE_SHIFT: u32 = 12;

/// Number of direct-mapped entries in [`WasmDirectTlb`].
pub const WASM_DIRECT_ENTRIES: usize = 256;

/// Fixed little-endian PowerPC architectural state shared with generated
/// WebAssembly regions.
#[repr(align(8))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WasmCpuState {
    bytes: [u8; Self::SIZE],
}

impl WasmCpuState {
    pub const SIZE: usize = 424;
    pub const OFF_GPR: u64 = 0;
    pub const OFF_FPR: u64 = 128;
    pub const OFF_PC: u64 = 384;
    pub const OFF_LR: u64 = 388;
    pub const OFF_CTR: u64 = 392;
    pub const OFF_CR: u64 = 396;
    pub const OFF_XER: u64 = 400;
    pub const OFF_FPSCR: u64 = 404;
    pub const OFF_MSR: u64 = 408;
    pub const OFF_TIME_BASE: u64 = 416;

    pub fn from_cpu(cpu: &PpcCpu) -> Self {
        let mut state = Self {
            bytes: [0; Self::SIZE],
        };
        for (reg, &value) in cpu.gpr.iter().enumerate() {
            state.write_u32(reg * 4, value);
        }
        for (reg, &value) in cpu.fpr.iter().enumerate() {
            state.write_u64(Self::OFF_FPR as usize + reg * 8, value);
        }
        state.write_u32(Self::OFF_PC as usize, cpu.pc);
        state.write_u32(Self::OFF_LR as usize, cpu.lr);
        state.write_u32(Self::OFF_CTR as usize, cpu.ctr);
        state.write_u32(Self::OFF_CR as usize, cpu.cr);
        state.write_u32(Self::OFF_XER as usize, cpu.xer);
        state.write_u32(Self::OFF_FPSCR as usize, cpu.fpscr);
        state.write_u32(Self::OFF_MSR as usize, cpu.msr);
        state.write_u64(Self::OFF_TIME_BASE as usize, cpu.time_base());
        state
    }

    pub fn apply_to_cpu(&self, cpu: &mut PpcCpu) {
        for (reg, slot) in cpu.gpr.iter_mut().enumerate() {
            *slot = self.read_u32(reg * 4);
        }
        for (reg, slot) in cpu.fpr.iter_mut().enumerate() {
            *slot = self.read_u64(Self::OFF_FPR as usize + reg * 8);
        }
        cpu.pc = self.read_u32(Self::OFF_PC as usize);
        cpu.lr = self.read_u32(Self::OFF_LR as usize);
        cpu.ctr = self.read_u32(Self::OFF_CTR as usize);
        cpu.cr = self.read_u32(Self::OFF_CR as usize);
        cpu.xer = self.read_u32(Self::OFF_XER as usize);
        cpu.fpscr = self.read_u32(Self::OFF_FPSCR as usize);
        cpu.msr = self.read_u32(Self::OFF_MSR as usize);
        cpu.set_time_base(self.read_u64(Self::OFF_TIME_BASE as usize));
    }

    pub fn as_bytes(&self) -> &[u8; Self::SIZE] {
        &self.bytes
    }

    pub fn as_bytes_mut(&mut self) -> &mut [u8; Self::SIZE] {
        &mut self.bytes
    }

    pub fn gpr(&self, reg: usize) -> u32 {
        self.read_u32(reg * 4)
    }

    pub fn pc(&self) -> u32 {
        self.read_u32(Self::OFF_PC as usize)
    }

    pub fn lr(&self) -> u32 {
        self.read_u32(Self::OFF_LR as usize)
    }

    pub fn ctr(&self) -> u32 {
        self.read_u32(Self::OFF_CTR as usize)
    }

    pub fn cr(&self) -> u32 {
        self.read_u32(Self::OFF_CR as usize)
    }

    pub fn xer(&self) -> u32 {
        self.read_u32(Self::OFF_XER as usize)
    }

    pub fn time_base(&self) -> u64 {
        self.read_u64(Self::OFF_TIME_BASE as usize)
    }

    fn read_u32(&self, offset: usize) -> u32 {
        u32::from_le_bytes(self.bytes[offset..offset + 4].try_into().unwrap())
    }

    fn write_u32(&mut self, offset: usize, value: u32) {
        self.bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }

    fn read_u64(&self, offset: usize) -> u64 {
        u64::from_le_bytes(self.bytes[offset..offset + 8].try_into().unwrap())
    }

    fn write_u64(&mut self, offset: usize, value: u64) {
        self.bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
    }
}

const _: () = assert!(std::mem::size_of::<WasmCpuState>() == WasmCpuState::SIZE);

/// Execution context shared with a generated WebAssembly region and its host
/// helper imports.
#[repr(align(8))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WasmExecCtx {
    bytes: [u8; Self::SIZE],
}

impl WasmExecCtx {
    pub const SIZE: usize = 32;
    pub const OFF_BUDGET: u64 = 0;
    pub const OFF_TLB_PTR: u64 = 8;
    pub const OFF_CALLED_MEMORY: u64 = 12;
    pub const OFF_STOP_PC: u64 = 16;
    pub const OFF_STOPPED: u64 = 20;
    pub const OFF_EPOCH: u64 = 24;

    pub fn new(budget: u64, tlb_ptr: u32, epoch: u64) -> Self {
        let mut ctx = Self {
            bytes: [0; Self::SIZE],
        };
        ctx.set_budget(budget);
        ctx.set_tlb_ptr(tlb_ptr);
        ctx.set_epoch(epoch);
        ctx
    }

    pub fn set_budget(&mut self, budget: u64) {
        let clamped = budget.min(u64::from(WASM_STOPPED >> 1));
        self.bytes[Self::OFF_BUDGET as usize..Self::OFF_BUDGET as usize + 8]
            .copy_from_slice(&clamped.to_le_bytes());
    }

    pub fn set_tlb_ptr(&mut self, tlb_ptr: u32) {
        self.bytes[Self::OFF_TLB_PTR as usize..Self::OFF_TLB_PTR as usize + 4]
            .copy_from_slice(&tlb_ptr.to_le_bytes());
    }

    pub fn set_called_memory(&mut self, called: bool) {
        let v = u32::from(called);
        self.bytes[Self::OFF_CALLED_MEMORY as usize..Self::OFF_CALLED_MEMORY as usize + 4]
            .copy_from_slice(&v.to_le_bytes());
    }

    pub fn called_memory(&self) -> bool {
        u32::from_le_bytes(
            self.bytes[Self::OFF_CALLED_MEMORY as usize..Self::OFF_CALLED_MEMORY as usize + 4]
                .try_into()
                .unwrap(),
        ) != 0
    }

    pub fn set_epoch(&mut self, epoch: u64) {
        self.bytes[Self::OFF_EPOCH as usize..Self::OFF_EPOCH as usize + 8]
            .copy_from_slice(&epoch.to_le_bytes());
    }

    pub fn epoch(&self) -> u64 {
        u64::from_le_bytes(
            self.bytes[Self::OFF_EPOCH as usize..Self::OFF_EPOCH as usize + 8]
                .try_into()
                .unwrap(),
        )
    }

    pub fn as_bytes(&self) -> &[u8; Self::SIZE] {
        &self.bytes
    }

    pub fn as_bytes_mut(&mut self) -> &mut [u8; Self::SIZE] {
        &mut self.bytes
    }
}

const _: () = assert!(std::mem::size_of::<WasmExecCtx>() == WasmExecCtx::SIZE);

/// Direct-mapped 256-entry 4 KiB page table stored in WebAssembly linear
/// memory, matching the tag/base layout of `DirectTlb` on 32-bit targets.
///
/// `tags[slot]` holds `guest_page + 1` (or `0` when empty), and `bases[slot]`
/// holds the linear-memory byte offset of that 4 KiB page.
#[repr(align(4))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WasmDirectTlb {
    bytes: Box<[u8; Self::SIZE]>,
}

impl Default for WasmDirectTlb {
    fn default() -> Self {
        Self::new()
    }
}

impl WasmDirectTlb {
    pub const SIZE: usize = WASM_DIRECT_ENTRIES * 4 * 4;
    pub const OFF_TAGS: u64 = 0;
    pub const OFF_BASES: u64 = (WASM_DIRECT_ENTRIES * 4) as u64;
    pub const OFF_WRITE_TAGS: u64 = (WASM_DIRECT_ENTRIES * 8) as u64;
    pub const OFF_WRITE_BASES: u64 = (WASM_DIRECT_ENTRIES * 12) as u64;

    pub fn new() -> Self {
        Self {
            bytes: Box::new([0; Self::SIZE]),
        }
    }

    pub fn clear(&mut self) {
        self.bytes.fill(0);
    }

    pub fn clear_writes(&mut self) {
        self.bytes[Self::OFF_WRITE_TAGS as usize..Self::SIZE].fill(0);
    }

    pub fn set_read_page(&mut self, guest_page: u32, linear_base: u32) {
        let slot = (guest_page as usize) & (WASM_DIRECT_ENTRIES - 1);
        self.write_u32(Self::OFF_TAGS as usize + slot * 4, guest_page + 1);
        self.write_u32(Self::OFF_BASES as usize + slot * 4, linear_base);
    }

    pub fn set_write_page(&mut self, guest_page: u32, linear_base: u32) {
        let slot = (guest_page as usize) & (WASM_DIRECT_ENTRIES - 1);
        self.write_u32(Self::OFF_WRITE_TAGS as usize + slot * 4, guest_page + 1);
        self.write_u32(Self::OFF_WRITE_BASES as usize + slot * 4, linear_base);
    }

    pub fn as_bytes(&self) -> &[u8; Self::SIZE] {
        &self.bytes
    }

    pub fn as_bytes_mut(&mut self) -> &mut [u8; Self::SIZE] {
        &mut self.bytes
    }

    fn write_u32(&mut self, offset: usize, value: u32) {
        self.bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
}
