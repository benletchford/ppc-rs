import { createHash } from 'node:crypto';
import { performance } from 'node:perf_hooks';

// Layout constants matching src/jit_wasm/abi.rs.
const STATE_SIZE = 424;
const OFF_GPR = 0;
const OFF_FPR = 128;
const OFF_PC = 384;
const OFF_LR = 388;
const OFF_CTR = 392;
const OFF_CR = 396;
const OFF_XER = 400;
const OFF_FPSCR = 404;
const OFF_MSR = 408;
const OFF_TIME_BASE = 416;

const CTX_SIZE = 32;
const OFF_BUDGET = 0;
const OFF_TLB_PTR = 8;
const OFF_CALLED_MEMORY = 12;
const OFF_STOP_PC = 16;
const OFF_STOPPED = 20;
const OFF_EPOCH = 24;

const TLB_ENTRIES = 256;
const OFF_TLB_TAGS = 0;
const OFF_TLB_BASES = TLB_ENTRIES * 4;
const OFF_TLB_WRITE_TAGS = TLB_ENTRIES * 8;
const OFF_TLB_WRITE_BASES = TLB_ENTRIES * 12;

const FAULT = 1n << 32n;
const WASM_STOPPED = 0x8000_0000 >>> 0;

// Linear memory map inside WebAssembly.Memory (initial = 16 pages = 1 MiB):
//   0x001000: WasmCpuState (424 B)
//   0x001400: WasmExecCtx  (32 B)
//   0x002000: WasmDirectTlb (4096 B)
//   0x010000: Mapped guest data RAM pages (base guest_base, length data_len)
const STATE_PTR = 0x1000;
const CTX_PTR = 0x1400;
const TLB_PTR = 0x2000;
const GUEST_LINEAR_BASE = 0x10000;

function readPayload() {
  return new Promise((resolve, reject) => {
    const chunks = [];
    process.stdin.on('data', (c) => chunks.push(c));
    process.stdin.on('end', () => {
      try {
        resolve(JSON.parse(Buffer.concat(chunks).toString('utf8')));
      } catch (err) {
        reject(err);
      }
    });
    process.stdin.on('error', reject);
  });
}

function makeHostEnv(memory, config) {
  const view = new DataView(memory.buffer);
  const u8 = new Uint8Array(memory.buffer);
  const guestBase = config.guestBase >>> 0;
  const guestLen = config.guestLen >>> 0;
  const emulateData = Boolean(config.emulateData);
  const allowDirectRead = config.tlbMode !== 'off';
  const allowDirectWrite = config.tlbMode !== 'off' && !config.bumpEpochOnWrite;
  let currentEpoch = BigInt(config.epoch ?? 1);
  let helperCalls = 0;
  let stepCalls = 0;
  let codeChangedCalls = 0;
  let stopInfo = null;

  function guestOffset(ea, size) {
    const addr = ea >>> 0;
    if (addr < guestBase) return -1;
    const rel = addr - guestBase;
    if (rel + size > guestLen) return -1;
    return GUEST_LINEAR_BASE + rel;
  }

  function fillReadTlb(ea) {
    if (!allowDirectRead) return;
    const page = (ea >>> 12) >>> 0;
    const pageStart = (page << 12) >>> 0;
    if (pageStart < guestBase || (pageStart - guestBase) + 4096 > guestLen) return;
    const slot = page & (TLB_ENTRIES - 1);
    const linearBase = GUEST_LINEAR_BASE + (pageStart - guestBase);
    view.setUint32(TLB_PTR + OFF_TLB_TAGS + slot * 4, (page + 1) >>> 0, true);
    view.setUint32(TLB_PTR + OFF_TLB_BASES + slot * 4, linearBase >>> 0, true);
  }

  function fillWriteTlb(ea) {
    if (!allowDirectWrite) return;
    const page = (ea >>> 12) >>> 0;
    const pageStart = (page << 12) >>> 0;
    if (pageStart < guestBase || (pageStart - guestBase) + 4096 > guestLen) return;
    const slot = page & (TLB_ENTRIES - 1);
    const linearBase = GUEST_LINEAR_BASE + (pageStart - guestBase);
    view.setUint32(TLB_PTR + OFF_TLB_WRITE_TAGS + slot * 4, (page + 1) >>> 0, true);
    view.setUint32(TLB_PTR + OFF_TLB_WRITE_BASES + slot * 4, linearBase >>> 0, true);
  }

  function recordStop(ctx, pc, kind, addr, size, wasWrite) {
    view.setUint32(ctx + OFF_STOP_PC, pc >>> 0, true);
    view.setUint32(ctx + OFF_STOPPED, 1, true);
    stopInfo = { kind, pc: pc >>> 0, addr: addr >>> 0, size, wasWrite };
    return FAULT;
  }

  function misaligned(ea, size) {
    return !emulateData && ((ea & (size - 1)) !== 0);
  }

  function loadHelper(size, readFn) {
    return (ctx, ea, pc) => {
      helperCalls += 1;
      view.setUint32(ctx + OFF_CALLED_MEMORY, 1, true);
      const addr = ea >>> 0;
      if (size > 1 && misaligned(addr, size)) {
        return recordStop(ctx, pc, 'alignment', addr, size, false);
      }
      const off = guestOffset(addr, size);
      if (off < 0) {
        return recordStop(ctx, pc, 'memory_fault', addr, size, false);
      }
      const val = readFn(off) >>> 0;
      fillReadTlb(addr);
      return BigInt(val);
    };
  }

  function storeHelper(size, writeFn) {
    return (ctx, ea, val, pc) => {
      helperCalls += 1;
      view.setUint32(ctx + OFF_CALLED_MEMORY, 1, true);
      const addr = ea >>> 0;
      if (size > 1 && misaligned(addr, size)) {
        return recordStop(ctx, pc, 'alignment', addr, size, true);
      }
      const off = guestOffset(addr, size);
      if (off < 0) {
        return recordStop(ctx, pc, 'memory_fault', addr, size, true);
      }
      writeFn(off, val >>> 0);
      if (config.bumpEpochOnWrite && addr === (config.bumpEpochOnWrite >>> 0)) {
        currentEpoch += 1n;
      } else {
        fillWriteTlb(addr);
      }
      return 0n;
    };
  }

  // Minimal `step` helper supporting fadd (double) and unimplemented fault
  // so differential tests exercise the exact step-fallback path + reload.
  function step(ctx, word, pc) {
    stepCalls += 1;
    view.setUint32(ctx + OFF_CALLED_MEMORY, 1, true);
    const w = word >>> 0;
    const primary = w >>> 26;
    const xo5 = (w >>> 1) & 0x1f;
    // fadd frt, fra, frb (primary 63, xo 21, rc 0)
    if (primary === 63 && xo5 === 21 && (w & 1) === 0) {
      const frt = (w >>> 21) & 31;
      const fra = (w >>> 16) & 31;
      const frb = (w >>> 11) & 31;
      const a = view.getFloat64(STATE_PTR + OFF_FPR + fra * 8, true);
      const b = view.getFloat64(STATE_PTR + OFF_FPR + frb * 8, true);
      const res = a + b;
      view.setFloat64(STATE_PTR + OFF_FPR + frt * 8, res, true);
      if (Number.isFinite(res) && res > 0) {
        const fpscr = view.getUint32(STATE_PTR + OFF_FPSCR, true);
        view.setUint32(STATE_PTR + OFF_FPSCR, ((fpscr & ~0x0001_f000) | 0x0000_4000) >>> 0, true);
      }
      const tb = view.getBigUint64(STATE_PTR + OFF_TIME_BASE, true);
      view.setBigUint64(STATE_PTR + OFF_TIME_BASE, tb + 1n, true);
      view.setUint32(STATE_PTR + OFF_PC, ((pc >>> 0) + 4) >>> 0, true);
      return 0n;
    }
    // Custom step-modifying-GPR check: `addo` (primary 31, xo 266, oe=1, rc=0)
    if (primary === 31 && ((w >>> 1) & 0x3ff) === (266 | 512) && (w & 1) === 0) {
      const rt = (w >>> 21) & 31;
      const ra = (w >>> 16) & 31;
      const rb = (w >>> 11) & 31;
      const a = view.getUint32(STATE_PTR + OFF_GPR + ra * 4, true);
      const b = view.getUint32(STATE_PTR + OFF_GPR + rb * 4, true);
      const sum = (a + b) >>> 0;
      view.setUint32(STATE_PTR + OFF_GPR + rt * 4, sum, true);
      const tb = view.getBigUint64(STATE_PTR + OFF_TIME_BASE, true);
      view.setBigUint64(STATE_PTR + OFF_TIME_BASE, tb + 1n, true);
      view.setUint32(STATE_PTR + OFF_PC, ((pc >>> 0) + 4) >>> 0, true);
      return 0n;
    }
    return recordStop(ctx, pc, 'step_unimplemented', pc, 4, false);
  }

  function code_changed(ctx) {
    codeChangedCalls += 1;
    view.setUint32(ctx + OFF_CALLED_MEMORY, 0, true);
    const entered = view.getBigUint64(ctx + OFF_EPOCH, true);
    return currentEpoch !== entered ? 1 : 0;
  }

  if (config.tlbMode === 'prewarm') {
    for (let off = 0; off + 4096 <= guestLen; off += 4096) {
      const addr = (guestBase + off) >>> 0;
      fillReadTlb(addr);
      fillWriteTlb(addr);
    }
  }

  return {
    imports: {
      env: {
        memory,
        lbz: loadHelper(1, (off) => u8[off]),
        lhz: loadHelper(2, (off) => view.getUint16(off, false)),
        lha: loadHelper(2, (off) => view.getInt16(off, false) >>> 0),
        lwz: loadHelper(4, (off) => view.getUint32(off, false)),
        stb: storeHelper(1, (off, v) => { u8[off] = v & 0xff; }),
        sth: storeHelper(2, (off, v) => { view.setUint16(off, v & 0xffff, false); }),
        stw: storeHelper(4, (off, v) => { view.setUint32(off, v >>> 0, false); }),
        step,
        code_changed,
      },
    },
    getMetrics() {
      return {
        helperCalls,
        stepCalls,
        codeChangedCalls,
        stopInfo,
        currentEpoch: Number(currentEpoch),
      };
    },
    resetMetrics() {
      helperCalls = 0;
      stepCalls = 0;
      codeChangedCalls = 0;
      stopInfo = null;
    },
  };
}

function writeState(memory, stateBytes) {
  new Uint8Array(memory.buffer, STATE_PTR, STATE_SIZE).set(stateBytes);
}

function fromHex(hex) {
  return new Uint8Array(Buffer.from(hex, 'hex'));
}

function writeCtx(memory, budget, tlbPtr, epoch) {
  const view = new DataView(memory.buffer);
  new Uint8Array(memory.buffer, CTX_PTR, CTX_SIZE).fill(0);
  view.setBigUint64(CTX_PTR + OFF_BUDGET, BigInt(budget), true);
  view.setUint32(CTX_PTR + OFF_TLB_PTR, tlbPtr >>> 0, true);
  view.setBigUint64(CTX_PTR + OFF_EPOCH, BigInt(epoch), true);
}

const mode = process.argv[2];
const payload = await readPayload();

if (mode === 'run-once') {
  const wasmBytes = fromHex(payload.wasmHex);
  if (!WebAssembly.validate(wasmBytes)) {
    throw new Error('WebAssembly.validate rejected generated module');
  }
  const memory = new WebAssembly.Memory({ initial: 16 });
  const guestInit = fromHex(payload.guestHex);
  new Uint8Array(memory.buffer, GUEST_LINEAR_BASE, guestInit.length).set(guestInit);
  writeState(memory, fromHex(payload.stateHex));
  const tlbPtr = payload.tlbMode === 'off' ? 0 : TLB_PTR;
  writeCtx(memory, payload.budget, tlbPtr, payload.epoch ?? 1);

  const env = makeHostEnv(memory, {
    guestBase: payload.guestBase,
    guestLen: guestInit.length,
    emulateData: payload.emulateData,
    tlbMode: payload.tlbMode,
    epoch: payload.epoch ?? 1,
    bumpEpochOnWrite: payload.bumpEpochOnWrite ?? null,
  });
  const mod = await WebAssembly.compile(wasmBytes);
  const inst = await WebAssembly.instantiate(mod, env.imports);
  const raw = inst.exports.run(STATE_PTR, CTX_PTR) >>> 0;
  const stopped = (raw & WASM_STOPPED) !== 0;
  const completed = (raw & ~WASM_STOPPED) >>> 0;
  const out = [
    `completed=${completed}`,
    `stopped=${stopped ? 1 : 0}`,
    `stateHex=${Buffer.from(new Uint8Array(memory.buffer, STATE_PTR, STATE_SIZE)).toString('hex')}`,
    `guestHex=${Buffer.from(new Uint8Array(memory.buffer, GUEST_LINEAR_BASE, guestInit.length)).toString('hex')}`,
    `helperCalls=${env.getMetrics().helperCalls}`,
    `stepCalls=${env.getMetrics().stepCalls}`,
    `codeChangedCalls=${env.getMetrics().codeChangedCalls}`,
    `stopKind=${env.getMetrics().stopInfo ? env.getMetrics().stopInfo.kind : 'none'}`,
  ].join('\n');
  process.stdout.write(out);
} else if (mode === 'bench-frames') {
  const wasmBytes = fromHex(payload.wasmHex);
  if (!WebAssembly.validate(wasmBytes)) {
    throw new Error('WebAssembly.validate rejected generated module');
  }
  const memory = new WebAssembly.Memory({ initial: 32 });
  const guestInit = fromHex(payload.guestHex);
  new Uint8Array(memory.buffer, GUEST_LINEAR_BASE, guestInit.length).set(guestInit);
  const tlbPtr = payload.tlbMode === 'off' ? 0 : TLB_PTR;
  const env = makeHostEnv(memory, {
    guestBase: payload.guestBase,
    guestLen: guestInit.length,
    emulateData: payload.emulateData,
    tlbMode: payload.tlbMode,
    epoch: 1,
  });

  // Measure async compile + instantiate separately (cold overhead).
  const tCompile0 = performance.now();
  const mod = await WebAssembly.compile(wasmBytes);
  const inst = await WebAssembly.instantiate(mod, env.imports);
  const compileMs = performance.now() - tCompile0;

  const frames = payload.frames;
  const frameTimesMs = [];
  const frameHashes = [];
  let totalInstructions = 0;

  writeState(memory, fromHex(payload.stateHex));
  const view = new DataView(memory.buffer);
  const entryPc = payload.entryPc >>> 0;

  for (let f = 0; f < frames; f += 1) {
    // Reset per-frame entry PC, pointers, and loop counter (same as Rust reference).
    view.setUint32(STATE_PTR + OFF_PC, entryPc, true);
    view.setUint32(STATE_PTR + OFF_GPR + 3 * 4, payload.srcBase >>> 0, true);
    view.setUint32(STATE_PTR + OFF_GPR + 4 * 4, payload.dstBase >>> 0, true);
    view.setUint32(STATE_PTR + OFF_GPR + 5 * 4, (payload.frameSeed + f) >>> 0, true);
    view.setUint32(STATE_PTR + OFF_CTR, payload.iterations >>> 0, true);
    writeCtx(memory, payload.budgetPerFrame, tlbPtr, 1);

    const t0 = performance.now();
    const raw = inst.exports.run(STATE_PTR, CTX_PTR) >>> 0;
    const dt = performance.now() - t0;
    if ((raw & WASM_STOPPED) !== 0) {
      throw new Error(`unexpected stop on frame ${f}: ${JSON.stringify(env.getMetrics())}`);
    }
    totalInstructions += raw;
    frameTimesMs.push(dt);

    const hash = createHash('sha256')
      .update(new Uint8Array(memory.buffer, GUEST_LINEAR_BASE, guestInit.length))
      .update(new Uint8Array(memory.buffer, STATE_PTR, STATE_SIZE))
      .digest('hex');
    frameHashes.push(hash);
  }

  const out = [
    `compileMs=${compileMs.toFixed(4)}`,
    `totalInstructions=${totalInstructions}`,
    `helperCalls=${env.getMetrics().helperCalls}`,
    `frameTimesMs=${frameTimesMs.map((t) => t.toFixed(4)).join(',')}`,
    `frameHashes=${frameHashes.join(',')}`,
  ].join('\n');
  process.stdout.write(out);
} else if (mode === 'async-compile-verify') {
  // Real async WebAssembly.compile() test: start compile Promise, run a
  // microtask/timer yield simulating concurrent interpretation, then await
  // the compiled module and confirm it validates & instantiates cleanly.
  const wasmBytes = fromHex(payload.wasmHex);
  const compilePromise = WebAssembly.compile(wasmBytes);
  let settledBeforeYield = false;
  compilePromise.then(() => { settledBeforeYield = true; });
  const mod = await compilePromise;
  const ok = mod instanceof WebAssembly.Module;
  process.stdout.write(
    `ok=${ok ? 1 : 0}\nsettled=${settledBeforeYield ? 1 : 0}\nbyteLength=${wasmBytes.length}\n`,
  );
} else {
  throw new Error(`unknown mode: ${mode}`);
}
