import { describe, expect, it, vi } from 'vitest';
import {
  attemptLoad,
  backendFailureReason,
  backendOrder,
  backendTooltip,
  describeBackend,
  describePendingBackend,
  detectWebGpu,
  DTYPE,
  FORCED_WASM_REASON,
  forceWasmFromSearch,
  loadBackendRequest,
  MAX_WASM_THREADS,
  onnxFileName,
  TTS_NUM_THREADS,
  wasmThreadCount,
  type Backend,
} from '../src/runtime';

describe('model file', () => {
  it('loads the model_q4.onnx file', () => {
    expect(DTYPE).toBe('q4');
    expect(onnxFileName()).toBe('onnx/model_q4.onnx');
  });
});

describe('detectWebGpu', () => {
  it('is unavailable without navigator.gpu', async () => {
    expect(await detectWebGpu(undefined)).toEqual({
      available: false,
      shaderF16: false,
      reason: 'navigator.gpu is not available',
    });
    expect((await detectWebGpu(null)).available).toBe(false);
  });

  it('is unavailable when requestAdapter() returns null', async () => {
    const gpu = { requestAdapter: vi.fn(async () => null) };
    expect(await detectWebGpu(gpu)).toEqual({ available: false, shaderF16: false, reason: 'no WebGPU adapter' });
    expect(gpu.requestAdapter).toHaveBeenCalledWith({ powerPreference: 'high-performance' });
  });

  it('is unavailable (and does not throw) when requestAdapter() rejects', async () => {
    const support = await detectWebGpu({
      requestAdapter: async () => {
        throw new Error('blocked');
      },
    });
    expect(support.available).toBe(false);
    expect(support.reason).toBe('requestAdapter() failed: blocked');
  });

  it('is available with an adapter, and reports shader-f16', async () => {
    const withF16 = { features: new Set(['shader-f16', 'timestamp-query']) };
    expect(await detectWebGpu({ requestAdapter: async () => withF16 })).toEqual({ available: true, shaderF16: true });
  });

  it('is still available without shader-f16 (the q4 model is fp32)', async () => {
    expect(await detectWebGpu({ requestAdapter: async () => ({ features: new Set<string>() }) })).toEqual({
      available: true,
      shaderF16: false,
    });
    expect(await detectWebGpu({ requestAdapter: async () => ({}) })).toEqual({ available: true, shaderF16: false });
  });
});

describe('backendOrder', () => {
  it('tries WebGPU first and keeps WASM as the fallback', () => {
    expect(backendOrder(true)).toEqual(['webgpu', 'wasm']);
  });

  it('uses only WASM without an adapter', () => {
    expect(backendOrder(false)).toEqual(['wasm']);
  });

  it('skips WebGPU when WASM is forced', () => {
    expect(backendOrder(true, true)).toEqual(['wasm']);
    expect(backendOrder(false, true)).toEqual(['wasm']);
  });

  it('reads the ?backend=wasm escape hatch', () => {
    expect(forceWasmFromSearch('?backend=wasm')).toBe(true);
    expect(forceWasmFromSearch('?x=1&backend=WASM')).toBe(true);
    expect(forceWasmFromSearch('?backend=webgpu')).toBe(false);
    expect(forceWasmFromSearch('')).toBe(false);
  });
});

describe('attemptLoad', () => {
  it('returns the first backend when it works', async () => {
    const create = vi.fn(async (backend: Backend) => `model on ${backend}`);
    expect(await attemptLoad(['webgpu', 'wasm'], create)).toEqual({
      kind: 'loaded',
      backend: 'webgpu',
      value: 'model on webgpu',
    });
    expect(create).toHaveBeenCalledTimes(1);
  });

  it('never tries WASM itself after WebGPU failed: it asks for a fallback, and says why', async () => {
    const failure = new TypeError("Cannot read properties of undefined (reading 'destroy')");
    const create = vi.fn(async (backend: Backend) => {
      if (backend === 'webgpu') throw failure;
      return 'model on wasm';
    });
    expect(await attemptLoad(['webgpu', 'wasm'], create)).toEqual({
      kind: 'fallback',
      failed: 'webgpu',
      next: 'wasm',
      reason: "WebGPU failed: Cannot read properties of undefined (reading 'destroy')",
      error: failure,
    });
    expect(create.mock.calls.map(([backend]) => backend)).toEqual(['webgpu']);
  });

  it('describes non-Error failures (onnxruntime throws numbers)', async () => {
    const result = await attemptLoad(['webgpu', 'wasm'], async () => {
      throw 12345;
    });
    expect(result).toMatchObject({ kind: 'fallback', reason: 'WebGPU failed: 12345' });
    expect(backendFailureReason('wasm', new Error('boom'))).toBe('WASM failed: boom');
  });

  it('rejects when the only backend fails (nothing left to fall back to)', async () => {
    const create = async (backend: Backend): Promise<never> => {
      throw new Error(`${backend} broke`);
    };
    await expect(attemptLoad(['wasm'], create)).rejects.toThrow('wasm broke');
  });

  it('rejects an empty order', async () => {
    await expect(attemptLoad([], async () => 1)).rejects.toThrow('No backend');
  });
});

describe('loadBackendRequest', () => {
  it('lets the worker pick the backend by default', () => {
    expect(loadBackendRequest(false, null)).toEqual({ forceWasm: false });
  });

  it('forces WASM for ?backend=wasm', () => {
    expect(loadBackendRequest(true, null)).toEqual({ forceWasm: true, fallbackReason: FORCED_WASM_REASON });
  });

  it('forces WASM after a WebGPU failure and passes the reason on', () => {
    const reason = 'WebGPU failed: device lost';
    expect(loadBackendRequest(false, reason)).toEqual({ forceWasm: true, fallbackReason: reason });
    expect(loadBackendRequest(true, reason)).toEqual({ forceWasm: true, fallbackReason: reason });
    expect(backendOrder(true, loadBackendRequest(false, reason).forceWasm)).toEqual(['wasm']);
  });
});

describe('wasmThreadCount', () => {
  it('is 1 without cross-origin isolation, whatever the core count', () => {
    expect(wasmThreadCount(false, 16)).toBe(1);
    expect(wasmThreadCount(false, undefined)).toBe(1);
  });

  it('uses every core up to 8 when isolated', () => {
    expect(MAX_WASM_THREADS).toBe(8);
    expect(wasmThreadCount(true, 1)).toBe(1);
    expect(wasmThreadCount(true, 4)).toBe(4);
    expect(wasmThreadCount(true, 8)).toBe(8);
    expect(wasmThreadCount(true, 32)).toBe(8);
  });

  it('is 1 when the core count is missing or nonsense', () => {
    expect(wasmThreadCount(true, undefined)).toBe(1);
    expect(wasmThreadCount(true, 0)).toBe(1);
    expect(wasmThreadCount(true, Number.NaN)).toBe(1);
    expect(wasmThreadCount(true, -4)).toBe(1);
  });

  it('is always a whole number', () => {
    expect(wasmThreadCount(true, 5.9)).toBe(5);
  });

  it('keeps text-to-speech single-threaded', () => {
    expect(TTS_NUM_THREADS).toBe(1);
  });
});

describe('backend badge', () => {
  it('names the active backend', () => {
    expect(describeBackend({ device: 'webgpu', threads: 8 }, '4-bit/8-bit')).toBe('WebGPU · 4-bit/8-bit');
    expect(describeBackend({ device: 'wasm', threads: 8 }, '4-bit/8-bit')).toBe('WASM (CPU) ×8 threads · 4-bit/8-bit');
    expect(describeBackend({ device: 'wasm', threads: 1 }, '4-bit/8-bit')).toBe('WASM (CPU) ×1 thread · 4-bit/8-bit');
  });

  it('shows the real quantization, not the dtype name', () => {
    expect(describeBackend({ device: 'wasm', threads: 2 }, '4-bit/8-bit')).not.toContain('q4');
  });

  it('does not claim a backend before the model is loaded', () => {
    expect(describePendingBackend('4-bit/8-bit')).toBe('WebGPU / WASM · 4-bit/8-bit');
  });

  it('explains the backend in the tooltip', () => {
    expect(backendTooltip(null)).toContain('Picked when the model loads');
    expect(backendTooltip({ device: 'webgpu', threads: 4 })).toContain('WebGPU');
    expect(backendTooltip({ device: 'wasm', threads: 4 })).toContain('4 threads');
    expect(backendTooltip({ device: 'wasm', threads: 1 })).toContain('one thread');
    expect(
      backendTooltip({ device: 'wasm', threads: 4, fallbackReason: 'WebGPU failed: device lost' }),
    ).toContain('WebGPU was not used: WebGPU failed: device lost.');
  });
});
