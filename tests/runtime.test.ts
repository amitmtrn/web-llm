import { describe, expect, it } from 'vitest';
import { describeRuntime, onnxFileName, RUNTIME, WASM_NUM_THREADS } from '../src/runtime';

describe('runtime config', () => {
  it('is fixed to WASM with q4 weights', () => {
    expect(RUNTIME).toEqual({ device: 'wasm', dtype: 'q4' });
  });

  it('cannot be mutated at runtime', () => {
    expect(Object.isFrozen(RUNTIME)).toBe(true);
  });

  it('runs single-threaded (no SharedArrayBuffer / cross-origin isolation needed)', () => {
    expect(WASM_NUM_THREADS).toBe(1);
  });

  it('downloads the q4 weights file', () => {
    expect(onnxFileName()).toBe('onnx/model_q4.onnx');
  });

  it('describes itself for the UI badge', () => {
    expect(describeRuntime()).toBe('WASM (CPU) · q4');
  });
});
