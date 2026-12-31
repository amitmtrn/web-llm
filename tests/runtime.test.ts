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

  it('loads the model_q4.onnx file', () => {
    expect(onnxFileName()).toBe('onnx/model_q4.onnx');
  });

  it('shows the real quantization in the UI badge, not the dtype name', () => {
    expect(describeRuntime('4-bit/8-bit')).toBe('WASM (CPU) · 4-bit/8-bit');
    expect(describeRuntime('4-bit/8-bit')).not.toContain('q4');
  });
});
