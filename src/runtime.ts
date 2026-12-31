/**
 * The one and only inference runtime: CPU via single-threaded WebAssembly.
 * Pure constants and helpers. No DOM or transformers imports.
 *
 * There is deliberately no device detection: the app must behave the same in
 * Chrome, Firefox and Safari, so it never uses a GPU backend.
 */

export interface RuntimeConfig {
  /** ONNX Runtime Web execution provider. */
  readonly device: 'wasm';
  /**
   * Which ONNX file to load: `q4` resolves to `onnx/model_q4.onnx`. It is only a file
   * name here. The Hebrew model's weights in that file are a hybrid of 4-bit and 8-bit
   * (int8) quantization.
   */
  readonly dtype: 'q4';
}

export const RUNTIME: RuntimeConfig = Object.freeze({ device: 'wasm', dtype: 'q4' });

/**
 * WASM threads need SharedArrayBuffer, which needs cross-origin isolation
 * (COOP/COEP headers). GitHub Pages cannot send those, so run single-threaded.
 */
export const WASM_NUM_THREADS = 1;

/** The ONNX graph file Transformers.js loads for a dtype. */
export function onnxFileName(dtype: RuntimeConfig['dtype'] = RUNTIME.dtype): string {
  return `onnx/model_${dtype}.onnx`;
}

/** Short badge text, e.g. "WASM (CPU) · 4-bit/8-bit". Shows the real quantization, not the dtype name. */
export function describeRuntime(quantization: string, config: RuntimeConfig = RUNTIME): string {
  return `${config.device.toUpperCase()} (CPU) · ${quantization}`;
}
