/**
 * Inference backend selection: WebGPU when the browser really has a GPU adapter,
 * otherwise CPU via WebAssembly (multi-threaded when the page is cross-origin isolated).
 * Pure constants and helpers. No DOM or transformers imports.
 */

/** ONNX Runtime Web execution provider (the Transformers.js `device`). */
export type Backend = 'webgpu' | 'wasm';

/**
 * Which ONNX file to load: `q4` resolves to `onnx/model_q4.onnx`. It is only a file
 * name here. The Hebrew model's weights in that file are a hybrid of 4-bit and 8-bit
 * (int8) quantization; activations are fp32, so WebGPU does not need `shader-f16`.
 */
export const DTYPE = 'q4';

/** Upper bound for WASM threads: more than this rarely helps and costs memory. */
export const MAX_WASM_THREADS = 8;

/** The text-to-speech worker always runs on one thread. */
export const TTS_NUM_THREADS = 1;

/** The backend a loaded model actually runs on. Sent with the worker's `ready` message. */
export interface BackendInfo {
  readonly device: Backend;
  /** WASM threads in use (also used by WebGPU for the operators that stay on the CPU). */
  readonly threads: number;
  /** Set when WebGPU was skipped or failed: why the model is on WASM instead. */
  readonly fallbackReason?: string;
}

/** The ONNX graph file Transformers.js loads for a dtype. */
export function onnxFileName(dtype: string = DTYPE): string {
  return `onnx/model_${dtype}.onnx`;
}

/**
 * WASM threads need SharedArrayBuffer, which needs cross-origin isolation (COOP/COEP,
 * provided here by the service worker). Without isolation: exactly one thread.
 */
export function wasmThreadCount(crossOriginIsolated: boolean, hardwareConcurrency: number | undefined): number {
  if (!crossOriginIsolated) return 1;
  const cores = Math.floor(Number(hardwareConcurrency)) || 1;
  return Math.max(1, Math.min(cores, MAX_WASM_THREADS));
}

/** The part of `navigator.gpu` / `GPUAdapter` the detection needs. */
export interface GpuLike {
  requestAdapter(options?: { powerPreference?: 'high-performance' | 'low-power' }): Promise<GpuAdapterLike | null>;
}
export interface GpuAdapterLike {
  readonly features?: { has(name: string): boolean };
}

export interface WebGpuSupport {
  readonly available: boolean;
  /** Whether the adapter has `shader-f16`. Informational: the q4 model is fp32 and runs without it. */
  readonly shaderF16: boolean;
  /** Why WebGPU is not available. */
  readonly reason?: string;
}

/**
 * WebGPU is usable only if `navigator.gpu` exists AND `requestAdapter()` yields an adapter
 * (it is null on blocklisted GPUs, with hardware acceleration off, in many VMs, …).
 * Never throws.
 */
export async function detectWebGpu(gpu: GpuLike | null | undefined): Promise<WebGpuSupport> {
  if (!gpu || typeof gpu.requestAdapter !== 'function') {
    return { available: false, shaderF16: false, reason: 'navigator.gpu is not available' };
  }
  try {
    // The same preference Transformers.js gives onnxruntime-web.
    const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) return { available: false, shaderF16: false, reason: 'no WebGPU adapter' };
    return { available: true, shaderF16: adapter.features?.has('shader-f16') ?? false };
  } catch (error) {
    return { available: false, shaderF16: false, reason: `requestAdapter() failed: ${reasonOf(error)}` };
  }
}

/** Backends to try, in order. WASM is always last: it works everywhere. */
export function backendOrder(webgpuAvailable: boolean, forceWasm = false): Backend[] {
  return webgpuAvailable && !forceWasm ? ['webgpu', 'wasm'] : ['wasm'];
}

/** `?backend=wasm` in the page URL skips WebGPU (an escape hatch for misbehaving GPU drivers). */
export function forceWasmFromSearch(search: string): boolean {
  return new URLSearchParams(search).get('backend')?.toLowerCase() === 'wasm';
}

function reasonOf(error: unknown): string {
  if (error instanceof Error) return error.message || error.name;
  return String(error);
}

/** Why a load skips WebGPU, as sent with the `load` message. */
export interface LoadBackendRequest {
  readonly forceWasm: boolean;
  /** Shown in the badge tooltip when the model ends up on WASM. */
  readonly fallbackReason?: string;
}

export const FORCED_WASM_REASON = 'turned off with ?backend=wasm';

/**
 * What the UI asks the worker for. WebGPU is skipped when the URL says so, or when it
 * already failed on this page (`webGpuFailure`): the failure is not retried on every load.
 */
export function loadBackendRequest(forcedByUrl: boolean, webGpuFailure: string | null): LoadBackendRequest {
  if (webGpuFailure !== null) return { forceWasm: true, fallbackReason: webGpuFailure };
  if (forcedByUrl) return { forceWasm: true, fallbackReason: FORCED_WASM_REASON };
  return { forceWasm: false };
}

/** The reason reported when a backend fails: "WebGPU failed: device lost". */
export function backendFailureReason(backend: Backend, error: unknown): string {
  return `${backendName(backend)} failed: ${reasonOf(error)}`;
}

export type LoadAttempt<T> =
  | { readonly kind: 'loaded'; readonly backend: Backend; readonly value: T }
  /** The first backend failed and another one is left: restart on `next` in a fresh worker. */
  | { readonly kind: 'fallback'; readonly failed: Backend; readonly next: Backend; readonly reason: string; readonly error: unknown };

/**
 * Tries the first backend of `order` only. A failed WebGPU attempt leaves onnxruntime-web
 * broken for the rest of the worker's life (a WASM load in the same worker then fails
 * with "network error"), so the fallback is never run here: the caller reports it and
 * the UI restarts the worker. `create` must clean up after itself when it throws.
 * Rejects when the failed backend was the last one.
 */
export async function attemptLoad<T>(
  order: readonly Backend[],
  create: (backend: Backend) => Promise<T>,
): Promise<LoadAttempt<T>> {
  const backend = order[0];
  if (backend === undefined) throw new Error('No backend to try.');
  try {
    return { kind: 'loaded', backend, value: await create(backend) };
  } catch (error) {
    const next = order[1];
    if (next === undefined) throw error;
    return { kind: 'fallback', failed: backend, next, reason: backendFailureReason(backend, error), error };
  }
}

function backendName(backend: Backend): string {
  return backend === 'webgpu' ? 'WebGPU' : 'WASM';
}

/**
 * Badge text for the active backend. Shows the real quantization, not the dtype name:
 * "WebGPU · 4-bit/8-bit", "WASM (CPU) ×8 threads · 4-bit/8-bit", "WASM (CPU) ×1 thread · 4-bit/8-bit".
 */
export function describeBackend(info: BackendInfo, quantization: string): string {
  if (info.device === 'webgpu') return `WebGPU · ${quantization}`;
  return `WASM (CPU) ×${info.threads} ${info.threads === 1 ? 'thread' : 'threads'} · ${quantization}`;
}

/** Badge text before a model is loaded, when the backend is not known yet. */
export function describePendingBackend(quantization: string): string {
  return `WebGPU / WASM · ${quantization}`;
}

/** Tooltip for the badge. */
export function backendTooltip(info: BackendInfo | null): string {
  if (!info) {
    return 'Picked when the model loads: WebGPU if this browser has a usable GPU adapter, otherwise WebAssembly on the CPU (multi-threaded when the page is cross-origin isolated).';
  }
  if (info.device === 'webgpu') return 'Running on your GPU with WebGPU, using hybrid 4-bit/8-bit quantized weights.';
  const threads =
    info.threads === 1
      ? 'one thread (the page is not cross-origin isolated, or the device reports a single core)'
      : `${info.threads} threads`;
  const why = info.fallbackReason ? ` WebGPU was not used: ${info.fallbackReason}.` : '';
  return `Running on your CPU with WebAssembly on ${threads}, using hybrid 4-bit/8-bit quantized weights.${why}`;
}
