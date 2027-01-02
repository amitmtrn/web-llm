/// <reference types="vite/client" />
/**
 * Model worker: owns the Transformers.js pipeline so that downloading, compiling
 * and token generation never block the UI thread.
 */
import {
  env,
  InterruptableStoppingCriteria,
  pipeline,
  TextStreamer,
  type ProgressInfo,
  type TextGenerationPipeline,
} from '@huggingface/transformers';
// Self-host the onnxruntime-web runtime instead of loading it from a CDN. Vite emits
// these as hashed assets under `base` (/web-llm/assets/…). Two builds are shipped and
// exactly one is downloaded, chosen before the first session is created:
//  - `.asyncify`: what the `onnxruntime-web/webgpu` entry (imported by Transformers.js)
//    loads. It contains the WebGPU execution provider and the CPU one (28.7 MB).
//  - plain: CPU only (14.8 MB), for browsers without a WebGPU adapter. The same
//    JavaScript entry drives it.
// Both are multi-threaded when numThreads > 1 and single-threaded otherwise.
import ortGpuMjsUrl from 'onnxruntime-web/ort-wasm-simd-threaded.asyncify.mjs?url';
import ortGpuWasmUrl from 'onnxruntime-web/ort-wasm-simd-threaded.asyncify.wasm?url';
import ortMjsUrl from 'onnxruntime-web/ort-wasm-simd-threaded.mjs?url';
import ortWasmUrl from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url';

import { fetchAdapter, modelFileOptions } from './adapter';
import { extractGeneratedText } from './chat';
import { generationConfig } from './generation';
import { adapterForModel, LORA_MODEL_FILE, modelById, onnxFiles, type ModelInfo } from './models';
import type { FileProgressEvent } from './progress';
import type { UiToWorker, WorkerToUi } from './protocol';
import {
  attemptLoad,
  backendOrder,
  detectWebGpu,
  wasmThreadCount,
  type Backend,
  type BackendInfo,
  type GpuLike,
  type WebGpuSupport,
} from './runtime';

interface WorkerScope {
  postMessage(message: WorkerToUi): void;
  addEventListener(type: 'message', listener: (event: MessageEvent<UiToWorker>) => void): void;
  location: { href: string };
  /** Dedicated workers inherit cross-origin isolation from the page that created them. */
  crossOriginIsolated?: boolean;
  navigator?: { gpu?: GpuLike; hardwareConcurrency?: number };
}
const ctx = self as unknown as WorkerScope;
const post = (message: WorkerToUi): void => ctx.postMessage(message);

// The model is downloaded from the Hugging Face Hub:
// https://huggingface.co/<model id>/resolve/<model revision>/…
// (the revision is a pinned commit for both models). Subject LoRA adapters have their own
// repository and cache: see adapter.ts.
// Local lookups are off, so nothing is ever requested from this site's own /models/ path.
// Transformers.js reads each file's size with a 1-byte Range request (for the progress
// totals), downloads it once, and stores it in the browser Cache API, so later visits
// load from disk.
env.allowRemoteModels = true;
env.allowLocalModels = false;

const onnxWasm = env.backends.onnx?.wasm;
const absolute = (url: string): string => new URL(url, ctx.location.href).href;
const CPU_RUNTIME = { mjs: absolute(ortMjsUrl), wasm: absolute(ortWasmUrl) };
const GPU_RUNTIME = { mjs: absolute(ortGpuMjsUrl), wasm: absolute(ortGpuWasmUrl) };

// WASM threads need SharedArrayBuffer, i.e. a cross-origin isolated page (see
// public/coi-serviceworker.js). This worker's own flag is the one that counts.
const WASM_THREADS = wasmThreadCount(ctx.crossOriginIsolated === true, ctx.navigator?.hardwareConcurrency);
if (onnxWasm) {
  onnxWasm.numThreads = WASM_THREADS;
  // Without this, Transformers.js would point at a CDN copy of the runtime. Set at
  // import time so that default can never be used; configureRuntime() picks the build.
  onnxWasm.wasmPaths = { ...CPU_RUNTIME };
}

/**
 * onnxruntime-web instantiates its WebAssembly module once per worker, on the first
 * session, and Transformers.js pre-loads it once. So the build is chosen once: the
 * WebGPU-capable one if WebGPU will be tried, the smaller CPU one otherwise. A WASM
 * fallback after a failed WebGPU attempt runs in a new worker, so it gets the CPU one.
 */
let runtimeConfigured = false;
function configureRuntime(first: Backend): void {
  if (runtimeConfigured || !onnxWasm) return;
  runtimeConfigured = true;
  onnxWasm.wasmPaths = { ...(first === 'webgpu' ? GPU_RUNTIME : CPU_RUNTIME) };
}

/** Asked once: the adapter does not change while the worker lives. */
let webGpuSupport: Promise<WebGpuSupport> | null = null;
function webGpu(): Promise<WebGpuSupport> {
  webGpuSupport ??= detectWebGpu(ctx.navigator?.gpu);
  return webGpuSupport;
}

let generator: TextGenerationPipeline | null = null;
const stopping = new InterruptableStoppingCriteria();
/** Whether the generation in flight was asked to stop (by the user or a reload). */
let stopRequested = false;
/** Bumped on every load request so a superseded load can bail out early. */
let latestLoadId = 0;

/** Loads and generations run strictly one after another. */
let queue: Promise<void> = Promise.resolve();
function enqueue(task: () => Promise<void>): void {
  queue = queue.then(task).catch((error: unknown) => {
    console.error('[worker] unhandled task error', error);
  });
}

function errorMessage(error: unknown): string {
  if (error instanceof Error) return error.message || error.name;
  if (typeof error === 'number') return `ONNX Runtime error code ${error} (often out of memory)`;
  return String(error);
}

async function disposeGenerator(): Promise<void> {
  const old = generator;
  generator = null;
  if (!old) return;
  try {
    await old.dispose();
  } catch (error) {
    console.warn('[worker] failed to dispose previous model', error);
  }
}

/** Resolves in a new macrotask, letting queued worker messages (e.g. `stop`) be delivered. */
function yieldToEventLoop(): Promise<void> {
  return new Promise((resolve) => {
    const channel = new MessageChannel();
    channel.port1.onmessage = () => {
      channel.port1.close();
      resolve();
    };
    channel.port2.postMessage(null);
  });
}

/**
 * On the WASM backend a forward pass runs synchronously, so the generation loop only
 * ever awaits microtasks and the worker would not see a `stop` message until the whole
 * reply is finished. Yielding once per token keeps the worker responsive (on WebGPU the
 * extra yield is harmless).
 */
function makeInterruptible(pipe: TextGenerationPipeline): void {
  const model = pipe.model as unknown as { forward: (...args: unknown[]) => Promise<unknown> };
  const forward = model.forward.bind(model);
  model.forward = async (...args) => {
    await yieldToEventLoop();
    return forward(...args);
  };
}

/** `adapterBytes`: the subject LoRA to load with the model, or null for the plain model. */
function createPipeline(
  model: ModelInfo,
  loadId: number,
  device: Backend,
  adapterBytes: Uint8Array | null,
): Promise<TextGenerationPipeline> {
  return pipeline('text-generation', model.id, {
    // Part of every file URL, and so of the Cache API key: a new revision is never served from an old one's cache.
    revision: model.revision,
    device,
    ...modelFileOptions(model, adapterBytes),
    progress_callback: (info: ProgressInfo) => {
      if (
        info.status === 'initiate' ||
        info.status === 'download' ||
        info.status === 'progress' ||
        info.status === 'done'
      ) {
        post({
          type: 'progress',
          loadId,
          file: info.file,
          status: info.status,
          ...(info.status === 'progress' ? { loaded: info.loaded, total: info.total } : {}),
        });
      }
    },
  }) as Promise<TextGenerationPipeline>;
}

/**
 * Loads the model on one backend. On WebGPU a session can be created fine and still
 * fail on its first run (a shader that does not compile, an unsupported driver), so
 * one token is generated before the backend counts as working; that also compiles the
 * shaders ahead of the first real reply. Disposes the pipeline if anything fails.
 */
async function createGenerator(
  model: ModelInfo,
  loadId: number,
  device: Backend,
  adapterBytes: Uint8Array | null,
): Promise<TextGenerationPipeline> {
  const pipe = await createPipeline(model, loadId, device, adapterBytes);
  if (device === 'webgpu') {
    try {
      await pipe('שלום', { max_new_tokens: 1, do_sample: false });
    } catch (error) {
      await pipe.dispose().catch(() => undefined);
      throw error;
    }
  }
  return pipe;
}

async function handleLoad(message: Extract<UiToWorker, { type: 'load' }>): Promise<void> {
  const { loadId, modelId, forceWasm } = message;
  // First of all: the old and the new session do not fit in the 4 GB WASM heap together.
  await disposeGenerator();

  const model = modelById(modelId);
  if (!model) {
    post({ type: 'error', phase: 'load', loadId, message: `Unknown model "${modelId}".` });
    return;
  }

  if (loadId !== latestLoadId) return; // superseded by a newer load
  try {
    const adapter = adapterForModel(modelId, message.subject);
    let adapterBytes: Uint8Array | null = null;
    if (adapter) {
      const report = (event: FileProgressEvent): void => post({ type: 'progress', loadId, ...event });
      // Announce the model files that follow, so the load does not look finished after the adapter.
      const chunks = onnxFiles('model_q4.onnx', model).slice(1);
      for (const file of [`${LORA_MODEL_FILE}.onnx`, ...chunks]) report({ file: `onnx/${file}`, status: 'initiate' });
      // Outside attemptLoad(): a failed download must not count as a WebGPU failure.
      adapterBytes = await fetchAdapter(adapter, report);
      if (loadId !== latestLoadId) return;
    }

    const support = await webGpu();
    if (support.available && !support.shaderF16) {
      // Fine for this model: its activations are fp32 (only fp16 models need shader-f16).
      console.info('[worker] the WebGPU adapter has no shader-f16; using fp32 shaders');
    }
    const order = backendOrder(support.available, forceWasm === true);
    configureRuntime(order[0]!);
    const result = await attemptLoad(order, (device) => createGenerator(model, loadId, device, adapterBytes));
    if (result.kind === 'fallback') {
      // Not retried here: after a failed WebGPU attempt onnxruntime-web stays broken in
      // this worker (even reading the cached model fails). The UI starts a new worker.
      console.warn(`[worker] ${result.failed} failed, asking for a fresh worker on ${result.next}`, result.error);
      if (loadId === latestLoadId) post({ type: 'fallback', loadId, reason: result.reason });
      return;
    }
    const loaded = result.value;
    if (loadId !== latestLoadId) {
      await loaded.dispose().catch(() => undefined);
      return;
    }
    makeInterruptible(loaded);
    generator = loaded;
    const fallbackReason = result.backend === 'wasm' ? (message.fallbackReason ?? support.reason) : undefined;
    const backend: BackendInfo = {
      device: result.backend,
      // onnxruntime-web lowers numThreads itself if threads turn out to be unusable.
      threads: onnxWasm?.numThreads ?? WASM_THREADS,
      ...(fallbackReason !== undefined ? { fallbackReason } : {}),
    };
    post({ type: 'ready', loadId, modelId, subject: adapter?.id ?? 'none', backend });
  } catch (error) {
    console.warn(`[worker] loading ${modelId} failed`, error);
    post({ type: 'error', phase: 'load', loadId, message: errorMessage(error) });
  }
}

async function handleGenerate(message: Extract<UiToWorker, { type: 'generate' }>): Promise<void> {
  const { requestId, messages, options } = message;
  if (!generator) {
    post({ type: 'error', phase: 'generate', requestId, message: 'No model is loaded.' });
    return;
  }

  stopping.reset();
  stopRequested = false;
  let text = '';
  let numTokens = 0;
  const startedAt = performance.now();
  const streamer = new TextStreamer(generator.tokenizer, {
    skip_prompt: true,
    skip_special_tokens: true,
    callback_function: (chunk: string) => {
      if (chunk === '') return;
      text += chunk;
      post({ type: 'token', requestId, text: chunk });
    },
    token_callback_function: (tokens: bigint[]) => {
      numTokens += tokens.length;
    },
  });

  try {
    const output = await generator(messages, {
      ...generationConfig(options),
      streamer,
      stopping_criteria: stopping,
    });
    // Streaming is the source of truth. In v4 `generated_text` is the parsed message
    // list when chat messages are passed in, so only use it if nothing was streamed.
    if (text === '') text = extractGeneratedText(output);
    post({
      type: 'done',
      requestId,
      text,
      stopped: stopRequested,
      numTokens,
      durationMs: performance.now() - startedAt,
    });
  } catch (error) {
    console.error('[worker] generation failed', error);
    post({ type: 'error', phase: 'generate', requestId, message: errorMessage(error) });
  }
}

ctx.addEventListener('message', (event) => {
  const message = event.data;
  switch (message.type) {
    case 'stop':
      stopRequested = true;
      stopping.interrupt();
      break;
    case 'load':
      latestLoadId = message.loadId;
      // A reload cancels any generation still running.
      stopRequested = true;
      stopping.interrupt();
      enqueue(() => handleLoad(message));
      break;
    case 'generate':
      enqueue(() => handleGenerate(message));
      break;
  }
});
