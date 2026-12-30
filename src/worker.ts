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
// these as hashed assets under `base` (/web-llm/assets/…). This is the plain CPU build:
// the only one needed for the WASM execution provider, in every browser. (Despite the
// "threaded" file name it runs single-threaded when numThreads is 1.)
import ortMjsUrl from 'onnxruntime-web/ort-wasm-simd-threaded.mjs?url';
import ortWasmUrl from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url';

import { extractGeneratedText } from './chat';
import { generationConfig } from './generation';
import { localModelPath, MODEL } from './models';
import { reuseProbeResponses, type FetchLike } from './probeFetch';
import type { UiToWorker, WorkerToUi } from './protocol';
import { RUNTIME, WASM_NUM_THREADS } from './runtime';

interface WorkerScope {
  postMessage(message: WorkerToUi): void;
  addEventListener(type: 'message', listener: (event: MessageEvent<UiToWorker>) => void): void;
  location: { href: string };
}
const ctx = self as unknown as WorkerScope;
const post = (message: WorkerToUi): void => ctx.postMessage(message);

// The model is served from this site itself (GitHub Pages, same origin):
// <base>models/hebrew-gemma-270m/…, e.g. /web-llm/models/hebrew-gemma-270m/onnx/model_q4.onnx.
// Nothing is fetched from the Hugging Face Hub. Transformers.js still stores the fetched
// files in the browser Cache API, so later visits load from disk.
env.allowLocalModels = true;
env.allowRemoteModels = false;
env.localModelPath = localModelPath(import.meta.env.BASE_URL, ctx.location.href);
// Transformers.js asks for every local file twice (once for its size, once for its content);
// let the second request reuse the first response instead of downloading the chunk again.
const modelsUrl = new URL(env.localModelPath, ctx.location.href).href;
const isModelFile = (url: string): boolean => new URL(url, ctx.location.href).href.startsWith(modelsUrl);
env.fetch = reuseProbeResponses(env.fetch as FetchLike, isModelFile);

const onnxWasm = env.backends.onnx?.wasm;
if (onnxWasm) {
  // GitHub Pages cannot send COOP/COEP headers, so the page is never cross-origin
  // isolated and SharedArrayBuffer (WASM threads) is unavailable. Say so explicitly
  // instead of letting onnxruntime probe for it.
  onnxWasm.numThreads = WASM_NUM_THREADS;
  // Without this, Transformers.js would point at a CDN copy of the runtime.
  const absolute = (url: string): string => new URL(url, ctx.location.href).href;
  onnxWasm.wasmPaths = { mjs: absolute(ortMjsUrl), wasm: absolute(ortWasmUrl) };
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
 * reply is finished. Yielding once per token keeps the worker responsive.
 */
function makeInterruptible(pipe: TextGenerationPipeline): void {
  const model = pipe.model as unknown as { forward: (...args: unknown[]) => Promise<unknown> };
  const forward = model.forward.bind(model);
  model.forward = async (...args) => {
    await yieldToEventLoop();
    return forward(...args);
  };
}

function createGenerator(modelId: string, loadId: number): Promise<TextGenerationPipeline> {
  return pipeline('text-generation', modelId, {
    device: RUNTIME.device, // always 'wasm'
    dtype: RUNTIME.dtype,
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

async function handleLoad(message: Extract<UiToWorker, { type: 'load' }>): Promise<void> {
  const { loadId, modelId } = message;
  await disposeGenerator();

  if (modelId !== MODEL.id) {
    post({ type: 'error', phase: 'load', loadId, message: `Unknown model "${modelId}".` });
    return;
  }

  if (loadId !== latestLoadId) return; // superseded by a newer load
  try {
    const loaded = await createGenerator(modelId, loadId);
    if (loadId !== latestLoadId) {
      await loaded.dispose().catch(() => undefined);
      return;
    }
    makeInterruptible(loaded);
    generator = loaded;
    post({ type: 'ready', loadId, modelId });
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
