/// <reference types="vite/client" />
/**
 * Retrieval worker: embeds the question with multilingual-e5-small (Transformers.js on the
 * CPU) and searches the subject's notes. Apart from the chat model's worker, which is
 * replaced on every reload. It is only started by the first RAG question.
 */
import { env, pipeline, type FeatureExtractionPipeline, type ProgressInfo } from '@huggingface/transformers';
// The self-hosted CPU-only runtime, the same files as the chat model's WASM backend.
import ortMjsUrl from 'onnxruntime-web/ort-wasm-simd-threaded.mjs?url';
import ortWasmUrl from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url';

import { browserIo } from '../download';
import type { FileProgressEvent } from '../progress';
import { wasmThreadCount } from '../runtime';
import { EMBEDDING_MODEL, EMBEDDING_MODEL_FILES, embeddingModelFileUrl, RAG_CACHE_NAME, type Subject } from './config';
import { loadKnowledge, retrieve, type LoadedKnowledge, type Source } from './knowledge';
import type { RagToUi, UiToRag } from './protocol';

interface WorkerScope {
  postMessage(message: RagToUi): void;
  addEventListener(type: 'message', listener: (event: MessageEvent<UiToRag>) => void): void;
  location: { href: string };
  crossOriginIsolated?: boolean;
  navigator?: { hardwareConcurrency?: number };
}
const ctx = self as unknown as WorkerScope;
const post = (message: RagToUi): void => ctx.postMessage(message);
const absolute = (url: string): string => new URL(url, ctx.location.href).href;
const report = (event: FileProgressEvent): void => post({ type: 'progress', ...event });

env.allowRemoteModels = true;
env.allowLocalModels = false;
const onnxWasm = env.backends.onnx?.wasm;
if (onnxWasm) {
  onnxWasm.numThreads = wasmThreadCount(ctx.crossOriginIsolated === true, ctx.navigator?.hardwareConcurrency);
  onnxWasm.wasmPaths = { mjs: absolute(ortMjsUrl), wasm: absolute(ortWasmUrl) };
}

interface Embedder {
  embedQuery: (question: string) => Promise<ArrayLike<number>>;
  source: Source;
}

/** Whether Transformers.js will find the model in its own cache. */
async function modelIsCached(): Promise<boolean> {
  try {
    const cache = await caches.open(env.cacheKey);
    // Transformers.js adds a version parameter to the key of some files (tokenizer_config.json).
    const inCache = (name: string) => cache.match(embeddingModelFileUrl(name), { ignoreSearch: true });
    const hits = await Promise.all(EMBEDDING_MODEL_FILES.map((file) => inCache(file.name)));
    return hits.every((hit) => hit !== undefined);
  } catch {
    return false;
  }
}

async function loadEmbedder(): Promise<Embedder> {
  // Announced up front, so the progress list and its total are complete from the start.
  for (const file of EMBEDDING_MODEL_FILES) report({ file: file.name, status: 'initiate' });
  const source: Source = (await modelIsCached()) ? 'cache' : 'network';
  const extract = (await pipeline('feature-extraction', EMBEDDING_MODEL.id, {
    revision: EMBEDDING_MODEL.revision,
    dtype: EMBEDDING_MODEL.dtype,
    device: 'wasm',
    progress_callback: (info: ProgressInfo) => {
      if (info.status === 'progress') {
        report({ file: info.file, status: 'progress', loaded: info.loaded, total: info.total });
      } else if (info.status === 'done') {
        report({ file: info.file, status: 'done' });
      }
    },
  })) as FeatureExtractionPipeline;
  return {
    source,
    // The same prefix, pooling and normalization the passage embeddings were made for.
    embedQuery: async (question) =>
      (await extract(`query: ${question}`, { pooling: 'mean', normalize: true })).data as Float32Array,
  };
}

// Each is loaded once. A failed load is never retried here: the UI replaces the worker.
let embedder: Promise<Embedder> | null = null;
const knowledge = new Map<Subject, Promise<LoadedKnowledge>>();

function knowledgeOf(subject: Subject): Promise<LoadedKnowledge> {
  let loading = knowledge.get(subject);
  if (!loading) {
    loading = loadKnowledge(subject, absolute(import.meta.env.BASE_URL), report, browserIo(RAG_CACHE_NAME));
    knowledge.set(subject, loading);
  }
  return loading;
}

async function handle({ id, subject, question }: UiToRag): Promise<void> {
  try {
    embedder ??= loadEmbedder();
    const [model, notes] = await Promise.all([embedder, knowledgeOf(subject)]);
    post({ type: 'loaded', subject, model: model.source, knowledge: notes.source });
    post({ type: 'result', id, retrieval: retrieve(notes.knowledge, question, await model.embedQuery(question)) });
  } catch (error) {
    console.warn('[rag] retrieval failed', error);
    const message = error instanceof Error ? error.message || error.name : `ONNX Runtime error: ${String(error)}`;
    post({ type: 'error', id, message });
  }
}

/** One question at a time. */
let queue: Promise<void> = Promise.resolve();
ctx.addEventListener('message', (event) => {
  const message = event.data;
  queue = queue.then(() => handle(message));
});
