/**
 * Subject LoRA adapters: downloading / caching one, and the Transformers.js options that
 * load it. No DOM or transformers imports; `fetch` and the cache are passed in by tests.
 */
import {
  adapterFileName,
  adapterFileUrl,
  LORA_MODEL_FILE,
  loraExternalDataEntries,
  type ExternalDataEntry,
  type ModelInfo,
  type SubjectAdapter,
} from './models';
import type { FileProgressEvent } from './progress';
import { DTYPE } from './runtime';

/** Cache API bucket of the adapters, apart from the one Transformers.js keeps the base model in. */
export const ADAPTER_CACHE_NAME = 'web-llm-lora-adapters-v1';

export type AdapterCache = Pick<Cache, 'match' | 'put' | 'delete'>;

export interface AdapterIo {
  fetch: (url: string) => Promise<Response>;
  /** Resolves to null when there is no usable cache (e.g. private browsing). */
  openCache: () => Promise<AdapterCache | null>;
}

const browserIo: AdapterIo = {
  fetch: (url) => fetch(url),
  openCache: async () => {
    try {
      return await caches.open(ADAPTER_CACHE_NAME);
    } catch {
      return null;
    }
  },
};

/**
 * The adapter's weights, from the cache or else from the Hub (and then cached). Only a file
 * of exactly the expected size is used or cached: ONNX Runtime reads the tensors by offset,
 * so a truncated file must not get that far.
 */
export async function fetchAdapter(
  adapter: SubjectAdapter,
  onProgress: (event: FileProgressEvent) => void,
  io: AdapterIo = browserIo,
): Promise<Uint8Array> {
  const url = adapterFileUrl(adapter);
  const file = adapterFileName(adapter);
  const total = adapter.sizeBytes;
  const report = (loaded: number): void => onProgress({ file, status: 'progress', loaded, total });

  onProgress({ file, status: 'initiate' });
  report(0);

  const cache = await io.openCache();
  const cached = await readCached(cache, url);
  if (cached?.byteLength === total) {
    onProgress({ file, status: 'done', total });
    return cached;
  }
  if (cached) await cache?.delete(url).catch(() => false);

  const response = await io.fetch(url);
  if (!response.ok) throw new Error(`Failed to fetch the "${adapter.id}" adapter (HTTP ${response.status})`);
  const bytes = await readBody(response, total, report);
  if (bytes === null) {
    throw new Error(`Failed to fetch the "${adapter.id}" adapter: the file does not have the expected ${total} bytes`);
  }

  // Not fatal (e.g. the storage quota is full): it is just downloaded again next time.
  await cache
    ?.put(url, new Response(bytes, { headers: { 'content-length': String(total) } }))
    .catch((error: unknown) => console.warn('[adapter] could not cache the adapter', error));
  onProgress({ file, status: 'done', total });
  return bytes;
}

async function readCached(cache: AdapterCache | null, url: string): Promise<Uint8Array | null> {
  try {
    const hit = await cache?.match(url);
    return hit ? new Uint8Array(await hit.arrayBuffer()) : null;
  } catch {
    return null;
  }
}

/** Reads exactly `size` bytes; null if the body is shorter or longer than that. */
async function readBody(
  response: Response,
  size: number,
  report: (loaded: number) => void,
): Promise<Uint8Array<ArrayBuffer> | null> {
  const reader = response.body?.getReader();
  if (!reader) return null;
  const bytes = new Uint8Array(size);
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (loaded + value.byteLength > size) {
      await reader.cancel().catch(() => undefined);
      return null;
    }
    bytes.set(value, loaded);
    loaded += value.byteLength;
    report(loaded);
  }
  return loaded === size ? bytes : null;
}

export type ModelFileOptions =
  | { dtype: typeof DTYPE }
  | {
      model_file_name: string;
      dtype: 'fp32';
      use_external_data_format: false;
      session_options: { externalData: ExternalDataEntry[] };
    };

/**
 * The `pipeline()` options that pick the ONNX files: the plain `model_q4.onnx` without an
 * adapter, or the LoRA graph on top of the same base chunks with one.
 */
export function modelFileOptions(model: ModelInfo, adapterBytes: Uint8Array | null): ModelFileOptions {
  if (adapterBytes === null) return { dtype: DTYPE };
  return {
    model_file_name: LORA_MODEL_FILE,
    // Only means "no file name suffix": the weights are the same 4-bit/8-bit ones.
    dtype: 'fp32',
    // The chunks are named after model_q4.onnx, not after this graph, so they are listed by hand.
    use_external_data_format: false,
    session_options: { externalData: loraExternalDataEntries(model, adapterBytes) },
  };
}
