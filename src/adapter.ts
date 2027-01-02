/**
 * Subject LoRA adapters: downloading / caching one, and the Transformers.js options that
 * load it. No DOM or transformers imports; `fetch` and the cache are passed in by tests.
 */
import { browserIo, fetchCachedFile, type FileCache, type FileIo } from './download';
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

export type AdapterCache = FileCache;
export type AdapterIo = FileIo;

/**
 * The adapter's weights, from the cache or else from the Hub (and then cached). Only a file
 * of exactly the expected size is used or cached: ONNX Runtime reads the tensors by offset,
 * so a truncated file must not get that far.
 */
export async function fetchAdapter(
  adapter: SubjectAdapter,
  onProgress: (event: FileProgressEvent) => void,
  io: AdapterIo = browserIo(ADAPTER_CACHE_NAME),
): Promise<Uint8Array> {
  const file = {
    url: adapterFileUrl(adapter),
    name: adapterFileName(adapter),
    description: `the "${adapter.id}" adapter`,
    sizeBytes: adapter.sizeBytes,
  };
  return (await fetchCachedFile(file, onProgress, io)).bytes;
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
