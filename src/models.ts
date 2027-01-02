/**
 * Chat and Agent models. Pure constants and helpers. No DOM or transformers imports.
 */

export interface ModelInfo {
  readonly id: string;
  readonly label: string;
  readonly quantization: string;
  /** Hub revision (branch, tag or commit) the files are loaded from. Part of every file URL, so of the cache key. */
  readonly revision: string;
  readonly sizeMB: number;
  readonly dataChunks: number;
}

export const MODEL_HOST = 'https://huggingface.co/';
/** Pinned: this commit added the LoRA graph (`model_q4_lora.onnx`) next to the unchanged base model. */
export const CHAT_MODEL_REVISION = 'd19b2d2d64792b7aba995d08fe42d5a25180f1b3';
/**
 * v2 of the JS agent model. Pinned to its commit, not 'main', so its file URLs differ from
 * v1's (commit 142bbbc, loaded as 'main') and the browser Cache API cannot serve stale v1 files.
 */
export const AGENT_MODEL_REVISION = 'ed46a787075e3777b461eac8294cd9f608d10e26';

export const CHAT_MODEL: ModelInfo = Object.freeze({
  id: 'amit7000/hebrew-gemma-3-1b-onnx',
  label: 'Hebrew Gemma 3 1B',
  quantization: '4-bit/8-bit',
  revision: CHAT_MODEL_REVISION,
  sizeMB: 863,
  dataChunks: 10,
});

export const AGENT_MODEL: ModelInfo = Object.freeze({
  id: 'amit7000/hebrew-gemma-3-1b-js-agent-onnx',
  label: 'Hebrew Gemma 3 1B JS Agent',
  quantization: '4-bit/8-bit',
  revision: AGENT_MODEL_REVISION,
  // 862,537,278 bytes in total (862.54 MB), shown rounded.
  sizeMB: 863,
  dataChunks: 10,
});

export type AppMode = 'chat' | 'agent';

export function modelForMode(mode: AppMode): ModelInfo {
  return mode === 'chat' ? CHAT_MODEL : AGENT_MODEL;
}

/** The known model with this Hub id, or undefined. */
export function modelById(id: string): ModelInfo | undefined {
  return [CHAT_MODEL, AGENT_MODEL].find((model) => model.id === id);
}

export function modelLabel(model: ModelInfo): string {
  return `${model.label} (${model.quantization})`;
}

export function modelDescription(model: ModelInfo): string {
  return `${model.label} (${model.quantization}, ~${model.sizeMB} MB)`;
}

export function modelRepoUrl(model: ModelInfo): string {
  return `${MODEL_HOST}${model.id}`;
}

export function modelFileUrl(file: string, model: ModelInfo): string {
  return `${modelRepoUrl(model)}/resolve/${model.revision}/${file}`;
}

export function onnxFiles(onnxFile: string, model: ModelInfo): string[] {
  const files = [onnxFile];
  for (let i = 0; i < model.dataChunks; i++) files.push(`${onnxFile}_data${i === 0 ? '' : `_${i}`}`);
  return files;
}

// ---------------------------------------------------------------------------
// Subject LoRA adapters (Chat mode)
// ---------------------------------------------------------------------------

export type SubjectId = 'none' | 'civics' | 'water_cycle';

export interface SubjectAdapter {
  readonly id: Exclude<SubjectId, 'none'>;
  /** Hebrew name shown in the UI. */
  readonly label: string;
  /** Path of the weights in the adapters repository. */
  readonly file: string;
  /** Exact file size; a download or cache entry of another size is rejected. */
  readonly sizeBytes: number;
}

export const LORA_REPO_ID = 'amit7000/hebrew-gemma-3-1b-subject-loras';
export const LORA_REVISION = '739f1ce7df6b37e791bf774526ccfd6c1e3091e7';
/** The chat model's graph with LoRA inputs: `onnx/model_q4_lora.onnx` in the chat model repository. */
export const LORA_MODEL_FILE = 'model_q4_lora';
/** The external-data file name that graph reads the adapter weights from. */
export const LORA_EXTERNAL_DATA_NAME = 'model_q4.onnx_lora';

export const NO_SUBJECT_LABEL = 'ללא נושא';

/** To add a subject: extend `SubjectId` and add its entry here. The UI is built from this list. */
export const SUBJECT_ADAPTERS: readonly SubjectAdapter[] = Object.freeze([
  Object.freeze({ id: 'civics', label: 'אזרחות', file: 'civics/lora.bin', sizeBytes: 14_894_464 } as const),
  Object.freeze({ id: 'water_cycle', label: 'מחזור המים', file: 'water_cycle/lora.bin', sizeBytes: 14_894_464 } as const),
]);

/** The adapter of a subject; undefined for 'none' and for unknown ids. */
export function subjectById(id: string | null | undefined): SubjectAdapter | undefined {
  return SUBJECT_ADAPTERS.find((adapter) => adapter.id === id);
}

/** The adapter to load with a model: only the chat model has a LoRA graph. */
export function adapterForModel(modelId: string, subject: SubjectId | undefined): SubjectAdapter | undefined {
  return modelId === CHAT_MODEL.id ? subjectById(subject) : undefined;
}

export function adapterFileUrl(adapter: SubjectAdapter): string {
  return `${MODEL_HOST}${LORA_REPO_ID}/resolve/${LORA_REVISION}/${adapter.file}`;
}

/** Name shown in the progress list. */
export function adapterFileName(adapter: SubjectAdapter): string {
  return `LoRA ${adapter.file}`;
}

export function adapterSizeMB(adapter: SubjectAdapter): number {
  return Math.round(adapter.sizeBytes / 1e6);
}

/** An entry of ONNX Runtime's `externalData`. Transformers.js replaces a string `data` (a path in the repo) by the file. */
export interface ExternalDataEntry {
  path: string;
  data: string | Uint8Array;
}

/**
 * External data of the LoRA graph: the base model's own chunks plus the adapter. The chunks
 * are repo paths, so Transformers.js takes them from its cache under the same URLs as for
 * the base model, and nothing is downloaded twice.
 */
export function loraExternalDataEntries(model: ModelInfo, adapterBytes: Uint8Array): ExternalDataEntry[] {
  const chunks = onnxFiles('model_q4.onnx', model).slice(1);
  return [
    ...chunks.map((path) => ({ path, data: `onnx/${path}` })),
    { path: LORA_EXTERNAL_DATA_NAME, data: adapterBytes },
  ];
}
