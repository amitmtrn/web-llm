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
/** The Transformers.js default revision. */
export const MODEL_REVISION = 'main';
/**
 * v2 of the JS agent model. Pinned to its commit, not 'main', so its file URLs differ from
 * v1's (commit 142bbbc, loaded as 'main') and the browser Cache API cannot serve stale v1 files.
 */
export const AGENT_MODEL_REVISION = 'ed46a787075e3777b461eac8294cd9f608d10e26';

export const CHAT_MODEL: ModelInfo = Object.freeze({
  id: 'amit7000/hebrew-gemma-3-1b-onnx',
  label: 'Hebrew Gemma 3 1B',
  quantization: '4-bit/8-bit',
  revision: MODEL_REVISION,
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
