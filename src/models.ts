/**
 * Chat and Agent models. Pure constants and helpers. No DOM or transformers imports.
 */

export interface ModelInfo {
  readonly id: string;
  readonly label: string;
  readonly quantization: string;
  readonly sizeMB: number;
  readonly dataChunks: number;
}

export const CHAT_MODEL: ModelInfo = Object.freeze({
  id: 'amit7000/hebrew-gemma-3-1b-onnx',
  label: 'Hebrew Gemma 3 1B',
  quantization: '4-bit/8-bit',
  sizeMB: 863,
  dataChunks: 10,
});

export const AGENT_MODEL: ModelInfo = Object.freeze({
  id: 'amit7000/hebrew-gemma-3-1b-js-agent-onnx',
  label: 'Hebrew Gemma 3 1B JS Agent',
  quantization: '4-bit/8-bit',
  sizeMB: 854,
  dataChunks: 10,
});

export type AppMode = 'chat' | 'agent';

export function modelForMode(mode: AppMode): ModelInfo {
  return mode === 'chat' ? CHAT_MODEL : AGENT_MODEL;
}

export const MODEL_HOST = 'https://huggingface.co/';
export const MODEL_REVISION = 'main';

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
  return `${modelRepoUrl(model)}/resolve/${MODEL_REVISION}/${file}`;
}

export function onnxFiles(onnxFile: string, model: ModelInfo): string[] {
  const files = [onnxFile];
  for (let i = 0; i < model.dataChunks; i++) files.push(`${onnxFile}_data${i === 0 ? '' : `_${i}`}`);
  return files;
}
