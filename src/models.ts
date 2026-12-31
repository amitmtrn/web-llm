/**
 * The one and only chat model: Amit's fine-tuned Hebrew Gemma 3 1B Agent.
 * Pure constants and helpers. No DOM or transformers imports.
 *
 * The exported model lives on the Hugging Face Hub
 * (https://huggingface.co/amit7000/hebrew-gemma-3-1b-agent-onnx) and is downloaded from there
 * by Transformers.js. Nothing of it is committed to this repository.
 */

export interface ModelInfo {
  /** Hugging Face Hub repository id; also the id passed to Transformers.js. */
  readonly id: string;
  readonly label: string;
  /** How the weights are really quantized (the ONNX file name says q4, the weights are a q4/int8 hybrid). */
  readonly quantization: string;
  /** Total download size in MB (weights + tokenizer + configs). */
  readonly sizeMB: number;
  /** Number of external-data chunks next to `onnx/model_q4.onnx`. */
  readonly dataChunks: number;
}

export const MODEL: ModelInfo = Object.freeze({
  id: 'amit7000/hebrew-gemma-3-1b-agent-onnx',
  label: 'Hebrew Gemma 3 1B Agent',
  quantization: '4-bit/8-bit',
  sizeMB: 854,
  dataChunks: 10,
});

/** Where Transformers.js downloads models from (its default `env.remoteHost`). */
export const MODEL_HOST = 'https://huggingface.co/';
/** The branch the files are taken from (the Transformers.js default revision). */
export const MODEL_REVISION = 'main';

/** e.g. "Hebrew Gemma 3 1B Agent (4-bit/8-bit)". */
export function modelLabel(model: ModelInfo = MODEL): string {
  return `${model.label} (${model.quantization})`;
}

/** e.g. "Hebrew Gemma 3 1B Agent (4-bit/8-bit, ~854 MB)". */
export function modelDescription(model: ModelInfo = MODEL): string {
  return `${model.label} (${model.quantization}, ~${model.sizeMB} MB)`;
}

/** The model's page on the Hub: `https://huggingface.co/amit7000/hebrew-gemma-3-1b-agent-onnx`. */
export function modelRepoUrl(model: ModelInfo = MODEL): string {
  return `${MODEL_HOST}${model.id}`;
}

/**
 * The URL Transformers.js requests one model file from, e.g.
 * `https://huggingface.co/amit7000/hebrew-gemma-3-1b-agent-onnx/resolve/main/config.json`.
 */
export function modelFileUrl(file: string, model: ModelInfo = MODEL): string {
  return `${modelRepoUrl(model)}/resolve/${MODEL_REVISION}/${file}`;
}

/**
 * The ONNX files of a model, relative to its repository root: the graph plus its
 * external-data chunks (`_data`, `_data_1`, …), as Transformers.js names them for
 * `use_external_data_format: <chunks>`.
 */
export function onnxFiles(onnxFile: string, model: ModelInfo = MODEL): string[] {
  const files = [onnxFile];
  for (let i = 0; i < model.dataChunks; i++) files.push(`${onnxFile}_data${i === 0 ? '' : `_${i}`}`);
  return files;
}
