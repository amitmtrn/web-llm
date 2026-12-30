/**
 * The one and only chat model: Amit's fine-tuned Hebrew Gemma 3 270M.
 * Pure constants and helpers. No DOM or transformers imports.
 *
 * The exported model is committed to this repository under
 * `public/models/hebrew-gemma-270m/` and served by GitHub Pages from the same origin
 * as the app. Nothing is downloaded from the Hugging Face Hub.
 */

export interface ModelInfo {
  /** Folder name under `models/`; also the id passed to Transformers.js. */
  readonly id: string;
  readonly label: string;
  /** How the weights are really quantized (the ONNX file name says q4, the weights are int8). */
  readonly quantization: string;
  /** Total download size in MB (weights + tokenizer + configs). */
  readonly sizeMB: number;
  /** Number of external-data chunks next to `onnx/model_q4.onnx`. */
  readonly dataChunks: number;
}

export const MODEL: ModelInfo = Object.freeze({
  id: 'hebrew-gemma-270m',
  label: 'Hebrew Gemma 3 270M',
  quantization: '8-bit',
  sizeMB: 364,
  dataChunks: 4,
});

/** Site-relative folder that holds one sub-folder per model. */
export const MODELS_DIR = 'models/';

/** e.g. "Hebrew Gemma 3 270M (8-bit)". */
export function modelLabel(model: ModelInfo = MODEL): string {
  return `${model.label} (${model.quantization})`;
}

/** e.g. "Hebrew Gemma 3 270M (8-bit, ~364 MB)". */
export function modelDescription(model: ModelInfo = MODEL): string {
  return `${model.label} (${model.quantization}, ~${model.sizeMB} MB)`;
}

/**
 * Root-relative path of the models folder on this site, for `env.localModelPath`:
 * `/web-llm/models/` in dev, preview and on GitHub Pages.
 *
 * It must stay a path, not an absolute `https://…` URL: Transformers.js 4.4.0 only looks
 * for a local file when the local path is not a URL, so with an absolute URL it reports
 * the tokenizer as missing and refuses to load. `fetch()` resolves the path against the
 * worker's own origin.
 *
 * @param baseUrl Vite's `import.meta.env.BASE_URL` (`/web-llm/`).
 * @param locationHref The page or worker URL, used to resolve a relative `baseUrl`.
 */
export function localModelPath(baseUrl: string, locationHref: string): string {
  const base = baseUrl.endsWith('/') ? baseUrl : `${baseUrl}/`;
  return new URL(base + MODELS_DIR, locationHref).pathname;
}

/** Site path of one model file, e.g. `/web-llm/models/hebrew-gemma-270m/config.json`. */
export function modelFilePath(modelsPath: string, file: string, model: ModelInfo = MODEL): string {
  return `${modelsPath}${model.id}/${file}`;
}

/**
 * The ONNX files of a model, relative to its folder: the graph plus its external-data
 * chunks (`_data`, `_data_1`, …), as Transformers.js names them for
 * `use_external_data_format: <chunks>`.
 */
export function onnxFiles(onnxFile: string, model: ModelInfo = MODEL): string[] {
  const files = [onnxFile];
  for (let i = 0; i < model.dataChunks; i++) files.push(`${onnxFile}_data${i === 0 ? '' : `_${i}`}`);
  return files;
}
