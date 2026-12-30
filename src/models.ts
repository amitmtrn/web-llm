export interface ModelOption {
  id: string;
  label: string;
  /** Approximate download size in MB of the q4 ONNX weights (onnx/model_q4.onnx). */
  sizeMB: number;
  /** Optional caveat shown in the picker. */
  note?: string;
}

/** Smallest (fastest on CPU) first. Every entry must publish `onnx/model_q4.onnx`. */
export const MODELS: readonly ModelOption[] = [
  {
    id: 'HuggingFaceTB/SmolLM2-135M-Instruct',
    label: 'SmolLM2 135M Instruct',
    sizeMB: 182,
  },
  {
    id: 'HuggingFaceTB/SmolLM2-360M-Instruct',
    label: 'SmolLM2 360M Instruct',
    sizeMB: 388,
  },
  {
    id: 'onnx-community/Qwen2.5-0.5B-Instruct',
    label: 'Qwen2.5 0.5B Instruct',
    sizeMB: 786,
    note: 'slower, larger download',
  },
];

export const DEFAULT_MODEL_ID = 'HuggingFaceTB/SmolLM2-135M-Instruct';

export function findModel(id: string | null | undefined): ModelOption | undefined {
  return MODELS.find((m) => m.id === id);
}

/** Returns `id` if it is a known model, otherwise the default model id. */
export function resolveModelId(id: string | null | undefined): string {
  return findModel(id)?.id ?? DEFAULT_MODEL_ID;
}

/** e.g. "Qwen2.5 0.5B Instruct (q4, ~786 MB · slower, larger download)". */
export function modelOptionLabel(model: ModelOption): string {
  return `${model.label} (q4, ~${model.sizeMB} MB${model.note ? ` · ${model.note}` : ''})`;
}
