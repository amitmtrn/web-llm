import { describe, expect, it } from 'vitest';
import { DEFAULT_MODEL_ID, findModel, modelOptionLabel, MODELS, resolveModelId } from '../src/models';

describe('model list', () => {
  it('offers the three WASM-friendly models, smallest first', () => {
    expect(MODELS.map((m) => m.id)).toEqual([
      'HuggingFaceTB/SmolLM2-135M-Instruct',
      'HuggingFaceTB/SmolLM2-360M-Instruct',
      'onnx-community/Qwen2.5-0.5B-Instruct',
    ]);
    const sizes = MODELS.map((m) => m.sizeMB);
    expect(sizes).toEqual([182, 388, 786]);
  });

  it('defaults to the smallest model', () => {
    expect(DEFAULT_MODEL_ID).toBe('HuggingFaceTB/SmolLM2-135M-Instruct');
    expect(MODELS[0]?.id).toBe(DEFAULT_MODEL_ID);
  });

  it('has unique ids', () => {
    expect(new Set(MODELS.map((m) => m.id)).size).toBe(MODELS.length);
  });
});

describe('resolveModelId', () => {
  it('keeps a known id', () => {
    expect(resolveModelId('HuggingFaceTB/SmolLM2-360M-Instruct')).toBe('HuggingFaceTB/SmolLM2-360M-Instruct');
  });

  it('falls back to the default for unknown, empty or missing ids', () => {
    expect(resolveModelId('someone/unknown-model')).toBe(DEFAULT_MODEL_ID);
    expect(resolveModelId('')).toBe(DEFAULT_MODEL_ID);
    expect(resolveModelId(null)).toBe(DEFAULT_MODEL_ID);
    expect(resolveModelId(undefined)).toBe(DEFAULT_MODEL_ID);
  });
});

describe('modelOptionLabel', () => {
  it('shows the q4 download size', () => {
    expect(modelOptionLabel(findModel('HuggingFaceTB/SmolLM2-135M-Instruct')!)).toBe(
      'SmolLM2 135M Instruct (q4, ~182 MB)',
    );
    expect(modelOptionLabel(findModel('HuggingFaceTB/SmolLM2-360M-Instruct')!)).toBe(
      'SmolLM2 360M Instruct (q4, ~388 MB)',
    );
  });

  it('flags the largest model as slower', () => {
    expect(modelOptionLabel(findModel('onnx-community/Qwen2.5-0.5B-Instruct')!)).toBe(
      'Qwen2.5 0.5B Instruct (q4, ~786 MB · slower, larger download)',
    );
  });
});
