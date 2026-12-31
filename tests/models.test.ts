import { existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

import { describe, expect, it } from 'vitest';
import {
  MODEL,
  MODEL_HOST,
  MODEL_REVISION,
  modelDescription,
  modelFileUrl,
  modelLabel,
  modelRepoUrl,
  onnxFiles,
} from '../src/models';
import { onnxFileName } from '../src/runtime';

describe('the model', () => {
  it('is the Hebrew Gemma 3 1B fine-tune on the Hugging Face Hub', () => {
    expect(MODEL.id).toBe('amit7000/hebrew-gemma-3-1b-agent-onnx');
    expect(MODEL.label).toBe('Hebrew Gemma 3 1B Agent');
  });

  it('is a Hugging Face Hub repository id (owner/name), not a local folder', () => {
    expect(MODEL.id).toMatch(/^[\w.-]+\/[\w.-]+$/);
  });

  it('cannot be mutated at runtime', () => {
    expect(Object.isFrozen(MODEL)).toBe(true);
  });

  it('is labelled with its real quantization (hybrid 4-bit/8-bit) and size', () => {
    expect(MODEL.quantization).toBe('4-bit/8-bit');
    expect(MODEL.sizeMB).toBe(854);
    expect(modelLabel()).toBe('Hebrew Gemma 3 1B Agent (4-bit/8-bit)');
    expect(modelDescription()).toBe('Hebrew Gemma 3 1B Agent (4-bit/8-bit, ~854 MB)');
  });
});

describe('model URLs', () => {
  it('uses the Hub host and the main branch (the Transformers.js defaults)', () => {
    expect(MODEL_HOST).toBe('https://huggingface.co/');
    expect(MODEL_REVISION).toBe('main');
  });

  it('links to the repository on the Hub', () => {
    expect(modelRepoUrl()).toBe('https://huggingface.co/amit7000/hebrew-gemma-3-1b-agent-onnx');
  });

  it('resolves files under …/resolve/main/', () => {
    expect(modelFileUrl('config.json')).toBe(
      'https://huggingface.co/amit7000/hebrew-gemma-3-1b-agent-onnx/resolve/main/config.json',
    );
    expect(modelFileUrl(onnxFileName())).toBe(
      'https://huggingface.co/amit7000/hebrew-gemma-3-1b-agent-onnx/resolve/main/onnx/model_q4.onnx',
    );
  });

  it('never points at this site or at the old 270M model', () => {
    for (const file of ['tokenizer.json', ...onnxFiles(onnxFileName())]) {
      const url = modelFileUrl(file);
      expect(url.startsWith('https://huggingface.co/')).toBe(true);
      expect(url).not.toContain('/web-llm/');
      expect(url).not.toContain('270m');
    }
  });
});

describe('onnxFiles', () => {
  it('lists the graph and its 10 external-data chunks', () => {
    expect(MODEL.dataChunks).toBe(10);
    expect(onnxFiles(onnxFileName())).toEqual([
      'onnx/model_q4.onnx',
      'onnx/model_q4.onnx_data',
      'onnx/model_q4.onnx_data_1',
      'onnx/model_q4.onnx_data_2',
      'onnx/model_q4.onnx_data_3',
      'onnx/model_q4.onnx_data_4',
      'onnx/model_q4.onnx_data_5',
      'onnx/model_q4.onnx_data_6',
      'onnx/model_q4.onnx_data_7',
      'onnx/model_q4.onnx_data_8',
      'onnx/model_q4.onnx_data_9',
    ]);
  });
});

// The model is downloaded from the Hub, so the site must not ship a copy of any model.
describe('public/', () => {
  it('holds no model files (GitHub Pages stays small)', () => {
    expect(existsSync(fileURLToPath(new URL('../public/models', import.meta.url)))).toBe(false);
  });
});
