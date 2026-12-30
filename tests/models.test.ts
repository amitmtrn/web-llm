import { existsSync, readFileSync, statSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

import { describe, expect, it } from 'vitest';
import {
  localModelPath,
  MODEL,
  modelDescription,
  modelFilePath,
  modelLabel,
  MODELS_DIR,
  onnxFiles,
} from '../src/models';
import { onnxFileName } from '../src/runtime';

describe('the model', () => {
  it('is the Hebrew Gemma 3 270M fine-tune, served from this site', () => {
    expect(MODEL.id).toBe('hebrew-gemma-270m');
    expect(MODEL.label).toBe('Hebrew Gemma 3 270M');
    expect(MODELS_DIR).toBe('models/');
  });

  it('is not a Hugging Face Hub repository id', () => {
    expect(MODEL.id).not.toContain('/');
  });

  it('cannot be mutated at runtime', () => {
    expect(Object.isFrozen(MODEL)).toBe(true);
  });

  it('is labelled with its real quantization (8-bit), not the q4 file name', () => {
    expect(MODEL.quantization).toBe('8-bit');
    expect(modelLabel()).toBe('Hebrew Gemma 3 270M (8-bit)');
    expect(modelDescription()).toBe('Hebrew Gemma 3 270M (8-bit, ~364 MB)');
    expect(modelDescription()).not.toMatch(/q4|4-bit/i);
  });
});

describe('localModelPath', () => {
  it('points at the Pages base from the built worker', () => {
    expect(localModelPath('/web-llm/', 'https://amitmtrn.github.io/web-llm/assets/worker-abc123.js')).toBe(
      '/web-llm/models/',
    );
  });

  it('works in dev and preview', () => {
    expect(localModelPath('/web-llm/', 'http://localhost:5173/web-llm/src/worker.ts?worker_file&type=module')).toBe(
      '/web-llm/models/',
    );
    expect(localModelPath('/web-llm/', 'http://localhost:4173/web-llm/assets/worker-abc123.js')).toBe('/web-llm/models/');
  });

  it('tolerates a base without a trailing slash, a root base and a relative base', () => {
    expect(localModelPath('/web-llm', 'https://example.org/web-llm/assets/w.js')).toBe('/web-llm/models/');
    expect(localModelPath('/', 'https://example.org/assets/w.js')).toBe('/models/');
    expect(localModelPath('../', 'https://example.org/web-llm/assets/w.js')).toBe('/web-llm/models/');
  });

  it('is a path, not an absolute URL (Transformers.js skips the local lookup for URLs)', () => {
    const path = localModelPath('/web-llm/', 'https://amitmtrn.github.io/web-llm/assets/worker-abc123.js');
    expect(path.startsWith('/')).toBe(true);
    expect(() => new URL(path)).toThrow();
  });

  it('makes the site request /web-llm/models/hebrew-gemma-270m/…', () => {
    const path = localModelPath('/web-llm/', 'https://amitmtrn.github.io/web-llm/assets/worker-abc123.js');
    expect(modelFilePath(path, 'onnx/model_q4.onnx')).toBe('/web-llm/models/hebrew-gemma-270m/onnx/model_q4.onnx');
    expect(modelFilePath(path, 'tokenizer.json')).toBe('/web-llm/models/hebrew-gemma-270m/tokenizer.json');
  });
});

describe('onnxFiles', () => {
  it('lists the graph and its 4 external-data chunks', () => {
    expect(onnxFiles(onnxFileName())).toEqual([
      'onnx/model_q4.onnx',
      'onnx/model_q4.onnx_data',
      'onnx/model_q4.onnx_data_1',
      'onnx/model_q4.onnx_data_2',
      'onnx/model_q4.onnx_data_3',
    ]);
  });
});

// The model is committed to the repository and deployed with the site, so its files are
// checked here: a missing chunk or a file GitHub would reject should fail the build.
describe('model files in public/', () => {
  const dir = fileURLToPath(new URL(`../public/${MODELS_DIR}${MODEL.id}/`, import.meta.url));
  const files = [
    'config.json',
    'generation_config.json',
    'tokenizer.json',
    'tokenizer_config.json',
    ...onnxFiles(onnxFileName()),
  ];

  it('has every file Transformers.js loads', () => {
    expect(files.filter((file) => !existsSync(dir + file))).toEqual([]);
  });

  it('keeps every file under GitHub’s 100 MB limit (no git LFS)', () => {
    const tooBig = files.filter((file) => statSync(dir + file).size >= 100 * 1024 * 1024);
    expect(tooBig).toEqual([]);
  });

  it('adds up to the advertised download size', () => {
    const bytes = files.reduce((sum, file) => sum + statSync(dir + file).size, 0);
    expect(Math.round(bytes / 1e6)).toBe(MODEL.sizeMB);
  });

  it('declares the same number of external-data chunks in config.json', () => {
    const config = JSON.parse(readFileSync(dir + 'config.json', 'utf8')) as {
      'transformers.js_config'?: { use_external_data_format?: number };
    };
    expect(config['transformers.js_config']?.use_external_data_format).toBe(MODEL.dataChunks);
  });

  it('ships a chat template', () => {
    const config = JSON.parse(readFileSync(dir + 'tokenizer_config.json', 'utf8')) as { chat_template?: string };
    expect(config.chat_template).toContain('<start_of_turn>');
  });
});
