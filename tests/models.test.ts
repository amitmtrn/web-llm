import { existsSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

import { describe, expect, it } from 'vitest';
import {
  adapterFileUrl,
  adapterForModel,
  adapterSizeMB,
  AGENT_MODEL,
  AGENT_MODEL_REVISION,
  CHAT_MODEL,
  LORA_EXTERNAL_DATA_NAME,
  LORA_MODEL_FILE,
  LORA_REPO_ID,
  LORA_REVISION,
  loraExternalDataEntries,
  MODEL_HOST,
  modelDescription,
  modelFileUrl,
  modelById,
  modelForMode,
  modelLabel,
  modelRepoUrl,
  onnxFiles,
  SUBJECT_ADAPTERS,
  subjectById,
} from '../src/models';
import { onnxFileName } from '../src/runtime';

describe('CHAT_MODEL', () => {
  it('is the Hebrew Gemma 3 1B chat model on the Hugging Face Hub', () => {
    expect(CHAT_MODEL.id).toBe('amit7000/hebrew-gemma-3-1b-onnx');
    expect(CHAT_MODEL.label).toBe('Hebrew Gemma 3 1B');
  });

  it('is a Hugging Face Hub repository id (owner/name), not a local folder', () => {
    expect(CHAT_MODEL.id).toMatch(/^[\w.-]+\/[\w.-]+$/);
  });

  it('cannot be mutated at runtime', () => {
    expect(Object.isFrozen(CHAT_MODEL)).toBe(true);
  });

  it('is labelled with its real quantization (hybrid 4-bit/8-bit) and size', () => {
    expect(CHAT_MODEL.quantization).toBe('4-bit/8-bit');
    expect(CHAT_MODEL.sizeMB).toBe(863);
    expect(modelLabel(CHAT_MODEL)).toBe('Hebrew Gemma 3 1B (4-bit/8-bit)');
    expect(modelDescription(CHAT_MODEL)).toBe('Hebrew Gemma 3 1B (4-bit/8-bit, ~863 MB)');
  });
});

describe('AGENT_MODEL', () => {
  it('is the Hebrew Gemma 3 1B JS Agent model on the Hugging Face Hub', () => {
    expect(AGENT_MODEL.id).toBe('amit7000/hebrew-gemma-3-1b-js-agent-onnx');
    expect(AGENT_MODEL.label).toBe('Hebrew Gemma 3 1B JS Agent');
  });

  it('is a Hugging Face Hub repository id (owner/name), not a local folder', () => {
    expect(AGENT_MODEL.id).toMatch(/^[\w.-]+\/[\w.-]+$/);
  });

  it('cannot be mutated at runtime', () => {
    expect(Object.isFrozen(AGENT_MODEL)).toBe(true);
  });

  it('is labelled with its real quantization (hybrid 4-bit/8-bit) and size', () => {
    expect(AGENT_MODEL.quantization).toBe('4-bit/8-bit');
    // The real total download is 862,537,278 bytes.
    expect(AGENT_MODEL.sizeMB).toBe(Math.round(862_537_278 / 1e6));
    expect(AGENT_MODEL.sizeMB).toBe(863);
    expect(modelLabel(AGENT_MODEL)).toBe('Hebrew Gemma 3 1B JS Agent (4-bit/8-bit)');
    expect(modelDescription(AGENT_MODEL)).toBe('Hebrew Gemma 3 1B JS Agent (4-bit/8-bit, ~863 MB)');
  });
});

describe('modelForMode', () => {
  it('returns CHAT_MODEL for chat mode and AGENT_MODEL for agent mode', () => {
    expect(modelForMode('chat')).toBe(CHAT_MODEL);
    expect(modelForMode('agent')).toBe(AGENT_MODEL);
  });
});

describe('model URLs', () => {
  it('uses the Hub host, and pins the chat model to the commit that has the LoRA graph', () => {
    expect(MODEL_HOST).toBe('https://huggingface.co/');
    expect(CHAT_MODEL.revision).toBe('d19b2d2d64792b7aba995d08fe42d5a25180f1b3');
  });

  it('pins the agent model to the v2 commit', () => {
    expect(AGENT_MODEL_REVISION).toBe('ed46a787075e3777b461eac8294cd9f608d10e26');
    expect(AGENT_MODEL.revision).toBe(AGENT_MODEL_REVISION);
    expect(AGENT_MODEL.revision).toMatch(/^[0-9a-f]{40}$/);
    expect(AGENT_MODEL.revision.startsWith('142bbbc')).toBe(false); // v1
  });

  it('puts the pinned revision in every agent model file URL, so v1 cache entries never match', () => {
    const files = ['config.json', 'generation_config.json', 'tokenizer.json', 'tokenizer_config.json', ...onnxFiles(onnxFileName(), AGENT_MODEL)];
    expect(files).toHaveLength(15);
    for (const file of files) {
      const url = modelFileUrl(file, AGENT_MODEL);
      expect(url).toBe(
        `https://huggingface.co/amit7000/hebrew-gemma-3-1b-js-agent-onnx/resolve/ed46a787075e3777b461eac8294cd9f608d10e26/${file}`,
      );
      expect(url).not.toContain('/resolve/main/');
    }
  });

  it('puts the pinned revision in every chat model file URL', () => {
    for (const file of ['config.json', 'tokenizer.json', ...onnxFiles(onnxFileName(), CHAT_MODEL)]) {
      expect(modelFileUrl(file, CHAT_MODEL)).toBe(`https://huggingface.co/amit7000/hebrew-gemma-3-1b-onnx/resolve/d19b2d2d64792b7aba995d08fe42d5a25180f1b3/${file}`);
    }
  });

  it('passes the model revision to Transformers.js in the worker', () => {
    const worker = readFileSync(fileURLToPath(new URL('../src/worker.ts', import.meta.url)), 'utf8');
    expect(worker).toMatch(/pipeline\('text-generation', model\.id, \{[^}]*?\brevision: model\.revision,/);
  });

  it('links to the repositories on the Hub', () => {
    expect(modelRepoUrl(CHAT_MODEL)).toBe('https://huggingface.co/amit7000/hebrew-gemma-3-1b-onnx');
    expect(modelRepoUrl(AGENT_MODEL)).toBe('https://huggingface.co/amit7000/hebrew-gemma-3-1b-js-agent-onnx');
  });

  it('resolves files under …/resolve/<revision>/', () => {
    expect(modelFileUrl('config.json', CHAT_MODEL)).toBe(
      'https://huggingface.co/amit7000/hebrew-gemma-3-1b-onnx/resolve/d19b2d2d64792b7aba995d08fe42d5a25180f1b3/config.json',
    );
    expect(modelFileUrl(onnxFileName(), AGENT_MODEL)).toBe(
      'https://huggingface.co/amit7000/hebrew-gemma-3-1b-js-agent-onnx/resolve/ed46a787075e3777b461eac8294cd9f608d10e26/onnx/model_q4.onnx',
    );
  });

  it('never points at this site or at the old 270M model', () => {
    for (const model of [CHAT_MODEL, AGENT_MODEL]) {
      for (const file of ['tokenizer.json', ...onnxFiles(onnxFileName(), model)]) {
        const url = modelFileUrl(file, model);
        expect(url.startsWith('https://huggingface.co/')).toBe(true);
        expect(url).not.toContain('/web-llm/');
        expect(url).not.toContain('270m');
      }
    }
  });
});

describe('modelById', () => {
  it('finds the two known models and nothing else', () => {
    expect(modelById(CHAT_MODEL.id)).toBe(CHAT_MODEL);
    expect(modelById(AGENT_MODEL.id)).toBe(AGENT_MODEL);
    expect(modelById('amit7000/unknown')).toBeUndefined();
    expect(modelById('')).toBeUndefined();
  });
});

describe('onnxFiles', () => {
  it('lists the graph and its 10 external-data chunks', () => {
    expect(CHAT_MODEL.dataChunks).toBe(10);
    expect(AGENT_MODEL.dataChunks).toBe(10);
    expect(onnxFiles(onnxFileName(), CHAT_MODEL)).toEqual([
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

describe('subject LoRA adapters', () => {
  it('lists the two subjects with their Hebrew labels and sizes', () => {
    expect(SUBJECT_ADAPTERS.map((a) => [a.id, a.label, a.sizeBytes, adapterSizeMB(a)])).toEqual([
      ['civics', 'אזרחות', 14_894_464, 15],
      ['water_cycle', 'מחזור המים', 14_894_464, 15],
    ]);
  });

  it('pins the repository, the revision and the graph names', () => {
    expect(LORA_REPO_ID).toBe('amit7000/hebrew-gemma-3-1b-subject-loras');
    expect(LORA_REVISION).toBe('739f1ce7df6b37e791bf774526ccfd6c1e3091e7');
    expect(LORA_MODEL_FILE).toBe('model_q4_lora');
    expect(LORA_EXTERNAL_DATA_NAME).toBe('model_q4.onnx_lora');
    expect(SUBJECT_ADAPTERS.map(adapterFileUrl)).toEqual(
      ['civics', 'water_cycle'].map(
        (id) =>
          `https://huggingface.co/amit7000/hebrew-gemma-3-1b-subject-loras/resolve/739f1ce7df6b37e791bf774526ccfd6c1e3091e7/${id}/lora.bin`,
      ),
    );
  });

  it('finds adapters by id; none, unknown and missing ids have none', () => {
    expect(subjectById('civics')).toBe(SUBJECT_ADAPTERS[0]);
    expect(subjectById('water_cycle')).toBe(SUBJECT_ADAPTERS[1]);
    for (const id of ['none', 'history', '', null, undefined]) expect(subjectById(id)).toBeUndefined();
  });

  it('applies to the chat model only', () => {
    expect(adapterForModel(CHAT_MODEL.id, 'civics')?.id).toBe('civics');
    expect(adapterForModel(CHAT_MODEL.id, 'none')).toBeUndefined();
    expect(adapterForModel(CHAT_MODEL.id, undefined)).toBeUndefined();
    expect(adapterForModel(AGENT_MODEL.id, 'civics')).toBeUndefined();
  });

  it('lists the 10 base chunks as repo paths, plus the adapter bytes', () => {
    const bytes = new Uint8Array([1, 2, 3]);
    const entries = loraExternalDataEntries(CHAT_MODEL, bytes);
    expect(entries).toHaveLength(11);
    expect(entries[0]).toEqual({ path: 'model_q4.onnx_data', data: 'onnx/model_q4.onnx_data' });
    expect(entries[9]).toEqual({ path: 'model_q4.onnx_data_9', data: 'onnx/model_q4.onnx_data_9' });
    expect(entries[10]!.path).toBe('model_q4.onnx_lora');
    expect(entries[10]!.data).toBe(bytes);
    // The same files as the base model's, so the same cache entries.
    expect(entries.slice(0, 10).map((e) => e.data)).toEqual(onnxFiles(onnxFileName(), CHAT_MODEL).slice(1));
  });
});

describe('public/', () => {
  it('holds no model files (GitHub Pages stays small)', () => {
    expect(existsSync(fileURLToPath(new URL('../public/models', import.meta.url)))).toBe(false);
  });
});
