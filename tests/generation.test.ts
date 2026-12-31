import { describe, expect, it } from 'vitest';
import {
  AGENT_MIN_NEW_TOKENS,
  agentGenerationOptions,
  GENERATION_DEFAULTS,
  generationConfig,
  MAX_NEW_TOKENS_RANGE,
  TEMPERATURE_RANGE,
} from '../src/generation';

describe('generation defaults', () => {
  it('are greedy, 256 new tokens, repetition penalty 1.1, n-gram blocking off', () => {
    expect(GENERATION_DEFAULTS).toMatchObject({
      temperature: 0,
      maxNewTokens: 256,
      repetitionPenalty: 1.1,
      noRepeatNgramSize: 0,
    });
  });

  it('sample with top_p 0.9 and top_k 64 when the temperature is raised', () => {
    expect(GENERATION_DEFAULTS).toMatchObject({ topP: 0.9, topK: 64 });
  });

  it('sit inside the ranges of the settings controls', () => {
    expect(GENERATION_DEFAULTS.temperature).toBeGreaterThanOrEqual(TEMPERATURE_RANGE.min);
    expect(GENERATION_DEFAULTS.temperature).toBeLessThanOrEqual(TEMPERATURE_RANGE.max);
    expect(GENERATION_DEFAULTS.maxNewTokens).toBeGreaterThanOrEqual(MAX_NEW_TOKENS_RANGE.min);
    expect(GENERATION_DEFAULTS.maxNewTokens).toBeLessThanOrEqual(MAX_NEW_TOKENS_RANGE.max);
  });
});

describe('generationConfig', () => {
  const defaults = { temperature: GENERATION_DEFAULTS.temperature, maxNewTokens: GENERATION_DEFAULTS.maxNewTokens };

  it('is greedy by default, with do_sample passed explicitly', () => {
    expect(generationConfig(defaults)).toEqual({
      max_new_tokens: 256,
      do_sample: false,
      repetition_penalty: 1.1,
    });
  });

  it('leaves no_repeat_ngram_size out when n-gram blocking is off (0)', () => {
    expect(generationConfig(defaults)).not.toHaveProperty('no_repeat_ngram_size');
    expect(generationConfig(defaults, 0)).not.toHaveProperty('no_repeat_ngram_size');
  });

  it('passes no_repeat_ngram_size only when it is above 0', () => {
    expect(generationConfig(defaults, 3).no_repeat_ngram_size).toBe(3);
  });

  it('sends no sampling parameters when greedy', () => {
    const config = generationConfig(defaults);
    expect(config).not.toHaveProperty('temperature');
    expect(config).not.toHaveProperty('top_p');
    expect(config).not.toHaveProperty('top_k');
  });

  it('samples when the temperature is above 0', () => {
    expect(generationConfig({ temperature: 0.3, maxNewTokens: 64 })).toEqual({
      max_new_tokens: 64,
      do_sample: true,
      temperature: 0.3,
      top_p: 0.9,
      top_k: 64,
      repetition_penalty: 1.1,
    });
  });

  it('treats a negative or invalid temperature as greedy', () => {
    expect(generationConfig({ temperature: -1, maxNewTokens: 200 }).do_sample).toBe(false);
    expect(generationConfig({ temperature: Number.NaN, maxNewTokens: 200 }).do_sample).toBe(false);
  });

  it('uses options.repetitionPenalty when provided, otherwise the default 1.1', () => {
    expect(generationConfig(defaults).repetition_penalty).toBe(1.1);
    expect(generationConfig({ ...defaults, repetitionPenalty: 1.0 }).repetition_penalty).toBe(1.0);
    expect(generationConfig({ ...defaults, repetitionPenalty: 1.3 }).repetition_penalty).toBe(1.3);
  });
});

describe('agent mode generation', () => {
  const defaults = { temperature: GENERATION_DEFAULTS.temperature, maxNewTokens: GENERATION_DEFAULTS.maxNewTokens };

  it('gives each step at least 384 new tokens, so a thought plus a tool call or answer fits', () => {
    expect(AGENT_MIN_NEW_TOKENS).toBe(384);
    expect(AGENT_MIN_NEW_TOKENS).toBeGreaterThan(GENERATION_DEFAULTS.maxNewTokens);
    expect(AGENT_MIN_NEW_TOKENS).toBeLessThanOrEqual(MAX_NEW_TOKENS_RANGE.max);
    expect(agentGenerationOptions(defaults)).toEqual({ temperature: 0, maxNewTokens: 384, repetitionPenalty: 1.0 });
    expect(agentGenerationOptions({ temperature: 0, maxNewTokens: 16 }).maxNewTokens).toBe(384);
  });

  it('keeps a higher limit the user chose, and the temperature', () => {
    expect(agentGenerationOptions({ temperature: 0.7, maxNewTokens: 1024 })).toEqual({ temperature: 0.7, maxNewTokens: 1024, repetitionPenalty: 1.0 });
    expect(agentGenerationOptions({ temperature: 0, maxNewTokens: Number.NaN }).maxNewTokens).toBe(384);
  });

  it('stays greedy with repetition penalty 1.0 (no penalty) so tool-call JSON is copied exactly', () => {
    expect(generationConfig(agentGenerationOptions(defaults))).toEqual({
      max_new_tokens: 384,
      do_sample: false,
      repetition_penalty: 1.0,
    });
  });

  it('does not change its input or the plain-chat defaults', () => {
    agentGenerationOptions(defaults);
    expect(defaults.maxNewTokens).toBe(256);
    expect(GENERATION_DEFAULTS.maxNewTokens).toBe(256);
  });
});
