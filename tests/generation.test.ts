import { describe, expect, it } from 'vitest';
import { GENERATION_DEFAULTS, generationConfig, MAX_NEW_TOKENS_RANGE, TEMPERATURE_RANGE } from '../src/generation';

describe('generation defaults', () => {
  it('are greedy, 200 new tokens, repetition penalty 1.1, n-gram blocking off', () => {
    expect(GENERATION_DEFAULTS).toMatchObject({
      temperature: 0,
      maxNewTokens: 200,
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
      max_new_tokens: 200,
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
});
