/**
 * Generation settings tuned for the Hebrew Gemma 3 1B fine-tune (ONNX, hybrid q4/int8).
 * Pure logic. No DOM or transformers imports.
 */
import type { GenerationOptions } from './protocol';

export const GENERATION_DEFAULTS = Object.freeze({
  /** 0 = greedy decoding: deterministic, and the setting the model was verified with. */
  temperature: 0,
  maxNewTokens: 256,
  /** Only used when sampling (temperature > 0). */
  topP: 0.9,
  /** Only used when sampling (temperature > 0). */
  topK: 64,
  /** Stops repetition loops cleanly on the 1B model, without making it ramble. */
  repetitionPenalty: 1.1,
  /**
   * 0 = off. N-gram blocking works on sub-word tokens and distorted Hebrew spelling on
   * the 1B model; the repetition penalty already handles loops.
   */
  noRepeatNgramSize: 0,
});

/**
 * Agent Mode writes a thought and then a tool call or the answer in one generation, so
 * it never runs with fewer new tokens than this, whatever the Max new tokens setting is.
 */
export const AGENT_MIN_NEW_TOKENS = 384;

/**
 * The options for one generation of the agent loop: enforces the minimum token count and
 * disables repetition penalty (1.0) so the model copies tool-call JSON and results exactly.
 */
export function agentGenerationOptions(options: GenerationOptions): GenerationOptions {
  const requested = Number.isFinite(options.maxNewTokens) ? options.maxNewTokens : 0;
  return { ...options, maxNewTokens: Math.max(requested, AGENT_MIN_NEW_TOKENS), repetitionPenalty: 1.0 };
}

export const TEMPERATURE_RANGE = Object.freeze({ min: 0, max: 2 });
export const MAX_NEW_TOKENS_RANGE = Object.freeze({ min: 16, max: 2048 });

export interface GenerationConfig {
  max_new_tokens: number;
  do_sample: boolean;
  repetition_penalty: number;
  /** Left out when n-gram blocking is off (0). */
  no_repeat_ngram_size?: number;
  temperature?: number;
  top_p?: number;
  top_k?: number;
}

/**
 * The generation arguments passed to the pipeline.
 *
 * `do_sample` is always explicit: the model's own generation_config.json says
 * `do_sample: true`, so leaving it out would sample at temperature 1.
 */
export function generationConfig(
  options: GenerationOptions,
  noRepeatNgramSize: number = GENERATION_DEFAULTS.noRepeatNgramSize,
): GenerationConfig {
  const sample = Number.isFinite(options.temperature) && options.temperature > 0;
  const repetitionPenalty = options.repetitionPenalty !== undefined ? options.repetitionPenalty : GENERATION_DEFAULTS.repetitionPenalty;
  return {
    max_new_tokens: options.maxNewTokens,
    do_sample: sample,
    repetition_penalty: repetitionPenalty,
    ...(noRepeatNgramSize > 0 ? { no_repeat_ngram_size: noRepeatNgramSize } : {}),
    ...(sample
      ? { temperature: options.temperature, top_p: GENERATION_DEFAULTS.topP, top_k: GENERATION_DEFAULTS.topK }
      : {}),
  };
}
