/** Typed message protocol between the UI thread and the text-to-speech worker. */

export type TtsStage = 'download' | 'load' | 'synthesize';

export type UiToTts =
  /** Speak `text`; supersedes any earlier request. */
  | { type: 'speak'; id: number; text: string }
  | { type: 'cancel' };

export type TtsToUi =
  | { type: 'phase'; id: number; phase: 'downloading' | 'initializing' | 'synthesizing' }
  | { type: 'progress'; id: number; file: string; loaded: number; total: number }
  /** One synthesized sentence, mono float samples. `index` counts up from 0. */
  | { type: 'audio'; id: number; index: number; sampleRate: number; samples: Float32Array }
  | { type: 'done'; id: number; sentences: number }
  | { type: 'error'; id: number; stage: TtsStage; message: string };
