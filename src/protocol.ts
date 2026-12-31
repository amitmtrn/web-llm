/** Typed message protocol between the UI thread and the model worker. */
import type { ChatMessage } from './chat';
import type { FileProgressEvent } from './progress';
import type { BackendInfo } from './runtime';

export interface GenerationOptions {
  maxNewTokens: number;
  /** 0 means greedy decoding. */
  temperature: number;
  /**
   * Overrides GENERATION_DEFAULTS.repetitionPenalty (1.1).
   * Agent mode passes 1.0 so the model copies tool-call JSON and results exactly.
   */
  repetitionPenalty?: number;
}

export type UiToWorker =
  /**
   * `forceWasm` skips WebGPU; the worker detects everything else itself.
   * `fallbackReason` says why (the URL switch, or an earlier WebGPU failure) for the badge tooltip.
   */
  | { type: 'load'; loadId: number; modelId: string; forceWasm?: boolean; fallbackReason?: string }
  | { type: 'generate'; requestId: number; messages: ChatMessage[]; options: GenerationOptions }
  | { type: 'stop' };

export type WorkerToUi =
  | ({ type: 'progress'; loadId: number } & FileProgressEvent)
  /** `backend` is the backend the model really ended up on, after any fallback. */
  | { type: 'ready'; loadId: number; modelId: string; backend: BackendInfo }
  /**
   * WebGPU failed. The worker does not retry by itself (its ONNX Runtime is unusable
   * after that): the UI must replace this worker and load again with `forceWasm`.
   */
  | { type: 'fallback'; loadId: number; reason: string }
  | { type: 'token'; requestId: number; text: string }
  | { type: 'done'; requestId: number; text: string; stopped: boolean; numTokens: number; durationMs: number }
  | { type: 'error'; phase: 'load'; loadId: number; message: string }
  | { type: 'error'; phase: 'generate'; requestId: number; message: string };
