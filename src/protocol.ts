/** Typed message protocol between the UI thread and the model worker. */
import type { ChatMessage } from './chat';
import type { FileProgressEvent } from './progress';
import type { BackendInfo } from './runtime';

export interface GenerationOptions {
  maxNewTokens: number;
  /** 0 means greedy decoding. */
  temperature: number;
}

export type UiToWorker =
  /** `forceWasm` skips WebGPU; the worker detects everything else itself. */
  | { type: 'load'; loadId: number; modelId: string; forceWasm?: boolean }
  | { type: 'generate'; requestId: number; messages: ChatMessage[]; options: GenerationOptions }
  | { type: 'stop' };

export type WorkerToUi =
  | ({ type: 'progress'; loadId: number } & FileProgressEvent)
  /** `backend` is the backend the model really ended up on, after any fallback. */
  | { type: 'ready'; loadId: number; modelId: string; backend: BackendInfo }
  | { type: 'token'; requestId: number; text: string }
  | { type: 'done'; requestId: number; text: string; stopped: boolean; numTokens: number; durationMs: number }
  | { type: 'error'; phase: 'load'; loadId: number; message: string }
  | { type: 'error'; phase: 'generate'; requestId: number; message: string };
