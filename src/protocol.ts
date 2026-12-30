/** Typed message protocol between the UI thread and the model worker. */
import type { ChatMessage } from './chat';
import type { FileProgressEvent } from './progress';

export interface GenerationOptions {
  maxNewTokens: number;
  /** 0 means greedy decoding. */
  temperature: number;
}

export type UiToWorker =
  | { type: 'load'; loadId: number; modelId: string }
  | { type: 'generate'; requestId: number; messages: ChatMessage[]; options: GenerationOptions }
  | { type: 'stop' };

export type WorkerToUi =
  | ({ type: 'progress'; loadId: number } & FileProgressEvent)
  | { type: 'ready'; loadId: number; modelId: string }
  | { type: 'token'; requestId: number; text: string }
  | { type: 'done'; requestId: number; text: string; stopped: boolean; numTokens: number; durationMs: number }
  | { type: 'error'; phase: 'load'; loadId: number; message: string }
  | { type: 'error'; phase: 'generate'; requestId: number; message: string };
