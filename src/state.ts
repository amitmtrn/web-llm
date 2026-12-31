/** Pure app-state reducer. No DOM or transformers imports. */
import type { ChatMessage } from './chat';
import { applyProgress, EMPTY_PROGRESS, type FileProgressEvent, type ProgressState } from './progress';

export type Status = 'idle' | 'loading' | 'ready' | 'generating' | 'error';

export interface GenerationStats {
  numTokens: number;
  durationMs: number;
  stopped: boolean;
}

export interface AppState {
  status: Status;
  /** The model being loaded / loaded. */
  modelId: string;
  messages: ChatMessage[];
  progress: ProgressState;
  /** Load failure (status 'error') or a generation failure (status stays 'ready'). */
  error: string | null;
  /** Id of the latest load; worker messages with another id are stale. */
  loadId: number;
  /** Id of the latest generation; worker messages with another id are stale. */
  requestId: number;
  lastStats: GenerationStats | null;
  /**
   * Why WebGPU failed on this page, once it has (while loading or while generating).
   * Kept across loads: later loads go straight to WASM instead of failing again.
   */
  webGpuFailure: string | null;
}

export type Action =
  | { type: 'LOAD_START'; modelId: string }
  | { type: 'LOAD_PROGRESS'; loadId: number; event: FileProgressEvent }
  | { type: 'LOAD_READY'; loadId: number }
  /** WebGPU failed for this load; the same load restarts on WASM in a fresh worker. */
  | { type: 'LOAD_FALLBACK'; loadId: number; reason: string }
  | { type: 'LOAD_ERROR'; loadId: number; message: string }
  | { type: 'SEND'; content: string }
  | { type: 'TOKEN'; requestId: number; text: string }
  | { type: 'GENERATE_DONE'; requestId: number; text: string; stats: GenerationStats }
  /** `onWebGpu`: the model was running on WebGPU, so the next load uses WASM. */
  | { type: 'GENERATE_ERROR'; requestId: number; message: string; onWebGpu?: boolean }
  | { type: 'CLEAR' }
  | { type: 'DISMISS_ERROR' };

export function initialState(modelId: string): AppState {
  return {
    status: 'idle',
    modelId,
    messages: [],
    progress: EMPTY_PROGRESS,
    error: null,
    loadId: 0,
    requestId: 0,
    lastStats: null,
    webGpuFailure: null,
  };
}

/** Removes a trailing assistant message that never received any text. */
function dropEmptyAssistantTail(messages: ChatMessage[]): ChatMessage[] {
  const last = messages[messages.length - 1];
  return last && last.role === 'assistant' && last.content.trim() === '' ? messages.slice(0, -1) : messages;
}

function withLastAssistant(messages: ChatMessage[], update: (content: string) => string): ChatMessage[] {
  const last = messages[messages.length - 1];
  if (!last || last.role !== 'assistant') return messages;
  return [...messages.slice(0, -1), { role: 'assistant', content: update(last.content) }];
}

export function reducer(state: AppState, action: Action): AppState {
  switch (action.type) {
    case 'LOAD_START':
      // Allowed from every state: it supersedes any load or generation in flight.
      return {
        ...state,
        status: 'loading',
        modelId: action.modelId,
        messages: dropEmptyAssistantTail(state.messages),
        progress: EMPTY_PROGRESS,
        error: null,
        lastStats: null,
        loadId: state.loadId + 1,
        // Invalidate any generation still streaming from before the reload.
        requestId: state.requestId + 1,
      };

    case 'LOAD_PROGRESS':
      if (state.status !== 'loading' || action.loadId !== state.loadId) return state;
      return { ...state, progress: applyProgress(state.progress, action.event) };

    case 'LOAD_READY':
      if (state.status !== 'loading' || action.loadId !== state.loadId) return state;
      return { ...state, status: 'ready', error: null };

    case 'LOAD_FALLBACK':
      // Still the same load (same id, still 'loading', no error shown): only the
      // progress starts over, because the new worker reports every file again.
      if (state.status !== 'loading' || action.loadId !== state.loadId) return state;
      return { ...state, progress: EMPTY_PROGRESS, webGpuFailure: action.reason };

    case 'LOAD_ERROR':
      if (state.status !== 'loading' || action.loadId !== state.loadId) return state;
      return { ...state, status: 'error', error: action.message };

    case 'SEND': {
      const content = action.content.trim();
      if (state.status !== 'ready' || content === '') return state;
      return {
        ...state,
        status: 'generating',
        error: null,
        lastStats: null,
        requestId: state.requestId + 1,
        messages: [...state.messages, { role: 'user', content }, { role: 'assistant', content: '' }],
      };
    }

    case 'TOKEN':
      if (state.status !== 'generating' || action.requestId !== state.requestId) return state;
      return { ...state, messages: withLastAssistant(state.messages, (c) => c + action.text) };

    case 'GENERATE_DONE': {
      if (state.status !== 'generating' || action.requestId !== state.requestId) return state;
      // Streamed text is the source of truth; the final text only fills in if nothing streamed.
      const filled = withLastAssistant(state.messages, (c) => (c === '' ? action.text : c));
      return { ...state, status: 'ready', messages: dropEmptyAssistantTail(filled), lastStats: action.stats };
    }

    case 'GENERATE_ERROR':
      if (state.status !== 'generating' || action.requestId !== state.requestId) return state;
      // The model is still loaded, so go back to 'ready' and surface the error.
      return {
        ...state,
        status: 'ready',
        messages: dropEmptyAssistantTail(state.messages),
        error: action.message,
        webGpuFailure:
          action.onWebGpu === true ? `WebGPU failed while generating: ${action.message}` : state.webGpuFailure,
      };

    case 'CLEAR':
      if (state.status === 'generating') return state;
      return {
        ...state,
        messages: [],
        lastStats: null,
        // A load failure stays visible; a stale generation error goes away with the chat.
        error: state.status === 'error' ? state.error : null,
      };

    case 'DISMISS_ERROR':
      if (state.status === 'error') return state;
      return { ...state, error: null };
  }
}

export const canSend = (state: AppState): boolean => state.status === 'ready';
export const canStop = (state: AppState): boolean => state.status === 'generating';
export const canClear = (state: AppState): boolean => state.status !== 'generating' && state.messages.length > 0;
/**
 * Every load but the first runs in a new worker: a download in flight cannot be
 * cancelled, and after a failed load (or a failed WebGPU run) the ONNX Runtime inside
 * the old worker may be unusable. Only the worker created with the page is reused.
 */
export const needsFreshWorker = (state: AppState): boolean => state.status !== 'idle';
export const isBusy = (state: AppState): boolean => state.status === 'loading' || state.status === 'generating';

export function statusLabel(state: AppState): string {
  switch (state.status) {
    case 'idle':
      return 'Not loaded';
    case 'loading':
      return 'Loading model…';
    case 'ready':
      return 'Ready';
    case 'generating':
      return 'Generating…';
    case 'error':
      return 'Error';
  }
}
