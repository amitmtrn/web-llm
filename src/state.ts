/** Pure app-state reducer. No DOM or transformers imports. */
import { EMPTY_TRACE, settleTrace, traceHasContent, type AgentTrace, type TracedMessage } from './agent/trace';
import { applyProgress, EMPTY_PROGRESS, type FileProgressEvent, type ProgressState } from './progress';
import { modelForMode, subjectById, type AppMode, type SubjectId } from './models';

import { DEFAULT_METHOD, methodLabel, usesLora, usesRag, type AnswerMethod, type Subject } from './rag/config';
import type { Retrieval } from './rag/knowledge';

export type { AppMode } from './models';

/**
 * A message as the UI keeps it. `content` is only what the user or the model wrote; the
 * notes behind a RAG answer are next to it, so they are never sent again or read aloud.
 */
export interface StoredMessage extends TracedMessage {
  rag?: Retrieval;
}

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
  /** The current mode (chat or agent). */
  mode: AppMode;
  /** The subject picked for Chat mode. Kept, but not used, in Agent mode. */
  subject: SubjectId;
  /** How the subject's knowledge is used. Kept, but not used, without a subject and in Agent mode. */
  method: AnswerMethod;
  /** The subject the loaded model really has; null while no model is loaded. */
  loadedSubject: SubjectId | null;
  /** Assistant replies made in Agent Mode also carry their trace (thoughts, tool calls). */
  messages: StoredMessage[];
  /** Saved messages for chat mode (when switching to agent). */
  chatMessages: StoredMessage[];
  /** Saved messages for agent mode (when switching to chat). */
  agentMessages: StoredMessage[];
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
  | { type: 'LOAD_READY'; loadId: number; subject?: SubjectId }
  /** WebGPU failed for this load; the same load restarts on WASM in a fresh worker. */
  | { type: 'LOAD_FALLBACK'; loadId: number; reason: string }
  | { type: 'LOAD_ERROR'; loadId: number; message: string }
  /** `agent`: the reply is produced by the agent loop and gets a trace. */
  | { type: 'SEND'; content: string; agent?: boolean }
  | { type: 'TOKEN'; requestId: number; text: string }
  | { type: 'GENERATE_DONE'; requestId: number; text: string; stats: GenerationStats }
  /** RAG: the notes found for the question being answered. */
  | { type: 'RAG_RETRIEVED'; requestId: number; retrieval: Retrieval }
  /** Agent Mode: progress of the thoughts and tool calls of the reply being made. */
  | { type: 'AGENT_UPDATE'; requestId: number; trace: AgentTrace }
  /** Agent Mode: the answer text streamed so far is void (a tool call followed it). */
  | { type: 'ANSWER_RESET'; requestId: number }
  /** Agent Mode: the turn is over; `answer` replaces whatever was streamed. */
  | { type: 'AGENT_DONE'; requestId: number; answer: string; trace: AgentTrace; stats: GenerationStats }
  /** `onWebGpu`: the model was running on WebGPU, so the next load uses WASM. */
  | { type: 'GENERATE_ERROR'; requestId: number; message: string; onWebGpu?: boolean }
  | { type: 'CLEAR' }
  | { type: 'DISMISS_ERROR' }
  /** Chat mode only; the caller starts a load if `subjectToLoad` changed. */
  | { type: 'SELECT_SUBJECT'; subject: SubjectId }
  /** Chat mode with a subject only; the caller starts a load if `subjectToLoad` changed. */
  | { type: 'SELECT_METHOD'; method: AnswerMethod }
  | { type: 'SWITCH_MODE'; mode: AppMode; modelId: string };

export function initialState(
  mode: AppMode = 'chat',
  subject: SubjectId = 'none',
  method: AnswerMethod = DEFAULT_METHOD,
): AppState {
  return {
    status: 'idle',
    mode,
    subject,
    method,
    loadedSubject: null,
    modelId: modelForMode(mode).id,
    messages: [],
    chatMessages: [],
    agentMessages: [],
    progress: EMPTY_PROGRESS,
    error: null,
    loadId: 0,
    requestId: 0,
    lastStats: null,
    webGpuFailure: null,
  };
}

/**
 * Ends a trailing assistant message that will get no more text: it is removed if it has
 * neither text nor any trace worth showing, and a trace still marked as working is settled.
 */
function dropEmptyAssistantTail(messages: StoredMessage[]): StoredMessage[] {
  const last = messages[messages.length - 1];
  if (!last || last.role !== 'assistant') return messages;
  if (last.content.trim() === '' && !(last.agent && traceHasContent(last.agent))) return messages.slice(0, -1);
  if (!last.agent || last.agent.live === null) return messages;
  return [...messages.slice(0, -1), { ...last, agent: settleTrace(last.agent) }];
}

function withLastAssistant(messages: StoredMessage[], update: (message: StoredMessage) => StoredMessage): StoredMessage[] {
  const last = messages[messages.length - 1];
  if (!last || last.role !== 'assistant') return messages;
  return [...messages.slice(0, -1), update(last)];
}

export function reducer(state: AppState, action: Action): AppState {
  switch (action.type) {
    case 'LOAD_START':
      // Allowed from every state: it supersedes any load or generation in flight.
      return {
        ...state,
        status: 'loading',
        modelId: action.modelId,
        loadedSubject: null,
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
      return { ...state, status: 'ready', error: null, loadedSubject: action.subject ?? 'none' };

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
        messages: [
          ...state.messages,
          { role: 'user', content },
          { role: 'assistant', content: '', ...(action.agent === true ? { agent: EMPTY_TRACE } : {}) },
        ],
      };
    }

    case 'TOKEN':
      if (state.status !== 'generating' || action.requestId !== state.requestId) return state;
      return { ...state, messages: withLastAssistant(state.messages, (m) => ({ ...m, content: m.content + action.text })) };

    case 'RAG_RETRIEVED':
      if (state.status !== 'generating' || action.requestId !== state.requestId) return state;
      return { ...state, messages: withLastAssistant(state.messages, (m) => ({ ...m, rag: action.retrieval })) };

    case 'AGENT_UPDATE':
      if (state.status !== 'generating' || action.requestId !== state.requestId) return state;
      return { ...state, messages: withLastAssistant(state.messages, (m) => ({ ...m, agent: action.trace })) };

    case 'ANSWER_RESET':
      if (state.status !== 'generating' || action.requestId !== state.requestId) return state;
      return { ...state, messages: withLastAssistant(state.messages, (m) => ({ ...m, content: '' })) };

    case 'AGENT_DONE': {
      if (state.status !== 'generating' || action.requestId !== state.requestId) return state;
      const done = withLastAssistant(state.messages, (m) => ({ ...m, content: action.answer, agent: action.trace }));
      return { ...state, status: 'ready', messages: dropEmptyAssistantTail(done), lastStats: action.stats };
    }

    case 'GENERATE_DONE': {
      if (state.status !== 'generating' || action.requestId !== state.requestId) return state;
      // Streamed text is the source of truth; the final text only fills in if nothing streamed.
      const filled = withLastAssistant(state.messages, (m) => (m.content === '' ? { ...m, content: action.text } : m));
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

    case 'SELECT_SUBJECT':
      if (!canSelectSubject(state) || action.subject === state.subject) return state;
      return { ...state, subject: action.subject };

    case 'SELECT_METHOD':
      if (!canSelectMethod(state) || action.method === state.method) return state;
      return { ...state, method: action.method };

    case 'SWITCH_MODE': {
      if (action.mode === state.mode) return state;
      const chatMessages = state.mode === 'chat' ? dropEmptyAssistantTail(state.messages) : state.chatMessages;
      const agentMessages = state.mode === 'agent' ? dropEmptyAssistantTail(state.messages) : state.agentMessages;
      const newMessages = action.mode === 'chat' ? chatMessages : agentMessages;
      return {
        ...state,
        mode: action.mode,
        loadedSubject: null,
        modelId: action.modelId,
        messages: [...newMessages],
        chatMessages: [...chatMessages],
        agentMessages: [...agentMessages],
        status: 'idle',
        progress: EMPTY_PROGRESS,
        error: null,
        lastStats: null,
        requestId: state.requestId + 1,
      };
    }
  }
}

export const canSend = (state: AppState): boolean => state.status === 'ready';
export const canStop = (state: AppState): boolean => state.status === 'generating';
export const canClear = (state: AppState): boolean => state.status !== 'generating' && state.messages.length > 0;
/** Like Reload, not while a reply is being generated. Agent mode has no subjects. */
export const canSelectSubject = (state: AppState): boolean => state.mode === 'chat' && state.status !== 'generating';
/** The method switch is only shown in Chat mode with a subject. */
export const showsMethods = (state: AppState): boolean => state.mode === 'chat' && state.subject !== 'none';
export const canSelectMethod = (state: AppState): boolean => showsMethods(state) && canSelectSubject(state);
/** The adapter the next load uses: that of the subject if the method uses LoRA. 'none' is the plain model. */
export const subjectToLoad = (state: AppState): SubjectId =>
  state.mode === 'chat' && usesLora(state.method) ? state.subject : 'none';
/** The subject whose notes the next question is answered from; null for no retrieval. */
export const subjectToRetrieve = (state: AppState): Subject | null =>
  state.mode === 'chat' && state.subject !== 'none' && usesRag(state.method) ? state.subject : null;
/**
 * Every load but the first runs in a new worker: a download in flight cannot be
 * cancelled, and after a failed load (or a failed WebGPU run) the ONNX Runtime inside
 * the old worker may be unusable. Only the worker created with the page is reused.
 */
export const needsFreshWorker = (state: AppState): boolean => state.status !== 'idle';
export const isBusy = (state: AppState): boolean => state.status === 'loading' || state.status === 'generating';

export function statusLabel(state: AppState): string {
  // While loading: the adapter on its way. Afterwards: the one the worker reported.
  const adapter = subjectById(state.status === 'loading' ? subjectToLoad(state) : state.loadedSubject);
  const notes = subjectById(subjectToRetrieve(state));
  const method = methodLabel(adapter ? (notes ? 'rag_lora' : 'lora') : 'rag');
  const subject = adapter ?? notes;
  const suffix = subject ? ` · ${method}: ${subject.label}` : '';
  switch (state.status) {
    case 'idle':
      return 'Not loaded';
    case 'loading':
      return `Loading model…${suffix}`;
    case 'ready':
      return `Ready${suffix}`;
    case 'generating':
      return `Generating…${suffix}`;
    case 'error':
      return 'Error';
  }
}
