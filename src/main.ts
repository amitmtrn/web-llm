import './style.css';

import { runAgentTurn, type GenerateResult } from './agent/loop';
import { executeTool } from './agent/tools';
import {
  buildAgentHistory,
  formatToolResult,
  isErrorResult,
  traceFromResult,
  traceFromUpdate,
  traceHasContent,
  traceSummary,
  type AgentTrace,
} from './agent/trace';
import { buildChatMessages, DEFAULT_SYSTEM_PROMPT, type ChatMessage } from './chat';
import { agentGenerationOptions, GENERATION_DEFAULTS, MAX_NEW_TOKENS_RANGE, TEMPERATURE_RANGE } from './generation';
import {
  adapterSizeMB,
  CHAT_MODEL,
  modelDescription,
  modelForMode,
  modelRepoUrl,
  NO_SUBJECT_LABEL,
  SUBJECT_ADAPTERS,
  subjectById,
  type AppMode,
  type SubjectId,
} from './models';
import { filePercent, formatBytes, overallProgress } from './progress';
import { loadMessage, type GenerationOptions, type UiToWorker, type WorkerToUi } from './protocol';
import { ensureCrossOriginIsolation } from './coi';
import {
  backendTooltip,
  describeBackend,
  describePendingBackend,
  forceWasmFromSearch,
  loadBackendRequest,
  type BackendInfo,
} from './runtime';
import {
  canClear,
  canSelectSubject,
  canSend,
  canStop,
  initialState,
  needsFreshWorker,
  reducer,
  statusLabel,
  subjectToLoad,
  type Action,
  type AppState,
} from './state';
import { hebrewSystemVoice, TtsController, type TtsEngine } from './tts/controller';

// ---------------------------------------------------------------------------
// DOM
// ---------------------------------------------------------------------------

function el<T extends HTMLElement>(id: string): T {
  const node = document.getElementById(id);
  if (!node) throw new Error(`Missing element #${id}`);
  return node as T;
}

const dom = {
  status: el<HTMLSpanElement>('status'),
  runtime: el<HTMLSpanElement>('runtime'),
  model: el<HTMLDivElement>('model'),
  subjectRow: el<HTMLDivElement>('subject-row'),
  subjects: el<HTMLDivElement>('subjects'),
  load: el<HTMLButtonElement>('load'),
  systemPrompt: el<HTMLTextAreaElement>('system-prompt'),
  temperature: el<HTMLInputElement>('temperature'),
  maxTokens: el<HTMLInputElement>('max-tokens'),
  ttsVoiceField: el<HTMLLabelElement>('tts-voice-field'),
  ttsVoice: el<HTMLSelectElement>('tts-voice'),
  error: el<HTMLDivElement>('error'),
  errorTitle: el<HTMLElement>('error-title'),
  errorMessage: el<HTMLSpanElement>('error-message'),
  errorRetry: el<HTMLButtonElement>('error-retry'),
  errorDismiss: el<HTMLButtonElement>('error-dismiss'),
  progress: el<HTMLDivElement>('progress'),
  progressLabel: el<HTMLSpanElement>('progress-label'),
  progressNumbers: el<HTMLSpanElement>('progress-numbers'),
  progressBar: el<HTMLDivElement>('progress-bar'),
  progressFill: el<HTMLDivElement>('progress-fill'),
  progressFiles: el<HTMLUListElement>('progress-files'),
  messages: el<HTMLElement>('messages'),
  composer: el<HTMLFormElement>('composer'),
  input: el<HTMLTextAreaElement>('input'),
  clear: el<HTMLButtonElement>('clear'),
  stop: el<HTMLButtonElement>('stop'),
  send: el<HTMLButtonElement>('send'),
  stats: el<HTMLSpanElement>('stats'),
};

const modeButtons = Array.from(document.querySelectorAll<HTMLButtonElement>('.mode-btn'));

// ---------------------------------------------------------------------------
// Persisted settings
// ---------------------------------------------------------------------------

const STORAGE_PREFIX = 'web-llm:';

function loadSetting(key: string): string | null {
  try {
    return localStorage.getItem(STORAGE_PREFIX + key);
  } catch {
    return null;
  }
}

function saveSetting(key: string, value: string): void {
  try {
    localStorage.setItem(STORAGE_PREFIX + key, value);
  } catch {
    // Storage may be unavailable (private mode); settings just won't persist.
  }
}

function clampNumber(raw: string, min: number, max: number, fallback: number): number {
  const value = Number(raw);
  return raw.trim() !== '' && Number.isFinite(value) ? Math.min(max, Math.max(min, value)) : fallback;
}

// These keys are specific to this model, so values saved for earlier models (a system
// prompt, another temperature or token limit) are not carried over to it.
const KEY_SYSTEM_PROMPT = `${CHAT_MODEL.id}:systemPrompt`;
const KEY_TEMPERATURE = `${CHAT_MODEL.id}:temperature`;
const KEY_MAX_TOKENS = `${CHAT_MODEL.id}:maxTokens`;
const KEY_MODE = 'mode';
const KEY_SUBJECT = `${CHAT_MODEL.id}:subject`;

const readTemperature = (raw: string): number =>
  clampNumber(raw, TEMPERATURE_RANGE.min, TEMPERATURE_RANGE.max, GENERATION_DEFAULTS.temperature);
const readMaxTokens = (raw: string): number =>
  Math.round(clampNumber(raw, MAX_NEW_TOKENS_RANGE.min, MAX_NEW_TOKENS_RANGE.max, GENERATION_DEFAULTS.maxNewTokens));

dom.systemPrompt.value = loadSetting(KEY_SYSTEM_PROMPT) ?? DEFAULT_SYSTEM_PROMPT;
dom.temperature.value = String(readTemperature(loadSetting(KEY_TEMPERATURE) ?? ''));
dom.maxTokens.value = String(readMaxTokens(loadSetting(KEY_MAX_TOKENS) ?? ''));
dom.systemPrompt.addEventListener('change', () => saveSetting(KEY_SYSTEM_PROMPT, dom.systemPrompt.value));
dom.temperature.addEventListener('change', () => saveSetting(KEY_TEMPERATURE, dom.temperature.value));
dom.maxTokens.addEventListener('change', () => saveSetting(KEY_MAX_TOKENS, dom.maxTokens.value));

// Load saved mode
const savedMode = (loadSetting(KEY_MODE) === 'agent' ? 'agent' : 'chat') as AppMode;
// An unknown value (say, a subject that was removed) means none.
const savedSubject: SubjectId = subjectById(loadSetting(KEY_SUBJECT))?.id ?? 'none';

function generationOptions(): GenerationOptions {
  return {
    temperature: readTemperature(dom.temperature.value),
    maxNewTokens: readMaxTokens(dom.maxTokens.value),
  };
}

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

let state: AppState = initialState(savedMode, savedSubject);
let renderQueued = false;

function scheduleRender(): void {
  if (renderQueued) return;
  renderQueued = true;
  requestAnimationFrame(() => {
    renderQueued = false;
    render();
  });
}

function dispatch(action: Action): void {
  const next = reducer(state, action);
  if (next === state) return;
  state = next;
  scheduleRender();
}

// ---------------------------------------------------------------------------
// Text-to-speech
// ---------------------------------------------------------------------------

// Nothing is downloaded and no worker starts until a speaker button is first clicked.
const tts = new TtsController(scheduleRender);

function ttsEngine(): TtsEngine {
  return dom.ttsVoice.value === 'system' && hebrewSystemVoice() ? 'system' : 'model';
}

/** The system-voice option only appears when the browser really has a Hebrew voice. */
function refreshSystemVoiceOption(): void {
  const available = hebrewSystemVoice() !== null;
  dom.ttsVoiceField.hidden = !available;
  dom.ttsVoice.value = available && loadSetting('ttsVoice') === 'system' ? 'system' : 'model';
}
refreshSystemVoiceOption();
if (typeof speechSynthesis !== 'undefined') {
  // Voices load asynchronously in most browsers.
  speechSynthesis.addEventListener?.('voiceschanged', refreshSystemVoiceOption);
}
dom.ttsVoice.addEventListener('change', () => {
  tts.stop();
  saveSetting('ttsVoice', dom.ttsVoice.value);
});

// ---------------------------------------------------------------------------
// Worker
// ---------------------------------------------------------------------------

let worker: Worker = createWorker();

function createWorker(): Worker {
  const w = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
  w.addEventListener('message', (event: MessageEvent<WorkerToUi>) => {
    if (w === worker) handleWorkerMessage(event.data);
  });
  w.addEventListener('error', (event) => {
    if (w !== worker) return;
    const message = event.message || 'The model worker crashed.';
    dispatch({ type: 'LOAD_ERROR', loadId: state.loadId, message });
    failPendingGenerations(message);
  });
  return w;
}

/** Drops the worker (with any download, model and ONNX Runtime state in it) and starts a new one. */
function restartWorker(): void {
  worker.terminate();
  // Their turn is superseded by the load that follows, so nobody shows this message.
  failPendingGenerations('The model worker was restarted.');
  worker = createWorker();
}

// One reply is one generation in plain chat and up to MAX_AGENT_STEPS generations in
// Agent Mode, so worker requests have their own ids, apart from the turn's `state.requestId`.
interface PendingGeneration {
  onToken: (text: string) => void;
  resolve: (result: GenerateResult) => void;
  reject: (error: Error) => void;
}
const pendingGenerations = new Map<number, PendingGeneration>();
let workerRequestSeq = 0;
/** Cancels the tools and the loop of the agent turn in progress. */
let agentAbort: AbortController | null = null;

function generateOnce(messages: ChatMessage[], options: GenerationOptions, onToken: (text: string) => void): Promise<GenerateResult> {
  return new Promise((resolve, reject) => {
    const requestId = ++workerRequestSeq;
    pendingGenerations.set(requestId, { onToken, resolve, reject });
    send({ type: 'generate', requestId, messages, options });
  });
}

function failPendingGenerations(message: string): void {
  agentAbort?.abort();
  const failed = [...pendingGenerations.values()];
  pendingGenerations.clear();
  for (const generation of failed) generation.reject(new Error(message));
}

function stopGenerating(): void {
  agentAbort?.abort();
  send({ type: 'stop' });
}

function sendLoad(): void {
  send(
    loadMessage(
      { loadId: state.loadId, modelId: state.modelId, subject: subjectToLoad(state) },
      loadBackendRequest(forceWasmFromSearch(location.search), state.webGpuFailure),
    ),
  );
}

function send(message: UiToWorker): void {
  worker.postMessage(message);
}

function handleWorkerMessage(message: WorkerToUi): void {
  switch (message.type) {
    case 'progress': {
      const { loadId, file, status, loaded, total } = message;
      dispatch({ type: 'LOAD_PROGRESS', loadId, event: { file, status, loaded, total } });
      break;
    }
    case 'ready':
      if (message.loadId === state.loadId) setBackend(message.backend);
      dispatch({ type: 'LOAD_READY', loadId: message.loadId, subject: message.subject });
      break;
    case 'fallback':
      if (message.loadId !== state.loadId || state.status !== 'loading') break;
      // WebGPU did not work. ONNX Runtime in that worker is unusable now, so the same
      // load (same id, no error shown) starts over on WASM in a new worker.
      console.warn(`[app] ${message.reason}; restarting the model worker on WASM`);
      dispatch({ type: 'LOAD_FALLBACK', loadId: message.loadId, reason: message.reason });
      restartWorker();
      sendLoad();
      break;
    case 'token':
      pendingGenerations.get(message.requestId)?.onToken(message.text);
      break;
    case 'done': {
      const generation = pendingGenerations.get(message.requestId);
      pendingGenerations.delete(message.requestId);
      generation?.resolve({
        text: message.text,
        numTokens: message.numTokens,
        stopped: message.stopped,
        durationMs: message.durationMs,
      });
      break;
    }
    case 'error':
      if (message.phase === 'load') {
        dispatch({ type: 'LOAD_ERROR', loadId: message.loadId, message: message.message });
      } else {
        const generation = pendingGenerations.get(message.requestId);
        pendingGenerations.delete(message.requestId);
        generation?.reject(new Error(message.message));
      }
      break;
  }
}

/** The backend the loaded model runs on; null until a load finishes. */
let activeBackend: BackendInfo | null = null;

function setBackend(backend: BackendInfo | null): void {
  activeBackend = backend;
  const currentModel = modelForMode(state.mode);
  dom.runtime.textContent = backend ? describeBackend(backend, currentModel.quantization) : describePendingBackend(currentModel.quantization);
  dom.runtime.title = backendTooltip(backend);
  dom.runtime.dataset.backend = backend?.device ?? 'pending';
}

function startLoad(forceNewWorker = false): void {
  if (needsFreshWorker(state) || forceNewWorker) restartWorker();
  setBackend(null);
  dispatch({ type: 'LOAD_START', modelId: state.modelId });
  sendLoad();
}

function switchMode(newMode: AppMode): void {
  if (state.mode === newMode) return;
  if (state.status === 'generating') {
    agentAbort?.abort();
    failPendingGenerations('Mode switched');
    send({ type: 'stop' });
  }
  saveSetting(KEY_MODE, newMode);
  dispatch({ type: 'SWITCH_MODE', mode: newMode, modelId: modelForMode(newMode).id });
  startLoad(true);
}

/** Loads the model again with this subject's adapter; the base model comes from the browser cache. */
function selectSubject(subject: SubjectId): void {
  const before = state;
  dispatch({ type: 'SELECT_SUBJECT', subject });
  if (state === before) return;
  saveSetting(KEY_SUBJECT, subject);
  startLoad();
}

function submit(): void {
  if (!canSend(state)) return;
  const agent = state.mode === 'agent';
  dispatch({ type: 'SEND', content: dom.input.value, agent });
  if (state.status !== 'generating') return; // blank input
  dom.input.value = '';
  autosizeInput();
  stickToBottom = true;

  const requestId = state.requestId;
  const fail = (error: unknown): void =>
    dispatch({
      type: 'GENERATE_ERROR',
      requestId,
      message: error instanceof Error ? error.message : String(error),
      onWebGpu: activeBackend?.device === 'webgpu',
    });

  if (!agent) {
    // Plain chat: one generation, streamed straight into the reply.
    generateOnce(buildChatMessages(dom.systemPrompt.value, state.messages), generationOptions(), (text) =>
      dispatch({ type: 'TOKEN', requestId, text }),
    ).then((result) => {
      dispatch({
        type: 'GENERATE_DONE',
        requestId,
        text: result.text,
        stats: { numTokens: result.numTokens, durationMs: result.durationMs ?? 0, stopped: result.stopped === true },
      });
    }, fail);
    return;
  }

  // Agent Mode: the last two messages are this turn's user message and the empty reply.
  const userMessage = state.messages[state.messages.length - 2]!.content;
  const options = agentGenerationOptions(generationOptions());
  const abort = new AbortController();
  agentAbort = abort;
  runAgentTurn({
    history: buildAgentHistory(state.messages.slice(0, -2)),
    userMessage,
    generate: (messages, onToken) => generateOnce(messages, options, onToken),
    executeTool: (name, args, signal) => executeTool(name, args, signal),
    onStepUpdate: (update) => dispatch({ type: 'AGENT_UPDATE', requestId, trace: traceFromUpdate(update) }),
    onAnswerToken: (text) => dispatch({ type: 'TOKEN', requestId, text }),
    onAnswerReset: () => dispatch({ type: 'ANSWER_RESET', requestId }),
    signal: abort.signal,
  })
    .then((result) => {
      dispatch({
        type: 'AGENT_DONE',
        requestId,
        answer: result.answer,
        trace: traceFromResult(result),
        // Tokens per second is measured over the time spent generating, not running tools.
        stats: { numTokens: result.totalTokens, durationMs: result.generationMs, stopped: result.stopped },
      });
    }, fail)
    .finally(() => {
      if (agentAbort === abort) agentAbort = null;
    });
}

// ---------------------------------------------------------------------------
// Events
// ---------------------------------------------------------------------------

dom.load.addEventListener('click', () => startLoad());
dom.errorRetry.addEventListener('click', () => startLoad());
dom.errorDismiss.addEventListener('click', () => dispatch({ type: 'DISMISS_ERROR' }));
dom.stop.addEventListener('click', () => stopGenerating());
dom.clear.addEventListener('click', () => {
  tts.stop();
  dispatch({ type: 'CLEAR' });
  dom.input.focus();
});

dom.composer.addEventListener('submit', (event) => {
  event.preventDefault();
  submit();
});

dom.input.addEventListener('keydown', (event) => {
  // Enter sends, Shift+Enter inserts a newline. Ignore Enter while an IME is composing.
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    submit();
  }
});

function autosizeInput(): void {
  dom.input.style.height = 'auto';
  dom.input.style.height = `${Math.min(dom.input.scrollHeight, 180)}px`;
}
dom.input.addEventListener('input', () => {
  autosizeInput();
  dom.send.disabled = !canSend(state) || dom.input.value.trim() === '';
});

// One listener for every speaker button: play / stop the message it belongs to.
dom.messages.addEventListener('click', (event) => {
  const button = (event.target as Element).closest<HTMLButtonElement>('button.speak');
  if (!button) return;
  const index = Number(button.dataset.index);
  const message = state.messages[index];
  // Runs inside the click, so the AudioContext may start (Safari / iOS autoplay rules).
  // `content` is only the final answer: an agent reply's thoughts and tool calls live in
  // `message.agent` and are never read aloud.
  if (message && message.role === 'assistant') tts.toggle(index, message.content, ttsEngine());
});

for (const btn of modeButtons) {
  btn.addEventListener('click', () => {
    const mode = btn.dataset['mode'] as AppMode;
    switchMode(mode);
  });
}

const subjectButtons = [{ id: 'none' as SubjectId, label: NO_SUBJECT_LABEL, size: '' }]
  .concat(SUBJECT_ADAPTERS.map((a) => ({ id: a.id, label: a.label, size: `+${adapterSizeMB(a)} MB` })))
  .map(({ id, label, size }) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'subject-btn';
    button.dataset.subject = id;
    button.textContent = label;
    if (size) {
      const small = document.createElement('small');
      small.dir = 'ltr';
      small.textContent = size;
      button.append(' ', small);
    }
    button.addEventListener('click', () => selectSubject(id));
    return button;
  });
dom.subjects.append(...subjectButtons);

let stickToBottom = true;
dom.messages.addEventListener('scroll', () => {
  const { scrollTop, scrollHeight, clientHeight } = dom.messages;
  stickToBottom = scrollHeight - scrollTop - clientHeight < 40;
});

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------

function friendlyError(message: string): string {
  if (/failed to fetch|networkerror|network error|load failed|err_internet|unauthorized|404|could not locate file/i.test(message)) {
    return `${message} — the model files could not be downloaded. Check your connection and try again.`;
  }
  if (/out of memory|allocation|std::bad_alloc|error code \d+|aborted\(\)/i.test(message)) {
    return `${message} — the device may be out of memory. Close other tabs and try again.`;
  }
  return message;
}

function renderLoadButton(): void {
  const loaded = state.status === 'ready' || state.status === 'generating';
  dom.load.textContent = state.status === 'loading' ? 'Loading…' : loaded ? 'Reload' : 'Load model';
  dom.load.disabled = state.status === 'loading' || state.status === 'generating';
  dom.load.classList.toggle('primary', !loaded);
}

function renderProgress(): void {
  const show = state.status === 'loading';
  dom.progress.hidden = !show;
  if (!show) return;

  const adapter = subjectById(subjectToLoad(state));
  const expected = adapter ? modelForMode(state.mode).sizeMB * 1e6 + adapter.sizeBytes : 0;
  const overall = overallProgress(state.progress, expected);
  const allDownloaded = overall.fileCount > 0 && overall.filesDone === overall.fileCount;
  dom.progressLabel.textContent =
    overall.fileCount === 0
      ? state.webGpuFailure !== null
        ? 'WebGPU did not work here. Starting on the CPU (WASM)…'
        : 'Starting…'
      : allDownloaded
        ? 'Initializing model (compiling, this can take a moment)…'
        : `Downloading ${overall.filesDone}/${overall.fileCount} files`;
  dom.progressNumbers.textContent =
    overall.total > 0
      ? `${overall.percent.toFixed(0)}% · ${formatBytes(overall.loaded)} / ${formatBytes(overall.total)}`
      : '';
  dom.progressFill.style.width = `${overall.percent}%`;
  dom.progressBar.setAttribute('aria-valuenow', overall.percent.toFixed(0));

  const files = state.progress.files;
  while (dom.progressFiles.children.length > files.length) dom.progressFiles.lastElementChild!.remove();
  files.forEach((file, i) => {
    let row = dom.progressFiles.children[i] as HTMLLIElement | undefined;
    if (!row) {
      row = document.createElement('li');
      for (const cls of ['file-name', 'file-percent', 'file-bytes']) {
        const span = document.createElement('span');
        span.className = cls;
        row.append(span);
      }
      dom.progressFiles.append(row);
    }
    const [name, percent, bytes] = row.children as unknown as [HTMLElement, HTMLElement, HTMLElement];
    if (name.textContent !== file.file) {
      name.textContent = file.file;
      name.title = file.file;
    }
    percent.textContent = `${filePercent(file).toFixed(0)}%`;
    bytes.textContent = file.total > 0 ? `${formatBytes(file.loaded)} / ${formatBytes(file.total)}` : file.done ? 'cached' : '…';
    row.classList.toggle('done', file.done);
  });
}

function renderBanners(): void {
  dom.error.hidden = state.error === null;
  if (state.error !== null) {
    const loadFailed = state.status === 'error';
    dom.errorTitle.textContent = loadFailed ? 'Could not load the model' : 'Generation failed';
    // After a WebGPU failure the next load runs on WASM in a new worker.
    const hint =
      !loadFailed && activeBackend?.device === 'webgpu' && state.webGpuFailure !== null
        ? ' WebGPU failed on this device: press Reload to run the model on the CPU (WASM) instead.'
        : '';
    dom.errorMessage.textContent = friendlyError(state.error) + hint;
    dom.errorRetry.hidden = !loadFailed;
    dom.errorDismiss.hidden = loadFailed;
  }
}

function emptyStateText(): string {
  const currentModel = modelForMode(state.mode);
  switch (state.status) {
    case 'idle':
      return `Press "Load model" to get the Hebrew model. It downloads once (~${currentModel.sizeMB} MB), then runs on your GPU (WebGPU) or CPU, fully on this device.`;
    case 'loading':
      return 'Getting the model ready…';
    case 'error':
      return 'The model is not loaded.';
    default:
      return 'המודל מוכן. כתבו לו משהו בעברית!';
  }
}

function speakStatusText(): string {
  const { phase, progress } = tts.view;
  switch (phase) {
    case 'downloading':
      return progress && progress.total > 0
        ? `Downloading voice… ${progress.percent.toFixed(0)}% · ${formatBytes(progress.loaded)} / ${formatBytes(progress.total)}`
        : 'Preparing voice…';
    case 'initializing':
      return 'Loading voice…';
    case 'synthesizing':
      return 'Synthesizing…';
    default:
      return '';
  }
}

function renderSpeakTools(bubble: HTMLDivElement, index: number, speakable: boolean): void {
  let tools = bubble.querySelector<HTMLDivElement>(':scope > .msg-tools');
  if (!speakable) {
    tools?.remove();
    return;
  }
  if (!tools) {
    tools = document.createElement('div');
    tools.className = 'msg-tools';
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'speak';
    const status = document.createElement('span');
    status.className = 'speak-status';
    status.setAttribute('role', 'status');
    tools.append(button, status);
    bubble.append(tools);
  }
  const [button, status] = tools.children as unknown as [HTMLButtonElement, HTMLSpanElement];
  button.dataset.index = String(index);

  const active = tts.isActive(index);
  const icon = active ? '⏹' : '🔊';
  if (button.textContent !== icon) button.textContent = icon;
  const label = active ? 'Stop reading' : 'Read aloud';
  if (button.title !== label) {
    button.title = label;
    button.setAttribute('aria-label', label);
  }
  button.classList.toggle('active', active);
  button.dataset.phase = active ? tts.view.phase : 'idle';

  const error = tts.view.error?.key === index ? tts.view.error.message : null;
  const statusText = active ? speakStatusText() : error !== null ? `⚠ ${error}` : '';
  if (status.textContent !== statusText) status.textContent = statusText;
  status.classList.toggle('error', !active && error !== null);
}

/** A labelled block of the trace. `text` is always set as plain text, never as HTML. */
function traceBlock(className: string, text: string, tag: 'div' | 'pre' | 'code' = 'div'): HTMLElement {
  const node = document.createElement(tag);
  node.className = className;
  node.dir = 'auto';
  node.textContent = text;
  return node;
}

function traceBody(trace: AgentTrace): HTMLElement[] {
  const rows: HTMLElement[] = [];
  const row = (...children: HTMLElement[]): void => {
    const item = document.createElement('div');
    item.className = 'trace-step';
    item.append(...children);
    rows.push(item);
  };
  for (const step of trace.steps) {
    const parts: HTMLElement[] = [];
    if (step.thought !== '') parts.push(traceBlock('trace-thought', step.thought));
    if (step.toolCall) {
      parts.push(traceBlock('trace-call', `${step.toolCall.name} ${JSON.stringify(step.toolCall.arguments)}`, 'code'));
    }
    parts.push(
      traceBlock(`trace-result${isErrorResult(step.toolResult) ? ' error' : ''}`, formatToolResult(step.toolResult), 'pre'),
    );
    row(...parts);
  }
  const { live } = trace;
  if (live) {
    const parts: HTMLElement[] = [];
    if (live.thought !== '') parts.push(traceBlock('trace-thought', live.thought));
    if (live.toolCall) {
      parts.push(traceBlock('trace-call', `${live.toolCall.name} ${JSON.stringify(live.toolCall.arguments)}`, 'code'));
    }
    if (parts.length > 0) row(...parts);
  } else if (trace.finalThought !== '') {
    row(traceBlock('trace-thought', trace.finalThought));
  }
  return rows;
}

/** The trace each <details> currently shows, so it is only rebuilt when the trace changed. */
const renderedTraces = new WeakMap<HTMLElement, AgentTrace>();

/**
 * The collapsible thoughts-and-tools block above an agent reply. It is open while the
 * model thinks and runs tools, and closes when the answer starts, unless the user has
 * opened or closed it by hand.
 */
function renderAgentTrace(bubble: HTMLDivElement, trace: AgentTrace | undefined, answerStarted: boolean): void {
  let details = bubble.querySelector<HTMLDetailsElement>(':scope > .agent-trace');
  if (!trace || !(traceHasContent(trace) || trace.live !== null)) {
    details?.remove();
    return;
  }
  if (!details) {
    details = document.createElement('details');
    details.className = 'agent-trace';
    const summary = document.createElement('summary');
    summary.lang = 'he';
    summary.dir = 'rtl';
    summary.addEventListener('click', () => {
      details!.dataset.userToggled = 'true';
    });
    const body = document.createElement('div');
    body.className = 'trace-body';
    details.append(summary, body);
    bubble.prepend(details);
  }
  const [summary, body] = details.children as unknown as [HTMLElement, HTMLDivElement];
  const label = traceSummary(trace);
  if (summary.textContent !== label) summary.textContent = label;
  details.classList.toggle('working', trace.live !== null && trace.live.phase !== 'answering');
  if (renderedTraces.get(details) !== trace) {
    renderedTraces.set(details, trace);
    body.replaceChildren(...traceBody(trace));
  }
  if (details.dataset.userToggled !== 'true') {
    const open = trace.live !== null && !answerStarted;
    if (details.open !== open) details.open = open;
  }
}

function renderMessages(): void {
  const { messages } = state;
  const container = dom.messages;

  if (messages.length === 0) {
    let empty = container.querySelector<HTMLParagraphElement>('.empty');
    if (!empty || container.children.length !== 1) {
      empty = document.createElement('p');
      empty.className = 'empty';
      empty.dir = 'auto';
      container.replaceChildren(empty);
    }
    empty.textContent = emptyStateText();
    return;
  }
  container.querySelector('.empty')?.remove();

  while (container.children.length > messages.length) container.lastElementChild!.remove();
  messages.forEach((message, i) => {
    let bubble = container.children[i] as HTMLDivElement | undefined;
    if (!bubble) {
      bubble = document.createElement('div');
      container.append(bubble);
    }
    const pending = state.status === 'generating' && i === messages.length - 1 && message.role === 'assistant';
    const className = `msg ${message.role}${pending ? ' pending' : ''}`;
    if (bubble.className !== className) bubble.className = className;
    // A bubble is reused by position, so one that is no longer an agent reply loses its trace.
    renderAgentTrace(bubble, message.role === 'assistant' ? message.agent : undefined, message.content !== '');

    let text = bubble.querySelector<HTMLDivElement>(':scope > .msg-text');
    if (!text) {
      text = document.createElement('div');
      text.className = 'msg-text';
      // Hebrew text reads right-to-left, English left-to-right.
      text.dir = 'auto';
      text.lang = 'he';
      // Below the trace (if any), above the speaker button.
      bubble.insertBefore(text, bubble.querySelector(':scope > .msg-tools'));
    }
    // Model output is always rendered as plain text, never as HTML.
    if (text.textContent !== message.content) text.textContent = message.content;

    // A finished reply gets a speaker button; a reply still streaming does not.
    const speakable = message.role === 'assistant' && !pending && message.content.trim() !== '';
    renderSpeakTools(bubble, i, speakable);
  });

  if (stickToBottom) container.scrollTop = container.scrollHeight;
}

function renderComposer(): void {
  const sendable = canSend(state);
  const generating = canStop(state);
  const wasDisabled = dom.input.disabled;
  // Typing the next message while a reply streams is fine; sending is what's blocked.
  dom.input.disabled = !(sendable || generating);
  dom.input.placeholder =
    state.status === 'loading'
      ? 'Loading model…'
      : sendable || generating
        ? 'כתבו הודעה בעברית…'
        : 'Load the model to start chatting';
  // Only the Hebrew placeholder is right-aligned (see style.css).
  dom.input.toggleAttribute('data-ready', sendable || generating);
  dom.send.disabled = !sendable || dom.input.value.trim() === '';
  dom.send.hidden = generating;
  dom.stop.hidden = !generating;
  dom.clear.disabled = !canClear(state);
  if (wasDisabled && !dom.input.disabled) dom.input.focus();
}

function renderStatus(): void {
  dom.status.textContent = statusLabel(state);
  dom.status.dataset.status = state.status;

  const stats = state.lastStats;
  if (stats && stats.numTokens > 0 && stats.durationMs > 0) {
    const rate = (stats.numTokens / (stats.durationMs / 1000)).toFixed(1);
    dom.stats.textContent = `${stats.numTokens} tokens · ${rate} tok/s${stats.stopped ? ' · stopped' : ''}`;
  } else {
    dom.stats.textContent = '';
  }
}

function renderModeSwitch(): void {
  for (const btn of modeButtons) {
    const selected = btn.dataset['mode'] === state.mode;
    btn.setAttribute('aria-selected', String(selected));
    btn.setAttribute('aria-pressed', String(selected));
  }
}

function renderSubjects(): void {
  dom.subjectRow.hidden = state.mode !== 'chat';
  for (const btn of subjectButtons) {
    btn.setAttribute('aria-pressed', String(btn.dataset.subject === state.subject));
    btn.disabled = !canSelectSubject(state);
  }
}

function render(): void {
  renderStatus();
  renderLoadButton();
  renderBanners();
  renderProgress();
  renderMessages();
  renderComposer();
  renderModeSwitch();
  renderSubjects();
  // Update model display for current mode
  const currentModel = modelForMode(state.mode);
  dom.model.textContent = modelDescription(currentModel);
  dom.model.title = `Downloaded from the Hugging Face Hub: ${modelRepoUrl(currentModel)}`;
}

// ---------------------------------------------------------------------------
// Startup
// ---------------------------------------------------------------------------

// Debug aid for automated checks: drive the app state without a loaded model.
(window as unknown as { __webLlmDebug?: unknown }).__webLlmDebug = {
  dispatch,
  getState: () => state,
  getBackend: () => activeBackend,
};

setBackend(null);
render();

// Multi-threaded WASM needs cross-origin isolation, which the service worker provides.
// On the first visit this reloads the page once, right away (nothing is loaded yet).
void ensureCrossOriginIsolation(import.meta.env.BASE_URL);
