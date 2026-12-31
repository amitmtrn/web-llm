import './style.css';

import { buildChatMessages, DEFAULT_SYSTEM_PROMPT } from './chat';
import { GENERATION_DEFAULTS, MAX_NEW_TOKENS_RANGE, TEMPERATURE_RANGE } from './generation';
import { MODEL, modelDescription, modelRepoUrl } from './models';
import { filePercent, formatBytes, overallProgress } from './progress';
import type { GenerationOptions, UiToWorker, WorkerToUi } from './protocol';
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
  canSend,
  canStop,
  initialState,
  needsFreshWorker,
  reducer,
  statusLabel,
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
const KEY_SYSTEM_PROMPT = `${MODEL.id}:systemPrompt`;
const KEY_TEMPERATURE = `${MODEL.id}:temperature`;
const KEY_MAX_TOKENS = `${MODEL.id}:maxTokens`;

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

function generationOptions(): GenerationOptions {
  return {
    temperature: readTemperature(dom.temperature.value),
    maxNewTokens: readMaxTokens(dom.maxTokens.value),
  };
}

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

let state: AppState = initialState(MODEL.id);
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
    dispatch({ type: 'GENERATE_ERROR', requestId: state.requestId, message, onWebGpu: activeBackend?.device === 'webgpu' });
  });
  return w;
}

/** Drops the worker (with any download, model and ONNX Runtime state in it) and starts a new one. */
function restartWorker(): void {
  worker.terminate();
  worker = createWorker();
}

function sendLoad(): void {
  send({
    type: 'load',
    loadId: state.loadId,
    modelId: state.modelId,
    ...loadBackendRequest(forceWasmFromSearch(location.search), state.webGpuFailure),
  });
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
      dispatch({ type: 'LOAD_READY', loadId: message.loadId });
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
      dispatch({ type: 'TOKEN', requestId: message.requestId, text: message.text });
      break;
    case 'done':
      dispatch({
        type: 'GENERATE_DONE',
        requestId: message.requestId,
        text: message.text,
        stats: { numTokens: message.numTokens, durationMs: message.durationMs, stopped: message.stopped },
      });
      break;
    case 'error':
      if (message.phase === 'load') {
        dispatch({ type: 'LOAD_ERROR', loadId: message.loadId, message: message.message });
      } else {
        dispatch({
          type: 'GENERATE_ERROR',
          requestId: message.requestId,
          message: message.message,
          onWebGpu: activeBackend?.device === 'webgpu',
        });
      }
      break;
  }
}

/** The backend the loaded model runs on; null until a load finishes. */
let activeBackend: BackendInfo | null = null;

function setBackend(backend: BackendInfo | null): void {
  activeBackend = backend;
  dom.runtime.textContent = backend ? describeBackend(backend, MODEL.quantization) : describePendingBackend(MODEL.quantization);
  dom.runtime.title = backendTooltip(backend);
  dom.runtime.dataset.backend = backend?.device ?? 'pending';
}

function startLoad(): void {
  // A reload, a retry after an error, or a load replacing one in flight: never reuse
  // the worker (see needsFreshWorker). Only the very first load uses the initial one.
  if (needsFreshWorker(state)) restartWorker();
  setBackend(null);
  dispatch({ type: 'LOAD_START', modelId: MODEL.id });
  sendLoad();
}

function submit(): void {
  if (!canSend(state)) return;
  const content = dom.input.value;
  dispatch({ type: 'SEND', content });
  if (state.status !== 'generating') return; // blank input
  dom.input.value = '';
  autosizeInput();
  stickToBottom = true;
  send({
    type: 'generate',
    requestId: state.requestId,
    messages: buildChatMessages(dom.systemPrompt.value, state.messages),
    options: generationOptions(),
  });
}

// ---------------------------------------------------------------------------
// Events
// ---------------------------------------------------------------------------

dom.load.addEventListener('click', () => startLoad());
dom.errorRetry.addEventListener('click', () => startLoad());
dom.errorDismiss.addEventListener('click', () => dispatch({ type: 'DISMISS_ERROR' }));
dom.stop.addEventListener('click', () => send({ type: 'stop' }));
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
  if (message && message.role === 'assistant') tts.toggle(index, message.content, ttsEngine());
});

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

  const overall = overallProgress(state.progress);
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
  switch (state.status) {
    case 'idle':
      return `Press “Load model” to get the Hebrew model. It downloads once (~${MODEL.sizeMB} MB), then runs on your GPU (WebGPU) or CPU, fully on this device.`;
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

    let text = bubble.querySelector<HTMLDivElement>(':scope > .msg-text');
    if (!text) {
      text = document.createElement('div');
      text.className = 'msg-text';
      // Hebrew text reads right-to-left, English left-to-right.
      text.dir = 'auto';
      text.lang = 'he';
      bubble.prepend(text);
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

function render(): void {
  renderStatus();
  renderLoadButton();
  renderBanners();
  renderProgress();
  renderMessages();
  renderComposer();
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
dom.model.textContent = modelDescription();
dom.model.title = `Downloaded from the Hugging Face Hub: ${modelRepoUrl()}`;
render();

// Multi-threaded WASM needs cross-origin isolation, which the service worker provides.
// On the first visit this reloads the page once, right away (nothing is loaded yet).
void ensureCrossOriginIsolation(import.meta.env.BASE_URL);
