import { describe, expect, it } from 'vitest';
import type { AgentStep } from '../src/agent/loop';
import { EMPTY_TRACE, type AgentTrace } from '../src/agent/trace';
import {
  canClear,
  canSelectSubject,
  canSend,
  canStop,
  initialState,
  isBusy,
  needsFreshWorker,
  reducer,
  statusLabel,
  subjectToLoad,
  type Action,
  type AppState,
} from '../src/state';

const CHAT_MODEL_ID = 'amit7000/hebrew-gemma-3-1b-onnx';
const AGENT_MODEL_ID = 'amit7000/hebrew-gemma-3-1b-js-agent-onnx';
const run = (actions: Action[], from: AppState = initialState()): AppState => actions.reduce(reducer, from);

const loading = (): AppState => run([{ type: 'LOAD_START', modelId: CHAT_MODEL_ID }]);
const ready = (): AppState => reducer(loading(), { type: 'LOAD_READY', loadId: 1 });
const generating = (): AppState => reducer(ready(), { type: 'SEND', content: 'hello' });
const stats = { numTokens: 3, durationMs: 100, stopped: false };
const last = <T>(items: readonly T[]): T | undefined => items[items.length - 1];

describe('initial state', () => {
  it('starts idle with nothing loaded', () => {
    const state = initialState();
    expect(state).toMatchObject({ status: 'idle', modelId: CHAT_MODEL_ID, messages: [], error: null });
    expect(canSend(state)).toBe(false);
    expect(canStop(state)).toBe(false);
    expect(canClear(state)).toBe(false);
    expect(isBusy(state)).toBe(false);
    expect(statusLabel(state)).toBe('Not loaded');
  });
});

describe('loading', () => {
  it('idle -> loading', () => {
    const state = loading();
    expect(state).toMatchObject({ status: 'loading', loadId: 1 });
    expect(isBusy(state)).toBe(true);
    expect(canSend(state)).toBe(false);
  });

  it('accumulates progress for the current load', () => {
    const state = run(
      [
        { type: 'LOAD_PROGRESS', loadId: 1, event: { file: 'a', status: 'progress', loaded: 5, total: 10 } },
        { type: 'LOAD_PROGRESS', loadId: 1, event: { file: 'b', status: 'initiate' } },
      ],
      loading(),
    );
    expect(state.progress.files).toHaveLength(2);
    expect(state.progress.files[0]).toMatchObject({ loaded: 5, total: 10 });
  });

  it('ignores progress, ready and error from a stale load', () => {
    const state = loading();
    const stale = 0;
    expect(
      reducer(state, { type: 'LOAD_PROGRESS', loadId: stale, event: { file: 'a', status: 'initiate' } }),
    ).toBe(state);
    expect(reducer(state, { type: 'LOAD_READY', loadId: stale })).toBe(state);
    expect(reducer(state, { type: 'LOAD_ERROR', loadId: stale, message: 'x' })).toBe(state);
  });

  it('loading -> ready', () => {
    const state = ready();
    expect(state.status).toBe('ready');
    expect(canSend(state)).toBe(true);
    expect(statusLabel(state)).toBe('Ready');
  });

  it('loading -> error, and error -> loading on retry', () => {
    const failed = reducer(loading(), { type: 'LOAD_ERROR', loadId: 1, message: 'Failed to fetch' });
    expect(failed).toMatchObject({ status: 'error', error: 'Failed to fetch' });
    expect(canSend(failed)).toBe(false);

    const retry = reducer(failed, { type: 'LOAD_START', modelId: CHAT_MODEL_ID });
    expect(retry).toMatchObject({ status: 'loading', error: null, loadId: 2 });
  });

  it('reloading from ready keeps the conversation', () => {
    const chatted = run(
      [
        { type: 'TOKEN', requestId: 2, text: 'hi' },
        { type: 'GENERATE_DONE', requestId: 2, text: 'hi', stats },
      ],
      generating(),
    );
    const next = reducer(chatted, { type: 'LOAD_START', modelId: CHAT_MODEL_ID });
    expect(next).toMatchObject({ status: 'loading', modelId: CHAT_MODEL_ID, loadId: 2 });
    expect(next.messages).toHaveLength(2);
    expect(next.progress.files).toEqual([]);
  });

  it('a newer load supersedes an older one', () => {
    const second = reducer(loading(), { type: 'LOAD_START', modelId: CHAT_MODEL_ID });
    expect(second.loadId).toBe(2);
    expect(reducer(second, { type: 'LOAD_READY', loadId: 1 }).status).toBe('loading');
    expect(reducer(second, { type: 'LOAD_READY', loadId: 2 }).status).toBe('ready');
  });
});

describe('WebGPU fallback', () => {
  const REASON = "WebGPU failed: Cannot read properties of undefined (reading 'destroy')";
  const withProgress = (): AppState =>
    reducer(loading(), { type: 'LOAD_PROGRESS', loadId: 1, event: { file: 'a', status: 'progress', loaded: 5, total: 10 } });

  it('keeps loading the same load, without an error, and restarts the progress', () => {
    const state = reducer(withProgress(), { type: 'LOAD_FALLBACK', loadId: 1, reason: REASON });
    expect(state).toMatchObject({ status: 'loading', loadId: 1, error: null, webGpuFailure: REASON });
    expect(state.progress.files).toEqual([]);
    expect(statusLabel(state)).toBe('Loading model…');
    // The new worker answers with the same load id.
    expect(reducer(state, { type: 'LOAD_READY', loadId: 1 })).toMatchObject({ status: 'ready', webGpuFailure: REASON });
  });

  it('the restarted load can still fail', () => {
    const state = run(
      [
        { type: 'LOAD_FALLBACK', loadId: 1, reason: REASON },
        { type: 'LOAD_ERROR', loadId: 1, message: 'out of memory' },
      ],
      loading(),
    );
    expect(state).toMatchObject({ status: 'error', error: 'out of memory', webGpuFailure: REASON });
  });

  it('ignores a fallback from a stale load, or when not loading', () => {
    const second = reducer(loading(), { type: 'LOAD_START', modelId: CHAT_MODEL_ID });
    expect(reducer(second, { type: 'LOAD_FALLBACK', loadId: 1, reason: REASON })).toBe(second);
    const r = ready();
    expect(reducer(r, { type: 'LOAD_FALLBACK', loadId: 1, reason: REASON })).toBe(r);
  });

  it('remembers the failure across later loads', () => {
    const state = run(
      [
        { type: 'LOAD_FALLBACK', loadId: 1, reason: REASON },
        { type: 'LOAD_READY', loadId: 1 },
        { type: 'LOAD_START', modelId: CHAT_MODEL_ID },
      ],
      loading(),
    );
    expect(state).toMatchObject({ status: 'loading', loadId: 2, webGpuFailure: REASON });
  });

  it('a generation failure on WebGPU is reported and marks WebGPU as failed', () => {
    const start = generating();
    const failed = reducer(start, { type: 'GENERATE_ERROR', requestId: start.requestId, message: 'device lost', onWebGpu: true });
    expect(failed).toMatchObject({
      status: 'ready',
      error: 'device lost',
      webGpuFailure: 'WebGPU failed while generating: device lost',
    });
    expect(canSend(failed)).toBe(true);
    const onWasm = reducer(start, { type: 'GENERATE_ERROR', requestId: start.requestId, message: 'boom' });
    expect(onWasm.webGpuFailure).toBeNull();
  });
});

describe('needsFreshWorker', () => {
  it('reuses only the worker created with the page', () => {
    expect(needsFreshWorker(initialState())).toBe(false);
  });

  it('replaces the worker for a retry after an error, a reload, or a load in flight', () => {
    const failed = reducer(loading(), { type: 'LOAD_ERROR', loadId: 1, message: 'network error' });
    expect(needsFreshWorker(failed)).toBe(true);
    expect(needsFreshWorker(loading())).toBe(true);
    expect(needsFreshWorker(ready())).toBe(true);
    expect(needsFreshWorker(generating())).toBe(true);
  });
});

describe('generating', () => {
  it('ready -> generating adds the user message and an assistant placeholder', () => {
    const state = generating();
    expect(state.status).toBe('generating');
    expect(state.messages).toEqual([
      { role: 'user', content: 'hello' },
      { role: 'assistant', content: '' },
    ]);
    expect(canStop(state)).toBe(true);
    expect(canSend(state)).toBe(false);
    expect(canClear(state)).toBe(false);
  });

  it('cannot send when not ready or when the text is blank', () => {
    const idle = initialState();
    expect(reducer(idle, { type: 'SEND', content: 'hi' })).toBe(idle);
    const l = loading();
    expect(reducer(l, { type: 'SEND', content: 'hi' })).toBe(l);
    const r = ready();
    expect(reducer(r, { type: 'SEND', content: '   \n' })).toBe(r);
    const g = generating();
    expect(reducer(g, { type: 'SEND', content: 'again' })).toBe(g);
  });

  it('appends streamed tokens to the assistant message', () => {
    const { requestId } = generating();
    const state = run(
      [
        { type: 'TOKEN', requestId, text: 'Hi' },
        { type: 'TOKEN', requestId, text: ' there' },
      ],
      generating(),
    );
    expect(last(state.messages)).toEqual({ role: 'assistant', content: 'Hi there' });
  });

  it('ignores tokens from a stale request', () => {
    const state = generating();
    expect(reducer(state, { type: 'TOKEN', requestId: state.requestId - 1, text: 'x' })).toBe(state);
  });

  it('generating -> ready on done; streamed text wins over the final text', () => {
    const start = generating();
    const state = run(
      [
        { type: 'TOKEN', requestId: start.requestId, text: 'streamed' },
        { type: 'GENERATE_DONE', requestId: start.requestId, text: 'final', stats },
      ],
      start,
    );
    expect(state.status).toBe('ready');
    expect(last(state.messages)!.content).toBe('streamed');
    expect(state.lastStats).toEqual(stats);
    expect(canClear(state)).toBe(true);
  });

  it('uses the final text when nothing was streamed', () => {
    const start = generating();
    const state = reducer(start, { type: 'GENERATE_DONE', requestId: start.requestId, text: 'final', stats });
    expect(last(state.messages)).toEqual({ role: 'assistant', content: 'final' });
  });

  it('drops the placeholder when generation produced nothing (e.g. stopped at once)', () => {
    const start = generating();
    const state = reducer(start, {
      type: 'GENERATE_DONE',
      requestId: start.requestId,
      text: '',
      stats: { ...stats, numTokens: 0, stopped: true },
    });
    expect(state.status).toBe('ready');
    expect(state.messages).toEqual([{ role: 'user', content: 'hello' }]);
  });

  it('a generation error returns to ready with the error and keeps partial text', () => {
    const start = generating();
    const empty = reducer(start, { type: 'GENERATE_ERROR', requestId: start.requestId, message: 'boom' });
    expect(empty).toMatchObject({ status: 'ready', error: 'boom' });
    expect(empty.messages).toEqual([{ role: 'user', content: 'hello' }]);

    const partial = run(
      [
        { type: 'TOKEN', requestId: start.requestId, text: 'par' },
        { type: 'GENERATE_ERROR', requestId: start.requestId, message: 'boom' },
      ],
      start,
    );
    expect(last(partial.messages)).toEqual({ role: 'assistant', content: 'par' });
    expect(reducer(partial, { type: 'DISMISS_ERROR' }).error).toBeNull();
  });

  it('sending again clears a previous generation error', () => {
    const start = generating();
    const failed = reducer(start, { type: 'GENERATE_ERROR', requestId: start.requestId, message: 'boom' });
    expect(reducer(failed, { type: 'SEND', content: 'retry' })).toMatchObject({ status: 'generating', error: null });
  });

  it('reloading mid-generation drops the empty placeholder and invalidates the request', () => {
    const start = generating();
    const next = reducer(start, { type: 'LOAD_START', modelId: CHAT_MODEL_ID });
    expect(next.status).toBe('loading');
    expect(next.messages).toEqual([{ role: 'user', content: 'hello' }]);
    expect(reducer(next, { type: 'TOKEN', requestId: start.requestId, text: 'late' })).toBe(next);
    expect(reducer(next, { type: 'GENERATE_DONE', requestId: start.requestId, text: 'late', stats })).toBe(next);
  });
});

describe('clear', () => {
  it('clears the conversation when ready', () => {
    const start = generating();
    const done = reducer(start, { type: 'GENERATE_DONE', requestId: start.requestId, text: 'ok', stats });
    const cleared = reducer(done, { type: 'CLEAR' });
    expect(cleared).toMatchObject({ status: 'ready', messages: [], lastStats: null });
  });

  it('is ignored while generating', () => {
    const state = generating();
    expect(reducer(state, { type: 'CLEAR' })).toBe(state);
  });

  it('keeps a load error visible', () => {
    const failed = reducer(loading(), { type: 'LOAD_ERROR', loadId: 1, message: 'nope' });
    expect(reducer(failed, { type: 'CLEAR' }).error).toBe('nope');
    expect(reducer(failed, { type: 'DISMISS_ERROR' })).toBe(failed);
  });
});

describe('agent mode', () => {
  const agentGenerating = (): AppState => reducer(ready(), { type: 'SEND', content: 'שאלה', agent: true });
  const toolStep: AgentStep = {
    thought: 'צריך לחשב',
    toolCall: { name: 'run_js', arguments: { code: '2+2' } },
    toolResult: { result: 4 },
    durationMs: 1,
    raw: '<think>צריך לחשב</think>\n<tool_call>{"name":"run_js","arguments":{"code":"2+2"}}</tool_call>',
    toolResponse: '<tool_response>{"result":4}</tool_response>',
  };
  const thinking: AgentTrace = { ...EMPTY_TRACE, live: { phase: 'thinking', thought: 'חושב על זה', toolCall: null } };
  const finished: AgentTrace = { steps: [toolStep], live: null, finalThought: 'יש תוצאה', finalRaw: '<think>יש תוצאה</think>\n4' };

  it('SEND with agent adds a reply that carries an empty trace; without it, none', () => {
    expect(agentGenerating().messages).toEqual([
      { role: 'user', content: 'שאלה' },
      { role: 'assistant', content: '', agent: EMPTY_TRACE },
    ]);
    expect(last(generating().messages)).not.toHaveProperty('agent');
    expect(last(reducer(ready(), { type: 'SEND', content: 'x', agent: false }).messages)).not.toHaveProperty('agent');
  });

  it('AGENT_UPDATE replaces the trace and leaves the answer text alone', () => {
    const start = agentGenerating();
    const state = run(
      [
        { type: 'TOKEN', requestId: start.requestId, text: 'חלק' },
        { type: 'AGENT_UPDATE', requestId: start.requestId, trace: thinking },
      ],
      start,
    );
    expect(last(state.messages)).toEqual({ role: 'assistant', content: 'חלק', agent: thinking });
    expect(state.status).toBe('generating');
  });

  it('answer tokens keep the trace', () => {
    const start = agentGenerating();
    const state = run(
      [
        { type: 'AGENT_UPDATE', requestId: start.requestId, trace: thinking },
        { type: 'TOKEN', requestId: start.requestId, text: 'תשו' },
        { type: 'TOKEN', requestId: start.requestId, text: 'בה' },
      ],
      start,
    );
    expect(last(state.messages)).toEqual({ role: 'assistant', content: 'תשובה', agent: thinking });
  });

  it('ANSWER_RESET clears the streamed answer but not the trace', () => {
    const start = agentGenerating();
    const state = run(
      [
        { type: 'AGENT_UPDATE', requestId: start.requestId, trace: thinking },
        { type: 'TOKEN', requestId: start.requestId, text: 'רגע' },
        { type: 'ANSWER_RESET', requestId: start.requestId },
      ],
      start,
    );
    expect(last(state.messages)).toEqual({ role: 'assistant', content: '', agent: thinking });
  });

  it('AGENT_DONE sets the final answer and trace, and returns to ready', () => {
    const start = agentGenerating();
    const state = run(
      [
        { type: 'TOKEN', requestId: start.requestId, text: '4 ' },
        { type: 'AGENT_DONE', requestId: start.requestId, answer: '4', trace: finished, stats },
      ],
      start,
    );
    expect(state).toMatchObject({ status: 'ready', lastStats: stats });
    // The loop's answer wins over what was streamed (it is trimmed, or a note).
    expect(last(state.messages)).toEqual({ role: 'assistant', content: '4', agent: finished });
    expect(canSend(state)).toBe(true);
  });

  it('ignores agent actions from a stale request or when not generating', () => {
    const start = agentGenerating();
    const stale = start.requestId - 1;
    expect(reducer(start, { type: 'AGENT_UPDATE', requestId: stale, trace: thinking })).toBe(start);
    expect(reducer(start, { type: 'ANSWER_RESET', requestId: stale })).toBe(start);
    expect(reducer(start, { type: 'AGENT_DONE', requestId: stale, answer: 'x', trace: finished, stats })).toBe(start);
    const r = ready();
    expect(reducer(r, { type: 'AGENT_UPDATE', requestId: r.requestId, trace: thinking })).toBe(r);
    expect(reducer(r, { type: 'AGENT_DONE', requestId: r.requestId, answer: 'x', trace: finished, stats })).toBe(r);
  });

  it('drops a reply that ended with neither text nor trace (stopped at once)', () => {
    const start = agentGenerating();
    const state = reducer(start, {
      type: 'AGENT_DONE',
      requestId: start.requestId,
      answer: '',
      trace: EMPTY_TRACE,
      stats: { ...stats, numTokens: 0, stopped: true },
    });
    expect(state.messages).toEqual([{ role: 'user', content: 'שאלה' }]);
  });

  it('keeps a reply that was stopped after a tool ran, even without answer text', () => {
    const start = agentGenerating();
    const stoppedTrace: AgentTrace = { steps: [toolStep], live: null, finalThought: '', finalRaw: '' };
    const state = reducer(start, {
      type: 'AGENT_DONE',
      requestId: start.requestId,
      answer: '',
      trace: stoppedTrace,
      stats: { ...stats, stopped: true },
    });
    expect(last(state.messages)).toEqual({ role: 'assistant', content: '', agent: stoppedTrace });
  });

  it('an error mid-turn keeps the trace so far, no longer marked as working', () => {
    const start = agentGenerating();
    const state = run(
      [
        { type: 'AGENT_UPDATE', requestId: start.requestId, trace: { ...thinking, steps: [toolStep] } },
        { type: 'GENERATE_ERROR', requestId: start.requestId, message: 'boom' },
      ],
      start,
    );
    expect(state).toMatchObject({ status: 'ready', error: 'boom' });
    expect(last(state.messages)).toEqual({
      role: 'assistant',
      content: '',
      agent: { steps: [toolStep], live: null, finalThought: 'חושב על זה', finalRaw: '' },
    });
  });

  it('an error before anything happened removes the empty reply', () => {
    const start = agentGenerating();
    const state = reducer(start, { type: 'GENERATE_ERROR', requestId: start.requestId, message: 'boom' });
    expect(state.messages).toEqual([{ role: 'user', content: 'שאלה' }]);
  });

  it('reloading mid-turn settles the trace and ignores what arrives later', () => {
    const start = agentGenerating();
    const working = reducer(start, { type: 'AGENT_UPDATE', requestId: start.requestId, trace: thinking });
    const next = reducer(working, { type: 'LOAD_START', modelId: CHAT_MODEL_ID });
    expect(last(next.messages)!.agent).toMatchObject({ live: null, finalThought: 'חושב על זה' });
    expect(reducer(next, { type: 'AGENT_DONE', requestId: start.requestId, answer: 'late', trace: finished, stats })).toBe(next);
    expect(reducer(next, { type: 'AGENT_UPDATE', requestId: start.requestId, trace: thinking })).toBe(next);
  });

  it('plain chat is untouched: a plain reply never gets a trace', () => {
    const start = generating();
    const state = run(
      [
        { type: 'TOKEN', requestId: start.requestId, text: 'hi' },
        { type: 'GENERATE_DONE', requestId: start.requestId, text: 'hi', stats },
      ],
      start,
    );
    expect(state.messages).toEqual([
      { role: 'user', content: 'hello' },
      { role: 'assistant', content: 'hi' },
    ]);
  });

  it('agent and plain replies can follow each other in one conversation', () => {
    const start = agentGenerating();
    const afterAgent = reducer(start, { type: 'AGENT_DONE', requestId: start.requestId, answer: '4', trace: finished, stats });
    const plain = reducer(afterAgent, { type: 'SEND', content: 'ועכשיו בלי סוכן' });
    expect(plain.messages).toHaveLength(4);
    expect(plain.messages[1]).toHaveProperty('agent', finished);
    expect(plain.messages[3]).toEqual({ role: 'assistant', content: '' });
  });
});

describe('mode switching', () => {
  it('starts in chat mode with chat model', () => {
    const state = initialState();
    expect(state.mode).toBe('chat');
    expect(state.modelId).toBe(CHAT_MODEL_ID);
    expect(state.chatMessages).toEqual([]);
    expect(state.agentMessages).toEqual([]);
  });

  it('SWITCH_MODE saves current messages and loads the other mode\'s history', () => {
    const chatted = run([
      { type: 'LOAD_START', modelId: CHAT_MODEL_ID },
      { type: 'LOAD_READY', loadId: 1 },
      { type: 'SEND', content: 'שלום' },
      { type: 'GENERATE_DONE', requestId: 2, text: 'שלום!', stats: { numTokens: 1, durationMs: 10, stopped: false } },
    ]);
    expect(chatted.messages).toHaveLength(2);

    const switched = reducer(chatted, { type: 'SWITCH_MODE', mode: 'agent', modelId: AGENT_MODEL_ID });
    expect(switched.mode).toBe('agent');
    expect(switched.modelId).toBe(AGENT_MODEL_ID);
    expect(switched.messages).toEqual([]);  // Agent history is empty
    expect(switched.chatMessages).toHaveLength(2);  // Saved chat history
    expect(switched.status).toBe('idle');
  });

  it('restores the other mode\'s history when switching back', () => {
    const state = run([
      { type: 'LOAD_START', modelId: CHAT_MODEL_ID },
      { type: 'LOAD_READY', loadId: 1 },
      { type: 'SEND', content: 'שלום' },
      { type: 'GENERATE_DONE', requestId: 2, text: 'שלום!', stats: { numTokens: 1, durationMs: 10, stopped: false } },
    ]);
    const toAgent = reducer(state, { type: 'SWITCH_MODE', mode: 'agent', modelId: AGENT_MODEL_ID });
    const backToChat = reducer(toAgent, { type: 'SWITCH_MODE', mode: 'chat', modelId: CHAT_MODEL_ID });
    expect(backToChat.mode).toBe('chat');
    expect(backToChat.messages).toHaveLength(2);
  });

  it('is a no-op when switching to the same mode', () => {
    const state = initialState();
    expect(reducer(state, { type: 'SWITCH_MODE', mode: 'chat', modelId: CHAT_MODEL_ID })).toBe(state);
  });
});

describe('subject (LoRA) selection', () => {
  const pick = (from: AppState, subject: 'none' | 'civics' | 'water_cycle'): AppState =>
    reducer(from, { type: 'SELECT_SUBJECT', subject });
  const lora = (from: AppState): AppState => ({ ...from, method: 'lora' });

  it('starts without a subject, or with the saved one', () => {
    expect(initialState()).toMatchObject({ subject: 'none', loadedSubject: null });
    expect(initialState('chat', 'civics').subject).toBe('civics');
  });

  it('shows the adapter being loaded, then the one that is active', () => {
    const picked = pick(lora(ready()), 'civics');
    expect(subjectToLoad(picked)).toBe('civics');
    expect(statusLabel(picked)).toBe('Ready'); // the plain model is still the loaded one
    const load = reducer(picked, { type: 'LOAD_START', modelId: CHAT_MODEL_ID });
    expect(load.loadedSubject).toBeNull();
    expect(statusLabel(load)).toBe('Loading model… · LoRA: אזרחות');
    const done = reducer(load, { type: 'LOAD_READY', loadId: 2, subject: 'civics' });
    expect(done.loadedSubject).toBe('civics');
    expect(statusLabel(done)).toBe('Ready · LoRA: אזרחות');
  });

  it('switching subjects supersedes a load in flight and keeps the conversation', () => {
    const chatted = lora(run([{ type: 'GENERATE_DONE', requestId: 2, text: 'hi', stats }], generating()));
    const first = reducer(pick(chatted, 'civics'), { type: 'LOAD_START', modelId: CHAT_MODEL_ID });
    const second = reducer(pick(first, 'water_cycle'), { type: 'LOAD_START', modelId: CHAT_MODEL_ID });
    expect(reducer(second, { type: 'LOAD_READY', loadId: 2, subject: 'civics' })).toBe(second);
    const done = reducer(second, { type: 'LOAD_READY', loadId: 3, subject: 'water_cycle' });
    expect(done).toMatchObject({ status: 'ready', loadedSubject: 'water_cycle' });
    expect(done.messages).toHaveLength(2);
  });

  it('going back to none loads the plain model', () => {
    const state = reducer(pick(initialState('chat', 'civics', 'lora'), 'none'), { type: 'LOAD_START', modelId: CHAT_MODEL_ID });
    expect(subjectToLoad(state)).toBe('none');
    expect(statusLabel(state)).toBe('Loading model…');
  });

  it('is ignored for the same subject, while generating and in agent mode', () => {
    for (const [state, subject] of [
      [ready(), 'none'],
      [generating(), 'civics'],
      [initialState('agent'), 'civics'],
    ] as const) {
      expect(pick(state, subject)).toBe(state);
    }
    expect(canSelectSubject(ready())).toBe(true);
    expect(canSelectSubject(generating())).toBe(false);
  });

  it('agent mode never loads an adapter; the choice is back in chat mode', () => {
    const agent = reducer(initialState('chat', 'civics', 'lora'), { type: 'SWITCH_MODE', mode: 'agent', modelId: AGENT_MODEL_ID });
    expect(subjectToLoad(agent)).toBe('none');
    const load = reducer(agent, { type: 'LOAD_START', modelId: AGENT_MODEL_ID });
    expect(statusLabel(load)).toBe('Loading model…');
    const chat = reducer(load, { type: 'SWITCH_MODE', mode: 'chat', modelId: CHAT_MODEL_ID });
    expect(subjectToLoad(chat)).toBe('civics');
  });

  it('a WebGPU fallback keeps the subject for the restarted load', () => {
    const load = reducer(initialState('chat', 'civics', 'lora'), { type: 'LOAD_START', modelId: CHAT_MODEL_ID });
    const fallback = reducer(load, { type: 'LOAD_FALLBACK', loadId: 1, reason: 'x' });
    expect(subjectToLoad(fallback)).toBe('civics');
  });
});
