/** Choosing between LoRA, RAG and RAG + LoRA, and what each of them loads. */
import { describe, expect, it } from 'vitest';
import { CHAT_MODEL, AGENT_MODEL } from '../src/models';
import { ANSWER_METHODS, DEFAULT_METHOD, parseMethod, type AnswerMethod } from '../src/rag/config';
import type { Retrieval } from '../src/rag/knowledge';
import {
  canSelectMethod,
  initialState,
  reducer,
  showsMethods,
  statusLabel,
  subjectToLoad,
  subjectToRetrieve,
  type Action,
  type AppState,
} from '../src/state';

const run = (state: AppState, ...actions: Action[]): AppState => actions.reduce(reducer, state);
const pick = (method: AnswerMethod): Action => ({ type: 'SELECT_METHOD', method });
const loaded = (state: AppState): AppState =>
  run(
    state,
    { type: 'LOAD_START', modelId: CHAT_MODEL.id },
    { type: 'LOAD_READY', loadId: state.loadId + 1, subject: subjectToLoad(state) },
  );

describe('answer methods', () => {
  it('has the three methods in order, RAG being the default', () => {
    expect(ANSWER_METHODS.map((m) => [m.id, m.label])).toEqual([
      ['lora', 'LoRA'],
      ['rag', 'RAG'],
      ['rag_lora', 'RAG + LoRA'],
    ]);
    expect(DEFAULT_METHOD).toBe('rag');
  });

  it('a saved method is used; a missing or unknown one means RAG, also with an old saved subject', () => {
    for (const { id } of ANSWER_METHODS) expect(parseMethod(id)).toBe(id);
    for (const saved of [null, undefined, '', 'finetune']) expect(parseMethod(saved)).toBe('rag');
    const state = initialState('chat', 'civics', parseMethod(null));
    expect([subjectToLoad(state), subjectToRetrieve(state)]).toEqual(['none', 'civics']);
  });

  it.each([
    ['lora', 'civics', null, 'Ready · LoRA: אזרחות'],
    ['rag', 'none', 'civics', 'Ready · RAG: אזרחות'],
    ['rag_lora', 'civics', 'civics', 'Ready · RAG + LoRA: אזרחות'],
  ] as const)('%s loads adapter %s and retrieves from %s', (method, adapter, notes, label) => {
    const state = loaded(initialState('chat', 'civics', method));
    expect(subjectToLoad(state)).toBe(adapter);
    expect(subjectToRetrieve(state)).toBe(notes);
    expect(statusLabel(state)).toBe(label);
  });

  it('without a subject or in agent mode: no switch, no adapter, no retrieval', () => {
    for (const method of ['lora', 'rag', 'rag_lora'] as const) {
      const agent = reducer(initialState('chat', 'civics', method), { type: 'SWITCH_MODE', mode: 'agent', modelId: AGENT_MODEL.id });
      for (const state of [initialState('chat', 'none', method), agent]) {
        expect(showsMethods(state)).toBe(false);
        expect(reducer(state, pick('lora'))).toBe(reducer(state, pick('rag_lora')));
        expect([subjectToLoad(state), subjectToRetrieve(state)]).toEqual(['none', null]);
      }
      expect(agent.method).toBe(method); // and it is still chosen back in Chat mode
    }
  });

  it('the required adapter changes only when LoRA is turned on or off, or its subject changes', () => {
    const reloads = (from: AppState, action: Action): boolean => subjectToLoad(reducer(from, action)) !== subjectToLoad(from);
    const on = (method: AnswerMethod): AppState => loaded(initialState('chat', 'civics', method));
    const water: Action = { type: 'SELECT_SUBJECT', subject: 'water_cycle' };
    const none: Action = { type: 'SELECT_SUBJECT', subject: 'none' };
    expect(reloads(on('lora'), pick('rag_lora'))).toBe(false);
    expect(reloads(on('rag_lora'), pick('lora'))).toBe(false);
    expect(reloads(on('rag'), water)).toBe(false);
    expect(reloads(on('rag'), none)).toBe(false);
    expect(reloads(on('rag'), pick('lora'))).toBe(true);
    expect(reloads(on('rag_lora'), pick('rag'))).toBe(true);
    expect(reloads(on('rag_lora'), water)).toBe(true);
    expect(reloads(on('lora'), none)).toBe(true);
  });

  it('cannot be changed while a reply is generated', () => {
    const state = reducer(loaded(initialState('chat', 'civics')), { type: 'SEND', content: 'שאלה' });
    expect(canSelectMethod(state)).toBe(false);
    expect(reducer(state, pick('lora'))).toBe(state);
  });
});

describe('the notes of a RAG answer', () => {
  const retrieval: Retrieval = {
    passages: [{ id: 'n1', title: 'כותרת', text: 'טקסט הקטע' }],
    topCosine: 0.9,
    lowConfidence: false,
  };
  const asked = reducer(loaded(initialState('chat', 'civics')), { type: 'SEND', content: 'שאלה' });
  const { requestId } = asked;

  it('are kept next to the answer, not in its content (which is what is read aloud)', () => {
    const done = run(
      asked,
      { type: 'RAG_RETRIEVED', requestId, retrieval },
      { type: 'TOKEN', requestId, text: 'תשובה' },
      { type: 'GENERATE_DONE', requestId, text: 'תשובה', stats: { numTokens: 1, durationMs: 1, stopped: false } },
    );
    expect(done.messages).toEqual([
      { role: 'user', content: 'שאלה' },
      { role: 'assistant', content: 'תשובה', rag: retrieval },
    ]);
  });

  it('are ignored for a stale turn, and go away with a reply that has no text', () => {
    expect(reducer(asked, { type: 'RAG_RETRIEVED', requestId: requestId - 1, retrieval })).toBe(asked);
    const failed = run(asked, { type: 'RAG_RETRIEVED', requestId, retrieval }, { type: 'GENERATE_ERROR', requestId, message: 'x' });
    expect(failed.messages).toEqual([{ role: 'user', content: 'שאלה' }]);
    expect(failed.webGpuFailure).toBeNull();
  });
});
