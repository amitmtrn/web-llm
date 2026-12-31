import { describe, expect, it, vi } from 'vitest';
import type { ChatMessage } from '../src/chat';
import { AGENT_SYSTEM_PROMPT, formatToolResponse } from '../src/agent/format';
import {
  buildAgentMessages,
  MAX_AGENT_STEPS,
  NO_ANSWER_NOTE,
  runAgentTurn,
  STEP_LIMIT_NOTE,
  TOOL_CALL_ERROR_NOTE,
  type AgentStepUpdate,
  type AgentTurnOptions,
  type ExecuteToolFn,
  type GenerateFn,
} from '../src/agent/loop';

const call = (name: string, args: Record<string, unknown> = {}, thought = 'צריך כלי'): string =>
  `<think>${thought}</think>\n<tool_call>${JSON.stringify({ name, arguments: args })}</tool_call>`;
const answer = (text: string, thought = 'יודע'): string => `<think>${thought}</think>\n${text}`;

/** Splits text into small pieces, like a token streamer does. */
const pieces = (text: string, size = 3): string[] => text.match(new RegExp(`[\\s\\S]{1,${size}}`, 'g')) ?? [];

/** A model that replies with the scripted outputs, one per generation, streamed in pieces. */
function scriptedModel(outputs: string[], options: { stream?: boolean; tokensPerReply?: number } = {}) {
  const seen: ChatMessage[][] = [];
  const generate: GenerateFn = async (messages, onToken) => {
    const text = outputs[seen.length];
    if (text === undefined) throw new Error(`Unexpected generation #${seen.length + 1}`);
    seen.push(messages);
    if (options.stream !== false) for (const piece of pieces(text)) onToken(piece);
    return { text, numTokens: options.tokensPerReply ?? 10 };
  };
  return { generate, seen };
}

function harness(outputs: string[], overrides: Partial<AgentTurnOptions> = {}, model: Parameters<typeof scriptedModel>[1] = {}) {
  const { generate, seen } = scriptedModel(outputs, model);
  const executeTool = vi.fn<ExecuteToolFn>(async (name, args) => ({ tool: name, echo: args }));
  const updates: AgentStepUpdate[] = [];
  const events: string[] = [];
  let shown = '';
  const run = () =>
    runAgentTurn({
      history: [],
      userMessage: 'שאלה',
      generate,
      executeTool,
      onStepUpdate: (update) => updates.push(update),
      onAnswerToken: (text) => {
        shown += text;
        events.push(`token:${text}`);
      },
      onAnswerReset: () => {
        shown = '';
        events.push('reset');
      },
      ...overrides,
    });
  return { run, seen, executeTool, updates, events, shown: () => shown };
}

describe('buildAgentMessages', () => {
  it('puts the agent system prompt first, then the history and the user message', () => {
    const history: ChatMessage[] = [
      { role: 'user', content: 'היי' },
      { role: 'assistant', content: '<think>ברכה</think>\nשלום' },
    ];
    expect(buildAgentMessages(history, 'מה השעה?')).toEqual([
      { role: 'system', content: AGENT_SYSTEM_PROMPT },
      ...history,
      { role: 'user', content: 'מה השעה?' },
    ]);
  });

  it('joins neighbouring messages of one role, so roles always alternate', () => {
    // An earlier turn that ended without a reply leaves two user messages in a row.
    const messages = buildAgentMessages([{ role: 'user', content: 'ראשון' }], 'שני');
    expect(messages).toEqual([
      { role: 'system', content: AGENT_SYSTEM_PROMPT },
      { role: 'user', content: 'ראשון\n\nשני' },
    ]);
  });

  it('drops system and blank messages from the history, and does not mutate it', () => {
    const history: ChatMessage[] = [
      { role: 'system', content: 'old prompt' },
      { role: 'user', content: 'a' },
      { role: 'assistant', content: '  ' },
    ];
    const copy = structuredClone(history);
    expect(buildAgentMessages(history, 'b').map((m) => m.role)).toEqual(['system', 'user']);
    expect(history).toEqual(copy);
  });
});

describe('runAgentTurn: a direct answer', () => {
  it('returns the answer after one generation', async () => {
    const h = harness([answer('ירושלים היא בירת ישראל.')]);
    const result = await h.run();
    expect(result).toMatchObject({
      answer: 'ירושלים היא בירת ישראל.',
      steps: [],
      totalTokens: 10,
      stopped: false,
      stopReason: 'answer',
      finalThought: 'יודע',
      finalRaw: answer('ירושלים היא בירת ישראל.'),
    });
    expect(result.totalDurationMs).toBeGreaterThanOrEqual(0);
    expect(h.executeTool).not.toHaveBeenCalled();
    expect(h.seen).toHaveLength(1);
    expect(h.seen[0]).toEqual([
      { role: 'system', content: AGENT_SYSTEM_PROMPT },
      { role: 'user', content: 'שאלה' },
    ]);
  });

  it('streams only the answer: never the thought or the tags', async () => {
    const h = harness([answer('תשובה ארוכה מספיק כדי להגיע בכמה חלקים.', 'מחשבה סודית')]);
    const result = await h.run();
    expect(h.shown()).toBe(result.answer);
    expect(h.events.length).toBeGreaterThan(3);
    expect(h.events).not.toContain('reset');
    expect(h.events.join('')).not.toMatch(/סודית|think|</);
  });

  it('reports the thought while it is being written, then the answering phase', async () => {
    const h = harness([answer('תשובה', 'מחשבה ארוכה')]);
    await h.run();
    expect(h.updates[0]).toEqual({ step: 1, phase: 'thinking', thought: '', toolCall: null, steps: [] });
    const thinking = h.updates.filter((u) => u.phase === 'thinking').map((u) => u.thought);
    expect(thinking).toContain('מחשבה ארוכה');
    for (let i = 1; i < thinking.length; i++) expect(thinking[i]!.startsWith(thinking[i - 1]!)).toBe(true);
    expect(h.updates[h.updates.length - 1]).toMatchObject({ step: 1, phase: 'answering', thought: 'מחשבה ארוכה' });
    // The same state is not reported twice in a row.
    const keys = h.updates.map((u) => `${u.phase}|${u.thought}`);
    expect(keys.some((key, i) => key === keys[i - 1])).toBe(false);
  });

  it('accepts an answer with no tags at all', async () => {
    const h = harness(['סתם תשובה']);
    expect(await h.run()).toMatchObject({ answer: 'סתם תשובה', finalThought: '', stopReason: 'answer' });
    expect(h.shown()).toBe('סתם תשובה');
  });

  it('uses the returned text when nothing was streamed', async () => {
    const h = harness([answer('לא הוזרם')], {}, { stream: false });
    expect(await h.run()).toMatchObject({ answer: 'לא הוזרם', finalThought: 'יודע' });
    expect(h.shown()).toBe('לא הוזרם');
  });

  it('passes the history on, and works without any callbacks', async () => {
    const { generate, seen } = scriptedModel([answer('ok')]);
    const history: ChatMessage[] = [
      { role: 'user', content: 'קודם' },
      { role: 'assistant', content: 'תשובה קודמת' },
    ];
    const result = await runAgentTurn({ history, userMessage: 'עכשיו', generate, executeTool: async () => ({}) });
    expect(result.answer).toBe('ok');
    expect(seen[0]!.slice(1)).toEqual([...history, { role: 'user', content: 'עכשיו' }]);
  });
});

describe('runAgentTurn: tool calls', () => {
  it('runs the tool, feeds the result back and answers', async () => {
    const first = call('run_js', { code: '12 * 12' });
    const h = harness([first, answer('התוצאה היא 144.', 'יש תוצאה')]);
    h.executeTool.mockResolvedValueOnce({ result: 144 });
    const controller = new AbortController();
    const result = await runAgentTurn({
      history: [],
      userMessage: 'כמה זה 12 כפול 12?',
      generate: (messages, onToken) => scripted(messages, onToken),
      executeTool: h.executeTool,
      signal: controller.signal,
    });
    function scripted(messages: ChatMessage[], onToken: (t: string) => void) {
      h.seen.push(messages);
      const text = h.seen.length === 1 ? first : answer('התוצאה היא 144.', 'יש תוצאה');
      onToken(text);
      return Promise.resolve({ text, numTokens: 7 });
    }

    expect(h.executeTool).toHaveBeenCalledExactlyOnceWith('run_js', { code: '12 * 12' }, controller.signal);
    expect(result).toMatchObject({ answer: 'התוצאה היא 144.', totalTokens: 14, stopped: false, stopReason: 'answer', finalThought: 'יש תוצאה' });
    expect(result.steps).toEqual([
      {
        thought: 'צריך כלי',
        toolCall: { name: 'run_js', arguments: { code: '12 * 12' } },
        toolResult: { result: 144 },
        durationMs: expect.any(Number),
        raw: first,
        toolResponse: '<tool_response>{"result":144}</tool_response>',
      },
    ]);
    // The second generation sees the call as an assistant turn and the result as a user turn.
    expect(h.seen[1]).toEqual([
      { role: 'system', content: AGENT_SYSTEM_PROMPT },
      { role: 'user', content: 'כמה זה 12 כפול 12?' },
      { role: 'assistant', content: first },
      { role: 'user', content: formatToolResponse({ result: 144 }) },
    ]);
  });

  it('does not stream anything while a tool is being called', async () => {
    const h = harness([call('run_js', { code: 'new Date().toISOString()' }), answer('היום יום חמישי.')]);
    const result = await h.run();
    expect(h.shown()).toBe('היום יום חמישי.');
    expect(h.events.join('')).not.toMatch(/tool_call|run_js|think/);
    expect(result.steps).toHaveLength(1);
  });

  it('reports calling, running and the finished steps', async () => {
    const h = harness([call('run_js', { code: '"list"' }), answer('אין פתקים.')]);
    await h.run();
    const phases = h.updates.map((u) => `${u.step}:${u.phase}`);
    expect(phases.filter((p, i) => p !== phases[i - 1])).toEqual([
      '1:thinking',
      '1:calling_tool',
      '1:running_tool',
      '2:thinking',
      '2:answering',
    ]);
    const running = h.updates.find((u) => u.phase === 'running_tool')!;
    expect(running).toMatchObject({ thought: 'צריך כלי', toolCall: { name: 'run_js', arguments: { code: '"list"' } }, steps: [] });
    const second = h.updates.find((u) => u.step === 2)!;
    expect(second.steps).toHaveLength(1);
    expect(second.steps[0]).toMatchObject({ toolCall: { name: 'run_js' }, toolResult: { tool: 'run_js', echo: { code: '"list"' } } });
    // Earlier updates are snapshots: they do not grow when a later step is added.
    expect(running.steps).toHaveLength(0);
  });

  it('chains several tools, up to the step limit', async () => {
    expect(MAX_AGENT_STEPS).toBe(4);
    const h = harness([
      call('run_js', { code: '"einstein"' }),
      call('run_js', { code: '1955-1879' }),
      call('run_js', { code: '"add note"' }),
      answer('איינשטיין חי 76 שנים, ושמרתי פתק.'),
    ]);
    const result = await h.run();
    expect(result).toMatchObject({ answer: 'איינשטיין חי 76 שנים, ושמרתי פתק.', totalTokens: 40, stopReason: 'answer' });
    expect(result.steps.map((s) => s.toolCall?.name)).toEqual(['run_js', 'run_js', 'run_js']);
    expect(h.executeTool).toHaveBeenCalledTimes(3);
    expect(h.seen[3]).toHaveLength(2 + 3 * 2);
    expect(h.seen[3]!.map((m) => m.role)).toEqual(['system', 'user', 'assistant', 'user', 'assistant', 'user', 'assistant', 'user']);
  });

  it('stops with a note when the last step still wants a tool, without running it', async () => {
    const h = harness([call('run_js', { code: '"t1"' }), call('run_js', { code: '"t2"' }), call('run_js', { code: '"t3"' }), call('run_js', { code: '"t4"' })]);
    const result = await h.run();
    expect(h.seen).toHaveLength(MAX_AGENT_STEPS);
    expect(h.executeTool).toHaveBeenCalledTimes(MAX_AGENT_STEPS - 1);
    expect(result).toMatchObject({ answer: STEP_LIMIT_NOTE, stopReason: 'step_limit', stopped: false, finalRaw: '' });
    expect(result.steps).toHaveLength(4);
    expect(result.steps[3]).toMatchObject({
      toolCall: { name: 'run_js' },
      toolResult: { error: 'STEP_LIMIT' },
      durationMs: 0,
    });
    expect(h.shown()).toBe(STEP_LIMIT_NOTE);
  });

  it('honours a custom step limit', async () => {
    const h = harness([call('run_js', { code: '"t1"' }), call('run_js', { code: '"t2"' })], { maxSteps: 2 });
    const result = await h.run();
    expect(result.stopReason).toBe('step_limit');
    expect(h.executeTool).toHaveBeenCalledTimes(1);
  });

  it('turns a tool that throws into an error result for the model', async () => {
    const h = harness([call('run_js', { code: '"fetch"' }), answer('לא הצלחתי לפתוח את הדף.')]);
    h.executeTool.mockRejectedValueOnce(new Error('kaboom'));
    const result = await h.run();
    expect(result.steps[0]!.toolResult).toEqual({ error: 'TOOL_FAILED', message: 'kaboom' });
    expect(h.seen[1]![3]!.content).toBe('<tool_response>{"error":"TOOL_FAILED"}</tool_response>');
    expect(result.answer).toBe('לא הצלחתי לפתוח את הדף.');
  });

  it('measures the time each tool took, and the whole turn', async () => {
    let clock = 0;
    const { generate } = scriptedModel([call('run_js', { code: 'new Date().toISOString()' }), answer('ok')]);
    const result = await runAgentTurn({
      history: [],
      userMessage: 'q',
      generate: async (messages, onToken) => {
        clock += 100;
        return generate(messages, onToken);
      },
      executeTool: async () => {
        clock += 40;
        return {};
      },
      now: () => clock,
    });
    expect(result.steps[0]!.durationMs).toBe(40);
    expect(result.generationMs).toBe(200);
    expect(result.totalDurationMs).toBe(240);
  });

  it('takes back answer text when a tool call follows it', async () => {
    const mixed = '<think>t</think>\nרגע, בודק. <tool_call>{"name":"run_js","arguments":{"code":"new Date()"}}</tool_call>';
    const h = harness([mixed, answer('השעה שתיים.')]);
    const result = await h.run();
    expect(h.events).toContain('reset');
    expect(h.events.indexOf('reset')).toBeGreaterThan(0);
    expect(h.shown()).toBe('השעה שתיים.');
    expect(result.answer).toBe('השעה שתיים.');
    expect(h.executeTool).toHaveBeenCalledTimes(1);
  });

  it('runs a call whose closing tag never came', async () => {
    const h = harness(['<think>t</think>\n<tool_call>{"name":"run_js","arguments":{"code":"1"}}', answer('ok')]);
    const result = await h.run();
    expect(h.executeTool).toHaveBeenCalledTimes(1);
    expect(result.answer).toBe('ok');
  });
});

describe('runAgentTurn: broken tool calls', () => {
  const broken = '<think>t</think>\n<tool_call>{"name": "calculator", "arguments": {oops}}</tool_call>';

  it('feeds the error back once and lets the model try again', async () => {
    const h = harness([broken, call('run_js', { code: '1+1' }), answer('2')]);
    const result = await h.run();
    expect(result).toMatchObject({ answer: '2', stopReason: 'answer' });
    expect(result.steps[0]).toEqual({
      thought: 't',
      toolCall: null,
      toolResult: { error: 'Invalid JSON in tool call' },
      durationMs: 0,
      raw: broken,
      toolResponse: '<tool_response>{"error":"Invalid JSON in tool call"}</tool_response>',
    });
    expect(h.seen[1]!.slice(-2)).toEqual([
      { role: 'assistant', content: broken },
      { role: 'user', content: result.steps[0]!.toolResponse },
    ]);
    expect(h.executeTool).toHaveBeenCalledTimes(1);
  });

  it('stops cleanly on a second broken call', async () => {
    const unknown = call('web_search', { q: 'x' });
    const h = harness([broken, unknown]);
    const result = await h.run();
    expect(h.seen).toHaveLength(2);
    expect(h.executeTool).not.toHaveBeenCalled();
    expect(result).toMatchObject({ answer: TOOL_CALL_ERROR_NOTE, stopReason: 'tool_call_error', stopped: false });
    expect(result.steps.map((s) => s.toolResult)).toEqual([
      { error: 'Invalid JSON in tool call' },
      { error: 'Unknown tool "web_search"' },
    ]);
    expect(h.shown()).toBe(TOOL_CALL_ERROR_NOTE);
  });

  it('stops cleanly when the broken call comes in the last step', async () => {
    const h = harness([call('run_js', { code: '"t1"' }), broken], { maxSteps: 2 });
    expect(await h.run()).toMatchObject({ answer: TOOL_CALL_ERROR_NOTE, stopReason: 'tool_call_error' });
    expect(h.seen).toHaveLength(2);
  });

  it('replaces the answer with TOOL_CALL_ERROR_NOTE when it echoes the fed-back error', async () => {
    // After receiving "Invalid JSON in tool call" as a tool_response, the model repeats it in its answer.
    const echoAnswer = answer('התשובה היא Invalid JSON in tool call.');
    const h = harness([broken, echoAnswer]);
    const result = await h.run();
    expect(result).toMatchObject({ answer: TOOL_CALL_ERROR_NOTE, stopReason: 'tool_call_error' });
    expect(h.shown()).toBe(TOOL_CALL_ERROR_NOTE);
  });
});

describe('runAgentTurn: no answer', () => {
  it('returns a note when generation ends inside the thought', async () => {
    const h = harness(['<think>מחשבה ארוכה שנקטעה באמצ']);
    expect(await h.run()).toMatchObject({
      answer: NO_ANSWER_NOTE,
      stopReason: 'no_answer',
      finalThought: 'מחשבה ארוכה שנקטעה באמצ',
      finalRaw: '',
    });
    expect(h.shown()).toBe(NO_ANSWER_NOTE);
  });

  it('returns a note for an empty generation', async () => {
    const h = harness(['']);
    expect(await h.run()).toMatchObject({ answer: NO_ANSWER_NOTE, stopReason: 'no_answer' });
  });
});

describe('runAgentTurn: stopping', () => {
  it('keeps the partial answer when generation is interrupted', async () => {
    const controller = new AbortController();
    const generate: GenerateFn = async (_messages, onToken) => {
      onToken('<think>t</think>\nחצי תשו');
      controller.abort();
      onToken('בה שלא אמורה להופיע');
      return { text: '', numTokens: 5, stopped: true };
    };
    const executeTool = vi.fn<ExecuteToolFn>();
    const shown: string[] = [];
    const result = await runAgentTurn({
      history: [],
      userMessage: 'q',
      generate,
      executeTool,
      onAnswerToken: (text) => shown.push(text),
      signal: controller.signal,
    });
    expect(result).toMatchObject({ answer: 'חצי תשו', stopped: true, stopReason: 'aborted', totalTokens: 5 });
    expect(shown.join('')).toBe('חצי תשו');
  });

  it('treats a generation reported as stopped like an abort', async () => {
    const h = harness([call('run_js', { code: '"slow"' })]);
    const result = await runAgentTurn({
      history: [],
      userMessage: 'q',
      generate: async (_m, onToken) => {
        onToken(call('run_js', { code: '"slow"' }));
        return { text: '', numTokens: 3, stopped: true };
      },
      executeTool: h.executeTool,
    });
    // A tool call that was being written when Stop was pressed is not run.
    expect(result).toMatchObject({ answer: '', stopped: true, stopReason: 'aborted', steps: [] });
    expect(h.executeTool).not.toHaveBeenCalled();
  });

  it('does not generate again when aborted while a tool runs', async () => {
    const controller = new AbortController();
    const h = harness([call('run_js', { code: '"slow"' }), answer('never')], { signal: controller.signal });
    h.executeTool.mockImplementationOnce(async () => {
      controller.abort();
      return { error: 'ABORTED' };
    });
    const result = await h.run();
    expect(h.seen).toHaveLength(1);
    expect(result).toMatchObject({ answer: '', stopped: true, stopReason: 'aborted' });
    expect(result.steps).toHaveLength(1);
    expect(result.steps[0]!.toolResult).toEqual({ error: 'ABORTED' });
  });

  it('rejects when the model fails, so the caller can show the error', async () => {
    await expect(
      runAgentTurn({
        history: [],
        userMessage: 'q',
        generate: async () => {
          throw new Error('device lost');
        },
        executeTool: async () => ({}),
      }),
    ).rejects.toThrow('device lost');
  });
});

describe('runAgentTurn: isolation', () => {
  it('gives every generation its own copy of the messages', async () => {
    const { generate, seen } = scriptedModel([call('run_js', { code: 'new Date().toISOString()' }), answer('ok')]);
    await runAgentTurn({
      history: [],
      userMessage: 'q',
      generate: async (messages, onToken) => {
        const result = await generate(messages, onToken);
        messages.length = 0; // a caller that scribbles on what it was given
        return result;
      },
      executeTool: async () => ({ fine: true }),
    });
    expect(seen).toHaveLength(2);
  });
});
