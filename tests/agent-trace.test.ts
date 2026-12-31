import { describe, expect, it } from 'vitest';
import { formatToolResponse } from '../src/agent/format';
import type { AgentStep, AgentTurnResult } from '../src/agent/loop';
import {
  buildAgentHistory,
  EMPTY_TRACE,
  formatToolResult,
  isErrorResult,
  settleTrace,
  toolsUsed,
  traceFromResult,
  traceFromUpdate,
  traceHasContent,
  traceSummary,
  type AgentTrace,
  type TracedMessage,
} from '../src/agent/trace';

function step(name: 'wikipedia_search' | 'calculator' | 'notes' | null, result: unknown = { ok: true }): AgentStep {
  const toolCall = name === null ? null : { name, arguments: { q: 1 } };
  return {
    thought: `thought about ${name}`,
    toolCall,
    toolResult: result,
    durationMs: 5,
    raw: `<think>thought about ${name}</think>\n<tool_call>{"name":"${name}","arguments":{"q":1}}</tool_call>`,
    toolResponse: formatToolResponse(name ?? 'error', result),
  };
}

const trace = (overrides: Partial<AgentTrace> = {}): AgentTrace => ({ ...EMPTY_TRACE, ...overrides });

describe('traceSummary', () => {
  it('is just "thinking" without tools', () => {
    expect(traceSummary(trace({ finalThought: 'x' }))).toBe('חשיבה');
  });

  it('counts the tool calls and names the tools', () => {
    expect(traceSummary(trace({ steps: [step('wikipedia_search')] }))).toBe('חשיבה · 1 כלי (wikipedia_search)');
    expect(traceSummary(trace({ steps: [step('wikipedia_search'), step('calculator')] }))).toBe(
      'חשיבה · 2 כלים (wikipedia_search, calculator)',
    );
  });

  it('names a tool once however often it was called, and ignores broken calls', () => {
    const steps = [step('calculator'), step(null, { error: 'Invalid JSON in tool call' }), step('calculator')];
    expect(traceSummary(trace({ steps }))).toBe('חשיבה · 2 כלים (calculator)');
    expect(toolsUsed(trace({ steps }))).toEqual(['calculator']);
    expect(traceSummary(trace({ steps: [step(null)] }))).toBe('חשיבה');
  });

  it('says what is happening while the reply is being made', () => {
    expect(traceSummary(trace({ live: { phase: 'thinking', thought: '', toolCall: null } }))).toBe('חושב…');
    expect(traceSummary(trace({ live: { phase: 'calling_tool', thought: 't', toolCall: null } }))).toBe('בוחר כלי…');
    expect(
      traceSummary(trace({ live: { phase: 'running_tool', thought: 't', toolCall: { name: 'fetch_url', arguments: {} } } })),
    ).toBe('מפעיל את fetch_url…');
    expect(
      traceSummary(trace({ steps: [step('notes')], live: { phase: 'thinking', thought: '', toolCall: null } })),
    ).toBe('חושב… · 1 כלי (notes)');
    // Once the answer streams, the summary is already the final one.
    expect(
      traceSummary(trace({ steps: [step('notes')], live: { phase: 'answering', thought: 't', toolCall: null } })),
    ).toBe('חשיבה · 1 כלי (notes)');
  });
});

describe('trace construction', () => {
  it('from a live update', () => {
    const steps = [step('calculator')];
    expect(traceFromUpdate({ step: 2, phase: 'thinking', thought: 'hm', toolCall: null, steps })).toEqual({
      steps,
      live: { phase: 'thinking', thought: 'hm', toolCall: null },
      finalThought: '',
      finalRaw: '',
    });
  });

  it('from a finished turn', () => {
    const result: AgentTurnResult = {
      answer: 'a',
      steps: [step('calculator')],
      totalTokens: 1,
      totalDurationMs: 1,
      generationMs: 1,
      stopped: false,
      stopReason: 'answer',
      finalThought: 'ft',
      finalRaw: '<think>ft</think>\na',
    };
    expect(traceFromResult(result)).toEqual({ steps: result.steps, live: null, finalThought: 'ft', finalRaw: '<think>ft</think>\na' });
  });

  it('settling keeps the thought that was in progress', () => {
    const live = trace({ live: { phase: 'thinking', thought: 'half a thought', toolCall: null } });
    expect(settleTrace(live)).toEqual({ steps: [], live: null, finalThought: 'half a thought', finalRaw: '' });
    const done = trace({ finalThought: 'x' });
    expect(settleTrace(done)).toBe(done);
  });

  it('knows whether there is anything to show', () => {
    expect(traceHasContent(EMPTY_TRACE)).toBe(false);
    expect(traceHasContent(trace({ live: { phase: 'thinking', thought: '', toolCall: null } }))).toBe(false);
    expect(traceHasContent(trace({ live: { phase: 'thinking', thought: 'x', toolCall: null } }))).toBe(true);
    expect(traceHasContent(trace({ finalThought: 'x' }))).toBe(true);
    expect(traceHasContent(trace({ steps: [step('notes')] }))).toBe(true);
  });
});

describe('tool results in the trace', () => {
  it('are indented JSON, cut when long', () => {
    expect(formatToolResult({ a: 1 })).toBe('{\n  "a": 1\n}');
    const long = formatToolResult({ text: 'x'.repeat(2000) }, 100);
    expect(long).toHaveLength(101);
    expect(long.endsWith('…')).toBe(true);
    expect(formatToolResult(undefined)).toBe('undefined');
    const circular: Record<string, unknown> = {};
    circular.self = circular;
    expect(() => formatToolResult(circular)).not.toThrow();
  });

  it('are errors when they have an "error" string', () => {
    expect(isErrorResult({ error: 'CORS_BLOCKED' })).toBe(true);
    expect(isErrorResult({ result: 4 })).toBe(false);
    expect(isErrorResult(null)).toBe(false);
    expect(isErrorResult('error')).toBe(false);
  });
});

describe('buildAgentHistory', () => {
  const u = (content: string): TracedMessage => ({ role: 'user', content });

  it('passes plain messages through, without the trace field', () => {
    const messages: TracedMessage[] = [u('היי'), { role: 'assistant', content: 'שלום' }];
    expect(buildAgentHistory(messages)).toEqual([
      { role: 'user', content: 'היי' },
      { role: 'assistant', content: 'שלום' },
    ]);
  });

  it('replays an agent reply as tool rounds and the final message with its thought', () => {
    const s = step('calculator', { result: 4 });
    const messages: TracedMessage[] = [
      u('כמה זה 2+2?'),
      { role: 'assistant', content: '4', agent: trace({ steps: [s], finalThought: 'יש', finalRaw: '<think>יש</think>\n4' }) },
    ];
    expect(buildAgentHistory(messages)).toEqual([
      { role: 'user', content: 'כמה זה 2+2?' },
      { role: 'assistant', content: s.raw },
      { role: 'user', content: s.toolResponse },
      { role: 'assistant', content: '<think>יש</think>\n4' },
    ]);
  });

  it('uses the shown text when the turn ended in a note', () => {
    const messages: TracedMessage[] = [u('q'), { role: 'assistant', content: 'הערה', agent: trace({ steps: [step('notes')] }) }];
    expect(buildAgentHistory(messages).map((m) => m.content)).toEqual(['q', step('notes').raw, step('notes').toolResponse, 'הערה']);
  });

  it('leaves out a reply that has no final text, with its tool rounds', () => {
    const messages: TracedMessage[] = [u('q1'), { role: 'assistant', content: '', agent: trace({ steps: [step('notes')] }) }, u('q2')];
    expect(buildAgentHistory(messages)).toEqual([
      { role: 'user', content: 'q1' },
      { role: 'user', content: 'q2' },
    ]);
  });

  it('always alternates roles after an agent reply', () => {
    const messages: TracedMessage[] = [
      u('q'),
      {
        role: 'assistant',
        content: 'a',
        agent: trace({ steps: [step('wikipedia_search'), step('calculator')], finalRaw: '<think>t</think>\na' }),
      },
    ];
    expect(buildAgentHistory(messages).map((m) => m.role)).toEqual(['user', 'assistant', 'user', 'assistant', 'user', 'assistant']);
  });

  it('never starts in the middle of a tool round after trimming', () => {
    const s = step('calculator');
    const messages: TracedMessage[] = [
      u('ישן'),
      { role: 'assistant', content: 'a1', agent: trace({ steps: [s], finalRaw: 'a1' }) },
      u('חדש'),
      { role: 'assistant', content: 'a2' },
    ];
    // 4 messages kept: [tool_response, a1, חדש, a2] -> the orphaned response and reply go.
    expect(buildAgentHistory(messages, { maxMessages: 4 })).toEqual([
      { role: 'user', content: 'חדש' },
      { role: 'assistant', content: 'a2' },
    ]);
    // 5 kept: [call, response, a1, חדש, a2] -> the same.
    expect(buildAgentHistory(messages, { maxMessages: 5 })[0]).toEqual({ role: 'user', content: 'חדש' });
    expect(buildAgentHistory(messages, { maxMessages: 6 })[0]).toEqual({ role: 'user', content: 'ישן' });
  });

  it('does not mutate its input', () => {
    const messages: TracedMessage[] = [u('q'), { role: 'assistant', content: 'a', agent: trace({ steps: [step('notes')], finalRaw: 'a' }) }];
    const copy = structuredClone(messages);
    buildAgentHistory(messages);
    expect(messages).toEqual(copy);
  });
});
