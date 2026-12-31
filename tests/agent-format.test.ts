import { describe, expect, it } from 'vitest';
import {
  AGENT_SYSTEM_PROMPT,
  formatToolResponse,
  isToolName,
  isToolResponse,
  parseAgentOutput,
  TOOL_NAMES,
  visibleAnswer,
} from '../src/agent/format';

describe('AGENT_SYSTEM_PROMPT', () => {
  it('is the training prompt, character for character', () => {
    expect(AGENT_SYSTEM_PROMPT).toBe(
      'You are a helpful assistant with one tool: run_js.\n' +
        'Always think briefly inside <think>...</think> before answering or calling the tool.\n' +
        'To run JavaScript in a sandboxed worker, output:\n' +
        '<tool_call>{"name": "run_js", "arguments": {"code": "..."}}</tool_call>\n' +
        'Use run_js for exact math, date/time calculations, string/array/data processing, unit conversions, and logic checks. Return a value or use console.log(). The sandbox has no DOM or network.\n' +
        'For general knowledge, explanations, writing, or conversation that do not need computation, answer directly without calling run_js.',
    );
  });

  it('mentions run_js and has no stray whitespace', () => {
    expect(AGENT_SYSTEM_PROMPT).toContain('run_js');
    expect(AGENT_SYSTEM_PROMPT).toBe(AGENT_SYSTEM_PROMPT.trim());
    expect(AGENT_SYSTEM_PROMPT.split('\n')).toHaveLength(6);
    expect(AGENT_SYSTEM_PROMPT).not.toMatch(/[ \t]\n|\r/);
  });
});

describe('isToolName', () => {
  it('accepts only run_js', () => {
    expect(TOOL_NAMES).toEqual(['run_js']);
    expect(isToolName('run_js')).toBe(true);
    expect(isToolName('calculator')).toBe(false);
    expect(isToolName('eval')).toBe(false);
    expect(isToolName('toString')).toBe(false);
    expect(isToolName(undefined)).toBe(false);
  });
});

describe('parseAgentOutput: complete outputs', () => {
  it('a thought and an answer', () => {
    expect(parseAgentOutput('<think>שאלה פשוטה.</think>\nשלום! מה שלומך?')).toEqual({
      thought: 'שאלה פשוטה.',
      toolCall: null,
      toolCallError: null,
      answer: 'שלום! מה שלומך?',
      isThinking: false,
      isCallingTool: false,
    });
  });

  it('a thought and a tool call', () => {
    const raw = '<think>צריך לחשב.</think>\n<tool_call>{"name": "run_js", "arguments": {"code": "2+2"}}</tool_call>';
    expect(parseAgentOutput(raw)).toEqual({
      thought: 'צריך לחשב.',
      toolCall: { name: 'run_js', arguments: { code: '2+2' } },
      toolCallError: null,
      answer: '',
      isThinking: false,
      isCallingTool: false,
    });
  });

  it('falls back to the whole text when there are no tags', () => {
    expect(parseAgentOutput('  just an answer \n')).toMatchObject({ thought: '', answer: 'just an answer', toolCall: null });
    expect(parseAgentOutput('')).toMatchObject({ thought: '', answer: '', isThinking: false, isCallingTool: false });
  });

  it('keeps a multi-line answer and trims around it', () => {
    expect(parseAgentOutput('<think> a\nb </think>\n\nline 1\nline 2\n').answer).toBe('line 1\nline 2');
    expect(parseAgentOutput('<think> a\nb </think>x').thought).toBe('a\nb');
  });

  it('accepts a tool call without a thought or without arguments', () => {
    expect(parseAgentOutput('<tool_call>\n {"name":"run_js","arguments":{"code":"1+1"}} \n</tool_call>').toolCall).toEqual({
      name: 'run_js',
      arguments: { code: '1+1' },
    });
  });

  it('shows no answer text when a tool is called, even with words around the call', () => {
    const parsed = parseAgentOutput('<think>t</think>\nבודק. <tool_call>{"name":"run_js","arguments":{"code":"1"}}</tool_call> רגע');
    expect(parsed.answer).toBe('');
    expect(parsed.toolCall?.name).toBe('run_js');
  });

  it('reads a thought whose closing tag is missing before a tool call', () => {
    const parsed = parseAgentOutput('<think>צריך\n<tool_call>{"name":"run_js","arguments":{"code":"Date.now()"}}</tool_call>');
    expect(parsed).toMatchObject({ thought: 'צריך', isThinking: false, answer: '' });
    expect(parsed.toolCall).toEqual({ name: 'run_js', arguments: { code: 'Date.now()' } });
  });

  it('reads a thought whose opening tag is missing', () => {
    expect(parseAgentOutput('חושב</think>\nתשובה')).toMatchObject({ thought: 'חושב', answer: 'תשובה' });
  });

  it('ignores text before <think>', () => {
    expect(parseAgentOutput('הנה: <think>t</think> a')).toMatchObject({ thought: 't', answer: 'a' });
  });
});

describe('parseAgentOutput: tool call errors', () => {
  const call = (body: string): string => `<think>t</think>\n<tool_call>${body}</tool_call>`;

  it('invalid JSON', () => {
    const parsed = parseAgentOutput(call('{"name": "run_js", "arguments": {code: "1"}}'));
    expect(parsed).toMatchObject({ toolCall: null, toolCallError: 'Invalid JSON in tool call', answer: '', thought: 't' });
    expect(parseAgentOutput(call('')).toolCallError).toBe('Invalid JSON in tool call');
  });

  it('an unknown tool name', () => {
    expect(parseAgentOutput(call('{"name": "calculator", "arguments": {}}'))).toMatchObject({
      toolCall: null,
      toolCallError: 'Unknown tool "calculator"',
    });
    expect(parseAgentOutput(call('{"name": "constructor", "arguments": {}}')).toolCallError).toBe('Unknown tool "constructor"');
  });

  it('a wrong shape', () => {
    expect(parseAgentOutput(call('["run_js"]')).toolCallError).toMatch(/JSON object/);
    expect(parseAgentOutput(call('"run_js"')).toolCallError).toMatch(/JSON object/);
    expect(parseAgentOutput(call('{"arguments": {}}')).toolCallError).toBe('Tool call has no "name"');
    expect(parseAgentOutput(call('{"name": "run_js", "arguments": "code"}')).toolCallError).toMatch(/"arguments"/);
    expect(parseAgentOutput(call('{"name": "run_js", "arguments": [1]}')).toolCallError).toMatch(/"arguments"/);
    expect(parseAgentOutput(call('{"name": "run_js", "arguments": null}')).toolCallError).toMatch(/"arguments"/);
  });
});

describe('parseAgentOutput: streaming', () => {
  it('is thinking inside an unclosed <think>', () => {
    expect(parseAgentOutput('<think>אני חוש')).toEqual({
      thought: 'אני חוש',
      toolCall: null,
      toolCallError: null,
      answer: '',
      isThinking: true,
      isCallingTool: false,
    });
    expect(parseAgentOutput('<think>')).toMatchObject({ thought: '', isThinking: true });
  });

  it('does not show a half-written closing tag as thought', () => {
    expect(parseAgentOutput('<think>abc</thi').thought).toBe('abc');
    expect(parseAgentOutput('<think>abc<').thought).toBe('abc');
    expect(parseAgentOutput('<think>abc<tool_c').thought).toBe('abc');
    expect(parseAgentOutput('<think>a < b').thought).toBe('a < b');
  });

  it('is calling a tool inside an unclosed <tool_call>, with no tool call or error yet', () => {
    for (const raw of [
      '<think>t</think>\n<tool_call>',
      '<think>t</think>\n<tool_call>{"name": "run_j',
      '<think>t</think>\n<tool_call>{"name":"run_js","arguments":{"code":"1"}}',
      '<think>t</think>\n<tool_call>{"name":"run_js","arguments":{"code":"1"}}</tool_',
    ]) {
      expect(parseAgentOutput(raw)).toMatchObject({
        thought: 't',
        isThinking: false,
        isCallingTool: true,
        toolCall: null,
        toolCallError: null,
        answer: '',
      });
    }
  });

  it('walks through every prefix of a tool-call output without throwing', () => {
    const raw = '<think>לחשב</think>\n<tool_call>{"name": "run_js", "arguments": {"code": "3*4"}}</tool_call>';
    for (let i = 0; i <= raw.length; i++) {
      const parsed = parseAgentOutput(raw.slice(0, i));
      expect(parsed.toolCallError).toBeNull();
      expect(parsed.toolCall === null).toBe(i < raw.length);
    }
  });

  it('final: an unclosed thought is no longer "thinking" and gives no answer', () => {
    expect(parseAgentOutput('<think>נקטע באמצ', { final: true })).toMatchObject({
      thought: 'נקטע באמצ',
      isThinking: false,
      answer: '',
    });
  });

  it('final: an unclosed tool call is used when its JSON is whole, and is an error otherwise', () => {
    const whole = '<think>t</think>\n<tool_call>{"name":"run_js","arguments":{"code":"1"}}';
    expect(parseAgentOutput(whole, { final: true })).toMatchObject({
      toolCall: { name: 'run_js', arguments: { code: '1' } },
      isCallingTool: false,
      toolCallError: null,
    });
    expect(parseAgentOutput(`${whole}</tool_c`, { final: true }).toolCall?.name).toBe('run_js');
    expect(parseAgentOutput('<think>t</think>\n<tool_call>{"name":"run_j', { final: true })).toMatchObject({
      toolCall: null,
      isCallingTool: false,
      toolCallError: 'Invalid JSON in tool call',
    });
  });
});

describe('visibleAnswer', () => {
  it('is empty while thinking or calling a tool', () => {
    expect(visibleAnswer('')).toBe('');
    expect(visibleAnswer('<think>hmm')).toBe('');
    expect(visibleAnswer('<think>hmm</think>\n')).toBe('');
    expect(visibleAnswer('<think>t</think>\n<tool_call>{"na')).toBe('');
    expect(visibleAnswer('<think>t</think>\n<tool_call>{"name":"run_js","arguments":{"code":"1"}}</tool_call>')).toBe('');
    expect(visibleAnswer('<think>t</think>\n<tool_call>oops</tool_call>')).toBe('');
  });

  it('shows the answer as it grows', () => {
    expect(visibleAnswer('<think>t</think>\nשלום')).toBe('שלום');
    expect(visibleAnswer('<think>t</think>\nשלום \n')).toBe('שלום');
    expect(visibleAnswer('no tags at all')).toBe('no tags at all');
  });

  it('holds back what may be the start of a tag', () => {
    expect(visibleAnswer('<think>t</think>\n<')).toBe('');
    expect(visibleAnswer('<think>t</think>\n<tool_ca')).toBe('');
    expect(visibleAnswer('<thi')).toBe('');
    expect(visibleAnswer('<think>t</think>\n2 <')).toBe('2');
    expect(visibleAnswer('<think>t</think>\n2 < 3')).toBe('2 < 3');
  });

  it('each value is a prefix of the next while a plain answer streams', () => {
    const raw = '<think>קל</think>\nהתשובה היא 4, כי 2 < 3 וגם 2 + 2 = 4.\n';
    let previous = '';
    for (let i = 0; i <= raw.length; i++) {
      const visible = visibleAnswer(raw.slice(0, i));
      expect(visible.startsWith(previous)).toBe(true);
      previous = visible;
    }
    expect(previous).toBe('התשובה היא 4, כי 2 < 3 וגם 2 + 2 = 4.');
  });

  it('goes back to empty when a tool call follows answer text', () => {
    expect(visibleAnswer('<think>t</think>\nבודק')).toBe('בודק');
    expect(visibleAnswer('<think>t</think>\nבודק <tool_call>{')).toBe('');
  });
});

describe('formatToolResponse', () => {
  it('formats error-only as {"error":"..."}', () => {
    expect(formatToolResponse({ error: 'boom' })).toBe('<tool_response>{"error":"boom"}</tool_response>');
  });

  it('formats result only', () => {
    expect(formatToolResponse({ result: 42 })).toBe('<tool_response>{"result":42}</tool_response>');
    expect(formatToolResponse({ result: 'hello' })).toBe('<tool_response>{"result":"hello"}</tool_response>');
  });

  it('formats result + logs', () => {
    expect(formatToolResponse({ result: 42, logs: ['42'] })).toBe('<tool_response>{"result":42,"logs":["42"]}</tool_response>');
  });

  it('formats logs only', () => {
    expect(formatToolResponse({ logs: ['hello', 'world'] })).toBe('<tool_response>{"logs":["hello","world"]}</tool_response>');
  });

  it('formats neither as {"result":null}', () => {
    expect(formatToolResponse({})).toBe('<tool_response>{"result":null}</tool_response>');
    expect(formatToolResponse(null)).toBe('<tool_response>{"result":null}</tool_response>');
    expect(formatToolResponse(undefined)).toBe('<tool_response>{"result":null}</tool_response>');
  });

  it('is recognized as a tool response', () => {
    expect(isToolResponse(formatToolResponse({ result: 42 }))).toBe(true);
    expect(isToolResponse(formatToolResponse({ error: 'x' }))).toBe(true);
    expect(isToolResponse('שלום')).toBe(false);
  });
});
