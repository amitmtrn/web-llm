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
      'אתה עוזר בדפדפן. ענה בשפת המשתמש. כלים:\n' +
        'wikipedia_search {"query": string, "lang": "he" | "en"}\n' +
        'calculator {"expression": string}\n' +
        'get_datetime {}\n' +
        'fetch_url {"url": string}\n' +
        'notes {"action": "add" | "list" | "search" | "delete", "text"?: string, "query"?: string, "id"?: string}\n' +
        'פתח כל תשובה במחשבה קצרה: <think>...</think> ושורה חדשה.\n' +
        'לכלי כתוב רק <tool_call>{"name": "...", "arguments": {...}}</tool_call>, אחרת את התשובה.',
    );
  });

  it('names every tool, and has no stray whitespace', () => {
    for (const name of TOOL_NAMES) expect(AGENT_SYSTEM_PROMPT).toContain(`\n${name} {`);
    expect(AGENT_SYSTEM_PROMPT).toBe(AGENT_SYSTEM_PROMPT.trim());
    expect(AGENT_SYSTEM_PROMPT.split('\n')).toHaveLength(8);
    expect(AGENT_SYSTEM_PROMPT).not.toMatch(/[ \t]\n|\r/);
  });
});

describe('isToolName', () => {
  it('accepts the five tools only', () => {
    expect(TOOL_NAMES).toEqual(['wikipedia_search', 'calculator', 'get_datetime', 'fetch_url', 'notes']);
    expect(isToolName('calculator')).toBe(true);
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
    const raw = '<think>צריך לחשב.</think>\n<tool_call>{"name": "calculator", "arguments": {"expression": "2+2"}}</tool_call>';
    expect(parseAgentOutput(raw)).toEqual({
      thought: 'צריך לחשב.',
      toolCall: { name: 'calculator', arguments: { expression: '2+2' } },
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

  it('accepts a tool call without a thought, with whitespace or without arguments', () => {
    expect(parseAgentOutput('<tool_call>\n {"name":"get_datetime","arguments":{}} \n</tool_call>').toolCall).toEqual({
      name: 'get_datetime',
      arguments: {},
    });
    expect(parseAgentOutput('<tool_call>{"name":"get_datetime"}</tool_call>').toolCall).toEqual({
      name: 'get_datetime',
      arguments: {},
    });
  });

  it('shows no answer text when a tool is called, even with words around the call', () => {
    const parsed = parseAgentOutput('<think>t</think>\nבודק. <tool_call>{"name":"notes","arguments":{"action":"list"}}</tool_call> רגע');
    expect(parsed.answer).toBe('');
    expect(parsed.toolCall?.name).toBe('notes');
  });

  it('reads a thought whose closing tag is missing before a tool call', () => {
    const parsed = parseAgentOutput('<think>צריך תאריך\n<tool_call>{"name":"get_datetime","arguments":{}}</tool_call>');
    expect(parsed).toMatchObject({ thought: 'צריך תאריך', isThinking: false, answer: '' });
    expect(parsed.toolCall).toEqual({ name: 'get_datetime', arguments: {} });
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
    const parsed = parseAgentOutput(call('{"name": "calculator", "arguments": {expression: 2}}'));
    expect(parsed).toMatchObject({ toolCall: null, toolCallError: 'Invalid JSON in tool call', answer: '', thought: 't' });
    expect(parseAgentOutput(call('')).toolCallError).toBe('Invalid JSON in tool call');
  });

  it('an unknown tool name', () => {
    expect(parseAgentOutput(call('{"name": "web_search", "arguments": {}}'))).toMatchObject({
      toolCall: null,
      toolCallError: 'Unknown tool "web_search"',
    });
    // Names that exist on every object are not tools.
    expect(parseAgentOutput(call('{"name": "constructor", "arguments": {}}')).toolCallError).toBe('Unknown tool "constructor"');
  });

  it('a wrong shape', () => {
    expect(parseAgentOutput(call('["calculator"]')).toolCallError).toMatch(/JSON object/);
    expect(parseAgentOutput(call('"calculator"')).toolCallError).toMatch(/JSON object/);
    expect(parseAgentOutput(call('{"arguments": {}}')).toolCallError).toBe('Tool call has no "name"');
    expect(parseAgentOutput(call('{"name": "calculator", "arguments": "2+2"}')).toolCallError).toMatch(/"arguments"/);
    expect(parseAgentOutput(call('{"name": "calculator", "arguments": [1]}')).toolCallError).toMatch(/"arguments"/);
    expect(parseAgentOutput(call('{"name": "calculator", "arguments": null}')).toolCallError).toMatch(/"arguments"/);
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
      '<think>t</think>\n<tool_call>{"name": "calc',
      '<think>t</think>\n<tool_call>{"name":"calculator","arguments":{"expression":"1"}}',
      '<think>t</think>\n<tool_call>{"name":"calculator","arguments":{"expression":"1"}}</tool_',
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
    const raw = '<think>לחשב</think>\n<tool_call>{"name": "calculator", "arguments": {"expression": "3*4"}}</tool_call>';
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
    const whole = '<think>t</think>\n<tool_call>{"name":"calculator","arguments":{"expression":"1"}}';
    expect(parseAgentOutput(whole, { final: true })).toMatchObject({
      toolCall: { name: 'calculator', arguments: { expression: '1' } },
      isCallingTool: false,
      toolCallError: null,
    });
    expect(parseAgentOutput(`${whole}</tool_c`, { final: true }).toolCall?.name).toBe('calculator');
    expect(parseAgentOutput('<think>t</think>\n<tool_call>{"name":"calc', { final: true })).toMatchObject({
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
    expect(visibleAnswer('<think>t</think>\n<tool_call>{"name":"get_datetime","arguments":{}}</tool_call>')).toBe('');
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
  it('wraps the JSON result in a named tag on its own lines', () => {
    expect(formatToolResponse('calculator', { expression: '2+2', result: 4 })).toBe(
      '<tool_response name="calculator">\n{"expression":"2+2","result":4}\n</tool_response>',
    );
  });

  it('keeps Hebrew readable and serializes errors', () => {
    expect(formatToolResponse('wikipedia_search', { title: 'ירושלים' })).toContain('{"title":"ירושלים"}');
    expect(formatToolResponse('notes', { error: 'Note not found', id: 'n9' })).toBe(
      '<tool_response name="notes">\n{"error":"Note not found","id":"n9"}\n</tool_response>',
    );
  });

  it('is recognized as a tool response', () => {
    expect(isToolResponse(formatToolResponse('notes', {}))).toBe(true);
    expect(isToolResponse('שלום')).toBe(false);
  });
});
