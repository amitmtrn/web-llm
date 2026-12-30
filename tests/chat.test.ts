import { describe, expect, it } from 'vitest';
import {
  buildChatMessages,
  DEFAULT_SYSTEM_PROMPT,
  extractGeneratedText,
  trimHistory,
  type ChatMessage,
} from '../src/chat';

const u = (content: string): ChatMessage => ({ role: 'user', content });
const a = (content: string): ChatMessage => ({ role: 'assistant', content });

describe('buildChatMessages', () => {
  it('sends no system message by default (the Hebrew model was trained on plain user turns)', () => {
    expect(DEFAULT_SYSTEM_PROMPT).toBe('');
    expect(buildChatMessages(DEFAULT_SYSTEM_PROMPT, [u('שלום')])).toEqual([{ role: 'user', content: 'שלום' }]);
  });

  it('prepends a system prompt the user set', () => {
    expect(buildChatMessages('ענה בקצרה.', [u('שלום')])).toEqual([
      { role: 'system', content: 'ענה בקצרה.' },
      { role: 'user', content: 'שלום' },
    ]);
  });

  it('trims the system prompt and omits it when blank', () => {
    expect(buildChatMessages('  Be brief. \n', [u('hi')])[0]).toEqual({ role: 'system', content: 'Be brief.' });
    expect(buildChatMessages('   ', [u('hi')])).toEqual([u('hi')]);
  });

  it('keeps the full alternating history in order', () => {
    const history = [u('1'), a('2'), u('3')];
    expect(buildChatMessages('sys', history).slice(1)).toEqual(history);
  });

  it('drops the empty assistant placeholder that is being generated', () => {
    expect(buildChatMessages('sys', [u('hi'), a('')]).map((m) => m.role)).toEqual(['system', 'user']);
  });

  it('ignores system messages inside the history', () => {
    const history: ChatMessage[] = [{ role: 'system', content: 'old' }, u('hi')];
    expect(buildChatMessages('new', history)).toEqual([{ role: 'system', content: 'new' }, u('hi')]);
  });

  it('does not mutate or alias the input', () => {
    const history = [u('hi')];
    const out = buildChatMessages('sys', history);
    expect(history).toEqual([u('hi')]);
    expect(out[1]).not.toBe(history[0]);
  });

  it('returns only the system message for an empty history', () => {
    expect(buildChatMessages('sys', [])).toEqual([{ role: 'system', content: 'sys' }]);
  });
});

describe('trimHistory', () => {
  it('keeps only the most recent maxMessages', () => {
    const history = [u('1'), a('2'), u('3'), a('4'), u('5')];
    expect(trimHistory(history, { maxMessages: 3 })).toEqual([u('3'), a('4'), u('5')]);
  });

  it('never starts with an assistant message', () => {
    const history = [u('1'), a('2'), u('3'), a('4'), u('5')];
    expect(trimHistory(history, { maxMessages: 4 })).toEqual([u('3'), a('4'), u('5')]);
  });

  it('respects the character budget', () => {
    const history = [u('a'.repeat(50)), a('b'.repeat(50)), u('c'.repeat(50))];
    expect(trimHistory(history, { maxChars: 100 })).toEqual([u('c'.repeat(50))]);
    expect(trimHistory(history, { maxChars: 150 })).toEqual(history);
  });

  it('always keeps the latest message even if it exceeds the budget', () => {
    const long = u('x'.repeat(500));
    expect(trimHistory([u('old'), a('reply'), long], { maxChars: 10 })).toEqual([long]);
  });

  it('drops blank messages', () => {
    expect(trimHistory([u('  '), a(''), u('hi')])).toEqual([u('hi')]);
  });

  it('treats maxMessages below 1 as 1', () => {
    expect(trimHistory([u('1'), a('2'), u('3')], { maxMessages: 0 })).toEqual([u('3')]);
  });
});

describe('extractGeneratedText', () => {
  it('reads a plain string result', () => {
    expect(extractGeneratedText([{ generated_text: 'hello' }])).toBe('hello');
  });

  it('reads the last assistant message of a parsed chat result (v4)', () => {
    const output = [{ generated_text: [u('hi'), a('hello there')] }];
    expect(extractGeneratedText(output)).toBe('hello there');
  });

  it('accepts a non-array result', () => {
    expect(extractGeneratedText({ generated_text: [u('hi'), a('yo')] })).toBe('yo');
  });

  it('returns an empty string when there is no assistant text', () => {
    expect(extractGeneratedText([{ generated_text: [u('hi')] }])).toBe('');
    expect(extractGeneratedText([])).toBe('');
    expect(extractGeneratedText(null)).toBe('');
    expect(extractGeneratedText([{ generated_text: 42 }])).toBe('');
  });
});
