import { describe, expect, it } from 'vitest';
import type { ChatMessage } from '../src/chat';
import { buildRagMessages, buildRagPrompt, LOW_CONFIDENCE_INSTRUCTION, RAG_INSTRUCTION } from '../src/rag/prompt';
import type { StoredMessage } from '../src/state';

const passages = [
  { id: 'a', title: 'כותרת א', text: 'טקסט א' },
  { id: 'b', title: 'כותרת ב', text: 'טקסט ב' },
];
const good = { passages, lowConfidence: false };
const low = { passages, lowConfidence: true };

describe('buildRagPrompt', () => {
  it('has the evaluated layout: instruction, numbered passages, question', () => {
    expect(buildRagPrompt('מהי כנסת?', good)).toBe(
      'ענה על שאלת התלמיד בעברית, בתשובה מלאה אך תמציתית, על סמך הקטעים הבאים. ' +
        'אם התשובה אינה נמצאת בקטעים, ציין זאת, ובכל זאת ענה לתלמיד כמיטב ידיעתך.\n\n' +
        'קטע 1: כותרת א\nטקסט א\n\nקטע 2: כותרת ב\nטקסט ב\n\nשאלה: מהי כנסת?',
    );
  });

  it('with low confidence says the notes do not cover the question, and leaves the passages out', () => {
    const prompt = buildRagPrompt('מהי בירת צרפת?', low);
    expect(prompt).toBe(`${LOW_CONFIDENCE_INSTRUCTION}\n\nשאלה: מהי בירת צרפת?`);
    expect(prompt).toContain('חומר הלימוד אינו מכסה את השאלה הזאת');
    expect(prompt).not.toContain('טקסט א');
    expect(buildRagPrompt('מהי כנסת?', good)).not.toContain('אינו מכסה');
  });
});

describe('buildRagMessages', () => {
  const history: StoredMessage[] = [
    { role: 'user', content: 'שאלה ראשונה' },
    { role: 'assistant', content: 'תשובה ראשונה', rag: { ...good, topCosine: 0.9 } },
    { role: 'user', content: 'שאלה שנייה' },
  ];

  it('replaces only the current user turn; earlier turns carry no passages', () => {
    const before = structuredClone(history);
    const messages = buildRagMessages('', history, { passages: [passages[1]!], lowConfidence: false });
    expect(messages).toEqual([
      { role: 'user', content: 'שאלה ראשונה' },
      { role: 'assistant', content: 'תשובה ראשונה' },
      { role: 'user', content: buildRagPrompt('שאלה שנייה', { passages: [passages[1]!], lowConfidence: false }) },
    ]);
    expect(JSON.stringify(messages)).not.toContain('טקסט א');
    expect(history).toEqual(before);
  });

  it('keeps a system prompt as its own message, with the RAG text in the user turn', () => {
    const messages = buildRagMessages('היה נחמד', history, good);
    expect(messages[0]).toEqual({ role: 'system', content: 'היה נחמד' });
    expect(messages[messages.length - 1]!.content).toContain(RAG_INSTRUCTION);
  });

  it('leaves out a question that got no reply: the chat template needs alternating roles', () => {
    const stopped: ChatMessage[] = [
      { role: 'user', content: 'נעצרה' },
      { role: 'user', content: 'שוב' },
    ];
    expect(buildRagMessages('', stopped, good)).toEqual([{ role: 'user', content: buildRagPrompt('שוב', good) }]);
  });
});
