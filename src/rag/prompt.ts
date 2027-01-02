/** The RAG prompt. Pure logic. No DOM or transformers imports. */
import { buildChatMessages, type ChatMessage } from '../chat';
import type { Passage, Retrieval } from './knowledge';

/**
 * The evaluated instruction (web-llm-rag/scripts/generate.py), with its "בקצרה" (briefly)
 * relaxed to "a complete but concise answer".
 */
export const RAG_INSTRUCTION =
  'ענה על שאלת התלמיד בעברית, בתשובה מלאה אך תמציתית, על סמך הקטעים הבאים. ' +
  'אם התשובה אינה נמצאת בקטעים, ציין זאת, ובכל זאת ענה לתלמיד כמיטב ידיעתך.';

/**
 * Used when retrieval confidence is low. The passages are left out: they are not about the
 * question, and in tests the 1B model mixed their form into its answer, or rambled.
 */
export const LOW_CONFIDENCE_INSTRUCTION =
  'ענה על שאלת התלמיד בעברית, בתשובה מלאה אך תמציתית. ' +
  'חומר הלימוד אינו מכסה את השאלה הזאת: ציין זאת, ובכל זאת ענה לתלמיד כמיטב ידיעתך.';

export function buildRagPrompt(
  question: string,
  { passages, lowConfidence }: { passages: readonly Passage[]; lowConfidence: boolean },
): string {
  const ask = `שאלה: ${question}`;
  if (lowConfidence || passages.length === 0) return `${LOW_CONFIDENCE_INSTRUCTION}\n\n${ask}`;
  const blocks = passages.map((p, i) => `קטע ${i + 1}: ${p.title}\n${p.text}`);
  return [RAG_INSTRUCTION, ...blocks, ask].join('\n\n');
}

/**
 * The messages for a RAG turn: those of a plain turn, except that the last user message
 * (the current question) is replaced by the RAG prompt. `history` itself is not changed,
 * so the passages are never stored and later turns do not carry them.
 */
export function buildRagMessages(
  systemPrompt: string,
  history: readonly ChatMessage[],
  retrieval: Pick<Retrieval, 'passages' | 'lowConfidence'>,
): ChatMessage[] {
  const current = history.map((m) => m.role).lastIndexOf('user');
  const messages = history.map((m, i) =>
    i === current ? { role: m.role, content: buildRagPrompt(m.content, retrieval) } : m,
  );
  return buildChatMessages(systemPrompt, messages);
}
