/** Pure chat-message logic. No DOM or transformers imports. */

export type Role = 'system' | 'user' | 'assistant';

export interface ChatMessage {
  role: Role;
  content: string;
}

/**
 * Empty on purpose: the Hebrew model was fine-tuned on plain user / assistant turns, so
 * by default no system message is sent. The user can still set one in Settings.
 */
export const DEFAULT_SYSTEM_PROMPT = '';

export interface BuildOptions {
  /** Max number of history messages (excluding the system prompt) to send. */
  maxMessages?: number;
  /** Rough budget for total history characters (excluding the system prompt). */
  maxChars?: number;
}

export const DEFAULT_MAX_MESSAGES = 24;
export const DEFAULT_MAX_CHARS = 12_000;

/**
 * Trims history to what we send to the model:
 * - drops system messages (the system prompt is managed separately) and blank messages
 * - keeps at most `maxMessages` most recent messages within `maxChars`
 *   (the most recent message is always kept, even if it alone exceeds the budget)
 * - never starts with an assistant message, so the chat template sees user-first turns
 */
export function trimHistory(history: readonly ChatMessage[], options: BuildOptions = {}): ChatMessage[] {
  const maxMessages = Math.max(1, options.maxMessages ?? DEFAULT_MAX_MESSAGES);
  const maxChars = options.maxChars ?? DEFAULT_MAX_CHARS;

  const usable = history.filter((m) => m.role !== 'system' && m.content.trim() !== '');

  const kept: ChatMessage[] = [];
  let chars = 0;
  for (let i = usable.length - 1; i >= 0 && kept.length < maxMessages; i--) {
    const message = usable[i]!;
    if (kept.length > 0 && chars + message.content.length > maxChars) break;
    chars += message.content.length;
    kept.unshift({ role: message.role, content: message.content });
  }

  while (kept.length > 0 && kept[0]!.role === 'assistant') kept.shift();
  return kept;
}

/**
 * Drops a user message that never got a reply (stopped or failed before any text): the
 * Gemma chat template rejects two user turns in a row, so every later turn would fail.
 */
function dropUnanswered(history: readonly ChatMessage[]): ChatMessage[] {
  const turns = history.filter((m) => m.role !== 'system' && m.content.trim() !== '');
  return turns.filter((m, i) => !(m.role === 'user' && turns[i + 1]?.role === 'user'));
}

/**
 * Builds the messages array passed to the text-generation pipeline: an optional
 * system message (omitted when the prompt is blank) followed by trimmed history.
 */
export function buildChatMessages(
  systemPrompt: string,
  history: readonly ChatMessage[],
  options: BuildOptions = {},
): ChatMessage[] {
  const messages: ChatMessage[] = [];
  const system = systemPrompt.trim();
  if (system !== '') messages.push({ role: 'system', content: system });
  messages.push(...trimHistory(dropUnanswered(history), options));
  return messages;
}

/**
 * Extracts the assistant text from a text-generation pipeline result.
 * Depending on the Transformers.js version and input, `generated_text` is either a
 * string or the full parsed message list (whose last entry is the new assistant turn).
 * Streaming is the source of truth for display; this is only a fallback.
 */
export function extractGeneratedText(output: unknown): string {
  const first: unknown = Array.isArray(output) ? output[0] : output;
  if (first == null || typeof first !== 'object') return typeof first === 'string' ? first : '';
  const generated = (first as { generated_text?: unknown }).generated_text;
  if (typeof generated === 'string') return generated;
  if (Array.isArray(generated)) {
    const last: unknown = generated[generated.length - 1];
    if (last && typeof last === 'object') {
      const { role, content } = last as { role?: unknown; content?: unknown };
      if (role === 'assistant' && typeof content === 'string') return content;
    }
  }
  return '';
}
