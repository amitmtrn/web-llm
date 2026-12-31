/**
 * The agent's text format: the system prompt the model was fine-tuned with, and the
 * parser / formatter for what it writes and reads. Pure logic. No DOM or transformers imports.
 */

/** Verbatim the system prompt of the model's SFT training data. Do not reword or reflow it. */
export const AGENT_SYSTEM_PROMPT = [
  'אתה עוזר בדפדפן. ענה בשפת המשתמש. כלים:',
  'wikipedia_search {"query": string, "lang": "he" | "en"}',
  'calculator {"expression": string}',
  'get_datetime {}',
  'fetch_url {"url": string}',
  'notes {"action": "add" | "list" | "search" | "delete", "text"?: string, "query"?: string, "id"?: string}',
  'פתח כל תשובה במחשבה קצרה: <think>...</think> ושורה חדשה.',
  'לכלי כתוב רק <tool_call>{"name": "...", "arguments": {...}}</tool_call>, אחרת את התשובה.',
].join('\n');

export const TOOL_NAMES = ['wikipedia_search', 'calculator', 'get_datetime', 'fetch_url', 'notes'] as const;
export type ToolName = (typeof TOOL_NAMES)[number];

export const isToolName = (name: unknown): name is ToolName =>
  typeof name === 'string' && (TOOL_NAMES as readonly string[]).includes(name);

export interface ToolCall {
  name: ToolName;
  arguments: Record<string, unknown>;
}

export interface ParsedAgentOutput {
  /** Text inside `<think>…</think>` (so far, while the tag is still open). */
  thought: string;
  /** The tool the model asked for, or null. */
  toolCall: ToolCall | null;
  /** Set when a `<tool_call>` was written but could not be used (bad JSON, unknown tool). */
  toolCallError: string | null;
  /** The visible answer: the text after `</think>`, or all of it when there are no tags. Empty with a tool call. */
  answer: string;
  /** Inside a `<think>` that is not closed yet (streaming). */
  isThinking: boolean;
  /** Inside a `<tool_call>` that is not closed yet (streaming). */
  isCallingTool: boolean;
}

export interface ParseOptions {
  /**
   * The output is complete (generation ended), so nothing more will arrive: an unclosed
   * `<think>` or `<tool_call>` is then judged as it stands and not reported as in progress.
   */
  final?: boolean;
}

const THINK_OPEN = '<think>';
const THINK_CLOSE = '</think>';
const CALL_OPEN = '<tool_call>';
const CALL_CLOSE = '</tool_call>';

/** Removes a trailing piece of text that may be the start of one of `tags` (e.g. `</thi`). */
function stripPartialTag(text: string, tags: readonly string[]): string {
  let cut = 0;
  for (const tag of tags) {
    for (let length = Math.min(tag.length - 1, text.length); length > cut; length--) {
      if (text.endsWith(tag.slice(0, length))) {
        cut = length;
        break;
      }
    }
  }
  return cut > 0 ? text.slice(0, text.length - cut) : text;
}

function parseToolCall(body: string): { call: ToolCall } | { error: string } {
  let value: unknown;
  try {
    value = JSON.parse(body);
  } catch {
    return { error: 'Invalid JSON in tool call' };
  }
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    return { error: 'Tool call must be a JSON object: {"name": "...", "arguments": {...}}' };
  }
  const { name, arguments: args = {} } = value as { name?: unknown; arguments?: unknown };
  if (typeof name !== 'string' || name === '') return { error: 'Tool call has no "name"' };
  if (!isToolName(name)) return { error: `Unknown tool "${name}"` };
  if (args === null || typeof args !== 'object' || Array.isArray(args)) {
    return { error: 'Tool call "arguments" must be a JSON object' };
  }
  return { call: { name, arguments: args as Record<string, unknown> } };
}

/**
 * Parses what the model wrote, complete or still streaming:
 * `<think>thought</think>\n` followed by either `<tool_call>{…}</tool_call>` or the answer.
 * It never throws, whatever the text is.
 */
export function parseAgentOutput(raw: string, options: ParseOptions = {}): ParsedAgentOutput {
  const final = options.final === true;
  let thought = '';
  let isThinking = false;
  let rest = raw;

  const open = raw.indexOf(THINK_OPEN);
  const thoughtStart = open === -1 ? 0 : open + THINK_OPEN.length;
  const close = raw.indexOf(THINK_CLOSE, thoughtStart);
  if (close !== -1) {
    // Also covers a `</think>` whose opening tag is missing: the text before it is the thought.
    thought = raw.slice(thoughtStart, close);
    rest = raw.slice(close + THINK_CLOSE.length);
  } else if (open !== -1) {
    const body = raw.slice(thoughtStart);
    const call = body.indexOf(CALL_OPEN);
    if (call !== -1) {
      // The model forgot `</think>` and went straight to the tool call.
      thought = body.slice(0, call);
      rest = body.slice(call);
    } else {
      thought = final ? body : stripPartialTag(body, [THINK_CLOSE, CALL_OPEN]);
      rest = '';
      isThinking = !final;
    }
  }

  let toolCall: ToolCall | null = null;
  let toolCallError: string | null = null;
  let isCallingTool = false;
  const callOpen = rest.indexOf(CALL_OPEN);
  if (callOpen !== -1) {
    const bodyStart = callOpen + CALL_OPEN.length;
    const callClose = rest.indexOf(CALL_CLOSE, bodyStart);
    if (callClose === -1 && !final) {
      isCallingTool = true;
    } else {
      // At the end of generation a call whose closing tag is missing is still used if its JSON is whole.
      const body = callClose === -1 ? stripPartialTag(rest.slice(bodyStart), [CALL_CLOSE]) : rest.slice(bodyStart, callClose);
      const parsed = parseToolCall(body.trim());
      if ('call' in parsed) toolCall = parsed.call;
      else toolCallError = parsed.error;
    }
  }

  return {
    thought: thought.trim(),
    toolCall,
    toolCallError,
    answer: callOpen !== -1 || isThinking ? '' : rest.trim(),
    isThinking,
    isCallingTool,
  };
}

/**
 * The part of a streaming output that is safe to show as the answer right now: empty
 * while thinking or calling a tool, and never ending in what may be the start of a tag.
 * While only more text arrives, each value is a prefix of the next one; if a tool call
 * shows up after some answer text, it goes back to empty.
 */
export function visibleAnswer(raw: string): string {
  const parsed = parseAgentOutput(raw);
  if (parsed.isThinking || parsed.isCallingTool || parsed.toolCall !== null || parsed.toolCallError !== null) return '';
  return stripPartialTag(parsed.answer, [THINK_OPEN, CALL_OPEN]).trimEnd();
}

/** The user-turn message that carries a tool's result back to the model. */
export function formatToolResponse(toolName: string, result: unknown): string {
  return `<tool_response name="${toolName}">\n${JSON.stringify(result)}\n</tool_response>`;
}

export const isToolResponse = (content: string): boolean => content.trimStart().startsWith('<tool_response');
