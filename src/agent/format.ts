/**
 * The agent's text format: the system prompt, parser, and formatter.
 * Pure logic. No DOM or transformers imports.
 */

/** Verbatim the system prompt of the model's SFT training data. Do not reword or reflow it. */
export const AGENT_SYSTEM_PROMPT = [
  'You are a helpful assistant with one tool: run_js.',
  'Always think briefly inside <think>...</think> before answering or calling the tool.',
  'To run JavaScript in a sandboxed worker, output:',
  '<tool_call>{"name": "run_js", "arguments": {"code": "..."}}</tool_call>',
  'Use run_js for exact math, date/time calculations, string/array/data processing, unit conversions, and logic checks. Return a value or use console.log(). The sandbox has no DOM or network.',
  'For general knowledge, explanations, writing, or conversation that do not need computation, answer directly without calling run_js.',
].join('\n');

export const TOOL_NAMES = ['run_js'] as const;
export type ToolName = (typeof TOOL_NAMES)[number];

export const isToolName = (name: unknown): name is ToolName =>
  typeof name === 'string' && (TOOL_NAMES as readonly string[]).includes(name);

export interface ToolCall {
  name: ToolName;
  arguments: Record<string, unknown>;
}

export interface ParsedAgentOutput {
  thought: string;
  toolCall: ToolCall | null;
  toolCallError: string | null;
  answer: string;
  isThinking: boolean;
  isCallingTool: boolean;
}

export interface ParseOptions {
  final?: boolean;
}

const THINK_OPEN = '<think>';
const THINK_CLOSE = '</think>';
const CALL_OPEN = '<tool_call>';
const CALL_CLOSE = '</tool_call>';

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

export function parseAgentOutput(raw: string, options: ParseOptions = {}): ParsedAgentOutput {
  const final = options.final === true;
  let thought = '';
  let isThinking = false;
  let rest = raw;

  const open = raw.indexOf(THINK_OPEN);
  const thoughtStart = open === -1 ? 0 : open + THINK_OPEN.length;
  const close = raw.indexOf(THINK_CLOSE, thoughtStart);
  if (close !== -1) {
    thought = raw.slice(thoughtStart, close);
    rest = raw.slice(close + THINK_CLOSE.length);
  } else if (open !== -1) {
    const body = raw.slice(thoughtStart);
    const call = body.indexOf(CALL_OPEN);
    if (call !== -1) {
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

export function visibleAnswer(raw: string): string {
  const parsed = parseAgentOutput(raw);
  if (parsed.isThinking || parsed.isCallingTool || parsed.toolCall !== null || parsed.toolCallError !== null) return '';
  return stripPartialTag(parsed.answer, [THINK_OPEN, CALL_OPEN]).trimEnd();
}

/**
 * Formats a tool result as `<tool_response>{json}</tool_response>`.
 * Schema:
 *   - error only → `{"error":"..."}`
 *   - result + logs → `{"result":...,"logs":[...]}`
 *   - result only → `{"result":...}`
 *   - logs only → `{"logs":[...]}`
 *   - neither → `{"result":null}`
 */
export function formatToolResponse(result: unknown): string {
  if (result !== null && typeof result === 'object' && !Array.isArray(result)) {
    const r = result as Record<string, unknown>;
    if (typeof r['error'] === 'string') {
      return `<tool_response>${JSON.stringify({ error: r['error'] })}</tool_response>`;
    }
    const hasResult = r['result'] !== undefined;
    const logs = Array.isArray(r['logs']) && (r['logs'] as unknown[]).length > 0 ? r['logs'] as string[] : null;
    if (hasResult && logs) return `<tool_response>${JSON.stringify({ result: r['result'], logs })}</tool_response>`;
    if (hasResult) return `<tool_response>${JSON.stringify({ result: r['result'] })}</tool_response>`;
    if (logs) return `<tool_response>${JSON.stringify({ logs })}</tool_response>`;
  }
  return `<tool_response>${JSON.stringify({ result: null })}</tool_response>`;
}

export const isToolResponse = (content: string): boolean => content.trimStart().startsWith('<tool_response');
