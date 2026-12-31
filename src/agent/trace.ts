/**
 * What the UI keeps about an agent reply besides its answer text: the thoughts, tool
 * calls and results (the "trace"), plus how a finished trace is replayed to the model as
 * history. Pure logic. No DOM or transformers imports.
 */
import { trimHistory, type BuildOptions, type ChatMessage } from '../chat';
import { isToolResponse, type ToolCall } from './format';
import type { AgentPhase, AgentStep, AgentStepUpdate, AgentTurnResult } from './loop';

/** The round the model is working on right now. */
export interface LiveStep {
  phase: AgentPhase;
  thought: string;
  toolCall: ToolCall | null;
}

export interface AgentTrace {
  /** Finished tool rounds. */
  steps: readonly AgentStep[];
  /** Null once the reply is complete. */
  live: LiveStep | null;
  /** The thought before the final answer. */
  finalThought: string;
  /** The final assistant message as the model wrote it (thought included), for the history. */
  finalRaw: string;
}

export const EMPTY_TRACE: AgentTrace = Object.freeze({ steps: Object.freeze([]), live: null, finalThought: '', finalRaw: '' });

export function traceFromUpdate(update: AgentStepUpdate): AgentTrace {
  return {
    steps: update.steps,
    live: { phase: update.phase, thought: update.thought, toolCall: update.toolCall },
    finalThought: '',
    finalRaw: '',
  };
}

export function traceFromResult(result: AgentTurnResult): AgentTrace {
  return { steps: result.steps, live: null, finalThought: result.finalThought, finalRaw: result.finalRaw };
}

/** A trace that will get no more updates (the reply failed or was superseded). */
export function settleTrace(trace: AgentTrace): AgentTrace {
  if (trace.live === null) return trace;
  return { ...trace, live: null, finalThought: trace.finalThought || trace.live.thought };
}

export const traceHasContent = (trace: AgentTrace): boolean =>
  trace.steps.length > 0 || trace.finalThought !== '' || (trace.live !== null && trace.live.thought !== '');

/** The names of the tools that were called, in order, each once. */
export function toolsUsed(trace: AgentTrace): string[] {
  const names = trace.steps.flatMap((step) => (step.toolCall ? [step.toolCall.name] : []));
  return [...new Set(names)];
}

/**
 * One line for the collapsed trace: "חשיבה", "חשיבה · 1 כלי (wikipedia_search)",
 * "חשיבה · 2 כלים (calculator, notes)"; while working, what is happening right now.
 */
export function traceSummary(trace: AgentTrace): string {
  const calls = trace.steps.filter((step) => step.toolCall !== null).length;
  const tools = calls === 0 ? '' : ` · ${calls === 1 ? '1 כלי' : `${calls} כלים`} (${toolsUsed(trace).join(', ')})`;
  const live = trace.live;
  if (live?.phase === 'running_tool' && live.toolCall) return `מפעיל את ${live.toolCall.name}…${tools}`;
  if (live?.phase === 'calling_tool') return `בוחר כלי…${tools}`;
  if (live?.phase === 'thinking') return `חושב…${tools}`;
  return `חשיבה${tools}`;
}

/** A tool result as indented JSON for the trace, cut to a readable length. */
export function formatToolResult(result: unknown, maxChars = 700): string {
  let text: string;
  try {
    text = JSON.stringify(result, null, 2) ?? String(result);
  } catch {
    text = String(result);
  }
  return text.length > maxChars ? `${text.slice(0, maxChars)}…` : text;
}

export const isErrorResult = (result: unknown): boolean =>
  result !== null && typeof result === 'object' && typeof (result as { error?: unknown }).error === 'string';

/** A chat message as the UI holds it: an agent reply also carries its trace. */
export interface TracedMessage extends ChatMessage {
  agent?: AgentTrace;
}

/**
 * The earlier conversation as the model should see it in Agent Mode. An agent reply is
 * replayed the way it happened: each tool round as an assistant `<tool_call>` message and
 * a user `<tool_response>` message, then the final assistant message with its thought.
 * A reply that never got any final text is left out together with its tool rounds.
 * The result is trimmed like plain history and never starts in the middle of a tool round.
 */
export function buildAgentHistory(messages: readonly TracedMessage[], options: BuildOptions = {}): ChatMessage[] {
  const expanded: ChatMessage[] = [];
  for (const message of messages) {
    if (message.role !== 'assistant' || !message.agent) {
      expanded.push({ role: message.role, content: message.content });
      continue;
    }
    const final = message.agent.finalRaw.trim() || message.content.trim();
    if (final === '') continue;
    for (const step of message.agent.steps) {
      expanded.push({ role: 'assistant', content: step.raw }, { role: 'user', content: step.toolResponse });
    }
    expanded.push({ role: 'assistant', content: final });
  }

  const kept = trimHistory(expanded, options);
  while (kept.length > 0 && (kept[0]!.role === 'assistant' || isToolResponse(kept[0]!.content))) kept.shift();
  return kept;
}
