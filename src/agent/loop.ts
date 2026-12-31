/**
 * The agent loop: generate, and while the model asks for a tool, run it, hand the result
 * back and generate again. Pure orchestration: the model and the tools are passed in as
 * callbacks, so this has no DOM, worker or transformers imports and runs in plain Node.
 */
import type { ChatMessage } from '../chat';
import {
  AGENT_SYSTEM_PROMPT,
  formatToolResponse,
  parseAgentOutput,
  visibleAnswer,
  type ParsedAgentOutput,
  type ToolCall,
  type ToolName,
} from './format';

/** Model generations per user message, the final answer included. */
export const MAX_AGENT_STEPS = 4;

/** Shown as the answer when the turn ends without one. The app's audience reads Hebrew. */
export const STEP_LIMIT_NOTE = 'לא הצלחתי להגיע לתשובה סופית במספר הצעדים המותר. נסו לנסח את השאלה מחדש.';
export const TOOL_CALL_ERROR_NOTE = 'לא הצלחתי להפעיל את הכלי (הקריאה לא הייתה תקינה). נסו לנסח את השאלה מחדש.';
export const NO_ANSWER_NOTE = 'לא התקבלה תשובה. נסו שוב, או הגדילו את מספר הטוקנים המרבי בהגדרות.';

export interface GenerateResult {
  /** The whole generated text; only used when nothing was streamed through `onToken`. */
  text: string;
  numTokens: number;
  /** Generation was interrupted (the user pressed Stop). */
  stopped?: boolean;
  /** Time the generation took, if the caller measures it. Not used by the loop. */
  durationMs?: number;
}

export type GenerateFn = (messages: ChatMessage[], onToken: (text: string) => void) => Promise<GenerateResult>;

/** May reject; a rejection becomes an `{ error }` result for the model. */
export type ExecuteToolFn = (name: ToolName, args: Record<string, unknown>, signal?: AbortSignal) => Promise<unknown>;

/** One round that ended in a tool call (or in a tool call that could not be used). */
export interface AgentStep {
  thought: string;
  /** Null when the model wrote a `<tool_call>` that could not be parsed. */
  toolCall: ToolCall | null;
  /** What the tool returned, or an `{ error }` object. */
  toolResult: unknown;
  /** Time spent running the tool. */
  durationMs: number;
  /** The assistant message of this round, as the model wrote it. */
  raw: string;
  /** The `<tool_response>` user message that answered it. */
  toolResponse: string;
}

export type AgentPhase = 'thinking' | 'calling_tool' | 'running_tool' | 'answering';

export interface AgentStepUpdate {
  /** 1-based number of the round in progress. */
  step: number;
  phase: AgentPhase;
  /** The thought of the round in progress, as far as it has been written. */
  thought: string;
  /** Set while a tool runs. */
  toolCall: ToolCall | null;
  /** The rounds that are complete. */
  steps: readonly AgentStep[];
}

export type StopReason =
  /** The model answered. */
  | 'answer'
  /** `signal` was aborted or generation was interrupted. */
  | 'aborted'
  /** The last allowed round still asked for a tool. */
  | 'step_limit'
  /** The model kept writing tool calls that could not be parsed. */
  | 'tool_call_error'
  /** Generation ended with neither an answer nor a tool call. */
  | 'no_answer';

export interface AgentTurnResult {
  /** The final visible answer, or a short note when there is none. Empty only if aborted before any answer text. */
  answer: string;
  steps: AgentStep[];
  totalTokens: number;
  /** Wall-clock time of the whole turn, tools included. */
  totalDurationMs: number;
  /** Time spent generating, for a tokens-per-second figure. */
  generationMs: number;
  /** True when the turn was cut short by `signal` / Stop. */
  stopped: boolean;
  stopReason: StopReason;
  /** The thought that preceded the final answer. */
  finalThought: string;
  /** The final assistant message as the model wrote it; empty when `answer` is a note. */
  finalRaw: string;
}

export interface AgentTurnOptions {
  /** Earlier turns (no system message; this turn's user message is passed separately). */
  history: readonly ChatMessage[];
  userMessage: string;
  generate: GenerateFn;
  executeTool: ExecuteToolFn;
  /** Live progress: thought so far, tool being run, finished rounds. */
  onStepUpdate?: (update: AgentStepUpdate) => void;
  /** Pieces of the visible answer, in order. Never thoughts or tool calls. */
  onAnswerToken?: (text: string) => void;
  /** The answer text sent so far is void (the model went on to call a tool after it): start over. */
  onAnswerReset?: () => void;
  signal?: AbortSignal;
  /** Defaults to {@link MAX_AGENT_STEPS}. */
  maxSteps?: number;
  /** Millisecond clock, for tests. */
  now?: () => number;
}

/**
 * The messages for the first generation of a turn: the agent system prompt, the history
 * and the new user message. Neighbouring messages of one role are joined, because the
 * Gemma chat template rejects a conversation that does not alternate user / assistant.
 */
export function buildAgentMessages(history: readonly ChatMessage[], userMessage: string): ChatMessage[] {
  const messages: ChatMessage[] = [{ role: 'system', content: AGENT_SYSTEM_PROMPT }];
  for (const message of [...history, { role: 'user' as const, content: userMessage }]) {
    if (message.role === 'system' || message.content.trim() === '') continue;
    const previous = messages[messages.length - 1]!;
    if (previous.role === message.role) previous.content += `\n\n${message.content}`;
    else messages.push({ role: message.role, content: message.content });
  }
  return messages;
}

/** `visible` is the answer text that can be shown; a half-written tag is not an answer yet. */
function phaseOf(parsed: ParsedAgentOutput, visible: string): AgentPhase {
  if (parsed.isCallingTool || parsed.toolCall !== null || parsed.toolCallError !== null) return 'calling_tool';
  return visible === '' ? 'thinking' : 'answering';
}

const errorMessage = (error: unknown): string => (error instanceof Error ? error.message : String(error));

/**
 * Runs one user turn. Rejects only if `generate` rejects (the model failed); everything
 * else, including a tool that throws, ends in a result.
 */
export async function runAgentTurn(options: AgentTurnOptions): Promise<AgentTurnResult> {
  const { generate, executeTool, onStepUpdate, onAnswerToken, onAnswerReset, signal } = options;
  const maxSteps = Math.max(1, options.maxSteps ?? MAX_AGENT_STEPS);
  const now = options.now ?? (() => performance.now());
  const startedAt = now();

  const messages = buildAgentMessages(options.history, options.userMessage);
  const steps: AgentStep[] = [];
  let totalTokens = 0;
  let generationMs = 0;
  let toolCallErrorFedBack = false;
  /** The error string that was fed back to the model, so the final answer can be checked for it. */
  let fedBackToolCallError: string | null = null;
  /** The answer text handed to `onAnswerToken` so far. */
  let sent = '';

  const showAnswer = (answer: string): void => {
    if (!answer.startsWith(sent)) {
      onAnswerReset?.();
      sent = '';
    }
    if (answer.length > sent.length) {
      onAnswerToken?.(answer.slice(sent.length));
      sent = answer;
    }
  };

  const finish = (
    stopReason: StopReason,
    answer: string,
    final: { thought: string; raw: string } = { thought: '', raw: '' },
  ): AgentTurnResult => {
    showAnswer(answer);
    return {
      answer,
      steps,
      totalTokens,
      totalDurationMs: now() - startedAt,
      generationMs,
      stopped: stopReason === 'aborted',
      stopReason,
      finalThought: final.thought,
      finalRaw: final.raw,
    };
  };

  for (let step = 1; step <= maxSteps; step++) {
    let streamed = '';
    let lastUpdate = '';
    const update = (phase: AgentPhase, thought: string, toolCall: ToolCall | null = null): void => {
      const key = `${phase}\n${thought}`;
      if (key === lastUpdate) return;
      lastUpdate = key;
      onStepUpdate?.({ step, phase, thought, toolCall, steps: [...steps] });
    };

    update('thinking', '');
    const generationStart = now();
    const generated = await generate(
      messages.map((message) => ({ ...message })),
      (token) => {
        if (signal?.aborted) return;
        streamed += token;
        const parsed = parseAgentOutput(streamed);
        const visible = visibleAnswer(streamed);
        update(phaseOf(parsed, visible), parsed.thought);
        showAnswer(visible);
      },
    );
    generationMs += now() - generationStart;
    totalTokens += generated.numTokens;

    const raw = (streamed !== '' ? streamed : generated.text).trim();
    const parsed = parseAgentOutput(raw, { final: true });
    const wantsTool = parsed.toolCall !== null || parsed.toolCallError !== null;

    if (signal?.aborted || generated.stopped === true) {
      // Whatever answer text was written before the stop is kept; a half-made tool call is not run.
      return finish('aborted', wantsTool ? '' : parsed.answer, { thought: parsed.thought, raw: wantsTool ? '' : raw });
    }

    if (parsed.toolCall !== null) {
      const { toolCall } = parsed;
      const record = (toolResult: unknown, durationMs: number): AgentStep => {
        const entry: AgentStep = {
          thought: parsed.thought,
          toolCall,
          toolResult,
          durationMs,
          raw,
          toolResponse: formatToolResponse(toolResult),
        };
        steps.push(entry);
        return entry;
      };

      if (step === maxSteps) {
        record({ error: 'STEP_LIMIT', message: `Not run: the limit of ${maxSteps} steps was reached.` }, 0);
        return finish('step_limit', STEP_LIMIT_NOTE);
      }

      update('running_tool', parsed.thought, toolCall);
      const toolStart = now();
      let toolResult: unknown;
      try {
        toolResult = await executeTool(toolCall.name, toolCall.arguments, signal);
      } catch (error) {
        toolResult = { error: 'TOOL_FAILED', message: errorMessage(error) };
      }
      const entry = record(toolResult, now() - toolStart);
      if (signal?.aborted) return finish('aborted', '');
      messages.push({ role: 'assistant', content: raw }, { role: 'user', content: entry.toolResponse });
      continue;
    }

    if (parsed.toolCallError !== null) {
      const toolResult = { error: parsed.toolCallError };
      const entry: AgentStep = {
        thought: parsed.thought,
        toolCall: null,
        toolResult,
        durationMs: 0,
        raw,
        toolResponse: formatToolResponse(toolResult),
      };
      steps.push(entry);
      // The model gets one chance to correct a broken call; a second one ends the turn.
      if (toolCallErrorFedBack || step === maxSteps) return finish('tool_call_error', TOOL_CALL_ERROR_NOTE);
      toolCallErrorFedBack = true;
      fedBackToolCallError = parsed.toolCallError;
      messages.push({ role: 'assistant', content: raw }, { role: 'user', content: entry.toolResponse });
      continue;
    }

    if (parsed.answer === '') return finish('no_answer', NO_ANSWER_NOTE, { thought: parsed.thought, raw: '' });
    // If the model echoed the internal error that was fed back, show the user note instead.
    if (fedBackToolCallError !== null && parsed.answer.includes(fedBackToolCallError)) {
      return finish('tool_call_error', TOOL_CALL_ERROR_NOTE, { thought: parsed.thought, raw: '' });
    }
    return finish('answer', parsed.answer, { thought: parsed.thought, raw });
  }

  // Not reachable: the last round always returns above.
  return finish('step_limit', STEP_LIMIT_NOTE);
}
