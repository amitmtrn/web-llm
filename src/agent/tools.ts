/**
 * The agent's one tool: run_js. Runs in the browser (spawns a Web Worker).
 * Never throws: every failure comes back as `{ error }`.
 */
import type { SandboxResult } from './jsSandbox';
import { runJsInWorker } from './jsWorker';
import type { ToolName } from './format';

export type { SandboxResult };

export type ToolResult = SandboxResult | { error: string };

export interface ToolContext {
  /** Injected runner for tests; defaults to runJsInWorker. */
  jsRunner?: (code: string, timeoutMs?: number, signal?: AbortSignal) => Promise<SandboxResult>;
}

const errorMessage = (error: unknown): string => (error instanceof Error ? error.message : String(error));

/** Runs one tool by name. Never throws or rejects. */
export async function executeTool(
  name: ToolName | string,
  args: Record<string, unknown>,
  signal?: AbortSignal,
  context: ToolContext = {},
): Promise<ToolResult> {
  try {
    if (signal?.aborted) return { error: 'ABORTED' };
    if (name !== 'run_js') return { error: `Unknown tool "${name}"` };
    const code = typeof args['code'] === 'string' ? args['code'].trim() : '';
    if (code === '') return { error: 'Missing "code": expected a non-empty string' };
    const runner = context.jsRunner ?? ((c: string, _t?: number, s?: AbortSignal) => runJsInWorker(c, 5000, s));
    return await runner(code, undefined, signal);
  } catch (error) {
    return { error: errorMessage(error) };
  }
}
