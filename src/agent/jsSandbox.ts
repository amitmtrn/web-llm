/**
 * Sandboxed JavaScript execution. Pure logic — no DOM, no Worker, no network.
 * Runs in both the browser (inside a Web Worker) and in Node (Vitest tests).
 */

export interface SandboxResult {
  result?: unknown;
  logs?: string[];
  error?: string;
}

function formatArg(arg: unknown): string {
  if (typeof arg === 'string') return arg;
  if (arg === null) return 'null';
  if (arg === undefined) return 'undefined';
  if (typeof arg === 'bigint') return `${arg}n`;
  if (typeof arg === 'number') {
    if (Number.isNaN(arg)) return 'NaN';
    if (!Number.isFinite(arg)) return arg > 0 ? 'Infinity' : '-Infinity';
  }
  if (arg instanceof Error) return `${arg.name}: ${arg.message}`;
  try {
    return JSON.stringify(arg);
  } catch {
    return String(arg);
  }
}

function safeJsonValue(value: unknown, seen: Set<object> = new Set()): unknown {
  if (typeof value === 'bigint') return `${value}n`;
  if (typeof value === 'number') {
    if (Number.isNaN(value)) return 'NaN';
    if (!Number.isFinite(value)) return value > 0 ? 'Infinity' : '-Infinity';
    return value;
  }
  if (value instanceof Error) return value.message;
  if (value === null || value === undefined || typeof value !== 'object') return value;
  if (seen.has(value)) return '[Circular]';
  seen.add(value);
  if (Array.isArray(value)) return (value as unknown[]).map((item) => safeJsonValue(item, seen));
  const obj: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
    obj[k] = safeJsonValue(v, seen);
  }
  return obj;
}

function buildOutput(result: unknown, logs: string[]): SandboxResult {
  const hasResult = result !== undefined;
  const hasLogs = logs.length > 0;
  if (hasResult && hasLogs) return { result: safeJsonValue(result), logs: [...logs] };
  if (hasResult) return { result: safeJsonValue(result) };
  if (hasLogs) return { logs: [...logs] };
  return { result: null };
}

function truncateStr(s: string, max: number): string {
  return s.length > max ? `${s.slice(0, max - 15)}...(truncated)` : s;
}

function enforceLimit(output: SandboxResult): SandboxResult {
  let json = JSON.stringify(output);
  if (json.length <= 2000) return output;

  // Truncate individual logs
  const shortLogs = output.logs?.map((l) => truncateStr(l, 200));
  const o2: SandboxResult = output.result !== undefined
    ? shortLogs && shortLogs.length > 0 ? { result: output.result, logs: shortLogs } : { result: output.result }
    : shortLogs && shortLogs.length > 0 ? { logs: shortLogs } : { result: null };
  json = JSON.stringify(o2);
  if (json.length <= 2000) return o2;

  // Drop logs
  const o3: SandboxResult = output.result !== undefined ? { result: output.result } : { result: null };
  json = JSON.stringify(o3);
  if (json.length <= 2000) return o3;

  // Truncate result string
  if (typeof output.result === 'string') {
    return { result: truncateStr(output.result, 1900) };
  }

  return { error: 'Output too large to serialize' };
}

const BLOCKED_NAMES = [
  'fetch', 'XMLHttpRequest', 'importScripts', 'WebSocket', 'EventSource',
  'caches', 'indexedDB', 'navigator', 'BroadcastChannel', 'postMessage',
  'self', 'globalThis', 'window', 'document', 'close',
] as const;

/** Runs `code` synchronously in a sandboxed scope. Never throws. */
export function executeJsInSandbox(code: string): SandboxResult {
  const logs: string[] = [];
  const captureLog = (...args: unknown[]): void => {
    logs.push(args.map(formatArg).join(' '));
  };
  const consoleLike = { log: captureLog, warn: captureLog, error: captureLog };
  const blocked: undefined[] = new Array(BLOCKED_NAMES.length).fill(undefined);

  // eslint-disable-next-line @typescript-eslint/no-unsafe-function-type
  const makeRunner = (wrap: (c: string) => string): Function =>
    // eslint-disable-next-line no-new-func
    new Function('console', ...BLOCKED_NAMES, wrap(code));

  // eslint-disable-next-line @typescript-eslint/no-unsafe-function-type
  const run = (fn: Function): unknown => fn(consoleLike, ...blocked);

  let result: unknown;

  // Attempt 1: function body
  try {
    result = run(makeRunner((c) => `"use strict";\n${c}`));
  } catch (e) {
    if (!(e instanceof SyntaxError)) {
      return { error: e instanceof Error ? `${e.name || e.constructor?.name || 'Error'}: ${e.message}` : String(e) };
    }
    // SyntaxError in function-body mode: try expression mode
    try {
      result = run(makeRunner((c) => `"use strict"; return (${c});`));
      return enforceLimit(buildOutput(result, logs));
    } catch (e2) {
      return { error: e2 instanceof Error ? `${e2.name || e2.constructor?.name || 'Error'}: ${e2.message}` : String(e2) };
    }
  }

  // If body ran successfully but returned undefined with no logs,
  // try as a bare expression (e.g. `17 * 23 + 5`)
  if (result === undefined && logs.length === 0) {
    try {
      const exprLogs: string[] = [];
      const captureExprLog = (...args: unknown[]): void => {
        exprLogs.push(args.map(formatArg).join(' '));
      };
      const exprConsoleLike = { log: captureExprLog, warn: captureExprLog, error: captureExprLog };
      const exprFn = makeRunner((c) => `"use strict"; return (${c});`);
      const exprResult = exprFn(exprConsoleLike, ...blocked);
      if (exprResult !== undefined) {
        return enforceLimit(buildOutput(exprResult, exprLogs));
      }
    } catch {
      // Expression mode failed; fall through with result = undefined
    }
  }

  return enforceLimit(buildOutput(result, logs));
}
