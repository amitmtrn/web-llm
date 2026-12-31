/**
 * Sandboxed JavaScript worker: dual-use file.
 *   - When loaded as a Web Worker, it listens for `{ code }` messages and runs the sandbox.
 *   - When imported as a module, it exports `runJsInWorker`.
 */
import { executeJsInSandbox, type SandboxResult } from './jsSandbox';

// Worker entry point: set up handler only when running inside a Web Worker
// WorkerGlobalScope exists in browsers but not in Node/Vitest
if (typeof (globalThis as Record<string, unknown>)['WorkerGlobalScope'] !== 'undefined') {
  const workerSelf = self as unknown as { onmessage: ((e: MessageEvent<{ code: string }>) => void) | null; postMessage: (data: unknown) => void };
  workerSelf.onmessage = (event: MessageEvent<{ code: string }>): void => {
    const result = executeJsInSandbox(event.data.code);
    workerSelf.postMessage(result);
  };
}

/** Runs JavaScript in a fresh sandboxed Web Worker. Never rejects: errors come back as `{ error }`. */
export function runJsInWorker(code: string, timeoutMs = 5000, signal?: AbortSignal): Promise<SandboxResult> {
  return new Promise((resolve) => {
    if (signal?.aborted) {
      resolve({ error: `Execution was aborted` });
      return;
    }

    const worker = new Worker(new URL('./jsWorker.ts', import.meta.url), { type: 'module' });
    let settled = false;

    const done = (result: SandboxResult): void => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      signal?.removeEventListener('abort', onAbort);
      worker.terminate();
      resolve(result);
    };

    const timer = setTimeout(() => {
      done({ error: `Execution timed out after ${timeoutMs}ms` });
    }, timeoutMs);

    const onAbort = (): void => {
      done({ error: 'Execution was aborted' });
    };
    signal?.addEventListener('abort', onAbort, { once: true });

    worker.addEventListener('message', (event: MessageEvent<SandboxResult>) => {
      done(event.data);
    });
    worker.addEventListener('error', (event: ErrorEvent) => {
      done({ error: event.message || 'Worker error' });
    });

    worker.postMessage({ code });
  });
}
