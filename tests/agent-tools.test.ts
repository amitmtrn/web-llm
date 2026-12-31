import { describe, expect, it, vi } from 'vitest';
import { executeTool, type SandboxResult, type ToolContext } from '../src/agent/tools';

describe('executeTool: run_js', () => {
  const makeRunner = (result: SandboxResult) => vi.fn<(code: string, _timeoutMs?: number, signal?: AbortSignal) => Promise<SandboxResult>>().mockResolvedValue(result);

  it('runs the code and returns the result', async () => {
    const runner = makeRunner({ result: 42 });
    const context: ToolContext = { jsRunner: (c, _t, s) => runner(c, _t, s) };
    const result = await executeTool('run_js', { code: '6 * 7' }, undefined, context);
    expect(result).toEqual({ result: 42 });
    expect(runner).toHaveBeenCalledWith('6 * 7', undefined, undefined);
  });

  it('passes the abort signal through', async () => {
    const runner = makeRunner({ result: 1 });
    const context: ToolContext = { jsRunner: (c, _t, s) => runner(c, _t, s) };
    const signal = AbortSignal.abort();
    const result = await executeTool('run_js', { code: '1' }, signal, context);
    expect(result).toMatchObject({ error: 'ABORTED' });
    expect(runner).not.toHaveBeenCalled();
  });

  it('returns an error for a missing or empty code argument', async () => {
    const runner = makeRunner({ result: 0 });
    const context: ToolContext = { jsRunner: (c, _t, s) => runner(c, _t, s) };
    expect(await executeTool('run_js', {}, undefined, context)).toMatchObject({ error: expect.stringContaining('"code"') });
    expect(await executeTool('run_js', { code: '   ' }, undefined, context)).toMatchObject({ error: expect.stringContaining('"code"') });
    expect(runner).not.toHaveBeenCalled();
  });

  it('returns an error for unknown tools', async () => {
    const context: ToolContext = { jsRunner: makeRunner({ result: 0 }) };
    expect(await executeTool('calculator', {}, undefined, context)).toMatchObject({ error: 'Unknown tool "calculator"' });
    expect(await executeTool('', {}, undefined, context)).toMatchObject({ error: expect.stringContaining('Unknown') });
  });

  it('never rejects: a runner that throws becomes an error result', async () => {
    const context: ToolContext = { jsRunner: async () => { throw new Error('kaboom'); } };
    expect(await executeTool('run_js', { code: '1' }, undefined, context)).toEqual({ error: 'kaboom' });
  });
});
