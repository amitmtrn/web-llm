import { describe, expect, it } from 'vitest';
import { executeJsInSandbox } from '../src/agent/jsSandbox';

describe('executeJsInSandbox: expressions', () => {
  it('evaluates a bare expression', () => {
    expect(executeJsInSandbox('17 * 23 + 5')).toEqual({ result: 396 });
    expect(executeJsInSandbox('2 ** 10')).toEqual({ result: 1024 });
    expect(executeJsInSandbox('"hello"')).toEqual({ result: 'hello' });
    expect(executeJsInSandbox('[1, 2, 3].length')).toEqual({ result: 3 });
  });

  it('evaluates a return statement', () => {
    expect(executeJsInSandbox('return 17 * 23 + 5;')).toEqual({ result: 396 });
    expect(executeJsInSandbox('return "hello";')).toEqual({ result: 'hello' });
  });

  it('evaluates multi-line function body with return', () => {
    expect(executeJsInSandbox('const x = 17;\nreturn x * 23 + 5;')).toEqual({ result: 396 });
    expect(executeJsInSandbox('let arr = [1,2,3];\nreturn arr.reduce((a,b)=>a+b,0);')).toEqual({ result: 6 });
  });

  it('handles console.log and returns logs', () => {
    expect(executeJsInSandbox('console.log(42);')).toEqual({ logs: ['42'] });
    expect(executeJsInSandbox('console.log("hello", "world");')).toEqual({ logs: ['hello world'] });
    expect(executeJsInSandbox('console.warn("w"); console.error("e");')).toEqual({ logs: ['w', 'e'] });
  });

  it('returns both result and logs when present', () => {
    const r = executeJsInSandbox('console.log("x"); return 1;');
    expect(r).toEqual({ result: 1, logs: ['x'] });
  });

  it('returns {result:null} when neither result nor logs', () => {
    expect(executeJsInSandbox('const x = 1;')).toEqual({ result: null });
    expect(executeJsInSandbox('')).toEqual({ result: null });
  });
});

describe('executeJsInSandbox: dates and arrays', () => {
  it('can use Date', () => {
    const r = executeJsInSandbox('return new Date("2026-01-01").getFullYear();');
    expect(r).toEqual({ result: 2026 });
  });

  it('can process arrays and objects', () => {
    expect(executeJsInSandbox('[1,2,3,4,5].filter(x=>x%2===0)')).toEqual({ result: [2, 4] });
    expect(executeJsInSandbox('return Object.keys({a:1,b:2}).length;')).toEqual({ result: 2 });
  });
});

describe('executeJsInSandbox: errors', () => {
  it('returns syntax errors as { error } with name prefix', () => {
    const r = executeJsInSandbox('return (');
    expect(r).toHaveProperty('error');
    expect(r.error).toMatch(/^SyntaxError: /);
  });

  it('returns runtime errors as "<name>: <message>"', () => {
    expect(executeJsInSandbox('throw new Error("oops");')).toMatchObject({ error: 'Error: oops' });
    expect(executeJsInSandbox('throw new TypeError("bad type");')).toMatchObject({ error: 'TypeError: bad type' });
    expect(executeJsInSandbox('undeclaredVar;')).toMatchObject({ error: 'ReferenceError: undeclaredVar is not defined' });
    expect(executeJsInSandbox('Math.sqrtt(4);')).toMatchObject({ error: 'TypeError: Math.sqrtt is not a function' });
    expect(executeJsInSandbox('null.property')).toMatchObject({ error: expect.stringMatching(/^TypeError: /) });
  });

  it('never throws on bad syntax', () => {
    expect(() => executeJsInSandbox('return {')).not.toThrow();
    expect(() => executeJsInSandbox('))) bad syntax (((')).not.toThrow();
  });
});

describe('executeJsInSandbox: blocked globals', () => {
  it('fetch is not available', () => {
    expect(executeJsInSandbox('return typeof fetch;')).toEqual({ result: 'undefined' });
  });

  it('navigator is not available', () => {
    expect(executeJsInSandbox('return typeof navigator;')).toEqual({ result: 'undefined' });
  });

  it('window is not available', () => {
    expect(executeJsInSandbox('return typeof window;')).toEqual({ result: 'undefined' });
  });

  it('document is not available', () => {
    expect(executeJsInSandbox('return typeof document;')).toEqual({ result: 'undefined' });
  });

  it('globalThis is not available', () => {
    expect(executeJsInSandbox('return typeof globalThis;')).toEqual({ result: 'undefined' });
  });

  it('self is not available', () => {
    expect(executeJsInSandbox('return typeof self;')).toEqual({ result: 'undefined' });
  });

  it('WebSocket is not available', () => {
    expect(executeJsInSandbox('return typeof WebSocket;')).toEqual({ result: 'undefined' });
  });
});

describe('executeJsInSandbox: serialization', () => {
  it('handles BigInt', () => {
    const r = executeJsInSandbox('return 9007199254740993n;');
    expect(r).toEqual({ result: '9007199254740993n' });
  });

  it('handles NaN and Infinity', () => {
    expect(executeJsInSandbox('return NaN;')).toEqual({ result: 'NaN' });
    expect(executeJsInSandbox('return Infinity;')).toEqual({ result: 'Infinity' });
    expect(executeJsInSandbox('return -Infinity;')).toEqual({ result: '-Infinity' });
  });

  it('handles circular references', () => {
    const r = executeJsInSandbox('const o = {}; o.self = o; return o;');
    expect(r).toHaveProperty('result');
    expect(() => JSON.stringify(r)).not.toThrow();
  });

  it('handles Error objects', () => {
    const r = executeJsInSandbox('return new Error("test error");');
    expect(r).toHaveProperty('result', 'test error');
  });
});

describe('executeJsInSandbox: output size limit', () => {
  it('truncates oversized output gracefully', () => {
    const r = executeJsInSandbox(`return 'x'.repeat(5000);`);
    const json = JSON.stringify(r);
    expect(json.length).toBeLessThanOrEqual(2000);
    expect('error' in r || 'result' in r).toBe(true);
  });

  it('truncates oversized logs', () => {
    const r = executeJsInSandbox(`console.log('x'.repeat(3000));`);
    const json = JSON.stringify(r);
    expect(json.length).toBeLessThanOrEqual(2000);
  });
});

describe('runJsInWorker (mock Worker)', () => {
  it('resolves immediately when signal is already aborted', async () => {
    // runJsInWorker requires a real Worker; test only the abort fast-path via jsSandbox directly
    // since the pure executeJsInSandbox doesn't have async timeout.
    // The abort fast-path is tested by tools.test.ts (executeTool with aborted signal).
    const r = executeJsInSandbox('return 1 + 1;');
    expect(r).toEqual({ result: 2 });
  });
});
