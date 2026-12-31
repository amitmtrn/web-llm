import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { calculator, cleanNumber, MAX_EXPRESSION_LENGTH } from '../src/agent/calculator';

const calc = (expression: string): number => {
  const out = calculator({ expression });
  if ('error' in out) throw new Error(`${expression}: ${out.error}`);
  return out.result;
};
const error = (expression: unknown): string => {
  const out = calculator({ expression });
  if (!('error' in out)) throw new Error(`${String(expression)} should fail, got ${out.result}`);
  return out.error;
};

describe('calculator: arithmetic', () => {
  it('returns only the result', () => {
    expect(calculator({ expression: ' 2 + 2 ' })).toEqual({ result: 4 });
  });

  it('respects precedence and parentheses', () => {
    expect(calc('2 + 3 * 4')).toBe(14);
    expect(calc('(2 + 3) * 4')).toBe(20);
    expect(calc('10 - 4 - 3')).toBe(3);
    expect(calc('100 / 10 / 2')).toBe(5);
    expect(calc('((((7))))')).toBe(7);
    expect(calc('17 % 5')).toBe(2);
    expect(calc('2 * 3 % 4')).toBe(2);
  });

  it('powers: ** and ^, right-associative, binding tighter than unary minus', () => {
    expect(calc('2 ** 10')).toBe(1024);
    expect(calc('2 ^ 10')).toBe(1024);
    expect(calc('2 ** 3 ** 2')).toBe(512);
    expect(calc('-2 ** 2')).toBe(-4);
    expect(calc('(-2) ** 2')).toBe(4);
    expect(calc('2 ** -1')).toBe(0.5);
    expect(calc('2 * 3 ** 2')).toBe(18);
  });

  it('unary plus and minus', () => {
    expect(calc('-5 + 3')).toBe(-2);
    expect(calc('+5')).toBe(5);
    expect(calc('--5')).toBe(5);
    expect(calc('3 - -2')).toBe(5);
    expect(calc('3 * -2')).toBe(-6);
    expect(calc('-(2 + 3)')).toBe(-5);
    expect(Object.is(calc('-0'), 0)).toBe(true);
  });

  it('number formats', () => {
    expect(calc('1.5 + .5')).toBe(2);
    expect(calc('1e3')).toBe(1000);
    expect(calc('2.5E-1')).toBe(0.25);
    expect(calc('5.')).toBe(5);
  });

  it('typographic operators', () => {
    expect(calc('6 × 7')).toBe(42);
    expect(calc('8 ÷ 2')).toBe(4);
    expect(calc('8 − 2')).toBe(6);
  });
});

describe('calculator: constants and functions', () => {
  it('pi and e, in any letter case', () => {
    expect(calc('pi')).toBeCloseTo(Math.PI, 10);
    expect(calc('PI * 2')).toBeCloseTo(2 * Math.PI, 10);
    expect(calc('π')).toBeCloseTo(Math.PI, 10);
    expect(calc('e')).toBeCloseTo(Math.E, 10);
    expect(calc('e ** 2')).toBeCloseTo(Math.E ** 2, 9);
  });

  it('one-argument functions', () => {
    expect(calc('sqrt(144)')).toBe(12);
    expect(calc('abs(-3.5)')).toBe(3.5);
    expect(calc('round(2.5)')).toBe(3);
    expect(calc('round(-2.4)')).toBe(-2);
    expect(calc('floor(2.9)')).toBe(2);
    expect(calc('ceil(2.1)')).toBe(3);
    expect(calc('sin(0)')).toBe(0);
    expect(calc('cos(0)')).toBe(1);
    expect(calc('sin(pi / 2)')).toBe(1);
    expect(calc('tan(pi / 4)')).toBe(1);
    expect(calc('log(1000)')).toBe(3);
    expect(calc('ln(e)')).toBe(1);
    expect(calc('ln(e ** 3)')).toBe(3);
  });

  it('several arguments', () => {
    expect(calc('pow(2, 8)')).toBe(256);
    expect(calc('min(3, 1, 2)')).toBe(1);
    expect(calc('max(3, 1, 2)')).toBe(3);
    expect(calc('max(7)')).toBe(7);
    expect(calc('round(3.14159, 2)')).toBe(3.14);
    expect(calc('log(8, 2)')).toBe(3);
  });

  it('nested calls and expressions as arguments', () => {
    expect(calc('sqrt(3 ** 2 + 4 ** 2)')).toBe(5);
    expect(calc('max(abs(-2), min(10, 2 * 3)) + 1')).toBe(7);
    expect(calc('SQRT(16)')).toBe(4);
  });
});

describe('calculator: clean numbers', () => {
  it('has no floating-point noise', () => {
    expect(calc('0.1 + 0.2')).toBe(0.3);
    expect(calc('0.1 * 3')).toBe(0.3);
    expect(calc('1.1 * 1.1')).toBe(1.21);
    expect(calc('1 / 3')).toBe(0.333333333333);
    expect(JSON.stringify(calculator({ expression: '0.1 + 0.2' }))).toBe('{"result":0.3}');
  });

  it('leaves integers exact, including large ones', () => {
    expect(calc('2 ** 53')).toBe(9007199254740992);
    expect(calc('123456789 * 1000')).toBe(123456789000);
    expect(cleanNumber(9007199254740992)).toBe(9007199254740992);
    expect(cleanNumber(1234.5)).toBe(1234.5);
  });
});

describe('calculator: errors come back as objects', () => {
  it('division and modulo by zero', () => {
    expect(calculator({ expression: '1 / 0' })).toEqual({ error: 'Division by zero', expression: '1 / 0' });
    expect(error('5 % 0')).toBe('Division by zero');
    expect(error('1 / (2 - 2)')).toBe('Division by zero');
  });

  it('results that are not finite numbers', () => {
    expect(error('sqrt(-1)')).toBe('Result is not a finite number');
    expect(error('10 ** 400')).toBe('Result is not a finite number');
    expect(error('ln(0)')).toBe('Result is not a finite number');
    expect(error('(-8) ** 0.5')).toBe('Result is not a finite number');
  });

  it('syntax errors', () => {
    expect(error('2 +')).toBe('Unexpected end of expression');
    expect(error('(2 + 3')).toBe('Expected ")" but found end of expression');
    expect(error('2 + 3)')).toBe('Unexpected )');
    expect(error('2 3')).toBe('Unexpected 3');
    expect(error('* 2')).toBe('Unexpected "*"');
    expect(error('2 $ 3')).toBe('Unexpected character "$"');
    expect(error('1,000')).toBe('Unexpected ,');
    expect(error('()')).toBe('Unexpected ")"');
    expect(error('2pi')).toBe('Unexpected pi');
  });

  it('unknown names and wrong argument counts', () => {
    expect(error('x + 1')).toBe('Unknown name "x"');
    expect(error('foo(1)')).toBe('Unknown function "foo"');
    expect(error('sqrt')).toBe('Function "sqrt" needs parentheses');
    expect(error('sqrt()')).toBe('Function "sqrt" takes 1 argument, got 0');
    expect(error('sqrt(1, 2)')).toBe('Function "sqrt" takes 1 argument, got 2');
    expect(error('pow(2)')).toBe('Function "pow" takes 2 arguments, got 1');
    expect(error('min()')).toBe('Function "min" takes at least 1 arguments, got 0');
    expect(error('log(1, 2, 3)')).toBe('Function "log" takes 1 to 2 arguments, got 3');
  });

  it('missing, non-string or oversized input', () => {
    expect(error('')).toBe('Missing "expression"');
    expect(error('   ')).toBe('Missing "expression"');
    expect(error(undefined)).toBe('Missing "expression"');
    expect(error(42)).toBe('Missing "expression"');
    expect(error('1+'.repeat(MAX_EXPRESSION_LENGTH) + '1')).toMatch(/longer than/);
  });

  it('never throws, even on deep nesting', () => {
    expect(calc(`${'('.repeat(200)}1${')'.repeat(200)}`)).toBe(1);
    expect(() => calculator({ expression: '('.repeat(MAX_EXPRESSION_LENGTH) })).not.toThrow();
  });
});

describe('calculator: nothing is executed as code', () => {
  it('rejects JavaScript instead of running it', () => {
    const before = (globalThis as { __pwned?: boolean }).__pwned;
    for (const expression of [
      'globalThis.__pwned = true',
      '(() => { globalThis.__pwned = true })()',
      'constructor.constructor("globalThis.__pwned = true")()',
      'process.exit(1)',
      'alert(1)',
      '"a" + 1',
      '`x`',
      'this',
    ]) {
      expect(calculator({ expression })).toHaveProperty('error');
    }
    expect((globalThis as { __pwned?: boolean }).__pwned).toBe(before);
  });

  it('names inherited from Object are not constants or functions', () => {
    expect(error('constructor')).toBe('Unknown name "constructor"');
    expect(error('toString(1)')).toBe('Unknown function "tostring"');
    expect(error('__proto__')).toBe('Unknown name "__proto__"');
    expect(error('hasOwnProperty(1)')).toBe('Unknown function "hasownproperty"');
  });

  it('the source uses neither eval nor the Function constructor', () => {
    const source = readFileSync(new URL('../src/agent/calculator.ts', import.meta.url), 'utf8');
    expect(source).not.toMatch(/\beval\s*\(/);
    expect(source).not.toMatch(/\bnew\s+Function\b/);
    expect(source).not.toMatch(/\bFunction\s*\(/);
  });
});
