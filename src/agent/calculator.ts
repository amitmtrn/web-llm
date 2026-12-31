/**
 * The `calculator` tool: a small recursive-descent parser that evaluates arithmetic
 * while it parses. Nothing here executes text as code. Pure logic.
 *
 *   expression := term (('+' | '-') term)*
 *   term       := unary (('*' | '/' | '%') unary)*
 *   unary      := ('+' | '-') unary | power
 *   power      := primary (('**' | '^') unary)?        right-associative; -2 ** 2 is -4
 *   primary    := number | constant | function '(' arguments ')' | '(' expression ')'
 */

export type CalculatorResult = { result: number } | { error: string; expression: string };

export const MAX_EXPRESSION_LENGTH = 500;

class CalcError extends Error {}

type Token =
  | { type: 'number'; value: number; text: string }
  | { type: 'name'; name: string }
  | { type: 'op'; op: string };

const CONSTANTS: ReadonlyMap<string, number> = new Map([
  ['pi', Math.PI],
  ['e', Math.E],
]);

interface FunctionSpec {
  min: number;
  max: number;
  apply: (...args: number[]) => number;
}

const FUNCTIONS: ReadonlyMap<string, FunctionSpec> = new Map(Object.entries<FunctionSpec>({
  sqrt: { min: 1, max: 1, apply: Math.sqrt },
  abs: { min: 1, max: 1, apply: Math.abs },
  /** round(x) or round(x, digits). */
  round: {
    min: 1,
    max: 2,
    apply: (x, digits = 0) => {
      const scale = 10 ** Math.max(0, Math.min(15, Math.trunc(digits)));
      return Math.round(x * scale) / scale;
    },
  },
  floor: { min: 1, max: 1, apply: Math.floor },
  ceil: { min: 1, max: 1, apply: Math.ceil },
  /** Trigonometry is in radians. */
  sin: { min: 1, max: 1, apply: Math.sin },
  cos: { min: 1, max: 1, apply: Math.cos },
  tan: { min: 1, max: 1, apply: Math.tan },
  /** log(x) is base 10; log(x, base) is any base. */
  log: { min: 1, max: 2, apply: (x, base) => (base === undefined ? Math.log10(x) : Math.log(x) / Math.log(base)) },
  ln: { min: 1, max: 1, apply: Math.log },
  pow: { min: 2, max: 2, apply: Math.pow },
  min: { min: 1, max: Infinity, apply: Math.min },
  max: { min: 1, max: Infinity, apply: Math.max },
}));

/** Typographic operators a model or a user may write. */
const OP_ALIASES: Readonly<Record<string, string>> = { '×': '*', '·': '*', '÷': '/', '−': '-', '–': '-' };

const NUMBER = /(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?/y;
const NAME = /[A-Za-z_][A-Za-z_0-9]*/y;

function tokenize(source: string): Token[] {
  const tokens: Token[] = [];
  let i = 0;
  while (i < source.length) {
    const ch = source[i]!;
    if (/\s/.test(ch)) {
      i++;
      continue;
    }
    NUMBER.lastIndex = i;
    const number = NUMBER.exec(source);
    if (number) {
      tokens.push({ type: 'number', value: Number(number[0]), text: number[0] });
      i += number[0].length;
      continue;
    }
    NAME.lastIndex = i;
    const name = NAME.exec(source);
    if (name) {
      tokens.push({ type: 'name', name: name[0].toLowerCase() });
      i += name[0].length;
      continue;
    }
    if (ch === 'π') {
      tokens.push({ type: 'name', name: 'pi' });
      i++;
      continue;
    }
    if (source.startsWith('**', i)) {
      tokens.push({ type: 'op', op: '**' });
      i += 2;
      continue;
    }
    const op = OP_ALIASES[ch] ?? ch;
    if ('+-*/%^(),'.includes(op)) {
      tokens.push({ type: 'op', op });
      i++;
      continue;
    }
    throw new CalcError(`Unexpected character "${ch}"`);
  }
  return tokens;
}

const describe = (token: Token | undefined): string =>
  token === undefined ? 'end of expression' : token.type === 'number' ? token.text : token.type === 'name' ? token.name : token.op;

function evaluate(tokens: readonly Token[]): number {
  let pos = 0;

  const peekOp = (...ops: string[]): string | null => {
    const token = tokens[pos];
    return token?.type === 'op' && ops.includes(token.op) ? token.op : null;
  };
  const expectOp = (op: string): void => {
    if (peekOp(op) === null) throw new CalcError(`Expected "${op}" but found ${describe(tokens[pos])}`);
    pos++;
  };

  function expression(): number {
    let value = term();
    for (let op = peekOp('+', '-'); op !== null; op = peekOp('+', '-')) {
      pos++;
      const right = term();
      value = op === '+' ? value + right : value - right;
    }
    return value;
  }

  function term(): number {
    let value = unary();
    for (let op = peekOp('*', '/', '%'); op !== null; op = peekOp('*', '/', '%')) {
      pos++;
      const right = unary();
      if (op === '*') {
        value *= right;
      } else {
        if (right === 0) throw new CalcError('Division by zero');
        value = op === '/' ? value / right : value % right;
      }
    }
    return value;
  }

  function unary(): number {
    const op = peekOp('+', '-');
    if (op === null) return power();
    pos++;
    const value = unary();
    return op === '-' ? -value : value;
  }

  function power(): number {
    const base = primary();
    if (peekOp('**', '^') === null) return base;
    pos++;
    return Math.pow(base, unary());
  }

  function primary(): number {
    const token = tokens[pos];
    if (token === undefined) throw new CalcError('Unexpected end of expression');
    if (token.type === 'number') {
      pos++;
      return token.value;
    }
    if (token.type === 'name') {
      pos++;
      if (peekOp('(') !== null) return call(token.name);
      const constant = CONSTANTS.get(token.name);
      if (constant !== undefined) return constant;
      throw new CalcError(
        FUNCTIONS.has(token.name) ? `Function "${token.name}" needs parentheses` : `Unknown name "${token.name}"`,
      );
    }
    if (token.op === '(') {
      pos++;
      const value = expression();
      expectOp(')');
      return value;
    }
    throw new CalcError(`Unexpected "${token.op}"`);
  }

  function call(name: string): number {
    const spec = FUNCTIONS.get(name);
    if (spec === undefined) throw new CalcError(`Unknown function "${name}"`);
    expectOp('(');
    const args: number[] = [];
    if (peekOp(')') === null) {
      args.push(expression());
      while (peekOp(',') !== null) {
        pos++;
        args.push(expression());
      }
    }
    expectOp(')');
    if (args.length < spec.min || args.length > spec.max) {
      const wanted = spec.min === spec.max ? `${spec.min}` : spec.max === Infinity ? `at least ${spec.min}` : `${spec.min} to ${spec.max}`;
      throw new CalcError(`Function "${name}" takes ${wanted} argument${wanted === '1' ? '' : 's'}, got ${args.length}`);
    }
    return spec.apply(...args);
  }

  const value = expression();
  if (pos < tokens.length) throw new CalcError(`Unexpected ${describe(tokens[pos])}`);
  return value;
}

/** Rounds away binary floating-point noise (0.1 + 0.2 -> 0.3) without touching exact integers. */
export function cleanNumber(value: number): number {
  if (Number.isInteger(value)) return value;
  return Number(value.toPrecision(12));
}

/** Evaluates an arithmetic expression. Never throws: every failure is `{ error }`. */
export function calculator(args: { expression?: unknown }): CalculatorResult {
  const expression = typeof args.expression === 'string' ? args.expression.trim() : '';
  const fail = (error: string): CalculatorResult => ({ error, expression });
  if (expression === '') return fail('Missing "expression"');
  if (expression.length > MAX_EXPRESSION_LENGTH) return fail(`Expression is longer than ${MAX_EXPRESSION_LENGTH} characters`);
  try {
    const value = evaluate(tokenize(expression));
    if (!Number.isFinite(value)) return fail('Result is not a finite number');
    // `|| 0` turns -0 into 0.
    return { result: cleanNumber(value) || 0 };
  } catch (error) {
    return fail(error instanceof CalcError ? error.message : 'Could not evaluate the expression');
  }
}
