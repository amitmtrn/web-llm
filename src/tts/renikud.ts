/**
 * ReNikud Hebrew grapheme-to-phoneme: tokenizer and decoder.
 * A port of the reference Python decoder (renikud-onnx 0.1.1). Pure logic: the ONNX
 * session lives in the TTS worker, which feeds the logits in here.
 */

export interface RenikudMeta {
  vocab: Record<string, number>;
  consonant_vocab: Record<string, string>;
  vowel_vocab: Record<string, string>;
  letter_consonant_constraints: Record<string, number[]>;
  geresh_map: Record<string, string>;
  cls_token_id: number;
  sep_token_id: number;
}

/** Row-major logits for one sequence: `data[t * classes + c]`. */
export interface Logits {
  data: ArrayLike<number>;
  classes: number;
}

export interface RenikudLogits {
  consonant: Logits;
  vowel: Logits;
  stress: Logits;
}

export interface RenikudInput {
  /** NFD-normalized characters (code points); token `t` is `chars[t - 1]`. */
  chars: string[];
  /** [CLS] + one id per character + [SEP]. */
  ids: number[];
}

const STRESS_MARK = 'ˈ';
const EMPTY = '∅';

const isHebrewLetter = (char: string): boolean => char >= 'א' && char <= 'ת';
const isAlpha = (char: string | undefined): boolean => char !== undefined && /^\p{L}$/u.test(char);

export function normalizeGraphemes(text: string): string {
  return text.replace(/[׳'`´]/g, "'").replace(/[״"“”]/g, '"');
}

/**
 * The model expects unpointed text: vowel points leak into the IPA otherwise.
 * Maqaf and sof pasuq sit in the same Unicode range, so map them to plain
 * punctuation first, then drop every niqqud / cantillation mark.
 */
export function stripNikud(text: string): string {
  return text
    .replace(/\u05BE/g, '-')
    .replace(/\u05C3/g, '.')
    .replace(/\u05C0/g, ' ')
    .replace(/[\u0591-\u05C7]/g, '');
}

export function prepareInput(text: string, meta: RenikudMeta): RenikudInput {
  const chars = Array.from(normalizeGraphemes(text).normalize('NFD'));
  const unk = meta.vocab['[UNK]'] ?? 0;
  const ids = [meta.cls_token_id];
  for (const char of chars) ids.push(meta.vocab[char] ?? unk);
  ids.push(meta.sep_token_id);
  return { chars, ids };
}

function argmax(logits: Logits, token: number): number {
  const base = token * logits.classes;
  let best = 0;
  for (let c = 1; c < logits.classes; c++) {
    if (logits.data[base + c]! > logits.data[base + best]!) best = c;
  }
  return best;
}

/** For every whitespace-separated word, the token with the highest stress logit. */
function stressedTokens(chars: string[], stress: Logits): Set<number> {
  const stressed = new Set<number>();
  let best = -1;
  let bestValue = -Infinity;
  const flush = (): void => {
    if (best !== -1) stressed.add(best);
    best = -1;
    bestValue = -Infinity;
  };
  chars.forEach((char, i) => {
    if (/\s/.test(char)) {
      flush();
      return;
    }
    const token = i + 1;
    const value = stress.data[token * stress.classes + 1]!;
    if (value > bestValue) {
      best = token;
      bestValue = value;
    }
  });
  flush();
  return stressed;
}

/** Turns the model's logits for `input` into an IPA string. */
export function decodeRenikud(input: RenikudInput, logits: RenikudLogits, meta: RenikudMeta): string {
  const { chars } = input;
  const stressed = stressedTokens(chars, logits.stress);
  let result = '';

  chars.forEach((char, i) => {
    const token = i + 1;
    if (!isHebrewLetter(char)) {
      // Orthographic markers (geresh / gershayim) are not spoken; the rest passes through.
      if (char !== "'" && char !== '"') result += char;
      return;
    }

    let cid = argmax(logits.consonant, token);
    const allowed = meta.letter_consonant_constraints[char];
    if (allowed && allowed.length > 0 && !allowed.includes(cid)) {
      const base = token * logits.consonant.classes;
      cid = allowed.reduce((a, b) => (logits.consonant.data[base + b]! > logits.consonant.data[base + a]! ? b : a));
    }
    let consonant = meta.consonant_vocab[String(cid)] ?? EMPTY;
    const next = chars[i + 1];
    const geresh = meta.geresh_map[char];
    if (geresh !== undefined && next === "'") consonant = geresh;

    const vowel = meta.vowel_vocab[String(argmax(logits.vowel, token))] ?? EMPTY;
    const stress = stressed.has(token) ? STRESS_MARK : '';

    if (char === 'ח' && !isAlpha(next) && vowel === 'a') {
      // Furtive patah: a word-final ח with the vowel a is read "aχ", not "χa".
      result += `${stress}aχ`;
    } else {
      result += (consonant !== EMPTY ? consonant : '') + stress + (vowel !== EMPTY ? vowel : '');
    }
  });

  return result;
}
