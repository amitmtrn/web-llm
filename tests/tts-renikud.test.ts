import { describe, expect, it } from 'vitest';
import {
  decodeRenikud,
  normalizeGraphemes,
  prepareInput,
  stripNikud,
  type RenikudLogits,
  type RenikudMeta,
} from '../src/tts/renikud';
import metaJson from '../src/tts/renikud-meta.json';

const meta: RenikudMeta = metaJson;
const CONSONANTS = 25;
const VOWELS = 6;

const idOf = (table: Record<string, string>, symbol: string): number => {
  const entry = Object.entries(table).find(([, value]) => value === symbol);
  if (!entry) throw new Error(`no ${symbol}`);
  return Number(entry[0]);
};

/** What the model "predicts" for one character: consonant, vowel, stress logit, extra consonant logits. */
type Prediction = [consonant: string, vowel: string, stress?: number, consonantLogits?: Record<string, number>];

/** Builds fixed logits ([CLS] + characters + [SEP]) from per-character predictions. */
function fakeLogits(predictions: Prediction[]): RenikudLogits {
  const tokens = predictions.length + 2;
  const consonant = new Float32Array(tokens * CONSONANTS).fill(-5);
  const vowel = new Float32Array(tokens * VOWELS).fill(-5);
  const stress = new Float32Array(tokens * 2).fill(-5);
  predictions.forEach(([c, v, s = -5, extra = {}], i) => {
    const t = i + 1;
    consonant[t * CONSONANTS + idOf(meta.consonant_vocab, c)] = 5;
    for (const [symbol, value] of Object.entries(extra)) consonant[t * CONSONANTS + idOf(meta.consonant_vocab, symbol)] = value;
    vowel[t * VOWELS + idOf(meta.vowel_vocab, v)] = 5;
    stress[t * 2 + 1] = s;
  });
  return {
    consonant: { data: consonant, classes: CONSONANTS },
    vowel: { data: vowel, classes: VOWELS },
    stress: { data: stress, classes: 2 },
  };
}

const decode = (text: string, predictions: Prediction[]): string => {
  const input = prepareInput(text, meta);
  expect(predictions).toHaveLength(input.chars.length);
  return decodeRenikud(input, fakeLogits(predictions), meta);
};

const NONE: Prediction = ['∅', '∅'];

describe('bundled metadata', () => {
  it('has the tables the decoder needs', () => {
    expect(meta.cls_token_id).toBe(1);
    expect(meta.sep_token_id).toBe(2);
    expect(Object.keys(meta.consonant_vocab)).toHaveLength(CONSONANTS);
    expect(Object.keys(meta.vowel_vocab)).toHaveLength(VOWELS);
    expect(Object.keys(meta.letter_consonant_constraints)).toHaveLength(27); // 22 letters + 5 finals
    expect(meta.geresh_map['ג']).toBe('dʒ');
  });
});

describe('normalizeGraphemes / stripNikud', () => {
  it('unifies apostrophes and quotes', () => {
    expect(normalizeGraphemes('ג׳ירפה צ`יפס ז´אנר')).toBe("ג'ירפה צ'יפס ז'אנר");
    expect(normalizeGraphemes('צה״ל “כן”')).toBe('צה"ל "כן"');
  });

  it('removes vowel points and cantillation, keeping the letters', () => {
    expect(stripNikud('מְדַבְּרִים עִבְרִית')).toBe('מדברים עברית');
    expect(stripNikud('שָׁלוֹם')).toBe('שלום');
    expect(stripNikud('בְּרֵאשִׁ֖ית')).toBe('בראשית');
  });

  it('turns maqaf and sof pasuq into plain punctuation', () => {
    expect(stripNikud('בית־ספר׃')).toBe('בית-ספר.');
  });
});

describe('prepareInput', () => {
  it('tokenizes character by character between [CLS] and [SEP]', () => {
    const { chars, ids } = prepareInput('שלום', meta);
    expect(chars).toEqual(['ש', 'ל', 'ו', 'ם']);
    expect(ids).toEqual([1, meta.vocab['ש'], meta.vocab['ל'], meta.vocab['ו'], meta.vocab['ם'], 2]);
  });

  it('maps unknown characters to [UNK] and normalizes quotes first', () => {
    const { chars, ids } = prepareInput('א׳Q', meta);
    expect(chars).toEqual(['א', "'", 'Q']);
    expect(ids).toEqual([1, meta.vocab['א'], meta.vocab["'"], meta.vocab['[UNK]'], 2]);
  });

  it('decomposes to NFD so every token is one code point', () => {
    const { chars, ids } = prepareInput('é', meta);
    expect(chars).toEqual(['e', '\u0301']);
    expect(ids).toHaveLength(4);
  });
});

describe('decodeRenikud', () => {
  it('assembles consonant + stress + vowel per letter', () => {
    expect(decode('שלום', [['ʃ', 'a'], ['l', 'o', 3], NONE, ['m', '∅']])).toBe('ʃalˈom');
  });

  it('stresses exactly one token per word and passes spaces and punctuation through', () => {
    const ipa = decode('שלום, עולם!', [
      ['ʃ', 'a', 0],
      ['l', 'o', 4],
      ['∅', '∅', 1],
      ['m', '∅', 2],
      NONE, // ","
      NONE, // " "
      ['ʔ', 'o', 1],
      ['∅', '∅', 0],
      ['l', 'a', 2],
      ['m', '∅', -1],
      NONE, // "!"
    ]);
    expect(ipa).toBe('ʃalˈom, ʔolˈam!');
    expect(ipa.match(/ˈ/g)).toHaveLength(2);
  });

  it('gives every word a stress even when all stress logits are negative', () => {
    expect(decode('על', [['ʔ', 'a', -2], ['l', '∅', -9]])).toBe('ʔˈal');
  });

  it('forces the consonant into the set the letter allows', () => {
    // The raw argmax "b" is impossible for ש: fall back to its best allowed sound.
    expect(decode('ש', [['b', 'e', 1, { ʃ: 1, s: 2 }]])).toBe('sˈe');
    expect(decode('ש', [['b', 'e', 1, { ʃ: 3, s: 2 }]])).toBe('ʃˈe');
    // An allowed prediction is kept as is.
    expect(decode('ב', [['v', 'a', 1, { b: 4 }]])).toBe('vˈa');
  });

  it('applies the geresh rule and drops the geresh itself', () => {
    expect(decode("ג'יפ", [['ɡ', 'i', 1], NONE, NONE, ['p', '∅']])).toBe('dʒˈip');
    expect(decode('צ׳יפ', [['ts', 'i', 1], NONE, NONE, ['p', '∅']])).toBe('tʃˈip');
    // Without a geresh the predicted consonant stands.
    expect(decode('גיפ', [['ɡ', 'i', 1], NONE, ['p', '∅']])).toBe('ɡˈip');
  });

  it('drops gershayim inside acronyms', () => {
    expect(decode('צה"ל', [['ts', 'a', 0], ['h', 'a', 2], NONE, ['l', '∅']])).toBe('tsahˈal');
  });

  it('reads a word-final ח with the vowel a as furtive patah', () => {
    expect(decode('רוח', [['ʁ', 'u', 2], NONE, ['χ', 'a']])).toBe('ʁˈuaχ');
    expect(decode('רוח', [['ʁ', 'u'], NONE, ['χ', 'a', 2]])).toBe('ʁuˈaχ');
    expect(decode('רוח.', [['ʁ', 'u', 2], NONE, ['χ', 'a'], NONE])).toBe('ʁˈuaχ.');
    // Not word-final, or another vowel: the regular order.
    expect(decode('חם', [['χ', 'a', 2], ['m', '∅']])).toBe('χˈam');
    expect(decode('רוח', [['ʁ', 'u', 2], NONE, ['χ', 'e']])).toBe('ʁˈuχe');
  });

  it('passes non-Hebrew characters through unchanged', () => {
    expect(decode('a1 ?', [NONE, NONE, NONE, NONE])).toBe('a1 ?');
  });

  it('returns an empty string for empty input', () => {
    expect(decode('', [])).toBe('');
  });
});
