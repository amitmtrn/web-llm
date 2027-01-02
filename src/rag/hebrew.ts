/**
 * Hebrew text normalization for lexical search. A typed copy of the evaluated
 * web-llm-rag/lib/hebrew.mjs: behavior must stay identical (tests/rag-retrieval.test.ts).
 */

const STOPWORDS = new Set(
  ('של על את עם אל מן בין לבין או אם כי גם רק לא כן אך אבל אלא כל זה זו זאת אלה אלו הוא היא הם הן ' +
    'יש אין היה היו להיות יותר מאוד כך לכן כאשר אשר כמו לפי ידי תוך בתוך אחד אחת ' +
    'מה מהו מהי מהם מהן מי איך כיצד מדוע למה האם איזה איזו אילו מתי היכן כמה ' +
    'הסבר הסבירו תאר תארו השווה השוו הבחן פרט ציין הצג תן ' +
    'לעומת בניגוד באופן בכך לכך מכך שלו שלה שלהם אותו אותה אותם ביניהם שני שתי').split(' '),
);

/**
 * Prefix stacks in grammatical order: ו, then ש/כש/מש, then ב/ל/כ/מ, then ה.
 * Matching a stack is not enough to strip it; see makeStemmer.
 */
const PREFIX_STACK = /^ו?(?:כש|מש|ש)?[בלכמ]?ה?$/;
const MIN_REMAINDER = 3;
/** Common words whose first letter is part of the root although the rest is also a word. */
const PROTECTED = new Set([
  'בחירות', 'משקעים', 'מפלגות', 'לאומי', 'מקור', 'משפט', 'משפטי', 'כבוד', 'מעבר', 'הכרה',
  'משנים', 'מחייבת', 'בקשה', 'להבין', 'משמש', 'מסמך', 'מדבר']);

/**
 * How common the rest must be, relative to the full form, to strip a single letter. ה and ו
 * are nearly always prefixes; an initial מ usually belongs to the word (משמש is not "from sun").
 */
const MIN_DF_RATIO: Readonly<Record<string, number>> = { ה: 0.1, ו: 0.1, ב: 0.2, ל: 0.2, ש: 0.2, כ: 0.5, מ: 3 };

/** Words with niqqud and punctuation removed. A maqaf or hyphen splits words; ח"כ -> חכ. */
export function tokenize(text: string): string[] {
  return text
    .normalize('NFKD')
    .replace(/[\u05BE\-–—/]/g, ' ')
    .replace(/[\u0591-\u05C7\u0300-\u036F]/g, '')
    .replace(/['"׳״’‘”“`]/g, '')
    .toLowerCase()
    .split(/[^\p{L}\p{N}]+/u)
    .filter(Boolean);
}

/**
 * A prefix is stripped only when the rest is a word of its own in the corpus, and is not
 * much rarer than the full form (שלטון never becomes לטון). Repeats until nothing changes, so
 * every form of a word ends at the same stem (ושהכנסת -> הכנסת -> כנסת). `df` maps word -> document frequency.
 */
export function makeStemmer(df: ReadonlyMap<string, number>): (word: string) => string {
  const strip = (word: string): string => {
    if (PROTECTED.has(word) || !/^[א-ת]+$/.test(word)) return word;
    if (word[0] === 'ה' && PROTECTED.has(word.slice(1))) return word.slice(1);
    const own = df.get(word) ?? 0;
    let best = word;
    let bestDf = 0;
    for (let n = 1; n <= 5 && word.length - n >= MIN_REMAINDER; n++) {
      const prefix = word.slice(0, n);
      if (!PREFIX_STACK.test(prefix)) continue;
      const rest = word.slice(n);
      const restDf = df.get(rest) ?? 0;
      const ratio = MIN_DF_RATIO[prefix] ?? 0.1;
      if (restDf > bestDf && restDf >= ratio * own) {
        best = rest;
        bestDf = restDf;
      }
    }
    return best;
  };
  return (word) => {
    let current = word;
    for (let next = strip(current); next !== current; next = strip(current)) current = next;
    return current;
  };
}

export const isStopword = (word: string): boolean => STOPWORDS.has(word);
