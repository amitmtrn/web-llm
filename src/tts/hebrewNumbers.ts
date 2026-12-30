/**
 * Hebrew number-to-words for text-to-speech. The Hebrew G2P model does not read
 * digits, so numbers inside Hebrew text are spelled out first. Pure logic.
 *
 * Cardinals use the counting (feminine) form, which is how bare numbers are read
 * aloud: "שלוש", "עשרים ואחת". Multipliers of אלף / מיליון / מיליארד are masculine.
 */

const ZERO = 'אפס';
const UNITS_F = ['', 'אחת', 'שתיים', 'שלוש', 'ארבע', 'חמש', 'שש', 'שבע', 'שמונה', 'תשע'];
const UNITS_M = ['', 'אחד', 'שניים', 'שלושה', 'ארבעה', 'חמישה', 'שישה', 'שבעה', 'שמונה', 'תשעה'];
const TEENS_F = [
  'עשר',
  'אחת עשרה',
  'שתים עשרה',
  'שלוש עשרה',
  'ארבע עשרה',
  'חמש עשרה',
  'שש עשרה',
  'שבע עשרה',
  'שמונה עשרה',
  'תשע עשרה',
];
const TEENS_M = [
  'עשרה',
  'אחד עשר',
  'שנים עשר',
  'שלושה עשר',
  'ארבעה עשר',
  'חמישה עשר',
  'שישה עשר',
  'שבעה עשר',
  'שמונה עשר',
  'תשעה עשר',
];
const TENS = ['', '', 'עשרים', 'שלושים', 'ארבעים', 'חמישים', 'שישים', 'שבעים', 'שמונים', 'תשעים'];
const HUNDREDS = [
  '',
  'מאה',
  'מאתיים',
  'שלוש מאות',
  'ארבע מאות',
  'חמש מאות',
  'שש מאות',
  'שבע מאות',
  'שמונה מאות',
  'תשע מאות',
];
/** 1000..10000 have their own construct forms. */
const THOUSANDS = [
  '',
  'אלף',
  'אלפיים',
  'שלושת אלפים',
  'ארבעת אלפים',
  'חמשת אלפים',
  'ששת אלפים',
  'שבעת אלפים',
  'שמונת אלפים',
  'תשעת אלפים',
  'עשרת אלפים',
];

/** The spoken parts of 1..999, largest first, without any "ו". */
function partsBelowThousand(n: number, masculine: boolean): string[] {
  const parts: string[] = [];
  const hundreds = Math.floor(n / 100);
  const rest = n % 100;
  if (hundreds > 0) parts.push(HUNDREDS[hundreds]!);
  if (rest >= 10 && rest < 20) {
    parts.push((masculine ? TEENS_M : TEENS_F)[rest - 10]!);
  } else {
    const tens = Math.floor(rest / 10);
    const units = rest % 10;
    if (tens > 0) parts.push(TENS[tens]!);
    if (units > 0) parts.push((masculine ? UNITS_M : UNITS_F)[units]!);
  }
  return parts;
}

/** Joins parts, putting "ו" (and) before the last one: [מאה, עשרים, חמש] -> "מאה עשרים וחמש". */
function joinWithAnd(parts: string[]): string {
  if (parts.length < 2) return parts.join('');
  const last = parts[parts.length - 1]!;
  // A part that already carries its own "ו" (e.g. "עשרים ואחד אלף") does not get a second one.
  const joined = / ו/.test(last) ? last : `ו${last}`;
  return [...parts.slice(0, -1), joined].join(' ');
}

/** "מיליון", "שני מיליון", "עשרים ואחד מיליון". */
function scaled(count: number, word: string): string {
  if (count === 1) return word;
  if (count === 2) return `שני ${word}`;
  return `${joinWithAnd(partsBelowThousand(count, true))} ${word}`;
}

const MAX_CARDINAL = 999_999_999_999;

/** A non-negative integer in Hebrew words. Above 999 billion it is read digit by digit. */
export function hebrewCardinal(value: number): string {
  if (!Number.isSafeInteger(value) || value < 0) return '';
  if (value === 0) return ZERO;
  if (value > MAX_CARDINAL) return hebrewDigits(String(value));

  const billions = Math.floor(value / 1e9);
  const millions = Math.floor(value / 1e6) % 1000;
  const thousands = Math.floor(value / 1e3) % 1000;
  const rest = value % 1000;

  const parts: string[] = [];
  if (billions > 0) parts.push(scaled(billions, 'מיליארד'));
  if (millions > 0) parts.push(scaled(millions, 'מיליון'));
  if (thousands > 0) {
    parts.push(thousands <= 10 ? THOUSANDS[thousands]! : `${joinWithAnd(partsBelowThousand(thousands, true))} אלף`);
  }
  parts.push(...partsBelowThousand(rest, false));
  return joinWithAnd(parts);
}

/** Reads a digit string one digit at a time: "007" -> "אפס אפס שבע". */
export function hebrewDigits(digits: string): string {
  return Array.from(digits.replace(/\D/g, ''))
    .map((d) => (d === '0' ? ZERO : UNITS_F[Number(d)]!))
    .join(' ');
}

const SYMBOL_WORDS: Record<string, string> = {
  '₪': 'שקלים',
  $: 'דולר',
  '€': 'אירו',
  '+': 'פלוס',
  '=': 'שווה',
  '%': 'אחוז',
};

function spellNumber(integer: string, fraction: string | undefined): string {
  const digits = integer.replace(/,/g, '');
  // Leading zeros (phone numbers, codes) and huge numbers are read digit by digit.
  const whole =
    (digits.length > 1 && digits.startsWith('0')) || digits.length > 12 ? hebrewDigits(digits) : hebrewCardinal(Number(digits));
  return fraction === undefined ? whole : `${whole} נקודה ${hebrewDigits(fraction)}`;
}

/**
 * Replaces every number in a piece of Hebrew text with Hebrew words:
 * integers, "1,234"-style grouping, decimals ("3.5" -> "שלוש נקודה חמש") and percent.
 * A few stand-alone symbols (₪ $ € + =) are spelled out too. No digit survives.
 */
export function verbalizeHebrewNumbers(text: string): string {
  const spelled = text.replace(
    /(\d{1,3}(?:,\d{3})+(?!\d)|\d+)(?:\.(\d+))?(\s?%)?/g,
    (_match, integer: string, fraction: string | undefined, percent: string | undefined, offset: number, whole: string) => {
      let words = spellNumber(integer, fraction);
      if (percent !== undefined) words += ` ${SYMBOL_WORDS['%']}`;
      const after = whole[offset + _match.length];
      // "5ק"מ" must not glue the number word to the following letter.
      return after !== undefined && /\p{L}/u.test(after) ? `${words} ` : words;
    },
  );
  return spelled.replace(/[₪$€+=%]/g, (symbol) => ` ${SYMBOL_WORDS[symbol]} `).replace(/ {2,}/g, ' ');
}
