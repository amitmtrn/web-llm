/**
 * Text preparation for speech: cleaning chat text, splitting it into sentences
 * and splitting sentences into Hebrew / English runs. Pure logic.
 */

const EMOJI = /[\p{Extended_Pictographic}\u{1F1E6}-\u{1F1FF}\u{1F3FB}-\u{1F3FF}\u{FE0E}\u{FE0F}\u{200D}\u{20E3}]/gu;

/** Strips markdown and emoji from a chat message, leaving what should be read aloud. */
export function cleanForSpeech(text: string): string {
  return (
    text
      .replace(/\r\n?/g, '\n')
      // Fenced code blocks are not read; a fence that never closes loses only its marker.
      .replace(/```[^\n]*\n[\s\S]*?```/g, '\n')
      .replace(/```[^\n]*/g, '\n')
      // Images and links keep their text.
      .replace(/!?\[([^\]]*)\]\([^)]*\)/g, '$1')
      .replace(/<https?:\/\/[^>\s]+>/g, ' ')
      .replace(/https?:\/\/\S+/g, ' ')
      .replace(/<\/?[a-zA-Z][^>]*>/g, ' ')
      // Inline code keeps its content.
      .replace(/`([^`\n]*)`/g, '$1')
      .replace(/`/g, '')
      // Line-level markers: horizontal rules, headings, quotes, bullets, table rows.
      .replace(/^[ \t]*([-*_])(?:[ \t]*\1){2,}[ \t]*$/gm, '')
      .replace(/^[ \t]*#{1,6}[ \t]*/gm, '')
      .replace(/^[ \t]*(?:>[ \t]?)+/gm, '')
      .replace(/^[ \t]*[-*+•][ \t]+/gm, '')
      .replace(/^[ \t]*\|?[ \t]*:?-{2,}:?[ \t]*(?:\|[ \t]*:?-{2,}:?[ \t]*)*\|?[ \t]*$/gm, '')
      .replace(/\|/g, ' ')
      // Emphasis markers.
      .replace(/\*+|~~+/g, '')
      .replace(/_+/g, ' ')
      .replace(/#/g, ' ')
      .replace(EMOJI, '')
      .replace(/[ \t\u00A0]+/g, ' ')
      .replace(/ ?\n ?/g, '\n')
      .replace(/\n{2,}/g, '\n')
      .trim()
  );
}

export interface SplitOptions {
  /** Longest chunk handed to the synthesizer. */
  maxLength?: number;
  /** Chunks shorter than this are merged into a neighbour when it fits. */
  minLength?: number;
}

const HAS_SPEECH = /[\p{L}\p{N}]/u;
/** One sentence: up to closing punctuation (. ! ? … sof pasuq, or : ;) that is followed by a space. */
const SENTENCE = /[^]*?(?:[.!?…\u05C3]+["'”’)\]]*|[:;])(?=\s|$)|[^]+$/g;

/** Packs `pieces` greedily into chunks of at most `maxLength`, joined by a space. */
function pack(pieces: string[], maxLength: number): string[] {
  const out: string[] = [];
  let current = '';
  for (const piece of pieces) {
    if (current === '') current = piece;
    else if (current.length + 1 + piece.length <= maxLength) current += ` ${piece}`;
    else {
      out.push(current);
      current = piece;
    }
  }
  if (current !== '') out.push(current);
  return out;
}

function splitLong(sentence: string, maxLength: number): string[] {
  if (sentence.length <= maxLength) return [sentence];
  // (No lookbehind here: older Safari cannot parse it.)
  const clauses = (sentence.match(/[^,،、]+[,،、]*\s*/g) ?? [sentence]).map((c) => c.trim()).filter((c) => c !== '');
  const words = clauses.flatMap((clause) => (clause.length <= maxLength ? [clause] : pack(clause.split(/\s+/), maxLength)));
  // A single "word" longer than the limit is cut hard; it cannot be spoken sensibly anyway.
  const bounded = words.flatMap((w) => (w.length <= maxLength ? [w] : (w.match(new RegExp(`.{1,${maxLength}}`, 'gu')) ?? [])));
  return pack(bounded, maxLength);
}

/**
 * Splits text into chunks to synthesize one by one. Breaks on sentence punctuation
 * and newlines, splits over-long sentences on commas (then spaces) and merges tiny
 * fragments ("1.", "כן.") into a neighbour.
 */
export function splitSentences(text: string, options: SplitOptions = {}): string[] {
  const maxLength = options.maxLength ?? 200;
  const minLength = options.minLength ?? 20;

  const sentences: string[] = [];
  for (const line of text.split('\n')) {
    for (const match of line.match(SENTENCE) ?? []) {
      const sentence = match.trim();
      if (sentence !== '' && HAS_SPEECH.test(sentence)) sentences.push(...splitLong(sentence, maxLength));
    }
  }

  const merged: string[] = [];
  for (const sentence of sentences) {
    const prev = merged[merged.length - 1];
    if (prev !== undefined && prev.length < minLength && prev.length + 1 + sentence.length <= maxLength) {
      merged[merged.length - 1] = `${prev} ${sentence}`;
    } else {
      merged.push(sentence);
    }
  }
  // A tiny tail joins the chunk before it.
  if (merged.length > 1) {
    const tail = merged[merged.length - 1]!;
    const before = merged[merged.length - 2]!;
    if (tail.length < minLength && before.length + 1 + tail.length <= maxLength) {
      merged.splice(merged.length - 2, 2, `${before} ${tail}`);
    }
  }
  return merged;
}

export type Script = 'he' | 'en';

export interface ScriptRun {
  lang: Script;
  text: string;
}

const HEBREW_LETTER = /[\u05D0-\u05EA\u05F0-\u05F2\uFB1D-\uFB4F]/;
const LATIN_LETTER = /[A-Za-z\u00C0-\u024F]/;

export function scriptOf(char: string): Script | null {
  if (HEBREW_LETTER.test(char)) return 'he';
  if (LATIN_LETTER.test(char)) return 'en';
  return null;
}

/**
 * Splits text into runs of Hebrew and Latin script. Neutral characters (spaces,
 * punctuation, digits) stay with the run they follow; leading ones join the first
 * run. Text without any letter is treated as Hebrew.
 */
export function splitScriptRuns(text: string): ScriptRun[] {
  const runs: ScriptRun[] = [];
  let current: ScriptRun | null = null;
  let leading = '';
  for (const char of text) {
    const script = scriptOf(char);
    if (script === null) {
      if (current) current.text += char;
      else leading += char;
    } else if (current && current.lang === script) {
      current.text += char;
    } else {
      current = { lang: script, text: leading + char };
      leading = '';
      runs.push(current);
    }
  }
  if (!current && leading !== '') runs.push({ lang: 'he', text: leading });
  return runs;
}
