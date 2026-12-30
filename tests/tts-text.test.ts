import { describe, expect, it } from 'vitest';
import { cleanForSpeech, scriptOf, splitScriptRuns, splitSentences } from '../src/tts/text';

describe('cleanForSpeech', () => {
  it('strips emphasis, headings and bullets', () => {
    expect(cleanForSpeech('# כותרת\n\n**שלום** *עולם* ו__עוד__')).toBe('כותרת\nשלום עולם ו עוד');
    expect(cleanForSpeech('- one\n* two\n+ three\n• four')).toBe('one\ntwo\nthree\nfour');
    expect(cleanForSpeech('> quoted ~~gone~~ text')).toBe('quoted gone text');
  });

  it('keeps inline code content and drops fenced code blocks', () => {
    expect(cleanForSpeech('Run `npm test` now')).toBe('Run npm test now');
    expect(cleanForSpeech('before\n```ts\nconst x = 1;\n```\nafter')).toBe('before\nafter');
    expect(cleanForSpeech('before\n```ts\nnever closed')).toBe('before\nnever closed');
  });

  it('keeps link text and drops URLs', () => {
    expect(cleanForSpeech('See [the docs](https://example.com/a?b=1) and ![logo](x.png).')).toBe('See the docs and logo.');
    expect(cleanForSpeech('visit https://example.com/page today')).toBe('visit today');
  });

  it('strips emoji, including flags, skin tones and joined sequences', () => {
    expect(cleanForSpeech('שלום 👋🏽 עולם 🇮🇱 👨‍👩‍👧 ✅!')).toBe('שלום עולם !');
    expect(cleanForSpeech('3 © 2024')).toBe('3 2024');
  });

  it('removes horizontal rules and table syntax', () => {
    expect(cleanForSpeech('a\n---\nb')).toBe('a\nb');
    expect(cleanForSpeech('| שם | גיל |\n|---|---|\n| דן | 30 |')).toBe('שם גיל\nדן 30');
  });

  it('leaves plain text and numbers alone', () => {
    expect(cleanForSpeech('  המחיר 3.5 שקלים, 50% הנחה.  ')).toBe('המחיר 3.5 שקלים, 50% הנחה.');
    expect(cleanForSpeech('')).toBe('');
  });
});

describe('splitSentences', () => {
  const split = (text: string, maxLength = 200, minLength = 0): string[] => splitSentences(text, { maxLength, minLength });

  it('splits on sentence punctuation followed by a space', () => {
    expect(split('שלום עולם. מה שלומך? טוב מאוד! כן')).toEqual(['שלום עולם.', 'מה שלומך?', 'טוב מאוד!', 'כן']);
    expect(split('first: second; third')).toEqual(['first:', 'second;', 'third']);
  });

  it('splits on newlines and the Hebrew sof pasuq', () => {
    expect(split('שורה אחת\nשורה שתיים')).toEqual(['שורה אחת', 'שורה שתיים']);
    expect(split('בראשית ברא׃ ויאמר אלהים')).toEqual(['בראשית ברא׃', 'ויאמר אלהים']);
  });

  it('does not split inside numbers, times or domains', () => {
    expect(split('המחיר 3.5 שקלים בשעה 10:30 באתר example.com היום.')).toEqual([
      'המחיר 3.5 שקלים בשעה 10:30 באתר example.com היום.',
    ]);
  });

  it('keeps closing quotes with their sentence and drops punctuation-only pieces', () => {
    expect(split('הוא אמר "שלום." ואז הלך. ... !')).toEqual(['הוא אמר "שלום."', 'ואז הלך.']);
  });

  it('merges tiny fragments into the next chunk', () => {
    expect(splitSentences('1. פריט ראשון ברשימה שלנו. 2. פריט שני ברשימה שלנו.')).toEqual([
      '1. פריט ראשון ברשימה שלנו.',
      '2. פריט שני ברשימה שלנו.',
    ]);
    expect(splitSentences('זה משפט ארוך מספיק כדי לעמוד לבד. כן.')).toEqual(['זה משפט ארוך מספיק כדי לעמוד לבד. כן.']);
  });

  it('splits long sentences on commas, then on spaces, within the limit', () => {
    const long = 'אחת שתיים שלוש, ארבע חמש שש, שבע שמונה תשע, עשר אחת עשרה';
    const chunks = split(long, 30);
    expect(chunks).toEqual(['אחת שתיים שלוש, ארבע חמש שש,', 'שבע שמונה תשע, עשר אחת עשרה']);
    const noCommas = split('מילה '.repeat(40).trim(), 50);
    expect(noCommas.length).toBeGreaterThan(1);
    for (const chunk of noCommas) expect(chunk.length).toBeLessThanOrEqual(50);
    expect(noCommas.join(' ')).toBe('מילה '.repeat(40).trim());
  });

  it('never exceeds the limit, even for one endless word', () => {
    for (const chunk of split('א'.repeat(450), 200)) expect(chunk.length).toBeLessThanOrEqual(200);
    expect(split('א'.repeat(450), 200).join('')).toBe('א'.repeat(450));
  });

  it('defaults to chunks of at most 200 characters', () => {
    const text = Array.from({ length: 30 }, (_, i) => `זה משפט מספר ${i}, והוא ארוך למדי`).join(' ');
    const chunks = splitSentences(text);
    expect(chunks.length).toBeGreaterThan(1);
    for (const chunk of chunks) expect(chunk.length).toBeLessThanOrEqual(200);
  });

  it('returns nothing for empty or symbol-only text', () => {
    expect(splitSentences('')).toEqual([]);
    expect(splitSentences(' \n ... \n')).toEqual([]);
  });
});

describe('splitScriptRuns', () => {
  it('classifies characters', () => {
    expect(scriptOf('ש')).toBe('he');
    expect(scriptOf('G')).toBe('en');
    expect(scriptOf('é')).toBe('en');
    expect(scriptOf('3')).toBeNull();
    expect(scriptOf(' ')).toBeNull();
    expect(scriptOf('\u05B0')).toBeNull(); // niqqud stays with its Hebrew run
  });

  it('splits mixed Hebrew / English text, neutral characters following their run', () => {
    expect(splitScriptRuns('המודל Gemma 3 של Google קטן מאוד, רק 270 מיליון פרמטרים.')).toEqual([
      { lang: 'he', text: 'המודל ' },
      { lang: 'en', text: 'Gemma 3 ' },
      { lang: 'he', text: 'של ' },
      { lang: 'en', text: 'Google ' },
      { lang: 'he', text: 'קטן מאוד, רק 270 מיליון פרמטרים.' },
    ]);
  });

  it('keeps single-script text in one run', () => {
    expect(splitScriptRuns('שלום עולם!')).toEqual([{ lang: 'he', text: 'שלום עולם!' }]);
    expect(splitScriptRuns("Hello, it's 5 o'clock.")).toEqual([{ lang: 'en', text: "Hello, it's 5 o'clock." }]);
    expect(splitScriptRuns('מְדַבְּרִים')).toEqual([{ lang: 'he', text: 'מְדַבְּרִים' }]);
  });

  it('attaches leading neutral characters to the first run', () => {
    expect(splitScriptRuns('"Hello" שלום')).toEqual([
      { lang: 'en', text: '"Hello" ' },
      { lang: 'he', text: 'שלום' },
    ]);
  });

  it('treats letterless text as Hebrew and empty text as nothing', () => {
    expect(splitScriptRuns('270')).toEqual([{ lang: 'he', text: '270' }]);
    expect(splitScriptRuns('')).toEqual([]);
  });

  it('loses no characters', () => {
    const text = '1) שלום world, מה nishma? 42%';
    expect(splitScriptRuns(text).map((run) => run.text).join('')).toBe(text);
  });
});
