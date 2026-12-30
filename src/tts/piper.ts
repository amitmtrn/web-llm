/** Piper VITS voice: phoneme string -> model input ids. Pure logic. */

export type PhonemeIdMap = Record<string, number[]>;

const BOS = '^';
const EOS = '$';
const PAD = '_';

/**
 * "^" + (phoneme, "_") for every phoneme + "$", the layout Piper voices are trained on.
 * Characters the voice does not know are skipped, and so are the three control
 * symbols if they show up inside the text.
 */
export function phonemesToIds(phonemes: string, map: PhonemeIdMap): number[] {
  const pad = map[PAD] ?? [];
  const ids = [...(map[BOS] ?? [])];
  for (const char of phonemes) {
    if (char === BOS || char === EOS || char === PAD) continue;
    const mapped = map[char];
    if (mapped) ids.push(...mapped, ...pad);
  }
  ids.push(...(map[EOS] ?? []));
  return ids;
}

/** Whether `phonemes` holds at least one sound (not just spaces and punctuation). */
export function hasSpeech(phonemes: string, map: PhonemeIdMap): boolean {
  for (const char of phonemes) {
    if (map[char] && /\p{L}/u.test(char) && !'ˈˌːˑ'.includes(char)) return true;
  }
  return false;
}

/**
 * The Hebrew G2P passes non-Hebrew characters through untouched. Digits and a few
 * symbols exist in the voice's phoneme table with other meanings, so they must not
 * reach it as if they were phonemes.
 */
export function sanitizeHebrewIpa(ipa: string): string {
  return ipa.replace(/[0-9#X↑↓]/g, '');
}
