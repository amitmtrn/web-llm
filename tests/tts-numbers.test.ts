import { describe, expect, it } from 'vitest';
import { hebrewCardinal, hebrewDigits, verbalizeHebrewNumbers } from '../src/tts/hebrewNumbers';

describe('hebrewCardinal', () => {
  it.each([
    [0, 'אפס'],
    [1, 'אחת'],
    [2, 'שתיים'],
    [9, 'תשע'],
    [10, 'עשר'],
    [11, 'אחת עשרה'],
    [12, 'שתים עשרה'],
    [19, 'תשע עשרה'],
    [20, 'עשרים'],
    [21, 'עשרים ואחת'],
    [99, 'תשעים ותשע'],
    [100, 'מאה'],
    [101, 'מאה ואחת'],
    [111, 'מאה ואחת עשרה'],
    [120, 'מאה ועשרים'],
    [125, 'מאה עשרים וחמש'],
    [200, 'מאתיים'],
    [270, 'מאתיים ושבעים'],
    [999, 'תשע מאות תשעים ותשע'],
  ])('%i -> %s', (value, words) => {
    expect(hebrewCardinal(value)).toBe(words);
  });

  it.each([
    [1000, 'אלף'],
    [1005, 'אלף וחמש'],
    [1234, 'אלף מאתיים שלושים וארבע'],
    [1500, 'אלף וחמש מאות'],
    [2000, 'אלפיים'],
    [2024, 'אלפיים עשרים וארבע'],
    [3000, 'שלושת אלפים'],
    [10000, 'עשרת אלפים'],
    [11000, 'אחד עשר אלף'],
    [12000, 'שנים עשר אלף'],
    [21500, 'עשרים ואחד אלף וחמש מאות'],
    [100000, 'מאה אלף'],
    [250000, 'מאתיים וחמישים אלף'],
  ])('thousands: %i -> %s', (value, words) => {
    expect(hebrewCardinal(value)).toBe(words);
  });

  it.each([
    [1_000_000, 'מיליון'],
    [2_000_000, 'שני מיליון'],
    [3_000_000, 'שלושה מיליון'],
    [1_002_000, 'מיליון ואלפיים'],
    [270_000_000, 'מאתיים ושבעים מיליון'],
    [1_000_000_000, 'מיליארד'],
    [2_500_000_000, 'שני מיליארד וחמש מאות מיליון'],
    [8_000_000_001, 'שמונה מיליארד ואחת'],
  ])('millions and billions: %i -> %s', (value, words) => {
    expect(hebrewCardinal(value)).toBe(words);
  });

  it('reads numbers beyond 999 billion digit by digit, and rejects non-integers', () => {
    expect(hebrewCardinal(1_000_000_000_000)).toBe(hebrewDigits('1000000000000'));
    expect(hebrewCardinal(-1)).toBe('');
    expect(hebrewCardinal(1.5)).toBe('');
  });
});

describe('verbalizeHebrewNumbers', () => {
  it('spells out integers inside a sentence', () => {
    expect(verbalizeHebrewNumbers('קטן מאוד, רק 270 מיליון פרמטרים.')).toBe('קטן מאוד, רק מאתיים ושבעים מיליון פרמטרים.');
    expect(verbalizeHebrewNumbers('בשנת 2024')).toBe('בשנת אלפיים עשרים וארבע');
  });

  it('reads decimals with "נקודה" and the fraction digit by digit', () => {
    expect(verbalizeHebrewNumbers('3.5')).toBe('שלוש נקודה חמש');
    expect(verbalizeHebrewNumbers('גרסה 0.25 יצאה')).toBe('גרסה אפס נקודה שתיים חמש יצאה');
    // A full stop after a number is punctuation, not a decimal point.
    expect(verbalizeHebrewNumbers('יש לי 3. ועוד')).toBe('יש לי שלוש. ועוד');
  });

  it('reads percent', () => {
    expect(verbalizeHebrewNumbers('50% הנחה')).toBe('חמישים אחוז הנחה');
    expect(verbalizeHebrewNumbers('עלייה של 3.5 %')).toBe('עלייה של שלוש נקודה חמש אחוז');
  });

  it('understands thousands separators', () => {
    expect(verbalizeHebrewNumbers('1,234 איש')).toBe('אלף מאתיים שלושים וארבע איש');
    expect(verbalizeHebrewNumbers('1,000,000')).toBe('מיליון');
    // Not a grouped number: a list of two numbers.
    expect(verbalizeHebrewNumbers('1,2')).toBe('אחת,שתיים');
  });

  it('reads leading-zero and very long numbers digit by digit', () => {
    expect(verbalizeHebrewNumbers('007')).toBe('אפס אפס שבע');
    expect(verbalizeHebrewNumbers('1234567890123')).toBe(hebrewDigits('1234567890123'));
  });

  it('separates a number from a following letter and spells common symbols', () => {
    expect(verbalizeHebrewNumbers('5ק"מ')).toBe('חמש ק"מ');
    expect(verbalizeHebrewNumbers('ב-5 בבוקר')).toBe('ב-חמש בבוקר');
    expect(verbalizeHebrewNumbers('2+2=4')).toBe('שתיים פלוס שתיים שווה ארבע');
    expect(verbalizeHebrewNumbers('100₪')).toBe('מאה שקלים ');
  });

  it('leaves no digit behind and does not touch text without numbers', () => {
    expect(verbalizeHebrewNumbers('טלפון 03-5551234, שלוחה 12, 99.9% זמינות, 1,000,000₪')).not.toMatch(/\d/);
    expect(verbalizeHebrewNumbers('שלום עולם')).toBe('שלום עולם');
  });
});
