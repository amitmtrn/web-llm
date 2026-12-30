import { describe, expect, it } from 'vitest';
import { hasSpeech, phonemesToIds, sanitizeHebrewIpa } from '../src/tts/piper';
import voice from '../src/tts/piper-voice.json';
import { concatAudio, PlaybackClock, ReorderBuffer } from '../src/tts/playback';

const map: Record<string, number[]> = voice.phoneme_id_map;

describe('bundled voice config', () => {
  it('describes the noa voice', () => {
    expect(voice.sample_rate).toBe(22050);
    expect(voice.inference).toEqual({ noise_scale: 0.667, length_scale: 1, noise_w: 0.8 });
    expect(voice.speaker_id_map).toEqual({ noa: 0, ljspeech: 1 });
    expect(map['^']).toEqual([1]);
    expect(map['$']).toEqual([2]);
    expect(map['_']).toEqual([0]);
  });
});

describe('phonemesToIds', () => {
  it('wraps the phonemes in ^ … $ with a pad after each one', () => {
    expect(phonemesToIds('ab', { '^': [1], $: [2], _: [0], a: [14], b: [15] })).toEqual([1, 14, 0, 15, 0, 2]);
    expect(phonemesToIds('ʃalˈom', map)).toEqual([1, 96, 0, 14, 0, 24, 0, 120, 0, 27, 0, 25, 0, 2]);
  });

  it('skips characters the voice does not know', () => {
    expect(phonemesToIds('a∅שb€', map)).toEqual(phonemesToIds('ab', map));
  });

  it('never emits the control symbols from inside the text', () => {
    expect(phonemesToIds('a^$_b', map)).toEqual(phonemesToIds('ab', map));
  });

  it('handles empty input and multi-id phonemes', () => {
    expect(phonemesToIds('', map)).toEqual([1, 2]);
    expect(phonemesToIds('x', { '^': [1], $: [2], _: [0], x: [7, 8] })).toEqual([1, 7, 8, 0, 2]);
  });

  it('keeps punctuation and spaces, which carry prosody', () => {
    expect(phonemesToIds('a, b?', map)).toEqual([1, 14, 0, 8, 0, 3, 0, 15, 0, 13, 0, 2]);
  });
});

describe('hasSpeech / sanitizeHebrewIpa', () => {
  it('detects whether there is anything to pronounce', () => {
    expect(hasSpeech('ʃalˈom', map)).toBe(true);
    expect(hasSpeech(' , . ?', map)).toBe(false);
    expect(hasSpeech('ˈ', map)).toBe(false);
    expect(hasSpeech('', map)).toBe(false);
  });

  it('removes digits and symbols that are not Hebrew phonemes', () => {
    expect(sanitizeHebrewIpa('ʁˈak 270 #X miljˈon')).toBe('ʁˈak   miljˈon');
  });
});

describe('ReorderBuffer', () => {
  it('releases items in index order', () => {
    const buffer = new ReorderBuffer<string>();
    expect(buffer.push(0, 'a')).toEqual(['a']);
    expect(buffer.push(1, 'b')).toEqual(['b']);
  });

  it('holds back items that arrive early', () => {
    const buffer = new ReorderBuffer<string>();
    expect(buffer.push(2, 'c')).toEqual([]);
    expect(buffer.push(1, 'b')).toEqual([]);
    expect(buffer.pending).toBe(2);
    expect(buffer.push(0, 'a')).toEqual(['a', 'b', 'c']);
    expect(buffer.pending).toBe(0);
    expect(buffer.push(3, 'd')).toEqual(['d']);
  });

  it('ignores duplicates', () => {
    const buffer = new ReorderBuffer<string>();
    buffer.push(0, 'a');
    expect(buffer.push(0, 'again')).toEqual([]);
    expect(buffer.push(2, 'c')).toEqual([]);
    expect(buffer.push(2, 'c again')).toEqual([]);
    expect(buffer.push(1, 'b')).toEqual(['b', 'c']);
  });
});

describe('PlaybackClock', () => {
  it('starts the first buffer a moment from now', () => {
    expect(new PlaybackClock(0.15, 0.05).schedule(10, 2)).toBeCloseTo(10.05);
  });

  it('queues buffers back to back with a short pause', () => {
    const clock = new PlaybackClock(0.15, 0.05);
    expect(clock.schedule(0, 2)).toBeCloseTo(0.05);
    expect(clock.schedule(0.5, 3)).toBeCloseTo(2.2); // 0.05 + 2 + 0.15
    expect(clock.schedule(1, 1)).toBeCloseTo(5.35);
  });

  it('does not schedule in the past when synthesis falls behind playback', () => {
    const clock = new PlaybackClock(0.15, 0.05);
    clock.schedule(0, 1);
    expect(clock.schedule(8, 1)).toBeCloseTo(8.05);
    expect(clock.schedule(8, 1)).toBeCloseTo(9.2);
  });

  it('starts over after reset', () => {
    const clock = new PlaybackClock(0.15, 0.05);
    clock.schedule(0, 100);
    clock.reset();
    expect(clock.schedule(1, 1)).toBeCloseTo(1.05);
  });
});

describe('concatAudio', () => {
  it('joins chunks in order', () => {
    expect(Array.from(concatAudio([Float32Array.of(1, 2), new Float32Array(0), Float32Array.of(3)]))).toEqual([1, 2, 3]);
    expect(concatAudio([])).toHaveLength(0);
  });
});
