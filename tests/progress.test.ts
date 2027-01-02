import { describe, expect, it } from 'vitest';
import {
  applyProgress,
  EMPTY_PROGRESS,
  filePercent,
  formatBytes,
  overallProgress,
  type FileProgressEvent,
  type ProgressState,
} from '../src/progress';

const run = (events: FileProgressEvent[], from: ProgressState = EMPTY_PROGRESS): ProgressState =>
  events.reduce(applyProgress, from);

describe('applyProgress', () => {
  it('registers files in first-seen order', () => {
    const state = run([
      { file: 'config.json', status: 'initiate' },
      { file: 'onnx/model_q4.onnx', status: 'initiate' },
      { file: 'config.json', status: 'download' },
    ]);
    expect(state.files.map((f) => f.file)).toEqual(['config.json', 'onnx/model_q4.onnx']);
    expect(state.files[0]).toEqual({ file: 'config.json', loaded: 0, total: 0, done: false });
  });

  it('tracks loaded and total bytes', () => {
    const state = run([
      { file: 'a', status: 'initiate' },
      { file: 'a', status: 'progress', loaded: 25, total: 100 },
    ]);
    expect(state.files[0]).toEqual({ file: 'a', loaded: 25, total: 100, done: false });
  });

  it('never moves backwards and clamps to the total', () => {
    const state = run([
      { file: 'a', status: 'progress', loaded: 60, total: 100 },
      { file: 'a', status: 'progress', loaded: 40, total: 100 },
      { file: 'a', status: 'progress', loaded: 400, total: 100 },
    ]);
    expect(state.files[0]!.loaded).toBe(100);
  });

  it('marks a file complete on done', () => {
    const state = run([
      { file: 'a', status: 'progress', loaded: 10, total: 100 },
      { file: 'a', status: 'done' },
    ]);
    expect(state.files[0]).toEqual({ file: 'a', loaded: 100, total: 100, done: true });
  });

  it('handles a cached file that goes straight to done with no sizes', () => {
    const state = run([
      { file: 'a', status: 'initiate' },
      { file: 'a', status: 'done' },
    ]);
    expect(state.files[0]).toEqual({ file: 'a', loaded: 0, total: 0, done: true });
    expect(filePercent(state.files[0]!)).toBe(100);
  });

  it('ignores invalid numbers', () => {
    const state = run([{ file: 'a', status: 'progress', loaded: Number.NaN, total: -5 }]);
    expect(state.files[0]).toEqual({ file: 'a', loaded: 0, total: 0, done: false });
  });

  it('does not mutate the previous state', () => {
    const before = run([{ file: 'a', status: 'progress', loaded: 1, total: 10 }]);
    const snapshot = structuredClone(before);
    applyProgress(before, { file: 'a', status: 'progress', loaded: 5, total: 10 });
    applyProgress(before, { file: 'b', status: 'initiate' });
    expect(before).toEqual(snapshot);
  });
});

describe('overallProgress', () => {
  it('is zero for no files', () => {
    expect(overallProgress(EMPTY_PROGRESS)).toEqual({ loaded: 0, total: 0, percent: 0, filesDone: 0, fileCount: 0 });
  });

  it('aggregates across files weighted by bytes', () => {
    const state = run([
      { file: 'small', status: 'progress', loaded: 100, total: 100 },
      { file: 'small', status: 'done' },
      { file: 'big', status: 'progress', loaded: 100, total: 900 },
    ]);
    expect(overallProgress(state)).toEqual({ loaded: 200, total: 1000, percent: 20, filesDone: 1, fileCount: 2 });
  });

  it('reaches 100% when every file is done', () => {
    const state = run([
      { file: 'a', status: 'progress', loaded: 5, total: 10 },
      { file: 'b', status: 'progress', loaded: 1, total: 30 },
      { file: 'a', status: 'done' },
      { file: 'b', status: 'done' },
    ]);
    expect(overallProgress(state).percent).toBe(100);
  });

  it('reports 100% when all files were served from cache without sizes', () => {
    const state = run([
      { file: 'a', status: 'done' },
      { file: 'b', status: 'done' },
    ]);
    expect(overallProgress(state)).toMatchObject({ percent: 100, filesDone: 2, fileCount: 2 });
  });

  it('stays at 0% while files of unknown size are pending', () => {
    const state = run([
      { file: 'a', status: 'initiate' },
      { file: 'b', status: 'done' },
    ]);
    expect(overallProgress(state).percent).toBe(0);
  });
});

describe('overallProgress with an expected total', () => {
  const adapterDone: FileProgressEvent[] = [
    { file: 'chunk', status: 'initiate' },
    { file: 'lora', status: 'progress', loaded: 15, total: 15 },
    { file: 'lora', status: 'done' },
  ];

  it('does not jump to 100% when the adapter is there and the base files have no size yet', () => {
    expect(overallProgress(run(adapterDone)).percent).toBe(100);
    expect(overallProgress(run(adapterDone), 150)).toMatchObject({ loaded: 15, total: 150, percent: 10 });
  });

  it('never goes down, above 100 or to NaN, also when the estimate is a bit off', () => {
    for (const expected of [0.5, 100, 114, 116, 150]) {
      let previous = 0;
      const events: FileProgressEvent[] = [
        ...adapterDone,
        { file: 'chunk', status: 'progress', loaded: 50, total: 100 },
        { file: 'chunk', status: 'progress', loaded: 100, total: 100 },
        { file: 'chunk', status: 'done' },
      ];
      for (let i = 1; i <= events.length; i++) {
        const { percent } = overallProgress(run(events.slice(0, i)), expected);
        expect(Number.isFinite(percent)).toBe(true);
        expect(percent).toBeLessThanOrEqual(100);
        if (expected >= 100) expect(percent).toBeGreaterThanOrEqual(previous);
        previous = percent;
      }
      expect(previous).toBe(100);
    }
  });
});

describe('filePercent', () => {
  it('computes a per-file percentage', () => {
    expect(filePercent({ file: 'a', loaded: 1, total: 4, done: false })).toBe(25);
    expect(filePercent({ file: 'a', loaded: 0, total: 0, done: false })).toBe(0);
  });
});

describe('formatBytes', () => {
  it('formats sizes', () => {
    expect(formatBytes(0)).toBe('0 B');
    expect(formatBytes(512)).toBe('512 B');
    expect(formatBytes(1536)).toBe('1.5 KB');
    expect(formatBytes(483 * 1024 * 1024)).toBe('483 MB');
    expect(formatBytes(1.5 * 1024 ** 3)).toBe('1.5 GB');
    expect(formatBytes(Number.NaN)).toBe('0 B');
  });
});
