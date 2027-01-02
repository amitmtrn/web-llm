/** Pure download-progress aggregation. No DOM or transformers imports. */

export type FileStatus = 'initiate' | 'download' | 'progress' | 'done';

export interface FileProgressEvent {
  file: string;
  status: FileStatus;
  loaded?: number;
  total?: number;
}

export interface FileProgress {
  file: string;
  loaded: number;
  total: number;
  done: boolean;
}

export interface ProgressState {
  /** Files in the order they were first seen. */
  files: FileProgress[];
}

export const EMPTY_PROGRESS: ProgressState = { files: [] };

const valid = (n: number | undefined): n is number => typeof n === 'number' && Number.isFinite(n) && n >= 0;

export function applyProgress(state: ProgressState, event: FileProgressEvent): ProgressState {
  const index = state.files.findIndex((f) => f.file === event.file);
  const prev: FileProgress = state.files[index] ?? { file: event.file, loaded: 0, total: 0, done: false };
  const next: FileProgress = { ...prev };

  if (event.status === 'progress') {
    if (valid(event.total)) next.total = Math.max(prev.total, event.total);
    // Never move backwards (events can arrive out of order).
    if (valid(event.loaded)) next.loaded = Math.max(prev.loaded, event.loaded);
    if (next.total > 0) next.loaded = Math.min(next.loaded, next.total);
  } else if (event.status === 'done') {
    next.done = true;
    if (valid(event.total)) next.total = Math.max(prev.total, event.total);
    next.loaded = next.total;
  }

  const files = state.files.slice();
  if (index === -1) files.push(next);
  else files[index] = next;
  return { files };
}

export function filePercent(file: FileProgress): number {
  if (file.total > 0) return Math.min(100, (file.loaded / file.total) * 100);
  return file.done ? 100 : 0;
}

export interface OverallProgress {
  loaded: number;
  total: number;
  /** 0..100, weighted by bytes. */
  percent: number;
  filesDone: number;
  fileCount: number;
}

/**
 * `expectedTotal`: how many bytes the whole load is known to have. A file's size is only
 * known once it starts, so without this the bar would reach 100% after the first file (the
 * LoRA adapter) and fall back when the next ones start. Ignored once every file is done.
 */
export function overallProgress(state: ProgressState, expectedTotal = 0): OverallProgress {
  let loaded = 0;
  let total = 0;
  let filesDone = 0;
  for (const f of state.files) {
    loaded += f.loaded;
    total += f.total;
    if (f.done) filesDone++;
  }
  const fileCount = state.files.length;
  if (filesDone < fileCount) total = Math.max(total, expectedTotal);
  let percent = 0;
  if (total > 0) percent = Math.min(100, (loaded / total) * 100);
  else if (fileCount > 0 && filesDone === fileCount) percent = 100;
  return { loaded, total, percent, filesDone, fileCount };
}

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B';
  const units = ['B', 'KB', 'MB', 'GB'];
  let value = bytes;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit++;
  }
  const digits = unit === 0 || value >= 100 ? 0 : 1;
  return `${value.toFixed(digits)} ${units[unit]}`;
}
