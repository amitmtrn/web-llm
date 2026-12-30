/** Ordering and timing of streamed sentence audio. Pure logic (no Web Audio imports). */

/** Releases items strictly in index order, whatever order they arrive in. */
export class ReorderBuffer<T> {
  private next = 0;
  private readonly waiting = new Map<number, T>();

  /** Adds an item and returns every item that is now ready, in order. */
  push(index: number, item: T): T[] {
    if (index < this.next || this.waiting.has(index)) return []; // duplicate
    this.waiting.set(index, item);
    const ready: T[] = [];
    while (this.waiting.has(this.next)) {
      ready.push(this.waiting.get(this.next)!);
      this.waiting.delete(this.next);
      this.next++;
    }
    return ready;
  }

  get pending(): number {
    return this.waiting.size;
  }
}

/**
 * Computes start times for back-to-back buffers on an audio clock: each one starts
 * `gap` seconds after the previous one ends, or `lead` seconds from now if playback
 * has caught up with synthesis.
 */
export class PlaybackClock {
  private nextStart = 0;

  constructor(
    private readonly gap = 0.15,
    private readonly lead = 0.05,
  ) {}

  /** Reserves a slot of `duration` seconds and returns when it starts. */
  schedule(now: number, duration: number): number {
    const start = Math.max(now + this.lead, this.nextStart);
    this.nextStart = start + duration + this.gap;
    return start;
  }

  reset(): void {
    this.nextStart = 0;
  }
}

/** Joins audio chunks into one buffer. */
export function concatAudio(chunks: readonly Float32Array[]): Float32Array {
  const out = new Float32Array(chunks.reduce((sum, c) => sum + c.length, 0));
  let offset = 0;
  for (const chunk of chunks) {
    out.set(chunk, offset);
    offset += chunk.length;
  }
  return out;
}
