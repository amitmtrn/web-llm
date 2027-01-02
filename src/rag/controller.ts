/** UI-thread side of retrieval: owns the worker and exposes what the UI shows about it. */
import { applyProgress, EMPTY_PROGRESS, overallProgress, type OverallProgress, type ProgressState } from '../progress';
import { embeddingModelBytes, knowledgeBytes, type Subject } from './config';
import type { Retrieval, Source } from './knowledge';
import type { RagToUi, UiToRag } from './protocol';

/**
 * `idle`: something is still to be loaded, on the next question. `loading`: downloading, or
 * reading from the cache. `searching`: everything is in memory and a question is being looked up.
 */
export type RagPhase = 'idle' | 'loading' | 'searching' | 'ready' | 'error';

export interface RagView {
  phase: RagPhase;
  /** Bytes that are not in memory yet (they may still be in the browser's cache). */
  bytesToLoad: number;
  /** While `phase` is 'loading'. */
  progress: OverallProgress | null;
  /** Where the loaded files came from; null while not loaded. */
  sources: { model: Source; knowledge: Source } | null;
  error: string | null;
}

export type RagWorker = Pick<Worker, 'postMessage' | 'terminate' | 'addEventListener'>;

const startWorker = (): RagWorker => new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });

interface Pending {
  subject: Subject;
  resolve: (retrieval: Retrieval) => void;
  reject: (error: Error) => void;
}

export class RagController {
  private worker: RagWorker | null = null;
  private readonly pending = new Map<number, Pending>();
  private seq = 0;
  private model: Source | null = null;
  private readonly knowledge = new Map<Subject, Source>();
  private progress: ProgressState = EMPTY_PROGRESS;
  /** Size of the load in progress. */
  private expected = 0;
  private error: string | null = null;

  /** Nothing is downloaded and no worker starts until the first `retrieve()`. */
  constructor(
    private readonly onChange: () => void,
    private readonly createWorker: () => RagWorker = startWorker,
  ) {}

  view(subject: Subject): RagView {
    const source = this.knowledge.get(subject);
    const sources = this.model !== null && source !== undefined ? { model: this.model, knowledge: source } : null;
    const busy = [...this.pending.values()].some((p) => p.subject === subject);
    const phase: RagPhase = busy
      ? sources ? 'searching' : 'loading'
      : this.error !== null ? 'error' : sources ? 'ready' : 'idle';
    return {
      phase,
      bytesToLoad: this.bytesToLoad(subject),
      progress: phase === 'loading' ? overallProgress(this.progress, this.expected) : null,
      sources,
      error: phase === 'error' ? this.error : null,
    };
  }

  /** The notes for a question. Rejects when something cannot be loaded; calling again retries. */
  retrieve(subject: Subject, question: string): Promise<Retrieval> {
    this.error = null;
    if (this.pending.size === 0) {
      this.progress = EMPTY_PROGRESS;
      this.expected = this.bytesToLoad(subject);
    }
    const worker = (this.worker ??= this.start());
    return new Promise((resolve, reject) => {
      const id = ++this.seq;
      this.pending.set(id, { subject, resolve, reject });
      worker.postMessage({ type: 'retrieve', id, subject, question } satisfies UiToRag);
      this.onChange();
    });
  }

  private bytesToLoad(subject: Subject): number {
    return (this.model === null ? embeddingModelBytes() : 0) + (this.knowledge.has(subject) ? 0 : knowledgeBytes(subject));
  }

  private start(): RagWorker {
    const worker = this.createWorker();
    worker.addEventListener('message', (event) => {
      if (worker === this.worker) this.handle((event as MessageEvent<RagToUi>).data);
    });
    worker.addEventListener('error', (event) => {
      if (worker === this.worker) this.fail((event as ErrorEvent).message || 'The retrieval worker crashed.');
    });
    return worker;
  }

  private handle(message: RagToUi): void {
    switch (message.type) {
      case 'progress':
        this.progress = applyProgress(this.progress, message);
        break;
      case 'loaded':
        this.model = message.model;
        this.knowledge.set(message.subject, message.knowledge);
        break;
      case 'result': {
        const request = this.pending.get(message.id);
        this.pending.delete(message.id);
        request?.resolve(message.retrieval);
        break;
      }
      case 'error':
        this.fail(message.message);
        return;
    }
    this.onChange();
  }

  /** ONNX Runtime may be unusable after a failure, so the worker goes; finished downloads stay cached. */
  private fail(message: string): void {
    this.worker?.terminate();
    this.worker = null;
    this.model = null;
    this.knowledge.clear();
    this.error = message;
    const failed = [...this.pending.values()];
    this.pending.clear();
    for (const request of failed) request.reject(new Error(message));
    this.onChange();
  }
}
