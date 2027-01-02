/** Typed message protocol between the UI thread and the retrieval worker. */
import type { FileProgressEvent } from '../progress';
import type { Subject } from './config';
import type { Retrieval, Source } from './knowledge';

/** Loads whatever is missing (the embedding model, the subject's notes), then retrieves. */
export type UiToRag = { type: 'retrieve'; id: number; subject: Subject; question: string };

export type RagToUi =
  | ({ type: 'progress' } & FileProgressEvent)
  /** Everything for `subject` is in memory. Sent before the first result of a subject. */
  | { type: 'loaded'; subject: Subject; model: Source; knowledge: Source }
  | { type: 'result'; id: number; retrieval: Retrieval }
  | { type: 'error'; id: number; message: string };
