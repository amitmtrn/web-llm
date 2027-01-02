/** A subject's notes and embeddings: loading them, and retrieval over them. No DOM or transformers imports. */
import { fetchCachedFile, type FileIo } from '../download';
import type { FileProgressEvent } from '../progress';
import { EMBEDDING_MODEL, KNOWLEDGE, knowledgeFiles, LOW_CONFIDENCE_COSINE, TOP_K, type Subject } from './config';
import { Bm25, noteText, search, type Note } from './retrieval';

export type Source = 'cache' | 'network';

export interface Passage {
  id: string;
  title: string;
  text: string;
}

export interface Retrieval {
  /** Best first. */
  passages: Passage[];
  /** Best cosine similarity between the question and any note of the subject. */
  topCosine: number;
  lowConfidence: boolean;
}

export interface Knowledge {
  notes: Note[];
  matrix: Float32Array;
  bm25: Bm25;
}

export interface LoadedKnowledge {
  knowledge: Knowledge;
  /** Where the notes and embeddings came from; 'network' if any of them was downloaded. */
  source: Source;
}

export async function loadKnowledge(
  subject: Subject,
  siteBase: string,
  onProgress: (event: FileProgressEvent) => void,
  io: FileIo,
): Promise<LoadedKnowledge> {
  const files = knowledgeFiles(subject, siteBase);
  const [notesFile, embeddingsFile, metaFile] = await Promise.all([
    fetchCachedFile(files.notes, onProgress, io),
    fetchCachedFile(files.embeddings, onProgress, io),
    fetchCachedFile(files.meta, onProgress, io),
  ]);
  const text = (bytes: Uint8Array): string => new TextDecoder().decode(bytes);

  const meta = JSON.parse(text(metaFile.bytes)) as { model?: unknown; dtype?: unknown; dim?: unknown; sha256?: unknown };
  const notes = text(notesFile.bytes)
    .split('\n')
    .filter((line) => line.trim())
    .map((line) => JSON.parse(line) as Note);
  // A Float32Array needs an aligned buffer of its own. Little-endian, like every browser platform.
  const matrix = new Float32Array(embeddingsFile.bytes.slice().buffer);
  if (
    meta.model !== EMBEDDING_MODEL.id ||
    meta.dtype !== EMBEDDING_MODEL.dtype ||
    meta.dim !== EMBEDDING_MODEL.dim ||
    meta.sha256 !== KNOWLEDGE[subject].sha256 ||
    matrix.length !== notes.length * EMBEDDING_MODEL.dim
  ) {
    throw new Error(`The "${subject}" notes and embeddings do not belong together`);
  }
  return {
    knowledge: { notes, matrix, bm25: new Bm25(notes.map(noteText)) },
    source: [notesFile, embeddingsFile, metaFile].every((file) => file.fromCache) ? 'cache' : 'network',
  };
}

export const isLowConfidence = (topCosine: number): boolean => !(topCosine >= LOW_CONFIDENCE_COSINE);

export function retrieve(knowledge: Knowledge, query: string, queryVector: ArrayLike<number>): Retrieval {
  const { notes, matrix, bm25 } = knowledge;
  const found = search({ bm25, matrix, query, queryVector, k: TOP_K });
  const topCosine = found.embedding[0]?.cosine ?? 0;
  return {
    passages: found.hybrid.map(({ index }) => {
      const { id, title, text } = notes[index]!;
      return { id, title, text };
    }),
    topCosine,
    lowConfidence: isLowConfidence(topCosine),
  };
}
