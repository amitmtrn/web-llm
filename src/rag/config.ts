/**
 * Answer methods and the files retrieval (RAG) needs. Pure constants and helpers.
 * No DOM or transformers imports.
 */
import type { CachedFile } from '../download';
import { MODEL_HOST, type SubjectId } from '../models';

/** A subject that has notes and an adapter, i.e. not 'none'. */
export type Subject = Exclude<SubjectId, 'none'>;

// ---------------------------------------------------------------------------
// Methods
// ---------------------------------------------------------------------------

/** How a subject's knowledge reaches the answer: its adapter, its notes, or both. */
export type AnswerMethod = 'lora' | 'rag' | 'rag_lora';

export const DEFAULT_METHOD: AnswerMethod = 'rag';

export const ANSWER_METHODS: readonly { readonly id: AnswerMethod; readonly label: string }[] = Object.freeze([
  Object.freeze({ id: 'lora', label: 'LoRA' } as const),
  Object.freeze({ id: 'rag', label: 'RAG' } as const),
  Object.freeze({ id: 'rag_lora', label: 'RAG + LoRA' } as const),
]);

export const usesLora = (method: AnswerMethod): boolean => method !== 'rag';
export const usesRag = (method: AnswerMethod): boolean => method !== 'lora';
export const methodLabel = (method: AnswerMethod): string => ANSWER_METHODS.find((m) => m.id === method)!.label;

/** The saved method; the default when none (or an unknown one) is saved. */
export function parseMethod(saved: string | null | undefined): AnswerMethod {
  return ANSWER_METHODS.find((method) => method.id === saved)?.id ?? DEFAULT_METHOD;
}

// ---------------------------------------------------------------------------
// Retrieval
// ---------------------------------------------------------------------------

/** How many notes are given to the model. */
export const TOP_K = 3;

/**
 * Below this best cosine similarity (over all notes of the subject) retrieval counts as
 * low confidence: the notes do not cover the question. Measured with the shipped
 * embeddings (civics / water_cycle):
 *
 *   64 held-out questions       0.868 – 0.940 / 0.876 – 0.938
 *   18 off-topic questions      0.748 – 0.827 / 0.733 – 0.821
 *     "מהי בירת צרפת?"          0.775 / 0.809
 *     "איך מכינים עוגת שוקולד?"  0.748 / 0.790
 *   the other subject's 32      0.787 – 0.854 / 0.767 – 0.843
 *   7 short in-domain questions 0.853 – 0.931 / 0.829 – 0.902
 *
 * So 0.85 flags every off-topic question and no held-out one. Known misses: the bare
 * word "עיבוי" (0.829) is flagged, and one water question in civics (0.854) is not.
 */
export const LOW_CONFIDENCE_COSINE = 0.85;

// ---------------------------------------------------------------------------
// Files
// ---------------------------------------------------------------------------

/** Cache API bucket of the notes and their embeddings. */
export const RAG_CACHE_NAME = 'web-llm-rag-v1';

/** The embedding model. Transformers.js downloads and caches it; nothing of it is in this repository. */
export const EMBEDDING_MODEL = Object.freeze({
  id: 'Xenova/multilingual-e5-small',
  /** Pinned, so a changed model cannot stop matching the shipped embeddings. */
  revision: '761b726dd34fb83930e26aab4e9ac3899aa1fa78',
  dtype: 'q8',
  dim: 384,
});

/** The embedding model's files with their exact sizes. */
export const EMBEDDING_MODEL_FILES: readonly { readonly name: string; readonly sizeBytes: number }[] = Object.freeze([
  { name: 'config.json', sizeBytes: 658 },
  { name: 'tokenizer.json', sizeBytes: 17_082_730 },
  { name: 'tokenizer_config.json', sizeBytes: 443 },
  { name: 'onnx/model_quantized.onnx', sizeBytes: 118_308_185 },
]);

export const embeddingModelFileUrl = (name: string): string =>
  `${MODEL_HOST}${EMBEDDING_MODEL.id}/resolve/${EMBEDDING_MODEL.revision}/${name}`;

export interface SubjectKnowledge {
  /** `sha256` of {subject}.e5.json: changes with the notes, and so renews the cached copies. */
  readonly sha256: string;
  readonly count: number;
  readonly notesBytes: number;
  readonly embeddingsBytes: number;
  readonly metaBytes: number;
}

/** What is in public/rag/. Checked against the files by tests/rag-config.test.ts. */
export const KNOWLEDGE: Readonly<Record<Subject, SubjectKnowledge>> = Object.freeze({
  civics: {
    sha256: 'aa57514c001113449a3fe98305f22f3caf9f50ac4bbc91df90d03de2ffd98652',
    count: 1152,
    notesBytes: 886_604,
    embeddingsBytes: 1_769_472,
    metaBytes: 174,
  },
  water_cycle: {
    sha256: 'b4595198963adad82da4c653b08a0bbac0606493452f9a1a73029c72b2f6666b',
    count: 1071,
    notesBytes: 855_737,
    embeddingsBytes: 1_645_056,
    metaBytes: 174,
  },
});

export interface KnowledgeFiles {
  notes: CachedFile;
  embeddings: CachedFile;
  meta: CachedFile;
}

/** `siteBase`: absolute URL of the site root, e.g. https://amitmtrn.github.io/web-llm/ */
export function knowledgeFiles(subject: Subject, siteBase: string): KnowledgeFiles {
  const { sha256, notesBytes, embeddingsBytes, metaBytes } = KNOWLEDGE[subject];
  const file = (name: string, what: string, sizeBytes: number): CachedFile => ({
    url: new URL(`rag/${name}?v=${sha256.slice(0, 12)}`, siteBase).href,
    name: `rag/${name}`,
    description: `the "${subject}" ${what}`,
    sizeBytes,
  });
  return {
    notes: file(`${subject}.jsonl`, 'notes', notesBytes),
    embeddings: file(`${subject}.e5.f32`, 'embeddings', embeddingsBytes),
    meta: file(`${subject}.e5.json`, 'embeddings metadata', metaBytes),
  };
}

export const embeddingModelBytes = (): number => EMBEDDING_MODEL_FILES.reduce((sum, f) => sum + f.sizeBytes, 0);

export function knowledgeBytes(subject: Subject): number {
  const { notesBytes, embeddingsBytes, metaBytes } = KNOWLEDGE[subject];
  return notesBytes + embeddingsBytes + metaBytes;
}

/** "138.0 MB" (decimal megabytes, like the other sizes stated in the UI). */
export const megabytes = (bytes: number): string => `${(bytes / 1e6).toFixed(1)} MB`;
