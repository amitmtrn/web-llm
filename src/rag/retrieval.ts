/**
 * Hybrid retrieval: BM25 + cosine similarity, fused with reciprocal rank fusion.
 * A typed copy of the evaluated web-llm-rag/lib/retrieval.mjs: behavior must stay
 * identical (tests/rag-retrieval.test.ts compares it with that code's output).
 */
import { isStopword, makeStemmer, tokenize } from './hebrew';

const K1 = 1.2;
const B = 0.75;
const RRF_K = 60;

/** One study note of a subject (a line of public/rag/{subject}.jsonl). */
export interface Note {
  id: string;
  unit: string;
  title: string;
  text: string;
}

export const noteText = (note: Pick<Note, 'title' | 'text'>): string => `${note.title}\n${note.text}`;

export class Bm25 {
  private readonly stem: (word: string) => string;
  /** term -> [[doc, tf], ...] */
  private readonly postings = new Map<string, [number, number][]>();
  private readonly lengths: number[] = [];
  private readonly averageLength: number;

  constructor(texts: readonly string[]) {
    const words = texts.map(tokenize);
    const wordDf = new Map<string, number>();
    for (const doc of words) for (const w of new Set(doc)) wordDf.set(w, (wordDf.get(w) ?? 0) + 1);
    this.stem = makeStemmer(wordDf);

    words.forEach((doc, i) => {
      const tf = new Map<string, number>();
      for (const t of this.contentTerms(doc)) tf.set(t, (tf.get(t) ?? 0) + 1);
      this.lengths.push([...tf.values()].reduce((a, b) => a + b, 0));
      for (const [t, n] of tf) {
        const posting = this.postings.get(t);
        if (posting) posting.push([i, n]);
        else this.postings.set(t, [[i, n]]);
      }
    });
    this.averageLength = this.lengths.reduce((a, b) => a + b, 0) / Math.max(1, texts.length);
  }

  private contentTerms(words: readonly string[]): string[] {
    return words.filter((w) => !isStopword(w)).map(this.stem).filter((w) => !isStopword(w));
  }

  /** Normalized content words of any text, using this corpus's vocabulary. */
  terms(text: string): string[] {
    return this.contentTerms(tokenize(text));
  }

  scores(query: string): Float64Array {
    const out = new Float64Array(this.lengths.length);
    const n = this.lengths.length;
    for (const term of new Set(this.terms(query))) {
      const posting = this.postings.get(term);
      if (!posting) continue;
      const idf = Math.log(1 + (n - posting.length + 0.5) / (posting.length + 0.5));
      for (const [doc, tf] of posting) {
        out[doc]! += (idf * tf * (K1 + 1)) / (tf + K1 * (1 - B + (B * this.lengths[doc]!) / this.averageLength));
      }
    }
    return out;
  }
}

/** Dot products of a unit vector with a flat matrix of unit vectors. */
export function cosineScores(query: ArrayLike<number>, matrix: ArrayLike<number>): Float64Array {
  const dim = query.length;
  const out = new Float64Array(matrix.length / dim);
  for (let i = 0; i < out.length; i++) {
    let sum = 0;
    for (let j = 0; j < dim; j++) sum += query[j]! * matrix[i * dim + j]!;
    out[i] = sum;
  }
  return out;
}

/** Document indexes, best first. Ties break by index, so results are deterministic. */
export function ranking(scores: ArrayLike<number>, { positiveOnly = false } = {}): number[] {
  const ids = Array.from(scores, (_, i) => i).filter((i) => !positiveOnly || scores[i]! > 0);
  return ids.sort((a, b) => scores[b]! - scores[a]! || a - b);
}

export function reciprocalRankFusion(rankings: readonly (readonly number[])[], size: number): Float64Array {
  const out = new Float64Array(size);
  for (const ids of rankings) ids.forEach((id, rank) => (out[id]! += 1 / (RRF_K + rank + 1)));
  return out;
}

export interface SearchHit {
  index: number;
  rrf: number;
  bm25: number;
  /** Null when no query term is in the note. */
  bm25_rank: number | null;
  cosine: number;
  cosine_rank: number;
}

export interface SearchInput {
  bm25: Bm25;
  matrix: ArrayLike<number>;
  query: string;
  queryVector: ArrayLike<number>;
  k?: number;
}

export type SearchResult = Record<'hybrid' | 'bm25' | 'embedding', SearchHit[]>;

/** Top k of each method for one query. `hybrid` is the one used for RAG. */
export function search({ bm25, matrix, query, queryVector, k = 3 }: SearchInput): SearchResult {
  const lexical = bm25.scores(query);
  const semantic = cosineScores(queryVector, matrix);
  const lexicalRank = ranking(lexical, { positiveOnly: true });
  const semanticRank = ranking(semantic);
  const fused = reciprocalRankFusion([lexicalRank, semanticRank], semantic.length);
  const detail = (i: number): SearchHit => ({
    index: i,
    rrf: fused[i]!,
    bm25: lexical[i]!,
    bm25_rank: lexicalRank.indexOf(i) + 1 || null,
    cosine: semantic[i]!,
    cosine_rank: semanticRank.indexOf(i) + 1,
  });
  return {
    hybrid: ranking(fused, { positiveOnly: true }).slice(0, k).map(detail),
    bm25: lexicalRank.slice(0, k).map(detail),
    embedding: semanticRank.slice(0, k).map(detail),
  };
}
