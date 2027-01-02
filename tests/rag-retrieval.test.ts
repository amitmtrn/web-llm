/**
 * Parity with the evaluated retrieval. tests/fixtures/retrieval-golden.json holds the output
 * of the original web-llm-rag/lib/retrieval.mjs for real questions and their e5 vectors.
 */
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { describe, expect, it, vi } from 'vitest';
import type { FileCache, FileIo } from '../src/download';
import { EMBEDDING_MODEL, KNOWLEDGE, knowledgeFiles, type Subject } from '../src/rag/config';
import { makeStemmer, tokenize } from '../src/rag/hebrew';
import { isLowConfidence, loadKnowledge, retrieve } from '../src/rag/knowledge';
import { Bm25, cosineScores, noteText, ranking, reciprocalRankFusion, search, type SearchHit } from '../src/rag/retrieval';

interface Golden {
  question: string;
  queryVector: string;
  expected: Record<'hybrid' | 'bm25' | 'embedding', SearchHit[]>;
}
const golden = JSON.parse(
  readFileSync(new URL('./fixtures/retrieval-golden.json', import.meta.url), 'utf8'),
) as Record<Subject, Golden[]>;
const SUBJECTS = ['civics', 'water_cycle'] as const;
const BASE = 'https://example.test/web-llm/';
const OFF_TOPIC = ['מהי בירת צרפת?', 'איך מכינים עוגת שוקולד?'];

const vector = (base64: string): Float32Array => new Float32Array(new Uint8Array(Buffer.from(base64, 'base64')).buffer);

/** Serves public/ and keeps an in-memory cache. */
function siteIo() {
  const entries = new Map<string, Response>();
  const cache: FileCache = {
    match: async (key) => entries.get(String(key))?.clone(),
    put: async (key, response) => void entries.set(String(key), response),
    delete: async (key) => entries.delete(String(key)),
  };
  const fetch = vi.fn(async (url: string) => {
    const path = new URL(url).pathname.replace('/web-llm/', '../public/');
    return new Response(new Uint8Array(readFileSync(new URL(path, import.meta.url))));
  });
  return { fetch, openCache: async () => cache } satisfies FileIo;
}

describe.each(SUBJECTS)('%s: shipped files', (subject) => {
  it('have the configured sizes, and belong to the same notes', async () => {
    const io = siteIo();
    const { knowledge } = await loadKnowledge(subject, BASE, () => undefined, io); // rejects any other size
    expect(knowledge.notes).toHaveLength(KNOWLEDGE[subject].count);
    // The fingerprint web-llm-rag/scripts/embedder.mjs writes next to the embeddings.
    const content = [EMBEDDING_MODEL.id, EMBEDDING_MODEL.dtype, knowledge.notes.map((n) => [n.id, noteText(n)])];
    expect(createHash('sha256').update(JSON.stringify(content)).digest('hex')).toBe(KNOWLEDGE[subject].sha256);
  });

  it('are downloaded once, then come from the cache', async () => {
    const io = siteIo();
    expect((await loadKnowledge(subject, BASE, () => undefined, io)).source).toBe('network');
    expect((await loadKnowledge(subject, BASE, () => undefined, io)).source).toBe('cache');
    expect(io.fetch).toHaveBeenCalledTimes(3);
  });

  it('gives the same top 3 and scores as the evaluated code', async () => {
    const { knowledge } = await loadKnowledge(subject, BASE, () => undefined, siteIo());
    for (const { question, queryVector, expected } of golden[subject]) {
      const found = search({ ...knowledge, query: question, queryVector: vector(queryVector) });
      for (const method of ['hybrid', 'bm25', 'embedding'] as const) {
        expect(found[method].map((hit) => hit.index)).toEqual(expected[method].map((hit) => hit.index));
        found[method].forEach((hit, i) => {
          const want = expected[method][i]!;
          expect([hit.bm25_rank, hit.cosine_rank]).toEqual([want.bm25_rank, want.cosine_rank]);
          for (const score of ['rrf', 'bm25', 'cosine'] as const) expect(hit[score]).toBeCloseTo(want[score], 9);
        });
      }
    }
  });

  it('flags only the off-topic questions as low confidence', async () => {
    const { knowledge } = await loadKnowledge(subject, BASE, () => undefined, siteIo());
    const flagged = golden[subject].filter((g) => retrieve(knowledge, g.question, vector(g.queryVector)).lowConfidence);
    expect(flagged.map((g) => g.question)).toEqual(OFF_TOPIC);
    expect(golden[subject].length).toBeGreaterThan(OFF_TOPIC.length);
  });
});

describe('knowledge files', () => {
  it('live under the site base, with a version that follows the notes', () => {
    expect(knowledgeFiles('civics', BASE).notes.url).toBe(`${BASE}rag/civics.jsonl?v=aa57514c0011`);
    expect(knowledgeFiles('civics', BASE).embeddings.url).toBe(`${BASE}rag/civics.e5.f32?v=aa57514c0011`);
  });

  it('are refused when truncated', async () => {
    const io: FileIo = { fetch: async () => new Response('{}'), openCache: async () => null };
    await expect(loadKnowledge('civics', BASE, () => undefined, io)).rejects.toThrow('expected');
  });
});

describe('confidence threshold', () => {
  it('lies between the scores measured off topic and on held-out questions', () => {
    for (const cosine of [0.827, 0.8499, Number.NaN]) expect(isLowConfidence(cosine)).toBe(true);
    for (const cosine of [0.85, 0.8678, 0.94]) expect(isLowConfidence(cosine)).toBe(false);
  });
});

// The evaluated code's own unit tests (web-llm-rag/tests/retrieval.test.mjs).
describe('hybrid retrieval', () => {
  it('tokenize removes niqqud and punctuation and splits on maqaf', () => {
    expect(tokenize('שָׁלוֹם, עוֹלָם!')).toEqual(['שלום', 'עולם']);
    expect(tokenize('אידוי־דיות, ח"כ ג\'אול')).toEqual(['אידוי', 'דיות', 'חכ', 'גאול']);
  });

  it('prefixes are stripped only when the rest is a corpus word', () => {
    const stem = makeStemmer(new Map(Object.entries({ כנסת: 50, הכנסת: 80, שלטון: 40, מים: 90, חירות: 30, בחירות: 60, מדינה: 20 })));
    for (const w of ['הכנסת', 'בכנסת', 'ושהכנסת', 'לכנסת', 'מהכנסת']) expect(stem(w)).toBe('כנסת');
    for (const w of ['שלטון', 'בחירות', 'מדינה', 'מים', 'co2']) expect(stem(w)).toBe(w);
    expect(stem('והבחירות')).toBe('בחירות');
    expect(stem('הבחירות')).toBe('בחירות');
  });

  it('BM25 matches across prefixes and ignores question words', () => {
    const scores = new Bm25(['הכנסת מחוקקת חוקים', 'כנסת ישראל', 'מהו ענן גשם']).scores('מהו תפקיד הכנסת?');
    expect(scores[0]).toBeGreaterThan(0);
    expect(scores[1]).toBeGreaterThan(0);
    expect(scores[2]).toBe(0);
  });

  it('cosine, ranking and RRF', () => {
    expect([...cosineScores([1, 0], [1, 0, 0, 1])]).toEqual([1, 0]);
    expect(ranking([0, 2, 2, 1])).toEqual([1, 2, 3, 0]);
    expect(ranking([0, 2], { positiveOnly: true })).toEqual([1]);
    expect(ranking(reciprocalRankFusion([[0, 1, 2], [1, 2, 0]], 4), { positiveOnly: true })).toEqual([1, 0, 2]);
  });
});
