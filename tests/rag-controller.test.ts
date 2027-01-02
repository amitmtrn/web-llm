import { describe, expect, it } from 'vitest';
import { embeddingModelBytes, knowledgeBytes } from '../src/rag/config';
import { RagController, type RagWorker } from '../src/rag/controller';
import type { Retrieval } from '../src/rag/knowledge';
import type { RagToUi, UiToRag } from '../src/rag/protocol';

const retrieval: Retrieval = { passages: [], topCosine: 0.9, lowConfidence: false };

function setup() {
  const workers: { sent: UiToRag[]; emit: (message: RagToUi) => void; terminated: boolean }[] = [];
  const controller = new RagController(
    () => undefined,
    () => {
      const worker = { sent: [] as UiToRag[], emit: (_: RagToUi): void => undefined, terminated: false };
      workers.push(worker);
      return {
        postMessage: (message: UiToRag) => worker.sent.push(message),
        terminate: () => (worker.terminated = true),
        addEventListener: (type: string, listener: (event: unknown) => void) => {
          if (type === 'message') worker.emit = (data) => listener({ data });
        },
      } as unknown as RagWorker;
    },
  );
  return { controller, workers };
}

describe('RagController', () => {
  it('starts nothing until the first question, and states the size before that', () => {
    const { controller, workers } = setup();
    expect(controller.view('civics')).toMatchObject({ phase: 'idle', sources: null });
    expect(controller.view('civics').bytesToLoad).toBe(135_392_016 + 2_656_250);
    expect(workers).toHaveLength(0);
  });

  it('loads, answers, and then only needs the notes of the other subject', async () => {
    const { controller, workers } = setup();
    const first = controller.retrieve('civics', 'שאלה');
    const worker = workers[0]!;
    expect(worker.sent).toEqual([{ type: 'retrieve', id: 1, subject: 'civics', question: 'שאלה' }]);
    worker.emit({ type: 'progress', file: 'tokenizer.json', status: 'progress', loaded: 1000, total: 17_082_730 });
    expect(controller.view('civics')).toMatchObject({
      phase: 'loading',
      progress: { loaded: 1000, total: embeddingModelBytes() + knowledgeBytes('civics') },
    });
    worker.emit({ type: 'loaded', subject: 'civics', model: 'network', knowledge: 'cache' });
    expect(controller.view('civics').phase).toBe('searching');
    worker.emit({ type: 'result', id: 1, retrieval });
    await expect(first).resolves.toBe(retrieval);
    expect(controller.view('civics')).toMatchObject({ phase: 'ready', sources: { model: 'network', knowledge: 'cache' } });
    expect(controller.view('water_cycle')).toMatchObject({ phase: 'idle', bytesToLoad: knowledgeBytes('water_cycle') });
  });

  it('a failure rejects the question and the next one starts over in a new worker', async () => {
    const { controller, workers } = setup();
    const first = controller.retrieve('civics', 'שאלה');
    workers[0]!.emit({ type: 'error', id: 1, message: 'offline' });
    await expect(first).rejects.toThrow('offline');
    expect(workers[0]!.terminated).toBe(true);
    expect(controller.view('civics')).toMatchObject({ phase: 'error', error: 'offline' });
    void controller.retrieve('civics', 'שאלה');
    expect(workers).toHaveLength(2);
    expect(controller.view('civics').phase).toBe('loading');
  });
});
