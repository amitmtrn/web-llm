/** Runs the real src/worker.ts with a fake worker scope, pipeline and adapter download. */
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { AGENT_MODEL, CHAT_MODEL } from '../src/models';
import type { UiToWorker, WorkerToUi } from '../src/protocol';

const mocks = vi.hoisted(() => ({ pipeline: vi.fn(), fetchAdapter: vi.fn() }));
vi.mock('@huggingface/transformers', () => ({
  env: { backends: { onnx: { wasm: {} } } },
  InterruptableStoppingCriteria: class {
    interrupt(): void {}
    reset(): void {}
  },
  TextStreamer: class {},
  pipeline: mocks.pipeline,
}));
vi.mock('../src/adapter', async (original) => ({
  ...(await original<typeof import('../src/adapter')>()),
  fetchAdapter: mocks.fetchAdapter,
}));

let log: string[];
let posted: WorkerToUi[];
let send: (message: UiToWorker) => void;
const bytes = new Uint8Array(4);

async function startWorker(gpu?: unknown): Promise<void> {
  vi.resetModules();
  vi.stubGlobal('self', {
    postMessage: (message: WorkerToUi) => posted.push(message),
    addEventListener: (_type: string, listener: (event: { data: UiToWorker }) => void) => {
      send = (data) => listener({ data });
    },
    location: { href: 'http://localhost/web-llm/' },
    navigator: { gpu },
  });
  await import('../src/worker');
}

/** The message that ends load `loadId`. */
const outcome = (loadId: number): Promise<WorkerToUi> =>
  vi.waitFor(() => {
    const end = posted.find((m) => ['ready', 'fallback', 'error'].includes(m.type) && 'loadId' in m && m.loadId === loadId);
    if (!end) throw new Error('still loading');
    return end;
  });

beforeEach(async () => {
  log = [];
  posted = [];
  vi.spyOn(console, 'warn').mockImplementation(() => undefined);
  mocks.pipeline.mockReset().mockImplementation(async (_task: string, _id: string, options: { model_file_name?: string }) => {
    const name = options.model_file_name ?? 'plain';
    log.push(`create ${name}`);
    return Object.assign(async () => [], {
      model: { forward: async () => undefined },
      dispose: async () => void log.push(`dispose ${name}`),
    });
  });
  mocks.fetchAdapter.mockReset().mockResolvedValue(bytes);
  await startWorker();
});

const optionsOf = (call: number): Record<string, unknown> => mocks.pipeline.mock.calls[call]![2];

describe('worker: load', () => {
  it.each([
    [CHAT_MODEL, undefined],
    [CHAT_MODEL, 'none'],
    [AGENT_MODEL, 'civics'],
  ] as const)('loads the plain q4 model (%o, subject %s)', async (model, subject) => {
    send({ type: 'load', loadId: 1, modelId: model.id, ...(subject ? { subject } : {}) });
    expect(await outcome(1)).toMatchObject({ type: 'ready', subject: 'none' });
    expect(mocks.fetchAdapter).not.toHaveBeenCalled();
    const { progress_callback, ...options } = optionsOf(0);
    expect(progress_callback).toBeTypeOf('function');
    expect(options).toStrictEqual({ revision: model.revision, device: 'wasm', dtype: 'q4' });
  });

  it('loads the LoRA graph with the adapter bytes', async () => {
    send({ type: 'load', loadId: 1, modelId: CHAT_MODEL.id, subject: 'civics' });
    expect(await outcome(1)).toMatchObject({ type: 'ready', subject: 'civics' });
    const options = optionsOf(0) as { session_options: { externalData: { path: string; data: unknown }[] } };
    expect(options).toMatchObject({
      revision: CHAT_MODEL.revision,
      model_file_name: 'model_q4_lora',
      dtype: 'fp32',
      use_external_data_format: false,
    });
    expect(options.session_options.externalData).toHaveLength(11);
    expect(options.session_options.externalData[10]!.data).toBe(bytes);
    // Graph + 10 chunks are announced before anything is downloaded.
    expect(posted.filter((m) => m.type === 'progress' && m.status === 'initiate')).toHaveLength(11);
  });

  it('disposes the old model before creating the next one', async () => {
    send({ type: 'load', loadId: 1, modelId: CHAT_MODEL.id });
    await outcome(1);
    send({ type: 'load', loadId: 2, modelId: CHAT_MODEL.id, subject: 'civics' });
    await outcome(2);
    send({ type: 'load', loadId: 3, modelId: CHAT_MODEL.id, subject: 'none' });
    await outcome(3);
    expect(log).toEqual(['create plain', 'dispose plain', 'create model_q4_lora', 'dispose model_q4_lora', 'create plain']);
  });

  it('a failed WebGPU session with an adapter asks for the WASM fallback', async () => {
    await startWorker({ requestAdapter: async () => ({}) });
    mocks.pipeline.mockRejectedValue(new Error('device lost'));
    send({ type: 'load', loadId: 1, modelId: CHAT_MODEL.id, subject: 'civics' });
    expect(await outcome(1)).toMatchObject({ type: 'fallback', reason: 'WebGPU failed: device lost' });
  });

  it('a failed adapter download is a load error, not a WebGPU failure', async () => {
    await startWorker({ requestAdapter: async () => ({}) });
    mocks.fetchAdapter.mockRejectedValue(new Error('Failed to fetch'));
    send({ type: 'load', loadId: 1, modelId: CHAT_MODEL.id, subject: 'civics' });
    expect(await outcome(1)).toMatchObject({ type: 'error', phase: 'load', message: 'Failed to fetch' });
    expect(mocks.pipeline).not.toHaveBeenCalled();
  });
});
