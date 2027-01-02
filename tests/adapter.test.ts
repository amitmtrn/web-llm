import { describe, expect, it, vi } from 'vitest';
import { ADAPTER_CACHE_NAME, fetchAdapter, modelFileOptions, type AdapterCache, type AdapterIo } from '../src/adapter';
import { adapterFileUrl, CHAT_MODEL, loraExternalDataEntries, type SubjectAdapter } from '../src/models';
import type { FileProgressEvent } from '../src/progress';

const adapter: SubjectAdapter = { id: 'civics', label: 'x', file: 'civics/lora.bin', sizeBytes: 4 };
const url = adapterFileUrl(adapter);

function memoryCache(): AdapterCache & { entries: Map<string, Response> } {
  const entries = new Map<string, Response>();
  return {
    entries,
    match: async (key) => entries.get(String(key))?.clone(),
    put: async (key, response) => void entries.set(String(key), response),
    delete: async (key) => entries.delete(String(key)),
  };
}

function setup(body: number[] = [1, 2, 3, 4], cache: AdapterCache | null = memoryCache(), status = 200) {
  const fetch = vi.fn(async (_url: string) => new Response(new Uint8Array(body), { status }));
  const io: AdapterIo = { fetch, openCache: async () => cache };
  const events: FileProgressEvent[] = [];
  return { fetch, events, load: () => fetchAdapter(adapter, (e) => events.push(e), io) };
}

describe('fetchAdapter', () => {
  it('uses its own versioned cache', () => {
    expect(ADAPTER_CACHE_NAME).toBe('web-llm-lora-adapters-v1');
  });

  it('downloads once, then serves the cached copy', async () => {
    const { fetch, load } = setup();
    expect([...(await load())]).toEqual([1, 2, 3, 4]);
    expect([...(await load())]).toEqual([1, 2, 3, 4]);
    expect(fetch).toHaveBeenCalledTimes(1);
    expect(fetch).toHaveBeenCalledWith(url);
  });

  it('reports progress from 0 to done, with the real total', async () => {
    const { events, load } = setup();
    await load();
    expect(events[0]).toMatchObject({ status: 'initiate' });
    expect(events).toContainEqual({ file: 'LoRA civics/lora.bin', status: 'progress', loaded: 4, total: 4 });
    expect(events[events.length - 1]).toMatchObject({ status: 'done', total: 4 });
  });

  it('works without a cache, and when storing fails', async () => {
    expect([...(await setup(undefined, null).load())]).toEqual([1, 2, 3, 4]);
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined);
    const full = { ...memoryCache(), put: async () => Promise.reject(new Error('quota')) };
    expect([...(await setup(undefined, full).load())]).toEqual([1, 2, 3, 4]);
    expect(warn).toHaveBeenCalledOnce();
    warn.mockRestore();
  });

  it.each([[[1, 2]], [[1, 2, 3, 4, 5]]])('rejects and does not cache a file of the wrong size (%j)', async (body) => {
    const cache = memoryCache();
    await expect(setup(body, cache).load()).rejects.toThrow('expected 4 bytes');
    expect(cache.entries.size).toBe(0);
  });

  it('replaces a damaged cache entry', async () => {
    const cache = memoryCache();
    cache.entries.set(url, new Response(new Uint8Array([9])));
    expect([...(await setup(undefined, cache).load())]).toEqual([1, 2, 3, 4]);
    expect((await cache.entries.get(url)!.clone().arrayBuffer()).byteLength).toBe(4);
  });

  it('rejects an HTTP error', async () => {
    await expect(setup([], memoryCache(), 404).load()).rejects.toThrow('HTTP 404');
  });
});

describe('modelFileOptions', () => {
  it('is only the dtype for the plain model', () => {
    expect(modelFileOptions(CHAT_MODEL, null)).toStrictEqual({ dtype: 'q4' });
  });

  it('selects the LoRA graph with explicit external data', () => {
    const bytes = new Uint8Array(4);
    expect(modelFileOptions(CHAT_MODEL, bytes)).toStrictEqual({
      model_file_name: 'model_q4_lora',
      dtype: 'fp32',
      use_external_data_format: false,
      session_options: { externalData: loraExternalDataEntries(CHAT_MODEL, bytes) },
    });
  });
});
