import { describe, expect, it, vi } from 'vitest';
import { reuseProbeResponses, type FetchLike } from '../src/probeFetch';

const URL_A = '/web-llm/models/hebrew-gemma-270m/onnx/model_q4.onnx_data';
const URL_B = '/web-llm/models/hebrew-gemma-270m/tokenizer.json';

/** A fake fetch that answers every call with a fresh response naming the call number. */
function fakeFetch(status = 200) {
  let calls = 0;
  return vi.fn<FetchLike>(async (input) => new Response(`${String(input)}#${++calls}`, { status }));
}

describe('reuseProbeResponses', () => {
  it('gives the download the response of the headers-only probe (one request per file)', async () => {
    const base = fakeFetch();
    const fetch = reuseProbeResponses(base);

    const probe = await fetch(URL_A); // Transformers.js only reads status and headers here
    expect(probe.status).toBe(200);
    const download = await fetch(URL_A);

    expect(download).toBe(probe);
    expect(await download.text()).toBe(`${URL_A}#1`);
    expect(base).toHaveBeenCalledTimes(1);
  });

  it('fetches again once that response has been read', async () => {
    const base = fakeFetch();
    const fetch = reuseProbeResponses(base);

    await fetch(URL_A);
    await (await fetch(URL_A)).text();
    expect(await (await fetch(URL_A)).text()).toBe(`${URL_A}#2`);
    expect(base).toHaveBeenCalledTimes(2);
  });

  it('never hands out a response whose body is already being read', async () => {
    const base = fakeFetch();
    const fetch = reuseProbeResponses(base);

    const first = await fetch(URL_A);
    const reader = first.body!.getReader(); // a download in progress
    const second = await fetch(URL_A);

    expect(second).not.toBe(first);
    expect(await second.text()).toBe(`${URL_A}#2`);
    reader.releaseLock();
  });

  it('keeps files apart', async () => {
    const base = fakeFetch();
    const fetch = reuseProbeResponses(base);

    await fetch(URL_A);
    await fetch(URL_B);
    expect(await (await fetch(URL_B)).text()).toBe(`${URL_B}#2`);
    expect(await (await fetch(URL_A)).text()).toBe(`${URL_A}#1`);
    expect(base).toHaveBeenCalledTimes(2);
  });

  it('does not keep a missing file: a 404 is asked for again', async () => {
    const base = fakeFetch(404);
    const fetch = reuseProbeResponses(base);

    expect((await fetch(URL_A)).status).toBe(404);
    expect((await fetch(URL_A)).status).toBe(404);
    expect(base).toHaveBeenCalledTimes(2);
  });

  it('passes Range requests, forced reloads and other methods straight through', async () => {
    const base = fakeFetch();
    const fetch = reuseProbeResponses(base);

    await fetch(URL_A, { headers: { Range: 'bytes=0-0' } });
    await fetch(URL_A, { cache: 'reload' });
    await fetch(URL_A, { method: 'HEAD' });
    await fetch(URL_A, { headers: new Headers() }); // a plain GET: kept
    expect(base).toHaveBeenCalledTimes(4);
    await fetch(URL_A, { method: 'GET', headers: new Headers() }); // reuses the plain GET
    expect(base).toHaveBeenCalledTimes(4);
  });

  it('leaves URLs outside the filter alone', async () => {
    const base = fakeFetch();
    const fetch = reuseProbeResponses(base, (url) => url.startsWith('/web-llm/models/'));

    await fetch('/web-llm/assets/ort.wasm');
    await fetch('/web-llm/assets/ort.wasm');
    expect(base).toHaveBeenCalledTimes(2);
  });

  it('accepts URL objects', async () => {
    const base = fakeFetch();
    const fetch = reuseProbeResponses(base);
    const url = new URL('https://amitmtrn.github.io' + URL_A);

    const probe = await fetch(url);
    expect(await fetch(url)).toBe(probe);
    expect(base).toHaveBeenCalledTimes(1);
  });
});
