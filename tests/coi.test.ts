import { existsSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';

import { describe, expect, it, vi } from 'vitest';
import {
  coepModeOfScript,
  COI_SW_FILE,
  coiRegistration,
  nextCoiStep,
  parseCoepMode,
  type CoepMode,
  type CoiEnvironment,
} from '../src/coi';

const SW_PATH = fileURLToPath(new URL(`../public/${COI_SW_FILE}`, import.meta.url));

describe('service worker registration', () => {
  it('registers under the GitHub Pages base path, scoped to the app', () => {
    expect(coiRegistration('/web-llm/', 'credentialless')).toEqual({
      scriptUrl: '/web-llm/coi-serviceworker.js?coep=credentialless',
      scope: '/web-llm/',
    });
    expect(coiRegistration('/web-llm/', 'require-corp').scriptUrl).toBe(
      '/web-llm/coi-serviceworker.js?coep=require-corp',
    );
  });

  it('tolerates a base without slashes, and the root base', () => {
    expect(coiRegistration('web-llm', 'credentialless').scope).toBe('/web-llm/');
    expect(coiRegistration('/', 'credentialless')).toEqual({
      scriptUrl: '/coi-serviceworker.js?coep=credentialless',
      scope: '/',
    });
  });

  it('ships the worker in public/, so it is served at /web-llm/coi-serviceworker.js', () => {
    expect(existsSync(SW_PATH)).toBe(true);
  });

  it('reads the COEP mode back from a script URL', () => {
    expect(coepModeOfScript('https://amitmtrn.github.io/web-llm/coi-serviceworker.js?coep=require-corp')).toBe(
      'require-corp',
    );
    expect(coepModeOfScript('/web-llm/coi-serviceworker.js?coep=credentialless')).toBe('credentialless');
    expect(coepModeOfScript('/web-llm/coi-serviceworker.js')).toBeNull();
    expect(coepModeOfScript('/web-llm/other-sw.js?coep=require-corp')).toBeNull();
    expect(coepModeOfScript(undefined)).toBeNull();
  });

  it('accepts only the two COEP modes', () => {
    expect(parseCoepMode('credentialless')).toBe('credentialless');
    expect(parseCoepMode('require-corp')).toBe('require-corp');
    expect(parseCoepMode('unsafe-none')).toBeNull();
    expect(parseCoepMode(null)).toBeNull();
  });
});

describe('nextCoiStep (reload guard)', () => {
  const env = (overrides: Partial<CoiEnvironment>): CoiEnvironment => ({
    isolated: false,
    supported: true,
    lastAttempt: null,
    activeMode: null,
    ...overrides,
  });

  it('does nothing once the page is isolated', () => {
    expect(nextCoiStep(env({ isolated: true }))).toEqual({ action: 'none', reason: 'isolated' });
    expect(nextCoiStep(env({ isolated: true, lastAttempt: 'credentialless' })).action).toBe('none');
  });

  it('does nothing without service worker support (insecure context, private mode)', () => {
    expect(nextCoiStep(env({ supported: false }))).toEqual({ action: 'none', reason: 'unsupported' });
  });

  it('first visit: registers with COEP credentialless and reloads once', () => {
    expect(nextCoiStep(env({}))).toEqual({ action: 'register-and-reload', mode: 'credentialless' });
  });

  it('falls back to require-corp only after credentialless did not isolate the page', () => {
    expect(nextCoiStep(env({ lastAttempt: 'credentialless', activeMode: 'credentialless' }))).toEqual({
      action: 'register-and-reload',
      mode: 'require-corp',
    });
  });

  it('gives up after require-corp also failed: no reload loop', () => {
    expect(nextCoiStep(env({ lastAttempt: 'require-corp', activeMode: 'require-corp' }))).toEqual({
      action: 'none',
      reason: 'gave-up',
    });
  });

  it('reuses the mode an installed worker settled on (e.g. after a hard reload)', () => {
    expect(nextCoiStep(env({ activeMode: 'require-corp' }))).toEqual({
      action: 'register-and-reload',
      mode: 'require-corp',
    });
  });

  it('never reloads more than twice in a tab, even if isolation never works', () => {
    let lastAttempt: CoepMode | null = null;
    let activeMode: CoepMode | null = null;
    let reloads = 0;
    for (let pageLoad = 0; pageLoad < 10; pageLoad++) {
      const step = nextCoiStep(env({ lastAttempt, activeMode }));
      if (step.action === 'none') continue;
      lastAttempt = step.mode;
      activeMode = step.mode;
      reloads++;
    }
    expect(reloads).toBe(2);
  });

  it('reloads exactly once when credentialless works', () => {
    const first = nextCoiStep(env({}));
    expect(first.action).toBe('register-and-reload');
    expect(nextCoiStep(env({ isolated: true, lastAttempt: 'credentialless', activeMode: 'credentialless' }))).toEqual({
      action: 'none',
      reason: 'isolated',
    });
  });
});

// Runs the real public/coi-serviceworker.js against a fake ServiceWorkerGlobalScope.
describe('coi-serviceworker.js', () => {
  type Listener = (event: any) => void;
  const ORIGIN = 'https://amitmtrn.github.io';

  function loadWorker(search: string, fetchImpl: (request: any) => Promise<Response>) {
    const listeners = new Map<string, Listener>();
    const self = {
      location: { href: `${ORIGIN}/web-llm/coi-serviceworker.js${search}`, origin: ORIGIN },
      addEventListener: (type: string, listener: Listener) => listeners.set(type, listener),
      skipWaiting: vi.fn(),
      clients: { claim: vi.fn(async () => undefined) },
    };
    const fetchSpy = vi.fn(fetchImpl);
    vm.runInNewContext(readFileSync(SW_PATH, 'utf8'), { self, URL, Headers, Response, fetch: fetchSpy, caches: undefined });
    const dispatchFetch = (request: Record<string, unknown>) => {
      let responded: Promise<Response> | undefined;
      listeners.get('fetch')!({ request, respondWith: (p: Promise<Response>) => (responded = p) });
      return responded;
    };
    return { self, listeners, fetchSpy, dispatchFetch };
  }

  const ok = async (): Promise<Response> =>
    new Response('body', { status: 200, headers: { 'content-type': 'text/javascript', etag: '"abc"' } });

  it('adds COOP same-origin and COEP credentialless to same-origin responses', async () => {
    const { dispatchFetch, fetchSpy } = loadWorker('?coep=credentialless', ok);
    const request = { url: `${ORIGIN}/web-llm/assets/worker.js`, mode: 'same-origin', cache: 'default' };
    const response = await dispatchFetch(request)!;
    expect(response.status).toBe(200);
    expect(response.headers.get('cross-origin-opener-policy')).toBe('same-origin');
    expect(response.headers.get('cross-origin-embedder-policy')).toBe('credentialless');
    expect(response.headers.get('content-type')).toBe('text/javascript');
    expect(response.headers.get('etag')).toBe('"abc"');
    expect(await response.text()).toBe('body');
    // The original request object is forwarded untouched (method, Range, cache mode…).
    expect(fetchSpy).toHaveBeenCalledWith(request);
  });

  it('uses require-corp only when registered with ?coep=require-corp', async () => {
    const strict = loadWorker('?coep=require-corp', ok);
    const response = await strict.dispatchFetch({ url: `${ORIGIN}/web-llm/`, mode: 'navigate', cache: 'default' })!;
    expect(response.headers.get('cross-origin-embedder-policy')).toBe('require-corp');

    const bare = loadWorker('', ok);
    const fallback = await bare.dispatchFetch({ url: `${ORIGIN}/web-llm/`, mode: 'navigate', cache: 'default' })!;
    expect(fallback.headers.get('cross-origin-embedder-policy')).toBe('credentialless');
  });

  it('leaves cross-origin requests (Hugging Face and its CDN) to the browser', () => {
    const { dispatchFetch, fetchSpy } = loadWorker('?coep=credentialless', ok);
    for (const url of [
      'https://huggingface.co/amit7000/hebrew-gemma-3-1b-agent-onnx/resolve/main/onnx/model_q4.onnx_data',
      'https://cas-bridge.xethub.hf.co/some/redirect/target',
      'https://huggingface.co/thewh1teagle/piper-he-noa/resolve/main/he_IL-noa-medium.onnx',
    ]) {
      expect(dispatchFetch({ url, mode: 'cors', cache: 'default' })).toBeUndefined();
    }
    expect(fetchSpy).not.toHaveBeenCalled();
  });

  it('passes opaque redirect responses through unchanged', async () => {
    const opaque = { status: 0, type: 'opaqueredirect' } as unknown as Response;
    const { dispatchFetch } = loadWorker('?coep=credentialless', async () => opaque);
    expect(await dispatchFetch({ url: `${ORIGIN}/web-llm`, mode: 'navigate', cache: 'default' })).toBe(opaque);
  });

  it('keeps the status of partial and not-modified responses', async () => {
    const partial = loadWorker('', async () => new Response('x', { status: 206, headers: { 'content-range': 'bytes 0-0/9' } }));
    const r206 = await partial.dispatchFetch({ url: `${ORIGIN}/web-llm/a.wasm`, mode: 'cors', cache: 'default' })!;
    expect(r206.status).toBe(206);
    expect(r206.headers.get('content-range')).toBe('bytes 0-0/9');

    const notModified = loadWorker('', async () => new Response(null, { status: 304 }));
    const r304 = await notModified.dispatchFetch({ url: `${ORIGIN}/web-llm/a.js`, mode: 'cors', cache: 'no-cache' })!;
    expect(r304.status).toBe(304);
  });

  it('skips only-if-cached requests it could not replay', () => {
    const { dispatchFetch } = loadWorker('', ok);
    expect(dispatchFetch({ url: `${ORIGIN}/web-llm/x`, mode: 'no-cors', cache: 'only-if-cached' })).toBeUndefined();
  });

  it('takes control immediately and never touches the Cache API', async () => {
    const { self, listeners } = loadWorker('', ok);
    listeners.get('install')!({});
    expect(self.skipWaiting).toHaveBeenCalled();
    let waited: Promise<unknown> | undefined;
    listeners.get('activate')!({ waitUntil: (p: Promise<unknown>) => (waited = p) });
    await waited;
    expect(self.clients.claim).toHaveBeenCalled();
    expect(readFileSync(SW_PATH, 'utf8')).not.toMatch(/caches\.|cache\.put|cache\.add/);
  });
});
