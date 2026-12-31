/*
 * Cross-origin isolation service worker (in the style of coi-serviceworker).
 *
 * GitHub Pages cannot send response headers, so this worker adds
 *   Cross-Origin-Opener-Policy: same-origin
 *   Cross-Origin-Embedder-Policy: credentialless | require-corp
 * to this site's OWN responses. That makes the page cross-origin isolated, which
 * unlocks SharedArrayBuffer and therefore multi-threaded WebAssembly.
 *
 * The COEP value comes from the registration URL (?coep=credentialless|require-corp),
 * so it survives the browser stopping and restarting this worker. See src/coi.ts.
 *
 * What it deliberately does NOT do:
 *  - It never touches cross-origin requests (the model and voice files on
 *    huggingface.co and its CDN redirects): no respondWith(), so the browser handles
 *    them exactly as if there were no service worker. Redirects, Range requests and
 *    opaque responses are untouched.
 *  - It never uses the Cache API. Same-origin requests go to fetch() unchanged, with
 *    the normal HTTP cache semantics, so a new deployment is picked up as usual.
 */
const COEP = new URL(self.location.href).searchParams.get('coep') === 'require-corp' ? 'require-corp' : 'credentialless';

// Take over as soon as possible: the page reloads itself once this worker is active.
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', (event) => event.waitUntil(self.clients.claim()));

self.addEventListener('fetch', (event) => {
  const request = event.request;
  if (new URL(request.url).origin !== self.location.origin) return; // cross-origin: browser default
  if (request.cache === 'only-if-cached' && request.mode !== 'same-origin') return; // would throw in fetch()

  event.respondWith(
    fetch(request).then((response) => {
      // Opaque and opaque-redirect responses (e.g. the /web-llm -> /web-llm/ redirect of
      // a navigation) cannot be re-wrapped; pass them through as they are.
      if (response.status === 0) return response;

      const headers = new Headers(response.headers);
      headers.set('Cross-Origin-Embedder-Policy', COEP);
      headers.set('Cross-Origin-Opener-Policy', 'same-origin');
      headers.set('Cross-Origin-Resource-Policy', 'same-origin');
      return new Response(response.body, { status: response.status, statusText: response.statusText, headers });
    }),
  );
});
