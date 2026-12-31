/**
 * Cross-origin isolation for a host that cannot send headers (GitHub Pages).
 *
 * `public/coi-serviceworker.js` adds COOP/COEP to this site's own responses, which makes
 * the page cross-origin isolated, which unlocks SharedArrayBuffer, i.e. WASM threads.
 * A service worker only controls a page from the navigation after it activated, so the
 * first visit reloads once. This module holds that logic; the decisions are pure
 * functions so they can be tested without a browser.
 */

/** Cross-Origin-Embedder-Policy values the service worker can send. */
export type CoepMode = 'credentialless' | 'require-corp';

export const COI_SW_FILE = 'coi-serviceworker.js';
/** sessionStorage key: the last COEP mode this tab reloaded for. Bounds the reloads to two. */
export const COI_ATTEMPT_KEY = 'web-llm:coi-attempt';

export function parseCoepMode(value: string | null | undefined): CoepMode | null {
  return value === 'credentialless' || value === 'require-corp' ? value : null;
}

/** Path of the app root with exactly one trailing slash, e.g. "/web-llm/". */
function normalizeBase(base: string): string {
  return `/${base.replace(/^\/+|\/+$/g, '')}/`.replace(/^\/\/$/, '/');
}

/**
 * Where to register the service worker. The COEP mode is part of the script URL, so it
 * survives the browser stopping and restarting the service worker.
 */
export function coiRegistration(base: string, mode: CoepMode): { scriptUrl: string; scope: string } {
  const scope = normalizeBase(base);
  return { scriptUrl: `${scope}${COI_SW_FILE}?coep=${mode}`, scope };
}

/** The COEP mode encoded in a service worker script URL, or null if it is not our worker. */
export function coepModeOfScript(scriptUrl: string | null | undefined): CoepMode | null {
  if (!scriptUrl) return null;
  try {
    const url = new URL(scriptUrl, 'https://placeholder.invalid/');
    if (!url.pathname.endsWith(`/${COI_SW_FILE}`)) return null;
    return parseCoepMode(url.searchParams.get('coep'));
  } catch {
    return null;
  }
}

export interface CoiEnvironment {
  /** `window.crossOriginIsolated` */
  readonly isolated: boolean;
  /** Secure context with `navigator.serviceWorker`. */
  readonly supported: boolean;
  /** The mode this tab last reloaded for (sessionStorage), or null if it has not reloaded yet. */
  readonly lastAttempt: CoepMode | null;
  /** The mode of the service worker already active for this scope, if any. */
  readonly activeMode: CoepMode | null;
}

export type CoiStep =
  | { readonly action: 'none'; readonly reason: 'isolated' | 'unsupported' | 'gave-up' }
  | { readonly action: 'register-and-reload'; readonly mode: CoepMode };

/**
 * What to do on page start.
 *
 * - Already isolated: nothing.
 * - First try: `credentialless` (cross-origin no-cors resources keep working), or
 *   whatever mode an already-installed worker settled on.
 * - Reloaded for `credentialless` and still not isolated (the browser does not support
 *   it, e.g. Safari): switch the worker to `require-corp` and reload once more.
 * - Reloaded for `require-corp` and still not isolated: give up. No reload loop; the app
 *   simply runs single-threaded.
 */
export function nextCoiStep(env: CoiEnvironment): CoiStep {
  if (env.isolated) return { action: 'none', reason: 'isolated' };
  if (!env.supported) return { action: 'none', reason: 'unsupported' };
  if (env.lastAttempt === 'require-corp') return { action: 'none', reason: 'gave-up' };
  if (env.lastAttempt === 'credentialless') return { action: 'register-and-reload', mode: 'require-corp' };
  return { action: 'register-and-reload', mode: env.activeMode ?? 'credentialless' };
}

// ---------------------------------------------------------------------------
// Browser glue
// ---------------------------------------------------------------------------

function readAttempt(): CoepMode | null {
  try {
    return parseCoepMode(sessionStorage.getItem(COI_ATTEMPT_KEY));
  } catch {
    return null;
  }
}

/** Returns false when the flag cannot be stored; then reloading would be unguarded. */
function writeAttempt(mode: CoepMode | null): boolean {
  try {
    if (mode === null) sessionStorage.removeItem(COI_ATTEMPT_KEY);
    else sessionStorage.setItem(COI_ATTEMPT_KEY, mode);
    return mode === null || sessionStorage.getItem(COI_ATTEMPT_KEY) === mode;
  } catch {
    return false;
  }
}

/** Resolves once the worker registered from `scriptUrl` is the active one. */
function waitUntilActive(registration: ServiceWorkerRegistration, scriptUrl: string): Promise<void> {
  const wanted = new URL(scriptUrl, location.href).href;
  return new Promise((resolve, reject) => {
    const check = (): boolean => {
      if (registration.active?.scriptURL === wanted && registration.active.state === 'activated') {
        resolve();
        return true;
      }
      return false;
    };
    if (check()) return;
    const track = (worker: ServiceWorker | null): void => {
      if (!worker || worker.scriptURL !== wanted) return;
      worker.addEventListener('statechange', () => {
        if (worker.state === 'redundant') reject(new Error('The service worker failed to install.'));
        else check();
      });
    };
    track(registration.installing);
    track(registration.waiting);
    track(registration.active);
    registration.addEventListener('updatefound', () => track(registration.installing));
    const known = [registration.installing, registration.waiting, registration.active];
    if (!known.some((worker) => worker?.scriptURL === wanted)) {
      reject(new Error('The service worker did not start installing.'));
    }
  });
}

/**
 * Makes the page cross-origin isolated if it can, reloading at most twice per tab.
 * Resolves to true when a reload is under way (the caller should not start anything).
 * Never rejects: failing here only means single-threaded WASM.
 */
export async function ensureCrossOriginIsolation(base: string): Promise<boolean> {
  try {
    const isolated = typeof crossOriginIsolated !== 'undefined' && crossOriginIsolated;
    const supported = typeof isSecureContext !== 'undefined' && isSecureContext && 'serviceWorker' in navigator;
    if (isolated) {
      writeAttempt(null); // a later non-isolated load of this tab may try again
      return false;
    }
    if (!supported) return false;

    const { scope } = coiRegistration(base, 'credentialless');
    const existing = await navigator.serviceWorker.getRegistration(scope);
    const step = nextCoiStep({
      isolated,
      supported,
      lastAttempt: readAttempt(),
      activeMode: coepModeOfScript(existing?.active?.scriptURL),
    });
    if (step.action === 'none') {
      if (step.reason === 'gave-up') console.warn('[coi] cross-origin isolation is unavailable; WASM runs single-threaded.');
      return false;
    }

    const { scriptUrl } = coiRegistration(base, step.mode);
    const registration = await navigator.serviceWorker.register(scriptUrl, { scope });
    await waitUntilActive(registration, scriptUrl);
    // Record the attempt BEFORE reloading; without a working flag, do not reload at all.
    if (!writeAttempt(step.mode)) return false;
    location.reload();
    return true;
  } catch (error) {
    console.warn('[coi] could not set up cross-origin isolation; WASM runs single-threaded.', error);
    return false;
  }
}
