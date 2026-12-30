/**
 * A `fetch` wrapper for Transformers.js that stops every model file from being requested twice.
 * Pure logic: takes the real `fetch` as an argument. No DOM or transformers imports.
 *
 * Before it loads a model, Transformers.js 4.4.0 asks for each file once just to read its
 * size from the response headers (for progress totals, and to see whether a tokenizer
 * exists). For files on the Hub that is a 1-byte Range request, but for files served from
 * this site it is a plain GET whose body is never read, followed by a second GET for the
 * real download. With 90 MB weight chunks that means a second request per chunk and a
 * half-open download left dangling.
 *
 * The wrapper keeps the response of such a probe and hands the very same response to the
 * next request for that URL, so the body the probe left unread becomes the download.
 */

export type FetchLike = (input: string | URL, init?: RequestInit) => Promise<Response>;

/** Only plain GETs can share a response: no Range, no forced reload, no other method. */
function isPlainGet(init: RequestInit | undefined): boolean {
  if (!init) return true;
  if (init.method !== undefined && init.method.toUpperCase() !== 'GET') return false;
  if (init.cache !== undefined && init.cache !== 'default') return false;
  return !new Headers(init.headers).has('range');
}

const unread = (response: Response): boolean => !response.bodyUsed && response.body !== null && !response.body.locked;

/**
 * @param baseFetch The real fetch.
 * @param shouldReuse Limits the behaviour to some URLs (the model files); others pass straight through.
 */
export function reuseProbeResponses(baseFetch: FetchLike, shouldReuse: (url: string) => boolean = () => true): FetchLike {
  /** Successful responses whose body nobody has started reading yet, by URL. */
  const held = new Map<string, Response>();

  return async (input, init) => {
    const url = String(input);
    if (!isPlainGet(init) || !shouldReuse(url)) return baseFetch(input, init);

    const previous = held.get(url);
    if (previous) {
      held.delete(url);
      // Still untouched: this request is the download the probe was for.
      if (unread(previous)) return previous;
    }

    const response = await baseFetch(input, init);
    // Remember it in case the caller only looks at the headers. If the caller does read
    // the body, the next request for this URL sees that and fetches again.
    if (response.status === 200 && response.body !== null) held.set(url, response);
    return response;
  };
}
