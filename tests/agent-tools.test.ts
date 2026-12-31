import { describe, expect, it, vi } from 'vitest';
import {
  executeTool,
  fetchUrl,
  FETCH_TEXT_CHARS,
  getDatetime,
  htmlToText,
  notes,
  NOTES_STORAGE_KEY,
  readNotes,
  truncateText,
  wikipediaSearch,
  WIKIPEDIA_SUMMARY_CHARS,
  type StorageLike,
} from '../src/agent/tools';

type Handler = (url: string, init?: RequestInit) => Response | Promise<Response>;

/** A fake `fetch` that records the URLs it was asked for. */
function fakeFetch(handler: Handler): { fetch: typeof fetch; urls: string[]; inits: (RequestInit | undefined)[] } {
  const urls: string[] = [];
  const inits: (RequestInit | undefined)[] = [];
  const fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    urls.push(String(input));
    inits.push(init);
    return handler(String(input), init);
  }) as typeof globalThis.fetch;
  return { fetch, urls, inits };
}

const json = (body: unknown, status = 200): Response =>
  new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });

/** A fetch that never answers, and rejects like a browser does when its signal aborts. */
const hangingFetch = ((_input: RequestInfo | URL, init?: RequestInit) =>
  new Promise<Response>((_resolve, reject) => {
    const abort = (): void => reject(new DOMException('Aborted', 'AbortError'));
    if (init?.signal?.aborted) abort();
    else init?.signal?.addEventListener('abort', abort);
  })) as typeof globalThis.fetch;

function memoryStorage(initial: Record<string, string> = {}): StorageLike & { data: Map<string, string> } {
  const data = new Map(Object.entries(initial));
  return { data, getItem: (key) => data.get(key) ?? null, setItem: (key, value) => void data.set(key, value) };
}

describe('truncateText', () => {
  it('leaves short text alone', () => {
    expect(truncateText('short', 10)).toEqual({ text: 'short', truncated: false });
  });

  it('cuts at a word boundary and adds an ellipsis', () => {
    expect(truncateText('one two three four five', 14)).toEqual({ text: 'one two three…', truncated: true });
    expect(truncateText('x'.repeat(50), 10)).toEqual({ text: `${'x'.repeat(10)}…`, truncated: true });
  });
});

describe('wikipedia_search', () => {
  const wiki = (overrides: Partial<Record<'search' | 'summary' | 'extracts', Handler>> = {}) =>
    fakeFetch((url, init) => {
      if (url.includes('action=opensearch')) {
        return overrides.search?.(url, init) ?? json(['q', ['ירושלים', 'ירושלים המזרחית'], ['', ''], ['u1', 'u2']]);
      }
      if (url.includes('/api/rest_v1/page/summary/')) {
        return (
          overrides.summary?.(url, init) ??
          json({
            title: 'ירושלים',
            extract: 'ירושלים היא בירת ישראל.',
            content_urls: { desktop: { page: 'https://he.wikipedia.org/wiki/%D7%99%D7%A8%D7%95%D7%A9%D7%9C%D7%99%D7%9D' } },
          })
        );
      }
      if (url.includes('prop=extracts')) {
        return overrides.extracts?.(url, init) ?? json({ query: { pages: { '12': { title: 'ירושלים', extract: 'מתוך ה-API הישן.' } } } });
      }
      return new Response('', { status: 404 });
    });

  it('searches, then fetches the summary; Hebrew by default', async () => {
    const { fetch, urls } = wiki();
    expect(await wikipediaSearch({ query: 'ירושלים' }, { fetch })).toEqual({
      title: 'ירושלים',
      extract: 'ירושלים היא בירת ישראל.',
      url: 'https://he.wikipedia.org/wiki/%D7%99%D7%A8%D7%95%D7%A9%D7%9C%D7%99%D7%9D',
    });
    expect(urls).toEqual([
      `https://he.wikipedia.org/w/api.php?action=opensearch&search=${encodeURIComponent('ירושלים')}&limit=3&format=json&origin=*`,
      `https://he.wikipedia.org/api/rest_v1/page/summary/${encodeURIComponent('ירושלים')}`,
    ]);
  });

  it('uses the English Wikipedia when asked, and Hebrew for anything else', async () => {
    const english = wiki();
    expect(await wikipediaSearch({ query: 'Jerusalem', lang: 'en' }, { fetch: english.fetch })).not.toHaveProperty('error');
    expect(english.urls.every((url) => url.startsWith('https://en.wikipedia.org/'))).toBe(true);

    const other = wiki();
    expect(await wikipediaSearch({ query: 'x', lang: 'fr' }, { fetch: other.fetch })).not.toHaveProperty('error');
    expect(other.urls.every((url) => url.startsWith('https://he.wikipedia.org/'))).toBe(true);
  });

  it('encodes the query and the title', async () => {
    const { fetch, urls } = wiki({ search: () => json(['q', ['AC/DC & co'], [''], ['']]) });
    await wikipediaSearch({ query: 'a b&c=d', lang: 'en' }, { fetch });
    expect(urls[0]).toContain('search=a%20b%26c%3Dd&');
    expect(urls[1]).toBe('https://en.wikipedia.org/api/rest_v1/page/summary/AC%2FDC%20%26%20co');
  });

  it('truncates a long summary to about 500 characters', async () => {
    const { fetch } = wiki({ summary: () => json({ title: 'T', extract: 'מילה '.repeat(400) }) });
    const out = await wikipediaSearch({ query: 'x' }, { fetch });
    if ('error' in out) throw new Error('unexpected error');
    expect(out.extract.length).toBeLessThanOrEqual(WIKIPEDIA_SUMMARY_CHARS + 1);
    expect(out.extract.length).toBeGreaterThan(WIKIPEDIA_SUMMARY_CHARS - 20);
    expect(out.extract.endsWith('…')).toBe(true);
    // Without a URL in the response, the article URL is built from the title.
    expect(out.url).toBe('https://he.wikipedia.org/wiki/T');
  });

  it('falls back to the action API when the REST summary fails', async () => {
    for (const summary of [() => new Response('', { status: 500 }), () => Promise.reject(new TypeError('Failed to fetch'))]) {
      const { fetch, urls } = wiki({ summary });
      expect(await wikipediaSearch({ query: 'ירושלים' }, { fetch })).toEqual({
        title: 'ירושלים',
        extract: 'מתוך ה-API הישן.',
        url: `https://he.wikipedia.org/wiki/${encodeURIComponent('ירושלים')}`,
      });
      expect(urls[2]).toBe(
        `https://he.wikipedia.org/w/api.php?action=query&prop=extracts&exintro&explaintext&titles=${encodeURIComponent('ירושלים')}&format=json&origin=*`,
      );
    }
  });

  it('moves on to the next hit when one has no text, and prefers an article over a disambiguation page', async () => {
    const empty = wiki({
      summary: (url) => (url.endsWith(encodeURIComponent('ירושלים')) ? json({ title: 'ירושלים', extract: '' }) : json({ title: 'שני', extract: 'טקסט' })),
      extracts: () => json({ query: { pages: { '-1': { title: 'ירושלים', missing: '' } } } }),
    });
    expect(await wikipediaSearch({ query: 'x' }, { fetch: empty.fetch })).toMatchObject({ title: 'שני', extract: 'טקסט' });

    const disambiguation = wiki({
      summary: (url) =>
        url.endsWith(encodeURIComponent('ירושלים'))
          ? json({ title: 'ירושלים', type: 'disambiguation', extract: 'עשוי להתייחס ל:' })
          : json({ title: 'שני', type: 'standard', extract: 'ערך אמיתי' }),
    });
    expect(await wikipediaSearch({ query: 'x' }, { fetch: disambiguation.fetch })).toMatchObject({ title: 'שני' });

    const only = wiki({ summary: () => json({ title: 'ד', type: 'disambiguation', extract: 'עשוי להתייחס ל:' }) });
    expect(await wikipediaSearch({ query: 'x' }, { fetch: only.fetch })).toMatchObject({ title: 'ד' });
  });

  it('reports when nothing is found', async () => {
    const none = wiki({ search: () => json(['q', [], [], []]) });
    expect(await wikipediaSearch({ query: 'אבגדה', lang: 'he' }, { fetch: none.fetch })).toEqual({
      error: 'No Wikipedia article found',
      query: 'אבגדה',
      lang: 'he',
    });
    expect(none.urls).toHaveLength(1);

    const noText = wiki({
      summary: () => new Response('', { status: 404 }),
      extracts: () => json({ query: { pages: { '-1': { missing: '' } } } }),
    });
    expect(await wikipediaSearch({ query: 'x', lang: 'en' }, { fetch: noText.fetch })).toEqual({
      error: 'No Wikipedia article found',
      query: 'x',
      lang: 'en',
    });

    const odd = wiki({ search: () => json({ unexpected: true }) });
    expect(await wikipediaSearch({ query: 'x' }, { fetch: odd.fetch })).toMatchObject({ error: 'No Wikipedia article found' });
  });

  it('needs a query, and makes no request without one', async () => {
    const { fetch, urls } = wiki();
    expect(await wikipediaSearch({}, { fetch })).toEqual({ error: 'Missing "query"', lang: 'he' });
    expect(await wikipediaSearch({ query: '   ' }, { fetch })).toMatchObject({ error: 'Missing "query"' });
    expect(urls).toHaveLength(0);
  });

  it('returns network and HTTP failures as errors', async () => {
    const offline = fakeFetch(() => Promise.reject(new TypeError('Failed to fetch')));
    expect(await wikipediaSearch({ query: 'x' }, { fetch: offline.fetch })).toEqual({
      error: 'NETWORK_ERROR',
      message: 'Failed to fetch',
      query: 'x',
      lang: 'he',
    });
    const down = wiki({ search: () => new Response('', { status: 503 }) });
    expect(await wikipediaSearch({ query: 'x' }, { fetch: down.fetch })).toEqual({
      error: 'HTTP_ERROR',
      status: 503,
      query: 'x',
      lang: 'he',
    });
    const garbage = wiki({ search: () => new Response('<html>', { status: 200 }) });
    expect(await wikipediaSearch({ query: 'x' }, { fetch: garbage.fetch })).toMatchObject({ error: 'NETWORK_ERROR' });
  });

  it('times out, and stops when the signal aborts', async () => {
    expect(await wikipediaSearch({ query: 'x' }, { fetch: hangingFetch, timeoutMs: 10 })).toMatchObject({
      error: 'TIMEOUT',
      query: 'x',
    });

    const controller = new AbortController();
    const pending = wikipediaSearch({ query: 'x' }, { fetch: hangingFetch }, controller.signal);
    controller.abort();
    expect(await pending).toMatchObject({ error: 'ABORTED', query: 'x' });

    expect(await wikipediaSearch({ query: 'x' }, { fetch: hangingFetch }, AbortSignal.abort())).toMatchObject({ error: 'ABORTED' });
  });
});

describe('get_datetime', () => {
  const at = (iso: string, timeZone: string) => getDatetime({ now: () => new Date(iso), timeZone });

  it('gives the local date, time, weekday, zone and offset', () => {
    expect(at('2026-12-31T12:05:09Z', 'Asia/Jerusalem')).toEqual({
      iso: '2026-12-31T14:05:09+02:00',
      date: '2026-12-31',
      time: '14:05',
      weekday: 'Thursday',
      timezone: 'Asia/Jerusalem',
      utcOffset: '+02:00',
    });
  });

  it('follows daylight saving time', () => {
    expect(at('2026-07-01T12:00:00Z', 'Asia/Jerusalem')).toMatchObject({ time: '15:00', utcOffset: '+03:00' });
  });

  it('handles UTC, negative and half-hour offsets, and a date that differs from UTC', () => {
    expect(at('2026-01-01T00:00:00Z', 'UTC')).toMatchObject({ iso: '2026-01-01T00:00:00+00:00', utcOffset: '+00:00', time: '00:00' });
    expect(at('2026-01-01T03:30:00Z', 'America/New_York')).toMatchObject({
      iso: '2025-12-31T22:30:00-05:00',
      date: '2025-12-31',
      weekday: 'Wednesday',
      utcOffset: '-05:00',
    });
    expect(at('2026-01-01T00:00:00Z', 'Asia/Kolkata')).toMatchObject({ time: '05:30', utcOffset: '+05:30' });
  });

  it('writes midnight as 00, not 24', () => {
    expect(at('2026-03-10T22:00:30Z', 'Asia/Jerusalem')).toMatchObject({ time: '00:00', date: '2026-03-11' });
  });

  it('ignores milliseconds when working out the offset', () => {
    expect(at('2026-12-31T12:05:09.999Z', 'Asia/Jerusalem')).toMatchObject({ iso: '2026-12-31T14:05:09+02:00' });
  });

  it('uses the current time and zone by default', () => {
    const out = getDatetime();
    if ('error' in out) throw new Error('unexpected error');
    expect(out.iso).toMatch(/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}[+-]\d{2}:\d{2}$/);
    expect(out.timezone).toBe(new Intl.DateTimeFormat().resolvedOptions().timeZone);
    expect(Math.abs(new Date(out.iso).getTime() - Date.now())).toBeLessThan(5000);
  });

  it('returns an error for an unknown time zone', () => {
    expect(at('2026-01-01T00:00:00Z', 'Mars/Olympus')).toMatchObject({ error: 'DATETIME_UNAVAILABLE' });
  });
});

describe('htmlToText', () => {
  it('drops scripts, styles, comments and tags, and collapses whitespace', () => {
    const html = `<!doctype html><html><head><title>T</title><style>p { color: red }</style>
      <script type="text/javascript">var hidden = "<p>no</p>";</script></head>
      <body><!-- a comment --><h1>כותרת</h1>\n\n<p>Hello   <b>world</b></p><noscript>enable js</noscript></body></html>`;
    expect(htmlToText(html)).toBe('T כותרת Hello world');
  });

  it('decodes common entities', () => {
    expect(htmlToText('<p>a &amp; b &lt; c &gt; d &quot;e&quot; &#39;f&#39;&nbsp;g &#x5E9; &unknown;</p>')).toBe(
      'a & b < c > d "e" \'f\' g ש &unknown;',
    );
  });

  it('hides everything after a script that is never closed', () => {
    expect(htmlToText('<p>shown</p><script>var a = 1; <p>not shown')).toBe('shown');
  });
});

describe('fetch_url', () => {
  it('returns the text of an HTML page', async () => {
    const { fetch, urls, inits } = fakeFetch(
      () =>
        new Response('<html><body><script>x()</script><h1>Title</h1><p>Some   text</p></body></html>', {
          headers: { 'content-type': 'text/html; charset=utf-8' },
        }),
    );
    expect(await fetchUrl({ url: 'https://example.com/page' }, { fetch })).toEqual({
      status: 200,
      content_type: 'text/html; charset=utf-8',
      text: 'Title Some text',
    });
    expect(urls).toEqual(['https://example.com/page']);
    expect(inits[0]).toMatchObject({ credentials: 'omit' });
    expect(inits[0]?.signal).toBeInstanceOf(AbortSignal);
  });

  it('compacts JSON', async () => {
    const { fetch } = fakeFetch(
      () => new Response('{\n  "a": 1,\n  "b": [1, 2]\n}', { headers: { 'content-type': 'application/json' } }),
    );
    expect(await fetchUrl({ url: 'https://api.example.com/x' }, { fetch })).toEqual({ status: 200, content_type: 'application/json', text: '{"a":1,"b":[1,2]}' });
  });

  it('keeps JSON that does not parse, and plain text, as collapsed text', async () => {
    const bad = fakeFetch(() => new Response('{ not json }', { headers: { 'content-type': 'application/json' } }));
    expect(await fetchUrl({ url: 'https://example.com/' }, { fetch: bad.fetch })).toMatchObject({ text: '{ not json }' });
    const plain = fakeFetch(() => new Response('line 1\n\n  line 2', { headers: { 'content-type': 'text/plain' } }));
    expect(await fetchUrl({ url: 'https://example.com/' }, { fetch: plain.fetch })).toMatchObject({
      content_type: 'text/plain',
      text: 'line 1 line 2',
    });
  });

  it('treats a body that looks like HTML as HTML when the type is missing', async () => {
    const { fetch } = fakeFetch(() => {
      const response = new Response('<!DOCTYPE html><p>hi</p>');
      response.headers.delete('content-type');
      return response;
    });
    expect(await fetchUrl({ url: 'https://example.com/' }, { fetch })).toMatchObject({ content_type: '', text: 'hi' });
  });

  it('truncates to about 800 characters', async () => {
    const { fetch } = fakeFetch(() => new Response(`<p>${'word '.repeat(1000)}</p>`, { headers: { 'content-type': 'text/html' } }));
    const out = await fetchUrl({ url: 'https://example.com/' }, { fetch });
    if ('error' in out) throw new Error('unexpected error');
    expect(out.truncated).toBe(true);
    expect(out.text.length).toBeLessThanOrEqual(FETCH_TEXT_CHARS + 1);
    expect(out.text.length).toBeGreaterThan(FETCH_TEXT_CHARS - 20);
  });

  it('only fetches http: and https: URLs', async () => {
    const { fetch, urls } = fakeFetch(() => new Response('x'));
    for (const url of ['file:///etc/passwd', 'javascript:alert(1)', 'data:text/plain,hi', 'ftp://example.com/', 'example.com', '', 42, undefined]) {
      expect(await fetchUrl({ url }, { fetch })).toMatchObject({ error: 'INVALID_URL' });
    }
    expect(urls).toHaveLength(0);
    expect(await fetchUrl({ url: ' http://example.com ' }, { fetch })).toMatchObject({ status: 200, text: 'x' });
    expect(urls).toEqual(['http://example.com/']);
  });

  it('reports an HTTP error with its status', async () => {
    const { fetch } = fakeFetch(() => new Response('nope', { status: 404 }));
    expect(await fetchUrl({ url: 'https://example.com/missing' }, { fetch })).toEqual({
      error: 'HTTP_ERROR',
      status: 404,
      url: 'https://example.com/missing',
    });
  });

  it('reports a TypeError (CORS or network) as CORS_BLOCKED', async () => {
    const { fetch } = fakeFetch(() => Promise.reject(new TypeError('Failed to fetch')));
    expect(await fetchUrl({ url: 'https://example.com/' }, { fetch })).toEqual({
      error: 'CORS_BLOCKED',
      url: 'https://example.com/',
      message: 'Cannot fetch this URL from the browser due to CORS restrictions or network error.',
    });
  });

  it('reports any other failure without throwing', async () => {
    const { fetch } = fakeFetch(() => Promise.reject(new Error('boom')));
    expect(await fetchUrl({ url: 'https://example.com/' }, { fetch })).toEqual({
      error: 'FETCH_FAILED',
      url: 'https://example.com/',
      message: 'boom',
    });
  });

  it('times out, and stops when the signal aborts', async () => {
    expect(await fetchUrl({ url: 'https://slow.example/' }, { fetch: hangingFetch, timeoutMs: 10 })).toEqual({
      error: 'TIMEOUT',
      message: 'The request took too long.',
      url: 'https://slow.example/',
    });

    const controller = new AbortController();
    const pending = fetchUrl({ url: 'https://slow.example/' }, { fetch: hangingFetch }, controller.signal);
    controller.abort();
    expect(await pending).toMatchObject({ error: 'ABORTED', url: 'https://slow.example/' });
  });

  it('clears its timer once the request is done', async () => {
    vi.useFakeTimers();
    try {
      const { fetch } = fakeFetch(() => new Response('ok', { headers: { 'content-type': 'text/plain' } }));
      await fetchUrl({ url: 'https://example.com/' }, { fetch });
      expect(vi.getTimerCount()).toBe(0);
    } finally {
      vi.useRealTimers();
    }
  });
});

describe('notes', () => {
  const now = () => new Date('2026-12-31T10:00:00Z');

  it('adds notes with increasing ids and persists them under the storage key', () => {
    const storage = memoryStorage();
    expect(notes({ action: 'add', text: '  לקנות חלב ' }, { storage, now })).toEqual({
      ok: true,
      id: 'n1',
      text: 'לקנות חלב',
    });
    expect(notes({ action: 'add', text: 'Call Dana' }, { storage, now })).toMatchObject({ id: 'n2' });
    expect([...storage.data.keys()]).toEqual([NOTES_STORAGE_KEY]);
    expect(NOTES_STORAGE_KEY).toBe('web-llm-agent-notes-v1');
    expect(JSON.parse(storage.data.get(NOTES_STORAGE_KEY)!)).toMatchObject({ nextId: 3, notes: [{ id: 'n1' }, { id: 'n2' }] });
  });

  it('lists notes', () => {
    const storage = memoryStorage();
    expect(notes({ action: 'list' }, { storage })).toEqual({ notes: [], count: 0 });
    notes({ action: 'add', text: 'a' }, { storage, now });
    notes({ action: 'add', text: 'b' }, { storage, now });
    expect(notes({ action: 'list' }, { storage })).toEqual({
      notes: [
        { id: 'n1', text: 'a', createdAt: '2026-12-31T10:00:00.000Z' },
        { id: 'n2', text: 'b', createdAt: '2026-12-31T10:00:00.000Z' },
      ],
      count: 2,
    });
  });

  it('searches by case-insensitive substring', () => {
    const storage = memoryStorage();
    notes({ action: 'add', text: 'Buy MILK and bread' }, { storage, now });
    notes({ action: 'add', text: 'לקנות חלב' }, { storage, now });
    notes({ action: 'add', text: 'milkshake recipe' }, { storage, now });
    expect(notes({ action: 'search', query: 'Milk' }, { storage })).toMatchObject({
      query: 'Milk',
      count: 2,
      matches: [{ id: 'n1' }, { id: 'n3' }],
    });
    expect(notes({ action: 'search', query: 'חלב' }, { storage })).toMatchObject({ count: 1, matches: [{ id: 'n2' }] });
    expect(notes({ action: 'search', query: 'zzz' }, { storage })).toEqual({ query: 'zzz', matches: [], count: 0 });
    // A model may put the search words in "text".
    expect(notes({ action: 'search', text: 'bread' }, { storage })).toMatchObject({ query: 'bread', count: 1 });
  });

  it('deletes by id, and never reuses a deleted id', () => {
    const storage = memoryStorage();
    notes({ action: 'add', text: 'a' }, { storage, now });
    notes({ action: 'add', text: 'b' }, { storage, now });
    expect(notes({ action: 'delete', id: 'n2' }, { storage })).toEqual({ ok: true, deletedId: 'n2' });
    expect(notes({ action: 'delete', id: 'n2' }, { storage })).toEqual({ error: 'Note not found', id: 'n2' });
    expect(notes({ action: 'list' }, { storage })).toMatchObject({ count: 1, notes: [{ id: 'n1' }] });
    expect(notes({ action: 'add', text: 'c' }, { storage, now })).toMatchObject({ id: 'n3' });
  });

  it('reports missing arguments and unknown actions', () => {
    const storage = memoryStorage();
    expect(notes({ action: 'add' }, { storage })).toEqual({ error: 'Missing "text"', action: 'add' });
    expect(notes({ action: 'add', text: '  ' }, { storage })).toMatchObject({ error: 'Missing "text"' });
    expect(notes({ action: 'search' }, { storage })).toEqual({ error: 'Missing "query"', action: 'search' });
    expect(notes({ action: 'delete' }, { storage })).toEqual({ error: 'Missing "id"', action: 'delete' });
    expect(notes({ action: 'purge' }, { storage })).toMatchObject({ error: 'Unknown action', action: 'purge' });
    expect(notes({}, { storage })).toMatchObject({ error: 'Unknown action', action: '' });
    expect(storage.data.size).toBe(0);
  });

  it('starts over from damaged storage, keeping what is still valid', () => {
    expect(readNotes(memoryStorage({ [NOTES_STORAGE_KEY]: '{not json' }))).toEqual({ notes: [], nextId: 1 });
    expect(readNotes(memoryStorage({ [NOTES_STORAGE_KEY]: '"a string"' }))).toEqual({ notes: [], nextId: 1 });
    const mixed = memoryStorage({
      [NOTES_STORAGE_KEY]: JSON.stringify({ notes: [{ id: 'n7', text: 'ok', createdAt: 'x' }, { id: 5 }, null, 'junk'] }),
    });
    expect(readNotes(mixed)).toEqual({ notes: [{ id: 'n7', text: 'ok', createdAt: 'x' }], nextId: 8 });
    expect(notes({ action: 'add', text: 'new' }, { storage: mixed, now })).toMatchObject({ id: 'n8' });
  });

  it('returns an error when storage throws or is missing', () => {
    const full: StorageLike = {
      getItem: () => null,
      setItem: () => {
        throw new Error('QuotaExceededError');
      },
    };
    expect(notes({ action: 'add', text: 'a' }, { storage: full })).toEqual({ error: 'STORAGE_ERROR', message: 'QuotaExceededError' });
    const unreadable: StorageLike = {
      getItem: () => {
        throw new Error('denied');
      },
      setItem: () => undefined,
    };
    expect(notes({ action: 'list' }, { storage: unreadable })).toEqual({ notes: [], count: 0 });
    // Plain Node has no localStorage... unless a newer Node provides one; both must not throw.
    expect(() => notes({ action: 'list' })).not.toThrow();
  });
});

describe('executeTool', () => {
  it('runs each tool by name', async () => {
    const storage = memoryStorage();
    const { fetch } = fakeFetch((url) =>
      url.includes('opensearch')
        ? json(['q', ['T'], [''], ['']])
        : url.includes('summary')
          ? json({ title: 'T', extract: 'E' })
          : new Response('page', { headers: { 'content-type': 'text/plain' } }),
    );
    const context = { fetch, storage, now: () => new Date('2026-12-31T12:00:00Z'), timeZone: 'UTC' };

    expect(await executeTool('calculator', { expression: '6*7' }, undefined, context)).toEqual({ result: 42 });
    expect(await executeTool('get_datetime', {}, undefined, context)).toMatchObject({ date: '2026-12-31', weekday: 'Thursday' });
    expect(await executeTool('wikipedia_search', { query: 't', lang: 'en' }, undefined, context)).toMatchObject({ title: 'T', extract: 'E' });
    expect(await executeTool('fetch_url', { url: 'https://example.com/' }, undefined, context)).toMatchObject({ text: 'page' });
    expect(await executeTool('notes', { action: 'add', text: 'x' }, undefined, context)).toMatchObject({ ok: true });
  });

  it('returns errors, and never rejects', async () => {
    expect(await executeTool('shell', {}, undefined)).toMatchObject({ error: 'Unknown tool "shell"' });
    expect(await executeTool('calculator', {}, AbortSignal.abort())).toMatchObject({ error: 'ABORTED' });
    const throwing = { get storage(): StorageLike { throw new Error('exploded'); } };
    expect(await executeTool('notes', { action: 'list' }, undefined, throwing)).toEqual({
      error: 'TOOL_FAILED',
      tool: 'notes',
      message: 'exploded',
    });
    // Arguments of the wrong type are handled by each tool.
    expect(await executeTool('calculator', { expression: { a: 1 } }, undefined)).toMatchObject({ error: 'Missing "expression"' });
    expect(await executeTool('fetch_url', { url: null }, undefined)).toMatchObject({ error: 'INVALID_URL' });
  });
});
