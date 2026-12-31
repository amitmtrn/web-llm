/**
 * The agent's five tools. They run on the page (not in the model worker), use only
 * browser APIs, and never throw: every failure comes back as an `{ error, … }` object
 * the model can read. Everything they touch (fetch, storage, the clock) can be injected,
 * so the unit tests run in plain Node.
 */
import { calculator, type CalculatorResult } from './calculator';
import { TOOL_NAMES, type ToolName } from './format';

export { calculator, type CalculatorResult };

export interface ToolError {
  error: string;
  [detail: string]: unknown;
}

/** The part of `localStorage` the notes tool needs. */
export interface StorageLike {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
}

export interface ToolContext {
  /** Defaults to the global `fetch`. */
  fetch?: typeof fetch;
  /** Defaults to `localStorage`. */
  storage?: StorageLike;
  /** Defaults to the current time. */
  now?: () => Date;
  /** Defaults to the browser's time zone. */
  timeZone?: string;
  /** Network timeout per tool call. Defaults to {@link TOOL_TIMEOUT_MS}. */
  timeoutMs?: number;
}

export const TOOL_TIMEOUT_MS = 10_000;
export const WIKIPEDIA_SUMMARY_CHARS = 500;
export const FETCH_TEXT_CHARS = 800;
export const NOTES_STORAGE_KEY = 'web-llm-agent-notes-v1';

const errorMessage = (error: unknown): string => (error instanceof Error ? error.message : String(error));
const asString = (value: unknown): string => (typeof value === 'string' ? value : typeof value === 'number' ? String(value) : '');

/** Cuts text to about `max` characters, at a word boundary when there is one nearby. */
export function truncateText(text: string, max: number): { text: string; truncated: boolean } {
  if (text.length <= max) return { text, truncated: false };
  const cut = text.slice(0, max);
  const space = cut.lastIndexOf(' ');
  return { text: `${(space > max * 0.6 ? cut.slice(0, space) : cut).trimEnd()}…`, truncated: true };
}

// ---------------------------------------------------------------------------
// Timeout + cancellation
// ---------------------------------------------------------------------------

const ABORTED: Readonly<ToolError> = Object.freeze({ error: 'ABORTED', message: 'The request was cancelled.' });

interface Deadline {
  signal: AbortSignal;
  timedOut(): boolean;
  dispose(): void;
}

/** A signal that aborts when `signal` does or after `ms`, whichever comes first. */
function deadline(signal: AbortSignal | undefined, ms: number): Deadline {
  const controller = new AbortController();
  let timedOut = false;
  const onAbort = (): void => controller.abort();
  if (signal?.aborted) controller.abort();
  else signal?.addEventListener('abort', onAbort, { once: true });
  const timer = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, ms);
  return {
    signal: controller.signal,
    timedOut: () => timedOut,
    dispose: () => {
      clearTimeout(timer);
      signal?.removeEventListener('abort', onAbort);
    },
  };
}

/** The error for a request that was cut short, or null if it failed for another reason. */
function cutShort(limit: Deadline): ToolError | null {
  if (!limit.signal.aborted) return null;
  return limit.timedOut() ? { error: 'TIMEOUT', message: 'The request took too long.' } : { ...ABORTED };
}

class HttpError extends Error {
  constructor(readonly status: number) {
    super(`HTTP ${status}`);
  }
}

// ---------------------------------------------------------------------------
// wikipedia_search
// ---------------------------------------------------------------------------

export type WikipediaLang = 'he' | 'en';

export interface WikipediaResult {
  title: string;
  extract: string;
  url: string;
}

interface WikiPage {
  title: string;
  extract: string;
  url: string;
  disambiguation: boolean;
}

const wikiPageUrl = (lang: WikipediaLang, title: string): string =>
  `https://${lang}.wikipedia.org/wiki/${encodeURIComponent(title.replace(/ /g, '_'))}`;

async function fetchJson(fetcher: typeof fetch, url: string, signal: AbortSignal): Promise<unknown> {
  const response = await fetcher(url, { signal });
  if (!response.ok) throw new HttpError(response.status);
  return response.json();
}

async function wikiRestSummary(fetcher: typeof fetch, lang: WikipediaLang, title: string, signal: AbortSignal): Promise<WikiPage | null> {
  const data = (await fetchJson(
    fetcher,
    `https://${lang}.wikipedia.org/api/rest_v1/page/summary/${encodeURIComponent(title)}`,
    signal,
  )) as { title?: unknown; extract?: unknown; type?: unknown; content_urls?: { desktop?: { page?: unknown } } } | null;
  const extract = asString(data?.extract).trim();
  if (extract === '') return null;
  const resolved = asString(data?.title) || title;
  return {
    title: resolved,
    extract,
    url: asString(data?.content_urls?.desktop?.page) || wikiPageUrl(lang, resolved),
    disambiguation: data?.type === 'disambiguation',
  };
}

async function wikiQueryExtract(fetcher: typeof fetch, lang: WikipediaLang, title: string, signal: AbortSignal): Promise<WikiPage | null> {
  const data = (await fetchJson(
    fetcher,
    `https://${lang}.wikipedia.org/w/api.php?action=query&prop=extracts&exintro&explaintext&titles=${encodeURIComponent(title)}&format=json&origin=*`,
    signal,
  )) as { query?: { pages?: Record<string, { title?: unknown; extract?: unknown }> } } | null;
  for (const page of Object.values(data?.query?.pages ?? {})) {
    const extract = asString(page?.extract).trim();
    if (extract === '') continue;
    const resolved = asString(page.title) || title;
    return { title: resolved, extract, url: wikiPageUrl(lang, resolved), disambiguation: false };
  }
  return null;
}

/** REST summary first; the action API if that request fails or has no text. */
async function wikiSummary(fetcher: typeof fetch, lang: WikipediaLang, title: string, signal: AbortSignal): Promise<WikiPage | null> {
  try {
    const page = await wikiRestSummary(fetcher, lang, title, signal);
    if (page) return page;
  } catch (error) {
    if (signal.aborted) throw error;
  }
  return wikiQueryExtract(fetcher, lang, title, signal);
}

export async function wikipediaSearch(
  args: { query?: unknown; lang?: unknown },
  context: ToolContext = {},
  signal?: AbortSignal,
): Promise<WikipediaResult | ToolError> {
  const query = asString(args.query).trim();
  const lang: WikipediaLang = args.lang === 'en' ? 'en' : 'he';
  if (query === '') return { error: 'Missing "query"', lang };
  if (signal?.aborted) return { ...ABORTED, query, lang };

  const fetcher = context.fetch ?? fetch;
  const limit = deadline(signal, context.timeoutMs ?? TOOL_TIMEOUT_MS);
  try {
    const search = await fetchJson(
      fetcher,
      `https://${lang}.wikipedia.org/w/api.php?action=opensearch&search=${encodeURIComponent(query)}&limit=3&format=json&origin=*`,
      limit.signal,
    );
    const found: unknown = Array.isArray(search) ? search[1] : [];
    const titles = (Array.isArray(found) ? found : []).filter((t): t is string => typeof t === 'string' && t !== '');

    // The first hit with real text wins; a disambiguation page is only used if nothing else has any.
    let fallback: WikiPage | null = null;
    let page: WikiPage | null = null;
    for (const title of titles) {
      const candidate = await wikiSummary(fetcher, lang, title, limit.signal);
      if (candidate === null) continue;
      if (!candidate.disambiguation) {
        page = candidate;
        break;
      }
      fallback ??= candidate;
    }
    page ??= fallback;
    if (page === null) return { error: 'No Wikipedia article found', query, lang };
    return { title: page.title, extract: truncateText(page.extract, WIKIPEDIA_SUMMARY_CHARS).text, url: page.url };
  } catch (error) {
    const cut = cutShort(limit);
    if (cut) return { ...cut, query, lang };
    if (error instanceof HttpError) return { error: 'HTTP_ERROR', status: error.status, query, lang };
    return { error: 'NETWORK_ERROR', message: errorMessage(error), query, lang };
  } finally {
    limit.dispose();
  }
}

// ---------------------------------------------------------------------------
// get_datetime
// ---------------------------------------------------------------------------

export interface DatetimeResult {
  /** Local time with its UTC offset, e.g. `2026-12-31T14:05:09+02:00`. */
  iso: string;
  /** `YYYY-MM-DD`, local. */
  date: string;
  /** `HH:MM`, 24-hour, local. */
  time: string;
  /** English weekday name, e.g. `Thursday`. */
  weekday: string;
  /** IANA zone, e.g. `Asia/Jerusalem`. */
  timezone: string;
  /** e.g. `+02:00`. */
  utcOffset: string;
}

export function getDatetime(context: ToolContext = {}): DatetimeResult | ToolError {
  try {
    const now = context.now?.() ?? new Date();
    const timeZone = context.timeZone ?? new Intl.DateTimeFormat().resolvedOptions().timeZone;
    const parts = new Intl.DateTimeFormat('en-US', {
      timeZone,
      hourCycle: 'h23',
      year: 'numeric',
      month: '2-digit',
      day: '2-digit',
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
      weekday: 'long',
    }).formatToParts(now);
    const part = (type: Intl.DateTimeFormatPartTypes): string => parts.find((p) => p.type === type)?.value ?? '';
    const [year, month, day, hour, minute, second] = (['year', 'month', 'day', 'hour', 'minute', 'second'] as const).map(part) as [
      string, string, string, string, string, string,
    ];

    // The zone's wall-clock time read as if it were UTC, minus the real instant, is the offset.
    const wallClock = Date.UTC(Number(year), Number(month) - 1, Number(day), Number(hour), Number(minute), Number(second));
    const offsetMinutes = Math.round((wallClock - Math.floor(now.getTime() / 1000) * 1000) / 60_000);
    const absolute = Math.abs(offsetMinutes);
    const pad = (n: number): string => String(n).padStart(2, '0');
    const utcOffset = `${offsetMinutes < 0 ? '-' : '+'}${pad(Math.floor(absolute / 60))}:${pad(absolute % 60)}`;

    const date = `${year}-${month}-${day}`;
    return {
      iso: `${date}T${hour}:${minute}:${second}${utcOffset}`,
      date,
      time: `${hour}:${minute}`,
      weekday: part('weekday'),
      timezone: timeZone,
      utcOffset,
    };
  } catch (error) {
    return { error: 'DATETIME_UNAVAILABLE', message: errorMessage(error) };
  }
}

// ---------------------------------------------------------------------------
// fetch_url
// ---------------------------------------------------------------------------

export interface FetchUrlResult {
  status: number;
  content_type: string;
  text: string;
  /** Present only when the text was cut. */
  truncated?: true;
}

/** More than this is never scanned, however large the page is. */
const MAX_BODY_CHARS = 400_000;

const HTML_ENTITIES: Readonly<Record<string, string>> = {
  amp: '&',
  lt: '<',
  gt: '>',
  quot: '"',
  apos: "'",
  nbsp: ' ',
};

/** Readable text of an HTML document: no scripts, styles, comments or tags, whitespace collapsed. */
export function htmlToText(html: string): string {
  return html
    .replace(/<!--[\s\S]*?-->/g, ' ')
    .replace(/<(script|style|noscript|template)\b[\s\S]*?<\/\1\s*>/gi, ' ')
    // A script or style block that is never closed hides everything after it.
    .replace(/<(script|style)\b[\s\S]*$/i, ' ')
    .replace(/<[^>]*>/g, ' ')
    .replace(/&(#x[0-9a-f]+|#\d+|[a-z]+);/gi, (entity, code: string) => {
      if (code[0] !== '#') return HTML_ENTITIES[code.toLowerCase()] ?? entity;
      const point = code[1] === 'x' || code[1] === 'X' ? parseInt(code.slice(2), 16) : parseInt(code.slice(1), 10);
      return point > 0 && point <= 0x10ffff ? String.fromCodePoint(point) : entity;
    })
    .replace(/\s+/g, ' ')
    .trim();
}

function readableBody(body: string, contentType: string): string {
  const type = contentType.toLowerCase();
  if (type.includes('json')) {
    try {
      return JSON.stringify(JSON.parse(body));
    } catch {
      // Not really JSON: fall through and treat it as text.
    }
  }
  if (type.includes('html') || type.includes('xml') || /^\s*<(!doctype|html)\b/i.test(body)) {
    return htmlToText(body.slice(0, MAX_BODY_CHARS));
  }
  return body.slice(0, MAX_BODY_CHARS).replace(/\s+/g, ' ').trim();
}

export async function fetchUrl(
  args: { url?: unknown },
  context: ToolContext = {},
  signal?: AbortSignal,
): Promise<FetchUrlResult | ToolError> {
  const raw = asString(args.url).trim();
  let url: URL;
  try {
    url = new URL(raw);
  } catch {
    return { error: 'INVALID_URL', url: raw, message: 'The URL must be a full http: or https: address.' };
  }
  if (url.protocol !== 'http:' && url.protocol !== 'https:') {
    return { error: 'INVALID_URL', url: raw, message: 'Only http: and https: URLs can be fetched.' };
  }

  if (signal?.aborted) return { ...ABORTED, url: url.href };
  const limit = deadline(signal, context.timeoutMs ?? TOOL_TIMEOUT_MS);
  try {
    // No cookies or other credentials are ever sent with a URL the model chose.
    const response = await (context.fetch ?? fetch)(url.href, { signal: limit.signal, credentials: 'omit' });
    if (!response.ok) return { error: 'HTTP_ERROR', status: response.status, url: url.href };
    const contentType = response.headers.get('content-type') ?? '';
    const { text, truncated } = truncateText(readableBody(await response.text(), contentType), FETCH_TEXT_CHARS);
    return { status: response.status, content_type: contentType, text, ...(truncated ? { truncated } : {}) };
  } catch (error) {
    const cut = cutShort(limit);
    if (cut) return { ...cut, url: url.href };
    if (error instanceof TypeError) {
      return {
        error: 'CORS_BLOCKED',
        url: url.href,
        message: 'Cannot fetch this URL from the browser due to CORS restrictions or network error.',
      };
    }
    return { error: 'FETCH_FAILED', url: url.href, message: errorMessage(error) };
  } finally {
    limit.dispose();
  }
}

// ---------------------------------------------------------------------------
// notes
// ---------------------------------------------------------------------------

export interface Note {
  id: string;
  text: string;
  createdAt: string;
}

export type NotesResult =
  | { ok: true; id: string; text: string }
  | { notes: Note[]; count: number }
  | { query: string; matches: Note[]; count: number }
  | { ok: true; deletedId: string };

interface NotesFile {
  /** Number of the next id, so a deleted note's id is never given out again. */
  nextId: number;
  notes: Note[];
}

function defaultStorage(): StorageLike | null {
  try {
    return typeof localStorage === 'undefined' ? null : localStorage;
  } catch {
    return null; // Reading `localStorage` itself can throw when storage is blocked.
  }
}

const isNote = (value: unknown): value is Note => {
  const note = value as Partial<Note> | null;
  return typeof note?.id === 'string' && typeof note.text === 'string' && typeof note.createdAt === 'string';
};

/** Reads the saved notes; anything missing or damaged counts as no notes. */
export function readNotes(storage: StorageLike): NotesFile {
  let notes: Note[] = [];
  let nextId = 1;
  try {
    const saved = JSON.parse(storage.getItem(NOTES_STORAGE_KEY) ?? 'null') as Partial<NotesFile> | null;
    if (Array.isArray(saved?.notes)) notes = saved.notes.filter(isNote);
    if (typeof saved?.nextId === 'number' && Number.isInteger(saved.nextId)) nextId = saved.nextId;
  } catch {
    // Unreadable storage or damaged JSON.
  }
  const highest = notes.reduce((max, note) => Math.max(max, Number(/^n(\d+)$/.exec(note.id)?.[1] ?? 0)), 0);
  return { notes, nextId: Math.max(nextId, highest + 1, 1) };
}

export function notes(
  args: { action?: unknown; text?: unknown; query?: unknown; id?: unknown },
  context: ToolContext = {},
): NotesResult | ToolError {
  const storage = context.storage ?? defaultStorage();
  if (storage === null) return { error: 'STORAGE_UNAVAILABLE', message: 'Notes cannot be saved in this browser.' };
  const action = asString(args.action);
  try {
    const file = readNotes(storage);
    const save = (next: NotesFile): void => storage.setItem(NOTES_STORAGE_KEY, JSON.stringify(next));

    switch (action) {
      case 'add': {
        const text = asString(args.text).trim();
        if (text === '') return { error: 'Missing "text"', action };
        const note: Note = { id: `n${file.nextId}`, text, createdAt: (context.now?.() ?? new Date()).toISOString() };
        save({ nextId: file.nextId + 1, notes: [...file.notes, note] });
        return { ok: true, id: note.id, text: note.text };
      }
      case 'list':
        return { notes: file.notes, count: file.notes.length };
      case 'search': {
        const query = (asString(args.query) || asString(args.text)).trim();
        if (query === '') return { error: 'Missing "query"', action };
        const needle = query.toLowerCase();
        const matches = file.notes.filter((note) => note.text.toLowerCase().includes(needle));
        return { query, matches, count: matches.length };
      }
      case 'delete': {
        const id = asString(args.id).trim();
        if (id === '') return { error: 'Missing "id"', action };
        if (!file.notes.some((note) => note.id === id)) return { error: 'Note not found', id };
        save({ nextId: file.nextId, notes: file.notes.filter((note) => note.id !== id) });
        return { ok: true, deletedId: id };
      }
      default:
        return { error: 'Unknown action', action, expected: ['add', 'list', 'search', 'delete'] };
    }
  } catch (error) {
    // For example the storage quota is full.
    return { error: 'STORAGE_ERROR', message: errorMessage(error) };
  }
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

export type ToolResult = WikipediaResult | CalculatorResult | DatetimeResult | FetchUrlResult | NotesResult | ToolError;

/** Runs one tool by name. Never throws or rejects. */
export async function executeTool(
  name: ToolName | string,
  args: Record<string, unknown>,
  signal?: AbortSignal,
  context: ToolContext = {},
): Promise<ToolResult> {
  try {
    if (signal?.aborted) return { ...ABORTED };
    switch (name) {
      case 'wikipedia_search':
        return await wikipediaSearch(args, context, signal);
      case 'calculator':
        return calculator(args);
      case 'get_datetime':
        return getDatetime(context);
      case 'fetch_url':
        return await fetchUrl(args, context, signal);
      case 'notes':
        return notes(args, context);
      default:
        return { error: `Unknown tool "${name}"`, available: [...TOOL_NAMES] };
    }
  } catch (error) {
    return { error: 'TOOL_FAILED', tool: name, message: errorMessage(error) };
  }
}
