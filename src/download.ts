/**
 * Downloads a file of a known size once and keeps it in the browser's Cache API.
 * No DOM or transformers imports; `fetch` and the cache are passed in by tests.
 */
import type { FileProgressEvent } from './progress';

export type FileCache = Pick<Cache, 'match' | 'put' | 'delete'>;

export interface FileIo {
  fetch: (url: string) => Promise<Response>;
  /** Resolves to null when there is no usable cache (e.g. private browsing). */
  openCache: () => Promise<FileCache | null>;
}

export function browserIo(cacheName: string): FileIo {
  return {
    fetch: (url) => fetch(url),
    openCache: async () => {
      try {
        return await caches.open(cacheName);
      } catch {
        return null;
      }
    },
  };
}

export interface CachedFile {
  readonly url: string;
  /** Name shown in the progress list. */
  readonly name: string;
  /** What the file is, for error messages. */
  readonly description: string;
  /** Exact size; a download or cache entry of another size is rejected. */
  readonly sizeBytes: number;
}

export interface FetchedFile {
  bytes: Uint8Array;
  fromCache: boolean;
}

/** The file from the cache or else from the network (and then cached). */
export async function fetchCachedFile(
  file: CachedFile,
  onProgress: (event: FileProgressEvent) => void,
  io: FileIo,
): Promise<FetchedFile> {
  const { url, name, description, sizeBytes: total } = file;
  const report = (loaded: number): void => onProgress({ file: name, status: 'progress', loaded, total });

  onProgress({ file: name, status: 'initiate' });
  report(0);

  const cache = await io.openCache();
  const cached = await readCached(cache, url);
  if (cached?.byteLength === total) {
    onProgress({ file: name, status: 'done', total });
    return { bytes: cached, fromCache: true };
  }
  if (cached) await cache?.delete(url).catch(() => false);

  const response = await io.fetch(url);
  if (!response.ok) throw new Error(`Failed to fetch ${description} (HTTP ${response.status})`);
  const bytes = await readBody(response, total, report);
  if (bytes === null) {
    throw new Error(`Failed to fetch ${description}: the file does not have the expected ${total} bytes`);
  }

  // Not fatal (e.g. the storage quota is full): it is just downloaded again next time.
  await cache
    ?.put(url, new Response(bytes, { headers: { 'content-length': String(total) } }))
    .catch((error: unknown) => console.warn(`[download] could not cache ${description}`, error));
  onProgress({ file: name, status: 'done', total });
  return { bytes, fromCache: false };
}

async function readCached(cache: FileCache | null, url: string): Promise<Uint8Array | null> {
  try {
    const hit = await cache?.match(url);
    return hit ? new Uint8Array(await hit.arrayBuffer()) : null;
  } catch {
    return null;
  }
}

/** Reads exactly `size` bytes; null if the body is shorter or longer than that. */
async function readBody(
  response: Response,
  size: number,
  report: (loaded: number) => void,
): Promise<Uint8Array<ArrayBuffer> | null> {
  const reader = response.body?.getReader();
  if (!reader) return null;
  const bytes = new Uint8Array(size);
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (loaded + value.byteLength > size) {
      await reader.cancel().catch(() => undefined);
      return null;
    }
    bytes.set(value, loaded);
    loaded += value.byteLength;
    report(loaded);
  }
  return loaded === size ? bytes : null;
}
