/// <reference types="vite/client" />
/**
 * Text-to-speech worker: Hebrew (ReNikud G2P) and English (espeak-ng) text ->
 * IPA -> Piper VITS voice -> audio. Everything runs on the CPU through
 * single-threaded WebAssembly, in its own worker so the page and the LLM worker
 * are never blocked.
 */
import * as ort from 'onnxruntime-web/wasm';
// The self-hosted CPU-only runtime (the LLM worker's WASM fallback uses the same files).
import ortMjsUrl from 'onnxruntime-web/ort-wasm-simd-threaded.mjs?url';
import ortWasmUrl from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url';

import { TTS_NUM_THREADS } from '../runtime';
import { verbalizeHebrewNumbers } from './hebrewNumbers';
import { hasSpeech, phonemesToIds, sanitizeHebrewIpa, type PhonemeIdMap } from './piper';
import voiceJson from './piper-voice.json';
import { concatAudio } from './playback';
import type { TtsStage, TtsToUi, UiToTts } from './protocol';
import { decodeRenikud, prepareInput, stripNikud, type RenikudMeta } from './renikud';
import metaJson from './renikud-meta.json';
import { cleanForSpeech, splitScriptRuns, splitSentences } from './text';

interface WorkerScope {
  postMessage(message: TtsToUi, transfer?: Transferable[]): void;
  addEventListener(type: 'message', listener: (event: MessageEvent<UiToTts>) => void): void;
  location: { href: string };
}
const ctx = self as unknown as WorkerScope;
const post = (message: TtsToUi, transfer: Transferable[] = []): void => ctx.postMessage(message, transfer);
const absolute = (url: string): string => new URL(url, ctx.location.href).href;

// CPU only and always one thread, whether or not the page is cross-origin isolated.
ort.env.wasm.numThreads = TTS_NUM_THREADS;
ort.env.wasm.wasmPaths = { mjs: absolute(ortMjsUrl), wasm: absolute(ortWasmUrl) };
const SESSION_OPTIONS: ort.InferenceSession.SessionOptions = { executionProviders: ['wasm'] };

const meta: RenikudMeta = metaJson;
const voice = voiceJson as {
  sample_rate: number;
  inference: { noise_scale: number; length_scale: number; noise_w: number };
  speaker_id_map: Record<string, number>;
  phoneme_id_map: PhonemeIdMap;
};
const SPEAKER = { he: voice.speaker_id_map.noa ?? 0, en: voice.speaker_id_map.ljspeech ?? 1 } as const;

interface RemoteFile {
  /** Short name shown in the progress line. */
  name: string;
  url: string;
  /** Used for the progress total until the server reports the real size. */
  approxBytes: number;
}

const G2P_FILE: RemoteFile = {
  name: 'renikud.onnx',
  url: 'https://huggingface.co/renikud/renikud/resolve/main/model.onnx',
  approxBytes: 20_620_594,
};
const VOICE_FILE: RemoteFile = {
  name: 'he_IL-noa-medium.onnx',
  url: 'https://huggingface.co/thewh1teagle/piper-he-noa/resolve/main/he_IL-noa-medium.onnx',
  approxBytes: 77_056_101,
};
// espeak-ng compiled to WebAssembly, served with the site from public/tts/.
const phonemizerAsset = (file: string, approxBytes: number): RemoteFile => ({
  name: file,
  url: absolute(`${import.meta.env.BASE_URL}tts/${file}`),
  approxBytes,
});
const PHONEMIZER_JS = phonemizerAsset('piper_phonemize.js', 120_714);
const PHONEMIZER_WASM = phonemizerAsset('piper_phonemize.wasm', 635_212);
const PHONEMIZER_DATA = phonemizerAsset('piper_phonemize.data', 18_077_249);

const CACHE_NAME = 'web-llm-tts-v1';

class StageError extends Error {
  constructor(
    readonly stage: TtsStage,
    message: string,
  ) {
    super(message);
  }
}

function errorMessage(error: unknown): string {
  if (error instanceof Error) return error.message || error.name;
  if (typeof error === 'number') return `ONNX Runtime error code ${error} (often out of memory)`;
  return String(error);
}

/** The request being spoken; anything else is stale and stops at the next checkpoint. */
let currentId = 0;

/**
 * Loading is shared: a request that supersedes the one that started a download keeps
 * waiting for the same files, so load updates always go to the current request.
 */
type LoadUpdate =
  | { type: 'phase'; phase: 'downloading' | 'initializing' }
  | { type: 'progress'; file: string; loaded: number; total: number };
function notify(update: LoadUpdate): void {
  if (currentId !== 0) post({ ...update, id: currentId });
}

async function openCache(): Promise<Cache | null> {
  try {
    return await caches.open(CACHE_NAME);
  } catch {
    return null; // e.g. private browsing: just download every time
  }
}

/** Downloads a file with progress, keeping it in the Cache API for later visits. */
async function fetchCached(file: RemoteFile): Promise<Uint8Array> {
  const report = (loaded: number, total: number): void => notify({ type: 'progress', file: file.name, loaded, total });
  report(0, file.approxBytes);
  try {
    const cache = await openCache();
    const hit = await cache?.match(file.url).catch(() => undefined);
    if (hit) {
      const bytes = new Uint8Array(await hit.arrayBuffer());
      report(bytes.length, bytes.length);
      return bytes;
    }

    const response = await fetch(file.url);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const declared = Number(response.headers.get('content-length'));
    // A compressed response reports its compressed size, which is not what the reader counts.
    const total = declared > 0 && !response.headers.get('content-encoding') ? declared : file.approxBytes;

    let bytes: Uint8Array;
    if (response.body) {
      const reader = response.body.getReader();
      let buffer = new Uint8Array(total);
      let loaded = 0;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        if (loaded + value.length > buffer.length) {
          const grown = new Uint8Array(Math.max(buffer.length * 2, loaded + value.length));
          grown.set(buffer.subarray(0, loaded));
          buffer = grown;
        }
        buffer.set(value, loaded);
        loaded += value.length;
        report(loaded, Math.max(total, loaded));
      }
      bytes = loaded === buffer.length ? buffer : buffer.slice(0, loaded);
    } else {
      bytes = new Uint8Array(await response.arrayBuffer());
    }
    report(bytes.length, bytes.length);

    try {
      await cache?.put(file.url, new Response(bytes.slice().buffer, { headers: { 'content-length': String(bytes.length) } }));
    } catch (error) {
      console.warn(`[tts] could not cache ${file.name}`, error); // quota: still usable this session
    }
    return bytes;
  } catch (error) {
    throw new StageError('download', `Could not download ${file.name}: ${errorMessage(error)}`);
  }
}

/** Caches a successful load forever; a failed one is forgotten so the next click retries. */
function lazy<T>(load: () => Promise<T>): () => Promise<T> {
  let pending: Promise<T> | null = null;
  return () => {
    pending ??= load().catch((error: unknown) => {
      pending = null;
      throw error;
    });
    return pending;
  };
}

interface Models {
  g2p: ort.InferenceSession;
  piper: ort.InferenceSession;
}

const loadModels = lazy<Models>(async () => {
  // Announce both files first so the overall percentage does not jump.
  notify({ type: 'progress', file: VOICE_FILE.name, loaded: 0, total: VOICE_FILE.approxBytes });
  const g2pBytes = await fetchCached(G2P_FILE);
  const voiceBytes = await fetchCached(VOICE_FILE);
  notify({ type: 'phase', phase: 'initializing' });
  try {
    const g2p = await ort.InferenceSession.create(g2pBytes, SESSION_OPTIONS);
    const piper = await ort.InferenceSession.create(voiceBytes, SESSION_OPTIONS);
    return { g2p, piper };
  } catch (error) {
    throw new StageError('load', `Could not load the voice model: ${errorMessage(error)}`);
  }
});

interface PhonemizeModule {
  callMain(args: string[]): unknown;
}
type PhonemizeFactory = (options: Record<string, unknown>) => Promise<PhonemizeModule>;
interface Phonemizer {
  phonemize(text: string): string;
}

/** espeak-ng is only needed for Latin-script text, so it loads on first use. */
const loadPhonemizer = lazy<Phonemizer>(async () => {
  notify({ type: 'progress', file: PHONEMIZER_DATA.name, loaded: 0, total: PHONEMIZER_DATA.approxBytes });
  const script = await fetchCached(PHONEMIZER_JS);
  const wasm = await fetchCached(PHONEMIZER_WASM);
  const data = await fetchCached(PHONEMIZER_DATA);
  notify({ type: 'phase', phase: 'initializing' });
  try {
    // The Emscripten glue is a classic (UMD) script and module workers have no
    // importScripts, so evaluate it and take the factory it declares.
    const source = new TextDecoder().decode(script);
    const factory = new Function(`${source}\n;return createPiperPhonemize;`)() as PhonemizeFactory;
    let lines: string[] = [];
    let errors: string[] = [];
    const module = await factory({
      print: (line: string) => lines.push(line),
      printErr: (line: string) => errors.push(line),
      noInitialRun: true,
      wasmBinary: wasm.buffer,
      // Hand over the espeak-ng data we already downloaded instead of letting the glue fetch it.
      getPreloadedPackage: () => data.buffer,
      locateFile: (url: string) => url,
    });
    return {
      phonemize(text) {
        lines = [];
        errors = [];
        module.callMain(['-l', 'en-us', '--input', JSON.stringify([{ text }]), '--espeak_data', '/espeak-ng-data']);
        let phonemes = '';
        for (const line of lines) {
          let parsed: { phonemes?: unknown };
          try {
            parsed = JSON.parse(line) as { phonemes?: unknown };
          } catch {
            continue; // not a result line
          }
          if (Array.isArray(parsed.phonemes)) phonemes += parsed.phonemes.join('');
        }
        if (lines.length === 0 && errors.length > 0) throw new Error(errors.join(' '));
        return phonemes;
      },
    };
  } catch (error) {
    throw new StageError('load', `Could not start the English phonemizer: ${errorMessage(error)}`);
  }
});

/** Resolves in a new macrotask, letting a queued `cancel` / `speak` message be delivered. */
function yieldToEventLoop(): Promise<void> {
  return new Promise((resolve) => {
    const channel = new MessageChannel();
    channel.port1.onmessage = () => {
      channel.port1.close();
      resolve();
    };
    channel.port2.postMessage(null);
  });
}

const int64 = (values: readonly number[], dims: number[]): ort.Tensor =>
  new ort.Tensor('int64', BigInt64Array.from(values, (v) => BigInt(v)), dims);

async function hebrewToIpa(text: string, g2p: ort.InferenceSession): Promise<string> {
  const input = prepareInput(stripNikud(verbalizeHebrewNumbers(text)), meta);
  const length = input.ids.length;
  const output = await g2p.run({
    input_ids: int64(input.ids, [1, length]),
    attention_mask: int64(new Array<number>(length).fill(1), [1, length]),
  });
  const logits = (name: string): { data: Float32Array; classes: number } => {
    const tensor = output[name];
    if (!tensor) throw new Error(`G2P model returned no ${name}`);
    return { data: tensor.data as Float32Array, classes: tensor.dims[2] ?? 1 };
  };
  const ipa = decodeRenikud(
    input,
    { consonant: logits('consonant_logits'), vowel: logits('vowel_logits'), stress: logits('stress_logits') },
    meta,
  );
  return sanitizeHebrewIpa(ipa);
}

async function synthesize(ipa: string, speaker: number, piper: ort.InferenceSession): Promise<Float32Array> {
  const ids = phonemesToIds(ipa, voice.phoneme_id_map);
  const { noise_scale, length_scale, noise_w } = voice.inference;
  const output = await piper.run({
    input: int64(ids, [1, ids.length]),
    input_lengths: int64([ids.length], [1]),
    scales: new ort.Tensor('float32', Float32Array.from([noise_scale, length_scale, noise_w]), [3]),
    sid: int64([speaker], [1]),
  });
  const audio = output[piper.outputNames[0] ?? 'output'];
  if (!audio) throw new Error('The voice model returned no audio');
  return audio.data as Float32Array;
}

let modelsReady = false;
let phonemizerReady = false;

async function speak(id: number, text: string): Promise<void> {
  const stale = (): boolean => id !== currentId;
  if (stale()) return;
  try {
    const sentences = splitSentences(cleanForSpeech(text));
    if (sentences.length > 0) {
      if (!modelsReady) post({ type: 'phase', id, phase: 'downloading' });
      const models = await loadModels();
      modelsReady = true;
      if (stale()) return;
      post({ type: 'phase', id, phase: 'synthesizing' });

      for (let index = 0; index < sentences.length; index++) {
        const parts: Float32Array[] = [];
        for (const run of splitScriptRuns(sentences[index]!)) {
          let ipa: string;
          if (run.lang === 'en') {
            if (!phonemizerReady) post({ type: 'phase', id, phase: 'downloading' });
            const phonemizer = await loadPhonemizer();
            if (stale()) return;
            if (!phonemizerReady) post({ type: 'phase', id, phase: 'synthesizing' });
            phonemizerReady = true;
            ipa = phonemizer.phonemize(run.text);
          } else {
            ipa = await hebrewToIpa(run.text, models.g2p);
          }
          if (!hasSpeech(ipa, voice.phoneme_id_map)) continue; // punctuation only
          parts.push(await synthesize(ipa, SPEAKER[run.lang], models.piper));
          // Inference blocks the worker, so give a pending cancel a chance between runs.
          await yieldToEventLoop();
          if (stale()) return;
        }
        // Copy: the tensor data may be a view the runtime still owns.
        const samples = concatAudio(parts);
        post({ type: 'audio', id, index, sampleRate: voice.sample_rate, samples }, [samples.buffer]);
      }
    }
    post({ type: 'done', id, sentences: sentences.length });
  } catch (error) {
    console.error('[tts] failed', error);
    if (stale()) return;
    const stage = error instanceof StageError ? error.stage : 'synthesize';
    post({ type: 'error', id, stage, message: errorMessage(error) });
  }
}

/** Requests run strictly one after another; a superseded one returns at its next checkpoint. */
let queue: Promise<void> = Promise.resolve();

ctx.addEventListener('message', (event) => {
  const message = event.data;
  switch (message.type) {
    case 'cancel':
      currentId = 0;
      break;
    case 'speak':
      currentId = message.id;
      queue = queue.then(() => speak(message.id, message.text));
      break;
  }
});
