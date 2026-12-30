# web-llm · Hebrew Gemma 3 270M

Chat in Hebrew with a small language model that runs **entirely in your browser**. No server, no API key —
nothing you type leaves your device.

**Live:** https://amitmtrn.github.io/web-llm/

## The model

The app has exactly one model: **Hebrew Gemma 3 270M (8-bit)**, Amit's fine-tune of Gemma 3 270M for Hebrew chat,
exported to ONNX for Transformers.js.

- **Hosted in this repository, served by GitHub Pages.** The exported model lives in
  `public/models/hebrew-gemma-270m/` as ordinary git files (no git LFS) and is deployed with the site, so the
  browser gets it from the same origin as the app: `https://amitmtrn.github.io/web-llm/models/hebrew-gemma-270m/…`.
  Nothing is downloaded from the Hugging Face Hub or any other host for the chat model.
- **Chunked external data.** GitHub rejects files of 100 MB or more, so the weights are split: a small graph file,
  `onnx/model_q4.onnx` (372 KB), plus four external-data chunks `onnx/model_q4.onnx_data`, `_data_1`, `_data_2`
  and `_data_3` (90 + 90 + 90 + 59 MB). `config.json` declares them with
  `"transformers.js_config": { "use_external_data_format": 4 }`, and Transformers.js fetches and joins them.
  With `tokenizer.json` (33 MB) and the small config files the download is about **364 MB**.
- **8-bit, despite the file name.** The weights are int8-quantized. The file is called `model_q4.onnx` only so that
  `dtype: 'q4'` resolves to it; the UI says "8-bit" and never claims 4-bit.
- **It is tiny.** Expect fluent Hebrew and frequently wrong facts.

### Generation defaults

Chosen for this model (`src/generation.ts`):

| Setting | Default | Notes |
| --- | --- | --- |
| Decoding | greedy (`do_sample: false`) | passed explicitly, because the model's `generation_config.json` says `do_sample: true` |
| `repetition_penalty` | 1.0 | off; higher values make this model ramble |
| `no_repeat_ngram_size` | 3 | stops loops |
| `max_new_tokens` | 200 | **Settings → Max new tokens** |
| System prompt | none | the model was trained on plain user / assistant turns, so no system message is sent |

**Settings → Temperature** is 0 (greedy) by default. Raising it switches to sampling with that temperature,
`top_p` 0.9 and `top_k` 64 (repetition penalty and n-gram size unchanged). A system prompt can be typed in
**Settings**; it is empty by default.

`no_repeat_ngram_size` works on sub-word tokens, so it occasionally forces a misspelling to avoid a repeat
(for example "אביאב" for "אביב").

## How it works

- **CPU only, via WebAssembly** — inference always runs on the ONNX Runtime Web **WASM** backend
  (`device: 'wasm'`), single-threaded. There is no GPU backend (never WebGPU) and no feature detection, so the app
  behaves the same in **Chrome, Firefox and Safari** (desktop and mobile). The badge at the top right shows
  `WASM (CPU) · 8-bit`.
- **[Transformers.js](https://huggingface.co/docs/transformers.js)** (`@huggingface/transformers` 4.4.0) loads the
  model from this site. The worker sets

  ```ts
  env.allowLocalModels = true;
  env.allowRemoteModels = false;             // no Hub fallback
  env.localModelPath = '/web-llm/models/';   // import.meta.env.BASE_URL + 'models/'
  ```

  and calls `pipeline('text-generation', 'hebrew-gemma-270m', { device: 'wasm', dtype: 'q4', progress_callback })`.
  `localModelPath` has to be a root-relative path, not an absolute `https://…` URL: Transformers.js 4.4.0 only
  looks for local files when the path is not a URL, and otherwise fails with "Tokenizer files are unavailable".
- **One request per file** — before loading, Transformers.js asks for every local file once just to read its size
  and then a second time for the content. `src/probeFetch.ts` (installed as `env.fetch`) hands the first response
  to the second request, so each 90 MB chunk is requested once.
- **Single-threaded on purpose** — WASM threads need `SharedArrayBuffer`, which browsers only expose on
  cross-origin-isolated pages (COOP/COEP response headers). GitHub Pages cannot send those headers, so the worker
  sets `env.backends.onnx.wasm.numThreads = 1` and nothing in the app depends on cross-origin isolation.
- **Web Worker** — the pipeline lives in `src/worker.ts`, so downloading, compiling and generating never block the
  page. The UI and the worker talk over a small typed protocol (`src/protocol.ts`):
  - UI → worker: `load`, `generate`, `stop`
  - worker → UI: `progress`, `ready`, `token`, `done`, `error`
- **Chat** — the conversation is kept as `{ role, content }[]`. Each turn sends the (trimmed) history, preceded by
  a system message only if you set one, straight to the pipeline, which applies the model's own Gemma chat template
  (`<start_of_turn>user … <end_of_turn>`). Tokens are streamed back with `TextStreamer`; **Stop** interrupts
  generation through `InterruptableStoppingCriteria`.
- **Right-to-left** — messages and the input use `dir="auto"` (and `lang="he"`), so Hebrew renders right-to-left
  and an English message still renders left-to-right.
- **First load downloads the model, later loads are cached** — nothing is downloaded until you press
  **Load model**; the progress bar covers the tokenizer and all four weight chunks. Transformers.js then stores the
  files (and the ONNX Runtime WASM binary) in the browser's Cache API, so later visits load from disk without
  requesting them again. To free the space, or to pick up a re-exported model published under the same file names,
  clear the site data for `amitmtrn.github.io` in your browser settings.
- The ONNX Runtime files (`ort-wasm-simd-threaded.wasm`, ~14.8 MB, ~3.9 MB gzipped, plus its small `.mjs` loader)
  are bundled with the site and served from `/web-llm/assets/` rather than a CDN. Only this CPU build is shipped.
  The only third-party requests are the text-to-speech models (below), on the first click of a 🔊 button.

## Read aloud (Hebrew text-to-speech)

Every finished reply has a 🔊 button that reads it aloud, also fully on this device and also **CPU / WASM only**
(single-threaded, never WebGPU). Click it again (⏹) to stop; clicking another reply's button switches to that one,
and **Clear** stops speech.

- **Pipeline** — text → IPA phonemes → [Piper](https://github.com/OHF-Voice/piper1-gpl) VITS voice → 22.05 kHz mono audio:
  - Hebrew: the [ReNikud](https://huggingface.co/renikud/renikud) G2P model (~21 MB) predicts consonant, vowel and
    stress for every letter of unpointed text; `src/tts/renikud.ts` is a port of its reference decoder. Vowel
    points (niqqud) in the input are stripped first.
  - English (any Latin-script run): espeak-ng compiled to WebAssembly (`public/tts/piper_phonemize.*`, ~19 MB). It
    is fetched only when a reply actually contains Latin letters.
  - Voice: [`thewh1teagle/piper-he-noa`](https://huggingface.co/thewh1teagle/piper-he-noa) (~77 MB), which has a
    Hebrew speaker ("noa") and an English one; each run of text is spoken by the matching speaker.
- **Text handling** — markdown, code blocks, URLs and emoji are removed; the text is split into sentences (at most
  ~200 characters each) and every sentence into Hebrew / English runs. Numbers inside Hebrew text are spelled out in
  Hebrew (`270` → "מאתיים ושבעים", `3.5` → "שלוש נקודה חמש", `50%` → "חמישים אחוז"); espeak-ng reads the numbers
  in English runs.
- **Its own Web Worker** — `src/tts/worker.ts` runs both models with `onnxruntime-web` (the same bundled CPU
  runtime as the chat model, `numThreads = 1`), separate from the LLM worker. Sentences are synthesized one by one
  and playback (Web Audio) starts as soon as the first one is ready.
- **Downloaded on the first click, then cached** — nothing is fetched until you first press 🔊. The two models come
  from the Hugging Face Hub (~98 MB together) with a progress line under the message, and are kept in the Cache API
  (`web-llm-tts-v1`), so later visits start from disk.
- **System voice (optional)** — if your browser has a Hebrew `speechSynthesis` voice, **Settings → Read-aloud
  voice** lets you use it instead of the downloaded model. The downloaded voice stays the default.
- If something fails (download, model load, audio), the reason is shown under the message and the button goes back
  to 🔊 so you can retry.

Limits: the voice reads unpointed Hebrew with a model, so some words (names, rare words, ambiguous spellings) are
mispronounced; numbers are read in the plain counting form without gender agreement; other scripts (Arabic,
Cyrillic, …) are skipped. Synthesis runs on one CPU core: expect a pause of a few seconds before a long first
sentence starts, and longer on phones.

## Speed and browser support

- Works in any current **Chrome / Edge, Firefox and Safari** (desktop and mobile): it needs only WebAssembly
  (with SIMD), module Web Workers and the Cache API.
- It runs on **one CPU core**, so it is slow compared with a GPU or a server: roughly 7-13 tokens per second in
  headless Chrome on a desktop CPU in a quick check, and less on a phone. Longer conversations are slower, because
  the whole history is re-read on every turn. The measured tokens/second of the last reply is shown under the
  composer.
- After the download, loading takes a few seconds to initialize (about 3-5 s from the browser cache on a desktop).
- You need enough free memory: the 364 MB of files plus working memory, so expect well over 1 GB for the tab.
  Low-memory phones may fail to load it.
- Settings (system prompt, temperature, max new tokens, read-aloud voice) are remembered in `localStorage`.

## Run locally

Requires Node.js 22 or newer.

```sh
npm ci           # install dependencies
npm run dev      # dev server at http://localhost:5173/web-llm/
npm test         # unit tests (vitest)
npm run build    # type-check and build into dist/
npm run preview  # serve the production build at http://localhost:4173/web-llm/
```

## Project layout

```
index.html            page shell
src/main.ts           UI: DOM, events, rendering, worker wiring
src/worker.ts         Web Worker: Transformers.js pipeline (WASM, single-threaded), streaming, stop
src/protocol.ts       typed UI ⇄ worker messages
src/chat.ts           building the messages sent to the model (optional system prompt, history trimming)
src/state.ts          app state reducer (idle / loading / ready / generating / error)
src/progress.ts       download progress aggregation across files
src/runtime.ts        the fixed runtime config: { device: 'wasm', dtype: 'q4' }, 1 thread
src/models.ts         the one model (id, label, size, chunks) and where its files are served from
src/generation.ts     generation defaults and the arguments passed to the pipeline
src/probeFetch.ts     fetch wrapper: one request per model file instead of two
src/tts/worker.ts     Web Worker: text -> phonemes -> Piper voice (onnxruntime-web WASM, single-threaded)
src/tts/controller.ts UI side of speech: worker wiring, Web Audio playback queue, system-voice fallback
src/tts/protocol.ts   typed UI ⇄ TTS worker messages
src/tts/text.ts       cleaning chat text, sentence splitting, Hebrew / English run splitting
src/tts/hebrewNumbers.ts  numbers -> Hebrew words
src/tts/renikud.ts    ReNikud G2P tokenizer and decoder (+ renikud-meta.json: its vocabulary tables)
src/tts/piper.ts      phonemes -> Piper input ids (+ piper-voice.json: the voice's phoneme table)
src/tts/playback.ts   ordering and timing of streamed sentence audio
public/models/hebrew-gemma-270m/  the model: configs, tokenizer, onnx/model_q4.onnx + 4 external-data chunks
public/tts/           espeak-ng WebAssembly build (English phonemizer), served as static files
tests/                vitest unit tests for the pure modules above
```

`chat.ts`, `state.ts`, `progress.ts`, `runtime.ts`, `models.ts`, `generation.ts`, `probeFetch.ts` and the `tts/` modules `text.ts`,
`hebrewNumbers.ts`, `renikud.ts`, `piper.ts` and `playback.ts` are pure logic: they import neither Transformers.js,
ONNX Runtime nor the DOM, which is what makes them unit-testable in plain Node.

For debugging, `window.__ttsLastAudio` holds `{ sampleRate, samples }` (a `Float32Array`) of the last message
spoken with the voice model.

## Deployment

Pushing to `main` (or running the workflow manually) triggers `.github/workflows/deploy.yml`, which runs
`npm ci`, `npm test` and `npm run build`, uploads `dist/` as a Pages artifact and deploys it with
`actions/deploy-pages`. Vite copies `public/` into `dist/`, so the model (364 MB) is part of that artifact; a
GitHub Pages site may be up to 1 GB. `tests/models.test.ts` fails the build if a model file is missing or reaches
100 MB.

One-time setup: in the repository's **Settings → Pages**, set **Source** to **GitHub Actions**.

The site is served from a sub-path, so `vite.config.ts` sets `base: '/web-llm/'`; the worker chunk and the ONNX
Runtime assets are all emitted under `/web-llm/assets/` and the model is requested from `/web-llm/models/hebrew-gemma-270m/`. It also aliases `onnxruntime-web/webgpu` (what Transformers.js
imports) to the CPU-only `onnxruntime-web/wasm` entry, which keeps the 28.7 MB GPU-capable runtime out of the build.

## Credits

- [ReNikud](https://huggingface.co/renikud/renikud) Hebrew grapheme-to-phoneme model — CC BY 4.0.
- [Piper Hebrew "noa" voice](https://huggingface.co/thewh1teagle/piper-he-noa) by thewh1teagle — CC BY 4.0.
- [espeak-ng](https://github.com/espeak-ng/espeak-ng) (English phonemes) — GPL-3.0. The WebAssembly build in
  `public/tts/` (`piper_phonemize.js`, `.wasm`, `.data`) comes unmodified from the npm package
  [`@diffusionstudio/piper-wasm`](https://www.npmjs.com/package/@diffusionstudio/piper-wasm) 1.0.0 (MIT packaging).
- [Gemma 3 270M](https://huggingface.co/google/gemma-3-270m) by Google, fine-tuned for Hebrew; use of the model is
  subject to the [Gemma Terms of Use](https://ai.google.dev/gemma/terms).
- [Transformers.js](https://github.com/huggingface/transformers.js) and
  [ONNX Runtime Web](https://onnxruntime.ai/) run the models.
