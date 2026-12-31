# web-llm · Hebrew Gemma 3 1B

Chat in Hebrew with a small language model that runs **entirely in your browser**. No server, no API key —
nothing you type leaves your device.

**Live:** https://amitmtrn.github.io/web-llm/

## The model

The app has exactly one model: **Hebrew Gemma 3 1B (4-bit/8-bit)**, Amit's fine-tune of Gemma 3 1B for Hebrew chat,
exported to ONNX for Transformers.js.

- **Hosted on the Hugging Face Hub:**
  [`amit7000/hebrew-gemma-3-1b-onnx`](https://huggingface.co/amit7000/hebrew-gemma-3-1b-onnx). The browser downloads
  it from `https://huggingface.co/amit7000/hebrew-gemma-3-1b-onnx/resolve/main/…`. No model file is committed to
  this repository, so the GitHub Pages site itself stays small.
- **Chunked external data.** The weights are a small graph file, `onnx/model_q4.onnx`, plus ten external-data
  chunks: `onnx/model_q4.onnx_data` and `_data_1` … `_data_9`. Transformers.js fetches and joins them. With the
  tokenizer and the small config files the download is about **863 MB**.
- **Hybrid q4/int8, despite the file name.** The weights mix 4-bit and 8-bit (int8) quantization. The file is called
  `model_q4.onnx` so that `dtype: 'q4'` resolves to it; the UI says "4-bit/8-bit".
- **It is small.** Expect fluent Hebrew and facts that can be wrong.
- **Gemma license.** The model is a Gemma derivative; using it is subject to the
  [Gemma Terms of Use](https://ai.google.dev/gemma/terms).

### Generation defaults

Chosen for this model (`src/generation.ts`):

| Setting | Default | Notes |
| --- | --- | --- |
| Decoding | greedy (`do_sample: false`) | passed explicitly, so the model's own `generation_config.json` cannot switch sampling on |
| `repetition_penalty` | 1.1 | stops repetition loops without making the model ramble |
| `no_repeat_ngram_size` | off (0) | not sent to the pipeline; see below |
| `max_new_tokens` | 200 | **Settings → Max new tokens** |
| System prompt | none | the model was trained on plain user / assistant turns, so no system message is sent |

**Settings → Temperature** is 0 (greedy) by default. Raising it switches to sampling with that temperature,
`top_p` 0.9 and `top_k` 64 (repetition penalty unchanged). A system prompt can be typed in
**Settings**; it is empty by default.

`no_repeat_ngram_size` works on sub-word tokens, and on the 1B model it distorted Hebrew spelling to avoid a
repeat. It is therefore disabled: when it is 0, `generationConfig()` leaves the argument out altogether, and
`repetition_penalty` 1.1 handles loops.

## How it works

- **CPU only, via WebAssembly** — inference always runs on the ONNX Runtime Web **WASM** backend
  (`device: 'wasm'`), single-threaded. There is no GPU backend (never WebGPU) and no feature detection, so the app
  behaves the same in **Chrome, Firefox and Safari** (desktop and mobile). The badge at the top right shows
  `WASM (CPU) · 4-bit/8-bit`.
- **[Transformers.js](https://huggingface.co/docs/transformers.js)** (`@huggingface/transformers` 4.4.0) loads the
  model from the Hugging Face Hub. The worker sets

  ```ts
  env.allowRemoteModels = true;
  env.allowLocalModels = false;   // never look under this site's /models/
  ```

  and calls
  `pipeline('text-generation', 'amit7000/hebrew-gemma-3-1b-onnx', { device: 'wasm', dtype: 'q4', progress_callback })`.
- **Download progress** — before downloading, Transformers.js reads each file's size from the Hub with a 1-byte
  Range request, then downloads the file once; the progress bar adds the files up by bytes.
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
  **Load model**; the progress bar covers the tokenizer and all ten weight chunks. Transformers.js then stores the
  files (and the ONNX Runtime WASM binary) in the browser's Cache API, so later visits load from disk without
  requesting them again. To free the space, or to pick up a re-exported model published under the same file names,
  clear the site data for `amitmtrn.github.io` in your browser settings.
- The ONNX Runtime files (`ort-wasm-simd-threaded.wasm`, ~14.8 MB, ~3.9 MB gzipped, plus its small `.mjs` loader)
  are bundled with the site and served from `/web-llm/assets/` rather than a CDN. Only this CPU build is shipped.
  The only third-party requests go to the Hugging Face Hub: the chat model when you press **Load model**, and the
  text-to-speech models (below) on the first click of a 🔊 button.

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
- It runs on **one CPU core**, so it is slow compared with a GPU or a server, and slower than the earlier 270M
  model; phones are slower still. Longer conversations are slower, because the whole history is re-read on every
  turn. The measured tokens/second of the last reply is shown under the composer.
- After the download, the model still has to be initialized from the browser cache on every load.
- You need enough free memory: the 863 MB of files plus working memory, so expect a few GB for the tab.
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
src/models.ts         the one model (Hub repo id, label, size, chunks) and its Hugging Face URLs
src/generation.ts     generation defaults and the arguments passed to the pipeline
src/tts/worker.ts     Web Worker: text -> phonemes -> Piper voice (onnxruntime-web WASM, single-threaded)
src/tts/controller.ts UI side of speech: worker wiring, Web Audio playback queue, system-voice fallback
src/tts/protocol.ts   typed UI ⇄ TTS worker messages
src/tts/text.ts       cleaning chat text, sentence splitting, Hebrew / English run splitting
src/tts/hebrewNumbers.ts  numbers -> Hebrew words
src/tts/renikud.ts    ReNikud G2P tokenizer and decoder (+ renikud-meta.json: its vocabulary tables)
src/tts/piper.ts      phonemes -> Piper input ids (+ piper-voice.json: the voice's phoneme table)
src/tts/playback.ts   ordering and timing of streamed sentence audio
public/tts/           espeak-ng WebAssembly build (English phonemizer), served as static files
tests/                vitest unit tests for the pure modules above
```

`chat.ts`, `state.ts`, `progress.ts`, `runtime.ts`, `models.ts`, `generation.ts` and the `tts/` modules `text.ts`,
`hebrewNumbers.ts`, `renikud.ts`, `piper.ts` and `playback.ts` are pure logic: they import neither Transformers.js,
ONNX Runtime nor the DOM, which is what makes them unit-testable in plain Node.

For debugging, `window.__ttsLastAudio` holds `{ sampleRate, samples }` (a `Float32Array`) of the last message
spoken with the voice model.

## Deployment

Pushing to `main` (or running the workflow manually) triggers `.github/workflows/deploy.yml`, which runs
`npm ci`, `npm test` and `npm run build`, uploads `dist/` as a Pages artifact and deploys it with
`actions/deploy-pages`. The chat model is not part of that artifact: it is downloaded from the Hugging Face Hub at
run time. `tests/models.test.ts` fails the build if a `public/models/` folder reappears.

One-time setup: in the repository's **Settings → Pages**, set **Source** to **GitHub Actions**.

The site is served from a sub-path, so `vite.config.ts` sets `base: '/web-llm/'`; the worker chunk and the ONNX
Runtime assets are all emitted under `/web-llm/assets/`. It also aliases `onnxruntime-web/webgpu` (what Transformers.js
imports) to the CPU-only `onnxruntime-web/wasm` entry, which keeps the 28.7 MB GPU-capable runtime out of the build.

## Credits

- [ReNikud](https://huggingface.co/renikud/renikud) Hebrew grapheme-to-phoneme model — CC BY 4.0.
- [Piper Hebrew "noa" voice](https://huggingface.co/thewh1teagle/piper-he-noa) by thewh1teagle — CC BY 4.0.
- [espeak-ng](https://github.com/espeak-ng/espeak-ng) (English phonemes) — GPL-3.0. The WebAssembly build in
  `public/tts/` (`piper_phonemize.js`, `.wasm`, `.data`) comes unmodified from the npm package
  [`@diffusionstudio/piper-wasm`](https://www.npmjs.com/package/@diffusionstudio/piper-wasm) 1.0.0 (MIT packaging).
- [Gemma 3 1B](https://huggingface.co/google/gemma-3-1b-it) by Google, fine-tuned for Hebrew and published as
  [`amit7000/hebrew-gemma-3-1b-onnx`](https://huggingface.co/amit7000/hebrew-gemma-3-1b-onnx); use of the model is
  subject to the [Gemma Terms of Use](https://ai.google.dev/gemma/terms).
- [Transformers.js](https://github.com/huggingface/transformers.js) and
  [ONNX Runtime Web](https://onnxruntime.ai/) run the models.
