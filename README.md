# web-llm

Chat with a small language model that runs **entirely in your browser**. No server, no API key — after the
model is downloaded, nothing you type leaves your device.

**Live:** https://amitmtrn.github.io/web-llm/

## How it works

- **CPU only, via WebAssembly** — inference always runs on the ONNX Runtime Web **WASM** backend
  (`device: 'wasm'`), single-threaded, with 4-bit quantized weights (`dtype: 'q4'`, i.e. `onnx/model_q4.onnx`).
  There is no GPU backend and no feature detection, so the app behaves the same in **Chrome, Firefox and Safari**
  (desktop and mobile). The badge at the top right shows `WASM (CPU) · q4`.
- **[Transformers.js](https://huggingface.co/docs/transformers.js)** (`@huggingface/transformers` 4.4.0) loads the
  model from the Hugging Face Hub with
  `pipeline('text-generation', modelId, { device: 'wasm', dtype: 'q4', progress_callback })`.
- **Single-threaded on purpose** — WASM threads need `SharedArrayBuffer`, which browsers only expose on
  cross-origin-isolated pages (COOP/COEP response headers). GitHub Pages cannot send those headers, so the worker
  sets `env.backends.onnx.wasm.numThreads = 1` and nothing in the app depends on cross-origin isolation.
- **Web Worker** — the pipeline lives in `src/worker.ts`, so downloading, compiling and generating never block the
  page. The UI and the worker talk over a small typed protocol (`src/protocol.ts`):
  - UI → worker: `load`, `generate`, `stop`
  - worker → UI: `progress`, `ready`, `token`, `done`, `error`
- **Chat** — the conversation is kept as `{ role, content }[]`. Each turn sends the system prompt plus the (trimmed)
  history straight to the pipeline, which applies the model's own chat template. Tokens are streamed back with
  `TextStreamer`; **Stop** interrupts generation through `InterruptableStoppingCriteria`.
- **First load downloads the model, later loads are cached** — nothing is downloaded until you press
  **Load model**. Transformers.js then stores the model files (and the ONNX Runtime WASM binary) in the browser's
  Cache API, so the big download happens once per model and later visits load from disk. To free the space, clear
  the site data for `amitmtrn.github.io` in your browser settings.
- The ONNX Runtime files (`ort-wasm-simd-threaded.wasm`, ~14.8 MB, ~3.9 MB gzipped, plus its small `.mjs` loader)
  are bundled with the site and served from `/web-llm/assets/` rather than a CDN. Only this CPU build is shipped.
  The only third-party requests are the model downloads from `huggingface.co`.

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

## Models

| Model | Download (`q4`) | Notes |
| --- | --- | --- |
| [`HuggingFaceTB/SmolLM2-135M-Instruct`](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) (default) | ~182 MB | smallest and fastest |
| [`HuggingFaceTB/SmolLM2-360M-Instruct`](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) | ~388 MB | a bit better, slower |
| [`onnx-community/Qwen2.5-0.5B-Instruct`](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct) | ~786 MB | best answers of the three, slowest, largest download |

Sizes are approximate. Once a model is loaded, picking another one disposes the current model and loads the new
one. These are tiny models: expect fluent but often wrong answers.

## Speed and browser support

- Works in any current **Chrome / Edge, Firefox and Safari** (desktop and mobile): it needs only WebAssembly
  (with SIMD), module Web Workers and the Cache API.
- It runs on **one CPU core**, so it is slow compared with a GPU or a server. As a rough guide, the default
  SmolLM2 135M streams a few tokens per second on a desktop CPU (about 4 tokens/s measured in Chrome) and less on
  a phone; SmolLM2 360M is noticeably slower and Qwen2.5 0.5B slower again. Longer conversations
  are slower too, because the whole history is re-read on every turn. The measured tokens/second of the last
  reply is shown under the composer.
- After the download, the first load of a model also takes a few seconds to initialize.
- You need enough free memory for the model you pick (roughly twice its download size). On phones, stay with
  SmolLM2 135M.
- Settings (model, system prompt, temperature, max new tokens) are remembered in `localStorage`.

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
src/chat.ts           building the messages sent to the model (system prompt, history trimming)
src/state.ts          app state reducer (idle / loading / ready / generating / error)
src/progress.ts       download progress aggregation across files
src/runtime.ts        the fixed runtime config: { device: 'wasm', dtype: 'q4' }, 1 thread
src/models.ts         the model list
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

`chat.ts`, `state.ts`, `progress.ts`, `runtime.ts`, `models.ts` and the `tts/` modules `text.ts`,
`hebrewNumbers.ts`, `renikud.ts`, `piper.ts` and `playback.ts` are pure logic: they import neither Transformers.js,
ONNX Runtime nor the DOM, which is what makes them unit-testable in plain Node.

For debugging, `window.__ttsLastAudio` holds `{ sampleRate, samples }` (a `Float32Array`) of the last message
spoken with the voice model.

## Deployment

Pushing to `main` (or running the workflow manually) triggers `.github/workflows/deploy.yml`, which runs
`npm ci`, `npm test` and `npm run build`, uploads `dist/` as a Pages artifact and deploys it with
`actions/deploy-pages`.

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
- [Transformers.js](https://github.com/huggingface/transformers.js) and
  [ONNX Runtime Web](https://onnxruntime.ai/) run the models.
