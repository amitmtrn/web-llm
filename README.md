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
tests/                vitest unit tests for the pure modules above
```

`chat.ts`, `state.ts`, `progress.ts`, `runtime.ts` and `models.ts` are pure logic: they import neither
Transformers.js nor the DOM, which is what makes them unit-testable in plain Node.

## Deployment

Pushing to `main` (or running the workflow manually) triggers `.github/workflows/deploy.yml`, which runs
`npm ci`, `npm test` and `npm run build`, uploads `dist/` as a Pages artifact and deploys it with
`actions/deploy-pages`.

One-time setup: in the repository's **Settings → Pages**, set **Source** to **GitHub Actions**.

The site is served from a sub-path, so `vite.config.ts` sets `base: '/web-llm/'`; the worker chunk and the ONNX
Runtime assets are all emitted under `/web-llm/assets/`. It also aliases `onnxruntime-web/webgpu` (what Transformers.js
imports) to the CPU-only `onnxruntime-web/wasm` entry, which keeps the 28.7 MB GPU-capable runtime out of the build.
