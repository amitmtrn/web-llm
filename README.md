# web-llm · Hebrew Gemma 3 1B Agent

Chat in Hebrew with a small language model that runs **entirely in your browser**. No server, no API key. The
model never sends what you type anywhere; in [Agent Mode](#agent-mode-thinking--tools) two of its tools
(Wikipedia search, URL fetching) make requests from your browser to the sites they read.

**Live:** https://amitmtrn.github.io/web-llm/

## The model

The app has exactly one model: **Hebrew Gemma 3 1B Agent (4-bit/8-bit)**, Amit's fine-tune of Gemma 3 1B for Hebrew chat,
exported to ONNX for Transformers.js.

- **Hosted on the Hugging Face Hub:**
  [`amit7000/hebrew-gemma-3-1b-agent-onnx`](https://huggingface.co/amit7000/hebrew-gemma-3-1b-agent-onnx). The browser downloads
  it from `https://huggingface.co/amit7000/hebrew-gemma-3-1b-agent-onnx/resolve/main/…`. No model file is committed to
  this repository, so the GitHub Pages site itself stays small.
- **Chunked external data.** The weights are a small graph file, `onnx/model_q4.onnx`, plus ten external-data
  chunks: `onnx/model_q4.onnx_data` and `_data_1` … `_data_9`. Transformers.js fetches and joins them. With the
  tokenizer and the small config files the download is about **854 MB**.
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
| `max_new_tokens` | 200 | **Settings → Max new tokens**. Agent Mode uses at least 300 per step |
| System prompt | none in plain chat | Agent Mode always sends its own fixed prompt (below) |

**Settings → Temperature** is 0 (greedy) by default. Raising it switches to sampling with that temperature,
`top_p` 0.9 and `top_k` 64 (repetition penalty unchanged). A system prompt can be typed in
**Settings**; it is empty by default.

`no_repeat_ngram_size` works on sub-word tokens, and on the 1B model it distorted Hebrew spelling to avoid a
repeat. It is therefore disabled: when it is 0, `generationConfig()` leaves the argument out altogether, and
`repetition_penalty` 1.1 handles loops.

## Agent Mode (thinking + tools)

The **סוכן + חשיבה** switch in the header (on by default, remembered in `localStorage`) turns the chat into a small
agent: the model first writes a short thought, then either calls one of five tools that run in your browser or
answers. Switch it off for **plain chat**: no agent prompt, no tool loop, one generation per reply, with the
optional system prompt from Settings.

### The format

Agent Mode always sends this system prompt (`AGENT_SYSTEM_PROMPT` in `src/agent/format.ts`). It is the prompt of the
model's fine-tuning data, character for character, and a test pins it:

```
אתה עוזר בדפדפן. ענה בשפת המשתמש. כלים:
wikipedia_search {"query": string, "lang": "he" | "en"}
calculator {"expression": string}
get_datetime {}
fetch_url {"url": string}
notes {"action": "add" | "list" | "search" | "delete", "text"?: string, "query"?: string, "id"?: string}
פתח כל תשובה במחשבה קצרה: <think>...</think> ושורה חדשה.
לכלי כתוב רק <tool_call>{"name": "...", "arguments": {...}}</tool_call>, אחרת את התשובה.
```

One turn then looks like this (roles as the model sees them):

```
user       כמה זה 12 כפול 12?
assistant  <think>צריך לחשב.</think>
           <tool_call>{"name": "calculator", "arguments": {"expression": "12*12"}}</tool_call>
user       <tool_response name="calculator">
           {"expression":"12*12","result":144}
           </tool_response>
assistant  <think>יש תוצאה.</think>
           התוצאה היא 144.
```

`parseAgentOutput()` reads the model's text, also while it streams (an open `<think>` or `<tool_call>`, a tag that
is half written); `formatToolResponse()` writes the tool result message. Both are pure functions.

### The five tools

All of them run on the page, take an `AbortSignal`, and never throw: a failure is a JSON object with an `error`
field that goes back to the model like any other result (`src/agent/tools.ts`).

| Tool | Arguments | Returns | Notes |
| --- | --- | --- | --- |
| `wikipedia_search` | `query`, `lang` (`"he"` default, or `"en"`) | `{ title, extract, url }` | MediaWiki `opensearch` (top 3, `origin=*`), then the REST page summary, or the `extracts` API if that fails. Summary cut to ~500 characters. Nothing found: `{ error: "No Wikipedia article found", query, lang }` |
| `calculator` | `expression` | `{ result }` | Its own recursive-descent parser (`src/agent/calculator.ts`); no `eval`, no `new Function`. `+ - * / % ** ^`, unary signs, parentheses, `pi`, `e`, `sqrt abs round floor ceil sin cos tan log ln pow min max` (`log` is base 10; trigonometry in radians). `0.1 + 0.2` is `0.3`. Division by zero, a non-finite result or a syntax error: `{ error, expression }` |
| `get_datetime` | none | `{ iso, date, time, weekday, timezone, utcOffset }` | The browser's local time, e.g. `2026-12-31T14:05:09+02:00`, `Thursday`, `Asia/Jerusalem`. The weekday is in English |
| `fetch_url` | `url` | `{ status, content_type, text }` (plus `truncated: true` when cut) | `http:` / `https:` only, no cookies sent, 10 s timeout. HTML is reduced to its text (no scripts, styles or tags), JSON is compacted; cut to ~800 characters. Most sites do not allow cross-origin reads, which comes back as `{ error: "CORS_BLOCKED", … }`; an HTTP error as `{ error: "HTTP_ERROR", status, url }` |
| `notes` | `action` (`add` / `list` / `search` / `delete`), `text`, `query`, `id` | `add`: `{ ok, id: "n1", text }` · `list`: `{ notes, count }` · `search`: `{ query, matches, count }` · `delete`: `{ ok, deletedId }` or `{ error: "Note not found", id }` | Kept in `localStorage` under `web-llm-agent-notes-v1`. Search is a case-insensitive substring match. They survive **Clear** and page reloads |

A `wikipedia_search` call has the same 10 s limit for all of its requests together. `wikipedia_search` and `fetch_url` are the only parts of the app that
contact a site other than the Hugging Face Hub, and they send only the query or the URL the model wrote. Because
the model chooses what to fetch and reads what comes back, treat text from web pages as untrusted: a page can try
to steer the model. `fetch_url` cannot read anything the browser would not let any web page read.

### The loop

`runAgentTurn()` in `src/agent/loop.ts` runs up to `MAX_AGENT_STEPS = 4` generations per message:

1. Generate. While the text streams, the thought goes to the trace and only answer text (after `</think>`, and not
   a tool call) goes to the reply bubble.
2. A valid `<tool_call>`: run the tool, append the assistant message and the `<tool_response>` as a user message,
   and generate again.
3. A `<tool_call>` that cannot be used (broken JSON, unknown tool): the error is fed back once the same way; a second
   one ends the turn with a short note.
4. If the fourth generation still asks for a tool, it is not run and the reply is a note saying the step limit was
   reached.

**Stop** interrupts the generation and aborts a tool that is running. The loop gets the model and the tools as
callbacks, so it is tested in plain Node with a scripted model.

Each step is generated with greedy decoding and `repetition_penalty` 1.1 like plain chat, and with at least 300 new
tokens (`AGENT_MIN_NEW_TOKENS`), so a thought plus a tool call or an answer is not cut off; a higher **Max new
tokens** setting is respected.

Later turns see earlier agent replies as they happened: tool calls, tool responses and the final message with its
thought (`buildAgentHistory()` in `src/agent/trace.ts`), trimmed like plain history.

### In the UI

- Above an agent reply there is a collapsible trace, a `<details class="agent-trace">`: each step's thought, the
  tool call with its arguments and the result (errors in red). It is open while the model thinks and runs tools,
  and closes when the answer starts; its summary reads "חשיבה" or e.g. "חשיבה · 1 כלי (wikipedia_search)".
- The answer streams into the bubble below it, right-to-left for Hebrew like every message.
- 🔊 reads **only the final answer**. Thoughts, tool calls and tool results are never spoken.
- The tokens/second figure under the composer counts all steps of the reply, over the time spent generating.

## How it works

- **WebGPU when available, otherwise WebAssembly on the CPU** — the model worker picks the backend when you press
  **Load model** (`src/runtime.ts`, `src/worker.ts`):
  1. **WebGPU** (`device: 'webgpu'`) if `navigator.gpu` exists *and* `requestAdapter()` returns an adapter. The check
     runs inside the worker, where ONNX Runtime will use the GPU. `shader-f16` is not required: the `q4` graph has
     fp32 activations (Transformers.js only insists on it for `fp16` models), so an adapter without it is still used.
     After the session is created one token is generated, so a GPU that fails only when it actually runs is caught
     here and not in your first reply.
  2. **WASM** (`device: 'wasm'`) otherwise, and automatically if loading or that first run on WebGPU fails. A
     failed WebGPU attempt leaves ONNX Runtime unusable inside that worker, so the worker does not retry itself: it
     tells the page (`fallback`), which ends it, starts a new worker and loads the model there on the CPU. The
     progress bar starts over and no error is shown. Until the page is reloaded, later loads go straight to WASM.
     The same happens after a generation that fails on WebGPU: the error is shown, and **Reload** then uses WASM.

  Every load after the first one (**Reload**, **Retry** after an error) runs in a new worker.

  The badge at the top right shows the backend that is really in use once the model is loaded: `WebGPU · 4-bit/8-bit`,
  `WASM (CPU) ×8 threads · 4-bit/8-bit` or `WASM (CPU) ×1 thread · 4-bit/8-bit` (before that: `WebGPU / WASM · …`).
  Its tooltip says why WebGPU was not used. Add `?backend=wasm` to the page URL to skip WebGPU, for example if a GPU
  driver produces garbage.
- **Multi-threaded WASM through a service worker** — WASM threads need `SharedArrayBuffer`, which browsers only
  expose on cross-origin-isolated pages (COOP/COEP response headers). GitHub Pages cannot send headers, so
  `public/coi-serviceworker.js` (served at `/web-llm/coi-serviceworker.js`, scope `/web-llm/`) adds
  `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: credentialless` to this site's own
  responses.
  - **The first visit reloads the page once.** A service worker only controls a page from the navigation after it
    activated, so `src/coi.ts` registers it and reloads right away (nothing has been downloaded yet at that point).
  - If the page is still not isolated after that reload (a browser without `credentialless`), the worker is
    re-registered with `require-corp` and the page reloads one more time. A `sessionStorage` flag bounds this to
    two reloads per tab; after that the app gives up and runs on one thread. Without service workers (some private
    modes) it also simply runs on one thread.
  - The worker only handles same-origin requests. Cross-origin requests (the model and voice files on
    `huggingface.co`, which redirect to its CDN) are not intercepted at all, so redirects, Range requests and
    caching behave exactly as without it; they are CORS requests, which both COEP modes allow.
  - It never uses the Cache API: every request goes to the network / HTTP cache as usual, so a new deployment is
    picked up normally.
  - Threads: `crossOriginIsolated ? clamp(navigator.hardwareConcurrency, 1, 8) : 1`, decided by the model worker
    from its own `self.crossOriginIsolated`. To remove the service worker, clear the site data for
    `amitmtrn.github.io`.
- **[Transformers.js](https://huggingface.co/docs/transformers.js)** (`@huggingface/transformers` 4.4.0) loads the
  model from the Hugging Face Hub. The worker sets

  ```ts
  env.allowRemoteModels = true;
  env.allowLocalModels = false;   // never look under this site's /models/
  ```

  and calls
  `pipeline('text-generation', 'amit7000/hebrew-gemma-3-1b-agent-onnx', { device, dtype: 'q4', progress_callback })`
  with `device` being `'webgpu'` or `'wasm'`.
- **Download progress** — before downloading, Transformers.js reads each file's size from the Hub with a 1-byte
  Range request, then downloads the file once; the progress bar adds the files up by bytes.
- **Web Worker** — the pipeline lives in `src/worker.ts`, so downloading, compiling and generating never block the
  page. The UI and the worker talk over a small typed protocol (`src/protocol.ts`):
  - UI → worker: `load`, `generate`, `stop`
  - worker → UI: `progress`, `ready` (with the backend in use: device, threads, why WebGPU was skipped), `fallback`
    (WebGPU failed: restart me on WASM), `token`, `done`, `error`
- **Chat** — the conversation is kept as `{ role, content }[]` (an agent reply also keeps its trace). In plain chat each turn sends the (trimmed) history, preceded by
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
- **The ONNX Runtime files are self-hosted** — bundled with the site and served from `/web-llm/assets/`, never from
  a CDN. Two builds are shipped and a visitor downloads only one: `ort-wasm-simd-threaded.asyncify.wasm` (28.7 MB,
  ~7.3 MB gzipped; WebGPU + CPU, what the `onnxruntime-web/webgpu` entry of ONNX Runtime 1.31 loads) when a WebGPU
  adapter was found, or the CPU-only `ort-wasm-simd-threaded.wasm` (14.8 MB, ~3.9 MB gzipped) otherwise; each has a
  small `.mjs` loader. The worker points `env.backends.onnx.wasm.wasmPaths` at them. The build is chosen once per
  worker. If the WebGPU attempt fails, the worker is not reused (ONNX Runtime is left unusable in it): the page
  starts a new worker, which loads the model on WASM with the CPU-only build. The only third-party requests
  go to the Hugging Face Hub: the chat model when you press **Load model**, and the text-to-speech models (below) on
  the first click of a 🔊 button.

## Read aloud (Hebrew text-to-speech)

Every finished reply has a 🔊 button that reads it aloud, also fully on this device. Speech is always **CPU / WASM,
single-threaded** (never WebGPU, whatever backend the chat model uses). Click it again (⏹) to stop; clicking another reply's button switches to that one,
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
- **Its own Web Worker** — `src/tts/worker.ts` runs both models with `onnxruntime-web/wasm` (the bundled CPU-only
  runtime, always `numThreads = 1`), separate from the LLM worker. Sentences are synthesized one by one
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

- Works in any current **Chrome / Edge, Firefox and Safari** (desktop and mobile). The minimum is WebAssembly
  (with SIMD), module Web Workers and the Cache API; everything else is used when present:

  | Browser | Backend you can expect |
  | --- | --- |
  | Chrome / Edge 113+ (desktop), Chrome 121+ (Android) | WebGPU; WASM threads if there is no usable GPU adapter |
  | Safari 26+ | WebGPU; WASM threads otherwise |
  | Firefox with WebGPU (141+ on Windows, newer on other systems) | WebGPU; WASM threads otherwise |
  | Other Firefox and Safari versions | WASM, multi-threaded (Safari via the `require-corp` step) |
  | No service worker (some private modes), or isolation fails | WASM on one thread |

  Which browsers ship WebGPU changes quickly; the app does not go by version, it asks for an adapter.
- **Speed.** WebGPU is the fast path. On the CPU, threads help a lot: a headless Chromium test on a 20-core desktop
  (GPU disabled) generated the same 48-token reply at 0.5 tok/s on one thread and 2.2 tok/s on 8 threads. Phones are
  slower. Longer conversations are slower, because the whole history is re-read on every turn. The measured
  tokens/second of the last reply is shown under the composer. The WebGPU path could not be measured on the
  development machine; on WebGPU the first reply after loading also waits for shader compilation.
- After the download, the model still has to be initialized from the browser cache on every load.
- You need enough free memory: the 854 MB of files plus working memory, so expect a few GB for the tab.
  Low-memory phones may fail to load it.
- Settings (Agent Mode on/off, system prompt, temperature, max new tokens, read-aloud voice) are remembered in `localStorage`.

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
src/worker.ts         Web Worker: Transformers.js pipeline (WebGPU or WASM), streaming, stop
src/protocol.ts       typed UI ⇄ worker messages
src/chat.ts           building the messages sent to the model (optional system prompt, history trimming)
src/state.ts          app state reducer (idle / loading / ready / generating / error)
src/progress.ts       download progress aggregation across files
src/runtime.ts        backend selection: WebGPU detection, fallback to WASM, WASM thread count, badge text
src/coi.ts            cross-origin isolation: service worker registration and the reload-once guard
src/models.ts         the one model (Hub repo id, label, size, chunks) and its Hugging Face URLs
src/generation.ts     generation defaults and the arguments passed to the pipeline
src/agent/format.ts   Agent Mode: the system prompt, parsing <think> / <tool_call>, formatting <tool_response>
src/agent/loop.ts     Agent Mode: the generate -> tool -> generate loop (runAgentTurn)
src/agent/tools.ts    Agent Mode: wikipedia_search, get_datetime, fetch_url, notes, and the tool dispatcher
src/agent/calculator.ts  Agent Mode: the calculator tool's expression parser
src/agent/trace.ts    Agent Mode: the trace shown above a reply, and replaying it as history
src/tts/worker.ts     Web Worker: text -> phonemes -> Piper voice (onnxruntime-web WASM, single-threaded)
src/tts/controller.ts UI side of speech: worker wiring, Web Audio playback queue, system-voice fallback
src/tts/protocol.ts   typed UI ⇄ TTS worker messages
src/tts/text.ts       cleaning chat text, sentence splitting, Hebrew / English run splitting
src/tts/hebrewNumbers.ts  numbers -> Hebrew words
src/tts/renikud.ts    ReNikud G2P tokenizer and decoder (+ renikud-meta.json: its vocabulary tables)
src/tts/piper.ts      phonemes -> Piper input ids (+ piper-voice.json: the voice's phoneme table)
src/tts/playback.ts   ordering and timing of streamed sentence audio
public/tts/           espeak-ng WebAssembly build (English phonemizer), served as static files
public/coi-serviceworker.js  adds COOP/COEP headers so WASM threads work on GitHub Pages
tests/                vitest unit tests for the pure modules above
```

`chat.ts`, `state.ts`, `progress.ts`, `runtime.ts`, `models.ts`, `generation.ts`, everything in `agent/`, the decision part of `coi.ts` and the `tts/` modules `text.ts`,
`hebrewNumbers.ts`, `renikud.ts`, `piper.ts` and `playback.ts` are pure logic: they import neither Transformers.js,
ONNX Runtime nor the DOM, which is what makes them unit-testable in plain Node.

`tests/coi.test.ts` also runs the real `public/coi-serviceworker.js` against a fake service worker scope.

For debugging, `window.__webLlmDebug.getBackend()` returns the backend of the loaded model, and `window.__ttsLastAudio` holds `{ sampleRate, samples }` (a `Float32Array`) of the last message
spoken with the voice model.

## Deployment

Pushing to `main` (or running the workflow manually) triggers `.github/workflows/deploy.yml`, which runs
`npm ci`, `npm test` and `npm run build`, uploads `dist/` as a Pages artifact and deploys it with
`actions/deploy-pages`. The chat model is not part of that artifact: it is downloaded from the Hugging Face Hub at
run time. `tests/models.test.ts` fails the build if a `public/models/` folder reappears.

One-time setup: in the repository's **Settings → Pages**, set **Source** to **GitHub Actions**.

The site is served from a sub-path, so `vite.config.ts` sets `base: '/web-llm/'`; the worker chunk and the ONNX
Runtime assets are all emitted under `/web-llm/assets/`. Files in `public/` (the service worker, the espeak-ng build)
are copied to the site root, `/web-llm/`. Nothing needs to be configured on GitHub for the service worker.

## Credits

- [ReNikud](https://huggingface.co/renikud/renikud) Hebrew grapheme-to-phoneme model — CC BY 4.0.
- [Piper Hebrew "noa" voice](https://huggingface.co/thewh1teagle/piper-he-noa) by thewh1teagle — CC BY 4.0.
- [espeak-ng](https://github.com/espeak-ng/espeak-ng) (English phonemes) — GPL-3.0. The WebAssembly build in
  `public/tts/` (`piper_phonemize.js`, `.wasm`, `.data`) comes unmodified from the npm package
  [`@diffusionstudio/piper-wasm`](https://www.npmjs.com/package/@diffusionstudio/piper-wasm) 1.0.0 (MIT packaging).
- [Gemma 3 1B](https://huggingface.co/google/gemma-3-1b-it) by Google, fine-tuned for Hebrew and published as
  [`amit7000/hebrew-gemma-3-1b-agent-onnx`](https://huggingface.co/amit7000/hebrew-gemma-3-1b-agent-onnx); use of the model is
  subject to the [Gemma Terms of Use](https://ai.google.dev/gemma/terms).
- [Transformers.js](https://github.com/huggingface/transformers.js) and
  [ONNX Runtime Web](https://onnxruntime.ai/) run the models.
