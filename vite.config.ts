import { defineConfig } from 'vitest/config';

// The app is served from https://amitmtrn.github.io/web-llm/, so every built
// asset URL (worker chunk, onnxruntime .wasm/.mjs, css) must live under /web-llm/.
export default defineConfig({
  base: '/web-llm/',
  resolve: {
    alias: {
      // Transformers.js imports the WebGPU-capable onnxruntime-web entry, which drags the
      // 28.7 MB ort-wasm-simd-threaded.asyncify.wasm into the build. This app only ever
      // uses the WASM (CPU) execution provider, so swap in the CPU-only entry: it has the
      // same API and loads the plain 14.8 MB ort-wasm-simd-threaded.wasm.
      'onnxruntime-web/webgpu': 'onnxruntime-web/wasm',
    },
  },
  worker: {
    format: 'es',
  },
  build: {
    // Old enough for every current Chrome, Firefox and Safari; nothing here needs newer.
    target: 'es2020',
  },
  test: {
    environment: 'node',
    include: ['tests/**/*.test.ts'],
  },
});
