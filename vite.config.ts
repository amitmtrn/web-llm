import { defineConfig } from 'vitest/config';

// The app is served from https://amitmtrn.github.io/web-llm/, so every built
// asset URL (worker chunk, onnxruntime .wasm/.mjs, css) must live under /web-llm/.
export default defineConfig({
  base: '/web-llm/',
  worker: {
    format: 'es',
  },
  build: {
    // Old enough for every current Chrome, Firefox and Safari; nothing here needs newer.
    target: 'es2020',
    // The app, and the static About page at /web-llm/about/.
    rolldownOptions: { input: ['index.html', 'about/index.html'] },
  },
  test: {
    environment: 'node',
    include: ['tests/**/*.test.ts'],
  },
});
