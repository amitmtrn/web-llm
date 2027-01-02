import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

import { describe, expect, it } from 'vitest';

const read = (path: string): string => readFileSync(fileURLToPath(new URL(`../${path}`, import.meta.url)), 'utf8');

const about = read('about/index.html');
const app = read('index.html');
const body = about.slice(about.indexOf('<body>'));

describe('About page', () => {
  it('is static: no scripts, and it loads only its styles and the icon', () => {
    expect(about).not.toMatch(/<script|<iframe|<img|\son\w+=|modulepreload/i);
    const loaded = [...about.matchAll(/<link[^>]*href="([^"]+)"/g)].map((match) => match[1]);
    expect(loaded).toEqual(['/favicon.svg', '/src/style.css', '/src/about.css']);
    for (const file of ['src/style.css', 'src/about.css']) expect(read(file)).not.toMatch(/@import|url\(/);
  });

  it('is linked from the app header, and links back', () => {
    const header = app.slice(app.indexOf('<header'), app.indexOf('</header>'));
    expect(header).toContain('href="/web-llm/about/"');
    expect(body).toContain('href="/web-llm/"');
  });

  it('links only to the app and the public project pages', () => {
    const links = new Set([...body.matchAll(/href="([^"]+)"/g)].map((match) => match[1]));
    expect([...links].sort()).toEqual([
      '/web-llm/',
      'https://github.com/amitmtrn/web-llm',
      'https://huggingface.co/amit7000/hebrew-gemma-3-1b-js-agent-onnx',
      'https://huggingface.co/amit7000/hebrew-gemma-3-1b-onnx',
      'https://huggingface.co/amit7000/hebrew-gemma-3-1b-subject-loras',
    ]);
  });

  it('marks all Hebrew text as right-to-left Hebrew', () => {
    const rest = body.replace(/<span lang="he" dir="rtl">[^<]*<\/span>/g, '');
    expect(rest).not.toBe(body);
    expect(rest).not.toMatch(/[\u0590-\u05ff]/);
  });
});
