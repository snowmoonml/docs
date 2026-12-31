import { readdirSync } from 'node:fs';
import starlight from '@astrojs/starlight';
import { defineConfig } from 'astro/config';

function apiGroup(label, directory) {
  // Starlight's directory autogeneration is relative to src/content/docs.
  // Create slug entries from the Markdown shared with Fern instead.
  const base = `api/${directory}`;
  const pages = readdirSync(new URL(`./fern/pages/${base}/`, import.meta.url), { withFileTypes: true })
    .filter((entry) => entry.isFile() && entry.name.endsWith('.md'))
    .map((entry) => entry.name)
    .sort();
  const items = pages.filter((name) => name !== 'index.md')
    .map((name) => ({ slug: `${base}/${name.slice(0, -3)}` }));
  if (pages.includes('index.md')) items.unshift({ slug: base, label: 'Overview' });
  return { label, collapsed: true, items };
}

export default defineConfig({
  site: 'https://docs.snowmoonml.com',
  integrations: [
    starlight({
      title: 'Snowmoon',
      description: 'Documentation for Snowmoon ML and Snowmoon Notebook.',
      sidebar: [
        { label: 'Overview', link: '/' },
        { label: 'Get started', items: [{ slug: 'engine' }, { slug: 'support' }, { slug: 'training' }, { slug: 'models' }] },
        {
          label: 'Training guides',
          items: [
            { slug: 'cuda' }, { slug: 'metal' }, { slug: 'checkpoints' }, { slug: 'training-epochs' }, { slug: 'batching' },
            { slug: 'recomputation' }, { slug: 'performance' },
            { slug: 'inference-benchmarks' }, { slug: 'examples' },
          ],
        },
        { label: 'Notebook', items: [{ slug: 'notebook' }, { slug: 'notebook-workspace' }, { slug: 'notebook-output' }] },
        {
          label: 'Lua API',
          items: [
            { label: 'API index', link: '/api/' },
            apiGroup('Tensor creation and methods', 'tensor'),
            apiGroup('Elementwise operations', 'pointwise'),
            apiGroup('Layers and losses', 'nn'),
            apiGroup('Optimizers', 'optim'),
            apiGroup('Linear algebra and einsum', 'linalg'),
            apiGroup('Autograd', 'autograd'),
            apiGroup('Devices and execution', 'runtime'),
            apiGroup('Random numbers', 'random'),
            apiGroup('Text generation', 'generation'),
            apiGroup('Checkpoints', 'checkpoint'),
            apiGroup('Data loading', 'data'),
            apiGroup('Native operator context', 'extension'),
            apiGroup('Audio and metrics', 'audio'),
            apiGroup('Classification metrics', 'metrics'),
            apiGroup('Evaluation harness', 'eval'),
            apiGroup('Training diagnostics', 'diagnostics'),
            apiGroup('Notebook Lua API', 'notebook'),
          ],
        },
        {
          label: 'Reference guides',
          items: [
            { slug: 'tensors' }, { slug: 'numerics' }, { slug: 'nn-reference' }, { slug: 'autograd-notes' },
            { slug: 'cli' }, { slug: 'custom-ops' },
          ],
        },
        { slug: 'troubleshooting' },
        { slug: 'contributing' },
      ],
    }),
  ],
});
