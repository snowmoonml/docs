import starlight from '@astrojs/starlight';
import { defineConfig } from 'astro/config';

export default defineConfig({
  site: 'https://blog.snowmoonml.com',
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
            { slug: 'recomputation' }, { slug: 'performance' }, { slug: 'examples' },
          ],
        },
        { label: 'Notebook', items: [{ slug: 'notebook' }, { slug: 'notebook-workspace' }, { slug: 'notebook-output' }] },
        {
          label: 'Lua API',
          items: [
            { label: 'API index', link: '/api/' },
            { label: 'Tensor creation and methods', collapsed: true, items: [{ autogenerate: { directory: 'api/tensor' } }] },
            { label: 'Elementwise operations', collapsed: true, items: [{ autogenerate: { directory: 'api/pointwise' } }] },
            { label: 'Layers and losses', collapsed: true, items: [{ autogenerate: { directory: 'api/nn' } }] },
            { label: 'Optimizers', collapsed: true, items: [{ autogenerate: { directory: 'api/optim' } }] },
            { label: 'Autograd', collapsed: true, items: [{ autogenerate: { directory: 'api/autograd' } }] },
            { label: 'Devices and execution', collapsed: true, items: [{ autogenerate: { directory: 'api/runtime' } }] },
            { label: 'Random numbers', collapsed: true, items: [{ autogenerate: { directory: 'api/random' } }] },
            { label: 'Checkpoints', collapsed: true, items: [{ autogenerate: { directory: 'api/checkpoint' } }] },
            { slug: 'api/data/batches' },
            { slug: 'api/data/stream' },
            { slug: 'api/data/webdataset' },
            { slug: 'api/data/npy' },
            { slug: 'api/data/prefetch' },
            { label: 'Native operator context', collapsed: true, items: [{ autogenerate: { directory: 'api/extension' } }] },
            { label: 'Audio and metrics', collapsed: true, items: [{ autogenerate: { directory: 'api/audio' } }] },
            { label: 'Classification metrics', collapsed: true, items: [{ autogenerate: { directory: 'api/metrics' } }] },
            { label: 'Notebook Lua API', collapsed: true, items: [{ autogenerate: { directory: 'api/notebook' } }] },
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
