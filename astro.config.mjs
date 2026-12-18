import starlight from '@astrojs/starlight';
import { defineConfig } from 'astro/config';

export default defineConfig({
  integrations: [
    starlight({
      title: 'Snowmoon',
      description: 'Documentation for Snowmoon ML and Snowmoon Notebook.',
      sidebar: [
        { label: 'Overview', link: '/' },
        { slug: 'engine' },
        { slug: 'notebook' },
        { slug: 'contributing' },
      ],
    }),
  ],
});
