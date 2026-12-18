# Snowmoon Docs

Documentation for [Snowmoon ML](https://github.com/snowmoonml/snowmoonml)
and [Snowmoon Notebook](https://github.com/snowmoonml/notebook).

## Preview in Fern

Use Node.js 24 and npm. From the checkout, run:

```sh
npm run dev
```

Open the local URL that Fern prints. Pages live in `fern/pages/`, and
`fern/docs.yml` defines the Fern navigation and theme. Use
`npm run check:fern` to check the Fern project.

## Build from source

```sh
npm ci
npm run build
npm run preview
```

The Astro Starlight build reads the same Markdown pages and writes a
standalone static site to `dist/`. The build uses dependencies pinned in
`package-lock.json` and requires no Fern account or token. Serve `dist/`
from the root of any static web server.

Fern production hosting uses its own publishing workflow. Fern’s
[self-hosted production renderer](https://buildwithfern.com/learn/docs/self-hosted/set-up)
is an Enterprise feature. The Starlight build has its own theme.
