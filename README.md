# Snowmoon Docs

Documentation for [Snowmoon ML](https://github.com/snowmoonml/snowmoonml)
and [Snowmoon Notebook](https://github.com/snowmoonml/notebook).

Read the published guides and Lua API reference at [docs.snowmoonml.com](https://docs.snowmoonml.com).

## Preview in Fern

Use Node.js 24 and pnpm. From the checkout, run:

```sh
pnpm dev
```

Open the local URL that Fern prints. Pages live in `fern/pages/`, and
`fern/docs.yml` defines the Fern navigation and theme. Use
`pnpm check:fern` to check the Fern project.

## Build from source

```sh
pnpm install --frozen-lockfile
pnpm build
pnpm preview
```

The Astro Starlight build reads the same Markdown pages and writes a
standalone static site to `dist/`. The build uses dependencies pinned in
`pnpm-lock.yaml` and requires no Fern account or token. Serve `dist/`
from the root of any static web server.

## Verify changes

```sh
pnpm build
pnpm check:docs
pnpm check:engine ../snowmoon-engine
```

To record the docs checks alongside a candidate's package, CPU, and pinned
pretrained checks, run `sh scripts/verify.sh --full --release --pretrained`
from the engine checkout with Node 24 and pnpm on `PATH`.

CI checks internal links and heading anchors in the built site. The engine
check needs a local engine checkout with its pinned LuaJIT built. It compares
the API reference against that checkout and runs selected Lua examples using
the engine's launcher. Give the command the engine path if the checkout has
a different name or location.

Fern production hosting uses its own publishing workflow. Fern’s
[self-hosted production renderer](https://buildwithfern.com/learn/docs/self-hosted/set-up)
is an Enterprise feature. The Starlight build has its own theme.
