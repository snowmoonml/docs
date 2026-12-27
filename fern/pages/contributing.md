---
title: Contributing
description: Find development and verification instructions for each Snowmoon repository.
---

- **Engine.** Use the [engine contribution guide](https://github.com/snowmoonml/snowmoonml/blob/main/CONTRIBUTING.md)
  to build the pinned LuaJIT runtime and run the CPU and CUDA test suites.
- **Notebook.** Use the [Notebook contribution guide](https://github.com/snowmoonml/notebook/blob/main/CONTRIBUTING.md)
  to build the browser app and LuaJIT kernel and run their tests.
- **Docs.** Edit the Markdown in `fern/pages/`. Use
  `pnpm dev` for the Fern preview. Run `pnpm build` and `pnpm check:docs` to
  verify the standalone site and its links. Run `pnpm check:engine PATH`
  with the path to a built engine checkout to check API coverage and run Lua examples.
