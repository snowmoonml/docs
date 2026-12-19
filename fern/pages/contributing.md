---
title: Contributing
description: Find development and verification instructions for each Snowmoon repository.
---

- **Engine.** Use the [engine contribution guide](https://github.com/snowmoonml/snowmoonml/blob/main/CONTRIBUTING.md)
  to build the pinned LuaJIT runtime and run the CPU and CUDA test suites.
- **Notebook.** Use the [Notebook contribution guide](https://github.com/snowmoonml/notebook/blob/main/CONTRIBUTING.md)
  to build the browser app and test the LuaJIT kernel.
- **Docs.** Edit the Markdown in `fern/pages/`. Use
  `pnpm dev` for the Fern preview and `pnpm install --frozen-lockfile && pnpm build` to
  verify the standalone site before opening a pull request.
