# Third-party material in the web page (`crates/gravel-server/web`)

The page shows this credit under About, and the server serves both licence texts beside it.

## Strata (MIT, `Strata-MIT.txt`)

From `https://github.com/Niko1221/Strata`, commit `7db50583baa0cb355bcb156cd51651260c771546` (2026-12-09), directory
`terminal/serve/web`. Copyright (c) 2026 Niko1221 and the Strata contributors. Gravel is a separate project that they do not endorse.

| Source | Destination | Modifications |
|---|---|---|
| `index.html` | `index.html`, `src/app.tsx` | Only the chat, its settings and About, with other names, mark, icons and no inline script |
| `app.js`, `chats-ui.js` | `src/session.ts`, `src/conversation.tsx`, `src/sidebar.tsx` | The chat and the list of chats. Rewritten in TypeScript with React, for Gravel's endpoints |
| `app.js` (the Markdown parser) | `src/markdown.ts` | Makes a tree instead of HTML text. Blocks inside lists and quotes, nested emphasis |
| `app.js` (`generateReply`) | `src/stream.ts` | Resumable streams, and stopping on the server |
| `history.js`, `app.js` (`apiMessages`) | `src/history.ts` | Earlier answers go back with their reasoning. Titles, search and going back are kept |
| `chatstore.js` | `src/store.ts` | A module with Gravel's names. Small values and the API key added |
| `math.js`, `math-adapter.js` | `src/math.ts` | Works on the tree, with a bounded search, and has KaTeX make MathML only |
| `ime.js` | `src/ime.ts` | A module in TypeScript |

Parts of these came to Strata through pull requests by CC-David-CC (#2972, #2974), Scotty-Hudson (#1787) and uppet (#2615).

The metrics view follows the choice of panels in Strata's Monitor and has its own code. `docs/spec/web-ui.md` lists them.

**Not taken**, because the repository has no licence for it or it is their brand:

- **Icons** (`sprite.svg`): "the Anron duotone set", without a licence. Gravel's are drawn for it, in `index.html`.
- **Colours and sizes** (`tokens.css`, and `components.css` on top of it): "Derived from the Gainsty design system", without a
  licence. `style.css` is written for Gravel.
- **The desktop app's fonts** (GT Walsheim Pro), a commercial typeface. The page uses the system's fonts, so Outfit (SIL Open Font
  License) is not needed either.
- **Strata's name, logo and tab icon.**

## KaTeX 0.19.0 (MIT, `KaTeX-MIT.txt`)

`vendor/katex-0.19.0.min.js` is `dist/katex.min.js` of the npm package `katex` 0.19.0, unchanged (SHA-256
`103a53763cc033bba8d175bf3f0ba597c3505c9b6747dd3f2c7bc2a6bfcc8ae7`, from the tarball with the registry's SHA-512). Copyright (c) 2013-2020 Khan
Academy and other contributors. Its fonts and style sheets are not used.

## React 19.3.1 (MIT, `React-MIT.txt`)

`dist/app.js` holds the production builds of the npm packages `react` 19.3.1, `react-dom` 19.3.1 and `scheduler` 0.28.0, minified together with the sources of the
page. Copyright (c) Meta Platforms, Inc. and affiliates. `package-lock.json` has the versions and the SHA-512 of everything that the build uses. TypeScript
(Apache-2.0), esbuild (MIT) and the type packages (MIT) only run at build time, and nothing of them is in the result.
