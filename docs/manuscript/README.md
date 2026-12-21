# MARROW Canonical Scientific Manuscript

This directory contains the canonical, modular LaTeX scientific monograph for MARROW (`main.tex`).

## Layout

- `main.tex` — Monograph master document importing `preamble.tex`, `chapters/*.tex`, `appendices/*.tex`, and `references.bib`.
- `chapters/` — Thematic and developmental scientific chapters tracing MARROW from mathematical foundations and substrate runtime through embodied multimodal grounding, neuro-symbolic representation, memory, learning, unified epistemic world modeling, social/motivational dynamics, empirical validation/falsification, and open questions.
- `appendices/` — Glossary & formal definitions, proof sketches, rigorous pseudocode/algorithms, and checked-in experimental/module logs.
- `references.bib` — BibTeX bibliography grounded in cited primary sources.

## Building PDF (Requires TeX Live)

```sh
cd docs/manuscript
make          # via latexmk -pdf
# or
make quick    # via pdflatex + bibtex
```

> **Note:** Local host build note — check `command -v pdflatex` on your environment; minimal development containers without a TeX Live installation validate syntax/cross-references in CI or build in full TeX Live environments.
