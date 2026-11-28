# research/extract.md

**Purpose:** Turn a PDF into text and text into atomic claims.

**Signature:** `text(pdf_bytes) -> str`, `claims(text) -> [claim]`

**Inputs:** `pdf_bytes` — bytes of an arXiv PDF as returned by `senses/papers.py`; `text` — extracted plain text.

**Outputs:** `text` returns the document's text in reading order; `claims` returns a list of claim dicts, each with `statement`, a `span` locating it in `text`, and a `source` field.

**Model:** `text` rejects anything not starting with `%PDF-` before touching `pypdf`, imports `pypdf` inside the function so the tree imports on bare stdlib, and joins pages with a newline. An encrypted or truncated PDF becomes `ValueError` naming the page, never a partial string.

`claims` is a lexical extractor, not a parser: it walks runs of text between sentence terminators, extends each run over trailing `.`/`!`/`?`, trims whitespace, and keeps only runs terminated by one of those marks. It drops unterminated page-line fragments, fragments under `MIN_CLAIM_CHARS` (12), and runs without a letter. `statement` is always the exact slice `text[start:end]`, so the span invariant holds by construction. `source` is `None` because the signature carries no source id — `research/beliefs.py` supplies provenance through its own `source` argument. Abbreviations (`e.g.`) split sentences, and `claims` finds candidate sentences, not truth.

**Failure modes:** non-PDF input (ValueError); encrypted or unreadable PDF (ValueError naming the page); empty text (returns `[]` claims, not an error); pypdf raising (propagates, no partial claim list).

**Invariant:** Every claim is traceable — a claim's `span` resolves to the text it was drawn from, and `claims` never invents content absent from `text`.
