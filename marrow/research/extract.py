"""PDF text and traceable claims. Contract: contracts/research/extract.md"""

import io
import re

_PDF_HEADER = b"%PDF-"
_SENTENCE = re.compile(r"[^.!?\n]+")
_TERMINATORS = ".!?"

# Shorter fragments are headings, page numbers and layout noise, not claims.
MIN_CLAIM_CHARS = 12


def text(pdf_bytes):
    """The document's text in reading order, page by page."""
    if isinstance(pdf_bytes, bytearray):
        pdf_bytes = bytes(pdf_bytes)
    if not isinstance(pdf_bytes, bytes):
        raise ValueError(f"pdf_bytes must be bytes, got {type(pdf_bytes).__name__}")
    if not pdf_bytes.startswith(_PDF_HEADER):
        raise ValueError("not a PDF: the bytes do not start with %PDF-")

    # Imported here, not at module import time, so the tree imports on bare stdlib.
    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
    except Exception as exc:
        raise ValueError(f"could not read the PDF: {exc}") from exc

    if reader.is_encrypted:
        raise ValueError("PDF is encrypted; page 1 cannot be read")

    pages = []
    for index, page in enumerate(reader.pages, start=1):
        try:
            pages.append(page.extract_text() or "")
        except Exception as exc:
            raise ValueError(f"could not read PDF page {index}: {exc}") from exc
    return "\n".join(pages)


def claims(text):
    # Contract signature: claims(text) -> [claim]
    """Sentences of `text` as claims whose span is an exact slice of that text."""
    if not isinstance(text, str):
        raise ValueError(f"text must be a string, got {type(text).__name__}")

    found = []
    for match in _SENTENCE.finditer(text):
        start, end = match.span()
        if end >= len(text) or text[end] not in _TERMINATORS:
            continue
        while end < len(text) and text[end] in _TERMINATORS:
            end += 1
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1

        statement = text[start:end]
        if len(statement) < MIN_CLAIM_CHARS or not any(char.isalpha() for char in statement):
            continue
        # `source` is filled in by research/beliefs.py: this signature has no source.
        found.append({"statement": statement, "span": [start, end], "source": None})
    return found
