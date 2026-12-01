"""Step 1: pull text out of a PDF, one page at a time.

Keeps page numbers so every later result can point back to its source page.
Pages with no text layer (scanned pages) are flagged so OCR can be added later.
"""

from dataclasses import dataclass, asdict

import pymupdf  # PyMuPDF

# A page with fewer characters than this is treated as "probably scanned".
MIN_CHARS_FOR_TEXT_PAGE = 20


@dataclass
class PageText:
    page: int          # 1-based page number
    text: str
    char_count: int
    needs_ocr: bool    # True when the page has (almost) no text layer


def extract_pages(pdf_path: str) -> list[dict]:
    """Return one dict per page with its text and OCR flag."""
    pages: list[PageText] = []
    with pymupdf.open(pdf_path) as doc:
        for index, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            pages.append(
                PageText(
                    page=index,
                    text=text,
                    char_count=len(text),
                    needs_ocr=len(text) < MIN_CHARS_FOR_TEXT_PAGE,
                )
            )
    return [asdict(p) for p in pages]


def summarize(pages: list[dict]) -> dict:
    """Quick overview shown to the user after upload."""
    return {
        "total_pages": len(pages),
        "text_pages": sum(1 for p in pages if not p["needs_ocr"]),
        "pages_needing_ocr": [p["page"] for p in pages if p["needs_ocr"]],
        "total_characters": sum(p["char_count"] for p in pages),
    }