"""Word chunks, key sentences, repetition counts, and near-duplicate detection.

Input is the `pages` list from extract.extract_pages().

Run as a script to print a report:
    python analysis.py ../samples/fake_detailed_case_long.pdf
"""

import re
import sys
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from itertools import combinations

from .extractor import extract_pages

STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "was", "were", "are", "is",
    "has", "have", "had", "his", "her", "their", "they", "them", "its", "not", "but",
    "all", "any", "into", "over", "also", "which", "who", "whom", "when", "where",
    "been", "being", "will", "would", "should", "could", "about", "after", "before",
    "between", "during", "each", "such", "than", "then", "there", "these", "those",
    "one", "two", "may", "can", "our", "out", "off",
}

WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9'\-]*")
NAME_RE = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b")
PARAGRAPH_RE = re.compile(r"\n\s*\n")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def normalize(text: str) -> str:
    """Lowercase and collapse whitespace so equal sentences compare equal."""
    return " ".join(text.lower().split())


def content_words(text: str) -> list[str]:
    """Lowercase words of 3+ letters that aren't stopwords."""
    words = (w.lower() for w in WORD_RE.findall(text))
    return [w for w in words if len(w) >= 3 and w not in STOPWORDS]


# ---------- 1. Word chunks ----------

def chunk_by_words(pages: list[dict], size: int = 1000, overlap: int = 150) -> list[dict]:
    """Split the document into chunks of `size` words, overlapping by `overlap` words.

    Each chunk lists every page it touches, so results can point back to the source.
    """
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")

    words = []  # (word, page) pairs; pages that need OCR are skipped
    for p in pages:
        if p["needs_ocr"]:
            continue
        words.extend((w, p["page"]) for w in p["text"].split())

    step = size - overlap
    chunks = []
    start = 0
    while start < len(words):
        window = words[start:start + size]
        chunks.append({
            "chunk_id": len(chunks) + 1,
            "pages": sorted({page for _, page in window}),
            "text": " ".join(word for word, _ in window),
        })
        if start + size >= len(words):
            break
        start += step
    return chunks


# ---------- 2. Sentences and key sentences ----------

def split_sentences(pages: list[dict]) -> list[dict]:
    """Break the text into sentences, keeping the page each one came from.

    Very short fragments (headings, labels) are dropped.
    """
    sentences = []
    for p in pages:
        if p["needs_ocr"]:
            continue
        for para in PARAGRAPH_RE.split(p["text"]):
            flat = " ".join(para.split())  # PDF line breaks are not sentence breaks
            for sent in SENTENCE_RE.split(flat):
                if len(sent) >= 25:
                    sentences.append({"page": p["page"], "text": sent})
    return sentences