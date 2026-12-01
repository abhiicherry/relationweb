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

from extract import extract_pages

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
                    sentences.append({"text": sent, "page": p["page"]})
    return sentences


def key_sentences(sentences: list[dict], top_n: int = 15) -> list[dict]:
    """Score each sentence by how often its words appear in the whole document.

    Score = sum of word frequencies / sqrt(number of content words).
    The square root stops long sentences from winning just by being long.
    This is a simple statistic: it finds the sentences that repeat the document's
    main vocabulary, not sentences that are truly important.
    """
    freq = Counter()
    for s in sentences:
        freq.update(content_words(s["text"]))

    scored = []
    seen = set()
    for s in sentences:
        words = content_words(s["text"])
        key = normalize(s["text"])
        if not words or key in seen:
            continue
        seen.add(key)
        score = sum(freq[w] for w in words) / (len(words) ** 0.5)
        scored.append({"text": s["text"], "page": s["page"], "score": round(score, 2)})

    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_n]


# ---------- 3. Repetition ----------

def repeated_sentences(sentences: list[dict], min_count: int = 2) -> list[dict]:
    """Sentences that appear more than once, with how many times and on which pages."""
    groups = defaultdict(list)
    for s in sentences:
        groups[normalize(s["text"])].append(s["page"])

    result = [
        {"text": text, "count": len(pages), "pages": sorted(set(pages))}
        for text, pages in groups.items()
        if len(pages) >= min_count
    ]
    return sorted(result, key=lambda r: r["count"], reverse=True)


def name_counts(pages: list[dict], min_count: int = 1) -> list[dict]:
    """Capitalized name-like phrases (e.g. 'Arjun Varma'), with counts and pages.

    This is a rough pattern: it also catches some non-names such as
    'Detailed Corporate Review'. Check the results by eye.
    """
    counts = Counter()
    where = defaultdict(set)
    for p in pages:
        if p["needs_ocr"]:
            continue
        for name in NAME_RE.findall(p["text"]):
            counts[name] += 1
            where[name].add(p["page"])

    return [
        {"name": name, "count": count, "pages": sorted(where[name])}
        for name, count in counts.most_common()
        if count >= min_count
    ]


# ---------- 4. Near-duplicates ----------

def near_duplicate_sentences(sentences: list[dict], threshold: float = 0.7,
                             k: int = 3, max_bucket: int = 30) -> list[dict]:
    """Find sentence pairs that share most of their word sequences.

    Uses k-word sequences ("shingles") and Jaccard similarity:
    shared / (total distinct in both). 1.0 means identical wording.
    Shingles that appear in more than `max_bucket` sentences are skipped:
    they are common phrases and would make the search slow.
    """
    shingle_sets = []
    index = defaultdict(list)
    for i, s in enumerate(sentences):
        tokens = [w.lower() for w in WORD_RE.findall(s["text"])]
        grams = {tuple(tokens[j:j + k]) for j in range(len(tokens) - k + 1)}
        shingle_sets.append(grams)
        for g in grams:
            index[g].append(i)

    shared = Counter()
    for ids in index.values():
        if 1 < len(ids) <= max_bucket:
            for a, b in combinations(ids, 2):
                shared[(a, b)] += 1

    pairs = []
    for (a, b), inter in shared.items():
        union = len(shingle_sets[a]) + len(shingle_sets[b]) - inter
        similarity = inter / union if union else 0
        if similarity >= threshold:
            pairs.append({
                "a": sentences[a]["text"],
                "b": sentences[b]["text"],
                "pages": sorted({sentences[a]["page"], sentences[b]["page"]}),
                "similarity": round(similarity, 2),
            })
    return sorted(pairs, key=lambda x: x["similarity"], reverse=True)


def similar_names(names: list[str], threshold: float = 0.85) -> list[dict]:
    """Pairs of different names that are spelled almost the same, e.g. 'Varma' and 'Verma'.

    Compares every pair, which is fine up to a few thousand unique names.
    """
    pairs = []
    for a, b in combinations(names, 2):
        if abs(len(a) - len(b)) > 3:
            continue
        ratio = SequenceMatcher(None, a.lower(), b.lower()).ratio()
        if threshold <= ratio < 1.0:
            pairs.append({"a": a, "b": b, "similarity": round(ratio, 2)})
    return sorted(pairs, key=lambda x: x["similarity"], reverse=True)


# ---------- Everything together ----------

def analyze(pages: list[dict], chunk_size: int = 1000, overlap: int = 150) -> dict:
    sentences = split_sentences(pages)
    all_names = name_counts(pages, min_count=1)
    return {
        "chunks": chunk_by_words(pages, chunk_size, overlap),
        "key_sentences": key_sentences(sentences),
        "repeated_sentences": repeated_sentences(sentences),
        "repeated_names": [n for n in all_names if n["count"] >= 2],
        "near_duplicate_sentences": near_duplicate_sentences(sentences),
        "similar_names": similar_names([n["name"] for n in all_names]),
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python analysis.py path/to/file.pdf")

    report = analyze(extract_pages(sys.argv[1]))

    print(f"Chunks: {len(report['chunks'])}")

    print("\nKey sentences (top 10):")
    for s in report["key_sentences"][:10]:
        print(f"  [score {s['score']}, page {s['page']}] {s['text'][:150]}")

    print("\nRepeated sentences:")
    for r in report["repeated_sentences"][:10]:
        print(f"  x{r['count']} pages {r['pages']}: {r['text'][:120]}")

    print("\nRepeated names:")
    for n in report["repeated_names"][:20]:
        print(f"  x{n['count']} {n['name']}  pages {n['pages']}")

    print("\nNear-duplicate sentences:")
    for p in report["near_duplicate_sentences"][:10]:
        print(f"  {p['similarity']}  pages {p['pages']}: {p['a'][:70]}  <->  {p['b'][:70]}")

    print("\nSimilar names:")
    for p in report["similar_names"][:10]:
        print(f"  {p['similarity']}: {p['a']}  <->  {p['b']}")