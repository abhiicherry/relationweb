"""Step 4: relationship links with confidence scores.

Run:
    python relations.py ../samples/fake_detailed_case_long.pdf
"""

import re
import sys
from itertools import combinations

import spacy

from .analysis import chunk_by_words
from .extract import extract_pages

nlp = spacy.load("en_core_web_sm")

# A name is one or more Capitalized words. Lowercase words are never part of a name.
NAME = r"[A-Z][A-Za-z0-9&.\-]*(?:\s+[A-Z][A-Za-z0-9&.\-]*){0,5}"
ROLE_WORDS = "director|managing director|ceo|cfo|promoter|partner|shareholder|signatory"

# (pattern, relation, confidence). Group 1 is the source, group 2 the target.
# Confidence is a judgment call: a pattern match is strong evidence, a co-mention is weak.
RELATION_PATTERNS = [
    # "Arjun Varma is the sole director of Blue Harbor Trading Ltd"
    (rf"\b({NAME})\s+(?:[a-z]+\s+){{0,4}}?(?:{ROLE_WORDS})\s+(?:of|in|for)\s+({NAME})",
     "role_in", 0.9),
    # "Northgate Holdings LLC was incorporated ..." / "... subsidiary of ..."
    (rf"\b({NAME})\s+(?:[a-z]+\s+){{0,2}}?(?:incorporated|registered|formed|subsidiary of|affiliate of)\s+(?:[a-z]+\s+)?({NAME})",
     "corporate_link", 0.85),
    # "Northgate Holdings LLC holds 100% of Blue Harbor..."
    (rf"\b({NAME})\s+(?:holds?|owns?|acquired|transferred(?: funds)? to)\s+(?:\d+(?:\.\d+)?%\s+(?:of|in)\s+)?({NAME})",
     "holds_or_transfers", 0.85),
    # "Silver Fern Consulting Inc received three payments from Blue Harbor Trading Ltd"
    # Source is the receiver, target is the payer.
    (rf"\b({NAME})\s+received\s+(?:[a-z0-9]+\s+){{0,3}}?(?:payments?|funds|transfers?)\s+from\s+({NAME})",
     "received_from", 0.85),
]

SYMMETRIC_RELATIONS = {"mentioned_together"}


def clean(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip(" .,;:-")


def pattern_edges(text: str, pages: list[int]) -> list[dict]:
    edges = []
    for pattern, relation, confidence in RELATION_PATTERNS:
        for m in re.finditer(pattern, text):
            src, tgt = clean(m.group(1)), clean(m.group(2))
            if src and tgt and src.lower() != tgt.lower():
                edges.append({"source": src, "target": tgt, "relation": relation,
                              "confidence": confidence, "pages": pages})
    return edges


def cooccurrence_edges(text: str, pages: list[int]) -> list[dict]:
    """Weak links: two people or companies mentioned in the same sentence."""
    doc = nlp(text)
    edges = []
    for sent in doc.sents:
        names = []
        for ent in sent.ents:
            if ent.label_ in {"PERSON", "ORG"}:
                name = clean(ent.text)
                if name and name.lower() not in {n.lower() for n in names}:
                    names.append(name)
        for a, b in combinations(names, 2):
            edges.append({"source": a, "target": b, "relation": "mentioned_together",
                          "confidence": 0.3, "pages": pages})
    return edges


def extract_edges(chunk: dict) -> list[dict]:
    text, pages = chunk["text"], chunk["pages"]
    return pattern_edges(text, pages) + cooccurrence_edges(text, pages)


def aggregate(raw_edges: list[dict]) -> list[dict]:
    """Merge the same link found in several chunks.

    score = strongest pattern confidence + 0.05 for each extra time it appears (max 1.0).
    """
    groups = {}
    for e in raw_edges:
        a, b = e["source"], e["target"]
        if e["relation"] in SYMMETRIC_RELATIONS:
            a, b = sorted([a, b], key=str.lower)
        key = (a.lower(), e["relation"], b.lower())
        g = groups.setdefault(key, {"source": a, "target": b, "relation": e["relation"],
                                    "confidence": 0.0, "count": 0, "pages": set()})
        g["confidence"] = max(g["confidence"], e["confidence"])
        g["count"] += 1
        g["pages"].update(e["pages"])

    links = []
    for g in groups.values():
        score = min(1.0, g["confidence"] + 0.05 * (g["count"] - 1))
        links.append({
            "source": g["source"],
            "target": g["target"],
            "relation": g["relation"],
            "score": round(score, 2),
            "count": g["count"],
            "pages": sorted(g["pages"]),
        })
    return sorted(links, key=lambda x: x["score"], reverse=True)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python relations.py path/to/file.pdf")

    chunks = chunk_by_words(extract_pages(sys.argv[1]))
    raw = []
    for chunk in chunks:
        raw.extend(extract_edges(chunk))

    links = aggregate(raw)
    print(f"{len(links)} links from {len(chunks)} chunks\n")
    for l in links[:25]:
        print(f"  {l['score']:.2f}  {l['source']} --[{l['relation']}]--> {l['target']}"
              f"  (x{l['count']}, pages {l['pages']})")