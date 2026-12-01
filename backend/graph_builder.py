"""Step 5: turn aggregated links into the nodes and edges the frontend expects.

Input: the list returned by relations.aggregate(), each item like
    {"source", "target", "relation", "score", "count", "pages"}

Output:
    {"stats": {...}, "nodes": [...], "edges": [...]}

Run:
    python graph_builder.py ../samples/fake_detailed_case_long.pdf
"""

import re
import sys

import networkx as nx

# Names ending in these words are treated as companies. Anything else is a person.
COMPANY_HINT = re.compile(
    r"\b(ltd|llc|inc|corp|corporation|plc|sa|gmbh|group|holdings?|trading|advisory|"
    r"consulting|services|shipping|logistics|bank|partners|trust)\.?$",
    re.IGNORECASE,
)


def guess_group(name: str) -> str:
    return "company" if COMPANY_HINT.search(name.strip()) else "person"


def build_graph(links: list[dict]) -> dict:
    labels = {}   # node id (lowercase name) -> display name
    pairs = {}    # sorted node pair -> merged edge info

    def node_id(name: str) -> str:
        clean = " ".join(name.split())
        key = clean.lower()
        labels.setdefault(key, clean)
        return key

    for link in links:
        u = node_id(link["source"])
        v = node_id(link["target"])
        if u == v:
            continue

        pair = tuple(sorted((u, v)))
        p = pairs.setdefault(pair, {
            "relations": set(), "count": 0, "pages": set(),
            "score": 0.0, "from": u, "to": v, "best_relation": link["relation"],
        })
        p["relations"].add(link["relation"])
        p["count"] += link["count"]
        p["pages"].update(link["pages"])

        # Direction and label come from the strongest link between this pair.
        if link["score"] > p["score"]:
            p["score"] = link["score"]
            p["from"], p["to"] = u, v
            p["best_relation"] = link["relation"]

    graph = nx.Graph()
    graph.add_edges_from(pairs.keys())

    nodes = []
    for key in graph.nodes:
        degree = graph.degree(key)
        nodes.append({
            "id": key,
            "label": labels[key],
            "group": guess_group(labels[key]),
            "value": max(1, degree),          # vis-network sizes nodes by this
            "title": f"{labels[key]} | links: {degree}",
        })

    edges = []
    for (a, b), p in pairs.items():
        edges.append({
            "id": f"{a}|{b}",
            "from": p["from"],
            "to": p["to"],
            "label": p["best_relation"].replace("_", " "),
            "value": p["count"],                # how many times the link was found
            "score": round(p["score"], 2),
            "pages": sorted(p["pages"]),
            "relations": sorted(r.replace("_", " ") for r in p["relations"]),
        })

    return {
        "stats": {"nodes_count": len(nodes), "edges_count": len(edges)},
        "nodes": nodes,
        "edges": edges,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python graph_builder.py path/to/file.pdf")

    from analysis import chunk_by_words
    from extract import extract_pages
    from relations import aggregate, extract_edges

    chunks = chunk_by_words(extract_pages(sys.argv[1]))
    raw = [edge for chunk in chunks for edge in extract_edges(chunk)]
    data = build_graph(aggregate(raw))

    print("Stats:", data["stats"])
    print("\nNodes (first 5):")
    for n in data["nodes"][:5]:
        print(" ", n)
    print("\nEdges (first 5):")
    for e in data["edges"][:5]:
        print(" ", e)