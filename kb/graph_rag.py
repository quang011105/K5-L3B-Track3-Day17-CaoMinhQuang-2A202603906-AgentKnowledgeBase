"""Part 6 — GraphRAG: answer by walking the knowledge graph, not by ranking chunks.

    seeds     entities/symbols named in the question  +  pages BM25 likes best
    expand    breadth-first walk up to `hops`, skipping structural edges and hub nodes
    textualize  typed facts  "head -[REL]-> tail  (source; evidence)"  + best chunk per reached page

Global/community summaries (Edge et al., 2024) are a stretch goal; this is the *local* variant.

    python -m kb.graph_rag "Can I use the 3D view together with map mode?"
    python -m kb.graph_rag --related "map mode"
"""
from __future__ import annotations

import argparse
import re
from collections import defaultdict, deque
from functools import lru_cache

from . import llm
from .flat_rag import generate
from .graph_build import canon, load
from .retriever import get_retriever, tokenize

SKIP_RELATIONS = {"IN_SECTION", "NEXT", "MEMBER_OF"}   # structural: they connect everything to everything
HUB_DEGREE = 40                                        # do not expand *through* nodes busier than this
MAX_FACTS = 40
MAX_PAGES = 6
MAX_LABEL_SEEDS = 8                                    # cap entity seeds so generic labels cannot flood the walk
FACT_RELATIONS = {"RELATED", "LINKS_TO", "MENTIONS"}    # non-llm edges worth showing as facts
PAGE_BM25_WEIGHT = 5.0                                 # passage ranking: fact citations + scaled BM25


@lru_cache(maxsize=1)
def graph():
    return load()


def _label(g, n: str) -> str:
    return g.nodes[n].get("label", n)


# --------------------------------------------------------------------------- seeds
def seeds(question: str, g=None, k_pages: int = 3) -> list[str]:
    """Return seed node ids for the question, most specific first, no duplicates:
      1. every Symbol / Entity node whose canonical label occurs in the question
         (match whole words; for single-word labels require length >= 4 to avoid noise),
      2. the pages of the top-`k_pages` BM25 chunks for the question ("page:<slug>").
    """
    g = g or graph()
    out: list[str] = []
    text = canon(question)
    for label, node in _labels(g):                       # longest labels first: "map mode" before "map"
        if " " not in label and "." not in label and len(label) < 4:
            continue
        pattern = r"(?<![\w.])" + re.escape(label) + r"(?![\w])"
        m = re.search(pattern, text)
        if not m:
            continue
        if node not in out:
            out.append(node)
        # blank the match so a shorter label inside it ("map" in "map mode") cannot seed again
        text = text[:m.start()] + " " * (m.end() - m.start()) + text[m.end():]
        if len(out) >= MAX_LABEL_SEEDS:
            break
    for hit in get_retriever().search(question, k_pages * 4):
        node = f"page:{hit['slug']}"
        if node in g and node not in out:
            out.append(node)
        if sum(n.startswith("page:") for n in out) >= k_pages:
            break
    return out


@lru_cache(maxsize=4)
def _labels_cached(gid: int, g) -> list[tuple[str, str]]:
    rows = []
    for n, d in g.nodes(data=True):
        if d.get("type") == "Symbol" or n.startswith("ent:"):
            label = canon(d.get("label", ""))
            if label:
                rows.append((label, n))
    return sorted(rows, key=lambda r: (-len(r[0]), r[0]))


def _labels(g) -> list[tuple[str, str]]:
    return _labels_cached(id(g), g)


# --------------------------------------------------------------------------- expand
def expand(g, start: list[str], hops: int = 2) -> tuple[set[str], list[tuple]]:
    """Breadth-first walk from the seeds over edges in BOTH directions (g.out_edges and
    g.in_edges), up to `hops` steps. Ignore edges whose relation is in SKIP_RELATIONS.
    A node with total degree > HUB_DEGREE may be reached but is not expanded further
    (seeds are always expanded). Returns (visited nodes, list of traversed edges as
    (u, v, data) tuples, each edge once)."""
    seeds_ = [s for s in dict.fromkeys(start) if s in g]
    visited = set(seeds_)
    seen_edges: set[tuple] = set()
    edges: list[tuple] = []
    queue = deque((s, 0) for s in seeds_)
    while queue:
        n, depth = queue.popleft()
        if depth >= hops:
            continue
        if n not in seeds_ and g.degree(n) > HUB_DEGREE:
            continue                                     # reached, but do not walk through a hub
        for u, v, key, d in list(g.out_edges(n, keys=True, data=True)) + list(g.in_edges(n, keys=True, data=True)):
            if d.get("relation") in SKIP_RELATIONS:
                continue
            if (u, v, key) not in seen_edges:
                seen_edges.add((u, v, key))
                edges.append((u, v, d))
            other = v if u == n else u
            if other not in visited:
                visited.add(other)
                queue.append((other, depth + 1))
    return visited, edges


# --------------------------------------------------------------------------- textualize
def _edge_score(d: dict, question_tokens: set[str], g, u, v) -> float:
    """Prefer semantic (llm) edges and edges whose endpoints share words with the question."""
    words = set(tokenize(_label(g, u) + " " + _label(g, v)))
    return {"llm": 3.0, "derived": 1.0}.get(d.get("layer"), 0.5) + len(words & question_tokens)


def textualize(g, question: str, nodes: set[str], edges: list[tuple]) -> tuple[str, list[str]]:
    """Turn the subgraph into LLM context. Returns (context text, page slugs used).

    * Facts: keep llm-layer and RELATED/LINKS_TO/MENTIONS edges, rank them with _edge_score,
      keep the top MAX_FACTS, one line each:
          Chart.layout -[REQUIRES]-> chart.load   [graph-nexus-api-chart-layout] "evidence..."
      (llm edges carry an evidence quote; other edges just the source slug).
    * Passages: for the reached pages (page:<slug> nodes), rank them by how many kept facts
      cite them, keep MAX_PAGES, and add the best BM25 chunk *from that page* for the question.
      Format passages as "[slug] text" so generate() can cite them.
    """
    qtok = set(tokenize(question))
    kept = [(u, v, d) for u, v, d in edges if d.get("layer") == "llm" or d.get("relation") in FACT_RELATIONS]
    kept.sort(key=lambda e: (-_edge_score(e[2], qtok, g, e[0], e[1]), -float(e[2].get("weight", 0) or 0)))
    kept = kept[:MAX_FACTS]

    def show(n: str) -> str:
        return f"{_label(g, n)} ({n[5:]})" if n.startswith("page:") else _label(g, n)

    facts, cites = [], defaultdict(int)
    for u, v, d in kept:
        src = d.get("source", "")
        line = f"{show(u)} -[{d['relation']}]-> {show(v)}"
        if d.get("layer") == "llm":
            line += f"   [{src}] \"{d.get('evidence', '')}\""
        elif src and src not in ("derived", "api"):
            line += f"   [{src}]"
        facts.append(line)
        for slug in {src} | {n[5:] for n in (u, v) if n.startswith("page:")}:
            if f"page:{slug}" in g:
                cites[slug] += 1

    # one passage per page: the best BM25 chunk of that page for the question
    best = _best_chunks(question)
    reached = [n[5:] for n in nodes if n.startswith("page:")]
    reached += [s for s in cites if s not in reached]
    reached = [s for s in reached if s in best]
    top_bm25 = max((best[s][0] for s in reached), default=0.0) or 1.0
    # facts citing the page, plus up to PAGE_BM25_WEIGHT for how well its best chunk matches the
    # question, so hub pages cited by many structural facts do not crowd out the relevant ones
    reached.sort(key=lambda s: (-(cites.get(s, 0) + PAGE_BM25_WEIGHT * best[s][0] / top_bm25), s))
    pages = reached[:MAX_PAGES]
    passages = [f"[{s}] {best[s][1]['text']}" for s in pages]

    context = ("Facts from the knowledge graph:\n" + ("\n".join(facts) or "(none)")
               + "\n\nPassages:\n\n" + "\n\n".join(passages))
    return context, pages


def _best_chunks(question: str) -> dict[str, tuple[float, dict]]:
    """slug -> (score, chunk) of its best-scoring chunk for the question (first chunk if none match)."""
    r = get_retriever()
    scores = r.bm25.scores(tokenize(question))
    best: dict[str, tuple[float, dict]] = {}
    for s, c in zip(scores, r.chunks):
        if c["slug"] not in best or s > best[c["slug"]][0]:
            best[c["slug"]] = (s, c)
    return best


# --------------------------------------------------------------------------- answer
def answer(question: str, hops: int = 2, hybrid: bool = False) -> dict:
    """GraphRAG answer. hybrid=True also appends the flat-RAG top-4 chunks (graph + text)."""
    g = graph()
    start = seeds(question, g)
    nodes, edges = expand(g, start, hops)
    context, pages = textualize(g, question, nodes, edges)
    if hybrid:
        extra = [c for c in get_retriever().search(question, 4) if c["slug"] not in pages]
        context += "\n\n" + "\n\n".join(f"[{c['slug']}] {c['text']}" for c in extra)
        pages += list(dict.fromkeys(c["slug"] for c in extra))
    return {"answer": generate(question, context), "pages": pages, "seeds": start[:10],
            "subgraph": {"nodes": len(nodes), "edges": len(edges)},
            "context_tokens": llm.approx_tokens(context)}


def related(entity: str, g=None) -> list[str]:
    """Every semantic (llm-layer) edge touching an entity, for exploration in class."""
    g = g or graph()
    key = canon(entity)
    nodes = [n for n, d in g.nodes(data=True) if canon(d.get("label", "")) == key]
    out = []
    for n in nodes:
        for u, v, d in list(g.out_edges(n, data=True)) + list(g.in_edges(n, data=True)):
            if d.get("layer") == "llm":
                out.append(f"{_label(g, u)} -[{d['relation']}]-> {_label(g, v)}  [{d['source']}]")
    return sorted(set(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--related")
    ap.add_argument("--hybrid", action="store_true")
    args = ap.parse_args()
    if args.related:
        print("\n".join(related(args.related)) or "(no semantic edges: did you build with the LLM layer?)")
    else:
        q = " ".join(args.question) or "Can I use the 3D view together with map mode?"
        out = answer(q, hybrid=args.hybrid)
        print(out["answer"], "\n\npages:", ", ".join(out["pages"]))
        print("seeds:", out["seeds"], "| subgraph:", out["subgraph"])
