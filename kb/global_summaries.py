"""Bonus — GraphRAG global summaries (Edge et al., 2024, "From Local to Global").

Local GraphRAG (graph_rag.py) starts from entities named in the question, so it struggles with
corpus-wide questions ("which centrality measures…", "name five languages…"). Global GraphRAG
pre-computes a summary of every *community* of the knowledge graph and answers from those.

    python -m kb.global_summaries --build        # Louvain + one strong call per community (cached)
    python -m kb.global_summaries "Which centrality measures take link direction into account?"

  1. communities  Louvain on an undirected projection of out/graph.json (structural edges dropped,
                  RELATED weights kept), resolution 1.5, fixed seed -> ~17 communities
  2. summarise    per community: its pages + its llm triples with evidence -> one report with [slug]
                  citations (strong model)                                   -> out/communities.json
  3. answer       rank community reports with BM25 for the question, put the top-k in the context and
                  call the shared generator. (Microsoft's global search maps over EVERY community
                  and reduces; that costs ~17 calls per question, so this is a cheaper top-k variant.)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from functools import lru_cache

import networkx as nx

from . import config, llm
from .compile_wiki import _save_index_cost
from .flat_rag import generate
from .graph_build import load
from .retriever import BM25, tokenize

COMMUNITY_FILE = config.OUT / "communities.json"
SKIP_RELATIONS = {"IN_SECTION", "NEXT", "MEMBER_OF"}
RESOLUTION = 1.5
SEED = 42
MIN_PAGES = 2                 # communities touching fewer pages are too small to summarise
MAX_TRIPLES = 80              # per community prompt
SUMMARY_TOKENS = 6000
MAX_ATTEMPTS = 3              # reasoning models: retry with x2, x4 budget if the report is cut off
TOP_K = 4

SUMMARY_SYSTEM = """You write community reports for a knowledge graph built from the Graph Nexus JavaScript SDK docs.
You get the pages of one community and the facts (triples with an evidence quote and a source slug).
Using ONLY these facts, write:
# <short title naming the main features/APIs of the community>
<2-3 sentence overview>
## Findings
- <one self-contained finding per bullet, naming the feature/API; end each with its source slug(s) in
  square brackets, e.g. [graph-nexus-features-pdf-export]. Group related facts; list members when a
  finding is an enumeration (e.g. all options, all measures, all unsupported languages).>
## Conflicts
- <"CONFLICT: claim A [slug-a] vs claim B [slug-b]" when sources disagree, otherwise "None found.">
## End"""


# ------------------------------------------------------------------- 1. communities
def communities(g: nx.MultiDiGraph) -> list[set[str]]:
    u = nx.Graph()
    for a, b, d in g.edges(data=True):
        if d.get("relation") in SKIP_RELATIONS:
            continue
        w = float(d.get("weight", 1) or 1)
        if u.has_edge(a, b):
            u[a][b]["weight"] += w
        else:
            u.add_edge(a, b, weight=w)
    comms = nx.community.louvain_communities(u, weight="weight", seed=SEED, resolution=RESOLUTION)
    comms = [c for c in comms if sum(n.startswith("page:") for n in c) >= MIN_PAGES]
    return sorted(comms, key=lambda c: (-len(c), sorted(c)[0]))


# ------------------------------------------------------------------- 2. summarise
def _community_prompt(g: nx.MultiDiGraph, members: set[str]) -> str:
    pages = sorted(n for n in members if n.startswith("page:"))
    triples = []
    for a, b, d in g.edges(data=True):
        if d.get("layer") == "llm" and (a in members or b in members):
            both = a in members and b in members
            triples.append((not both, d.get("source", ""), g.nodes[a].get("label", a), d["relation"],
                            g.nodes[b].get("label", b), d.get("evidence", "")))
    triples.sort()                       # triples with both endpoints inside the community first
    triples = triples[:MAX_TRIPLES]
    page_lines = "\n".join(f"- {p[5:]}: {g.nodes[p].get('title', '')}" for p in pages)
    fact_lines = "\n".join(f"[{s}] {h} -[{r}]-> {t}  \"{e}\"" for _, s, h, r, t, e in triples) or "(no triples)"
    return f"Pages in this community:\n{page_lines}\n\nFacts:\n{fact_lines}\n\nWrite the community report now."


def summarise(prompt: str) -> str:
    best = ""
    for attempt in range(MAX_ATTEMPTS):
        text = llm.chat(prompt, system=SUMMARY_SYSTEM, tier="strong",
                        max_tokens=SUMMARY_TOKENS * 2 ** attempt).strip()
        if re.search(r"^##\s*End", text, re.M | re.I):       # reached the last section: not cut off
            return re.sub(r"\n##\s*End\s*$", "", text, flags=re.I).strip()
        best = max(best, text, key=len)
    return best


def build() -> dict:
    g = load()
    llm.reset_usage()
    comms = communities(g)
    print(f"  {len(comms)} communities (Louvain, resolution {RESOLUTION}); summarising with {config.WORKERS} workers ...")
    prompts = [_community_prompt(g, c) for c in comms]
    reports = llm.pmap(summarise, prompts)
    rows = []
    for i, (c, rep) in enumerate(zip(comms, reports)):
        pages = sorted(n[5:] for n in c if n.startswith("page:"))
        rows.append({"id": f"c{i:02d}", "size": len(c), "pages": pages, "report": rep})
    COMMUNITY_FILE.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    u = llm.reset_usage()
    stats = {"communities": len(rows), "resolution": RESOLUTION, "calls": u.calls,
             "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
             "llm_seconds": round(u.seconds, 1), "cost_usd": round(u.cost_usd(), 4)}
    _save_index_cost("global", stats)
    return stats


# ------------------------------------------------------------------- 3. answer
@lru_cache(maxsize=1)
def _index() -> tuple[list[dict], BM25]:
    if not COMMUNITY_FILE.exists():
        raise SystemExit("out/communities.json missing: run `python -m kb.global_summaries --build` first")
    rows = json.loads(COMMUNITY_FILE.read_text(encoding="utf-8"))
    return rows, BM25([tokenize(r["report"]) for r in rows])


def answer(question: str, k: int = TOP_K) -> dict:
    rows, bm25 = _index()
    top = [rows[i] for i, _ in bm25.top(tokenize(question), k)] or rows[:k]
    context = "\n\n".join(f"[community {r['id']}]\n{r['report']}" for r in top)
    pages_known = {p for r in rows for p in r["pages"]}
    cited = [s for s in re.findall(r"\[([a-z0-9][a-z0-9-]*)", context) if s in pages_known]
    return {"answer": generate(question, context), "pages": list(dict.fromkeys(cited)),
            "communities": [r["id"] for r in top], "context_tokens": llm.approx_tokens(context)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--build", action="store_true")
    args = ap.parse_args()
    if args.build:
        print(json.dumps(build(), indent=2))
        sys.exit()
    q = " ".join(args.question) or "Which centrality measures take link direction into account?"
    out = answer(q)
    print(out["answer"], "\n\ncommunities:", out["communities"], "\npages:", ", ".join(out["pages"]))
