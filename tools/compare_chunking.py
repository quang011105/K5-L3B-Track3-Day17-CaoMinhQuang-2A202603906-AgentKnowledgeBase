"""Checkpoint 2 — compare fixed vs heading chunking by gold-page recall in the top-k (no LLM).

    python -m tools.compare_chunking            # k=6, same as flat_rag.answer
    python -m tools.compare_chunking --k 10

Also runs two ablations on heading chunks to measure what the breadcrumb and the
camelCase/dotted tokenizer contribute.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict

from kb import config
from kb.chunking import build_chunks
from kb.retriever import BM25, tokenize


def plain_tokenize(text: str) -> list[str]:
    """Baseline tokenizer: lowercase words, no dotted/camelCase expansion."""
    from kb.retriever import STOP
    return [w for w in re.findall(r"[a-z0-9_]+", text.lower()) if w not in STOP]


class Index:
    def __init__(self, chunks: list[dict], tok=tokenize, field: str = "text"):
        self.chunks, self.tok = chunks, tok
        self.bm25 = BM25([tok(c[field]) for c in chunks])

    def pages(self, question: str, k: int) -> list[str]:
        hits = self.bm25.top(self.tok(question), k)
        return list(dict.fromkeys(self.chunks[i]["slug"] for i, _ in hits))


def recall(pages: list[str], gold: list[str]) -> float:
    return sum(g in pages for g in gold) / len(gold)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=6)
    args = ap.parse_args()

    qs = [q for q in json.loads((config.DATA / "questions.json").read_text(encoding="utf-8")) if q["gold_pages"]]
    heading = build_chunks("heading")
    for c in heading:                                     # body without the breadcrumb line
        c["body"] = c["text"].split("\n\n", 1)[1] if "\n\n" in c["text"] else c["text"]
    systems = {
        "fixed": Index(build_chunks("fixed")),
        "heading": Index(heading),
        "heading_no_crumb": Index(heading, field="body"),
        "heading_plain_tok": Index(heading, tok=plain_tokenize),
    }

    rows, per_type = [], defaultdict(lambda: defaultdict(list))
    for q in qs:
        r = {name: recall(idx.pages(q["question"], args.k), q["gold_pages"]) for name, idx in systems.items()}
        rows.append((q, r))
        for name, v in r.items():
            per_type[q["type"]][name].append(v)

    fmt = lambda v: "✓" if v == 1 else ("✗" if v == 0 else f"{v:.2f}")
    names = list(systems)
    print(f"Gold-page recall in top-{args.k} chunks ({len(qs)} answerable questions)\n")
    print("| id | type | gold | " + " | ".join(names) + " |")
    print("|---|---|---|" + "---|" * len(names))
    for q, r in rows:
        print(f"| {q['id']} | {q['type']} | {len(q['gold_pages'])} | " + " | ".join(fmt(r[n]) for n in names) + " |")
    print("\n| type | n | " + " | ".join(names) + " |")
    print("|---|---|" + "---|" * len(names))
    for t, d in sorted(per_type.items()):
        n = len(d["fixed"])
        print(f"| {t} | {n} | " + " | ".join(f"{sum(d[x]) / n:.2f}" for x in names) + " |")
    print(f"| **all** | {len(rows)} | " + " | ".join(f"**{sum(r[x] for _, r in rows) / len(rows):.2f}**" for x in names) + " |")
    print("\nfull hits (all gold pages found): " + ", ".join(
        f"{x} {sum(r[x] == 1 for _, r in rows)}/{len(rows)}" for x in names))

    # finer metrics: page-level MRR of the first gold page, and recall with only top-3 chunks
    print("\n| config | MRR (first gold page) | recall@3 chunks |\n|---|---|---|")
    for name, idx in systems.items():
        mrr = r3 = 0.0
        for q in qs:
            ranked = idx.pages(q["question"], 50)
            ranks = [ranked.index(g) + 1 for g in q["gold_pages"] if g in ranked]
            mrr += 1 / min(ranks) if ranks else 0
            r3 += recall(idx.pages(q["question"], 3), q["gold_pages"])
        print(f"| {name} | {mrr / len(qs):.3f} | {r3 / len(qs):.3f} |")

    # symbol-only queries: what the dotted/camelCase tokenizer buys
    print("\nsymbol-only queries (top-3 pages, heading chunks):")
    for query in ("setMapMode", "webGLSupport", "GraphNexus.webGLSupport"):
        print(f"  {query:25s} tokenizer: {systems['heading'].pages(query, 3)}  plain: {systems['heading_plain_tok'].pages(query, 3)}")


if __name__ == "__main__":
    main()
