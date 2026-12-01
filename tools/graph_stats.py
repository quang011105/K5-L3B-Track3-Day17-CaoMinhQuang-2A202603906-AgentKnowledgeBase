"""Checkpoint 5 — graph statistics by node type / relation / layer, and triple rejection rates.

    python -m tools.graph_stats            # needs out/graph.json and a full LLM build (cache)

Rejections are recomputed by replaying the cached extraction calls (no new LLM calls once
`python -m kb.graph_build` has run).
"""
from __future__ import annotations

from collections import Counter

from kb import llm
from kb.crawl import load_pages
from kb.graph_build import load, raw_triples, validate_triples


def main() -> None:
    g = load()
    print(f"nodes {g.number_of_nodes()}, edges {g.number_of_edges()}\n")
    print("| node type | count |\n|---|---|")
    for t, n in Counter(d.get("type") for _, d in g.nodes(data=True)).most_common():
        print(f"| {t} | {n} |")
    print("\n| layer | relation | edges |\n|---|---|---|")
    for (layer, rel), n in sorted(Counter((d.get("layer"), d["relation"]) for *_, d in g.edges(data=True)).items()):
        print(f"| {layer} | {rel} | {n} |")

    llm.reset_usage()
    reasons, total, empty = Counter(), 0, 0
    samples: dict[str, list] = {"ontology": [], "evidence": []}
    for p in load_pages():
        items = raw_triples(p)
        empty += not items
        kept, rejected = validate_triples(items, p)
        total += len(items)
        reasons["kept"] += len(kept)
        for why, it in rejected:
            reasons[why] += 1
            if why in samples and len(samples[why]) < 4:
                samples[why].append((p["slug"], it))
    u = llm.usage()
    print(f"\nraw triples {total} from 110 pages ({empty} pages returned none); "
          f"replayed {u.calls} calls, {u.cached_calls} from cache")
    print("| outcome | triples | share |\n|---|---|---|")
    for k in ("kept", "ontology", "evidence", "format"):
        print(f"| {k} | {reasons[k]} | {reasons[k] / max(1, total):.1%} |")
    for why, rows in samples.items():
        print(f"\nrejected for {why}:")
        for slug, it in rows:
            print(f"  [{slug}] {it.get('head')} -[{it.get('relation')}]-> {it.get('tail')}  \"{str(it.get('evidence'))[:90]}\"")


if __name__ == "__main__":
    main()
