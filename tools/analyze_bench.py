"""Checkpoint 7 — bootstrap CIs, break-even of index cost, and a sample for checking the judge by hand.

    python -m tools.analyze_bench                     # all three parts
    python -m tools.analyze_bench --sample 5 --seed 7 # different judge sample

Reads out/bench_results.jsonl (last row per system/question wins) and out/index_costs.json.
Break-even is computed in TOKENS (prices are 0 for free OpenRouter models).
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict

from kb import config

ORDER = ["closed_book", "flat", "agentic", "wiki", "graph", "hybrid", "global"]


def load_rows() -> dict[tuple[str, str], dict]:
    rows = [json.loads(line) for line in (config.OUT / "bench_results.jsonl").read_text(encoding="utf-8").splitlines()]
    return {(r["system"], r["id"]): r for r in rows}


def bootstrap(a: list[float], b: list[float], n: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of a-b and the 2.5/97.5 percentiles of the resampled accuracy difference."""
    rng = random.Random(seed)
    k = len(a)
    diffs = []
    for _ in range(n):
        idx = [rng.randrange(k) for _ in range(k)]
        diffs.append(sum(a[i] - b[i] for i in idx) / k)
    diffs.sort()
    return sum(x - y for x, y in zip(a, b)) / k, diffs[int(0.025 * n)], diffs[int(0.975 * n) - 1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="flat")
    ap.add_argument("--sample", type=int, default=5)
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()
    latest = load_rows()
    systems = [s for s in ORDER if any(k[0] == s for k in latest)]
    ids = sorted({k[1] for k in latest})
    complete = [s for s in systems if all((s, q) in latest for q in ids)]

    # ---- 1. bootstrap CI of accuracy differences vs the baseline (paired by question)
    print(f"## Bootstrap 95% CI of accuracy difference vs {args.baseline} ({len(ids)} questions, 1000 resamples)\n")
    print("| system | accuracy | diff vs " + args.baseline + " | 95% CI | contains 0? |\n|---|---|---|---|---|")
    base = [latest[(args.baseline, q)]["score"] for q in ids] if args.baseline in complete else None
    for s in complete:
        sc = [latest[(s, q)]["score"] for q in ids]
        acc = sum(sc) / len(sc)
        if base is None or s == args.baseline:
            print(f"| {s} | {acc:.0%} | – | – | – |")
            continue
        d, lo, hi = bootstrap(sc, base)
        print(f"| {s} | {acc:.0%} | {d:+.0%} | [{lo:+.0%}, {hi:+.0%}] | {'yes' if lo <= 0 <= hi else 'no'} |")

    # ---- 2. break-even of one-off index cost, in tokens
    costs_path = config.OUT / "index_costs.json"
    costs = json.loads(costs_path.read_text(encoding="utf-8")) if costs_path.exists() else {}
    per_q = {s: sum(latest[(s, q)]["input_tokens"] + latest[(s, q)]["output_tokens"] for q in ids) / len(ids)
             for s in complete}
    print("\n## Tokens per question and break-even of the index cost\n")
    print("| system | tokens / q | index tokens (one-off) |\n|---|---|---|")
    for s in complete:
        idx = costs.get("graph" if s in ("graph", "hybrid") else s, {})
        it = (idx.get("input_tokens", 0) or 0) + (idx.get("output_tokens", 0) or 0) if idx else 0
        print(f"| {s} | {per_q[s]:.0f} | {it or '–'} |")
    for s, key in (("wiki", "wiki"), ("graph", "graph"), ("hybrid", "graph")):
        if s not in per_q or key not in costs:
            continue
        it = costs[key]["input_tokens"] + costs[key]["output_tokens"]
        for ref in ("flat", "agentic"):
            if ref not in per_q:
                continue
            saving = per_q[ref] - per_q[s]
            verdict = (f"{it / saving:.0f} questions" if saving > 0
                       else f"never ({s} uses {-saving:.0f} MORE tokens/q than {ref})")
            print(f"- {s} vs {ref}: index {it} tokens, saving {saving:+.0f} tokens/q -> break-even: {verdict}")

    # ---- 3. sample for manual judge check (LLM-judged rows only, mixed systems and scores)
    rng = random.Random(args.seed)
    pool = [r for r in latest.values() if r["system"] != "closed_book" and "no LLM call" not in r["reason"]]
    rng.shuffle(pool)
    picked, seen_scores = [], defaultdict(int)
    for r in pool:                                      # try to cover 0 / 0.5 / 1
        if seen_scores[r["score"]] < 2 and len(picked) < args.sample:
            picked.append(r)
            seen_scores[r["score"]] += 1
    qs = {q["id"]: q for q in json.loads((config.DATA / "questions.json").read_text(encoding="utf-8"))}
    print(f"\n## {len(picked)} judged answers to check by hand\n")
    for r in picked:
        q = qs[r["id"]]
        print(f"### {r['id']} · {r['system']} · judge = {r['score']}\nQ: {q['question']}\nExpected: {q['expected']}\n"
              f"Answer: {r['answer']}\nJudge reason: {r['reason']}\n")


if __name__ == "__main__":
    main()
