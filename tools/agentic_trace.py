"""Checkpoint 3 — print agentic traces and compare LLM usage with flat RAG.

    python -m tools.agentic_trace --ids q01,q09,q10,q18,q24,q25
"""
from __future__ import annotations

import argparse
import json

from kb import agentic_rag, config, flat_rag, llm


def run(fn, question: str) -> tuple[dict, llm.Usage]:
    llm.reset_usage()
    out = fn(question)
    return out, llm.usage()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="q01,q09,q10,q18,q24,q25")
    args = ap.parse_args()
    ids = args.ids.split(",")
    qs = [q for q in json.loads((config.DATA / "questions.json").read_text(encoding="utf-8")) if q["id"] in ids]

    rows = []
    for q in qs:
        ag, ua = run(agentic_rag.answer, q["question"])
        fl, uf = run(flat_rag.answer, q["question"])
        gold = set(q["gold_pages"])
        rec = lambda pages: f"{len(gold & set(pages))}/{len(gold)}" if gold else "-"
        print(f"\n=== {q['id']} [{q['type']}] {q['question']}")
        print(f"gold: {q['gold_pages'] or '(unanswerable)'}")
        for i, t in enumerate(ag["trace"], 1):
            print(f"  step {i}: sufficient={t['sufficient']} -> {t['action']}({t['arg'][:60]})"
                  f"  +{len(t.get('added', []))} items  missing: {t['missing'][:90]}")
        print(f"  stop={ag['stop']}  pages={ag['pages']}")
        print(f"  agentic answer: {ag['answer'][:300]}")
        print(f"  flat answer:    {fl['answer'][:300]}")
        rows.append((q["id"], q["type"], ag["steps"], ag["stop"], ua.calls, ua.input_tokens + ua.output_tokens,
                     uf.calls, uf.input_tokens + uf.output_tokens, rec(ag["pages"]), rec(fl["pages"])))

    print("\n| id | type | steps | stop | agentic calls | agentic tokens | flat calls | flat tokens | gold agentic | gold flat |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print("| " + " | ".join(str(x) for x in r) + " |")
    n = len(rows)
    print(f"| **mean** | | {sum(r[2] for r in rows) / n:.1f} | | {sum(r[4] for r in rows) / n:.1f} | "
          f"{sum(r[5] for r in rows) / n:.0f} | {sum(r[6] for r in rows) / n:.1f} | {sum(r[7] for r in rows) / n:.0f} | | |")


if __name__ == "__main__":
    main()
