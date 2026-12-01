# Benchmark results

25 questions · generator = MODEL_STRONG (`nvidia/nemotron-3.5-super-vl:free`) · judge = same model, judge cost excluded

prices (USD per 1M tokens in / out, as recorded per row): strong 0 / 0 · fast 0 / 0

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 18% | 0% | 10.27 | 1.0 | 58 / 786 | 0.0000 | 0 |
| flat | 90% | 93% | 4.88 | 1.0 | 1037 / 389 | 0.0000 | 0 |
| agentic | 90% | 92% | 19.38 | 2.2 | 1949 / 1976 | 0.0000 | 0 |
| wiki | 52% | 93% | 7.51 | 1.0 | 2840 / 625 | 0.0000 | 0 |
| graph | 76% | 91% | 6.23 | 1.0 | 2787 / 499 | 0.0000 | 0 |
| hybrid | 80% | 98% | 6.20 | 1.0 | 2857 / 505 | 0.0000 | 0 |
| global | 38% | 93% | 8.98 | 1.0 | 3110 / 655 | 0.0000 | 0 |

## Accuracy by question type

| type | closed_book | flat | agentic | wiki | graph | hybrid | global |
|---|---|---|---|---|---|---|---|
| aggregation (n=2) | 25% | 75% | 75% | 0% | 75% | 75% | 25% |
| conflict (n=1) | 50% | 50% | 50% | 100% | 50% | 50% | 100% |
| cross_component (n=3) | 0% | 83% | 83% | 0% | 50% | 83% | 33% |
| multi_hop (n=4) | 12% | 88% | 88% | 62% | 88% | 88% | 50% |
| single_hop (n=13) | 15% | 96% | 96% | 58% | 77% | 77% | 23% |
| unanswerable (n=2) | 50% | 100% | 100% | 100% | 100% | 100% | 100% |

## One-off indexing cost

| index | LLM calls | tokens in / out | LLM time (s) | cost (USD) |
|---|---|---|---|---|
| graph | 143 | 182743 / 734887 | 7583.7 | 0.0 |
| wiki | 267 | 433665 / 1344811 | 12066.3 | 0.0 |
| global | 16 | 44449 / 75937 | 716.6 | 0.0 |

## Per-question scores

| id | type | closed_book | flat | agentic | wiki | graph | hybrid | global |
|---|---|---|---|---|---|---|---|---|
| q01 | single_hop | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.0 |
| q02 | single_hop | 0.0 | 1.0 | 1.0 | 0.0 | 1.0 | 1.0 | 0.5 |
| q03 | single_hop | 0.5 | 1.0 | 1.0 | 1.0 | 1.0 | 0.0 | 0.5 |
| q04 | single_hop | 0.0 | 1.0 | 1.0 | 0.0 | 1.0 | 1.0 | 0.0 |
| q05 | single_hop | 0.5 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q06 | multi_hop | 0.0 | 1.0 | 1.0 | 0.0 | 1.0 | 1.0 | 1.0 |
| q07 | aggregation | 0.0 | 0.5 | 0.5 | 0.0 | 0.5 | 0.5 | 0.5 |
| q08 | single_hop | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.0 |
| q09 | cross_component | 0.0 | 0.5 | 0.5 | 0.0 | 0.5 | 0.5 | 0.0 |
| q10 | cross_component | 0.0 | 1.0 | 1.0 | 0.0 | 1.0 | 1.0 | 1.0 |
| q11 | conflict | 0.5 | 0.5 | 0.5 | 1.0 | 0.5 | 0.5 | 1.0 |
| q12 | single_hop | 0.0 | 0.5 | 0.5 | 0.5 | 1.0 | 0.5 | 0.0 |
| q13 | single_hop | 0.0 | 1.0 | 1.0 | 1.0 | 0.0 | 0.5 | 0.0 |
| q14 | cross_component | 0.0 | 1.0 | 1.0 | 0.0 | 0.0 | 1.0 | 0.0 |
| q15 | single_hop | 0.5 | 1.0 | 1.0 | 0.0 | 1.0 | 1.0 | 0.0 |
| q16 | single_hop | 0.0 | 1.0 | 1.0 | 0.0 | 1.0 | 1.0 | 1.0 |
| q17 | multi_hop | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.0 |
| q18 | multi_hop | 0.0 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.0 |
| q19 | single_hop | 0.5 | 1.0 | 1.0 | 0.5 | 0.0 | 0.0 | 0.0 |
| q20 | single_hop | 0.0 | 1.0 | 1.0 | 1.0 | 0.0 | 1.0 | 0.0 |
| q21 | aggregation | 0.5 | 1.0 | 1.0 | 0.0 | 1.0 | 1.0 | 0.0 |
| q22 | single_hop | 0.0 | 1.0 | 1.0 | 0.5 | 1.0 | 1.0 | 0.0 |
| q23 | multi_hop | 0.5 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q24 | unanswerable | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q25 | unanswerable | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |

Prices come from PRICE_* in .env at run time (placeholders unless you set them); indexing cost is priced when the index is built. Latency = max(wall time, recorded LLM time): cache hits replay the original call latency.
