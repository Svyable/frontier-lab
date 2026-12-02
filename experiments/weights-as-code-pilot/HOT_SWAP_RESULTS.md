# Hot-swap adaptation: measured results

Source: [CI run 46810500940](https://github.com/Svyable/frontier-lab/actions/runs/46810500940), job 143219199600, PR head `4cf7e5ae72588da24b56535522339ff6ea9165ce`, merged in #26. Three fixed seeds, arithmetic mean of per-seed metrics. CI success is not independent replication.

| New docs | Arm | Old PPL | Old accuracy | Shifted PPL | Shifted accuracy |
|---:|---|---:|---:|---:|---:|
| 0 | hybrid | 3.778 | 61.65% | 143.474 | 1.37% |
| 0 | neural | 3.520 | 62.71% | 124.809 | 1.37% |
| 0 | table_only | 4.149 | 62.24% | 78.973 | 1.59% |
| 8 | table_swap | 26.329 | 5.66% | 4.948 | 63.57% |
| 8 | table_blend | 5.891 | 38.68% | 13.394 | 8.88% |
| 8 | table_only_swap | 26.744 | 4.12% | 4.819 | 59.38% |
| 8 | neural_finetune | 3.686 | 60.94% | 59.059 | 1.56% |
| 8 | hybrid_finetune | 15.195 | 24.55% | 16.054 | 6.72% |
| 8 | declared_regime_route | 3.778 | 61.65% | 4.948 | 63.57% |
| 32 | table_swap | 58.358 | 3.86% | 3.798 | 68.06% |
| 32 | table_blend | 7.007 | 30.00% | 8.107 | 22.32% |
| 32 | table_only_swap | 52.825 | 3.62% | 3.653 | 65.63% |
| 32 | neural_finetune | 4.756 | 55.63% | 12.789 | 9.64% |
| 32 | hybrid_finetune | 15.522 | 15.51% | 12.310 | 21.92% |
| 32 | declared_regime_route | 3.778 | 61.65% | 3.798 | 68.06% |
| 128 | table_swap | 89.476 | 3.41% | 3.765 | 69.20% |
| 128 | table_blend | 7.614 | 23.58% | 6.316 | 33.40% |
| 128 | table_only_swap | 74.589 | 3.13% | 3.521 | 67.57% |
| 128 | neural_finetune | 13.275 | 5.99% | 3.437 | 68.68% |
| 128 | hybrid_finetune | 22.499 | 3.95% | 7.672 | 45.55% |
| 128 | declared_regime_route | 3.778 | 61.65% | 3.765 | 69.20% |

At 8 adaptation documents, table replacement recovered shifted accuracy to 63.57%, versus 1.56% for one-pass neural fine-tuning. At 128 documents, neural fine-tuning achieves better shifted perplexity (3.437 versus 3.765), while table replacement is slightly better in accuracy. Neither preserves old performance without routing. Explicit two-bank selection retains old metrics exactly, but requires known regime labels and double table slots. Fixed table-only replacement beats the hybrid's shifted perplexity at 32 and 128 documents, so the experiment does not establish that the learned backbone is essential. No timing or real-language advantage established. This synthetic task has a deliberate simple rule shift, a favorable setting for recompilation; the next test removes regime labels and uses causal observed history.
