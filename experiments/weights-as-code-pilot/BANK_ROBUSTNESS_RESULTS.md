# Mapped INT8 bank and dropout: measured results

Source: [CI run 46819127111](https://github.com/Svyable/frontier-lab/actions/runs/46819127111), job 143248141774, PR head `33b279930aa9d6a2d82229ccdab6db78c6db9f69`, merged in #34. Both CI workflows passed. Three seeds, arithmetic mean of per-seed metrics. Same previously inspected pinned corpus; not independent generalization.

| Training bank dropout | Inference condition | Dev PPL | Test PPL | Test accuracy | Mean test eval seconds |
|---:|---|---:|---:|---:|---:|
| 0.0 | correct | 13.6050 | 13.9579 | 26.14% | 0.016823 |
| 0.0 | missing | 113.1670 | 109.0128 | 0.62% | 0.011689 |
| 0.0 | wrong | 75.0550 | 75.0372 | 6.53% | 0.016820 |
| 0.25 | correct | 14.5479 | 15.1055 | 24.23% | 0.016618 |
| 0.25 | missing | 25.2775 | 25.4585 | 15.36% | 0.011147 |
| 0.25 | wrong | 27.2262 | 28.2519 | 13.86% | 0.016450 |
| 0.5 | correct | 15.3905 | 16.0214 | 23.21% | 0.016533 |
| 0.5 | missing | 18.4543 | 18.8411 | 21.19% | 0.011208 |
| 0.5 | wrong | 19.5510 | 20.3077 | 17.45% | 0.016496 |
| 1.0 | correct | 34.2101 | 38.0283 | 23.81% | 0.016714 |
| 1.0 | missing | 16.4301 | 16.8260 | 22.32% | 0.011174 |
| 1.0 | wrong | 48.3165 | 52.6902 | 16.00% | 0.016850 |

## Mapped retrieval

All logits and measured NLL, accuracy and counts matched dense INT8 across every held-out block. File size 7022 bytes. Cache counters below are from the first seed; timings are averaged across three seeds. Second-pass counters are cumulative. Cold means application cache only, not cold OS page cache.

| Dropout | Cache rows | First-pass seconds | Second-pass seconds | First-pass hits / misses | Cumulative second-pass hits / misses | Cache tensor bytes |
|---:|---:|---:|---:|---|---|---:|
| 0.0 | 0 | 0.039112 | 0.038999 | 0 / 1820 | 0 / 3640 | 0 |
| 0.0 | 16 | 0.039989 | 0.039732 | 0 / 1820 | 0 / 3640 | 3776 |
| 0.0 | 64 | 0.039787 | 0.039279 | 26 / 1794 | 78 / 3562 | 15104 |
| 0.25 | 0 | 0.039012 | 0.040802 | 0 / 1820 | 0 / 3640 | 0 |
| 0.25 | 16 | 0.040453 | 0.039896 | 0 / 1820 | 0 / 3640 | 3776 |
| 0.25 | 64 | 0.039693 | 0.039376 | 26 / 1794 | 78 / 3562 | 15104 |
| 0.5 | 0 | 0.038871 | 0.039072 | 0 / 1820 | 0 / 3640 | 0 |
| 0.5 | 16 | 0.039653 | 0.039612 | 0 / 1820 | 0 / 3640 | 3776 |
| 0.5 | 64 | 0.039573 | 0.039843 | 26 / 1794 | 78 / 3562 | 15104 |
| 1.0 | 0 | 0.039355 | 0.039148 | 0 / 1820 | 0 / 3640 | 0 |
| 1.0 | 16 | 0.040044 | 0.039987 | 0 / 1820 | 0 / 3640 | 3776 |
| 1.0 | 64 | 0.041061 | 0.039933 | 26 / 1794 | 78 / 3562 | 15104 |

At 50% dropout missing-bank test PPL falls from 109.013 to 18.841 (82.72% reduction) and accuracy rises from 0.62% to 21.19%; correct-bank PPL rises from 13.958 to 16.021. Wrong-bank quality improves but remains below correct-bank quality. 100% dropout is a train-only baseline with inactive gate parameters, not a valid bank-conditioned model; inserting a bank at inference degrades it. No automatic failure detection or safe fallback proven. Python mmap retrieval is about 2.4x slower than dense INT8 here; the 16-row cache had no hits and 64-row cache had little benefit. Memory-mapping was lossless but did not demonstrate lower process RSS. Next: vectorized row gathering and isolated RSS/latency measurements at larger synthetic sizes. No claim about end-to-end performance or general language modeling.
