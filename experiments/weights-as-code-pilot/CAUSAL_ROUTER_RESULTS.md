# Causal routing: measured results

Source: [CI run 46810894229](https://github.com/Svyable/frontier-lab/actions/runs/46810894229), job 143220524367, PR head `f8c9e7e7d06525200d7a34d30492b522a68df384`, merged in #28. Three fixed seeds, arithmetic means of per-seed metrics. CI success is not independent replication.

| Arm | Environment | PPL | Next-symbol accuracy | Routing accuracy | Early NLL | Late NLL |
|---|---|---:|---:|---:|---:|---:|
| old | old | 3.778 | 61.65% | 100.00% | 1.380 | 1.317 |
| old | shift | 143.474 | 1.37% | 0.00% | 4.633 | 5.027 |
| old | switch | 22.612 | 30.56% | 50.00% | 3.094 | 3.120 |
| old | unknown | 66.144 | 5.54% | 0.00% | 4.215 | 4.179 |
| new | old | 58.358 | 3.86% | 0.00% | 4.078 | 4.046 |
| new | shift | 3.798 | 68.06% | 100.00% | 1.454 | 1.307 |
| new | switch | 15.498 | 34.45% | 50.00% | 2.669 | 2.748 |
| new | unknown | 48.688 | 7.43% | 0.00% | 3.850 | 3.878 |
| uniform | old | 16.000 | 6.58% | 0.00% | 2.773 | 2.773 |
| uniform | shift | 16.000 | 5.99% | 0.00% | 2.773 | 2.773 |
| uniform | switch | 16.000 | 6.01% | 0.00% | 2.773 | 2.773 |
| uniform | unknown | 16.000 | 6.42% | 100.00% | 2.773 | 2.773 |
| equal | old | 5.594 | 40.74% | 100.00% | 1.768 | 1.711 |
| equal | shift | 6.177 | 23.15% | 0.00% | 1.920 | 1.798 |
| equal | switch | 6.243 | 32.72% | 50.00% | 1.881 | 1.820 |
| equal | unknown | 39.972 | 5.89% | 0.00% | 3.687 | 3.682 |
| oracle | old | 3.778 | 61.65% | 100.00% | 1.380 | 1.317 |
| oracle | shift | 3.798 | 68.06% | 100.00% | 1.454 | 1.307 |
| oracle | switch | 4.096 | 62.29% | 100.00% | 1.460 | 1.399 |
| oracle | unknown | 16.000 | 6.42% | 100.00% | 2.773 | 2.773 |
| cumulative | old | 3.899 | 60.01% | 98.86% | 1.544 | 1.320 |
| cumulative | shift | 3.919 | 66.05% | 94.63% | 1.624 | 1.308 |
| cumulative | switch | 14.539 | 34.52% | 53.17% | 1.626 | 2.906 |
| cumulative | unknown | 47.350 | 6.56% | 0.00% | 3.773 | 3.866 |
| rolling_4 | old | 3.940 | 59.73% | 98.25% | 1.544 | 1.332 |
| rolling_4 | shift | 3.937 | 65.86% | 94.32% | 1.624 | 1.313 |
| rolling_4 | switch | 5.701 | 53.48% | 84.56% | 1.626 | 1.765 |
| rolling_4 | unknown | 46.024 | 6.61% | 0.00% | 3.773 | 3.833 |
| rolling_12 | old | 3.899 | 60.01% | 98.86% | 1.544 | 1.320 |
| rolling_12 | shift | 3.919 | 66.05% | 94.63% | 1.624 | 1.308 |
| rolling_12 | switch | 9.705 | 42.61% | 66.43% | 1.626 | 2.414 |
| rolling_12 | unknown | 47.318 | 6.53% | 0.00% | 3.773 | 3.865 |
| rolling3_4 | old | 4.064 | 59.73% | 94.20% | 1.600 | 1.358 |
| rolling3_4 | shift | 4.116 | 65.86% | 87.64% | 1.675 | 1.356 |
| rolling3_4 | switch | 5.819 | 53.48% | 77.75% | 1.687 | 1.777 |
| rolling3_4 | unknown | 17.660 | 6.61% | 85.54% | 2.968 | 2.850 |
| rolling3_12 | old | 3.971 | 60.01% | 96.83% | 1.600 | 1.329 |
| rolling3_12 | shift | 3.994 | 66.05% | 91.97% | 1.675 | 1.319 |
| rolling3_12 | switch | 9.678 | 42.61% | 60.98% | 1.687 | 2.398 |
| rolling3_12 | unknown | 16.825 | 6.53% | 90.46% | 2.968 | 2.791 |

A four-token rolling router identifies the original regime at 98.25%, shifted at 94.32%, and within-document switches at 84.56%. On switches its perplexity (5.701) improves on equal mixing (6.243) and cumulative routing (14.539), but not the label-aware oracle (4.096). The 12-token three-bank router identifies the uniform unknown regime at 90.46%, with perplexity 16.825 versus the uniform baseline's 16.000. That fallback is explicitly matched to the artificial unknown distribution; it is not general open-set detection. Without fallback, unknown-regime performance is poor. The three-bank router also sacrifices known-regime routing accuracy. Windows are predeclared alternatives, not a single best configuration. Teacher-forced history, simple synthetic distributions, no proof of general language-model routing or independent replication. Next: match trainable parameters and context on actual text.
