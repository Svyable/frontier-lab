# Nonlinear gated knowledge: measured results

Source: [CI run 46812231229](https://github.com/Svyable/frontier-lab/actions/runs/46812231229), job 143225059043, PR head `7d9ef12b4739e6e34e6f7af5a08010e5d8888403`, merged in #31. Three fixed seeds; means of per-seed metrics. Reused eight-file regression corpus, not a fresh blind test.

| Arm | Dev PPL | Test BPC | Test PPL | Test accuracy | Test gate means (last / skip) |
|---|---:|---:|---:|---:|---|
| neural_train_only | 22.1084 | 3.7959 | 13.8905 | 26.10% | 0.000 / 0.000 |
| neural_all_data | 16.8311 | 3.8311 | 14.2340 | 25.52% | 0.000 / 0.000 |
| hybrid_fixed | 16.4112 | 3.7456 | 13.4133 | 27.05% | 1.000 / 1.000 |
| shuffled_fixed | 24.8625 | 3.9130 | 15.0650 | 25.76% | 1.000 / 1.000 |
| hybrid_adaptive | 16.5066 | 3.7069 | 13.0586 | 27.02% | 1.101 / 0.561 |
| shuffled_adaptive | 22.2023 | 3.7956 | 13.8869 | 26.68% | 0.165 / 0.200 |

The adaptive hybrid achieves 8.26% lower test PPL than all-data neural, with 18 additional gate parameters. It improves on fixed fusion by 2.64% on test, while fixed fusion has slightly better dev PPL. Adaptive gates are much lower on shuffled tables, but trained in separate models; this is not evidence of automatic corruption detection after deployment. Shuffled adaptive approaches the train-only baseline. No general language modeling, equal total storage, or independent replication claim. Next: a small causal Transformer on predeclared fresh file paths, including int8 table compression.
