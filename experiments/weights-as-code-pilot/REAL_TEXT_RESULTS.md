# Real-text matched controls: measured results

Source: [CI run 46811288177](https://github.com/Svyable/frontier-lab/actions/runs/46811288177), job 143221867518, PR head `1905c8e321bdd9ddb5f39b44e2cb47b4f214efd2`, merged in #30. Pinned corpus commit `cc18a87581748a2a27358083729f335b71b54e79`, vocabulary 59. Three seeds; arithmetic means of per-seed metrics.

| Arm | Dev BPC | Dev PPL | Dev accuracy | Test BPC | Test PPL | Test accuracy |
|---|---:|---:|---:|---:|---:|---:|
| neural_train_only | 4.5059 | 22.7211 | 18.42% | 3.9433 | 15.3830 | 26.83% |
| neural_all_data | 4.2212 | 18.6519 | 22.62% | 3.9775 | 15.7526 | 27.72% |
| hybrid_half | 4.0823 | 16.9393 | 20.04% | 3.7223 | 13.1982 | 27.45% |
| hybrid_full | 3.8955 | 14.8821 | 21.47% | 3.6721 | 12.7470 | 27.73% |
| shuffled_half | 4.4441 | 21.7712 | 18.79% | 3.9096 | 15.0282 | 26.24% |
| table_only | 4.0621 | 16.7036 | 25.48% | 4.1368 | 17.5916 | 23.32% |

Full weighting achieves 19.08% lower mean test perplexity than the all-data neural arm, with identical trainable parameter counts (6,962), context and gradient-event counts. Accuracy is essentially unchanged. Shuffled tables slightly improve perplexity relative to the train-only baseline, but less than correctly addressed tables. The table-only control is worse on held-out test perplexity. This is a tiny related-document corpus; no independent replication, general-language claim, equal total compute or equal total storage. The nonlinear follow-up reuses these data for regression only, not a fresh blind test.

## Pinned corpus

| Split | File | Git blob | Normalized characters | Unknown characters |
|---|---|---|---:|---:|
| compile | `README.md` | `c3b98b7ff35713eaf59a657d7888755196f79f76` | 2029 | 11 |
| compile | `AGENTS.md` | `365d92a88a8d4cec9054e9545b2665a497b4cc01` | 1728 | 3 |
| compile | `docs/METHOD.md` | `a38628ecfea72d875add29e7029d770996d901f5` | 1157 | 0 |
| train | `experiments/weights-as-code-pilot/README.md` | `a10921d7ebba3e4a8db9ae60425cf7fd52eb5bce` | 2943 | 0 |
| train | `experiments/weights-as-code-pilot/CONTEXT_ABLATION.md` | `9d20d675942f5d4d1039c3bc61d64fe65279711c` | 2766 | 3 |
| dev | `hub/PUBLISH.md` | `65b453fab91391ebd8e72da7869e3d02fe680e65` | 724 | 6 |
| test | `experiments/weights-as-code-pilot/HOT_SWAP.md` | `3188c13d596119fb48bc2531ff0f8ac1d88113f3` | 2466 | 0 |
| test | `experiments/weights-as-code-pilot/CAUSAL_ROUTER.md` | `57c55bf01ca900c64708a8e537aa9f5a5d9b9688` | 2447 | 0 |
