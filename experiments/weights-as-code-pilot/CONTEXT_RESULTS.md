# Context ablation: measured results

Source: [GitHub Actions run 46810031791](https://github.com/Svyable/frontier-lab/actions/runs/46810031791), job 143217637077, evaluated PR head `26a4f6b3694dbff40b285224cdd8475557bf0076`, merged via #25. CI completed successfully. Three fixed seeds; arithmetic means of per-seed metrics. Full per-seed JSON is in the run artifact. No independent reproduction yet.

| Arm | ID PPL | ID accuracy | Shifted PPL | Shifted accuracy |
|---|---:|---:|---:|---:|
| neural_train_only | 11.158 | 26.94% | 25.283 | 2.39% |
| neural_same_data_same_steps | 11.068 | 26.96% | 24.995 | 2.41% |
| neural_same_data_more_steps | 11.047 | 26.99% | 26.904 | 2.37% |
| neural_context_train_only | 3.555 | 62.36% | 126.950 | 1.35% |
| neural_context_same_data_same_steps | 3.520 | 62.71% | 124.809 | 1.37% |
| last_token_only | 11.117 | 26.94% | 26.454 | 2.39% |
| skip_token_only | 3.793 | 61.13% | 134.899 | 1.37% |
| both_channels | 3.778 | 61.65% | 143.474 | 1.37% |
| shuffled_channels | 11.215 | 26.70% | 25.218 | 2.37% |
| table_only_fixed | 4.149 | 62.24% | 78.973 | 1.59% |

Correctly addressed tables help relative to the shuffled and last-token controls. The receptive-field-matched neural arm outperforms the hybrid in ID perplexity, with more effective learned parameters. Both fail under the deliberately severe synthetic shift; fixed tables also fail. No superiority to matched-context neural models, real-text language modeling, or SOTA is established. The next experiment tests whether table replacement can restore performance with zero new gradient updates. These are recorded observations, not expected outcomes.
