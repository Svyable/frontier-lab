# Experiments

One folder per experiment slug. Include pins, commands, probe results, and links to Hub artifacts.

## Pretrain Index priorities · 2026-12-20

Ranked by the importance of the unresolved question, availability of a credible control and cost of getting a decisive result. Links point to existing lab work. Technique names refer to the [pinned index](../docs/pretrain.json).

| Rank | Intersection | Decision experiment |
|---:|---|---|
| 1 | [Weights as Code](weights-as-code-pilot/CAUSAL_ROUTER_RESULTS.md) × Engram, memory grafting and domain-stratified perplexity | [Executed on four novels](byte-router/). Slow routing won narrowly on continuous text. Require a matched storage and throughput test before scaling. |
| 2 | [Loop dynamics](lyapunov-spectrum/) × Mixture-of-Recursions | Use the existing settling probe to exit early. Compare held-out retrieval accuracy at equal mean depth against fixed and random halting. The current probe makes this cheap to falsify. |
| 3 | [Adaptive archive](atlas-adaptive/) × BPB and scaling-ladder evaluation | Compare total archive bytes at identical held-out BPB across checkpoint sizes. Synthetic exact decoding is established. Real checkpoint access and task controls remain gates. |
| 4 | [Token mask](undertrained-token-mask/) × canonical BPE masking | Cross rare-token suppression with canonical continuation masking in four arms. Measure valid-target suppression and held-out BPB. Requires a verified tokenizer and checkpoint. |
| 5 | [ANNA transfer](anna-transfer-pilot/) × effective-rank and update-norm telemetry | Log rank and update norms before generalization on paired random controls. Reject the diagnostic if it fails to predict held-out improvement. Small existing effects limit the expected payoff. |
