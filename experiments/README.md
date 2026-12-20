# Experiments

One folder per experiment slug. Include pins, commands, probe results, and links to Hub artifacts.

## Pretrain Index priorities · 2026-12-20

Ranked by the importance of the unresolved question, availability of a credible control and cost of getting a decisive result. Links point to existing lab work. Technique names refer to the [pinned index](../docs/pretrain.json).

| Rank | Intersection | Decision experiment |
|---:|---|---|
| 1 | [Weights as Code](weights-as-code-pilot/CAUSAL_ROUTER_RESULTS.md) × Engram, memory grafting and domain-stratified perplexity | [Executed on four novels](byte-router/). Slow routing won narrowly on continuous text. Require a matched storage and throughput test before scaling. |
| 2 | [Loop dynamics](lyapunov-spectrum/) × Mixture-of-Recursions | [Executed on causal byte transformers](loop-archive/). Settling beat random at four mean loops but trailed fixed depth.
| 3 | [Adaptive archive](atlas-adaptive/) × BPB and scaling-ladder evaluation | [Executed on trained checkpoint histories](loop-archive/). INT8 deltas saved 22–27% across widths and 0% across independent seeds.
| 4 | [Token mask](undertrained-token-mask/) × canonical BPE masking | Cross rare-token suppression with canonical continuation masking in four arms. Measure valid-target suppression and held-out BPB. Requires a verified tokenizer and checkpoint. |
| 5 | [ANNA transfer](anna-transfer-pilot/) × effective-rank and update-norm telemetry | Log rank and update norms before generalization on paired random controls. Reject the diagnostic if it fails to predict held-out improvement. Small existing effects limit the expected payoff. |

[Combined follow-up for #2 and #3](state-codec/) measures pause and resume with an error budget on the recurrent state.

[Margin certificate](margin-certificate/) proves the sharp integer threshold for a bounded readout and tests exact fallback against the original classifier.

[Original transformer](original-certificate/) tests input-dependent contraction on the unmodified readout with measured fallback costs.
