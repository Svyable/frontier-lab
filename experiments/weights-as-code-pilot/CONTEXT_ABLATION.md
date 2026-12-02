# Context-channel ablation

Status: implemented; results not yet verified.

Follow-up to the [frozen table pilot](README.md), inspired by [wtable-lm](https://github.com/Kim-Ai-gpu/wtable-lm) ([paper](https://doi.org/10.20944/preprints202611.3172.v1)). Original code, no imported upstream weights or corpus. The first pilot CI passed; this is a separate, more adversarial synthetic experiment, not a replication.

## Question

Does the improvement require correctly addressed frozen context statistics, or can any extra features or access to more data explain it? Can a skip-token table expose a dependency invisible to a last-token neural baseline?

The synthetic generator uses two previous symbols, with 60% skip-token rule, 25% last-token rule, and 15% random draws. A separate test split shifts both rules by one symbol, probing distribution shift without tuning. Exact document duplicates are excluded across all splits; this does not model semantic near-duplicates. The trainable model is a simple last-token logit matrix plus two nonnegative learned gates, not a Transformer. Its restricted receptive field deliberately favors the skip-token table. Two receptive-field-matched neural controls add a learned skip-token logit matrix; they have more gradient parameters than the hybrid, so this controls context access, not parameter count.

Ten arms: train-only neural, same-data/same-gradient-step neural, same-data/more-gradient-step neural, two context-matched neural controls (train-only and same-data/same-step), last-token table only, skip-token table only, both channels, shuffled table rows, and fixed table-only inference. The last four named channel arms except fixed table-only also train the same matrix. Gate gradients are zero for disabled channels; parameter slots and effective gradient parameters are reported separately. Table-only uses two unit gates and a zero matrix. Shuffle uses a derangement, preserving row distribution and serialized size. Gates are fitted on train only; dev/test untouched. All arms report ID and shifted test NLL/PPL/accuracy, gradient events, compile events, table bytes and fit time. Same-data/same-step matches gradient transitions and unique source documents, not total CPU compute; compile and fit durations are descriptive, not system benchmarks.

Run:

```sh
cd experiments/weights-as-code-pilot
python -m unittest -v
python context_ablation.py > context-report.json
```

Three seeds; Python 3.10+ standard library, CPU only. Do not tune on test or suppress negative results. No claim of general language modeling, knowledge editing, or SOTA. Next: add a parameter-matched two-context control, licensed document-disjoint real text, then a tiny neural backbone and memory/latency instrumentation. No new training spend.
