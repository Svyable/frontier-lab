# Real-text matched controls

Status: implemented, pending CI measurements.

Inspired by [wtable-lm](https://github.com/Kim-Ai-gpu/wtable-lm), [paper](https://doi.org/10.20944/preprints202611.3172.v1). This is original code, not a replication. Following synthetic context, adaptation, and routing experiments, test whether correctly addressed frozen tables still help on actual repository text with identical receptive fields, trainable parameter counts and gradient-event budgets.

Corpus: eight existing Frontier Lab Markdown files read at a fixed Git commit, with each Git blob hash checked before tokenization. No new dataset license or external corpus imported; no document text copied into the report. Compile/train/dev/test split by whole file, exact normalized duplicates rejected, no transitions across file boundaries. Text is lowercased, whitespace collapsed, and mapped to a fixed ASCII-ish alphabet with an unknown symbol; report bits per normalized character, not raw byte perplexity. This is a tiny, related, potentially boilerplate-overlapping corpus from our own project, not representative natural language or independent held-out research. Test documents were chosen before running this experiment but share topic/style with training documents; no semantic deduplication claim.

All trained arms use the same two learned context-to-logit matrices and exact same number of gradient events, with frozen table scale fixed at 0.5 or 1.0. The train-only, hybrid, and shuffle arms share identical shuffled training samples; the all-data neural control sees the same unique source text as the hybrid, once each rather than repeated train-only examples. Fixed table-only is a separate zero-gradient control. All configurations are predeclared, no test-based selection. The tables contain two marginal conditional distributions, not learned neural parameters; additive logit bias is not upstream fusion. The model is a two-context log-linear predictor, not a Transformer. Report all seeds/arms, compile and fit durations, table storage, source hashes and dev/test metrics. This matches gradient-event counts, not wall-clock compute or stored bytes.

Run from this directory (checkout needs pinned Git history):
```sh
python -m unittest -v
python real_text.py > real-text-report.json
```

If the hybrid does not beat the same-context/all-data neural control, record the negative result; do not scale prematurely. Next gate: a broader approved corpus, stronger tiny neural baseline, parameter and total storage comparisons, and a preregistered test of real-text routing. No paid training or external publication.
