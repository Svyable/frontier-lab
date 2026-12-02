# Causal knowledge-bank routing

Status: implemented, unmeasured until CI.

Motivation: [hot-swap experiment](HOT_SWAP.md) found fast adaptation after replacing frozen tables, but strong negative transfer on old data. Explicit regime labels preserved both capabilities. Test whether a router can infer the applicable bank from already-observed tokens, without labels.

Use the same synthetic generator, two frozen table banks, 32 disjoint adaptation documents, three fixed seeds, and an unchanged learned model. Score each next token before observing it. Only then update the router's likelihood history. No target or future tokens, regime labels, or test fitting in ordinary routes. Teacher-forced observed history is available, not self-generated output. The router compares cumulative likelihood or rolling likelihood (fixed windows 4 and 12). A third-bank variant admits a uniform distribution as an explicit unknown-regime fallback; this fallback is deliberately suited to the uniform stress test and does not establish open-set detection.

Controls: always old, always new, uniform, equal mixture, and a label-aware oracle (not a deployable method). Four test environments: stationary old, stationary shifted, mid-document switch with randomized direction, and unseen uniform tokens. Report all ten arms' perplexity, accuracy, routing accuracy (argmax with deterministic first-index tie break), early and late NLL. The oracle uses true regime labels solely for reference, not training. No threshold tuning on test. Exact document duplicates are excluded. The known shift generator is intentionally easy to distinguish; conclusions are restricted to this artificial problem. A two-bank router cannot identify a third regime. No language-model or factual-editing claim.

Tests check current/future-token invariance, forbidden labels, posterior response to observed evidence, metrics, and unchanged model/table hashes. CPU stdlib only; no new training spend. Inspired by [wtable-lm](https://github.com/Kim-Ai-gpu/wtable-lm) ([paper](https://doi.org/10.20944/preprints202611.3172.v1)), original implementation.

Run: `python -m unittest -v` and `python causal_router.py > router-report.json` in this directory.

Next gate: report all failures, quantify routing overhead and delay, and test real-text domain mixtures with licensed, document-disjoint data and parameter-matched neural controls. Do not enlarge the model until those controls are in place.
