# Weights as Code: frozen-table pilot

Status: **implementation, results not yet independently run or recorded**.

Upstream: [Kim-Ai-gpu/wtable-lm](https://github.com/Kim-Ai-gpu/wtable-lm), [preprint DOI](https://doi.org/10.20944/preprints202611.3172.v1), MIT upstream. This is original small-scale code inspired by the method, not a fork, reproduction, or use of upstream weights.

## Hypothesis and design

A corpus-derived frozen conditional table, gated into logits by a learned scalar, can reduce held-out next-token loss on a simple structured distribution with fewer gradient updates. The upstream model instead uses 18 channels and a Transformer; its separate hidden-state/subject-span fact editor is not evidence that tables cause better editing.

Run on Python 3.10+ (stdlib, CPU only):

```sh
cd experiments/weights-as-code-pilot
python -m unittest -v
python pilot.py > report.json
```

Three fixed seeds; 256 compile, 128 train, 64 dev, 64 test synthetic documents per seed, exact duplicate sequences excluded across splits. The fixed vocabulary is 16 symbols; transitions are learned, no cross-document pairs. Same 257 stored parameter scalars in each arm; the gate has zero gradient in both no-table controls (256 effective trainable scalars). The controls are gradient-only on train data and gradient-only on all compile+train data; the latter sees the same unique data as the table arm but more gradient steps. The frozen table is additive logit bias, not upstream probability fusion. No pretrained model, GPU, internet, external corpus or spend. The task is deliberately favorable to first-order tables and does not test long-context reasoning.

Report each arm's test perplexity, accuracy, gradient/compile transitions, table serialized bytes, runtime, and split/table hashes. Runtime is descriptive, not an optimized systems comparison; JSON bytes are not peak RAM. Report all seeds and negative outcomes. Do not tune on test. Do not claim SOTA.

## Next gates

1. Run and record measured results with Python/platform and commit hash. Compare equal gradient and equal data controls; reject gains caused by test leakage.
2. Extend to a licensed, document-disjoint corpus, matched tiny neural backbones, frozen n-gram/skip-gram channels, and a table-shuffling control; measure peak RSS, total data/compute and latency.
3. Separately benchmark editing with and without the table, including paraphrase, alias, relation collisions, unrelated prompts, reverse and multi-hop queries; compare explicit lookup/RAG, no-edit and hidden-state-gated overlay. Do not call explicit lookup a neural edit.
4. Svenbot integration: opt-in local fact packs with explicit subject/relation matching, source claims, corrections and abstention; no hidden-state/logit access in its existing remote-style backend protocol. Only consider a native backend after evidence and resource gates.

No external training spend or publishing authorized by this experiment.
