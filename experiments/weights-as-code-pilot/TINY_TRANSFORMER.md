# Tiny causal Transformer + compiled knowledge

Status: implementation; unmeasured until CI. Inspired by [wtable-lm](https://github.com/Kim-Ai-gpu/wtable-lm) ([preprint](https://doi.org/10.20944/preprints202611.3172.v1)). Original implementation, not a replication.

Hypothesis: correct frozen statistical knowledge improves a real causal neural backbone under equal gradient budgets, and int8 storage preserves the effect with less table memory. A single causal attention block, four heads, width 32, context 32, GELU feedforward, learned positional embeddings and character output projection. The 59-symbol normalized alphabet is inherited. Two frozen channels use last and skip token; at the first visible position the skip contribution is zero. Fixed logit fusion adds both centered log-probability rows; adaptive fusion uses hidden-state-conditioned gates bounded in [0,2]. No target/future lookups. Int8 uses per-bank symmetric quantization with a single scale and dequantizes only indexed rows. No claim of end-to-end int8 inference.

Eleven existing Frontier Lab Markdown documents at a pinned commit, distinct paths from the earlier eight-document regression corpus. Whole-file split and blob verification; exact normalized duplicate rejection, but related research documents can overlap in wording and content, so this is a fresh file-level evaluation, not an independent broad corpus. No new dataset license chosen. Fixed blocks score 32 targets, drop incomplete tails, and reset context each block; report coverage. Tables compile within complete documents; training samples use blocks. All trained arms use the same gradient steps/targets and matched initialization of backbone; all-data neural sees source data from both compile and train splits, but actual sampled unique coverage is not guaranteed. Seven predeclared arms: train-only neural, all-data neural, fixed hybrid, quantized fixed hybrid, shuffled fixed hybrid, adaptive hybrid and adaptive shuffled. Fixed arms have exactly equal trainable counts. Adaptive adds a 2-output gate head and is matched against its shuffled counterpart. The shuffle is a deterministic nonzero cyclic row shift. Three seeds, 160 batches of 16 x 32, fixed optimizer, no test tuning. Report all results, including regressions.

Measure dev/test normalized-character bits, PPL, accuracy, fit/eval times, parameter bytes, bank bytes, quantization error, source and bank hashes. Bytes are tensor payload plus 8-byte scale, not process RSS or optimizer memory. Timing is descriptive on CI hardware; no total compute parity. A small neural model can still be undertrained; stronger baselines and independently approved corpus remain necessary. Tests cover causal prefix invariance, no first-token skip, quantization error, pinned data, and matching. No GPU, no paid training or Hub publication.

Run with Python 3.12 and CPU PyTorch 2.8.0:
```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
cd experiments/weights-as-code-pilot
python -m unittest -v test_tiny_transformer.py
python tiny_transformer.py > transformer-report.json
```
Separate CI workflow keeps the earlier stdlib experiment independent.
