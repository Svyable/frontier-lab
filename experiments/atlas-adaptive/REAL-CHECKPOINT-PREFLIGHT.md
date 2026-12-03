# Real-checkpoint alignment: stage 4 preflight

Status: **design only, no checkpoint downloads or model execution**. The 895 synthetic archive checks do not establish model-scale compression or cross-model factual recall.

## Candidate pair

- [openai-community/gpt2](https://huggingface.co/openai-community/gpt2) (GPT-2 causal LM, Hub license metadata MIT).
- [EleutherAI/gpt-neo-125m](https://huggingface.co/EleutherAI/gpt-neo-125m) (GPT-Neo causal LM, Hub license metadata MIT).

These are small separately developed causal-LM families; exact revision SHAs, checkpoint files, tokenizer compatibility, matching hidden dimension, model/data terms and runtime constraints **must be checked and frozen before execution**. Do not substitute random test weights and call them pretrained. No training or paid cloud job is authorized. Use available authorized CPU/local runtime only after review. Hub tags are not a legal audit.

## Freeze before model access

1. Pin immutable repository commit SHAs, exact safetensors file hashes, config/tokenizer hashes, Python/torch/transformers versions, execution hardware and memory cap. Require safe serialization; no remote custom code.
2. Generate a small synthetic prompt corpus with deterministic templates, grouping by semantic subject family and template family; prevent near-duplicate train/test leakage. Separate map-fit, validation and final evaluation partitions. No benchmark claims from generated labels.
3. Check token IDs and boundaries for each prompt under both tokenizers; require a specified semantic token position (e.g. last nonpadding prompt token), report mismatches and do not silently mix them.
4. Predefine layer pairs, anchor count, dimension handling, center/scale rules and comparison protocols. For an unregularized full-rank orthogonal map, use more than hidden dimension many linearly independent fit anchors; report rank and singular values. If rank inadequate, reduce dimension using fit-only PCA or explicitly report nonidentifiability. Select layer pairs on validation only.
5. Fit orthogonal map using training anchors only; fit centering, scale, quantization and PCA on the same partition. Compare identity, shuffled anchors, random orthogonal map, independently quantized features and fit-only PCA. Preserve same-model reference.
6. For compression, evaluate actual serialized archive including all scale/center vectors, transforms, residuals and headers. Compare independently stored direct archives with DEFLATE/Brotli and shared codecs at matched quantization error; permit fallback. No extrapolation from float32 sizes or entropy alone.
7. For functional transfer, run separate matched prompt tests with receiver hidden-state intervention at an architecture-compatible layer. Measure next-token log probability and accuracy against native receiver, wrong-subject donor, shuffled map and no-intervention controls; distinguish donor success/receiver failure cases from both-model successes. Do not use held-out targets to fit maps. No equivalence between nearest-row retrieval and factual recall.
8. Report per-family and per-layer paired errors, failure cases, total compute, memory, compression ratios and functional regressions. Stop if source access or safe checkpoint loading fails.

## Promotion gates

- Source gate: immutable model/config/tokenizer pins and reviewed licenses; verified local resource budget.
- Data gate: frozen subject-family split and duplicate audit before extraction.
- Alignment gate: held-out performance above shuffled and random maps, not just training fit.
- Storage gate: improvement over strongest direct baseline after full accounting at matched error.
- Functional gate: separate causal intervention result; preserve negative or null outcomes.

Do not promote a claim if only a synthetic or geometric metric passes. This is a new experiment proposal, not an implementation or reproduction of Plato's Key.
