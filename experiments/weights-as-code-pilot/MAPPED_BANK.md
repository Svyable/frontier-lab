# Disk-backed INT8 and missing-bank robustness

Status: implemented, pending CI measurements.

Follow-up to merged #32 and [Transformer results](TRANSFORMER_RESULTS.md). Inspired by [wtable-lm](https://github.com/Kim-Ai-gpu/wtable-lm) ([preprint](https://doi.org/10.20944/preprints202611.3172.v1)); original code, not an upstream implementation.

## Disk format

A versioned little-endian header identifies shape, vocabulary fingerprint and positive finite scale; payload is two contiguous INT8 tables. Export uses an atomic local replacement, file fsync and full-file SHA-256. Open read-only mmap with mandatory expected digest (must come from trusted provenance), exact length/header checks and a streaming digest scan. This authenticates bytes relative to the supplied digest, not the source or truth of the knowledge. File must remain immutable while mapped; atomic replacement is allowed but in-place writes/truncation are unsupported. No persistent dense payload is copied into a tensor. Only indexed rows are decoded, deduplicated per channel per batch, and optionally cached in a bounded LRU. Cache holds FP32 rows, not INT8; cache tensor bytes are reported, not Python overhead, temporary logits, mapped pages, page cache or RSS. File size for the 59-token format is 7,022 bytes (60 header + 6,962 payload). This is a fixed-size experimental format, not a scalable vocabulary or out-of-core compiler. OS paging and startup digest scan may touch every page; "cold" refers only to the application cache, not the OS disk cache. No thread safety or power-loss directory durability guarantee.

## Robustness hypothesis

The last benchmark's trained hybrid failed badly with the bank disconnected. Test whether deterministic whole-batch bank dropout (0%, 25%, 50%, 100%) trades a modest in-domain cost for better missing-bank performance. All four arms share an adaptive Transformer, train-only sample order, initialization, gradient targets and hyperparameters. The 100% arm has inactive gate parameters and does not see the compilation documents; it is a train-only baseline, not an all-data baseline. Evaluate correct INT8, missing and a deterministic wrong-row INT8 bank without tuning. Wrong banks are a stress control, not automatic integrity failure (a valid but inappropriate bank can still be harmful). No claim of automatic detection or failover policy. All seeds and conditions reported. Reuses already-inspected pinned corpus as regression only. No fresh generalization claim.

For each trained checkpoint compare dense INT8 and mapped INT8 logits exactly on every test block; compare NLL, accuracy and counts. Cache budgets 0/16/64 rows; cold and second-pass cache stats and descriptive elapsed time, with opening cost reported separately. Model digest must remain fixed. No extra gradient training for format changes. No GPU, external corpus, new licensing decision or paid training.

Run in this directory with the existing CPU PyTorch dependency: `python -m unittest -v test_mapped_bank.py test_bank_robustness.py`, then `python bank_robustness.py > robustness-report.json`. Tests reject malformed/corrupt banks and validate exact logits, cache bounds and dropout budgets.

Next: if dropout actually improves failure tolerance, use measured tradeoffs to design safe fallback; scale addressing beyond the tiny alphabet with a separately approved corpus. Do not claim disk memory savings or throughput before a realistic large-bank RSS/I/O benchmark.
