# Slow updates for frozen language banks

**Measured on CPU, Python 3.12.16.** A small causal update improves on a tuned pooled byte predictor by 0.0111 bits per byte across four equal-length passages. It loses narrowly on one switching schedule. The gain is too small to justify four table lookups on quality alone.

## Why this experiment

The [previous router](../weights-as-code-pilot/CAUSAL_ROUTER_RESULTS.md) switched between synthetic generators. The [bank failure tests](../weights-as-code-pilot/BANK_ROBUSTNESS_RESULTS.md) showed how brittle the hybrid was when its bank disappeared. Does a generalist bank plus three specialists help on real unseen text?

The [Pretrain Index](../../docs/pretrain.json) suggested [Engram](https://github.com/Sudhendra/pretrain-index/blob/eba0034d774ee3c9dbd188e24c0a42f762975a8e/techniques/memory-and-scaling/engram-and-hashed-ngram-memory.md), [memory grafting](https://github.com/Sudhendra/pretrain-index/blob/eba0034d774ee3c9dbd188e24c0a42f762975a8e/techniques/memory-and-scaling/memory-grafting-offline-conditional-memory.md) and [domain-stratified evaluation](https://github.com/Sudhendra/pretrain-index/blob/eba0034d774ee3c9dbd188e24c0a42f762975a8e/techniques/eval-and-diagnostics/domain-stratified-perplexity-paloma.md). We isolate the lookup and gating question with exact byte counts. No embeddings, neural training or reproduction of those papers.

## Result on separate passages

Lower bits per byte (BPB) wins. Each predictor independently selected depth and smoothing on development data. The two interleaved streams reuse the first three passages and are excluded from the mean.

| Stream | Pooled | Static mean | Fixed share | Slow update |
|---|---:|---:|---:|---:|
| Carroll, Alice’s Adventures in Wonderland | 2.0534 | 2.1304 | 2.0505 | **2.0401** |
| Austen, Pride and Prejudice | 2.0433 | 2.1035 | 2.0406 | **2.0279** |
| Doyle, The Adventures of Sherlock Holmes | 2.1314 | 2.1609 | 2.1308 | **2.1241** |
| Dickens, A Tale of Two Cities (unseen author) | 2.2777 | 2.2985 | 2.2780 | **2.2692** |
| Four-book mean | 2.1265 | 2.1733 | 2.1250 | **2.1154** |
| Switch every 64 bytes | 2.2724 | 2.3081 | 2.2689 | **2.2573** |
| Switch every 1,024 bytes | 2.0858 | 2.1405 | **2.0840** | 2.0878 |

For each byte, predict with the weighted average of the banks. After observing the byte, calculate each bank’s responsibility as its weighted probability divided by the mixture probability. Start uniformly. Fixed share replaces the weights with 255/256 responsibility plus 1/256 uniform mass. **Slow update keeps 63/64 of the previous weights and adds 1/64 of responsibility.** Neither needs labels or advance notice of switches. Both query all four banks. Under log loss, a hard source choice can be worse than blending even with the correct source label.

## What changed under stronger controls

1. [Initial sweep](results.csv) used unscaled interpolated Witten–Bell smoothing and depths 2, 5 and 8. At depth 5 static averaging beat fixed share and pooling on all six streams. The extra controls include the three-specialist mean, soft likelihood windows of 4, 12 and 256 bytes, cumulative likelihood, fixed share without the pooled expert, and label-selected specialists when available. Delta is share4 minus pool. Intervals use 2,000 paired resamples of 2,048-byte blocks.
2. [Follow-up](confirmation.csv) compared the new slow rule with independently tuned alternatives. Each chose the lowest mean dev BPB over depths 3–8 and escape multipliers 0.5, 1, 2, 4, 8, 16. At each suffix use (target count + escape × shorter-context probability) / (total count + escape), starting at 1/256. Escape is multiplier × distinct continuations. Pool and fixed share chose (7,8), static chose (7,4), slow chose (8,8). Static lost on every stream. A normalization test caught a missing shorter-context factor during development. The invalid run was discarded and the unchanged grid rerun after repair.
3. [Matched-depth audit](paired.csv) holds smoothing at 8 and compares slow minus pool on the same suffixes at depths 7 and 8. All eight point estimates favor slow. At depth 7 the Holmes 95% block interval crosses zero (−0.0110 to +0.0007 BPB). These descriptive intervals resample 1,024-byte paired blocks 2,000 times with seed 460, conditional on one stream and its routing history. They cannot quantify generalization across authors.

## Data and limits

[Git pins and SHA-256 digests](books.tsv) identify the GITenberg editions. No books are bundled. Keep original bytes and line endings between Gutenberg markers. Half-open body ranges for the first three books are [0,80000) train, [80000,96000) dev, [96000,128768) initial test and [130000,146384) follow-up. Dickens contributes only test passages. No training contexts span books. Interleaving cycles Carroll, Austen, Doyle without resetting at switches. Each new stream starts cold. Offsets are disjoint, though repeated phrases and formatting can recur. The follow-up is exploratory and used different passages within the same four books.

All arms see the same 240,000 unique training positions. At depth 8 the four banks store 1,056,826 context rows combined versus 466,249 for pooling alone. No latency, equal-memory, compressed-file or transformer claim. The slow mean saves roughly 91 ideal coding bytes over 65,536 targets before any model cost. Next test a single pooled table with per-source counts under a fixed byte budget and measure throughput.

## Reproduce

From this directory with Python 3.12, Git and an empty writable cache path, run

```sh
cache=$(mktemp -d)
python -m unittest -v
python run.py "$cache" > /tmp/results.csv
python confirm.py "$cache" > /tmp/confirmation.csv
python paired.py "$cache" > /tmp/paired.csv
for f in results confirmation paired; do diff -u "$f.csv" "/tmp/$f.csv"; done
```
