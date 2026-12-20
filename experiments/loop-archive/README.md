# Recursive inference and checkpoint storage

Two CPU experiments with the same small trained causal transformers. Inputs come from the [pinned byte-router corpus](../byte-router/books.tsv). The [Pretrain Index](../../docs/pretrain.json) entries for Mixture-of-Recursions and BPB scaling ladders motivated the tests. This is an original implementation. It makes no claim to reproduce the upstream techniques or to align unrelated pretrained models.

## Protocol

- The block follows the [lab's loop pilot](../lyapunov-spectrum/mlx_train_loop.py). It uses input injection, three causal attention heads, pre-normalization, a GELU feedforward layer and a 50% damped update. The block weights are shared across depths. The alphabet contains all 256 bytes.
- Train on the first 80,000 body bytes each of Carroll, Austen and Doyle. Use 512 AdamW steps, learning rate 0.004, gradient clipping at 1, batch 16, length 24, cycling depths 2, 4, 6 and 8. Each run draws 196,608 prediction targets with replacement. Dickens is absent from training. There is no test-driven checkpoint selection.
- Evaluate on four books in manifest order. Halting uses [96000,134400) with one next-byte query per disjoint 25-byte record. Archive evaluation uses [135000,144600) with 24 causal targets per record. These tests use different target sets. Both are held out from this training, although the earlier byte-router study used overlapping passages.
- Local environment is Python 3.12.16, torch 2.8.0+cpu, NumPy 2.3.5, Brotli 1.2.1 and a single PyTorch CPU thread on an AMD EPYC 9V74 virtual host. The unit of replication for halting is a training seed. Timing repetitions measure system noise.

## 2 · Can settling allocate loops better?

The [settling probe](../lyapunov-spectrum/halting_check.py) motivates a finite-time contraction estimate. At the last query position let d(t) be the norm of the latest state update and r = d(t)/d(t−1). The inferred local log rate is log(r) per loop. Rank by d(t) × (r + r² + r³ + r⁴) divided by the current readout-state norm. This estimates remaining movement if the ratio persists. It is a heuristic, with no guarantee of contraction or agreement with the leading Jacobian Lyapunov exponent.

Each batch mixes 96 queries. For a budget of four loops, run two steps for all queries, then continue the 48 highest scores to six. For six, run four then continue half to eight. A query includes its whole 24-byte context. The gate cannot see the target. The implementation physically gathers the remaining rows and scatters back their final states. Hooks verify the exact count of transformer row evaluations. This is batch-relative routing and does not address batch-one generation or KV-cache reuse.

Controls use fixed depth, a uniform random half, smallest top-two logit margin, or settling score divided by that margin. Margin and hybrid are exploratory follow-ups. All see the same batches. Only the transformer work is equalized. The margin policies require an extra head pass. Random quality averages 32 assignments using cached early/late outcomes after checking an actual compacted pass. Timings always execute the complete policy.

Quality uses 6,144 queries per seed (11, 29, 47) at width 48. Time covers 768 queries per repetition in inference mode, from in-memory byte IDs through logits, including selection and compaction, excluding I/O, target scoring and model initialization. One warm-up and seven shuffled-order timed repetitions per seed. Report mean quality, median of seed median milliseconds and median of within-seed speed ratios relative to fixed eight. Timings vary with host load. The speed ratios need not equal the ratios of aggregate times.

## 3 · Can we store a checkpoint history more cheaply?

The [adaptive archive](../atlas-adaptive/) idea is applied here to actual weights. Store snapshots at steps 384, 448 and 512 for seed 11. The negative control uses three width-48 final checkpoints from distinct initializations. INT8 quantization is symmetric per tensor with a float32 scale. All candidates start from the exact same quantized bytes.

Direct choices include raw, zlib level 9, Brotli quality 6, independent per-checkpoint selection and corresponding-byte interleaving before compression. The adaptive candidate can also choose between direct, bytewise modulo-256 differences and XOR against the previous checkpoint, with an independent compressor per section. Store the first checkpoint directly. All lengths include the versioned header (magic, width, count, payload length, layout), compressor IDs, section framing and scales. The model definition, decoder, training code and optimizer state are excluded. The .la files require this version of the decoder and are intended for trusted local artifacts.

Every candidate is decoded and compared byte-for-byte to the INT8 payloads. Evaluate the winning archive again from disk. Thus identical BPB across the compression alternatives follows from exact reconstruction. Quantization itself can change BPB. Compare reconstructed INT8 against FP32 at all three steps, with per-book [BPB, accuracy] in archives.jsonl. The ladder describes three widths under fixed training steps, with no fitted scaling law.

## Local results

**Keep fixed depth as the baseline.** Settling at four loops beats random by 0.323 percentage points but trails fixed four by 0.472 points and costs more time. Six fixed steps gave the best mean accuracy here. Three seeds and small differences give little basis for claiming six steps is intrinsically better than eight.

| Policy | Mean loops | Accuracy % | BPB | ms / 768 | Speed vs 8 |
|---|---:|---:|---:|---:|---:|
| Fixed | 4 | 36.442 | 3.17652 | 84.49 | 2.089× |
| Random | 4 | 35.647 | 3.21093 | 91.00 | 1.898× |
| Settling | 4 | 35.970 | 3.20322 | 100.52 | 1.756× |
| Margin | 4 | 36.323 | 3.20946 | 92.51 | 1.908× |
| Hybrid | 4 | 36.323 | 3.20540 | 97.38 | 1.812× |
| Fixed | 6 | 36.675 | 3.17125 | 127.03 | 1.389× |
| Random | 6 | 36.510 | 3.17547 | 133.56 | 1.321× |
| Settling | 6 | 36.491 | 3.17480 | 131.74 | 1.311× |
| Margin | 6 | 36.534 | 3.17618 | 140.55 | 1.256× |
| Hybrid | 6 | 36.540 | 3.17490 | 143.71 | 1.228× |
| Fixed | 8 | 36.583 | 3.17392 | 176.49 | 1.000× |

**Use deltas for related checkpoints with a direct fallback.** These are total bytes for three snapshots. The two BPB columns describe the final seed-11 checkpoint only. The independent control stores three different final models.

| Width | Parameters | Best direct bytes | Adaptive bytes | Saved | FP32 BPB | INT8 BPB |
|---|---:|---:|---:|---:|---:|---:|
| 24 | 17,944 | 43,858 | 32,262 | 26.44% | 3.39352 | 3.39340 |
| 48 | 44,848 | 107,885 | 79,140 | 26.64% | 3.14654 | 3.14601 |
| 72 | 80,968 | 194,200 | 150,763 | 22.37% | 3.09355 | 3.09447 |
| 48 independent | 44,848 | 120,709 | 120,709 | 0% | — | — |

## Replay

[Local halting rows](halting.jsonl) · [Local archive rows](archives.jsonl) · [CI workflow](../../.github/workflows/loop-archive.yml)

Run in this directory with Git and Python 3.12. The commands regenerate both JSONL files. CI uploads fresh measurements and the actual winning archives. It checks numerical sanity, causal masking, exact compute counts, compacted logits and byte reconstruction. Hardware-specific timing and floating-point training results are measured again without asserting a particular winner.

```sh
python -m pip install numpy==2.3.5 brotli==1.2.1
python -m pip install torch==2.8.0+cpu --index-url https://download.pytorch.org/whl/cpu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cache=$(mktemp -d)
python -m unittest -v
python model.py "$cache" "$cache/models"
python halt.py "$cache" "$cache/models" > halting.jsonl
python archive.py "$cache" "$cache/models" > archives.jsonl
python report.py
```
