# Compressing a suspended recursive transformer

This combines the [settling and checkpoint experiments](../loop-archive/) at a real inference boundary. After loop four a request can stop or enter a queue. Resuming uses only the stored tensors and model. All subsequent loops consume the reconstructed state. This is one pause per request, with no persistent FP32 shadow copy.

## Decision rule and guarantees

- **Depth.** Run four steps on all 96 queries. The exit policy keeps the half with the largest predicted remaining movement at the query position, using the [original finite-horizon score](../loop-archive/halt.py). These run four more steps. A random half and all-continuing policy provide controls.
- **Precision.** For active rows compute r = ‖h₄ − h₃‖₂ / (‖h₃ − h₂‖₂ + 10⁻⁹) over all 24 × 48 entries. Log r approximates a one-step Lyapunov rate along the observed trajectory. It is a heuristic for sensitivity to rounding. The actual perturbation can follow different directions.
- **Measured budget.** Try symmetric row-wise INT8 with a float32 scale. Compute the relative L2 reconstruction error e against the actual input to the codec. If e exceeds 1%, copy that whole row in FP32. Otherwise keep INT8 when r < 1 and e × r⁴ ≤ 0.25%. For the remaining rows try FP16, measure again and retain the original FP32 row if needed. Every FP32 exception is checked bitwise during evaluation. There are no earlier quantized steps. A zero-budget test exercises full fallback.
- **Limits.** The 1% guarantee applies at the pause. The projection is not a guarantee on logits or predictions. An optional checked variant runs a complete uncompressed eight-loop reference as well, replacing any row with a top-1 disagreement or more than 0.25% relative L2 logit error. It guarantees the same top-1 predictions and bounds logit error on these finite inputs. The check costs another eight loops on every query.
- **Storage.** One byte per row identifies stop, FP32, FP16 or INT8. Stopped rows need only the 48-component FP32 readout input. Continuing rows store 24 original byte IDs to regenerate injection, plus their state and any scale. Rows within each format retain batch order. Bytes count the actual underlying tensor storage of all seven packet fields, excluding allocator overhead, Python objects and the common model. Working memory is measured separately.

## Controls and protocol

Use the three final width-48 models and [pinned books](../byte-router/books.tsv) from the previous experiment. Train on the first 80,000 body bytes each of Carroll, Austen and Doyle. Evaluate 1,536 disjoint 25-byte records per book, including Dickens, in [96000,134400). Input is 24 bytes and the target is the next byte. These are held out from training but previously examined in the loop study. Development included examining state statistics on the first 384 shuffled queries. This is an exploratory comparison.

The fixed six- and eight-loop controls execute without suspension. The packet variants use identical pause/resume code. Exact uses FP32, half uses FP16 and byte tries INT8, each subject to the same local limit. Shuffle permutes the INT8 and FP16 decisions within eligible rows and keeps exact exceptions fixed. It uses exactly the same packet bytes per batch as settling. The random exit control uses a seeded random half per batch. Active row counts are checked by hooks. All exit methods average six transformer steps except checked replay, which averages fourteen.

One CPU thread, batch 96, Python 3.12.16, PyTorch 2.8.0+cpu, NumPy 2.3.5. Each of three training seeds scores 6,144 queries. Timing uses the same first 384 shuffled queries, one warm-up and seven shuffled-order repetitions per seed. It includes encoding, allocation, measuring the local error, compaction, reconstruction, embedding regeneration and the final head. It excludes disk I/O, target scoring and offline error auditing. The checked method includes the reference pass. No GPU, disk spill or network transfer was timed.

Peak process RSS uses a separate single-thread Linux fork per mode with seed 11. Streaming handles eight batches one at a time. The queue holds all 64 packets before resuming them. Report the child high-water mark including the inherited runtime, model, inputs, allocator and scratch space. RSS is a single noisy measurement per configuration, distinct from packet storage.

## Local measurements

**Use a measured INT8 guard for queued states unless a stricter requirement justifies additional work.** At matched exits it gave smaller packets and the same accuracy as the settling precision rule. The latter reduced mean active-row logit perturbation from 0.0371% to 0.0338%, but shuffling its choices achieved the same rounded error. The data give little evidence that contraction selects better precisions. For simple streaming, fixed six was faster and more accurate.

| Policy | Mean steps | Accuracy % | BPB | ms / 384 | Speed vs 8 | Bytes / 96 |
|---|---:|---:|---:|---:|---:|---:|
| Fixed eight | 8 | 36.583 | 3.17392 | 80.14 | 1.00× | — |
| Fixed six | 6 | 36.675 | 3.17125 | 64.19 | 1.32× | — |
| All continue, exact | 8 | 36.583 | 3.17392 | 85.48 | 0.94× | 444,768 |
| All continue, settling | 8 | 36.589 | 3.17393 | 89.12 | 0.90× | 147,467 |
| Random exits, exact | 6 | 36.572 | 3.17629 | 65.95 | 1.26× | 231,648 |
| Random exits, settling | 6 | 36.572 | 3.17630 | 66.44 | 1.21× | 82,659 |
| Settling exits, exact | 6 | 36.491 | 3.17480 | 67.60 | 1.24× | 231,648 |
| Settling exits, FP16 | 6 | 36.491 | 3.17480 | 64.18 | 1.24× | 121,056 |
| Settling exits, INT8 guard | 6 | 36.496 | 3.17481 | 65.35 | 1.22× | 80,389 |
| Settling exits, shuffled precision | 6 | 36.496 | 3.17480 | 66.20 | 1.21× | 85,023 |
| Settling exits and precision | 6 | 36.496 | 3.17481 | 72.92 | 1.10× | 85,023 |
| Same plus output check | 14 | 36.583 | 3.17393 | 148.39 | 0.54× | 85,023 |

Mean accuracy and bits per byte (BPB) across seeds 11, 29 and 47. Times are medians of seed medians. Speed is the median of within-seed ratios, so aggregate times need not divide to the reported factor. Packet sizes are rounded means. All timings include the cost of the indicated policy. One random routing draw per seed and batch. Small score differences on the same texts should not be generalized.

### Where the savings and errors come from

- The combined method reduces the all-active FP32 packet by 80.9%. **Compression alone saves 63.3%** relative to the exact same exits. Among 9,216 continuing rows, 7,638 used INT8, 775 used FP16 and 803 used full FP32. The worst measured local error was 0.99993%.
- Compression changed 12 of 18,432 top-1 predictions versus the exact same route. Against uninterrupted eight steps the combined policy changed 4.66% of predictions. Accuracy decreased 0.087 percentage points against eight steps. These measure different effects.
- With matched exits, the worst relative logit error from compression reached 0.619%. Even a small local error can exceed the 0.25% projection. Checked replay replaced 9,242 outputs and left zero top-1 disagreements with fixed eight. The maximum remaining relative logit error was 0.240%. Checked replay always pays for the reference, including rows that pass.
- At 64 queued batches, matched-exit peak RSS fell from 188,444 to 178,332 KiB (5.4%). Streaming peak RSS rose from 172,828 to 174,748 KiB (1.1%). At eight steps with no exits, queued peak RSS fell from 218,140 to 180,252 KiB. The speed gain over fixed eight comes from shorter execution. Packing costs time.

## Reproduce

[Raw measurements](measurements.jsonl) · [Workflow](../../.github/workflows/state-codec.yml)

From this directory on Linux with Git and Python 3.12, run the following. Redirecting to measurements.jsonl replaces the local snapshot. CI rebuilds the same three model configurations from the pinned texts, checks invariants and uploads fresh rows and a summary. It does not require hardware timings to agree.

```sh
python -m pip install numpy==2.3.5
python -m pip install torch==2.8.0+cpu --index-url https://download.pytorch.org/whl/cpu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cache=$(mktemp -d)
python -m unittest -v
python ../loop-archive/model.py "$cache" "$cache/models" 48
python bench.py "$cache" "$cache/models" > measurements.jsonl
python report.py
```
