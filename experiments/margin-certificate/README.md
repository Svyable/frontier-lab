# When can a recursive classifier stop without changing its winner?

**Two different reference models matter.** The original transformer can resume an exact FP32 state at loop four and finish loops five through eight once. This removes duplicate work from the [old checked codec](../state-codec/) and sacrifices its lossy storage savings. We found no sound contraction guarantee for skipping loops of this original model.

A second, explicitly modified readout enforces a decreasing score-change budget. It permits a proof of top-1 preservation and skips the suffix for 9,956 of 18,432 cases. The full modified model itself disagrees with the original on 45 cases. Use exact resume when compatibility with the old model is required.

## Certificate

Let a be the integer score vector at depth four. For depth six clip each proposed coordinate to the interval around its old value of radius 2k. For depth eight repeat with radius k. The transformer hidden recurrence and trained weights stay unchanged. Only the output scores are constrained. The bound on permissible changes halves, regardless of the raw proposals. This does not imply that the transformer state map is a contraction.

- At four, stop if the largest score exceeds the runner-up by strictly more than 6k.
- At six, stop if the corresponding gap is strictly greater than 2k.
- Otherwise continue the current FP32 state to eight and use the full bounded readout's argmax, including its normal tie rule. There is no second forward pass. The interface returns only a label. Full logits and probabilities are not certified.

Each coordinate can move by at most 3k after loop four, and a pairwise gap can shrink by twice that. Conversely, a competitor and the incumbent can move in opposite directions at both limits. Equality permits a tie. [Margin.lean](Margin.lean) proves both directions for arbitrary class types. The results include

- `contraction` for an external two-move bound with a factor of one half and optional measurement error. For initial score error e and first radius r, a gap above 2e + 3r suffices. The future bounds are hypotheses here.
- `dispatch` for the clipped recurrence, including exact fallback. `clipped` establishes its step bounds for arbitrary proposals. `runnerUp` bridges the two-largest-score test to all competitors.
- `sharp` for necessary and sufficient strict separation against all allowed proposals. `boundary` gives the tie example. `unboundedSuffix` constructs a reversing continuation even with a constant prefix and an arbitrarily large starting gap.

Lean 4.19.0 checks the integer reasoning. Python rejects nonfinite proposals, clamps raw logits to ±32768, multiplies by 4096, rounds to nearest integer and uses int64 for all subsequent margin decisions. The largest tested k is 2048, well inside the integer range. Compact and dense execution must give identical prefix scores for a surviving row to apply the theorem directly. Lean does not verify PyTorch arithmetic, model weights, compaction kernels or the Python implementation. The replay checks final label equality row by row against dense evaluation for each cap. Use exact dense evaluation on a backend without the required prefix consistency.

## Why extrapolation failed

For the original head, the tempting rule sets d to the largest absolute logit change from loop two to loop four. Assuming subsequent changes are bounded by d/2 and d/4 gives a 1.5d gap test. On these checkpoints it accepted 5,549 rows and produced 13 incorrect exits relative to the original eighth loop. For seed 11, shuffled row 548, the guess was byte 32 and the reference was 101. Each seed has a witness in [measurements.jsonl](measurements.jsonl). No observed rate is used as a certified bound.

## Local benchmark

Same [three trained width-48 checkpoints and held-out byte queries](../loop-archive/) as the preceding experiments. Seed 11, 29 and 47 each score the same 6,144 queries from four books. These are repeated measurements on previously examined passages. We explored multiple caps on these data before choosing k = 1024 for timing. Treat the comparison as exploratory.

| Path | Mean loops | Accuracy | Changes vs original | ms / 384 |
|---|---:|---:|---:|---:|
| Old checked codec with replay | 14 | 36.583% | 0 | 205.11 |
| Original uninterrupted | 8 | 36.583% | 0 | 110.63 |
| Original exact pause and resume | 8 | 36.583% | 0 | 115.76 |
| Bounded full depth | 8 | 36.561% | 45 | 121.29 |
| Certified bounded exit | 6.547 | 36.561% | 45 | 103.53 |
| Random, same depth counts | 6.547 | 36.589% | 603 | 98.39 |
| Bounded fixed six | 6 | 36.637% | 743 | 85.83 |
| Fixed four, rounded | 4 | 36.442% | 1,942 | 58.91 |

Certified exits were 1.17× as fast as full bounded inference locally. The matched random control gets the depth counts for free, samples rows without seeing which ones passed, and disagreed with the full bounded classifier 563 times. It uses one seeded allocation per batch. Fixed six was faster and slightly more accurate on this task. The benefit of certification here is fidelity to the specified readout.

| k / 4096 | Stop at 4 | Stop at 6 | Fallback at 8 | Changes vs bounded | Changes vs original |
|---|---:|---:|---:|---:|---:|
| 0.125 | 7,531 | 6,000 | 4,901 | 0 | 211 |
| 0.25 | 3,432 | 6,524 | 8,476 | 0 | 45 |
| 0.5 | 555 | 5,274 | 12,603 | 0 | 5 |

CPU, one PyTorch thread, batches of 96. One warm-up and seven shuffled repetitions per seed on the first 384 rows. Timings include inference, checks, compaction, fallback and top-1 selection. The dense reference used for auditing stays outside the timed path except in the explicit old replay control. Times are medians of seed medians. Speed ratios are medians of within-seed ratios. This is a top-1 byte benchmark on a shared host. No claim about autoregressive sampling, throughput at other scales or general language quality.

## Reproduce

Run from here using Lean 4.19.0, Python 3.12 and Git. [CI](../../.github/workflows/margin-certificate.yml) pins the Lean archive checksum, audits transitive axioms, checks tie and work-count tests, retrains on the pinned books, benchmarks and uploads measurements. The local JSONL is overwritten by replay.

```sh
python verify.py
python -m pip install numpy==2.3.5
python -m pip install torch==2.8.0+cpu --index-url https://download.pytorch.org/whl/cpu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest -v
cache=$(mktemp -d)
python ../loop-archive/model.py "$cache" "$cache/models" 48
python bench.py "$cache" "$cache/models" > measurements.jsonl
python report.py
```
