# Certifying the last query of the original transformer

**Result.** On the three width-48 models, the strict gate returned the seventh-loop label on 15,533 of 18,432 queries (84.27%) and ran the actual eighth step on 2,899. All labels matched dense eight-step inference. The certificate cost more time than the work saved on the local CPU. For speed, computing just the final query was a better control.

The [previous certificate](../margin-certificate/) constrained score changes by modifying the readout. Here the embeddings, shared block, hidden states and head are unchanged. There is no clipping of model outputs, fitted threshold or extrapolation of a past contraction rate. The auxiliary calculation constructs a ball around the final query. It evaluates part of the eighth step, including its input layer norm and the last query projection. It avoids running the complete eighth block on accepted rows. No claim about previous exits, KV caching, generation or score preservation.

**Scope of assurance.** The derivation below is for the real operators. [Lean](Original.lean) checks the integer error propagation, strict winner, contraction and fallback given local error obligations. [The numerical audit](bench.py) checks those obligations against an independent dense suffix on every benchmark row, outside timing. There is no universal floating-point proof of PyTorch, transcendentals, execution after batch compaction or the Python translation. The fast path assumes those numerical contracts. Use the dense model if a new backend or input regime cannot support them. Passing the benchmark does not establish them on unseen inputs.

## Local CPU results

Same [pinned corpus](../byte-router/books.tsv), [training code](../loop-archive/model.py) and [query construction](../loop-archive/halt.py) as the previous experiments. Each seed (11, 29, 47) evaluates the same 6,144 disjoint 25-byte records, 1,536 per novel, beginning at body byte 96,000. Carroll, Austen and Doyle contributed the first 80,000 bytes each to training. Dickens contributed none. Query records were previously examined, including 768 rows used to develop the envelope. This is an exploratory study. Counts across seeds are paired observations, not independent texts.

| Path | Accuracy | Changed labels vs 8 | Final blocks skipped | ms / 384 | Speed vs 8 |
|---|---:|---:|---:|---:|---:|
| Dense eight | 36.5831% | 0 | 0 | 100.70 | 1.000× |
| Always seven | 36.5940% | 361 | 18,432 | 86.79 | 1.119× |
| Prior checked codec plus replay | 36.5831% | 0 | 0 | 181.69 | 0.540× |
| Eighth step, last query only | 36.5831% | 0 | 0 | 91.99 | 1.056× |
| Strict contraction and margin | 36.5831% | 0 | 15,533 | 110.74 | 0.877× |
| Enclosed score center and margin | 36.5831% | 0 | 17,246 | 104.66 | 0.962× |
| Random at strict batch counts | 36.6102% | 290 | 15,533 | 101.16 | 0.998× |

- **Strict** requires a contraction certificate, a separated score interval and agreement with the true seventh-loop winner. It returns that existing label.
- **Proxy** uses the same score enclosure without requiring contraction or seventh-loop agreement. It returns the center winner only when the entire box has the same winner.
- **Fallback** gathers unresolved rows from the exact seventh state, runs the ordinary eighth block and original head, then scatters labels back. The reference is used only in the separate audit and the explicit 14-step replay control. Ties fail the strict margin test.
- **Random** gets the strict per-batch counts for free and runs the remaining full steps. The simpler query-only control uses all final keys and values but computes just the last query and feedforward row. This is algebraically sufficient by causality. Its floating-point label equality is measured separately.

The strict gate ran at 1.64× the speed of the old 14-step replay control, which is a weak baseline. Both certificates lost to ordinary dense eight locally. With one step left the maximum block-count speedup is 8/7 even with a free test. Skipping a block here means avoiding its full execution, not avoiding all work on its inputs.

Timings cover in-memory byte IDs to top-1, including hooks, certificate arithmetic, compaction and fallback. They exclude offline weight norms, training, I/O and post-run audits. PyTorch 2.8.0+cpu, one thread, Python 3.12, 96 rows per batch, first four batches timed in seven shuffled repetitions after one warm-up. Times are medians of seed medians, ratios are medians of within-seed ratios. [Raw samples](measurements.jsonl) include substantial host noise. Small accuracy differences give little evidence of a quality difference.

## Derivation

Write h and g for the sixth and seventh states, e for the fixed input injection and j for the final token. The problem is to bound **one observed-direction step at j**. This is not a Lipschitz constant on the entire state space. In fact 1,113 local cases had a nondecreasing query update, with a maximum ratio of 3.234. The certificate proved contraction in 16,369 cases before the margin and agreement tests.

### 1. Attention without forming the new key and value tables

In each head, let x be the normalized input at g + e. Compute the new scalar scores directly as

$$s_i = x_i^T W_K^T (W_Q x_j)/\sqrt{d_h}.$$

All positions are visible to the last query. Take old attention scores p from cached seventh-step projections. Set w = softmax(p) and center the change by u = s − p − E_w(s − p). Then softmax(s) is proportional to w exp(u) and its new denominator Z is at least one by Jensen. The choice of p is arbitrary in this identity.

Set P(u) = 1 + u + u²/2 and let b be the weighted mean of x with positive weights w P(u). Subtract b inside the true weighted mean. The P terms sum to zero exactly. Taylor's theorem therefore gives the following head error around the proxy W_V b.

$$
\left\|\frac{\sum_i w_i e^{u_i} W_V x_i}{Z}-W_V b\right\|_2
\le \|W_V\|_2\sum_i w_i\frac{|u_i|^3 e^{\max(u_i,0)}}{6}\|x_i-b\|_2.
$$

Take the Euclidean norm of the three head radii and multiply by the output projection norm. This is the analytic attention radius. Call the projected center a and the padded radius A. The auxiliary path uses a quadratic barycenter and the old softmax. It does not form the new softmax or full new K/V matrices. The integer spectral bounds in [norms.py](norms.py) scale dyadic weights to integer matrices M. The sixteenth power of the spectral norm is bounded by the maximum absolute row sum of (MMᵀ)⁸. The code uses integer matrix products, upward integer roots and an upward float conversion.

### 2. Normalization and feedforward

Let s(z) = sqrt(var(z) + ε), using population variance, and let D be the feature width. For input radius R set

$$
L(z,R)=\left[s(z)\max\left(\sqrt\varepsilon,s(z)-R/\sqrt D\right)\right]^{-1/2}.
$$

Centering is a projection. Augment each centered vector with the same coordinate sqrt(D ε). For augmented vectors v and w of lengths r and t, the squared distance of their unit directions is (‖v−w‖² − (r−t)²)/(rt). The reverse triangle inequality bounds the perturbed standard deviation from below. This proves the radius multiplier L before applying the learned diagonal gain.

Let z = g_j + e_j + a. Let p be the first feedforward preactivation at z, and t the cached preactivation at step seven. Approximate GELU(p) by its quadratic Taylor polynomial at t, then apply the original second linear layer. Call this center f. With standard normal density φ, GELU has third derivative (x³ − 4x)φ(x), bounded in magnitude by 2 by separately maximizing the two terms. Its first derivative has magnitude at most 1.13 (extrema at ±√2). The feedforward error is at most T + K A with

$$
T=\|W_2\|_2\,\| |p-t|^3\|_2/3,\qquad
K=1.13\|W_2\|_2\|W_1\|_2\|\gamma\|_\infty L(z,A).
$$

The final query center is c = (g_j + a + f)/2 and its real radius is (A + T + K A)/2, plus numerical allowances. Let R denote the resulting radius. The actual query displacement is at most ‖c − g_j‖ + R. Comparing this bound with ‖g_j − h_j‖ proves strict contraction when it passes. Small or zero denominators need no division.

### 3. Original head, integer proof and numerical checks

Evaluate the unchanged head at c + e_j. A uniform logit radius is R times L(c + e_j, R) times the largest Euclidean row norm of the head matrix multiplied by its normalization gains. The bias cancels in differences. A top-two gap strictly larger than twice the padded radius forces the winner. Equality may tie. The threshold is sharp given only a coordinate box.

In [envelope.py](envelope.py), one unit is S = 65,536 ticks. Scores are floored. Gains and radii round upwards. Invalid or out-of-range inputs to the tick calculation fail closed. Inputs to fixed-point products are guarded at 256 units, with the hidden radius computed in int64 before multiplication by the final gain. The three numerical interfaces use 66 ticks each (about 0.00101). This is an explicit numerical assumption, not an estimate of an unknown contraction rate.

In ticks let a, t, l, g denote the padded attention radius, Taylor remainder rounded up plus a tick, and the two upward gains. Lean uses precisely

$$
H=\left\lceil\frac{S(a+t)+la}{2S}\right\rceil+66,\qquad
B=\lceil gH/S\rceil+66.
$$

The audit constructs actual upward errors ea, ef and eh from the dense attention output, double feedforward evaluation at that output and dense final hidden state. It checks every premise of Original.Local, including ea ≤ a, S ef ≤ S t + l ea, 2 eh ≤ ea + ef + 132 and S times each absolute score-tick difference ≤ g eh + 66 S. It checks the displacement triangle separately. The local maximum discrepancies against double evaluations were 0.00000676 for attention, 0.00000175 for the hidden update and 0.00000527 for logits.

[Original.lean](Original.lean) proves hidden and score propagation, the contraction test, strict winner preservation, exact fallback, box sharpness and algebraic support lemmas for normalization and attention. The analytic inequalities above and the conversion from executed numerical kernels to local obligations are outside Lean. Strict tick ordering implies strict original score ordering by monotonicity of floor. No score rounding or surrogate is applied to the reference classifier.

## Reproduction

Run in this directory using Git, Lean 4.19.0 and Python 3.12. The commands replace the tracked local measurements. [CI](../../.github/workflows/original-certificate.yml) checks the proof and axioms, validates controls, retrains from pinned text, audits every row and uploads a fresh report.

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
