# Reference checker for bounded early exits

Run the workflow recipe in .github/workflows/verify-readout.yml, or from the pinned
MathEconLib checkout use lake env bash with this directory on LEAN_PATH. Compile
IntervalAward.lean from MathEconLibExamples/Choice as a local module followed by
Readout.lean. Run python3 test_adapter.py from this directory.

Call certified_label(scores, k, depth) in adapter.py on a single integer score row after
quantization and clipping. It returns a zero-based label or None to continue. The reference
checker launches Lean for each call. It is intended for auditing, not timing the model.

The uncertainty radius is 3k at depth four and k at depth six. stop_iff proves a necessary
and sufficient test over the full integer box. The lowest label index wins a tie.
If the final scores lie inside that box, the returned label is guaranteed. Only the clipped
readout supplies the assumed bounds. The result does not apply to arbitrary FP32 suffixes.
The tests enumerate completions of small rows including both directions of a boundary tie.

## Adaptive checkpoints

first_certified consumes an increasing stream of (depth, scores) pairs, stopping
without evaluating later layers. Readout.earliest characterizes the first passing
candidate. Readout.adaptive proves its prediction for any final vector contained
in all observed boxes, even for an adaptively chosen path. Readout.persist gives
the stronger persistence property for nested boxes. The model must justify its
residual bounds. The adapter cannot infer them from the observed scores alone.

## Cost-aware exit

cost_decision(scores,k,depth,exit_fee,advance,left,right) returns worst cost
and an immediate label or None. The two continuation inputs are remaining
worst costs after advancing, in the same nonnegative integer units as the fees.
Readout.quote solves arbitrary finite binary observation trees by backward
induction. A certified exit wins on equal cost. The objective minimizes worst
cost over policies using the specified candidate and full-box safety test at
each checkpoint. It assumes either continuation is possible and leaves have an
exact fallback. A model exploiting correlations or tighter bounds may do better.

## Expected computation cost

expected_decision extends cost_decision with two nonnegative integer masses.
It returns an exact Fraction and an optional immediate label. For a deeper tree,
Scenarios.expected minimizes the weighted sum of costs over certified adaptive
policies. Divide by the positive total leaf mass once at the root. Weights encode
joint scenario probabilities and need no branch independence. Even zero-mass
branches require valid actions. The guarantee depends on the supplied law.
Scenarios.le_worst compares the optimum with the original minimax bound.

## Robust stopping

robust_decision accepts costs followed by lo, hi, d for an uncertain left
probability k/d with lo ≤ k ≤ hi and d positive. It returns the optimal
worst expected cost, an optional immediate label and an attaining probability
for continuation. Robust.endpoint proves the maximizing endpoint on this grid.
Robust.solve uses exact integer numerators with positive denominators on arbitrary
binary trees. Each node may choose its own probability independently of the
other nodes (rectangular uncertainty). Shared unknown parameters across nodes
can give a different optimum. Scores must still satisfy their residual boxes.

## Correlated continuation costs

coupled_decision takes a nonempty list of pairs. Each pair represents two
already weighted cost contributions under the same latent scenario, in the
same integer units as the exit fee. It returns the largest actual sum, the
sum of separate maxima, the regret from acting on separate maxima and the
optimal immediate label (None to continue). The two values agree exactly
when a row attains both maxima. Ties favor a certified exit. This compares
one checkpoint with a fixed continuation policy. It does not optimize a
full partially observed policy over correlated future signals.
