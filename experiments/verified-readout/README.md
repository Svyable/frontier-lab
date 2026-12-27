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
