# Tiny Transformer and compression: measured results

Source: [CI run 46818562473](https://github.com/Svyable/frontier-lab/actions/runs/46818562473), job 143246239774, PR head `cc3464321f4e6221d983333a9a5bfd878d371092`, merged in #32. Both workflows passed. CPU 2.8.0+cpu, pinned source commit `ab57a7fa31780caf1654c7bca718bd728039005c`. Three fixed seeds, arithmetic mean of per-seed metrics; no independent reproduction.

| Arm | Parameters | Bank bytes | Gradient targets | Dev PPL | Test PPL | Test BPC | Test accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| neural_train | 13467 | 0 | 81920 | 16.4301 | 16.8260 | 4.0726 | 22.32% |
| neural_all | 13467 | 0 | 81920 | 16.2649 | 16.6539 | 4.0578 | 22.21% |
| hybrid_fixed | 13467 | 27848 | 81920 | 13.8890 | 14.2460 | 3.8325 | 25.92% |
| hybrid_int8 | 13467 | 6970 | 81920 | 13.8909 | 14.2503 | 3.8329 | 25.89% |
| shuffled_fixed | 13467 | 27848 | 81920 | 19.8947 | 20.3973 | 4.3501 | 20.38% |
| hybrid_adaptive | 13533 | 27848 | 81920 | 13.6039 | 13.9546 | 3.8026 | 26.16% |
| shuffled_adaptive | 13533 | 27848 | 81920 | 16.3728 | 16.7985 | 4.0703 | 22.22% |

## Inference-only bank substitution

| Checkpoint | Bank | Bytes | Dev PPL | Test PPL | Test accuracy | Mean test eval seconds |
|---|---|---:|---:|---:|---:|---:|
| hybrid_fixed | fp32 | 27848 | 13.8890 | 14.2460 | 25.92% | 0.019534 |
| hybrid_fixed | int8 | 6970 | 13.8933 | 14.2518 | 25.91% | 0.019356 |
| hybrid_fixed | sparse8 | 2368 | 22.4037 | 23.1269 | 25.61% | 0.020685 |
| hybrid_fixed | sparse16 | 4256 | 16.3619 | 16.3762 | 25.48% | 0.020959 |
| hybrid_fixed | no_bank | 0 | 188.6770 | 179.2763 | 0.55% | 0.015349 |
| hybrid_adaptive | fp32 | 27848 | 13.6039 | 13.9546 | 26.16% | 0.019376 |
| hybrid_adaptive | int8 | 6970 | 13.6073 | 13.9590 | 26.10% | 0.019655 |
| hybrid_adaptive | sparse8 | 2368 | 19.7019 | 20.3400 | 25.78% | 0.020608 |
| hybrid_adaptive | sparse16 | 4256 | 15.3735 | 15.4688 | 25.72% | 0.021084 |
| hybrid_adaptive | no_bank | 0 | 113.2800 | 109.0974 | 0.63% | 0.015211 |

Adaptive fusion improves test PPL by 16.21% relative to all-data neural, with 66 additional trainable parameters and extra bank storage. The exactly parameter-matched fixed hybrid also improves test PPL by 14.46%. Dense INT8 preserves nearly all quality after substitution with ~75% smaller bank payload; sparse top-k raises PPL substantially despite relatively stable accuracy. Disconnecting knowledge catastrophically degrades both trained hybrids, indicating dependence rather than a safe fallback. Descriptive evaluation times are higher with bank fusion; no speedup claim. Eleven related repository documents, normalized characters, tiny model, fixed training budget; no independent representative corpus or total compute/storage parity. Next: lossless mmap INT8 parity and bank-dropout robustness.
