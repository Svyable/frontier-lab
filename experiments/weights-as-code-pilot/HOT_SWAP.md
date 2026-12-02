# Hot-swappable compiled knowledge

Status: implementation, unmeasured until CI. Inspired by [wtable-lm](https://github.com/Kim-Ai-gpu/wtable-lm) ([preprint](https://doi.org/10.20944/preprints202611.3172.v1)). Original synthetic code, not an upstream replication.

The previous context experiment found that correct tables beat shuffled tables, but the context-matched neural control achieved lower ID perplexity; both collapsed after a rule change. The next falsifiable hypothesis: a newly compiled table can repair a changed distribution without touching gradient-trained parameters, while separate retained snapshots can preserve the previous regime when the caller identifies the regime.

Use the exact prior generator and baseline settings. Three fixed seeds. A separate adaptation sample from the shifted distribution is disjoint from all original splits; 8/32/128 documents are nested prefixes. No test tokens are used for compiling, fitting or selecting arms. Compare no update, full replacement, fixed 50/50 logit-table blend, table-only replacement, one-pass gradient fine-tuning of the context-matched neural control and hybrid, and explicit regime routing (old table on old test, new table on shifted test). Regime labels are provided externally; routing is not automatic detection. The hybrid uses fewer trained parameters than the two-context neural control. Both see the same original unique data and number of gradient events, but compile and training compute are not matched. The adaptation controls see identical new documents; elapsed update times are descriptive Python timings, not optimized deployment comparisons. The two-bank route doubles table slots.

Measure old and shifted test NLL/PPL/accuracy, per-budget update seconds, gradient events, and model/table hashes. The hashes assert that replacement leaves the learned model unchanged. Measure negative transfer; report every arm even if the fine-tuning control wins. Table-only fixed is a non-neural control. No language-model, continual factual-editing or automatic routing claim. No network, external datasets, training spend or GPU.

```sh
cd experiments/weights-as-code-pilot
python -m unittest -v
python hot_swap.py > hot-swap-report.json
```

Follow-on: parameter-matched factorized neural control; licensed document-disjoint real-text study; automatic gate selection with only causal observations and held-out evaluation; native hidden-state edit benchmark independent of table effects.
