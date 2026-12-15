# ANNA transfer pilot — 2026-11-29

Status: executed synthetic CPU control, not upstream replication. Source: [Matteo Peluso's ANNA](https://github.com/the-puzzler/ANNA), [upstream grokking implementation](https://github.com/the-puzzler/ANNA/blob/master/grok/anna_grok.py). Original local implementation of its published equation; upstream MIT. Upstream reports mod-97 division with transformer and eight seeds; ours is mod-31 addition with a two-hidden-layer MLP and 200 updates. Do not compare absolute grokking steps.

Run: Python with torch 2.10.0+cpu, `python experiments/anna-transfer-pilot/pilot.py --out results.json`. Eight paired seeds 0–7, three arms, three tasks, 72 runs. Matched initialization/batch stream, AdamW 0.003/WD 0.03, 64 examples, k=16/4, lambda=0.3, warm-up 10–20% of steps. Random-neighbor arm controls for generic attraction. All three arms completed; duplicate-neighbor loss and finite gradient assertion passed. Equal updates, not equal compute. No external data. Raw output records each domain and seed; `results.csv` is rounded per-seed primary metric and training runtime.

| Task / metric | baseline | ANNA | random | ANNA minus baseline (seed bootstrap 95% interval) |
|---|---:|---:|---:|---:|
| mod-31 held-out accuracy | 0.00000 | 0.00754 | 0.00000 | +0.00754 [0.00364, 0.01169] |
| synthetic ink macro domain F1 | 0.06810 | 0.06958 | 0.06042 | +0.00148 [-0.00382, 0.00625] |
| synthetic fault macro domain F1 | 0.04000 | 0.04045 | 0.03556 | +0.00045 [-0.00365, 0.00373] |

Intervals: paired resampling of eight seed-level differences, 10,000 draws, NumPy RNG seed 42; exploratory, not confirmatory. Domain shifts deliberately reverse a label-correlated nuisance; these are artificial six-feature classification problems, not imaging models. Math chance is 1/31; no arm reaches chance held-out accuracy. ANNA train accuracy 0.07865 vs baseline 0.19792, held-out effective rank 2.9058 vs 9.443; this is not grokking. Ink/fault train accuracy ~97%, held-out F1 very low. ANNA training overhead ~2.7–3.0x on this CPU. No promotion. No real-data or compute-matched result.

Next: pin ANNA/UFO commits and environment; independently reproduce exact upstream mod-97 attention and MLP comparisons with original schedules, identical seeds, censoring of non-grokking runs, matched wall-clock analyses, and random-neighbor controls. Check effective rank, task loss and runtime. No paid training without authorized budget. Then only test transfer on frozen real-data folds with task-native metrics. Results from this pilot must not be represented as replication or a scientific imaging improvement.

AI-generated experiment code and analysis, executed on CPU. Raw local JSON SHA256: 5ececb2a61ceeea3f82383bd4a397e842d0c953ed24a92db8086295368eaf298.
