# Frontier Lab Research Atlas

Inspired by [GEMS Concept Atlas](https://github.com/Svyable/GEMS-CONTEST/pull/57). This is a curated, expandable research graph, not an embedding-derived clustering result. Initial clusters are editorial; tags overlap across clusters.

## Contribution contract

Each new source needs a stable ID, canonical URL, source type, primary cluster, explicit mechanism tags, concise summary, evidence status and a falsifiable next test. Prefer pinned commits/versions when actually inspected; an upstream README is not a license or reproducibility audit. Do not label a repository open source unless its license has been checked. Do not present open PR results as merged or reproduce upstream numbers as lab measurements.

Edges require both endpoints, a relation type and a rationale. Distinguish shared mechanism, implementation relation, contrast, prior art, inspiration, and hypothesis. No implicit dependency claim. Jaccard overlap uses human-tagged sets only.

For future quantitative clustering: collect source-pinned README/paper/manifest evidence, normalize mechanism and stack vocabularies, then compare tag-Jaccard against text embeddings and independently reviewed neighbor pairs. Report stability under perturbation and retain disagreements. Never conflate language/runtime overlap with algorithmic equivalence. Log unknowns.

## Initial synthesis

Weights-as-Code compiles frozen corpus statistics; Plato's Key maps existing hidden-state keys; Git Re-Basin aligns parameter permutations; recursive networks trade stored weights for compute. These are distinct operations. The proposed Platonic Quotient Compression experiment asks whether a common latent basis plus explicit transforms and residual coding beats simple baselines when counting every artifact byte. Test on held-out subjects, compare identity/random/shuffled maps, quantized direct storage and matched-data table/neural models, and measure functional transfer, reconstruction and total bytes.

## Local use

Run `python3 -m http.server 8000 --directory docs` then open http://localhost:8000/. No CDN or external JS. The public site requires GitHub Pages source set to GitHub Actions. Source updates must pass atlas validation before deploy. No training, upstream copying, HF publishing or spending is authorized by this graph.

## Convergence (v2)

The [Convergence page](convergence.html) computes Jaccard set overlap on four separate axes: curated mechanism tags, README technology mentions, selective manifest mentions, and their union. Source records preserve Git blob SHA, path and browsing URL; blob hashes identify content, while branch URLs may move. No source text is redistributed. Technology mentions were extracted from retrieved files by bounded keyword matching and selective manual disambiguation (for example a package namespace containing `lean` was excluded); they are not parsed dependency declarations or version compatibility evidence. Empty observed sets return unknown, not zero. The current manifest sample is incomplete; an unavailable file is not proof of its absence. Source data is a dated snapshot, not a live scan.

At a chosen threshold, connected components are computed by graph traversal. This is single-linkage clustering: chaining can group pairs whose direct overlap is below threshold. One-hop neighborhoods overlap. The ranking only measures overlap and offers research questions, not validated integration opportunities. The matrix, neighborhood computation and source joins are covered by Node tests. Future work: package-aware extraction with version constraints, license provenance, independently reviewed mechanism annotations, and text-embedding comparison against held-out relevance judgments.

## Opportunity engine (v3)

[Research opportunities](opportunities.html) are explicitly curated test proposals attached to multiple graph nodes. Five editorial 0–5 scores are normalized by adjustable criterion weights (default: mechanism 30, evidence 20, testability 25, feasibility 15, reusable value 10). Missing source evidence or compute constraints remain separate hard readiness gates; numeric scores never override them. Sensitivity ranges vary each default weight independently to zero and double, without claiming a statistical confidence interval. The first executed artifact is a synthetic signed-permutation codec experiment under `experiments/atlas-quotient/`; CI reproduces its exact recorded output. It is not a model benchmark. The subsequent gate is stronger compression controls and real representations, subject to source and resource review.

## Dense alignment diagnostic (stage 2)

The [second codec experiment](https://github.com/Svyable/frontier-lab/tree/main/experiments/atlas-orthogonal) tests dense orthogonal maps against actual serialized raw, block-bitpacked and static Huffman baselines, with identity, shuffled and oracle map controls. All 210 archives decode exactly. Five seeds per regime, disjoint alignment and map-only evaluation rows. At ±24 noise and on independent rows the fitted shared codec fails to beat the best direct baseline in any seed. The opportunity returns to `needs-source` until real checkpoint access and an independent held-out task protocol are established. No model-level speed, compression or accuracy claim.

## Adaptive lossless archive (stage 3)

The [adaptive codec experiment](https://github.com/Svyable/frontier-lab/tree/main/experiments/atlas-adaptive) adds actual Node DEFLATE and Brotli controls, mixed-relatedness fixtures, and per-view encoding choices with full headers, transform and residual accounting. CI executes 40 fixtures with 14 archive candidates each; selection uses actual bytes, not a prediction of unseen compression. The [completed CI run](https://github.com/Svyable/frontier-lab/actions/runs/46819660991) verified 560 exact candidate roundtrips; [observed summary](https://github.com/Svyable/frontier-lab/blob/main/experiments/atlas-adaptive/observed-summary.json) preserves provenance. Strict improvement in 30/40 fixtures; adaptive selection falls back to direct storage in high-noise and independent regimes. No real-model performance claim. The next gate remains pinned real checkpoint features and held-out functional tasks.

The [real-checkpoint preflight](https://github.com/Svyable/frontier-lab/blob/main/experiments/atlas-adaptive/REAL-CHECKPOINT-PREFLIGHT.md) defines source, data, alignment, storage and functional gates before any pretrained-model evaluation. GPT-2 and GPT-Neo are candidates only; checkpoint revision pins and execution remain outstanding.

## Pretrain Index

The [explorer](pretrain.html) uses selected CC0 front matter from
[Sudhendra/pretrain-index](https://github.com/Sudhendra/pretrain-index/tree/eba0034d774ee3c9dbd188e24c0a42f762975a8e).
Every entry links to its original Markdown at the recorded commit. The snapshot excludes
article bodies, reported measurements and executable upstream code. No external API is required.

Search by alias or symptom (try `loss spike`), then narrow by scale or modality.
Evidence filters apply to techniques only. T1 through T5 reflect upstream judgments.
Check the original cited ablation, assumptions, conflicts and scale before using a technique.
Record the pinned URL, control, metric and failure criterion in the idea or experiment.
Atlas links via the optional `pretrain` field are editorial comparisons. For example,
canonical BPE masking and undertrained-token suppression use different rejection rules.
The links imply neither adoption nor replication.

To refresh, use Python 3 and PyYAML (tested with 6.0.3) in a development environment.
From the repository root, run the following with the reviewed revision checked out.

```sh
git clone https://github.com/Sudhendra/pretrain-index.git ../pretrain-index
git -C ../pretrain-index checkout --detach eba0034d774ee3c9dbd188e24c0a42f762975a8e
python3 tools/pretrain.py ../pretrain-index
node --test docs/pretrain.test.js
```

For a new revision, review the license and metadata diff, repair changed IDs,
and update both pins here and the expected counts in the test after review.
