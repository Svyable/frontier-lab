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
