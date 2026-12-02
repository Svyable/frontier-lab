"""Measure training-free table replacement under a declared distribution shift."""
import argparse
import copy
import json
import random
import statistics
import time
from context_ablation import (V, LENGTH, SEEDS, ZERO, corpus, events, digest,
                              compile_channels, evaluate, fit, predict)

BUDGETS = (8, 32, 128)

def adaptation_docs(seed, forbidden, size=128):
    rng = random.Random(seed + 100000)
    seen = set(forbidden)
    docs = []
    while len(docs) < size:
        doc = [rng.randrange(V), rng.randrange(V)]
        for _ in range(LENGTH - 2):
            u = rng.random()
            if u < .60:
                y = (doc[-2] * 5 + 4) % V
            elif u < .85:
                y = (doc[-1] * 3 + 2) % V
            else:
                y = rng.randrange(V)
            doc.append(y)
        key = tuple(doc)
        if key not in seen:
            seen.add(key)
            docs.append(key)
    return docs

def blend(old, new, weight=.5):
    return tuple(tuple(tuple((1-weight)*a+weight*b for a,b in zip(x,y))
                       for x,y in zip(c,d)) for c,d in zip(old,new))

def fine_tune(model, table, docs, seed, epochs):
    weights,gates,skip = copy.deepcopy(model)
    data = events(docs)
    rng = random.Random(seed)
    for _ in range(epochs):
        rng.shuffle(data)
        for a,b,y in data:
            p = predict(weights,gates,skip,table,a,b)
            errors = [v-(j==y) for j,v in enumerate(p)]
            for j,e in enumerate(errors):
                weights[b][j] -= .05*e
                if skip is not None:
                    skip[a][j] -= .05*e
            for k,row in enumerate((table[0][b],table[1][a])):
                gates[k] = min(3.,max(0.,gates[k]-.01*sum(e*t for e,t in zip(errors,row))))
    return weights,gates,skip

def experiment(seed):
    comp,train,dev,test,shift = corpus(seed)
    adapt = adaptation_docs(seed, (d for split in (comp,train,dev,test,shift) for d in split))
    old = compile_channels(comp)
    # Compare against a neural model with the same receptive field and the
    # same original unique corpus and number of gradient events.
    hybrid = fit(train,old,seed,3)
    neural = fit(comp+train,ZERO,seed,1,matched=True)
    fixed = ([[0.]*V for _ in range(V)],[1.,1.],None)
    originals = {"hybrid_model":digest(hybrid),"neural_model":digest(neural),"old_table":digest(old)}
    def score(model,table,old_test=test,new_test=shift):
        return {"old":evaluate(model,table,old_test),"shifted":evaluate(model,table,new_test)}
    baseline = {"hybrid":score(hybrid,old),"neural":score(neural,ZERO),"table_only":score(fixed,old)}
    rows = {}
    for n in BUDGETS:
        docs = adapt[:n]
        t0 = time.perf_counter()
        new = compile_channels(docs)
        compile_seconds = time.perf_counter()-t0
        t0 = time.perf_counter()
        mixed = blend(old,new)
        blend_seconds = time.perf_counter()-t0
        t0 = time.perf_counter()
        neural_ft = fine_tune(neural,ZERO,docs,seed,1)
        neural_seconds = time.perf_counter()-t0
        t0 = time.perf_counter()
        hybrid_ft = fine_tune(hybrid,old,docs,seed,1)
        hybrid_seconds = time.perf_counter()-t0
        def arm(model,table,grad,seconds):
            return {**score(model,table),"gradient_events":grad,"update_seconds":seconds,
                    "model_sha256":digest(model),"table_sha256":digest(table)}
        rows[str(n)] = {
            "adapt_docs_sha256":digest(docs),"adapt_events":len(events(docs)),
            "table_swap":arm(hybrid,new,0,compile_seconds),
            "table_blend":arm(hybrid,mixed,0,compile_seconds+blend_seconds),
            "table_only_swap":arm(fixed,new,0,compile_seconds),
            "neural_finetune":arm(neural_ft,ZERO,len(events(docs)),neural_seconds),
            "hybrid_finetune":arm(hybrid_ft,old,len(events(docs)),hybrid_seconds),
            # Explicit caller-provided regime, NOT automatic detection.
            "declared_regime_route":{
                "old":evaluate(hybrid,old,test),"shifted":evaluate(hybrid,new,shift),
                "gradient_events":0,"update_seconds":compile_seconds,
                "model_sha256":digest(hybrid),"table_sha256":[digest(old),digest(new)],
            },
        }
    assert originals == {"hybrid_model":digest(hybrid),"neural_model":digest(neural),"old_table":digest(old)}
    return {"seed":seed,"split_sha256":[digest(d) for d in (comp,train,dev,test,shift,adapt)],
            "original_hashes":originals,"baseline":baseline,"budgets":rows}

def summarize(runs):
    def means(items):
        return {split:{m:statistics.mean(x[split][m] for x in items)
                       for m in ("nll","perplexity","accuracy")}
                for split in ("old","shifted")}
    return {"baseline":{a:means([r["baseline"][a] for r in runs]) for a in runs[0]["baseline"]},
            "budgets":{n:{a:means([r["budgets"][n][a] for r in runs])
                           for a in runs[0]["budgets"][n] if isinstance(runs[0]["budgets"][n][a],dict)}
                       for n in runs[0]["budgets"]}}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,action="append")
    args=p.parse_args()
    runs=[experiment(s) for s in (args.seed or SEEDS)]
    print(json.dumps({"scope":"synthetic known regime shift; not language-model editing",
                      "runs":runs,"mean":summarize(runs)},indent=2))

if __name__=="__main__":
    main()
