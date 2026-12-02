"""Nonlinear tiny context model with optional frozen-table gates (CPU stdlib)."""
import argparse
import copy
import json
import math
import random
import statistics
import time
from real_text import (V, SEEDS, PIN, ZERO, load_corpus, events, compile_tables,
                       shuffled, schedule, table_hash, softmax)

H = 8
BASE_PARAMS = 3 * V * H + V
GATE_PARAMS = 2 * (H + 1)
LR = .05

def init(seed, adaptive=False):
    rng = random.Random(seed)
    def matrix(n,m):
        return [[rng.uniform(-.15,.15) for _ in range(m)] for _ in range(n)]
    return {"prev":matrix(V,H),"skip":matrix(V,H),"out":matrix(V,H),
            "bias":[0.]*V,"gate":[[0.]*(H+1) for _ in range(2)] if adaptive else None}

def forward(model, table, a, b, scale):
    h = [math.tanh(x+y) for x,y in zip(model["prev"][b],model["skip"][a])]
    rows = table[0][b],table[1][a]
    # Centering is softmax-invariant, including when a gate changes.
    rows = tuple(tuple(t-mean for t in row) for row,mean in ((row,sum(row)/V) for row in rows))
    if model["gate"] is None:
        gates = [scale,scale]
    else:
        gates = [2/(1+math.exp(-max(-30,min(30,g[-1]+sum(x*y for x,y in zip(g,h))))))
                 for g in model["gate"]]
    logits = [bias+sum(x*y for x,y in zip(w,h))+gates[0]*t+gates[1]*s
              for bias,w,t,s in zip(model["bias"],model["out"],*rows)]
    return softmax(logits),h,gates,rows

def update(model,table,a,b,y,scale):
    p,h,gates,rows = forward(model,table,a,b,scale)
    errors = [v-(j==y) for j,v in enumerate(p)]
    # All derivatives evaluated at pre-update parameters.
    dh = [0.]*H
    for w,e in zip(model["out"],errors):
        for k in range(H):
            dh[k] += w[k]*e
    if model["gate"] is not None:
        for g,gate,row in zip(model["gate"],gates,rows):
            dg = sum(e*t for e,t in zip(errors,row))*gate*(1-gate/2)
            for k in range(H):
                dh[k] += g[k]*dg
                g[k] -= LR*dg*h[k]
            g[-1] -= LR*dg
    for j,e in enumerate(errors):
        model["bias"][j] -= LR*e
        for k in range(H):
            model["out"][j][k] -= LR*e*h[k]
    for k,z in enumerate(h):
        d = LR*dh[k]*(1-z*z)
        model["prev"][b][k] -= d
        model["skip"][a][k] -= d

def fit(samples,table,seed,scale,adaptive=False):
    model = init(seed,adaptive)
    for a,b,y in samples:
        update(model,table,a,b,y,scale)
    return model

def evaluate(model,table,scale,docs):
    data = events(docs)
    loss = 0.
    correct = 0
    gate_sums = [0.,0.]
    for a,b,y in data:
        p,_,gates,_ = forward(model,table,a,b,scale)
        loss -= math.log(max(p[y],1e-300))
        correct += max(range(V),key=p.__getitem__)==y
        for k,g in enumerate(gates):
            gate_sums[k] += g
    return {"bits_per_normalized_char":loss/len(data)/math.log(2),
            "perplexity":math.exp(loss/len(data)),"accuracy":correct/len(data),
            "events":len(data),"mean_gates":[g/len(data) for g in gate_sums]}

def parameter_count(model):
    return sum(len(row) for key in ("prev","skip","out","gate")
               for row in (model[key] or []))+len(model["bias"])

def experiment(docs,seed):
    comp,train,dev,test = (docs[k] for k in ("compile","train","dev","test"))
    t0 = time.perf_counter()
    tables = compile_tables(comp)
    compile_seconds = time.perf_counter()-t0
    before = table_hash(tables)
    steps = len(events(comp+train))
    train_samples = schedule(train,steps,seed)
    all_samples = schedule(comp+train,steps,seed)
    arms = {}
    for name,samples,table,scale,adaptive in (
        ("neural_train_only",train_samples,ZERO,0.,False),
        ("neural_all_data",all_samples,ZERO,0.,False),
        ("hybrid_fixed",train_samples,tables,1.,False),
        ("shuffled_fixed",train_samples,shuffled(tables,seed+1000),1.,False),
        ("hybrid_adaptive",train_samples,tables,1.,True),
        ("shuffled_adaptive",train_samples,shuffled(tables,seed+1000),1.,True),
    ):
        t0 = time.perf_counter()
        model = fit(samples,table,seed,scale,adaptive)
        fit_seconds = time.perf_counter()-t0
        arms[name] = {"trainable_parameters":parameter_count(model),
                      "gradient_events":len(samples),"adaptive":adaptive,
                      "compile_events":len(events(comp)) if scale else 0,
                      "table_json_bytes":len(json.dumps(table).encode()) if scale else 0,
                      "fit_seconds":fit_seconds,
                      "dev":evaluate(model,table,scale,dev),
                      "test":evaluate(model,table,scale,test)}
    assert before==table_hash(tables)
    return {"seed":seed,"compile_seconds":compile_seconds,"table_sha256":before,"arms":arms}

def summarize(runs):
    return {name:{split:{metric:statistics.mean(r["arms"][name][split][metric] for r in runs)
                        for metric in ("bits_per_normalized_char","perplexity","accuracy")}
                  for split in ("dev","test")}
            for name in runs[0]["arms"]}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,action="append")
    args=p.parse_args()
    docs,manifest=load_corpus()
    runs=[experiment(docs,s) for s in (args.seed or SEEDS)]
    print(json.dumps({"scope":"nonlinear normalized-character regression on reused pinned Markdown",
                      "source_commit":PIN,"manifest":manifest,"hidden_width":H,
                      "base_params":BASE_PARAMS,"gate_params":GATE_PARAMS,
                      "runs":runs,"mean":summarize(runs)},indent=2))

if __name__=="__main__":
    main()
