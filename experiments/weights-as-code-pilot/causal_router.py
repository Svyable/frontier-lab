"""Causal bank routing: score first, observe outcome second."""
import argparse
from collections import deque
import json
import math
import random
import statistics
from context_ablation import V, LENGTH, SEEDS, corpus, compile_channels, fit, predict, digest
from hot_swap import adaptation_docs

WINDOWS = (4, 12)
BUDGET = 32

def stress_docs(seed, forbidden, mode, size=64):
    rng = random.Random(seed + (200000 if mode == "switch" else 300000))
    seen = set(forbidden)
    docs, labels = [], []
    while len(docs) < size:
        d = [rng.randrange(V), rng.randrange(V)]
        lab = []
        first = rng.randrange(2)
        for i in range(LENGTH-2):
            regime = (first if i < (LENGTH-2)//2 else 1-first) if mode == "switch" else 2
            u = rng.random()
            if regime == 2:
                y = rng.randrange(V)
            elif u < .60:
                y = (d[-2]*5+3+regime)%V
            elif u < .85:
                y = (d[-1]*3+1+regime)%V
            else:
                y = rng.randrange(V)
            d.append(y)
            lab.append(regime)
        key = tuple(d)
        if key not in seen:
            seen.add(key)
            docs.append(key)
            labels.append(lab)
    return docs, labels

def posterior(history, k):
    # Uniform prior and fixed likelihood window. No labels or current target.
    scores = [sum(row[i] for row in history) for i in range(k)]
    peak = max(scores)
    ex = [math.exp(x-peak) for x in scores]
    return [x/sum(ex) for x in ex]

def mix(probs, weights):
    return [sum(w*p[y] for w,p in zip(weights,probs)) for y in range(V)]

def trace(doc, banks, mode, window=12, labels=None):
    """Returns prediction rows before observing each next token.
    labels are accepted only for the explicit oracle comparator.
    """
    if mode != "oracle" and labels is not None:
        raise ValueError("labels forbidden for non-oracle route")
    k = 3 if mode == "rolling3" else 2
    history = deque(maxlen=window if mode.startswith("rolling") else LENGTH)
    rows = []
    for i,(a,b,y) in enumerate(zip(doc,doc[1:],doc[2:])):
        probs = banks(a,b)
        if mode == "oracle":
            w = [float(j==labels[i]) for j in range(3)]
        elif mode in ("old","new","uniform"):
            w = [float(j=={"old":0,"new":1,"uniform":2}[mode]) for j in range(3)]
        elif mode == "equal":
            w = [.5,.5,0.]
        else:
            w = posterior(history,k)
            w += [0.]*(3-k)
        p = mix(probs,w)
        rows.append((p,w))
        # Only after scoring may this target affect the next prediction.
        history.append(tuple(math.log(max(p_i[y],1e-300)) for p_i in probs[:k]))
    return rows

def evaluate_route(docs, labels, banks, mode, window=12):
    total = correct = route_correct = 0
    loss = 0.
    phases = {"early":[0.,0,0],"late":[0.,0,0]}
    for doc, lab in zip(docs,labels):
        rows = trace(doc,banks,mode,window,lab if mode=="oracle" else None)
        for i,((p,w),y,regime) in enumerate(zip(rows,doc[2:],lab)):
            nll = -math.log(max(p[y],1e-300))
            hit = int(max(range(V),key=p.__getitem__)==y)
            loss += nll
            correct += hit
            route_correct += int(max(range(3),key=w.__getitem__)==regime)
            total += 1
            group = phases["early" if i<4 else "late"]
            group[0] += nll
            group[1] += hit
            group[2] += 1
    return {"nll":loss/total,"perplexity":math.exp(loss/total),
            "accuracy":correct/total,"route_accuracy":route_correct/total,
            "events":total,"early_nll":phases["early"][0]/phases["early"][2],
            "late_nll":phases["late"][0]/phases["late"][2]}

def experiment(seed):
    comp,train,dev,test,shift=corpus(seed)
    seen=set().union(*map(set,(comp,train,dev,test,shift)))
    adapt=adaptation_docs(seed,seen,BUDGET)
    seen.update(adapt)
    mixed,mixed_labels=stress_docs(seed,seen,"switch")
    seen.update(mixed)
    unknown,unknown_labels=stress_docs(seed,seen,"unknown")
    old,new=compile_channels(comp),compile_channels(adapt)
    model=fit(train,old,seed,3)
    hashes=[digest(model),digest(old),digest(new)]
    def banks(a,b):
        return [predict(*model,old,a,b),predict(*model,new,a,b),[1/V]*V]
    datasets={"old":(test,[[0]*(LENGTH-2) for _ in test]),
              "shift":(shift,[[1]*(LENGTH-2) for _ in shift]),
              "switch":(mixed,mixed_labels),"unknown":(unknown,unknown_labels)}
    modes=[(m,12) for m in ("old","new","uniform","equal","oracle","cumulative")]
    modes += [(m,w) for m in ("rolling","rolling3") for w in WINDOWS]
    out={}
    for mode,w in modes:
        name=f"{mode}_{w}" if mode.startswith("rolling") else mode
        out[name]={key:evaluate_route(docs,labels,banks,mode,w)
                   for key,(docs,labels) in datasets.items()}
    assert hashes==[digest(model),digest(old),digest(new)]
    return {"seed":seed,"hashes":hashes,
            "split_hashes":[digest(x) for x in (comp,train,dev,test,shift,adapt,mixed,unknown)],
            "arms":out}

def summarize(runs):
    return {arm:{split:{metric:statistics.mean(r["arms"][arm][split][metric] for r in runs)
                        for metric in ("perplexity","accuracy","route_accuracy","early_nll","late_nll")}
                 for split in runs[0]["arms"][arm]}
            for arm in runs[0]["arms"]}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,action="append")
    args=p.parse_args()
    runs=[experiment(s) for s in (args.seed or SEEDS)]
    print(json.dumps({"scope":"synthetic online next-symbol routing, teacher-forced observed history",
                      "runs":runs,"mean":summarize(runs)},indent=2))

if __name__=="__main__":
    main()
