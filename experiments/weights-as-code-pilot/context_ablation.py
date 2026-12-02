"""Ablate frozen context channels on a bounded synthetic next-token task."""
import argparse
from collections import Counter
import hashlib
import json
import math
import random
import statistics
import time

V = 16
SEEDS = (11, 29, 47)
LENGTH = 24
SIZES = (256, 128, 64, 64, 64)

def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()

def corpus(seed):
    rng = random.Random(seed)
    seen, splits = set(), []
    for split, size in enumerate(SIZES):
        docs = []
        shift = int(split == 4)
        while len(docs) < size:
            doc = [rng.randrange(V), rng.randrange(V)]
            for _ in range(LENGTH - 2):
                u = rng.random()
                if u < .60:
                    token = (doc[-2] * 5 + 3 + shift) % V
                elif u < .85:
                    token = (doc[-1] * 3 + 1 + shift) % V
                else:
                    token = rng.randrange(V)
                doc.append(token)
            key = tuple(doc)
            if key not in seen:
                seen.add(key)
                docs.append(key)
        splits.append(docs)
    return splits

def events(docs):
    return [(a, b, y) for d in docs for a, b, y in zip(d, d[1:], d[2:])]

def compile_channels(docs):
    counts = [[Counter() for _ in range(V)] for _ in range(2)]
    for a, b, y in events(docs):
        counts[0][b][y] += 1
        counts[1][a][y] += 1
    # Centered log probabilities; zero features in the disabled control.
    channels = []
    for channel in counts:
        rows = []
        for row in channel:
            logs = [math.log((row[y]+1)/(sum(row.values())+V)) for y in range(V)]
            mean = sum(logs)/V
            rows.append(tuple(x-mean for x in logs))
        channels.append(tuple(rows))
    return tuple(channels)

ZERO = tuple(tuple((0.,)*V for _ in range(V)) for _ in range(2))

def shuffle_channels(channels, seed):
    rng = random.Random(seed)
    # Bijective fixed row permutations preserve storage and all row values.
    out = []
    for rows in channels:
        order = list(range(V))
        rng.shuffle(order)
        # Rotate any accidental fixed points out via a nonzero cyclic shift
        # if the sampled permutation is not a derangement.
        if any(i == k for i,k in enumerate(order)):
            offset = rng.randrange(1,V)
            order = [(i+offset)%V for i in range(V)]
        out.append(tuple(rows[i] for i in order))
    return tuple(out)

def softmax(logits):
    maximum = max(logits)
    exps = [math.exp(x-maximum) for x in logits]
    total = sum(exps)
    return [x/total for x in exps]

def predict(weights, gates, skip_weights, table, a, b):
    rows = table[0][b], table[1][a]
    return softmax([weights[b][j]+(skip_weights[a][j] if skip_weights is not None else 0.)+gates[0]*rows[0][j]+gates[1]*rows[1][j]
                    for j in range(V)])

def fit(docs, table, seed, epochs, matched=False):
    weights = [[0.]*V for _ in range(V)]
    gates = [0.,0.]
    skip_weights = [[0.]*V for _ in range(V)] if matched else None
    rng = random.Random(seed)
    data = events(docs)
    for _ in range(epochs):
        rng.shuffle(data)
        for a,b,y in data:
            probs = predict(weights,gates,skip_weights,table,a,b)
            errors = [p-(j==y) for j,p in enumerate(probs)]
            for j,e in enumerate(errors):
                weights[b][j] -= .05*e
                if skip_weights is not None:
                    skip_weights[a][j] -= .05*e
            for k,row in enumerate((table[0][b],table[1][a])):
                grad = sum(e*t for e,t in zip(errors,row))
                gates[k] = min(3.,max(0.,gates[k]-.01*grad))
    return weights,gates,skip_weights

def evaluate(model, table, docs):
    data = events(docs)
    loss = 0.
    correct = 0
    for a,b,y in data:
        probs = predict(*model,table,a,b)
        loss -= math.log(max(probs[y],1e-300))
        correct += max(range(V),key=probs.__getitem__)==y
    return {"nll":loss/len(data),"perplexity":math.exp(loss/len(data)),
            "accuracy":correct/len(data),"events":len(data)}

def experiment(seed):
    compile_docs,train,dev,test,shifted = corpus(seed)
    start = time.perf_counter()
    table = compile_channels(compile_docs)
    compile_seconds = time.perf_counter()-start
    before = digest(table)
    shuffled = shuffle_channels(table,seed+1000)
    arms = {}
    for name, docs, features, epochs, compiled, fixed in (
        ("neural_train_only",train,ZERO,3,False,False),
        ("neural_same_data_same_steps",compile_docs+train,ZERO,1,False,False),
        ("neural_same_data_more_steps",compile_docs+train,ZERO,3,False,False),
        ("neural_context_train_only",train,ZERO,3,False,False),
        ("neural_context_same_data_same_steps",compile_docs+train,ZERO,1,False,False),
        ("last_token_only",train,(table[0],ZERO[1]),3,True,False),
        ("skip_token_only",train,(ZERO[0],table[1]),3,True,False),
        ("both_channels",train,table,3,True,False),
        ("shuffled_channels",train,shuffled,3,True,False),
        ("table_only_fixed",[],table,0,True,True),
    ):
        start = time.perf_counter()
        matched = name.startswith("neural_context_")
        model = ([[0.]*V for _ in range(V)],[1.,1.],None) if fixed else fit(docs,features,seed,epochs,matched)
        fit_seconds = time.perf_counter()-start
        arms[name] = {
            "stored_parameter_slots": V*V*(1+int(matched))+2,
            "effective_gradient_parameters": 0 if fixed else V*V*(1+int(matched))+sum(ch != z for ch,z in zip(features,ZERO)),
            "gradient_events":len(events(docs))*epochs,
            "compile_events":len(events(compile_docs)) if compiled else 0,
            "active_table_json_bytes":sum(len(json.dumps(ch).encode()) for ch,z in zip(features,ZERO) if ch!=z),
            "fit_seconds":fit_seconds,
            "gates":model[1],
            "dev":evaluate(model,features,dev),
            "test":evaluate(model,features,test),
            "shifted_test":evaluate(model,features,shifted),
        }
    assert digest(table)==before
    return {"seed":seed,"split_sha256":[digest(d) for d in (compile_docs,train,dev,test,shifted)],
            "table_sha256":before,"compile_seconds":compile_seconds,"arms":arms}

def summarize(runs):
    return {name:{split:{metric:statistics.mean(run["arms"][name][split][metric] for run in runs)
                         for metric in ("nll","perplexity","accuracy")}
                  for split in ("test","shifted_test")}
            for name in runs[0]["arms"]}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,action="append")
    args=p.parse_args()
    runs=[experiment(s) for s in (args.seed or SEEDS)]
    print(json.dumps({"scope":"synthetic second-order context; not a language-model benchmark",
                      "runs":runs,"mean":summarize(runs)},indent=2))

if __name__=="__main__":
    main()
