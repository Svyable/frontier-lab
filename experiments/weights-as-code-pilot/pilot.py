"""Small CPU-only frozen-table/logit experiment; not a wtable-lm replication."""
import argparse
from collections import Counter
import hashlib
import json
import math
import random
import time

V = 16
SEEDS = (11, 29, 47)

def corpus(seed, sizes=(256, 128, 64, 64)):
    rng = random.Random(seed)
    seen = set()
    splits = []
    for n in sizes:
        docs = []
        while len(docs) < n:
            doc = [rng.randrange(V)]
            for _ in range(23):
                prev = doc[-1]
                doc.append((prev * 3 + 1) % V if rng.random() < .75 else rng.randrange(V))
            key = tuple(doc)
            if key not in seen:
                seen.add(key)
                docs.append(key)
        splits.append(docs)
    return splits

def pairs(docs):
    return [(a, b) for doc in docs for a, b in zip(doc, doc[1:])]

def compile_table(docs):
    counts = [Counter() for _ in range(V)]
    for a, b in pairs(docs):
        counts[a][b] += 1
    # Smoothed conditional log probabilities; immutable tuple of tuples.
    return tuple(tuple(math.log((row[b] + 1) / (sum(row.values()) + V))
                       for b in range(V)) for row in counts)

def digest(obj):
    return hashlib.sha256(json.dumps(obj, separators=(",", ":")).encode()).hexdigest()

def softmax(logits):
    m = max(logits)
    ex = [math.exp(x - m) for x in logits]
    total = sum(ex)
    return [x / total for x in ex]

def predict(weights, gate, table, a):
    return softmax([w + gate * t for w, t in zip(weights[a], table[a])])

def train(docs, table, seed, epochs=3):
    # Same 257 trainable scalars in every arm: a learned embedding-to-logit
    # matrix and a learned scalar gate. Zero table features in the control.
    weights = [[0.0] * V for _ in range(V)]
    gate = 0.0
    rng = random.Random(seed)
    samples = pairs(docs)
    for _ in range(epochs):
        rng.shuffle(samples)
        for a, b in samples:
            p = predict(weights, gate, table, a)
            errors = [p[j] - (j == b) for j in range(V)]
            grad_gate = sum(e * t for e, t in zip(errors, table[a]))
            for j, e in enumerate(errors):
                weights[a][j] -= .05 * e
            gate -= .01 * grad_gate
    return weights, gate

def evaluate(model, table, docs):
    weights, gate = model
    loss = 0.0
    correct = 0
    samples = pairs(docs)
    for a, b in samples:
        p = predict(weights, gate, table, a)
        loss -= math.log(max(p[b], 1e-300))
        correct += max(range(V), key=p.__getitem__) == b
    return {"perplexity": math.exp(loss / len(samples)),
            "accuracy": correct / len(samples), "transitions": len(samples)}

def experiment(seed):
    compile_docs, train_docs, dev_docs, test_docs = corpus(seed)
    table = compile_table(compile_docs)
    table_hash = digest(table)
    zero = tuple((0.0,) * V for _ in range(V))
    arms = {}
    for name, docs, features in (
        ("neural_train_only", train_docs, zero),
        ("frozen_table_plus_neural", train_docs, table),
        ("neural_all_data", compile_docs + train_docs, zero),
    ):
        start = time.perf_counter()
        model = train(docs, features, seed)
        arms[name] = {
            "trainable_scalars": V * V + 1,
            "gradient_transitions": len(pairs(docs)) * 3,
            "compile_transitions": len(pairs(compile_docs)) if features is table else 0,
            "compile_table_json_bytes": len(json.dumps(features).encode()) if features is table else 0,
            "gate": model[1],
            "dev": evaluate(model, features, dev_docs),
            "test": evaluate(model, features, test_docs),
            "elapsed_seconds_train_and_eval": time.perf_counter() - start,
        }
    assert digest(table) == table_hash
    return {"seed": seed, "split_sha256": [digest(d) for d in (compile_docs, train_docs, dev_docs, test_docs)],
            "frozen_table_sha256": table_hash, "arms": arms}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, action="append")
    args = p.parse_args()
    print(json.dumps({"scope": "synthetic first-order transition task; no language-model or editing claim",
                      "runs": [experiment(s) for s in (args.seed or SEEDS)]}, indent=2))

if __name__ == "__main__":
    main()
