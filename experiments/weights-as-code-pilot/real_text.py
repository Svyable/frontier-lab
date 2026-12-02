"""Matched two-context character prediction on frozen repository Markdown."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import subprocess
import time
from collections import Counter

PIN = "cc18a87581748a2a27358083729f335b71b54e79"
MANIFEST = {
    "compile": [
        ("README.md", "c3b98b7ff35713eaf59a657d7888755196f79f76"),
        ("AGENTS.md", "365d92a88a8d4cec9054e9545b2665a497b4cc01"),
        ("docs/METHOD.md", "a38628ecfea72d875add29e7029d770996d901f5"),
    ],
    "train": [
        ("experiments/weights-as-code-pilot/README.md", "a10921d7ebba3e4a8db9ae60425cf7fd52eb5bce"),
        ("experiments/weights-as-code-pilot/CONTEXT_ABLATION.md", "9d20d675942f5d4d1039c3bc61d64fe65279711c"),
    ],
    "dev": [("hub/PUBLISH.md", "65b453fab91391ebd8e72da7869e3d02fe680e65")],
    "test": [
        ("experiments/weights-as-code-pilot/HOT_SWAP.md", "3188c13d596119fb48bc2531ff0f8ac1d88113f3"),
        ("experiments/weights-as-code-pilot/CAUSAL_ROUTER.md", "57c55bf01ca900c64708a8e537aa9f5a5d9b9688"),
    ],
}
ALPHABET = " abcdefghijklmnopqrstuvwxyz0123456789.,:;!?'-()/#*_+=<>`[]"
V = len(ALPHABET) + 1
UNK = V - 1
IDX = {c:i for i,c in enumerate(ALPHABET)}
SEEDS = (11, 29, 47)

def encode(text):
    return tuple(IDX.get(c, UNK) for c in " ".join(text.lower().split()))

def git_blob_hash(raw):
    return hashlib.sha1(("blob "+str(len(raw))+"\0").encode()+raw).hexdigest()

def load_corpus():
    root = Path(__file__).resolve().parents[2]
    docs, seen, manifest = {}, set(), {}
    for split, files in MANIFEST.items():
        docs[split], manifest[split] = [], []
        for path, blob in files:
            raw = subprocess.check_output(["git","show",f"{PIN}:{path}"],cwd=root)
            if git_blob_hash(raw) != blob:
                raise ValueError("pinned source blob mismatch: "+path)
            doc = encode(raw.decode("utf-8"))
            if doc in seen or len(doc)<3:
                raise ValueError("duplicate or too-short normalized document")
            seen.add(doc)
            docs[split].append(doc)
            manifest[split].append({"path":path,"git_blob":blob,"normalized_chars":len(doc),
                                     "unknown_chars":doc.count(UNK)})
    return docs, manifest

def events(docs):
    return [(a,b,y) for d in docs for a,b,y in zip(d,d[1:],d[2:])]

def compile_tables(docs):
    counts = [[Counter() for _ in range(V)] for _ in range(2)]
    for a,b,y in events(docs):
        counts[0][b][y]+=1
        counts[1][a][y]+=1
    return tuple(tuple(tuple(math.log((row[y]+1)/(sum(row.values())+V))
                            for y in range(V)) for row in c) for c in counts)

ZERO = tuple(tuple((0.,)*V for _ in range(V)) for _ in range(2))

def shuffled(tables,seed):
    rng=random.Random(seed)
    offsets=[rng.randrange(1,V) for _ in tables]
    return tuple(tuple(c[(i+o)%V] for i in range(V)) for c,o in zip(tables,offsets))

def table_hash(t):
    return hashlib.sha256(json.dumps(t,separators=(",",":")).encode()).hexdigest()

def softmax(logits):
    m=max(logits)
    ex=[math.exp(x-m) for x in logits]
    s=sum(ex)
    return [x/s for x in ex]

def predict(model,table,a,b,scale):
    w1,w2=model
    t1,t2=table
    return softmax([w1[b][y]+w2[a][y]+scale*(t1[b][y]+t2[a][y]) for y in range(V)])

def schedule(docs,steps,seed):
    data=events(docs)
    if not data:
        raise ValueError("empty training events")
    rng=random.Random(seed)
    out=[]
    while len(out)<steps:
        rng.shuffle(data)
        out.extend(data[:steps-len(out)])
    return out

def fit(samples,table,scale):
    # Both trainable arms see the exact same two context positions and use
    # identical trainable matrices. Table scale is fixed, not learned.
    model=[[[0.]*V for _ in range(V)] for _ in range(2)]
    for a,b,y in samples:
        p=predict(model,table,a,b,scale)
        for j,v in enumerate(p):
            delta=.05*(v-(j==y))
            model[0][b][j]-=delta
            model[1][a][j]-=delta
    return model

def evaluate(model,table,scale,docs):
    data=events(docs)
    loss=0.
    correct=0
    for a,b,y in data:
        p=predict(model,table,a,b,scale)
        loss-=math.log(max(p[y],1e-300))
        correct+=max(range(V),key=p.__getitem__)==y
    return {"bits_per_normalized_char":loss/len(data)/math.log(2),
            "perplexity":math.exp(loss/len(data)),"accuracy":correct/len(data),
            "events":len(data)}

def experiment(docs,seed):
    comp,train,dev,test=(docs[k] for k in ("compile","train","dev","test"))
    t0=time.perf_counter()
    tables=compile_tables(comp)
    compile_seconds=time.perf_counter()-t0
    before=table_hash(tables)
    steps=len(events(comp+train))
    train_schedule=schedule(train,steps,seed)
    all_schedule=schedule(comp+train,steps,seed)
    arms={}
    for name,samples,table,scale in (
        ("neural_train_only",train_schedule,ZERO,0.),
        ("neural_all_data",all_schedule,ZERO,0.),
        ("hybrid_half",train_schedule,tables,.5),
        ("hybrid_full",train_schedule,tables,1.),
        ("shuffled_half",train_schedule,shuffled(tables,seed+1000),.5),
        ("table_only",[],tables,.5),
    ):
        t0=time.perf_counter()
        model=fit(samples,table,scale)
        fit_seconds=time.perf_counter()-t0
        arms[name]={"trainable_parameters":2*V*V if samples else 0,
                    "gradient_events":len(samples),"table_scale":scale,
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
    print(json.dumps({"scope":"small related repository Markdown; normalized character prediction",
                      "source_commit":PIN,"manifest":manifest,"vocabulary":V,
                      "runs":runs,"mean":summarize(runs)},indent=2))

if __name__=="__main__":
    main()
