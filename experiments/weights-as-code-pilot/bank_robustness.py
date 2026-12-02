"""Bank-dropout robustness and mmap parity on the pinned Transformer corpus."""
import argparse
import json
from pathlib import Path
import random
import statistics
import tempfile
import time

import torch
from torch.nn import functional as F
from tiny_transformer import (V, T, BATCH, STEPS, SEEDS, PIN, Bank,
                              TinyTransformer, compile_bank, blocks, schedule,
                              count, evaluate, model_digest, load_documents)
from mapped_bank import MappedBank, export_bank

def train(docs,seed,steps,bank,drop_rate):
    torch.manual_seed(seed)
    model=TinyTransformer(True)
    opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01)
    rows=blocks(docs["train"])
    idx=schedule(len(rows),seed,steps)
    rng=random.Random(seed+9000)
    missing=set(rng.sample(range(steps),round(steps*drop_rate)))
    start=time.perf_counter()
    for i,inds in enumerate(idx):
        z=rows[inds]
        opt.zero_grad(set_to_none=True)
        logits=model(z[:,:-1],None if i in missing else bank)
        F.cross_entropy(logits.flatten(0,1),z[:,1:].flatten()).backward()
        opt.step()
    return model,{"gradient_targets":steps*BATCH*T,"bank_off_batches":len(missing),
                  "parameters":count(model),"fit_seconds":time.perf_counter()-start}

def experiment(docs,seed,steps=STEPS):
    values=compile_bank(docs["compile"])
    bank=Bank(values,True)
    wrong=Bank(torch.stack((values[0].roll(7,0),values[1].roll(19,0))),True)
    original=bank.digest()
    dev,test=blocks(docs["dev"]),blocks(docs["test"])
    arms={}
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"knowledge.bin"
        t0=time.perf_counter()
        sha=export_bank(path,bank)
        export_seconds=time.perf_counter()-t0
        for rate in (0.,.25,.5,1.):
            model,meta=train(docs,seed,steps,bank,rate)
            checksum=model_digest(model)
            result={name:{"dev":evaluate(model,b,dev),"test":evaluate(model,b,test)}
                    for name,b in (("correct",bank),("missing",None),("wrong",wrong))}
            mapped={}
            for capacity in (0,16,64):
                start=time.perf_counter()
                with MappedBank(path,sha,capacity) as m:
                    open_seconds=time.perf_counter()-start
                    # Verify on every held-out block, not merely a sample.
                    with torch.no_grad():
                        for z in test.split(BATCH):
                            x=z[:,:-1]
                            torch.testing.assert_close(model(x,m),model(x,bank),rtol=0,atol=0)
                # Fresh cache for the measured evaluation pass.
                with MappedBank(path,sha,capacity) as m:
                    cold=evaluate(model,m,test)
                    cold_stats=m.stats()
                    warm=evaluate(model,m,test)
                    warm_stats=m.stats()
                    for metric in ("nll","accuracy","targets"):
                        assert cold[metric]==result["correct"]["test"][metric]==warm[metric]
                    mapped[str(capacity)]={"open_seconds":open_seconds,"cold":cold,
                        "warm":warm,"cold_stats":cold_stats,"warm_stats":warm_stats}
            assert checksum==model_digest(model)
            arms[str(rate)]={**meta,"model_sha256":checksum,"conditions":result,"mapped":mapped}
        assert original==bank.digest()
        return {"seed":seed,"bank_sha256":sha,"bank_file_bytes":path.stat().st_size,
                "dense_payload_bytes":bank.bytes(),"export_seconds":export_seconds,"arms":arms}

def summarize(runs):
    result={}
    for rate in runs[0]["arms"]:
        rows=[r["arms"][rate] for r in runs]
        result[rate]={"conditions":{
            c:{split:{metric:statistics.mean(r["conditions"][c][split][metric] for r in rows)
                      for metric in ("perplexity","accuracy","bits_per_normalized_char","eval_seconds")}
               for split in ("dev","test")} for c in rows[0]["conditions"]},
            "mapped":{capacity:{"cold_seconds":statistics.mean(r["mapped"][capacity]["cold"]["eval_seconds"] for r in rows),
                                "warm_seconds":statistics.mean(r["mapped"][capacity]["warm"]["eval_seconds"] for r in rows),
                                "cold_stats":rows[0]["mapped"][capacity]["cold_stats"],
                                "warm_stats":rows[0]["mapped"][capacity]["warm_stats"]}
                      for capacity in rows[0]["mapped"]}}
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,action="append")
    p.add_argument("--steps",type=int,default=STEPS)
    args=p.parse_args()
    if not 1<=args.steps<=STEPS:
        p.error("steps outside predeclared budget")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    docs,manifest=load_documents()
    runs=[experiment(docs,s,args.steps) for s in (args.seed or SEEDS)]
    print(json.dumps({"scope":"regression on previously inspected pinned documents",
                      "pin":PIN,"manifest":manifest,"steps":args.steps,"torch":torch.__version__,
                      "runs":runs,"mean":summarize(runs)},indent=2))

if __name__=="__main__":
    main()
