"""Isolated-process RSS and latency comparison for synthetic INT8 banks."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import subprocess
import sys
import tempfile
import time

import torch
from tiny_transformer import Bank, V, SEEDS, compile_bank, blocks, evaluate, load_documents, model_digest, tensor_digest
from mapped_bank import HEADER, MAGIC, export_bank, MappedBank
from vector_bank import VectorBank, MAX_VOCAB, CHUNK
from bank_robustness import train

SIZES=(2048,8192)
BATCHES=64
ROWS=16

def fingerprint(n):
    return hashlib.sha256(f"synthetic-token-ids-v1:{n}".encode()).digest()

def make_fixture(path,n):
    if not 1<=n<=MAX_VOCAB:
        raise ValueError("unsupported size")
    rng=random.Random(211)
    header=HEADER.pack(MAGIC,1,2,n,0.03125,fingerprint(n))
    digest=hashlib.sha256(header)
    with open(path,"wb") as f:
        f.write(header)
        remain=2*n*n
        while remain:
            data=rng.randbytes(min(CHUNK,remain))
            f.write(data)
            digest.update(data)
            remain-=len(data)
    return digest.hexdigest()

def rss():
    result={}
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(("VmRSS:","VmHWM:","RssAnon:","RssFile:")):
            name,num,_=line.split()
            result[name[:-1]]=int(num)*1024
    return result

def queries(n,pattern):
    rng=random.Random(1337)
    hot=min(32,n)
    out=[]
    for i in range(BATCHES):
        ids=[rng.randrange(hot) if pattern=="hot" and rng.random()<.9 else rng.randrange(n)
             for _ in range(ROWS)]
        out.append((i%2,torch.tensor(ids,dtype=torch.long)))
    return out

def worker(path,sha,n,backend,pattern):
    torch.set_num_threads(1)
    q=queries(n,pattern)
    before=rss()
    start=time.perf_counter()
    with VectorBank(path,sha,vocab=n,vocab_hash=fingerprint(n),backend=backend) as bank:
        open_seconds=time.perf_counter()-start
        opened=rss()
        times=[]
        checksum=hashlib.sha256()
        # Time first-pass lookup only; checksum outside the timed region.
        for i,(channel,ids) in enumerate(q):
            start=time.perf_counter()
            out=bank.rows(channel,ids)
            times.append(time.perf_counter()-start)
            # Verify full returned tensors on four predetermined batches.
            if i in (0,1,BATCHES//2,BATCHES-1):
                checksum.update(tensor_digest(out).encode())
        after=rss()
        stats=bank.stats()
    ordered=sorted(times)
    return {"backend":backend,"pattern":pattern,"vocab":n,"checksum":checksum.hexdigest(),
            "open_seconds":open_seconds,"rss_before":before,"rss_after_open":opened,"rss_after_lookup":after,
            "median_ms":1000*statistics.median(times),"p95_ms":1000*ordered[math.ceil(.95*len(times))-1],
            "rows_per_second":ROWS*len(times)/sum(times),"stats":stats}

def scaling():
    output=[]
    with tempfile.TemporaryDirectory() as tmp:
        for n in SIZES:
            path=Path(tmp)/f"bank-{n}.bin"
            sha=make_fixture(path,n)
            for pattern in ("hot","uniform"):
                results=[]
                for backend in ("dense","mmap"):
                    raw=subprocess.check_output([sys.executable,__file__,"--worker",str(path),sha,str(n),backend,pattern])
                    results.append(json.loads(raw))
                assert results[0]["checksum"]==results[1]["checksum"]
                output.append({"vocab":n,"file_bytes":path.stat().st_size,"pattern":pattern,"results":results})
            path.unlink()
    return output

def tiny_parity():
    docs,_=load_documents()
    dense=Bank(compile_bank(docs["compile"]),True)
    test=blocks(docs["test"])
    out=[]
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"bank.bin"
        sha=export_bank(path,dense)
        for seed in SEEDS:
            model,_=train(docs,seed,160,dense,.5)
            before=model_digest(model)
            with MappedBank(path,sha,0) as old, VectorBank(path,sha) as vec:
                with torch.no_grad():
                    for z in test.split(16):
                        x=z[:,:-1]
                        torch.testing.assert_close(model(x,vec),model(x,dense),rtol=0,atol=0)
                        torch.testing.assert_close(model(x,old),model(x,dense),rtol=0,atol=0)
                result={}
                for name,bank in (("dense",dense),("python_rows",old),("vectorized",vec)):
                    samples=[evaluate(model,bank,test) for _ in range(3)]
                    result[name]={"median_seconds":statistics.median(x["eval_seconds"] for x in samples),
                                  "perplexity":samples[0]["perplexity"],"targets":samples[0]["targets"]}
                assert len({v["perplexity"] for v in result.values()})==1
                assert before==model_digest(model)
                out.append({"seed":seed,"results":result})
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker",nargs=5,metavar=("PATH","SHA","N","BACKEND","PATTERN"))
    args=p.parse_args()
    if args.worker:
        path,sha,n,backend,pattern=args.worker
        print(json.dumps(worker(path,sha,int(n),backend,pattern)))
        return
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps({"scope":"synthetic storage scaling plus tiny pinned model regression",
                      "torch":torch.__version__,"scaling":scaling(),"tiny_parity":tiny_parity()},indent=2))

if __name__=="__main__":
    main()
