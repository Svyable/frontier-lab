"""Small causal Transformer, compiled tables and int8 storage ablation."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import struct
import subprocess
import time

import torch
from torch import nn
from torch.nn import functional as F
from real_text import V, encode, git_blob_hash, compile_tables

PIN = "ab57a7fa31780caf1654c7bca718bd728039005c"
# Predeclared fresh file paths, no overlap with the eight-file regression corpus.
MANIFEST = {
    "compile": [
        ("docs/ATLAS-METHOD.md", "9a98e609ee96c72b4b9697213449504330834cd5"),
        ("ideas/edge-loop-design.md", "d5a340fd0bc2206071d8e96d105330483df25370"),
        ("experiments/orinth-clef-unified/docs/PHASE2-METHOD.md", "eddd6d0fc4c4be3b362cf18bd07bdbee7a6e2954"),
    ],
    "train": [
        ("ideas/lyapunov-spectrum-intake.md", "afa25317953158a6ffbfe46b1b881f0571fe7f83"),
        ("writeups/edge-loop-first-training.md", "34becefa98bba1329f132a9682b4d5d13b4d4cf3"),
        ("experiments/orinth-clef-unified/docs/PHASE8-PROOFROUTE.md", "6360e5dbf2289640c98608c29e5c1d8cbe7108ed"),
    ],
    "dev": [
        ("experiments/undertrained-token-mask/README.md", "14b21f5dcd84e0092fa8e8f3b42a06abf35120e5"),
        ("experiments/orinth-clef-unified/docs/PHASE6-TRIE.md", "08a22011e235ab347eb70e54b0747c71eb5143ec"),
    ],
    "test": [
        ("experiments/lyapunov-spectrum/README.md", "f3516ce3fcb64724630901f651706ed8beaad308"),
        ("experiments/orinth-clef-unified/docs/PHASE10-EARLY-EXIT.md", "c429ab20c2e6a6358a7889e3b498ec65614c3d92"),
        ("experiments/orinth-clef-unified/docs/PHASE11-ORACLE-BENCHMARK.md", "90e9adfb8dd062fad25e088356052f1d12524f8b"),
    ],
}
T, D, HEADS, BATCH, STEPS = 32, 32, 4, 16, 160
SEEDS = (11, 29, 47)

def load_documents():
    root = Path(__file__).resolve().parents[2]
    docs, manifest, seen = {}, {}, set()
    for split, files in MANIFEST.items():
        docs[split], manifest[split] = [], []
        for path, blob in files:
            raw = subprocess.check_output(["git", "show", f"{PIN}:{path}"], cwd=root)
            if git_blob_hash(raw) != blob:
                raise ValueError("pinned blob mismatch: " + path)
            doc = encode(raw.decode("utf-8"))
            if len(doc) <= T or doc in seen:
                raise ValueError("short or duplicate normalized document")
            seen.add(doc)
            docs[split].append(doc)
            manifest[split].append({"path": path, "blob": blob, "chars": len(doc)})
    return docs, manifest

def blocks(docs):
    # Nonoverlapping target blocks; the boundary input character is shared
    # across adjacent blocks. Drop tails shorter than T, report coverage.
    rows = [d[i:i+T+1] for d in docs for i in range(0, len(d)-T, T)]
    if not rows:
        raise ValueError("no complete blocks")
    return torch.tensor(rows, dtype=torch.long)

def schedule(n, seed, steps=STEPS):
    rng = random.Random(seed)
    result = []
    order = list(range(n))
    while len(result) < steps*BATCH:
        rng.shuffle(order)
        result.extend(order)
    return torch.tensor(result[:steps*BATCH]).reshape(steps, BATCH)

def tensor_bytes(tensor):
    """Canonical little-endian payload for the supported CPU tensor dtypes."""
    flat = tensor.detach().cpu().contiguous().reshape(-1).tolist()
    fmt = {torch.float32: "f", torch.int8: "b", torch.uint8: "B"}[tensor.dtype]
    return struct.pack("<" + str(len(flat)) + fmt, *flat)

def tensor_digest(tensor):
    meta = json.dumps({"shape":list(tensor.shape),"dtype":str(tensor.dtype)},sort_keys=True).encode()
    return hashlib.sha256(meta+b"\0"+tensor_bytes(tensor)).hexdigest()

class Bank:
    def __init__(self, values, quantized=False):
        values = values.detach().to(torch.float32).contiguous()
        self.scale = max(float(values.abs().max())/127, 1e-12) if quantized else 1.
        self.data = (values/self.scale).round().clamp(-127,127).to(torch.int8) if quantized else values
        self.quantized = quantized

    def lookup(self, x):
        last = self.data[0][x].float()*self.scale
        # At the first position of every block no preceding token is visible.
        skip = torch.zeros_like(last)
        skip[:,1:] = self.data[1][x[:,:-1]].float()*self.scale
        return torch.stack((last,skip),dim=-2)

    def bytes(self):
        return self.data.numel()*self.data.element_size()+(8 if self.quantized else 0)

    def digest(self):
        return hashlib.sha256(tensor_digest(self.data).encode()+struct.pack('<d',self.scale)).hexdigest()

class SparseBank:
    """Top-k logit entries per row, with a shared mean for omitted values.

    Stores uint8 token IDs, int8 retained values and float32 omitted-row
    means. Only selected rows are reconstructed; no persistent dense copy.
    """
    def __init__(self, values, k):
        if values.shape != (2,V,V) or not 1 <= k < V or V > 256:
            raise ValueError("invalid sparse bank shape or k")
        values = values.detach().to(torch.float32).contiguous()
        retained, indices = torch.topk(values,k,dim=-1)
        self.ids = indices.to(torch.uint8).contiguous()
        self.scale = max(float(retained.abs().max())/127,1e-12)
        self.data = (retained/self.scale).round().clamp(-127,127).to(torch.int8)
        self.floor = ((values.sum(-1)-retained.sum(-1))/(V-k)).contiguous()

    def row(self, channel, tokens):
        floor = self.floor[channel][tokens].unsqueeze(-1)
        out = floor.expand(*floor.shape[:-1],V).clone()
        out.scatter_(-1,self.ids[channel][tokens].long(),self.data[channel][tokens].float()*self.scale)
        return out

    def lookup(self,x):
        last = self.row(0,x)
        skip = torch.zeros_like(last)
        skip[:,1:] = self.row(1,x[:,:-1])
        return torch.stack((last,skip),dim=-2)

    def bytes(self):
        return sum(t.numel()*t.element_size() for t in (self.ids,self.data,self.floor))+8

    def digest(self):
        return hashlib.sha256("".join(tensor_digest(t) for t in (self.ids,self.data,self.floor)).encode()+struct.pack("<d",self.scale)).hexdigest()

def model_digest(model):
    h=hashlib.sha256()
    for name,tensor in sorted(model.state_dict().items()):
        h.update(name.encode()+b"\0"+tensor_digest(tensor).encode())
    return h.hexdigest()

def compile_bank(docs):
    t = torch.tensor(compile_tables(docs),dtype=torch.float32)
    return t-t.mean(dim=-1,keepdim=True)

class TinyTransformer(nn.Module):
    def __init__(self, adaptive=False):
        super().__init__()
        self.embed = nn.Embedding(V,D)
        self.pos = nn.Embedding(T,D)
        self.norm1 = nn.LayerNorm(D)
        self.qkv = nn.Linear(D,3*D)
        self.proj = nn.Linear(D,D)
        self.norm2 = nn.LayerNorm(D)
        self.ff = nn.Sequential(nn.Linear(D,2*D),nn.GELU(),nn.Linear(2*D,D))
        self.norm3 = nn.LayerNorm(D)
        self.out = nn.Linear(D,V)
        self.gate = nn.Linear(D,2) if adaptive else None
        if self.gate is not None:
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)

    def forward(self,x,bank=None):
        n,t=x.shape
        h=self.embed(x)+self.pos(torch.arange(t))
        q,k,v=self.qkv(self.norm1(h)).chunk(3,dim=-1)
        def heads(z):
            return z.reshape(n,t,HEADS,D//HEADS).transpose(1,2)
        att=F.scaled_dot_product_attention(heads(q),heads(k),heads(v),is_causal=True)
        h=h+self.proj(att.transpose(1,2).reshape(n,t,D))
        h=h+self.ff(self.norm2(h))
        h=self.norm3(h)
        logits=self.out(h)
        if bank is not None:
            g=2*torch.sigmoid(self.gate(h)) if self.gate is not None else torch.ones_like(h[:,:,:2])
            logits=logits+(bank.lookup(x)*g.unsqueeze(-1)).sum(dim=-2)
        return logits

def count(model):
    return sum(p.numel() for p in model.parameters())

@torch.no_grad()
def evaluate(model,bank,rows):
    model.eval()
    loss=correct=total=0
    start=time.perf_counter()
    for z in rows.split(BATCH):
        x,y=z[:,:-1],z[:,1:]
        logits=model(x,bank)
        loss+=float(F.cross_entropy(logits.flatten(0,1),y.flatten(),reduction="sum"))
        correct+=int((logits.argmax(-1)==y).sum())
        total+=y.numel()
    return {"nll":loss/total,"perplexity":math.exp(loss/total),
            "bits_per_normalized_char":loss/total/math.log(2),"accuracy":correct/total,
            "targets":total,"eval_seconds":time.perf_counter()-start}

def experiment(docs,seed,steps=STEPS):
    start=time.perf_counter()
    t=compile_bank(docs["compile"])
    compile_seconds=time.perf_counter()-start
    raw=Bank(t)
    start=time.perf_counter()
    quant=Bank(t,True)
    quant_seconds=time.perf_counter()-start
    wrong=Bank(torch.stack((t[0].roll(7,0),t[1].roll(19,0))))
    sparse8,sparse16=SparseBank(t,8),SparseBank(t,16)
    banks=(raw,quant,wrong,sparse8,sparse16)
    original=[x.digest() for x in banks]
    train=blocks(docs["train"])
    all_data=blocks(docs["compile"]+docs["train"])
    dev,test=blocks(docs["dev"]),blocks(docs["test"])
    train_idx=schedule(len(train),seed,steps)
    all_idx=schedule(len(all_data),seed,steps)
    arms={}
    post_training={}
    for name,rows,idx,bank,adaptive in (
        ("neural_train",train,train_idx,None,False),
        ("neural_all",all_data,all_idx,None,False),
        ("hybrid_fixed",train,train_idx,raw,False),
        ("hybrid_int8",train,train_idx,quant,False),
        ("shuffled_fixed",train,train_idx,wrong,False),
        ("hybrid_adaptive",train,train_idx,raw,True),
        ("shuffled_adaptive",train,train_idx,wrong,True),
    ):
        torch.manual_seed(seed)
        model=TinyTransformer(adaptive)
        opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01)
        model.train()
        start=time.perf_counter()
        for inds in idx:
            z=rows[inds]
            opt.zero_grad(set_to_none=True)
            logits=model(z[:,:-1],bank)
            loss=F.cross_entropy(logits.flatten(0,1),z[:,1:].flatten())
            loss.backward()
            opt.step()
        elapsed=time.perf_counter()-start
        arms[name]={"parameters":count(model),"parameter_bytes":sum(p.numel()*p.element_size() for p in model.parameters()),
                    "bank_bytes":bank.bytes() if bank else 0,"gradient_steps":len(idx),
                    "gradient_targets":len(idx)*BATCH*T,"fit_seconds":elapsed,
                    "dev":evaluate(model,bank,dev),"test":evaluate(model,bank,test)}
        if name in ("hybrid_fixed","hybrid_adaptive"):
            checkpoint=model_digest(model)
            post_training[name]={}
            for fmt,alt in (("fp32",raw),("int8",quant),("sparse8",sparse8),("sparse16",sparse16),("no_bank",None)):
                post_training[name][fmt]={"bank_bytes":alt.bytes() if alt else 0,
                                         "model_sha256":checkpoint,
                                         "dev":evaluate(model,alt,dev),
                                         "test":evaluate(model,alt,test)}
            assert checkpoint==model_digest(model)
    assert original==[x.digest() for x in banks]
    return {"seed":seed,"arms":arms,"post_training":post_training,"compile_seconds":compile_seconds,"quant_seconds":quant_seconds,
            "bank_hashes":original,"quant_max_abs_error":float((t-quant.data.float()*quant.scale).abs().max()),
            "quant_scale":quant.scale,"block_targets":{k:len(blocks(v))*T for k,v in docs.items()}}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,action="append")
    p.add_argument("--steps",type=int,default=STEPS)
    args=p.parse_args()
    if not 1<=args.steps<=STEPS:
        p.error("steps must be between 1 and the predeclared budget")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    docs,manifest=load_documents()
    runs=[experiment(docs,s,args.steps) for s in (args.seed or SEEDS)]
    mean={a:{split:{m:statistics.mean(r["arms"][a][split][m] for r in runs)
                    for m in ("perplexity","bits_per_normalized_char","accuracy","eval_seconds")}
             for split in ("dev","test")} for a in runs[0]["arms"]}
    compression_mean={arm:{fmt:{"bank_bytes":runs[0]["post_training"][arm][fmt]["bank_bytes"],
                                **{split:{m:statistics.mean(r["post_training"][arm][fmt][split][m] for r in runs)
                                          for m in ("perplexity","bits_per_normalized_char","accuracy","eval_seconds")}
                                   for split in ("dev","test")}}
                           for fmt in runs[0]["post_training"][arm]}
                      for arm in runs[0]["post_training"]}
    print(json.dumps({"scope":"tiny Transformer, fresh related repository Markdown","pin":PIN,"manifest":manifest,
                      "torch":torch.__version__,"steps":args.steps,"context":T,"width":D,
                      "runs":runs,"mean":mean,"compression_mean":compression_mean},indent=2))

if __name__=="__main__":
    main()
