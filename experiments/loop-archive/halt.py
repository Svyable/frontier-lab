"""Active batch compaction. Each row is one next-byte query."""
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time
import torch
from torch.nn import functional as F
from model import CONTEXT, DEPTH, CONFIGS, corpus, load

BATCH = 96
N = 1536
REPEATS = 7
POLICIES = ("fixed4", "random4", "settle4", "margin4", "hybrid4", "fixed6", "random6", "settle6", "margin6", "hybrid6", "fixed8")


def queries(texts):
    # Intermix books. Disjoint 25-byte records, one target per record.
    rows = torch.cat([t[96000:96000+N*(CONTEXT+1)].reshape(N, -1) for t in texts])
    perm = torch.randperm(len(rows), generator=torch.Generator().manual_seed(911))
    rows = rows[perm]
    return rows[:, :-1].contiguous(), rows[:, -1]


def tail_bound_proxy(previous, last, state):
    # Finite-time log contraction projected over the next four iterations.
    # Exponentiating log(r) gives r. Finite sum also handles r >= 1.
    ratio = last/(previous + 1e-9)
    return (last/(state.norm(dim=-1)+1e-9))*ratio*(1+ratio)*(1+ratio.square())


def predict(model, x, policy, generator, trace=None):
    budget = int(policy[-1])
    split = not policy.startswith("fixed")
    first = budget-2 if split else budget
    e = model.emb(x) + model.pos
    h = torch.zeros_like(e)
    for j in range(first):
        new = model.step(h, e)
        if policy.startswith(("settle", "hybrid")) and j >= first-2:
            change = (new[:, -1]-h[:, -1]).norm(dim=-1)
            if j == first-2:
                previous = change
        h = new
    result = h[:, -1] + e[:, -1]
    if split:
        if policy.startswith("random"):
            keep = torch.randperm(len(x), generator=generator)[:len(x)//2]
        else:
            if policy.startswith(("settle", "hybrid")):
                priority = tail_bound_proxy(previous, change, result)
            if policy.startswith(("margin", "hybrid")):
                top = model.read(result).topk(2).values
                gap = top[:, 0]-top[:, 1]
                priority = -gap if policy.startswith("margin") else priority/(gap+1e-6)
            keep = priority.topk(len(x)//2, sorted=False).indices
        if trace is not None:
            trace.append(keep)
        h, e = h[keep], e[keep]
        for _ in range(4):
            h = model.step(h, e)
        result[keep] = h[:, -1]+e[:, -1]
    return model.read(result)


def metrics(logits, y):
    return dict(accuracy=(logits.argmax(1)==y).double().mean().item(),
                bpb=F.cross_entropy(logits.double(), y).item()/math.log(2))


@torch.inference_mode()
def evaluate(model, x, y, seed, repeats=REPEATS):
    batches = x.split(BATCH)
    assert all(len(b) == BATCH for b in batches)
    timing = {p: [] for p in POLICIES}
    scores = {}
    shuffle = random.Random(seed)
    for rep in range(-1, repeats):
        order = list(POLICIES)
        shuffle.shuffle(order)
        for p in order:
            rng = torch.Generator().manual_seed(seed*1000+rep)
            # Identical timing subset across policies. Score the complete set separately.
            start = time.perf_counter_ns()
            for b in batches[:8]:
                predict(model, b, p, rng)
            elapsed = (time.perf_counter_ns()-start)*1e-6
            if rep >= 0:
                timing[p].append(elapsed)
    for p in POLICIES:
        # The two relevant fixed-depth outcomes suffice for sampling many random
        # assignments. Also execute one compacted random pass for equivalence.
        rng = torch.Generator().manual_seed(seed*1000)
        trace = []
        actual = torch.cat([predict(model, b, p, rng, trace) for b in batches])
        scores[p] = metrics(actual, y)
        if p.startswith("random"):
            depth = int(p[-1])
            early, late = [torch.cat([predict(model, b, "fixed"+str(d), rng)
                                     for b in batches]) for d in (depth-2, depth+2)]
            draws = []
            for draw in range(32):
                mask = torch.zeros(len(x), dtype=torch.bool).view(-1, BATCH)
                for i, chosen in enumerate(trace):
                    idx = chosen if draw == 0 else torch.randperm(BATCH, generator=rng)[:BATCH//2]
                    mask[i, idx] = True
                logits = torch.where(mask.reshape(-1, 1), late, early)
                if draw == 0:
                    torch.testing.assert_close(actual, logits, atol=1e-5, rtol=1e-5)
                draws.append(metrics(logits, y))
            scores[p] = {k: statistics.mean(d[k] for d in draws) for k in draws[0]}
            scores[p]["accuracy_sd"] = statistics.stdev(d["accuracy"] for d in draws)
    for p in POLICIES:
        scores[p]["ms"] = timing[p]
        scores[p]["speedup"] = statistics.median(timing["fixed8"])/statistics.median(timing[p])
    return scores


if __name__ == "__main__":
    x, y = queries(corpus(sys.argv[1]))
    for width, seed in CONFIGS:
        if width == 48:
            model = load(Path(sys.argv[2])/f"48-{seed}-512.npz", 48)
            result = evaluate(model, x, y, seed)
            print(json.dumps(dict(seed=seed, rows=len(x), timed_rows=8*BATCH, scores=result)), flush=True)
