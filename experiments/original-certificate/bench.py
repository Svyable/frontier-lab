"""Compare with the untouched eight-loop model. The audit is outside all timers."""
from pathlib import Path
import sys
import json
import random
import time
import torch
from torch.nn import functional as F
from envelope import Envelope, prefix, norm, ticks, PAD, SCALE

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"loop-archive"), str(ROOT/"state-codec")]
from model import corpus, load
from halt import BATCH, queries
from codec import dispatch

SEEDS = (11, 29, 47)
POLICIES = ("dense8", "fixed7", "checked14", "query8", "strict", "proxy", "random")
REPS, TIMED = 7, 4


def read(m, h, e):
    return m.read(h[:,-1]+e[:,-1])


def query_only(m, g, e):
    # All keys and values, one query. The final token attends to the full prefix.
    z = g+e
    b, n, d = z.shape
    q,k,v = m.qkv(m.norm(z)).view(b,n,3,3,d//3).permute(2,0,3,1,4)
    att = F.scaled_dot_product_attention(q[:,:,-1:], k, v)
    a = m.out(att.reshape(b,d))
    target = .5*g[:,-1]+.5*(a+m.ff(z[:,-1]+a))
    return m.read(target+e[:,-1])


def gated(env, x, policy, audit=None):
    m = env.m
    h,g,e,cache = prefix(m,x)
    label, separate, contract = env.enclose(h,g,e,cache,audit)
    if policy == "strict":
        old = read(m,g,e).argmax(1)
        accept = contract & separate & (old == label)
        out = old
    else:
        accept = separate
        out = label
    if audit is not None:
        audit.update(contract=contract, separate=separate, accepted=accept, h=h, g=g, e=e)
    # Only unresolved rows take the actual eighth step.
    ids = (~accept).nonzero(as_tuple=True)[0]
    if len(ids):
        ei = e[ids]
        out[ids] = read(m,m.step(g[ids],ei),ei).argmax(1)
    return out, len(x)-len(ids)


def predict(env, x, p, count=0, rng=None):
    m = env.m
    if p in ("dense8", "fixed7", "checked14"):
        policy = {"dense8":"fixed8", "fixed7":"fixed7", "checked14":"exit_checked"}[p]
        return dispatch(m, x, policy, rng).argmax(1)
    if p in ("strict","proxy"):
        return gated(env, x, p)[0]
    e = m.emb(x)+m.pos
    g = torch.zeros_like(e)
    for _ in range(7):
        g = m.step(g,e)
    if p == "query8":
        return query_only(m,g,e).argmax(1)
    assert p == "random"
    ids = torch.randperm(len(x),generator=rng)[count:]
    out = read(m,g,e).argmax(1)
    if len(ids):
        out[ids] = read(m,m.step(g[ids],e[ids]),e[ids]).argmax(1)
    return out


def audit_row(m, a, original):
    """Verify actual local numerical obligations at the dense reference."""
    g, e = a["g"], a["e"]
    obs = []
    handle = m.out.register_forward_hook(lambda mod, inputs, out: obs.append(out[:,-1].double()))
    try:
        final = m.step(g,e)
    finally:
        handle.remove()
    actual = final[:,-1].double()
    last = read(m,final,e).double()
    assert torch.equal(original,last.argmax(1))
    valid = a["valid"]
    assert valid.any()
    # Independent double evaluations at the actual stage inputs.
    def exact_ff(net, x):
        y = net[0]
        z = F.layer_norm(x, (x.shape[-1],), y.weight.double(), y.bias.double(), y.eps)
        for layer in list(net)[1:]:
            z = F.gelu(z) if isinstance(layer, torch.nn.GELU) else F.linear(
                z, layer.weight.double(), layer.bias.double())
        return z
    x = a["x"]
    q,k,v = F.linear(x,m.qkv.weight.double()).view(len(g),24,3,3,16).permute(2,0,3,1,4)
    weights = ((q[:,:,-1:] @ k.transpose(-1,-2))/4).softmax(-1)
    ideal_a = F.linear((weights@v).reshape(len(g),48),m.out.weight.double())
    z = (g+e)[:,-1].double()+obs[0]
    ideal_feed = exact_ff(m.ff,z)
    ideal_h = .5*(g[:,-1].double()+obs[0]+ideal_feed)
    ideal_scores = exact_ff(m.read, actual+e[:,-1].double())
    roundoff = [norm(ideal_a-obs[0]), norm(ideal_h-actual), (ideal_scores-last).abs().amax(1)]
    assert all((r[valid] <= PAD/SCALE).all() for r in roundoff)
    # Check every enclosure, including the rows rejected by the margin.
    assert (norm(obs[0]-a["a"])[valid] <= a["aerr"][valid]).all()
    assert (norm(actual-a["target"])[valid] <= a["radius"][valid]).all()
    assert (last.abs().amax(1)[valid] < 1e9).all()
    gap = ((last*SCALE).floor().long()-ticks(a["scores"],False)).abs().amax(1)
    assert (gap[valid] <= a["bound"][valid]).all()
    movement = norm(actual-g[:,-1].double())
    # Instantiate Original.Local in ticks on the dense suffix. Compare
    # integer products, before rounding to the final radii.
    def up(v):
        assert torch.isfinite(v[valid]).all() and v[valid].max() < 1e6
        return (v[valid]*SCALE).ceil().long()
    ea = up(norm(obs[0]-a["a"]))
    ef = up(norm(ideal_feed-a["center"]))
    eh = up(norm(actual-a["target"]))
    assert (ea <= a["iatt"][valid]).all()
    assert (SCALE*ef <= SCALE*a["iff"][valid]+a["ilp"][valid]*ea).all()
    assert (2*eh <= ea+ef+2*PAD).all()
    assert (SCALE*gap[valid] <= a["ig"][valid]*eh+SCALE*PAD).all()
    assert (up(movement) <= a["offset"][valid]+eh).all()
    assert (movement[a["contract"]] < a["prior"][a["contract"]]).all()
    assert (movement[valid] <= a["movement"][valid]).all()
    return dict(valid=int(valid.sum()),contract=int(a["contract"].sum()),
                actual_expansion=int((movement >= a["prior"]).sum()),
                max_ratio=float((movement/a["prior"].clamp_min(1e-30)).max()),
                max_roundoff=[float(r.max()) for r in roundoff])


def run(env, x, y, seed):
    batches = x.split(BATCH)
    rng = torch.Generator().manual_seed(seed)
    order = list(POLICIES)
    shuffle = random.Random(seed)
    times = {p:[] for p in order}
    counts = [gated(env, b, "strict")[1] for b in batches[:TIMED]]
    for rep in range(-1,REPS):
        shuffle.shuffle(order)
        for p in order:
            start = time.perf_counter_ns()
            for b,count in zip(batches,counts):
                predict(env,b,p,count,rng)
            if rep >= 0:
                times[p].append(round((time.perf_counter_ns()-start)/1e6,5))
    stats = {p:dict(hits=0,changed=0) for p in order}
    exits = dict(strict=0,proxy=0)
    checks = []
    for b, truth in zip(batches,y.split(BATCH)):
        a = {}
        exact = predict(env,b,"dense8")
        strict, count = gated(env,b,"strict",a)
        proxy, n = gated(env,b,"proxy")
        checks.append(audit_row(env.m,a,exact))
        exits["strict"] += count
        exits["proxy"] += n
        for p in order:
            if p == "strict":
                ans = strict
            elif p == "proxy":
                ans = proxy
            else:
                ans = predict(env,b,p,count,rng)
            stats[p]["hits"] += int((ans == truth).sum())
            stats[p]["changed"] += int((ans != exact).sum())
            if p in ("strict", "proxy", "checked14"):
                assert torch.equal(ans,exact), (seed,p)
    return dict(seed=seed,n=len(y),timed=TIMED*BATCH,stats=stats,exits=exits,ms=times,
                counts={k:sum(c[k] for c in checks) for k in ("valid","contract","actual_expansion")},
                max_ratio=max(c["max_ratio"] for c in checks),
                max_roundoff=list(map(max,zip(*(c["max_roundoff"] for c in checks)))))


@torch.inference_mode()
def main(cache,path):
    x,y = queries(corpus(cache))
    for seed in SEEDS:
        model = load(Path(path)/f"48-{seed}-512.npz",48)
        print(json.dumps(run(Envelope(model),x,y,seed),allow_nan=False),flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
