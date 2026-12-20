"""Integer score certificates for a modified readout and controls for the original."""
import json
from pathlib import Path
import random
import sys
import time
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "loop-archive"), str(ROOT / "state-codec")]
from codec import dispatch
from halt import BATCH, queries
from model import corpus, load

SCALE = 4096
SEEDS = (11, 29, 47)
CAPS = (512, 1024, 2048)
MAIN = 1024
POLICIES = ("original8", "resume8", "checked14", "fixed4", "fixed6",
            "bounded8", "certified", "random")
REPEATS = 7
TIMED = 4


def scores(raw):
    # Keep arithmetic strictly within int64 even for extreme proposals.
    if not torch.isfinite(raw).all():
        raise ValueError("non-finite proposal")
    return (raw.clamp(-32768, 32768)*SCALE).round().long()


def clip(anchor, proposal, radius):
    return proposal.clamp(anchor-radius, anchor+radius)


def clear(z, radius):
    pair, indices = z.topk(2, dim=1)
    return pair[:, 0]-pair[:, 1] > 2*radius, indices[:, 0]


def steps(model, h, e, n):
    for _ in range(n):
        h = model.step(h, e)
    return h


def head(model, h, e):
    return model.read(h[:, -1]+e[:, -1])


def decide(model, x, policy, k=MAIN, counts=None, rng=None):
    """Return top-1 only and counts stopping at steps 4, 6 and 8."""
    if k not in CAPS:
        raise ValueError("unsupported radius")
    if policy == "checked14":
        return dispatch(model, x, "exit_checked", rng).argmax(1), (0, 0, len(x))
    if policy == "original8":
        return dispatch(model, x, "fixed8", rng).argmax(1), (0, 0, len(x))
    if policy == "resume8":
        # No verified contract for the old head. Retain the exact live packet
        # after step 4 and always finish the original suffix.
        return dispatch(model, x, "full_exact", rng).argmax(1), (0, 0, len(x))
    if policy not in ("fixed4", "fixed6", "bounded8", "certified", "random"):
        raise ValueError(policy)
    e = model.emb(x)+model.pos
    h = steps(model, torch.zeros_like(e), e, 4)
    z = scores(head(model, h, e))
    out = x.new_empty(len(x))
    ids = torch.arange(len(x))
    stops = [0, 0, 0]
    for stage, radius in enumerate((3*k, k, 0)):
        if stage == 2 or (stage == 0 and policy == "fixed4") or (stage == 1 and policy == "fixed6"):
            out[ids] = z.argmax(1)
            stops[stage] = len(ids)
            break
        if policy in ("certified", "random"):
            if policy == "certified":
                done, winner = clear(z, radius)
            else:
                done = torch.randperm(len(ids), generator=rng) < counts[stage]
                winner = z.argmax(1)
            out[ids[done]] = winner[done]
            active = (~done).nonzero(as_tuple=True)[0]
            stops[stage] = len(ids)-len(active)
            if not len(active):
                break
            ids, e, h, z = ids[active], e[active], h[active], z[active]
        h = steps(model, h, e, 2)
        z = clip(z, scores(head(model, h, e)), (2-stage)*k)
    return out, tuple(stops)


def naive(model, x):
    """Falsification only. Guess the next two radii from the last observed change."""
    e = model.emb(x)+model.pos
    h = steps(model, torch.zeros_like(e), e, 2)
    prior = head(model, h, e)
    now = head(model, steps(model, h, e, 2), e)
    d = (prior-now).abs().amax(1)
    top = now.topk(2, dim=1).values
    return top[:, 0]-top[:, 1] > 1.5*d, now.argmax(1)


def evaluate(model, x, y, seed):
    rng = torch.Generator().manual_seed(seed)
    batches = x.split(BATCH)
    order = list(POLICIES)
    shuffle = random.Random(seed)
    times = {p: [] for p in order}
    # Random gets the certified route counts for free, never its identities.
    schedule = [decide(model, b, "certified")[1] for b in batches[:TIMED]]
    for repeat in range(-1, REPEATS):
        shuffle.shuffle(order)
        for policy in order:
            start = time.perf_counter_ns()
            for b, counts in zip(batches, schedule):
                decide(model, b, policy, counts=counts, rng=rng)
            elapsed = (time.perf_counter_ns()-start)/1e6
            if repeat >= 0:
                times[policy].append(round(elapsed, 5))
    tallies = {}
    def record(key, labels, baseline, target, counts):
        record = tallies.setdefault(key, dict(hits=0, changed=0, stops=[0, 0, 0]))
        record["hits"] += int((labels == target).sum())
        record["changed"] += int((labels != baseline).sum())
        record["stops"] = [a+b for a,b in zip(record["stops"], counts)]
    unsafe = dict(accepted=0, wrong=0, witness=None)
    for i, (b, target) in enumerate(zip(batches, y.split(BATCH))):
        original = decide(model, b, "original8")[0]
        ok, guess = naive(model, b)
        bad = ok & (guess != original)
        unsafe["accepted"] += int(ok.sum())
        unsafe["wrong"] += int(bad.sum())
        if bad.any() and unsafe["witness"] is None:
            j = int(bad.nonzero()[0, 0])
            unsafe["witness"] = dict(row=i*BATCH+j, guess=int(guess[j]), original=int(original[j]))
        for k in CAPS:
            got, counts = decide(model, b, "certified", k)
            ref = decide(model, b, "bounded8", k)[0]
            assert torch.equal(got, ref), (seed, i, k)
            record(f"cert_{k}", got, original, target, counts)
            if k == MAIN:
                for p in POLICIES:
                    labels, work = decide(model, b, p, k, counts, rng)
                    if p in ("resume8", "checked14"):
                        assert torch.equal(labels, original)
                    if p == "random":
                        record("random_vs_bounded", labels, ref, target, counts)
                        assert work == counts
                    record(p, labels, original, target, work)
    return dict(seed=seed, n=len(y), timed=TIMED*BATCH, results=tallies, naive=unsafe, ms=times)


@torch.inference_mode()
def main(cache, path):
    x, y = queries(corpus(cache))
    for seed in SEEDS:
        model = load(Path(path)/f"48-{seed}-512.npz", 48)
        print(json.dumps(evaluate(model, x, y, seed)), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
