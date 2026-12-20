"""Matched continuation, timing and resident-memory measurements on CPU."""
import json
import os
from pathlib import Path
import random
import resource
import statistics
import sys
import time
import torch
from codec import dispatch, pause, resume, error, STOP, EXACT, HALF, BYTE, LIMIT, FINAL
from halt import BATCH, queries, metrics
from model import load, corpus

SEEDS = (11, 29, 47)
MODES = ("exact", "half", "byte", "shuffle", "settle")
POLICIES = ["fixed8", "fixed6"] + [r+"_"+m for r in ("full", "exit") for m in MODES] + [
    "random_exact", "random_settle", "exit_checked"]
REPEATS, TIMED = 7, 4


def generator(seed, i):
    return torch.Generator().manual_seed(seed*10000+i)


def measure_time(model, batches, seed):
    order = POLICIES.copy()
    shuffle = random.Random(seed)
    times = {p: [] for p in order}
    for rep in range(-1, REPEATS):
        shuffle.shuffle(order)
        for p in order:
            rng = generator(seed, rep)
            start = time.perf_counter_ns()
            for x in batches[:TIMED]:
                dispatch(model, x, p, rng)
            elapsed = (time.perf_counter_ns()-start)/1e6
            if rep >= 0:
                times[p].append(round(elapsed, 5))
    return times


def quality(model, batches, y, seed):
    logits = {}
    results = {}
    sizes = {}
    for policy in POLICIES:
        route = policy.split("_")[0]
        rows, audits = [], []
        for i, x in enumerate(batches):
            audit = {}
            rows.append(dispatch(model, x, policy, generator(seed, i), audit))
            if audit:
                audits.append(audit)
        actual = torch.cat(rows)
        logits[policy] = actual
        full = logits["fixed8"]
        scores = metrics(actual, y)
        scores["flip8"] = (actual.argmax(1) != full.argmax(1)).double().mean().item()
        scores["max8"] = error(actual, full).max().item()
        if audits:
            tags = torch.cat([a["tags"] for a in audits])
            local = torch.cat([a["local"] for a in audits])
            sizes[policy] = [a["size"] for a in audits]
            reference = logits[route+"_exact"]
            drift = error(actual, reference)
            active = tags != STOP
            scores.update(bytes=statistics.mean(sizes[policy]), peak_bytes=max(sizes[policy]),
                          exact=int((tags == EXACT).sum()), half=int((tags == HALF).sum()),
                          byte=int((tags == BYTE).sum()), max_local=local.max().item(),
                          mean_local=local.mean().item(), mean_logit=drift[active].mean().item(),
                          max_logit=drift.max().item(),
                          flip_route=int((actual.argmax(1) != reference.argmax(1)).sum()))
            if policy == "exit_checked":
                scores["replaced"] = sum(a["replayed"] for a in audits)
                assert scores["max8"] <= FINAL and scores["flip8"] == 0
            if policy == "full_exact":
                assert torch.equal(actual, full)
        results[policy] = scores
    for route in ("full", "exit"):
        assert sizes[route+"_settle"] == sizes[route+"_shuffle"]
    return results


def peak_rss(model, batches, seed, policy, queued):
    # Dedicated Linux child with its own RSS high-water mark. Parent is single threaded.
    reader, writer = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(reader)
        try:
            if queued:
                route, mode = policy.split("_")
                packets = [pause(model, x, route, mode, generator(seed, i))
                           for i, x in enumerate(batches)]
                for packet in packets:
                    resume(model, packet)
            else:
                for i, x in enumerate(batches[:8]):
                    dispatch(model, x, policy, generator(seed, i))
            os.write(writer, str(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss).encode())
        except BaseException:
            import traceback
            traceback.print_exc()
            os._exit(1)
        os._exit(0)
    os.close(writer)
    raw = os.read(reader, 64)
    os.close(reader)
    if os.waitpid(pid, 0)[1]:
        raise RuntimeError(policy)
    return int(raw)


@torch.inference_mode()
def run(cache, checkpoints):
    x, y = queries(corpus(cache))
    batches = x.split(BATCH)
    assert len(batches) == 64 and len(batches[-1]) == BATCH
    for seed in SEEDS:
        model = load(Path(checkpoints)/f"48-{seed}-512.npz", 48)
        memory = {}
        if seed == SEEDS[0]:
            for p in ("fixed8", "fixed6", "full_exact", "full_settle", "exit_exact",
                      "exit_half", "exit_byte", "exit_settle", "exit_checked"):
                memory[p] = {"stream_kib": peak_rss(model, batches, seed, p, False)}
                if "_" in p and p != "exit_checked":
                    memory[p]["queue_kib"] = peak_rss(model, batches, seed, p, True)
        times = measure_time(model, batches, seed)
        result = quality(model, batches, y, seed)
        print(json.dumps(dict(seed=seed, torch=torch.__version__, n=len(y), timed=BATCH*TIMED,
                              memory=memory, scores=result, ms=times), allow_nan=False), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
