"""Frozen character banks and causal fixed-share routing. Python 3.10+."""
import hashlib
import math
from pathlib import Path
import random
import statistics
import subprocess
import sys
from collections import defaultdict, deque

HERE = Path(__file__).resolve().parent
SIZE = 32768
TRAIN = 80000
OFFSET = 96000
SHARE = 1/256


def books(root):
    for line in (HERE / "books.tsv").read_text().splitlines():
        number, url, revision, digest = line.split()
        path = root / ("book" + number)
        if not path.exists():
            subprocess.run(["git", "clone", "--no-checkout", url, str(path)], check=True)
        raw = subprocess.check_output(["git", "-C", str(path), "show", revision + ":" + number + ".txt"])
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("Unexpected corpus bytes for " + number)
        body = raw.split(b"*** START OF ", 1)[1].split(b"\n", 1)[1].split(b"*** END OF ", 1)[0]
        if len(body) < OFFSET + SIZE:
            raise ValueError("Short source")
        yield body


def compile_bank(texts, order):
    bank = defaultdict(dict)
    for text in texts:
        for i, y in enumerate(text):
            for k in range(min(i, order)+1):
                counts = bank[text[i-k:i]]
                counts[y] = counts.get(y, 0) + 1
    return {key: (counts, len(counts), sum(counts.values()) + len(counts))
            for key, counts in bank.items()}


def probability(bank, history, y):
    p = 1/256
    for k in range(len(history)+1):
        row = bank.get(history[len(history)-k:])
        if row is None:
            break
        counts, types, denom = row
        p = (counts.get(y, 0) + types*p)/denom
    return p


def mix(weights, probs, share):
    joint = [w*p for w, p in zip(weights, probs)]
    mass = sum(joint)
    return mass, [(1-share)*j/mass + share/len(weights) for j in joint]


def soft(scores, probs):
    peak = max(scores)
    weights = [math.exp(v-peak) for v in scores]
    return sum(w*p for w, p in zip(weights, probs))/sum(weights)


def score(banks, stream, order):
    # Last bank is pooled. Source labels are for the oracle column only.
    windows = {k: deque(maxlen=k) for k in (4, 12, 256)}
    totals = {k: [0.]*4 for k in windows}
    cumulative = [0.]*4
    experts = [1/3]*3
    combined = [1/4]*4
    history = b""
    for chunk, label in stream:
        for y in chunk:
            probs = [probability(bank, history, y) for bank in banks]
            out = {"pool": probs[3], "equal": sum(probs[:3])/3}
            if label is not None:
                out["source"] = probs[label]
            for length, window in windows.items():
                out["roll"+str(length)] = soft(totals[length], probs)
            out["static4"] = sum(probs)/4
            out["cumulative"] = soft(cumulative, probs)
            out["share3"], experts = mix(experts, probs[:3], SHARE)
            out["share4"], combined = mix(combined, probs, SHARE)
            losses = {key: -math.log2(p) for key, p in out.items()}
            logs = tuple(map(math.log, probs))
            for i, value in enumerate(logs):
                cumulative[i] += value
            for length, window in windows.items():
                old = window[0] if len(window) == length else (0.,)*4
                for i, value in enumerate(logs):
                    totals[length][i] += value - old[i]
                window.append(logs)
            history = (history + bytes([y]))[-order:]
            yield losses


def summarize(rows):
    return {k: statistics.mean(row[k] for row in rows) for k in rows[0]}


def benchmark(texts, orders):
    test = [t[OFFSET:OFFSET+SIZE] for t in texts]
    train = [t[:TRAIN] for t in texts[:3]]
    for order in orders:
        banks = [compile_bank([t], order) for t in train] + [compile_bank(train, order)]
        print("contexts", order, *(len(b) for b in banks), file=sys.stderr)
        streams = {name: [(t, i if i < 3 else None)]
                   for i, (name, t) in enumerate(zip(("Alice","Pride","Holmes","Tale"), test))}
        for size in (64, 1024):
            streams["switch"+str(size)] = [(t[j:j+size], i)
                for j in range(0, SIZE, size) for i, t in enumerate(test[:3])]
        for name, stream in streams.items():
            rows = list(score(banks, stream, order))
            metrics = summarize(rows)
            # Paired contiguous blocks. Descriptive conditional on this stream.
            delta = [r["share4"]-r["pool"] for r in rows]
            blocks = [statistics.mean(delta[j:j+2048]) for j in range(0,len(rows),2048)]
            rng = random.Random(460)
            boot = sorted(statistics.mean(rng.choices(blocks, k=len(blocks))) for _ in range(2000))
            yield [order, name, len(rows)] + [f"{metrics[k]:.6f}" if k in metrics else ""
                for k in COLUMNS] + [f"{x:.6f}" for x in (statistics.mean(delta),boot[49],boot[1949])]
        del banks


COLUMNS = "pool equal static4 cumulative roll4 roll12 roll256 share3 share4 source".split()
if __name__ == "__main__":
    print("order,stream,bytes," + ",".join(COLUMNS) + ",delta,lo,hi", flush=True)
    for result in benchmark(list(books(Path(sys.argv[1]))), list(map(int, sys.argv[2:])) or [2, 5, 8]):
        print(*result, sep=",", flush=True)
