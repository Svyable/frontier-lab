"""Second pass: choose each baseline on dev, then evaluate on untouched suffixes."""
from collections import defaultdict
from math import log2
from pathlib import Path
import sys
from run import books, compile_bank, TRAIN, mix

ARMS = ("pool", "static4", "share4", "slow4")
SCALES = (0.5, 1, 2, 4, 8, 16)
DEPTHS = range(3, 9)
START = 130000
N = 16384


def layers(bank, history, y, scale):
    p = 1/256
    for k in range(9):
        if k <= len(history):
            row = bank.get(history[len(history)-k:])
            if row:
                counts, types, total = row
                escape = scale*types
                p = (counts.get(y, 0) + escape*p)/(total-types+escape)
        if k in DEPTHS:
            yield p


def losses(banks, data, scale):
    direct = [[.25]*4 for _ in DEPTHS]
    slow = [[.25]*4 for _ in DEPTHS]
    for i, y in enumerate(data):
        h = data[max(0, i-8):i]
        for j, ps in enumerate(zip(*(layers(b, h, y, scale) for b in banks))):
            fast_p, direct[j] = mix(direct[j], ps, 1/256)
            slow_p, posterior = mix(slow[j], ps, 0)
            slow[j] = [(63*w + r)/64 for w, r in zip(slow[j], posterior)]
            yield DEPTHS[j], (ps[-1], sum(ps)/4, fast_p, slow_p)


def evaluate(banks, data, scales):
    for scale in scales:
        totals = defaultdict(float)
        for depth, probs in losses(banks, data, scale):
            for arm, p in zip(ARMS, probs):
                totals[arm, depth] -= log2(p)
        for (arm, depth), total in totals.items():
            yield (arm, depth, scale), total/len(data)


def main(root):
    texts = list(books(root))
    train = [t[:TRAIN] for t in texts[:3]]
    banks = [compile_bank([t], 8) for t in train] + [compile_bank(train, 8)]
    dev = defaultdict(float)
    for text in texts[:3]:
        for key, loss in evaluate(banks, text[TRAIN:96000], SCALES):
            dev[key] += loss/3
    chosen = [min((k for k in dev if k[0] == arm), key=dev.get) for arm in ARMS]
    print("stream,arm,depth,scale,dev_bpb,test_bpb", flush=True)
    test = [text[START:START+N] for text in texts]
    assert all(len(data) == N for data in test)
    streams = dict(zip(("Alice", "Pride", "Holmes", "Tale"), test))
    for length in (64, 1024):
        streams["switch"+str(length)] = b"".join(
            t[j:j+length] for j in range(0, N, length) for t in test[:3])
    for name, data in streams.items():
        scores = dict(evaluate(banks, data, sorted({k[2] for k in chosen})))
        for key in chosen:
            print(name, *key, f"{dev[key]:.6f}", f"{scores[key]:.6f}", sep=",", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
