"""Paired audit at the pooled and slow-mixture dev settings."""
import random
from statistics import mean
from math import log2
from pathlib import Path
import sys
from confirm import START, N, losses
from run import books, compile_bank, TRAIN


def audit(banks, data):
    rows = list(losses(banks, data, 8))
    for depth in (7, 8):
        values = [(log2(ps[0]), log2(ps[-1])) for d, ps in rows if d == depth]
        diff = [a-b for a, b in values]
        blocks = [mean(diff[i:i+1024]) for i in range(0, len(data), 1024)]
        rng = random.Random(460)
        samples = sorted(mean(rng.choices(blocks, k=len(blocks))) for _ in range(2000))
        yield depth, [-mean(a for a, b in values), -mean(b for a, b in values),
                      mean(diff), samples[49], samples[1949]]


if __name__ == "__main__":
    texts = list(books(Path(sys.argv[1])))
    train = [t[:TRAIN] for t in texts[:3]]
    banks = [compile_bank([t], 8) for t in train] + [compile_bank(train, 8)]
    print("stream,depth,pool,slow4,delta,lo,hi")
    for name, text in zip(("Alice", "Pride", "Holmes", "Tale"), texts):
        for depth, values in audit(banks, text[START:START+N]):
            print(name, depth, *(f"{x:.6f}" for x in values), sep=",")
