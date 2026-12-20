import json
import math
from pathlib import Path
from statistics import median
from bench import CAPS, MAIN, POLICIES, REPEATS, SEEDS


def report(rows):
    assert [r["seed"] for r in rows] == list(SEEDS)
    n = sum(r["n"] for r in rows)
    for r in rows:
        assert r["n"] == 6144 and r["timed"] == 384
        a = r["results"]
        assert a["original8"] == a["checked14"] == a["resume8"]
        assert a["certified"] == a[f"cert_{MAIN}"]
        assert a["certified"]["stops"] == a["random"]["stops"]
        assert a["certified"]["hits"] == a["bounded8"]["hits"]
        for p in POLICIES:
            assert len(r["ms"][p]) == REPEATS
            assert all(math.isfinite(t) and t > 0 for t in r["ms"][p])
        for row in a.values():
            assert sum(row["stops"]) == r["n"]
            assert 0 <= row["hits"] <= r["n"] and 0 <= row["changed"] <= r["n"]
    print("policy,accuracy_pct,changed_vs_original,stops4,stops6,stops8,mean_depth,ms,vs_original8,vs_bounded8,vs_checked14")
    for p in [*POLICIES, *(f"cert_{k}" for k in CAPS)]:
        entries = [r["results"][p] for r in rows]
        hits, changed = (sum(t[key] for t in entries) for key in ("hits", "changed"))
        stops = [sum(col) for col in zip(*(a["stops"] for a in entries))]
        depth = 14 if p == "checked14" else sum(i*d for i,d in zip(stops,(4,6,8)))/n
        timing = []
        if p in POLICIES:
            timing.append(median(median(r["ms"][p]) for r in rows))
            for ref in ("original8", "bounded8", "checked14"):
                timing.append(median(median(r["ms"][ref])/median(r["ms"][p]) for r in rows))
        print(p, round(100*hits/n, 5), changed, *stops, round(depth,4),
              *(round(v, 4) for v in timing), sep=",")
    print("Naive accepted/errors", *(sum(r["naive"][k] for r in rows) for k in ("accepted", "wrong")))
    print("Random vs bounded disagreements", sum(r["results"]["random_vs_bounded"]["changed"] for r in rows))


if __name__ == "__main__":
    report([json.loads(line) for line in Path("measurements.jsonl").read_text().splitlines()])
