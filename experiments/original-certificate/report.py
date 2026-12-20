import json
import math
from pathlib import Path
from statistics import median
from bench import POLICIES, REPS, SEEDS, BATCH, TIMED
from envelope import PAD, SCALE


def report(rows):
    assert [r["seed"] for r in rows] == list(SEEDS)
    for r in rows:
        assert r["n"] == 6144 and r["timed"] == BATCH*TIMED
        assert r["counts"]["valid"] == r["n"]
        assert 0 < r["exits"]["strict"] <= r["counts"]["contract"] <= r["n"]
        assert r["exits"]["strict"] <= r["exits"]["proxy"] <= r["n"]
        assert max(r["max_roundoff"]) <= PAD/SCALE
        for p in POLICIES:
            assert len(r["ms"][p]) == REPS
            assert all(math.isfinite(ms) and ms > 0 for ms in r["ms"][p])
            if p in ("strict","proxy","checked14"):
                assert r["stats"][p] == r["stats"]["dense8"]
    n = sum(r["n"] for r in rows)
    print("policy,hits,accuracy_pct,changed,skipped_blocks,ms,vs_dense8,vs_checked14")
    for p in POLICIES:
        hits, changed = [sum(r["stats"][p][k] for r in rows) for k in ("hits","changed")]
        exits = sum(r["exits"].get("strict" if p=="random" else p,0) for r in rows)
        if p == "fixed7":
            exits = n
        ms = median(median(r["ms"][p]) for r in rows)
        ratios = [median(median(r["ms"][q])/median(r["ms"][p]) for r in rows)
                  for q in ("dense8","checked14")]
        print(p,hits,round(100*hits/n,4),changed,exits,round(ms,3),
              *(round(v,4) for v in ratios),sep=",")
    print("Counts", {k:sum(r["counts"][k] for r in rows) for k in rows[0]["counts"]})
    print("Max query step ratio",max(r["max_ratio"] for r in rows))
    print("Max numerical discrepancies",list(map(max,zip(*(r["max_roundoff"] for r in rows)))))


if __name__ == "__main__":
    report([json.loads(line) for line in Path("measurements.jsonl").read_text().splitlines()])
