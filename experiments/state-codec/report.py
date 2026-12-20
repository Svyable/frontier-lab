import json
import math
from pathlib import Path
from statistics import mean, median
from bench import POLICIES, SEEDS, REPEATS, BATCH, TIMED
from codec import LIMIT, FINAL


def report(runs):
    assert [r["seed"] for r in runs] == list(SEEDS)
    for run in runs:
        assert run["timed"] == TIMED*BATCH and run["n"] == 6144
        assert set(run["scores"]) == set(run["ms"]) == set(POLICIES)
        for p, row in run["scores"].items():
            assert len(run["ms"][p]) == REPEATS and all(0 < t < 60000 for t in run["ms"][p])
            assert all(math.isfinite(t) for t in row.values())
            assert 0 <= row["accuracy"] <= 1 and 0 < row["bpb"]
            if "_" in p:
                active = run["n"] if p.startswith("full") else run["n"]//2
                assert row["exact"] + row["half"] + row["byte"] == active
                assert row["max_local"] <= LIMIT
        for route in ("full", "exit"):
            a, b = [run["scores"][route+"_"+p] for p in ("settle", "shuffle")]
            for k in ("bytes", "exact", "half", "byte"):
                assert a[k] == b[k]
        checked = run["scores"]["exit_checked"]
        assert checked["max8"] <= FINAL and checked["flip8"] == 0
    print("policy,accuracy_pct,bpb,ms,speed_vs_8,bytes,flip8_pct,exact_pct,max_local_pct,mean_logit_pct")
    for p in POLICIES:
        rows = [r["scores"][p] for r in runs]
        def avg(k):
            return mean(r[k] for r in rows)
        elapsed = median(median(r["ms"][p]) for r in runs)
        speed = median(median(r["ms"]["fixed8"])/median(r["ms"][p]) for r in runs)
        extra = ["", "", ""]
        if "_" in p:
            extra = [100*avg("exact")/(avg("exact")+avg("half")+avg("byte")),
                     100*max(r["max_local"] for r in rows), 100*avg("mean_logit")]
        fields = [100*avg("accuracy"), avg("bpb"), elapsed, speed, avg("bytes") if "_" in p else "",
                  100*avg("flip8"), *extra]
        print(p, *[round(v, 5) if v != "" else "" for v in fields], sep=",")
    print("peak RSS in KiB", runs[0]["memory"])
    print("checked replacements", sum(r["scores"]["exit_checked"]["replaced"] for r in runs))


if __name__ == "__main__":
    report([json.loads(s) for s in Path("measurements.jsonl").read_text().splitlines()])
