"""Check replay completeness and print comparable aggregate measurements."""
import json
from math import isfinite
from pathlib import Path
from statistics import mean, median
from halt import POLICIES, REPEATS
from model import CONFIGS, STEPS


def read(name):
    return [json.loads(line) for line in Path(name+".jsonl").read_text().splitlines()]


def report():
    runs = read("halting")
    assert [r["seed"] for r in runs] == [s for w,s in CONFIGS if w == 48]
    for run in runs:
        assert set(run["scores"]) == set(POLICIES)
        assert run["rows"] == 6144 and run["timed_rows"] == 768
    print("policy,accuracy_pct,bpb,ms_per_768,speedup_vs_8")
    for p in POLICIES:
        rows = [r["scores"][p] for r in runs]
        for r in rows:
            assert len(r["ms"]) == REPEATS and all(0 < x < 60000 for x in r["ms"])
            assert 0 <= r["accuracy"] <= 1 and isfinite(r["bpb"]) and r["bpb"] > 0
        print(p, "%.3f"%mean(100*r["accuracy"] for r in rows),
              "%.5f"%mean(r["bpb"] for r in rows),
              "%.2f"%median(median(r["ms"]) for r in rows),
              "%.3f"%median(r["speedup"] for r in rows), sep=",")
    results = read("archives")
    assert [r["width"] for r in results] == [24, 48, 72, 48]
    print("width,parameters,direct,adaptive,saving_pct,final_fp32_bpb,final_int8_bpb")
    for i, r in enumerate(results):
        assert r["checkpoints"] == ([[11, s] for s in STEPS] if i < 3 else
                                    [[s,512] for s in (11,29,47)])
        sizes = r["sizes"]
        assert 0 < sizes["adaptive"] == min(sizes.values())
        assert sizes["direct"] == min(sizes[k] for k in ("raw","brotli","zlib","separate","interleaved"))
        assert len(r["quality"]) == 3
        for q in r["quality"]:
            for k in ("fp32", "int8"):
                assert len(q[k]) == 4
                assert all(isfinite(b) and b > 0 and 0 <= a <= 1 for b,a in q[k])
        print(r["width"], r["parameters"], sizes["direct"], sizes["adaptive"],
              "%.3f"%(100*(1-sizes["adaptive"]/sizes["direct"])),
              *["%.5f"%mean(b for b,_ in q[k]) for k in ("fp32","int8")], sep=",")


if __name__ == "__main__":
    report()
