"""Offline synthetic recursion pilot; no model calls, network, or execution.
Keep this evaluator outside the agent workspace. Python 3.10+.
"""
import argparse
import json
import random
from pathlib import Path


def fixture(kind, seed):
    rng = random.Random(seed)
    if kind == "independent":
        return {"task": "Sum integer values by group; output a JSON object mapping each group to its total.",
                "records": [{"group": rng.choice("ABCDE"), "value": rng.randint(-30, 50)}
                            for _ in range(120)]}
    if kind == "coupled":
        # Ordered IDs guarantee a DAG; input order is intentionally shuffled.
        nodes = [{"id": str(i), "weight": rng.randint(1, 15),
                  "parents": rng.sample([str(j) for j in range(i)], rng.randint(0, min(i, 3)))}
                 for i in range(24)]
        rng.shuffle(nodes)
        return {"task": "For each node, output its weight plus the largest cumulative parent weight, or its own weight if no parents. Output a JSON object keyed by node ID.",
                "nodes": nodes}
    if kind == "trivial":
        return {"task": "Output a JSON object with key 'total' equal to the sum of the values.",
                "values": [rng.randint(-20, 20) for _ in range(5)]}
    raise ValueError("unknown task family")


def oracle(kind, data):
    if kind == "independent":
        totals = {}
        for row in data["records"]:
            group = row["group"]
            totals[group] = totals.get(group, 0) + row["value"]
        return totals
    if kind == "coupled":
        totals = {}
        for node in sorted(data["nodes"], key=lambda n: int(n["id"])):
            totals[node["id"]] = node["weight"] + max(
                (totals[p] for p in node["parents"]), default=0)
        return totals
    if kind == "trivial":
        return {"total": sum(data["values"])}
    raise ValueError("unknown task family")


def score(kind, seed, answer):
    expected = oracle(kind, fixture(kind, seed))
    valid = isinstance(answer, dict) and all(type(v) is int for v in answer.values())
    correct = sum(valid and k in answer and answer[k] == v for k, v in expected.items())
    return {"exact_pass": bool(valid and answer == expected),
            "correct_fields": correct, "expected_fields": len(expected),
            "valid_integer_object": valid}


def self_test():
    for kind in ("independent", "coupled", "trivial"):
        for seed in (0, 1, 42):
            data = fixture(kind, seed)
            expected = oracle(kind, data)
            assert data == fixture(kind, seed)
            assert score(kind, seed, expected)["exact_pass"]
            wrong = dict(expected)
            key = next(iter(wrong))
            wrong[key] += 1
            assert not score(kind, seed, wrong)["exact_pass"]
            wrong = dict(expected, unexpected=0)
            assert not score(kind, seed, wrong)["exact_pass"]
            wrong = dict(expected)
            wrong[key] = float(expected[key])
            assert not score(kind, seed, wrong)["exact_pass"]
            assert not score(kind, seed, None)["exact_pass"]
    assert oracle("coupled", {"nodes": [
        {"id": "2", "weight": 3, "parents": ["0", "1"]},
        {"id": "0", "weight": 4, "parents": []},
        {"id": "1", "weight": 5, "parents": ["0"]},
    ]}) == {"0": 4, "1": 9, "2": 12}
    assert oracle("independent", {"records": [
        {"group": "A", "value": 4}, {"group": "A", "value": -6}
    ]}) == {"A": -2}
    assert oracle("trivial", {"values": [1, -4, 2]}) == {"total": -1}
    print("Evaluator self-tests passed (not agent performance).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("emit", "score", "self-test"))
    parser.add_argument("--kind", choices=("independent", "coupled", "trivial"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--answer", type=Path)
    args = parser.parse_args()
    if args.mode == "self-test":
        self_test()
        return
    if args.kind is None or args.seed is None:
        parser.error("emit and score require --kind and --seed")
    if args.mode == "emit":
        result = fixture(args.kind, args.seed)
    else:
        if args.answer is None:
            parser.error("score requires --answer")
        try:
            # Reject duplicate object keys and non-standard numeric constants.
            def unique_pairs(pairs):
                out = {}
                for key, value in pairs:
                    if key in out:
                        raise ValueError("duplicate key")
                    out[key] = value
                return out

            def reject_constant(value):
                raise ValueError(value)

            with args.answer.open("rb") as handle:
                raw = handle.read(65537)
            if len(raw) > 65536:
                raise ValueError("answer exceeds 64 KiB")
            answer = json.loads(raw, object_pairs_hook=unique_pairs,
                                parse_constant=reject_constant)
        except (OSError, ValueError, RecursionError):
            answer = None
        result = score(args.kind, args.seed, answer)
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
