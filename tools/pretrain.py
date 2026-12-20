"""Rebuild the Atlas metadata from a local pretrain-index commit (PyYAML)."""
import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
KINDS = {"techniques": "Technique", "labs": "Lab", "recipes": "Recipe",
         "playbooks": "Playbook", "open-problems": "Open problem"}


def snapshot(repo):
    def git(*args):
        return subprocess.check_output(["git", "-C", repo, *args]).decode()

    revision = git("rev-parse", "HEAD").strip()
    if not git("show", revision + ":LICENSE").startswith("CC0 1.0 Universal"):
        raise ValueError("Review changed upstream license")
    records = []
    paths = git("ls-tree", "-r", "--name-only", revision, "--", *KINDS)
    for path in paths.splitlines():
        if not path.endswith(".md") or path == "labs/README.md":
            continue
        text = git("show", revision + ":" + path)
        start, header, _ = text.partition("\n---")
        if not start.startswith("---\n") or not header:
            raise ValueError(path)
        row = yaml.safe_load(start[4:])
        kind = "Model" if "lab" in row else KINDS[path.split("/")[0]]
        record = dict(id=row["id"], name=row.get("name") or row["title"],
                      kind=kind, path=path)
        for field in ("category", "aliases", "modalities", "optimizes", "evidence_tier",
                      "scale_regimes", "symptoms_addressed", "symptoms", "edges"):
            if row.get(field):
                record[field] = row[field]
        if "scale_regime" in row:
            record["scale_regimes"] = [row["scale_regime"]]
        if "target_scale_regimes" in row:
            record["scale_regimes"] = row["target_scale_regimes"]
        for key in ("techniques", "related_techniques", "signature_techniques"):
            if key in row:
                record["techniques"] = row[key]
        records.append(record)
    return dict(revision=revision, records=records)


if __name__ == "__main__":
    data = snapshot(sys.argv[1])
    output = ROOT / "docs/pretrain.json"
    lines = [json.dumps(row, ensure_ascii=False, separators=(",", ":"))
             for row in data["records"]]
    output.write_text('{"revision":"' + data["revision"] + '","records":[\n'
                      + ",\n".join(lines) + "\n]}\n", encoding="utf-8")
