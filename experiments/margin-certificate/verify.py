"""Compile the actual module and audit the transitive axioms of public results."""
import re
import subprocess
from pathlib import Path

source = Path("Margin.lean").read_text()
assert not re.search(r"\b(sorry|admit|axiom|native_decide)\b", source)
result = subprocess.run(["lean", "-DwarningAsError=true", "Margin.lean"],
                        text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
print(result.stdout)
result.check_returncode()
expected = {"contraction", "runnerUp", "dispatch", "boundary", "sharp", "unboundedSuffix"}
found = set()
for line in result.stdout.splitlines():
    match = re.fullmatch(r"'Margin\.(\w+)' (?:does not depend on any axioms|depends on axioms: \[(.*)\])", line)
    assert match, line
    found.add(match[1])
    if match[2]:
        assert set(match[2].split(", ")) <= {"propext", "Classical.choice", "Quot.sound"}
assert found == expected
