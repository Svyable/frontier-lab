"""Reference checker for a single post-clipping integer score row. No tensor math."""
import json
from pathlib import Path
import subprocess

def certified_label(scores, k, depth):
    if hasattr(scores, "tolist"):
        scores = scores.tolist()
    if not isinstance(scores, (list,tuple)) or not scores or any(type(x) is not int for x in scores):
        raise ValueError("expected one nonempty integer row")
    if type(k) is not int or k < 0 or type(depth) is not int or depth not in (4,6):
        raise ValueError("invalid cap or checkpoint")
    data = json.dumps(dict(scores=scores,k=k,depth=depth))
    p = subprocess.run(['lean','--run','Main.lean'], cwd=Path(__file__).parent,
                       input=data+'\n', text=True, capture_output=True, check=True)
    answer = p.stdout.strip()
    return None if answer == 'continue' else int(answer)
