"""Reference checker for a single post-clipping integer score row. No tensor math."""
import json
from pathlib import Path
import subprocess

def _query(scores, k, depth, costs=None):
    if hasattr(scores, "tolist"):
        scores = scores.tolist()
    if not isinstance(scores, (list,tuple)) or not scores or any(type(x) is not int for x in scores):
        raise ValueError("expected one nonempty integer row")
    if type(k) is not int or k < 0 or type(depth) is not int or depth not in (4,6):
        raise ValueError("invalid cap or checkpoint")
    data = json.dumps(dict(scores=scores,k=k,depth=depth,costs=costs))
    p = subprocess.run(['lean','--run','Main.lean'], cwd=Path(__file__).parent,
                       input=data+'\n', text=True, capture_output=True, check=True)
    return p.stdout.strip()


def cost_decision(scores,k,depth,exit_fee,advance,left,right):
    """Return worst cost and an optional immediate label for two continuation costs."""
    costs = [exit_fee,advance,left,right]
    if any(type(x) is not int or x<0 for x in costs):
        raise ValueError("expected nonnegative integral costs")
    cost,action = _query(scores,k,depth,costs).split()
    return int(cost), None if action=='continue' else int(action)


def certified_label(scores, k, depth):
    answer = _query(scores,k,depth)
    return None if answer == 'continue' else int(answer)


def first_certified(checkpoints, k):
    """Consume (depth, scores) lazily. Return (depth, label) or None."""
    last = 0
    width = None
    for depth, scores in checkpoints:
        if type(depth) is not int or depth <= last:
            raise ValueError("expected increasing depths")
        if width is not None and len(scores) != width:
            raise ValueError("label count changed")
        label = certified_label(scores, k, depth)
        if label is not None:
            return depth, label
        last, width = depth, len(scores)
    return None


def expected_decision(scores,k,depth,exit_fee,advance,left,right,left_mass,right_mass):
    """Exact minimum mean cost and optional label, using integer scenario weights."""
    from fractions import Fraction
    costs = [exit_fee,advance,left,right,left_mass,right_mass]
    if any(type(x) is not int or x<0 for x in costs) or left_mass+right_mass==0:
        raise ValueError("nonnegative integral costs and positive total mass required")
    num,den,action = _query(scores,k,depth,costs).split()
    return Fraction(int(num),int(den)), None if action=='continue' else int(action)


def robust_decision(scores,k,depth,exit_fee,advance,left,right,lo,hi,d):
    """Return optimal cost, immediate label and worst left probability if continuing."""
    from fractions import Fraction
    costs=[exit_fee,advance,left,right,lo,hi,d]
    if any(type(x) is not int or x<0 for x in costs) or not (0<d and lo<=hi<=d):
        raise ValueError("invalid costs or probability interval")
    num,den,worst,action = _query(scores,k,depth,costs).split()
    return (Fraction(int(num),int(den)),None if action=='continue' else int(action),
            Fraction(int(worst),int(den)))
