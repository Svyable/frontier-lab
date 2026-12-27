from adapter import certified_label
from itertools import product

for scores,k,depth in [([6,0],1,4),([0,6],1,4),([0,7],1,4),([2,0,0],1,6),
                       ([-1,-1],0,4),([0],3,4),([1,0,0],1,6)]:
    r = k*(3 if depth==4 else 1)
    labels = {max(range(len(scores)),key=lambda i: u[i])
              for u in product(*(range(x-r,x+r+1) for x in scores))}
    expected = next(iter(labels)) if len(labels)==1 else None
    assert certified_label(scores,k,depth) == expected
    print(scores,k,depth,expected)
for bad in [[], [1.5], [False]]:
    try: certified_label(bad,1,4)
    except ValueError: pass
    else: raise AssertionError('invalid scores')

from adapter import first_certified

def lazy():
    yield 4, [6,0]
    raise AssertionError('read beyond exit')

assert first_certified(lazy(),1) == (4,0)
assert first_certified([(4,[0,6]), (6,[0,4])],1) == (6,1)
assert first_certified([(4,[0,0]), (6,[0,2])],1) is None
try: first_certified([(4,[0,0]),(6,[1])],1)
except ValueError: pass
else: raise AssertionError('changed label space')

from adapter import cost_decision
assert cost_decision([6,0],1,4,8,2,1,5)==(7,None)
assert cost_decision([6,0],1,4,7,2,1,5)==(7,0)
assert cost_decision([0,6],1,4,0,2,1,5)==(7,None)
assert cost_decision([0,7],1,4,4,2,5,1)==(4,1)

from adapter import expected_decision
from fractions import Fraction
assert cost_decision([6,0],1,4,4,1,0,10)==(4,0)
assert expected_decision([6,0],1,4,4,1,0,10,8,1)==(Fraction(19,9),None)
assert expected_decision([6,0],1,4,4,1,0,10,7,3)==(4,0)
assert expected_decision([0,6],1,4,0,1,0,10,0,1)==(11,None)
try: expected_decision([0,6],1,4,0,1,0,10,0,0)
except ValueError: pass
else: raise AssertionError("empty law")
