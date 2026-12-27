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
