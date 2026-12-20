"""Dyadic spectral upper bounds, evaluated once on the frozen weights."""
import numpy as np
import torch


def root_up(value, degree):
    lo, hi = 0, 1 << ((value.bit_length()+degree-1)//degree)
    while lo < hi:
        mid = (lo+hi)//2
        if mid**degree < value:
            lo = mid+1
        else:
            hi = mid
    return hi


def upper_float(n, scale):
    result = float(np.nextafter(n/scale, np.inf))
    num, den = result.as_integer_ratio()
    assert num*scale >= den*n
    return result


def integers(w):
    rows = w.detach().cpu().double().numpy()
    # All finite binary floats have power-of-two denominators.
    scale = max(x.as_integer_ratio()[1] for x in rows.flat)
    return np.array([[int(float(x)*scale) for x in row] for row in rows], dtype=object), scale


def spectral(w):
    a, scale = integers(w)
    if len(a) > a.shape[1]:
        a = a.T
    gram = a @ a.T
    for _ in range(3):
        gram = gram @ gram
    # ||a||_2^16 = spectral radius of (a a^T)^8 <= max absolute row sum.
    value = int(abs(gram).sum(axis=1).max())
    return upper_float(root_up(value, 16), scale)


def head_gain(w):
    a, scale = integers(w)
    return upper_float(root_up(int((a*a).sum(axis=1).max()), 2), scale)


def op(w):
    if w.ndim == 2:
        return spectral(w)
    return torch.tensor([spectral(x) for x in w], dtype=torch.float64)
