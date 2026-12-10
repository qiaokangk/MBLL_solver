"""Flux-scaled oscillator cutoff for a reduced rational flux."""
from fractions import Fraction
from math import gcd, ceil
from .validation import integer, number


def scaled_n_ll(p, q, *, n_ll_min=200, c_ll=None):
    """Return max(n_ll_min, ceil(c_ll / |p/q|)). The default c_ll is n_ll_min/3."""
    p, q = integer(p, 'p'), integer(q, 'q', 1)
    n_ll_min = integer(n_ll_min, 'n_ll_min', 1)
    if p == 0 or gcd(abs(p), q) != 1:
        raise ValueError('Basis scaling needs a nonzero reduced flux p/q')
    c_ll = Fraction(n_ll_min, 3) if c_ll is None else number(c_ll, 'c_ll')
    if c_ll < 0:
        raise ValueError('c_ll must be nonnegative')
    return max(n_ll_min, ceil(c_ll*q/abs(p)))
