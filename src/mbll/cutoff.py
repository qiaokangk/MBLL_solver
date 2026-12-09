"""Inverse-flux cutoffs for oscillator and retained kinetic-LL states."""
from math import gcd, ceil
from .validation import integer, number


def scaled_basis_size(p, q, *, minimum, flux_scale):
    """max(minimum, ceil(flux_scale*q/|p|)) for a nonzero reduced flux."""
    p, q = integer(p, 'p'), integer(q, 'q', 1)
    minimum = integer(minimum, 'minimum basis count', 1)
    scale = number(flux_scale, 'basis flux_scale')
    if scale < 0:
        raise ValueError('basis flux_scale must be nonnegative')
    if p == 0 or gcd(abs(p), q) != 1:
        raise ValueError('Basis scaling needs a nonzero reduced flux p/q')
    return max(minimum, ceil(scale*q/abs(p)))


def scaled_n_levels(p, q, *, reference_levels=200, reference_q=3):
    """Keep N_ref above |phi|=1/q_ref, grow as 1/|phi| below it.

    N_Fock = max(N_ref, ceil(N_ref*q/(q_ref*|p|))). At fixed numerator this
    is proportional to q in weak fields. The estimate follows the scalar
    cyclotron spacing proportional to |B|; potential strength, kinetic model
    and requested states still require independent cutoff convergence tests.
    """
    p, q = integer(p, 'p'), integer(q, 'q', 1)
    n = integer(reference_levels, 'reference_levels', 1)
    q_ref = integer(reference_q, 'reference_q', 1)
    if p == 0 or gcd(abs(p), q) != 1:
        raise ValueError('Fock cutoff needs a nonzero reduced flux p/q')
    denominator = q_ref*abs(p)
    return max(n, (n*q+denominator-1)//denominator)
