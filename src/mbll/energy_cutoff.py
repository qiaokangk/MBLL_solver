"""Choose oscillator counts from the kinetic operator at one signed flux."""

from dataclasses import dataclass
from math import comb, factorial
import numpy as np
from scipy.linalg import eigh
from .fock_basis import FockBasis
from .kinetic import normal_coefficients, oscillator_matrix


@dataclass(frozen=True)
class EnergyWindow:
    low: float | None
    high: float | None
    padding: float
    tolerance: float
    tail_weight: float
    max_levels: int


def _square(terms):
    """Normal-order the exact square before truncating the oscillator space."""
    result = {}
    for (r, s), left in terms.items():
        for (u, v), right in terms.items():
            product = left @ right
            for k in range(min(s, u) + 1):
                key = r + u - k, s + v - k
                factor = comb(s, k) * comb(u, k) * factorial(k)
                result[key] = result.get(key, 0) + factor * product
    return {key: c for key, c in result.items() if np.any(c)}


def _positive_tail(terms, limit):
    """Certify positivity on the subspace n >= N, including all higher n.

    Normalize the degree-d operator on both sides by n^(-d/4). Its leading
    part tends to a block Toeplitz operator with angular symbol L(theta).
    A Lipschitz bound between angular samples bounds its minimum eigenvalue.
    The sum of weighted-shift norms bounds the remaining finite-n errors.
    """
    terms = {k: v for k, v in terms.items() if np.any(v)}
    if not terms:
        return None
    degree = max(r + s for r, s in terms)
    if degree == 0:
        return 1 if np.linalg.eigvalsh(terms[0, 0]).min() > 0 else None
    shifts = {}
    magnitudes = []
    for (r, s), c in terms.items():
        magnitudes.append((r + s, float(np.linalg.norm(c, 2))))
        if r + s == degree:
            shifts[r - s] = shifts.get(r - s, 0) + c
    samples = max(128, 32 * degree)
    theta = np.arange(samples) * (2 * np.pi / samples)
    symbol = sum(np.exp(1j * k * theta)[:, None, None] * c for k, c in shifts.items())
    lipschitz = sum(abs(k) * np.linalg.norm(c, 2) for k, c in shifts.items())
    floor = float(np.linalg.eigvalsh(symbol).min() - lipschitz * np.pi / samples)
    if floor <= 0:
        return None

    def positive(n):
        # For a hop m <- n the relative changes of oscillator factors and
        # endpoint weights are bounded using min(m,n) >= n_min and |m-n| <= d.
        ratio = 2 * degree / n
        relative_error = max((1 + ratio) ** (degree / 2) - 1, 1 - (1 - ratio) ** (degree / 2))
        remainder = sum(
            norm
            * (
                relative_error
                if order == degree
                else (1 + ratio) ** (order / 2) / n ** ((degree - order) / 2)
            )
            for order, norm in magnitudes
        )
        return remainder < floor

    lo, hi = 2 * degree, limit
    if hi <= lo or not positive(hi):
        return None
    while hi - lo > 1:
        n = (lo + hi) // 2
        if positive(n):
            hi = n
        else:
            lo = n
    return hi


def _tail_start(coeffs, low, high, limit):
    """Outside the retained indices, exclude the target using T, -T, or T²."""
    eye = np.eye(next(iter(coeffs.values())).shape[0])

    def shifted(terms, offset, sign=1):
        result = {key: sign * c for key, c in terms.items()}
        result[0, 0] = result.get((0, 0), 0) + offset * eye
        return result

    candidates = []
    if high is not None:
        candidates.append(shifted(coeffs, -high))
    if low is not None:
        candidates.append(shifted(coeffs, low, -1))
    if low is not None and high is not None:
        middle = (low + high) / 2
        candidates.append(shifted(_square(shifted(coeffs, -middle)), -(((high - low) / 2) ** 2)))
    certified = [_positive_tail(test, limit) for test in candidates]
    valid = [n for n in certified if n is not None]
    if not valid:
        raise ValueError(
            'Cannot bound the kinetic tail in this energy window within max_probe_levels. '
            'Check boundedness for a one-sided window, increase the probe limit, '
            'or use a scaled cutoff with an explicit convergence study.'
        )
    return min(valid)


def select_levels(model, geometry, offsets, settings, minimum, dimension_limit):
    """Check nested kinetic spectra and oscillator support at the actual field."""
    coeffs = normal_coefficients(model.kinetic, geometry)
    if not coeffs:
        coeffs = {(0, 0): np.zeros((model.n_components, model.n_components))}
    limit = min(
        settings.max_levels, (dimension_limit // abs(geometry.p) - sum(offsets)) // model.n_components
    )
    low = None if settings.low is None else settings.low - settings.padding
    high = None if settings.high is None else settings.high + settings.padding
    # Disconnected kinetic components may have opposite curvature or different
    # polynomial degrees. Their tail certificates are independent.
    from scipy.sparse.csgraph import connected_components

    adjacency = np.logical_or.reduce([np.abs(c) > 0 for c in coeffs.values()])
    groups, labels = connected_components(adjacency, directed=False)
    starts = []
    for group in range(groups):
        indices = np.flatnonzero(labels == group)
        terms = {key: c[np.ix_(indices, indices)] for key, c in coeffs.items()}
        starts.append(_tail_start(terms, low, high, limit))
    coarse = max(minimum, max(starts), 8)
    bounds = (
        -np.inf if low is None else low - settings.tolerance,
        np.inf if high is None else high + settings.tolerance,
    )

    def probe(n):
        basis = FockBasis(tuple(n + off for off in offsets))
        h = basis.restrict(oscillator_matrix(coeffs, basis.maximum, model.n_components))
        return (*eigh(h, subset_by_value=bounds, driver='evr', check_finite=False), basis)

    if coarse >= limit:
        raise ValueError('Kinetic window needs a larger max_probe_levels or solver.max_dimension.')
    values, _, _ = probe(coarse)
    while coarse < limit:
        fine = min(limit, coarse + max(8, (coarse + 2) // 3))
        enlarged, vectors, basis = probe(fine)
        # Spectral norm bounds the tail of every linear combination, including
        # arbitrarily rotated degenerate eigenvectors. Check each component's edge.
        tail = vectors[basis.edge_mask(fine - coarse)]
        weight = float(np.linalg.norm(tail, 2) ** 2) if tail.size else 0.0
        error = (
            float(np.max(np.abs(values - enlarged), initial=0.0))
            if len(values) == len(enlarged)
            else np.inf
        )
        if error <= settings.tolerance and weight <= settings.tail_weight:
            return coarse, dict(
                probe_levels=fine,
                kinetic_states=len(enlarged),
                tail_weight=weight,
                kinetic_error_eV=error,
            )
        coarse, values = fine, enlarged
    raise ValueError(
        'Kinetic LLs did not converge within the probe limit. Increase max_probe_levels '
        'or solver.max_dimension for this field.'
    )
