"""Match component cutoffs analytically, with an optional kinetic-probe fallback."""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.linalg import eigh
from .fock_basis import FockBasis
from .kinetic import normal_coefficients, oscillator_matrix
from .validation import integer, number, window


@dataclass(frozen=True)
class BoundaryFilter:
    method: str = 'analytic'
    energy_window: tuple[float, float] | None = None
    probe_levels: int | None = None
    boundary_levels: int | None = None
    max_boundary_weight: float | None = None

    def __post_init__(self):
        if self.method not in ('analytic', 'probe'):
            raise ValueError('basis.boundary_filter.method must be analytic or probe')
        if self.method == 'analytic':
            return
        window(self.energy_window, 'basis.boundary_filter.energy_window_eV')
        integer(self.probe_levels, 'basis.boundary_filter.probe_levels', 1)
        integer(self.boundary_levels, 'basis.boundary_filter.boundary_levels', 1)
        weight = number(self.max_boundary_weight, 'basis.boundary_filter.max_boundary_weight')
        if not 0 < weight < 1:
            raise ValueError('basis.boundary_filter.max_boundary_weight must lie between 0 and 1')


def ladder_offsets(coefficients, n_components):
    """Infer d[row]-d[column]=creation-annihilation from leading off-diagonal terms.

    Constant momentum-center terms do not enter the leading-order relations.
    Mixed ladder shifts or inconsistent cycles require numerical calibration.
    """
    graph = [[] for _ in range(n_components)]
    for row in range(n_components):
        for column in range(row+1, n_components):
            terms = [(r, s, abs(value[row, column])) for (r, s), value in coefficients.items()
                     if r+s and value[row, column] != 0]
            if not terms:
                continue
            degree = max(r+s for r, s, _ in terms)
            leading = [(r-s, value) for r, s, value in terms if r+s == degree]
            scale = max(value for _, value in leading)
            shifts = {shift for shift, value in leading if value > 64*np.finfo(float).eps*scale}
            if len(shifts) != 1:
                return None
            shift = shifts.pop()
            graph[column].append((row, shift))
            graph[row].append((column, -shift))
    offsets = [None]*n_components
    for seed in range(n_components):
        if offsets[seed] is not None:
            continue
        offsets[seed] = 0
        component, pending = [], [seed]
        while pending:
            column = pending.pop()
            component.append(column)
            for row, shift in graph[column]:
                target = offsets[column]+shift
                if offsets[row] is None:
                    offsets[row] = target
                    pending.append(row)
                elif offsets[row] != target:
                    return None
        minimum = min(offsets[i] for i in component)
        for i in component:
            offsets[i] -= minimum
    return tuple(offsets)


def _probe(coefficients, levels, settings):
    basis = FockBasis(levels)
    h = basis.restrict(oscillator_matrix(coefficients, basis.maximum, basis.n_components))
    lo, hi = settings.energy_window
    energies, vectors = eigh(h, subset_by_value=(np.nextafter(lo, -np.inf), hi), driver='evr')
    edge = basis.edge_mask(settings.boundary_levels)
    weights = []
    tolerance = 64*np.finfo(float).eps*max(1., float(np.linalg.norm(h, ord=np.inf)))
    first = 0
    while first < len(energies):
        last = first+1
        while last < len(energies) and energies[last]-energies[first] <= tolerance:
            last += 1
        tail = vectors[edge, first:last]
        # Eigenvalues of this restricted projector are independent of the
        # arbitrary eigenvectors returned inside a degenerate kinetic level.
        weights.extend(np.linalg.eigvalsh(tail.conj().T @ tail).real.tolist())
        first = last
    weights = np.maximum(0., np.asarray(weights))
    bad = weights > settings.max_boundary_weight
    return dict(edge_states=int(np.count_nonzero(bad)),
                excess=float(np.sum(weights[bad]-settings.max_boundary_weight)),
                maximum_weight=float(weights.max(initial=0.)), states=len(energies))


def _search(coefficients, n_components, levels, settings, initial):
    offsets = tuple(initial)
    result = _probe(coefficients, np.asarray(offsets)+levels, settings)
    degree = max((r+s for r, s in coefficients), default=0)
    span = max(1, degree)*max(0, n_components-1)
    for _ in range(n_components*span):
        if not result['edge_states']:
            break
        best = None
        for component in range(n_components):
            candidate = list(offsets)
            candidate[component] += 1
            if max(candidate) > span:
                continue
            checked = _probe(coefficients, np.asarray(candidate)+levels, settings)
            improves = (checked['edge_states'] < result['edge_states'] or
                        (checked['edge_states'] == result['edge_states'] and
                         checked['excess'] < result['excess']-1e-10*max(1., result['excess'])))
            if improves:
                key = (checked['edge_states'], checked['excess'], sum(candidate), tuple(candidate))
                if best is None or key < best[0]:
                    best = key, tuple(candidate), checked
        if best is None:
            break
        _, offsets, result = best
    return offsets, result


@lru_cache(maxsize=128)
def _calibrate(coefficient_key, n_components, production_n_ll, settings):
    coefficients = {(r, s): np.asarray(values).reshape(n_components, n_components)
                    for r, s, values in coefficient_key}
    inferred = ladder_offsets(coefficients, n_components)
    levels = min(production_n_ll, max(settings.probe_levels, settings.boundary_levels+1))
    if levels <= settings.boundary_levels:
        raise ValueError('The Fock count must exceed basis.boundary_filter.boundary_levels')
    attempts = []
    while True:
        if inferred is None:
            offsets, result = _search(coefficients, n_components, levels, settings, (0,)*n_components)
            method = 'kinetic probe search'
        else:
            offsets = inferred
            result = _probe(coefficients, np.asarray(offsets)+levels, settings)
            method = 'leading ladder shifts'
        attempts.append(dict(probe_levels=levels, offsets=list(offsets), **result))
        if not result['edge_states']:
            larger = min(2*levels, production_n_ll)
            if larger > levels:
                check = _probe(coefficients, np.asarray(offsets)+larger, settings)
                attempts.append(dict(probe_levels=larger, offsets=list(offsets), **check))
                if check['edge_states']:
                    levels = larger
                    continue
            return dict(offsets=offsets, method=method, attempts=attempts)
        if levels == production_n_ll:
            # A leading-order relation can fail for a more general kinetic
            # polynomial. Try bounded component increments before giving up.
            if inferred is not None:
                offsets, result = _search(coefficients, n_components, levels, settings, inferred)
                attempts.append(dict(probe_levels=levels, offsets=list(offsets), **result))
                if not result['edge_states']:
                    return dict(offsets=offsets, method='kinetic probe search', attempts=attempts)
            raise ValueError('Fock boundary calibration found cutoff states in energy_window_eV. '
                             'Increase basis.n_ll or c_ll, or revise the probe window. '
                             'Component increments did not resolve the selected window.')
        levels = min(2*levels, production_n_ll)


def calibrate_boundary(kinetic, geometry, production_n_ll, settings):
    coefficients = normal_coefficients(kinetic, geometry)
    if settings.method == 'analytic':
        offsets = ladder_offsets(coefficients, kinetic.n_components)
        if offsets is None:
            raise ValueError('The kinetic ladder shifts do not determine consistent component cutoffs. '
                             'Use basis.boundary_filter.method="probe" with an explicit test window.')
        return dict(offsets=offsets, method='analytic ladder matching', attempts=[],
                    reference_flux=(geometry.p, geometry.q))
    key = tuple((r, s, tuple(value.ravel())) for (r, s), value in sorted(coefficients.items()))
    result = _calibrate(key, kinetic.n_components, production_n_ll, settings)
    return dict(result, reference_flux=(geometry.p, geometry.q))
