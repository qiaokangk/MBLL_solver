"""Magnetic reciprocal paths, meshes and reduced signed rational fluxes."""
from fractions import Fraction
from math import gcd, ceil
import numpy as np
from .validation import pair, int_pair, integer, number
from .geometry import validate_flux


def parse_path(text):
    if not isinstance(text, str):
        raise ValueError('k_path must be a multiline string: label k1 k2')
    labels, vertices = [], []
    for line_number, line in enumerate(text.splitlines(), 1):
        fields = line.split('#', 1)[0].split()
        if not fields:
            continue
        if len(fields) != 3:
            raise ValueError(f'k_path line {line_number}: expected label k1 k2')
        labels.append(fields[0])
        try:
            vertices.append(pair([float(x) for x in fields[1:]], 'path vertex'))
        except ValueError as exc:
            raise ValueError(f'Invalid k_path line {line_number}') from exc
    if len(vertices) < 2:
        raise ValueError('k_path requires at least two vertices')
    vertices = np.array(vertices)
    if np.any(np.linalg.norm(np.diff(vertices, axis=0), axis=1) == 0):
        raise ValueError('Consecutive path vertices must differ')
    return tuple(labels), vertices


def sample_path(vertices, reciprocal, n_k):
    """n_k points per segment, including both endpoints and repeated junctions."""
    n_k = integer(n_k, 'n_k', 2)
    parts, distances, indices = [], [], [0]
    offset = 0.
    for i, (start, stop) in enumerate(zip(vertices[:-1], vertices[1:])):
        length = float(np.linalg.norm(reciprocal @ (stop-start)))
        t = np.linspace(0., 1., n_k)
        segment = start+t[:, None]*(stop-start)
        segment[0], segment[-1] = start, stop
        parts.append(segment)
        distances.append(offset+t*length)
        offset += length
        indices.append((i+1)*n_k-1)
    return np.concatenate(parts), np.concatenate(distances), np.array(indices, dtype=int)


def rational_fluxes(flux_min, flux_max, q_max, *, include_zero=True):
    def endpoint(value, name):
        if isinstance(value, str):
            try:
                return Fraction(value)
            except (ValueError, ZeroDivisionError) as exc:
                raise ValueError(f'{name} must be a rational number') from exc
        number(value, name)
        return Fraction(str(value))
    lo = endpoint(flux_min, 'flux_min')
    hi = endpoint(flux_max, 'flux_max')
    q_max = integer(q_max, 'q_max', 1)
    if lo > hi:
        raise ValueError('flux_min must not exceed flux_max')
    values = []
    for q in range(1, q_max+1):
        for p in range(ceil(lo*q), (hi*q).__floor__()+1):
            if gcd(abs(p), q) == 1 and (include_zero or p):
                values.append((p, q))
    return tuple(sorted(values, key=lambda v: Fraction(*v)))


def thin_fluxes(fluxes, dimensions, max_step):
    """Remove expensive interior points without creating a gap above max_step.

    Existing larger gaps survive. A rejected deletion cannot become eligible
    later, since subsequent deletions only move its neighbors farther apart.
    """
    if max_step is None or len(fluxes) < 3:
        return tuple(fluxes)
    step = Fraction(str(max_step))
    values = [Fraction(p, q) for p, q in fluxes]
    left = [i-1 for i in range(len(fluxes))]
    right = [i+1 for i in range(len(fluxes))]
    keep = [True]*len(fluxes)
    # Prefer removing the larger denominator when dimensions tie.
    order = sorted(range(1, len(fluxes)-1), key=lambda i: (-dimensions[i], -fluxes[i][1], i))
    for i in order:
        lo, hi = left[i], right[i]
        if values[hi]-values[lo] <= step:
            keep[i] = False
            right[lo], left[hi] = hi, lo
    return tuple(pair for pair, selected in zip(fluxes, keep) if selected)


def explicit_fluxes(values):
    if not isinstance(values, list) or not values:
        raise ValueError('spectrum.fluxes must be a nonempty array of [p,q] pairs')
    pairs = tuple(validate_flux(*int_pair(v, 'flux')) for v in values)
    if len(set(pairs)) != len(pairs):
        raise ValueError('spectrum.fluxes contains duplicates')
    return tuple(sorted(pairs, key=lambda v: Fraction(*v)))


def mesh_shape(q, reference, minimum=(1, 1)):
    q = integer(q, 'q', 1)
    reference = int_pair(reference, 'k_mesh', 1)
    minimum = int_pair(minimum, 'k_mesh_min', 1)
    return tuple(max(low, (n+q-1)//q) for n, low in zip(reference, minimum))


def magnetic_mesh(q, shape):
    """Gamma-centered fractions in (b1/q,b2/q), also covering B=0 at q=1."""
    integer(q, 'q', 1)
    n1, n2 = int_pair(shape, 'k_mesh', 1)
    k1 = (np.arange(n1)-n1//2)/n1
    k2 = (np.arange(n2)-n2//2)/n2
    x, y = np.meshgrid(k1, k2, indexing='ij')
    return np.column_stack((x.ravel(), y.ravel()))


def magnetic_coordinates(points, q):
    """Convert spectral fractions to the solver's (b1/q,b2) fractions."""
    q = integer(q, 'q', 1)
    result = np.array(points, dtype=float, copy=True)
    if result.ndim == 0 or result.shape[-1] != 2 or not np.all(np.isfinite(result)):
        raise ValueError('Momentum coordinates must be finite pairs')
    result[..., 1] /= q
    return result
