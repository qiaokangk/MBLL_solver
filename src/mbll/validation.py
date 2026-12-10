"""Small, strict validators shared by the standalone continuum implementation."""
from numbers import Integral, Real
import numpy as np


def integer(value, name, minimum=None):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f'{name} must be an integer')
    if minimum is not None and value < minimum:
        raise ValueError(f'{name} must be >= {minimum}')
    return int(value)


def number(value, name, *, positive=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f'{name} must be a number')
    value = float(value)
    if not np.isfinite(value) or (positive and value <= 0):
        raise ValueError(f'{name} must be finite' + (' and positive' if positive else ''))
    return value


def pair(value, name):
    try:
        values = list(value)
    except TypeError as exc:
        raise ValueError(f'{name} must be a finite pair') from exc
    if len(values) != 2:
        raise ValueError(f'{name} must have two elements')
    return np.array([number(v, name) for v in values])


def int_pair(value, name, minimum=None):
    if not isinstance(value, (list, tuple, np.ndarray)) or len(value) != 2:
        raise ValueError(f'{name} must have two integer elements')
    return tuple(integer(v, name, minimum) for v in value)


def matrix(value, n_components):
    a = np.asarray(value, dtype=complex)
    if a.ndim == 0:
        a = a * np.eye(n_components)
    if a.shape != (n_components, n_components) or not np.all(np.isfinite(a)):
        raise ValueError(f'Coefficient must be finite and scalar or {n_components} x {n_components}')
    return a.copy()


def momentum_centers(value, n_components, *, name='kinetic.k0_inv_A'):
    """A shared real pair or one real pair for each component matrix element."""
    if value is None:
        return np.zeros((n_components, n_components, 2))
    a = np.asarray(value, dtype=object)
    if a.shape not in ((2,), (n_components, n_components, 2)):
        raise ValueError(f'{name} must be a pair or a {n_components} x {n_components} array of pairs')
    a = np.array([number(v, name) for v in a.flat]).reshape(a.shape)
    return np.broadcast_to(a, (n_components, n_components, 2)).copy()


def window(value, name):
    lo, hi = pair(value, name)
    if lo >= hi:
        raise ValueError(f'{name} must be increasing')
    return float(lo), float(hi)


def keys(table, allowed, location):
    if not isinstance(table, dict):
        raise ValueError(f'[{location}] must be a TOML table')
    extra = set(table) - set(allowed)
    if extra:
        raise ValueError(f'Unknown keys in [{location}]: {sorted(extra)}')


def boolean(value, name):
    if not isinstance(value, bool):
        raise ValueError(f'{name} must be a TOML boolean')
    return value
