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


def matrix(value, flavors):
    a = np.asarray(value, dtype=complex)
    if a.ndim == 0:
        a = a * np.eye(flavors)
    if a.shape != (flavors, flavors) or not np.all(np.isfinite(a)):
        raise ValueError(f'Coefficient must be finite and scalar or {flavors} x {flavors}')
    return a.copy()


def momentum_centers(value, flavors, *, name='kinetic.k0_inv_A'):
    """A shared real pair or one real pair for each flavor matrix element."""
    if value is None:
        return np.zeros((flavors, flavors, 2))
    a = np.asarray(value, dtype=object)
    if a.shape not in ((2,), (flavors, flavors, 2)):
        raise ValueError(f'{name} must be a pair or a {flavors} x {flavors} array of pairs')
    a = np.array([number(v, name) for v in a.flat]).reshape(a.shape)
    return np.broadcast_to(a, (flavors, flavors, 2)).copy()


def window(value, name):
    lo, hi = pair(value, name)
    if lo >= hi:
        raise ValueError(f'{name} must be increasing')
    return float(lo), float(hi)


# Input names are scoped: n_levels was a minimum in [basis] and a list
# of actual oscillator counts in [band.convergence].
LEGACY_INPUT_KEYS = {
    'root': {'flavors': 'n_components', 'external_flavors': 'n_channels', 'external_flavor': 'channel'},
    'basis': {'n_levels': 'n_ll_min', 'flux_scale': 'c_ll'},
    'band.convergence': {'n_levels': 'n_ll'},
    'weak': {'reference_n_levels': 'reference_n_ll_min', 'reference_flux_scale': 'reference_c_ll'},
}


def keys(table, allowed, location):
    """Validate a TOML table and return its options under their current names."""
    if not isinstance(table, dict):
        raise ValueError(f'[{location}] must be a TOML table')
    if location in LEGACY_INPUT_KEYS:
        table = table.copy()
        for previous, current in LEGACY_INPUT_KEYS[location].items():
            if previous in table:
                if current in table:
                    raise ValueError(f'[{location}] specifies both {previous} and {current}. Use only {current}.')
                table[current] = table.pop(previous)
    extra = set(table) - set(allowed)
    if extra:
        raise ValueError(f'Unknown keys in [{location}]: {sorted(extra)}')
    return table


def boolean(value, name):
    if not isinstance(value, bool):
        raise ValueError(f'{name} must be a TOML boolean')
    return value
