"""Dense Hermitian eigensolver and diagnostics for the retained basis."""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import eigh
from .validation import integer, int_pair, window


@dataclass
class EigenResult:
    energies: np.ndarray
    vectors: np.ndarray
    boundary_weights: np.ndarray | None = None


def solve_hermitian(h, *, bands=None, index_range=None, energy_window=None):
    if h.ndim != 2 or h.shape[0] != h.shape[1] or not np.all(np.isfinite(h)):
        raise ArithmeticError('Hamiltonian must be a finite square matrix')
    scale = max(1., float(np.max(abs(h), initial=0.)))
    if np.max(abs(h-h.conj().T), initial=0.) > 1e-11*scale:
        raise ArithmeticError('Hamiltonian is not Hermitian')
    kwargs = {}
    if sum(v is not None for v in (bands, index_range, energy_window)) > 1:
        raise ValueError('Choose one of bands, index_range and energy_window')
    if energy_window is not None:
        kwargs['subset_by_value'] = window(energy_window, 'energy_window')
    elif index_range is not None:
        lo, hi = int_pair(index_range, 'index_range', 0)
        if not lo <= hi < h.shape[0]:
            raise ValueError('index_range must satisfy 0 <= first <= last < dimension')
        kwargs['subset_by_index'] = (lo, hi)
    else:
        count = h.shape[0] if bands is None else integer(bands, 'bands', 1)
        if count > h.shape[0]:
            raise ValueError(f'Requested {count} bands exceed basis dimension {h.shape[0]}')
        kwargs['subset_by_index'] = (0, count-1)
    e, v = eigh(h, driver='evr', **kwargs)
    return EigenResult(e, v)
