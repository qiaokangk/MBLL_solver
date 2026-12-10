"""Compact oscillator coordinates with an independent cutoff for each component."""
import numpy as np
from .validation import integer


class FockBasis:
    def __init__(self, component_n_ll, folded=1):
        self.component_n_ll = tuple(integer(n, 'component Fock count', 1) for n in component_n_ll)
        self.n_components = len(self.component_n_ll)
        self.folded = integer(folded, 'folded sectors', 1)
        self.maximum = max(self.component_n_ll)
        self.shape = (self.maximum, self.folded, self.n_components)
        active = np.arange(self.maximum)[:, None] < np.asarray(self.component_n_ll)
        self.oscillator_indices = np.flatnonzero(active.ravel())
        mask = np.broadcast_to(active[:, None, :], self.shape)
        self.indices = np.flatnonzero(mask.ravel())
        self.dimension = len(self.indices)
        lookup = np.full(self.shape, -1, dtype=int)
        lookup.ravel()[self.indices] = np.arange(self.dimension)
        n, mu = divmod(self.oscillator_indices, self.n_components)
        self.sectors = np.array([lookup[n, r, mu] for r in range(self.folded)])
        self.uniform = len(set(self.component_n_ll)) == 1

    def restrict(self, matrix):
        if self.uniform:
            return matrix
        return matrix[np.ix_(self.oscillator_indices, self.oscillator_indices)]

    def edge_mask(self, width):
        n, _, mu = np.unravel_index(self.indices, self.shape)
        return n >= np.maximum(0, np.asarray(self.component_n_ll)[mu]-width)

    def coefficients(self, vectors):
        vectors = np.asarray(vectors)
        if vectors.ndim not in (1, 2) or vectors.shape[0] != self.dimension:
            raise ValueError('Coefficient shape does not match the Fock basis')
        single = vectors.ndim == 1
        columns = vectors.reshape(self.dimension, -1)
        out = np.zeros((int(np.prod(self.shape)), columns.shape[1]), dtype=columns.dtype)
        out[self.indices] = columns
        out = out.reshape(*self.shape, columns.shape[1])
        return out[..., 0] if single else out
