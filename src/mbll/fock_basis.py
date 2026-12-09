"""Compact oscillator coordinates with an independent cutoff for each flavor."""
import numpy as np
from .validation import integer


class FockBasis:
    def __init__(self, flavor_levels, folded=1):
        self.levels = tuple(integer(n, 'flavor Fock count', 1) for n in flavor_levels)
        self.flavors = len(self.levels)
        self.folded = integer(folded, 'folded sectors', 1)
        self.maximum = max(self.levels)
        self.shape = (self.maximum, self.folded, self.flavors)
        active = np.arange(self.maximum)[:, None] < np.asarray(self.levels)
        self.oscillator_indices = np.flatnonzero(active.ravel())
        mask = np.broadcast_to(active[:, None, :], self.shape)
        self.indices = np.flatnonzero(mask.ravel())
        self.dimension = len(self.indices)
        lookup = np.full(self.shape, -1, dtype=int)
        lookup.ravel()[self.indices] = np.arange(self.dimension)
        n, mu = divmod(self.oscillator_indices, self.flavors)
        self.sectors = np.array([lookup[n, r, mu] for r in range(self.folded)])
        self.uniform = len(set(self.levels)) == 1

    def restrict(self, matrix):
        if self.uniform:
            return matrix
        return matrix[np.ix_(self.oscillator_indices, self.oscillator_indices)]

    def edge_mask(self, width):
        n, _, mu = np.unravel_index(self.indices, self.shape)
        return n >= np.maximum(0, np.asarray(self.levels)[mu]-width)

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
