"""Independent reciprocal plane-wave solver for the p/q=0/1 spectrum member."""
import numpy as np
from .validation import pair
from .plane_wave_basis import plane_wave_cutoff, circular_plane_waves, cutoff_epsilon
from .solver import solve_hermitian


class PlaneWaveModel:
    def __init__(self, model, cutoff=6., *, bands=8):
        self.model = model
        self.cutoff = plane_wave_cutoff(cutoff)
        self.bands = bands
        self.n_components = model.n_components
        self.geometry = model.lattice
        self.indices, radii, self.shortest_reciprocal_length = circular_plane_waves(self.geometry, self.cutoff)
        self.cutoff_radius = self.cutoff*self.shortest_reciprocal_length
        self.boundary = radii > self.cutoff-1+cutoff_epsilon(self.cutoff)
        self.dimension = len(self.indices)*self.n_components
        self.basis_order = 'reciprocal index,component (component fastest)'
        index = {tuple(g): n for n, g in enumerate(self.indices)}
        self.potential_matrix = np.zeros((self.dimension, self.dimension), complex)
        blocks = self.potential_matrix.reshape(len(index), self.n_components, len(index), self.n_components)
        for column, g in enumerate(self.indices):
            for harmonic, coefficient in model.potential.coefficients.items():
                row = index.get(tuple(g+harmonic))
                if row is not None:
                    blocks[row, :, column, :] += coefficient

    def hamiltonian(self, k_fractional):
        k = pair(k_fractional, 'k_fractional')
        h = self.potential_matrix.copy()
        blocks = h.reshape(len(self.indices), self.n_components, len(self.indices), self.n_components)
        for i, g in enumerate(self.indices):
            blocks[i, :, i, :] += self.model.kinetic.symbol(
                self.geometry.reciprocal @ (k+g), self.model.a2)
        return h

    def solve(self, k_fractional, bands=None, *, energy_window=None):
        count = self.bands if bands is None and energy_window is None else bands
        result = solve_hermitian(self.hamiltonian(k_fractional), bands=count,
                                energy_window=energy_window)
        vectors = result.vectors.reshape(len(self.indices), self.n_components, -1)
        result.boundary_weights = np.sum(abs(vectors[self.boundary])**2, axis=(0, 1))
        return result
