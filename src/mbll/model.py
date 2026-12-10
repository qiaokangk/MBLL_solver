"""Magnetic-cell Hamiltonian in component-resolved Fock coordinates."""
import numpy as np
from .validation import integer, pair
from .solver import solve_hermitian
from .geometry import LLGeometry
from .kinetic import kinetic_matrix
from .form_factors import form_factor, guiding_center_entries
from .cutoff import scaled_n_ll
from .fock_basis import FockBasis


class BlochLL:
    """Local Bloch-LL solver. k is fractional in (b1/q,b2).

    States are ordered (n,r,component), skipping oscillator indices beyond each
    component's cutoff. fock_coefficients restores the padded tensor coordinates.
    """

    def __init__(self, model, n_ll=None, *, p, q, bands=8,
                 component_n_ll=None, boundary_levels=None, n_ll_min=200, c_ll=None):
        self.model = model
        self.geometry = LLGeometry(model.a1, model.a2, p, q)
        self.p, self.q = self.geometry.p, self.geometry.q
        if n_ll is None:
            n_ll = scaled_n_ll(p, q, n_ll_min=n_ll_min, c_ll=c_ll)
        self.n_ll = integer(n_ll, 'n_ll', 1)
        self.bands = integer(bands, 'bands', 1)
        self.kinetic, self.potential = model.kinetic, model.potential
        self.n_components = model.n_components
        self.basis = 'fock'
        counts = (self.n_ll,)*self.n_components if component_n_ll is None else tuple(component_n_ll)
        if len(counts) != self.n_components:
            raise ValueError('component_n_ll requires one oscillator count per component')
        self.fock_basis = FockBasis(counts, abs(self.p))
        self.component_n_ll = self.fock_basis.component_n_ll
        self.n_ll_max = self.fock_basis.maximum
        self.state_shape = self.fock_basis.shape
        self.dimension = self.fock_basis.dimension
        self.boundary_levels = (min(4, max(1, self.n_ll//10)) if boundary_levels is None
                                else integer(boundary_levels, 'boundary_levels', 1))
        self.boundary_mask = self.fock_basis.edge_mask(self.boundary_levels)
        t = self.fock_basis.restrict(kinetic_matrix(self.kinetic, self.geometry, self.n_ll_max))
        self.kinetic_block = t
        if self.fock_basis.uniform:
            t = t.reshape(self.n_ll_max, self.n_components, self.n_ll_max, self.n_components)
            self.kinetic_matrix = np.einsum('aibj,rs->aribsj', t, np.eye(abs(p))).reshape(
                self.dimension, self.dimension)
        else:
            self.kinetic_matrix = np.zeros((self.dimension, self.dimension), complex)
            for indices in self.fock_basis.sectors:
                self.kinetic_matrix[np.ix_(indices, indices)] = t
        self.basis_order = 'n,r,component (component fastest, absent component levels skipped)'
        self.form_factors = {}
        self.potential_blocks = {}
        for g, v in self.potential.coefficients.items():
            if not np.any(v):
                continue
            opposite = tuple(-x for x in g)
            if opposite in self.form_factors:
                f = self.form_factors[opposite].conj().T
            else:
                f = form_factor(self.geometry.zeta(g), self.n_ll_max)
            self.form_factors[g] = f
            if opposite in self.potential_blocks:
                block = self.potential_blocks[opposite].conj().T
            else:
                block = self.fock_basis.restrict(np.kron(f, v))
            self.potential_blocks[g] = block

    def hamiltonian(self, k_fractional):
        k = pair(k_fractional, 'k_fractional')
        h = self.kinetic_matrix.copy()
        folded = abs(self.p)
        if self.fock_basis.uniform:
            view = h.reshape(self.n_ll_max, folded, self.n_components, self.n_ll_max, folded, self.n_components)
        for g, block in self.potential_blocks.items():
            rows, phases = guiding_center_entries(self.geometry, g, k)
            if self.fock_basis.uniform:
                b = block.reshape(self.n_ll_max, self.n_components, self.n_ll_max, self.n_components)
                for column, row in enumerate(rows):
                    view[:, row, :, :, column, :] += b*phases[column]
            elif folded == 1:
                h += block*phases[0]
            else:
                for column, row in enumerate(rows):
                    indices = np.ix_(self.fock_basis.sectors[row], self.fock_basis.sectors[column])
                    h[indices] += block*phases[column]
        return h

    def solve(self, k_fractional, bands=None, *, energy_window=None):
        count = self.bands if bands is None and energy_window is None else bands
        result = solve_hermitian(self.hamiltonian(k_fractional), bands=count,
                                energy_window=energy_window)
        result.boundary_weights = np.sum(abs(result.vectors[self.boundary_mask])**2, axis=0)
        return result

    def fock_coefficients(self, coefficients):
        """Return (n,r,component[,state]), with zeros beyond each component cutoff."""
        return self.fock_basis.coefficients(coefficients)

    def wavefunction(self, coefficients, k_fractional, xi1, xi2, *, cell_function=False,
                     tolerance=1e-13):
        from .wavefunctions import folded_basis
        c = self.fock_coefficients(coefficients)
        if c.ndim != 3:
            raise ValueError('wavefunction expects a single eigenvector')
        basis = folded_basis(self.geometry, self.n_ll_max, k_fractional, xi1, xi2,
                             tolerance=tolerance)
        psi = np.einsum('...nr,nrm->...m', basis, c)
        if cell_function:
            k = pair(k_fractional, 'k_fractional')
            phase = np.exp(-2j*np.pi*(k[0]*np.asarray(xi1)/self.q+k[1]*np.asarray(xi2)))
            psi *= phase[..., None]
        return psi[..., 0] if self.n_components == 1 else psi
