"""Uniform parent-band Zeeman coupling for a continuum model at a given field."""
from dataclasses import replace

import numpy as np
from scipy.constants import physical_constants

from .continuum import FourierPotential
from .validation import matrix, number


MU_B_EV_T = physical_constants['Bohr magneton in eV/T'][0]


def moment_matrix(value, n_components):
    """Accept a common coefficient, per-component diagonal, or Hermitian matrix."""
    values = np.asarray(value)
    if values.ndim == 1:
        values = np.diag(values)
    out = matrix(values, n_components)
    if not np.allclose(out, out.conj().T, atol=1e-13, rtol=0):
        raise ValueError('The parent moment matrix must be Hermitian')
    return out


def zeeman_model(model, field_T, *, spin_z, orbital_z, g_s=2.0):
    """Add the uniform electron energy μB B (g_s S_z/ℏ + L_eff,z/ℏ) to V_0."""
    spin = moment_matrix(spin_z, model.n_components)
    orbital = moment_matrix(orbital_z, model.n_components)
    shift = MU_B_EV_T * number(field_T, 'field_T') * (number(g_s, 'g_s') * spin + orbital)
    coefficients = dict(model.potential.coefficients)
    coefficients[0, 0] = coefficients.get((0, 0), 0.) + shift
    return replace(model, potential=FourierPotential(coefficients, model.n_components))
