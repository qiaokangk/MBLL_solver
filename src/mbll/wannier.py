"""Carrier counting for gaps in a retained continuum Hamiltonian."""
import numpy as np
from .zero_field import PlaneWaveModel
from .plane_wave_basis import circular_plane_waves
from .geometry import LLGeometry
from .kinetic import kinetic_matrix, has_chiral_component_symmetry
from .fock_basis import FockBasis


def _neutral_count(energies, multiplicity):
    tolerance = 64*np.finfo(float).eps*max(1., float(np.max(abs(energies))))
    occupied = np.count_nonzero(energies < -tolerance)
    zero_modes = np.count_nonzero(abs(energies) <= tolerance)
    return multiplicity*(occupied+.5*zero_modes), 1


def reference_from_record(config, record, reference):
    """Evaluate a filling reference without reconstructing a periodic Hamiltonian."""
    if reference == 'bottom':
        return 0., 1
    if reference == 'top':
        return float(record['dimension']), -1
    if has_chiral_component_symmetry(config.model.kinetic):
        return record['dimension']/2, 1
    p, q = record['p'], record['q']
    if not p:
        model = config.model
        indices = circular_plane_waves(model.lattice, record['plane_wave_cutoff'])[0]
        energies = np.concatenate([np.linalg.eigvalsh(model.kinetic.symbol(
            model.lattice.reciprocal @ g, model.a2)) for g in indices])
    else:
        geometry = LLGeometry(config.model.a1, config.model.a2, p, q)
        counts = record.get('component_n_ll', [record['n_ll']]*config.model.n_components)
        basis = FockBasis(counts)
        energies = np.linalg.eigvalsh(basis.restrict(kinetic_matrix(config.model.kinetic, geometry, basis.maximum)))
    return _neutral_count(energies, abs(p) if p else 1)


def filling_reference(solver, reference):
    """Return (r0, sign) for the filling sign*(r-r0)/q below a gap."""
    if reference == 'bottom':
        return 0., 1
    if reference == 'top':
        return float(solver.dimension), -1

    # Chiral symmetry pairs positive and negative kinetic energies. Including
    # half of every zero mode gives exactly half the retained dimension.
    if has_chiral_component_symmetry(solver.model.kinetic):
        return solver.dimension/2, 1
    if isinstance(solver, PlaneWaveModel):
        kinetic = solver.model.kinetic
        energies = np.concatenate([
            np.linalg.eigvalsh(kinetic.symbol(solver.geometry.reciprocal @ g, solver.model.a2))
            for g in solver.indices])
        multiplicity = 1
    else:
        multiplicity = abs(solver.p)
        energies = np.linalg.eigvalsh(solver.kinetic_block)
    return _neutral_count(energies, multiplicity)
