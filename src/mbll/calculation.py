"""Shared execution helpers for independent band and spectrum tasks."""
import numpy as np
from .model import BlochLL
from .zero_field import PlaneWaveModel
from .sampling import magnetic_coordinates
from .plane_wave_basis import circular_plane_waves


def _check_dimension(config, p, q, dimension, label):
    if dimension > config.solver.max_dimension:
        raise ValueError(f'At {p}/{q}, {label} dimension {dimension} exceeds '
                         f'solver.max_dimension={config.solver.max_dimension}')


def build_solver(config, p, q, selection, *, n_levels=None, zero_cutoff=None, emit=None):
    count = selection.count(q)
    if p == 0:
        if zero_cutoff is None:
            raise ValueError('The zero-field spectrum member requires a plane-wave cutoff')
        dimension = config.model.flavors*len(circular_plane_waves(config.model.lattice, zero_cutoff)[0])
        _check_dimension(config, p, q, dimension, 'plane-wave Hamiltonian')
        solver = PlaneWaveModel(config.model, zero_cutoff, bands=count or 1)
    else:
        levels = config.basis.levels(p, q) if n_levels is None else n_levels
        counts = config.basis.flavor_levels(p, q, config.model.flavors, n_levels=levels)
        dimension = abs(p)*sum(counts)
        _check_dimension(config, p, q, dimension, 'Fock Hamiltonian')
        if emit is not None:
            emit(f'Constructing Fock Hamiltonian {p}/{q}: flavor levels={list(counts)}, dimension={dimension}')
        boundary = config.basis.boundary_filter
        solver = BlochLL(config.model, levels, p=p, q=q, bands=count or 1,
                         flavor_levels=counts,
                         boundary_levels=boundary.boundary_levels if boundary is not None else None)
    count = selection.count(q, dimension=solver.dimension)
    if count is not None:
        if count > solver.dimension:
            raise ValueError(f'At {p}/{q}, {count} requested bands exceed basis dimension {solver.dimension}')
        solver.bands = count
    elif selection.energy_window is None:
        solver.bands = solver.dimension
    return solver


def solve_points(solver, points, selection, q, *, progress=None):
    """Solve points given in (b1/q,b2/q) fractions, with q=1 at zero field."""
    energies, weights = [], []
    first_vectors = None
    count = selection.count(q, dimension=solver.dimension)
    for i, k in enumerate(magnetic_coordinates(points, q)):
        result = solver.solve(k, bands=count, energy_window=selection.energy_window)
        energies.append(result.energies)
        weights.append(result.boundary_weights)
        if i == 0:
            first_vectors = result.vectors
        if progress is not None and (i == 0 or (i+1) % max(1, len(points)//10) == 0 or i+1 == len(points)):
            progress(i+1, len(points))
    counts = np.array([len(e) for e in energies], dtype=int)
    width = int(counts.max(initial=0))
    def padded(rows):
        out = np.full((len(points), width), np.nan)
        for i, row in enumerate(rows):
            out[i, :len(row)] = row
        return out
    return dict(energy_eV=padded(energies), boundary_weight=padded(weights), state_counts=counts,
                first_k_vectors=first_vectors)


def diagnostics(solver, data):
    def maximum(name):
        values = data[name]
        return float(np.max(values[np.isfinite(values)], initial=0.))
    info = dict(method='zero_field_PW' if isinstance(solver, PlaneWaveModel) else 'oblique_LL',
                basis_type='plane_wave' if isinstance(solver, PlaneWaveModel) else solver.basis,
                dimension=solver.dimension, basis_order=solver.basis_order,
                maximum_boundary_weight=maximum('boundary_weight'),
                minimum_states_per_k=int(data['state_counts'].min()),
                maximum_states_per_k=int(data['state_counts'].max()))
    if isinstance(solver, PlaneWaveModel):
        info.update(plane_wave_cutoff=solver.cutoff,
                    plane_wave_cutoff_unit='shortest nonzero reciprocal-vector length',
                    plane_wave_cutoff_radius_inv_A=solver.cutoff_radius,
                    shortest_reciprocal_length_inv_A=solver.shortest_reciprocal_length,
                    plane_wave_count=len(solver.indices))
        info['boundary_definition'] = 'outer radial shell: cutoff-1 < |G|/G_min <= cutoff'
    else:
        info['n_levels'] = solver.n_levels
        info['flavor_levels'] = list(solver.flavor_levels)
        info['boundary_levels'] = solver.boundary_levels
        info['boundary_definition'] = f'last {solver.boundary_levels} Fock indices of each flavor'
    return info
