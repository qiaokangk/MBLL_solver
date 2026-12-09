"""Fixed rational-field path calculation. Called only by the common workflow."""
from dataclasses import asdict, replace
import numpy as np
from .sampling import sample_path, magnetic_coordinates
from .calculation import build_solver, solve_points, diagnostics
from .storage import save_npz, save_json, save_table
from .resume import selected_diagnostics
from .external import block_selections, merge_states, joint_diagnostics, flavor_metadata


def run_band(config, emit=print, *, resume=None):
    task = config.band
    return calculate_band(config, task, f'band_p{task.p}_q{task.q}', emit, resume=resume)


_BASIS_ARRAYS = ('flavor_levels', 'fock_basis_indices', 'first_k_fock_coefficients',
                 'reciprocal_indices', 'plane_wave_cutoff', 'plane_wave_cutoff_radius_inv_A',
                 'shortest_reciprocal_length_inv_A')


def _grid(config, task, points, emit, resume, name, *, n_levels=None, block_id=None):
    signature = None if resume is None else resume.signature('band', task.p, task.q, points,
        cutoff=task.zero_field_cutoff, n_levels=n_levels, config=config)
    cached = None if resume is None else resume.load(signature, task.selection, task.q)
    if cached is not None:
        arrays, meta = cached
        count = task.selection.count(task.q, dimension=meta['info']['dimension']) or meta['info']['dimension']
        data = {key: arrays[key][:, :count] for key in ('energy_eV', 'boundary_weight', 'first_k_vectors')}
        data['state_counts'] = np.full(len(points), count, int)
        extra = {key: arrays[key] for key in _BASIS_ARRAYS if key in arrays}
        if 'first_k_fock_coefficients' in extra:
            extra['first_k_fock_coefficients'] = extra['first_k_fock_coefficients'][..., :count]
        info = selected_diagnostics(meta['info'], data['boundary_weight'], np.isfinite(data['energy_eV']))
        emit(f'Reuse {name}: p/q={task.p}/{task.q}, {len(points)} k points, '
             f'{count} bands, {resume.checkpoint_description(signature, info)}')
        resume.event(name, task.p, task.q, True, n_levels=n_levels, block_id=block_id)
        return data, extra, info, signature, True
    solver = build_solver(config, task.p, task.q, task.selection, zero_cutoff=task.zero_field_cutoff,
                          n_levels=n_levels, emit=emit)
    basis_label = f'{solver.basis.upper()}, N_Fock={solver.n_levels}' if task.p else f'PW radius={solver.cutoff:g} G_min, N_G={len(solver.indices)}'
    if task.p:
        basis_label += f', flavor levels={list(solver.flavor_levels)}'
    emit(f'Band {task.p}/{task.q}: {len(points)} k points, {basis_label}, dimension={solver.dimension}')
    data = solve_points(solver, points, task.selection, task.q,
        progress=lambda done, total: emit(f'Band progress: {done}/{total}'))
    if not np.any(data['state_counts']):
        raise ValueError('No band eigenvalues in the selected energy window')
    info = diagnostics(solver, data)
    extra = {}
    if task.p:
        extra.update(flavor_levels=np.asarray(solver.flavor_levels),
                     fock_basis_indices=solver.fock_basis.indices)
    if task.p == 0:
        extra.update(reciprocal_indices=solver.indices, plane_wave_cutoff=solver.cutoff,
                     plane_wave_cutoff_radius_inv_A=solver.cutoff_radius,
                     shortest_reciprocal_length_inv_A=solver.shortest_reciprocal_length)
    if resume is not None:
        resume.save(signature, dict(data, **extra), info, task.selection)
        resume.event(name, task.p, task.q, False, n_levels=n_levels, block_id=block_id)
    return data, extra, info, signature, False


def _path_grid(config, task, points, emit, resume, name, n_levels=None):
    blocks = block_selections(config, task.selection, task.p, task.q, task.zero_field_cutoff, n_levels)
    results = []
    for i, (block, selection) in enumerate(blocks):
        if len(blocks) > 1:
            emit(f'Band external flavor {i}: {config.external_flavors[i].label}')
        results.append(_grid(block, replace(task, selection=selection), points, emit, resume, name,
                             n_levels=n_levels, block_id=i))
    merged = merge_states([r[0] for r in results], task.selection, task.q)
    info = joint_diagnostics(config, [r[2] for r in results], merged)
    extra = flavor_metadata(config)
    for i, (data, basis, _, _, _) in enumerate(results):
        suffix = '' if len(results) == 1 else f'_{i}'
        extra['first_k_vectors'+suffix] = data['first_k_vectors']
        extra.update({key+suffix: value for key, value in basis.items()})
    return merged, extra, info, [r[4] for r in results]


def calculate_band(config, task, stem, emit=print, *, resume=None):
    """Common path sampling, output and plotting for finite and zero field."""
    directory = config.input_path.parent
    name = 'zero_field_band' if stem == 'zero_field_band' else 'band'
    points, distance, indices = sample_path(task.vertices,
        config.model.lattice.spectral_reciprocal(task.q), task.n_k)
    segment_starts = np.arange(len(task.vertices)-1)*task.n_k
    levels = [None, *task.convergence_levels]
    signatures = [] if resume is None else [resume.signature('band', task.p, task.q, points,
        cutoff=task.zero_field_cutoff, n_levels=n, config=b) for n in levels for b in config.block_configs()]
    if resume is not None:
        resume.prepare(name, signatures, emit)
    view = None if resume is None else resume.view_signature(name, dict(
        grids=signatures, selection=asdict(task.selection), labels=task.labels,
        plot_window=task.plot_window, convergence=task.convergence_levels))
    previous = None if resume is None else resume.previous_view(name, view)
    if previous is not None:
        info = previous[1]
        info['resume'] = dict(reused_grids=len(signatures), calculated_grids=0)
        for n in levels:
            for i in range(len(config.external_flavors)):
                resume.event(name, task.p, task.q, True, n_levels=n, block_id=i)
        emit(f'Reuse {name} exports and figures: parameters unchanged')
        return previous[0], info
    data, extra, info, reuse_flags = _path_grid(config, task, points, emit, resume, name)
    coordinates = 'k = k1*b1/q + k2*b2/q' if task.p else 'k = k1*b1 + k2*b2'
    info.update(p=task.p, q=task.q, flux=task.p/task.q, k_points=len(points),
                k_coordinates=coordinates, n_k=task.n_k,
                selection='all retained bands' if task.selection.n_bands is None else 'lowest n_bands',
                band_index='zero-based global sorted rank')
    info.pop('convergence_error_to_finest_eV', None)
    if task.convergence_levels:
        counts = [info['n_levels'], *task.convergence_levels]
        energies = [data['energy_eV']]
        for n in task.convergence_levels:
            values, _, _, fine_reused = _path_grid(config, task, points, emit, resume, name, n)
            energies.append(values['energy_eV'])
            reuse_flags.extend(fine_reused)
        errors = [float(np.max(abs(e-energies[-1]))) for e in energies]
        extra.update(convergence_n_levels=np.array(counts), convergence_energy_eV=np.array(energies),
                     convergence_error_to_finest_eV=np.array(errors))
        info['convergence_error_to_finest_eV'] = dict(zip(map(str, counts), errors))
        emit(f'Band cutoff comparison: primary vs finest = {errors[0]:.3e} eV')
    info['resume'] = dict(reused_grids=sum(reuse_flags), calculated_grids=len(reuse_flags)-sum(reuse_flags))
    if resume is not None:
        resume.begin_view(name)
    paths = [save_npz(directory/'data'/f'{stem}.npz', **data, **extra, p=task.p, q=task.q,
                      k_fractional=points, path_distance_inv_A=distance, path_node_indices=indices,
                      k_magnetic_fractional=magnetic_coordinates(points, task.q),
                      k_cartesian_inv_A=points @ config.model.lattice.spectral_reciprocal(task.q).T,
                      path_node_labels=np.array(task.labels), path_vertices=task.vertices,
                      band_indices=np.arange(data['energy_eV'].shape[1]),
                      n_k=task.n_k, k_coordinates=coordinates,
                      segment_start_indices=segment_starts, segment_end_indices=segment_starts+task.n_k-1,
                      a1_A=config.model.a1, a2_A=config.model.a2,
                      basis_type=info['basis_type'], basis_order=info['basis_order']),
             save_table(directory/'data'/f'{stem}.dat', np.column_stack((distance, points, data['energy_eV'])),
                        f'p/q = {task.p}/{task.q}; {coordinates}\n'
                        'columns: distance_inv_A k1 k2 '+ ' '.join(f'E{i}_eV' for i in range(data['energy_eV'].shape[1]))),
             save_json(directory/'data'/f'{stem}.json', info)]
    if config.plot.enabled:
        from .plotting import plot_band
        paths.extend(plot_band(config, task, distance, indices, data['energy_eV'], stem,
                               block_ids=data['external_flavor'], local_ranks=data['flavor_band']))
    if resume is not None:
        resume.finish_view(name, view, paths, info)
    emit(f'Band maximum boundary weight = {info["maximum_boundary_weight"]:.3e}')
    return paths, info
