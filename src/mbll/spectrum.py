"""Flux checkpoints, complete selected spectra, and independent postprocessing."""
from collections import ChainMap
from dataclasses import asdict, replace
import hashlib
import numpy as np
from .sampling import magnetic_mesh, mesh_shape
from .calculation import build_solver, solve_points, diagnostics
from .storage import save_npz, save_json, save_table
from .wannier import reference_from_record
from .gap_chern import GAP_DTYPE, label_channel, label_gaps, sum_channel_gaps, wannier_gap_table
from .resume import selected_diagnostics
from .external import block_selections, merge_states, joint_diagnostics, flavor_metadata


def _block_grid(block, p, q, points, shape, selection, signature, resume, emit):
    cached = None if resume is None else resume.load(signature, selection, q)
    if cached is not None:
        arrays, meta = cached
        count = selection.count(q, dimension=meta['info']['dimension']) or meta['info']['dimension']
        arrays = {key: arrays[key][:, :count] for key in ('energy_eV', 'boundary_weight')}
        info = selected_diagnostics(meta['info'], arrays['boundary_weight'], np.isfinite(arrays['energy_eV']))
        emit(f'Reuse spectrum: p/q={p}/{q}, mesh={shape}, {count} bands, '
             f'{resume.checkpoint_description(signature, info)}')
        return arrays, info, True
    solver = build_solver(block, p, q, selection, zero_cutoff=block.spectrum.zero_field_cutoff, emit=emit)
    emit(f'Spectrum p/q={p}/{q}, mesh={shape}, dimension={solver.dimension}')
    data = solve_points(solver, points, selection, q)
    info = diagnostics(solver, data)
    info.update(p=p, q=q, k_mesh=list(shape), k_points=len(points),
                reciprocal_vectors_inv_A=block.model.lattice.spectral_reciprocal(q).tolist())
    arrays = {key: data[key] for key in ('energy_eV', 'boundary_weight')}
    if resume is not None:
        resume.save(signature, arrays, info, selection)
    return arrays, info, False


def _flavor_ranges(p, q, arrays, n_flavors):
    """Extrema for each local rank over the k points included in the joint selection."""
    for i in range(n_flavors):
        keep = arrays['external_flavor'] == i
        local = arrays['flavor_band'][keep]
        if not local.size:
            continue
        energy = arrays['energy_eV'][keep]
        lo = np.full(local.max()+1, np.inf)
        hi = np.full_like(lo, -np.inf)
        np.minimum.at(lo, local, energy)
        np.maximum.at(hi, local, energy)
        for b in np.flatnonzero(np.isfinite(lo)):
            yield (p, q, i, b, lo[b], hi[b])


def spectrum_meshes(task):
    """Yield the selected fluxes and their Gamma-centered reduced momentum meshes."""
    for p, q in task.fluxes:
        shape = dict(task.mesh_overrides).get((p, q), mesh_shape(q, task.k_mesh, task.k_mesh_min))
        yield p, q, shape, magnetic_mesh(q, shape)


def sampled_band_ranges(p, q, energies):
    """Return p, q, sorted rank and the sampled lower and upper edge of each band."""
    count = energies.shape[1]
    return np.column_stack((np.full(count, p), np.full(count, q), np.arange(count),
                            energies.min(axis=0), energies.max(axis=0)))


def _channel_sum_for(pairs, edges, references, rank_limits, window):
    blocks = [label_channel(pairs, block_edges, block_refs)
              for block_edges, block_refs in zip(edges, np.asarray(references).T, strict=True)]
    return sum_channel_gaps(pairs, blocks, [1]*len(blocks), rank_limits=rank_limits, window=window)


def _archived_channel_gap_inputs(config, task, data, reference_names):
    """Read complete channel grids from a legacy joint export or its original checkpoints."""
    from .config import block_dimension
    from .resume import Resume
    resume = Resume(config)
    edges = [[] for _ in config.external_flavors]
    references = {name: [] for name in reference_names}
    selection = replace(task.selection, energy_window=None)
    pairs = data['flux_pairs']
    offsets = data.get('flux_offsets', np.zeros(len(pairs)+1, int))
    ids, ranks, energies = data.get('external_flavor'), data.get('flavor_band'), data.get('energy_eV')
    local_edges = data.get('external_band_ranges', np.empty((0, 6)))
    grouped_edges = _flux_slices(local_edges) if len(local_edges) else [None]*len(pairs)
    groups = _flux_slices(_archive_ranges(data))
    for (p, q), start, stop, merged, local_edges in zip(pairs, offsets[:-1], offsets[1:], groups, grouped_edges, strict=True):
        p, q = int(p), int(q)
        shape = dict(task.mesh_overrides).get((p, q), mesh_shape(q, task.k_mesh, task.k_mesh_min))
        points = magnetic_mesh(q, shape)
        counts = {name: [] for name in reference_names}
        blocks = block_selections(config, selection, p, q, task.zero_field_cutoff)
        dimensions = [block_dimension(block.model, block.basis, p, q, task.zero_field_cutoff) for block, _ in blocks]
        for i, ((block, select), dimension) in enumerate(zip(blocks, dimensions, strict=True)):
            count = select.count(q, dimension=dimension) or dimension
            info = dict(p=p, q=q, dimension=dimension, n_levels=block.basis.levels(p, q) if p else 0,
                        plane_wave_cutoff=task.zero_field_cutoff)
            if p:
                info['flavor_levels'] = block.basis.flavor_levels(p, q, block.model.flavors)
            block_edges = None
            if local_edges is not None and len(merged) == sum(dimensions):
                local = local_edges[local_edges[:, 2] == i]
                if np.array_equal(local[:, 3], np.arange(dimension)):
                    block_edges = local[:, 4:]
            if block_edges is None and ids is not None and ranks is not None and energies is not None:
                keep = ids[start:stop] == i
                local = ranks[start:stop][keep]
                if (len(local) == len(points)*count and
                        np.all(keep.reshape(len(points), -1).sum(axis=1) == count) and
                        np.all(local.reshape(-1, count) == np.arange(count))):
                    values = energies[start:stop][keep].reshape(-1, count)
                    block_edges = sampled_band_ranges(p, q, values)[:, 3:]
            if block_edges is None:
                sig = resume.signature('spectrum', p, q, points, cutoff=task.zero_field_cutoff, config=block)
                cached = resume.load(sig, select, q)
                if cached is None:
                    raise ValueError(f'Incomplete independent channel {i} at {p}/{q}: supply the original '
                                     'channel checkpoints or regenerate the spectrum with the run command')
                arrays, meta = cached
                block_edges = sampled_band_ranges(p, q, arrays['energy_eV'][:, :count])[:, 3:]
                info = meta['info']
            edges[i].append(block_edges)
            for name in counts:
                counts[name].append(reference_from_record(block, info, name)[0])
        for name in counts:
            references[name].append(counts[name])
    return edges, references


def _archive_ranges(data):
    if 'band_ranges' in data:
        ranges = data['band_ranges']
        if len(ranges):
            return ranges
    # Earlier Wannier-only exports kept the momentum-major, band-minor eigenvalues.
    if not all(key in data for key in ('flux_offsets', 'energy_eV', 'band')):
        raise ValueError('Redrawing gaps requires complete band edges or momentum-resolved band energies')
    offsets, energies, ranks = data['flux_offsets'], data['energy_eV'], data['band']
    blocks = []
    for (p, q), i, j in zip(data['flux_pairs'], offsets[:-1], offsets[1:], strict=True):
        n = int(ranks[i:j].max(initial=-1)) + 1
        if not n or (j-i) % n or not np.all(ranks[i:j].reshape(-1, n) == np.arange(n)):
            raise ValueError(f'Incomplete momentum-resolved band ranks at {p}/{q}')
        blocks.append(sampled_band_ranges(p, q, energies[i:j].reshape(-1, n)))
    return np.concatenate(blocks)


def _archive_reference(config, data, name, task):
    if name == 'bottom':
        return np.zeros(len(data['flux_pairs']))
    if 'dimensions' in data:
        if name == 'top':
            return data['dimensions']
        from .kinetic import has_chiral_flavor_symmetry
        if name == 'neutrality' and has_chiral_flavor_symmetry(config.model.kinetic):
            return np.asarray(data['dimensions'])/2
    for prefix, configured in (('wannier', task.density_reference),
                               ('gap_chern', task.gap_chern.density_reference if task.gap_chern else None)):
        key = prefix + '_reference_bands'
        if key in data and str(data.get(prefix + '_density_reference', configured)) == name:
            return data[key]
    raise ValueError(f'This spectrum archive lacks the reference counts for {name} filling')


def _flux_slices(ranges):
    breaks = np.flatnonzero(np.any(ranges[1:, :2] != ranges[:-1, :2], axis=1)) + 1
    return np.split(ranges, breaks)


def archive_gap_data(config, task, data):
    """Derive both gap tables from their physical source, even for already-labeled archives."""
    names = {task.density_reference} if task.gap_threshold is not None else set()
    if task.gap_chern is not None:
        names.add(task.gap_chern.density_reference)
    if not names:
        return data
    pairs, ranges = data['flux_pairs'], _archive_ranges(data)
    window = task.selection.energy_window
    groups = _flux_slices(ranges)
    if [tuple(group[0, :2]) for group in groups] != list(map(tuple, pairs)):
        raise ValueError('The band ranges must cover the archived flux pairs in order')
    multiple = len(config.external_flavors) > 1
    if 'external_flavor_labels' in data and len(data['external_flavor_labels']) != len(config.external_flavors):
        raise ValueError('The external channels in the spectrum and case input differ')
    if multiple:
        if 'gap_channel_band_ranges' in data and all('gap_channel_reference_' + name in data for name in names):
            channel_ranges = data['gap_channel_band_ranges']
            edges = [[group[:, 4:] for group in _flux_slices(channel_ranges[channel_ranges[:, 2] == i])]
                     for i in range(len(config.external_flavors))]
            refs = {name: data['gap_channel_reference_' + name] for name in names}
        else:
            edges, refs = _archived_channel_gap_inputs(config, task, data, names)
        limits = [len(group) for group in groups]
        tables = {name: _channel_sum_for(pairs, edges, refs[name], limits, window) for name in names}
        references = {name: np.sum(refs[name], axis=1) for name in names}
    else:
        references = {name: _archive_reference(config, data, name, task) for name in names}
        tables = {name: label_gaps(pairs, ranges, ref, window=window) for name, ref in references.items()}
    updates = dict(band_ranges=ranges, gap_label_method='channel_sum' if multiple else 'descending_q')
    if task.gap_chern is not None:
        name = task.gap_chern.density_reference
        updates['gap_chern'], updates['gap_chern_links'] = tables[name]
        updates.update(gap_chern_density_reference=name, gap_chern_reference_bands=references[name])
    if task.gap_threshold is not None:
        name = task.density_reference
        sign = -1 if name == 'top' else 1
        fan, labels = wannier_gap_table(tables[name][0], sign, window)
        bounds = [0., 0.]
        for (_, q), bands, ref in zip(pairs, groups, references[name], strict=True):
            if window is not None:
                bands = bands[(bands[:, 4] > window[0]) & (bands[:, 3] <= window[1])]
            if len(bands):
                ends = sign * (np.array([bands[0, 2], bands[-1, 2]+1])-ref) / q
                bounds = [min(bounds[0], *ends), max(bounds[1], *ends)]
        updates.update(wannier_gaps=fan, wannier_gap_chern=labels, wannier_density_reference=name,
                       wannier_reference_bands=references[name], wannier_density_sign=sign,
                       wannier_density_bounds=[min(bounds[0], fan[:, 3].min(initial=0.)),
                                               max(bounds[1], fan[:, 3].max(initial=0.))])
    return ChainMap(updates, data)


def relabel_external_archive(config, task, data, window=None):
    """Return updated gap fields for case scripts using the legacy archive reader."""
    if task.gap_threshold is None and task.gap_chern is None:
        return {'gap_label_method': 'channel_sum'}
    task = replace(task, selection=replace(task.selection, energy_window=window))
    return archive_gap_data(config, task, data).maps[0]


def _file_digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def run_spectrum(config, emit=print, *, resume=None):
    task = config.spectrum
    directory = config.input_path.parent
    columns = {key: [] for key in ('p', 'q', 'flux', 'k1', 'k2', 'band', 'energy_eV', 'boundary_weight')}
    multiple = len(config.external_flavors) > 1
    state_keys = ('energy_eV', 'boundary_weight')
    if multiple:
        columns.update(external_flavor=[], flavor_band=[])
        state_keys += ('external_flavor', 'flavor_band')
    ranges, records, offsets = [], [], [0]
    flavor_ranges = []
    window = task.selection.energy_window
    selection = replace(task.selection, energy_window=None)
    wannier = task.gap_threshold is not None
    chern = task.gap_chern
    reference_names = {task.density_reference} if wannier else set()
    if chern is not None:
        reference_names.add(chern.density_reference)
    channel_edges = [[] for _ in config.external_flavors]
    channel_refs = {name: [] for name in reference_names}
    rank_limits = []
    chern_references = []
    references, density_bounds = [], [0., 0.]
    jobs = []
    for p, q, shape, points in spectrum_meshes(task):
        signatures = [] if resume is None else [resume.signature('spectrum', p, q, points,
            cutoff=task.zero_field_cutoff, config=b) for b in config.block_configs()]
        jobs.append((p, q, shape, points, signatures))
    grid_count = len(jobs)*len(config.external_flavors)
    if resume is not None:
        if task.ranges:
            resume.rename_range_exports()
        resume.prepare('spectrum', [s for job in jobs for s in job[-1]], emit)
    view_settings = asdict(task)
    view_settings.pop('dos')  # Independent postprocessing of this export.
    view_settings.pop('chern_loop')  # The full-zone wavefunction calculation has its own grids.
    view = None if resume is None else resume.view_signature('spectrum', dict(
        grids=[job[-1] for job in jobs], task=view_settings))
    previous = None if resume is None else resume.previous_view('spectrum', view)
    archive = directory/'data'/'spectrum.npz'
    if previous is not None and reference_names:
        # The input and paths alone cannot detect a replaced, width-filtered gap table.
        hashes = previous[1].get('gap_export_sha256', {})
        if not hashes or any(_file_digest(directory / name) != saved for name, saved in hashes.items()):
            emit('Rebuild spectrum gap exports from grids: gap data or figures have changed')
            previous = None
    if previous is not None:
        info = previous[1]
        info.pop('gap_export_sha256', None)
        info['resume'] = dict(reused_grids=grid_count, calculated_grids=0)
        for p, q in task.fluxes:
            for i in range(len(config.external_flavors)):
                resume.event('spectrum', p, q, True, block_id=i)
        emit(f'Reuse spectrum exports and figures: parameters unchanged ({len(jobs)} fluxes)')
        return previous[0], info
    reused_grids = 0
    if task.max_flux_step is not None:
        emit(f'Spectrum flux sampling: {len(task.fluxes)}/{task.candidate_count} candidates, '
             f'maximum new gap = {task.max_flux_step:g}')
    for job, (p, q, shape, points, signatures) in enumerate(jobs, 1):
        blocks = block_selections(config, selection, p, q, task.zero_field_cutoff)
        block_arrays, infos = [], []
        for i, (block, local_selection) in enumerate(blocks):
            if len(blocks) > 1:
                emit(f'Spectrum external flavor {i}: {config.external_flavors[i].label}')
            values, info, reused = _block_grid(block, p, q, points, shape, local_selection,
                signatures[i] if resume is not None else None, resume, emit)
            block_arrays.append(values)
            infos.append(info)
            reused_grids += int(reused)
            if resume is not None:
                resume.event('spectrum', p, q, reused, block_id=i)
        arrays = merge_states(block_arrays, selection, q)
        info = joint_diagnostics(config, infos, arrays)
        energies = arrays['energy_eV']
        # All selected bands are saved, including energies outside plot and gap windows.
        row, band = np.indices(energies.shape).reshape(2, -1)
        records.append(info)
        if multiple and reference_names:
            rank_limits.append(energies.shape[1])
            for edges, values in zip(channel_edges, block_arrays, strict=True):
                edges.append(sampled_band_ranges(p, q, values['energy_eV'])[:, 3:])
        counts = {}
        for name in sorted(reference_names):
            refs = [reference_from_record(block, record, name)
                    for (block, _), record in zip(blocks, infos)]
            counts[name] = sum(ref[0] for ref in refs), refs[0][1]
            if multiple:
                channel_refs[name].append([ref[0] for ref in refs])
        if chern is not None:
            chern_references.append(counts[chern.density_reference][0])
        if wannier:
            reference, direction = counts[task.density_reference]
            references.append(reference)
            info['wannier_reference_bands'] = reference
            displayed = np.ones(energies.shape, bool) if window is None else (energies > window[0]) & (energies <= window[1])
            displayed_bands = np.flatnonzero(displayed.any(axis=0))
            if displayed_bands.size:
                edges = direction*(np.array([displayed_bands.min(), displayed_bands.max()+1])-reference)/q
                density_bounds[0] = min(density_bounds[0], *edges)
                density_bounds[1] = max(density_bounds[1], *edges)
        count = len(row)
        columns['p'].append(np.full(count, p, dtype=int))
        columns['q'].append(np.full(count, q, dtype=int))
        columns['flux'].append(np.full(count, p/q))
        columns['k1'].append(points[row, 0])
        columns['k2'].append(points[row, 1])
        columns['band'].append(band)
        for key in state_keys:
            columns[key].append(arrays[key].ravel())
        offsets.append(offsets[-1]+count)
        if task.ranges or wannier or chern is not None:
            band_rows = sampled_band_ranges(p, q, energies)
            ranges.extend(band_rows)
            if task.ranges and multiple:
                flavor_ranges.extend(_flavor_ranges(p, q, arrays, len(blocks)))
        emit(f'Spectrum progress: {job}/{len(task.fluxes)} ({100*job/len(task.fluxes):.1f}%)')
    packed = {key: np.concatenate(parts) for key, parts in columns.items()}
    packed.update(flux_mode=task.flux_mode,
                  n_levels_per_flux=[config.basis.levels(p,q) if p else 0 for p,q in task.fluxes],
                  flavor_levels_per_flux=[[b.basis.flavor_levels(p,q,b.model.flavors) if p else (0,)*b.model.flavors
                                           for b in config.external_flavors] for p,q in task.fluxes],
                  k_mesh_shapes=[shape for _,_,shape,_ in spectrum_meshes(task)],
                  dimensions=[r['dimension'] for r in records],
                  flux_pairs=np.array(task.fluxes, dtype=int), flux_offsets=np.array(offsets, dtype=int),
                  basis_type_per_flux=np.array([r['basis_type'] for r in records]),
                  band_ranges=np.asarray(ranges, float).reshape(-1, 5),
                  **flavor_metadata(config),
                  wannier_gaps=np.empty((0, 7)),
                  a1_A=np.asarray(config.model.a1), a2_A=np.asarray(config.model.a2),
                  k_magnetic_fractional=np.column_stack((packed['k1'], packed['k2']/packed['q'])),
                  k_coordinates='k = k1*b1/q + k2*b2/q',
                  mesh_domain='reduced', mesh_center='Gamma')
    if multiple:
        packed['external_band_ranges'] = np.asarray(flavor_ranges, float).reshape(-1, 6)
    if multiple and reference_names:
        # A global band-count cutoff can remove part of a local band at some momenta.
        # Keep the complete pre-merge edges and reference counts for independent redraws.
        packed['gap_channel_band_ranges'] = np.concatenate([
            np.column_stack((np.full(len(edges), p), np.full(len(edges), q), np.full(len(edges), i),
                             np.arange(len(edges)), edges))
            for i, block in enumerate(channel_edges)
            for (p, q), edges in zip(task.fluxes, block, strict=True)])
        for name, counts in channel_refs.items():
            packed['gap_channel_reference_' + name] = np.asarray(counts)
    if wannier:
        packed.update(wannier_density_reference=task.density_reference,
                      wannier_reference_bands=np.array(references),
                      wannier_density_sign=direction,
                      wannier_density_bounds=np.array(density_bounds))
    info = dict(flux_mode=task.flux_mode, k_coordinates='k = k1*b1/q + k2*b2/q', mesh_domain='reduced', mesh_center='Gamma',
                k_mesh_q1=list(task.k_mesh), k_mesh_min=list(task.k_mesh_min),
                energy_unit='eV', point_count=len(packed['energy_eV']),
                candidate_flux_count=task.candidate_count, selected_flux_count=len(task.fluxes),
                max_flux_step=task.max_flux_step, ranges_enabled=task.ranges,
                band_index='zero-based global sorted rank',
                saved_eigenvalues='all selected bands, independent of energy windows',
                postprocess_energy_window_eV=window,
                band_range_scope='sampled k-mesh extrema of all selected bands',
                band_range_columns=['p', 'q', 'band', 'energy_min_eV', 'energy_max_eV'],
                external_band_range_columns=['p', 'q', 'external_flavor', 'flavor_band', 'energy_min_eV', 'energy_max_eV'],
                wannier_gap_columns=['p', 'q', 'filled_bands', 'density_per_cell', 'lower_eV', 'upper_eV', 'gap_eV'],
                gap_scope='sampled k mesh only, between adjacent computed bands', records=records,
                resume=dict(reused_grids=reused_grids, calculated_grids=grid_count-reused_grids))
    if wannier:
        info.update(wannier_density_reference=task.density_reference,
                    wannier_density_formula='sign*(filled_bands-reference_bands)/q',
                    wannier_density_sign=direction,
                    wannier_density_bounds=density_bounds,
                    wannier_gap_window_eV=window)

    def gap_table(reference_name, totals):
        if multiple:
            return _channel_sum_for(task.fluxes, channel_edges, channel_refs[reference_name], rank_limits, window)
        return label_gaps(task.fluxes, packed['band_ranges'], totals, window=window)

    method = 'channel_sum' if multiple else 'descending_q'
    if chern is not None:
        labels, links = gap_table(chern.density_reference, chern_references)
        packed.update(gap_label_method=method, gap_chern=labels, gap_chern_links=links,
                      gap_chern_reference_bands=np.asarray(chern_references),
                      gap_chern_density_reference=chern.density_reference)
        tracked = int(np.isfinite(labels['C']).sum())
        info['gap_chern'] = dict(**asdict(chern), gap_count=len(labels), tracked_count=tracked,
            columns=list(GAP_DTYPE.names), filling='(filled_bands-reference_bands)/q',
            congruence='relative_rank = p*C + q*s, C_mod_q in [0,q)',
            assignment=method,
            missing_value='NaN for undetermined labels', links='zero-based row pairs in gap_chern')
        emit(f'Gap Chern: tracked {tracked}/{len(labels)} sampled gaps, {len(links)} intervals')
    if wannier:
        if chern is not None and chern.density_reference == task.density_reference:
            fan_gaps = labels
        else:
            fan_gaps, _ = gap_table(task.density_reference, references)
        table, fan_labels = wannier_gap_table(fan_gaps, direction, window)
        packed.update(wannier_gaps=table, wannier_gap_chern=fan_labels)
        if len(table):
            packed['wannier_density_bounds'] = np.array([min(density_bounds[0], table[:, 3].min()),
                                                         max(density_bounds[1], table[:, 3].max())])
            info['wannier_density_bounds'] = packed['wannier_density_bounds'].tolist()
        packed['gap_label_method'] = method
    if resume is not None:
        resume.begin_view('spectrum')
    save_npz(archive, **packed)
    paths = [archive,
             save_table(directory/'data'/'spectrum.dat',
                        np.column_stack([packed[key] for key in columns]),
                        'k = k1*b1/q + k2*b2/q; Gamma-centered reduced mesh\ncolumns: '+' '.join(columns))]
    if task.ranges:
        paths.append(save_table(directory/'data'/'hofstadter_bands.dat', packed['band_ranges'],
                     'sampled k-mesh extrema; band = zero-based global sorted rank\n'
                     'columns: '+' '.join(info['band_range_columns'])))
        if multiple:
            paths.append(save_table(directory/'data'/'hofstadter_bands_by_flavor.dat', packed['external_band_ranges'],
                         'columns: '+' '.join(info['external_band_range_columns'])))
    if chern is not None:
        # Keep the text export's scalar columns stable. The NPZ also retains per-channel ranks and labels.
        names = GAP_DTYPE.names
        paths.append(save_table(directory/'data'/'spectrum_gap_chern.dat',
                     np.column_stack([labels[key] for key in names]),
                     'Signed electron filling relative to '+chern.density_reference+
                     '. Undetermined labels are NaN.\ncolumns: '+' '.join(names)))
    if config.plot.enabled:
        from .plotting import _render_spectrum
        paths.extend(_render_spectrum(config, task, packed))
    cache_info = dict(info)
    if reference_names and resume is not None:
        gap_outputs = {'spectrum.npz', 'spectrum_gap_chern.dat'}
        gap_figures = {'spectrum_gap_chern', 'wannier', 'wannier_density'}
        cache_info['gap_export_sha256'] = {
            str(path.relative_to(directory)): _file_digest(path) for path in paths
            if path.name in gap_outputs or (path.parent.name == 'figure' and path.stem in gap_figures)}
    paths.append(save_json(directory/'data'/'spectrum.json', info))
    if resume is not None:
        resume.finish_view('spectrum', view, paths, cache_info)
    return paths, info
