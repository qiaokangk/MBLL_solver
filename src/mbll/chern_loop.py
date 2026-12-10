"""Occupied-subspace determinant loops on the full magnetic Brillouin torus."""
from dataclasses import asdict, replace

import numpy as np
from scipy.linalg import eigvalsh

from .calculation import build_solver
from .external import block_selections
from .form_factors import form_factor
from .gap_chern import common_gap_edges
from .model import BlochLL
from .sampling import magnetic_mesh
from .storage import save_npz, save_table
from .wannier import filling_reference


GAP_COLUMNS = np.dtype(
    [(name, 'i8') for name in ('p', 'q', 'nk1', 'nk2', 'filled_bands')] +
    [(name, 'f8') for name in (
        'lower_eV', 'upper_eV', 'width_eV', 'reference_bands', 'nu_rel',
        'C_occ_raw', 'C_occ', 'C_loop', 'C_natural', 'C_diophantine',
        'scan_lower_eV', 'scan_upper_eV', 'min_link_singular_value', 'max_plaquette_rad',
        'loop_min_link_singular_value', 'loop_max_plaquette_rad')]
)


def _transport(solver, mesh):
    """Map the target frame to the source cell basis, including both torus seams."""
    if not isinstance(solver, BlochLL):
        lookup = {tuple(g): i for i, g in enumerate(solver.indices)}
        shifts = []
        for step in np.eye(2, dtype=int):
            source = np.array([lookup.get(tuple(g + step), -1) for g in solver.indices])
            shifts.append((np.flatnonzero(source >= 0), source[source >= 0]))

        def plane_wave(frame, axis, k, wrap):
            if not wrap:
                return frame
            cells = frame.reshape(len(solver.indices), solver.flavors, -1)
            sewn = np.zeros_like(cells)
            left, right = shifts[axis]
            sewn[left] = cells[right]
            return sewn.reshape(frame.shape)
        return plane_wave

    p, q = solver.p, solver.q
    sectors = solver.fock_basis.sectors
    transfers = [(-1/(q*mesh[0]), 0), (0, -1/mesh[1])]  # -dk in chemical reciprocal fractions
    factors = []
    for step in transfers:
        f = form_factor(solver.geometry.zeta(step), solver.max_n_levels)
        factors.append(solver.fock_basis.restrict(np.kron(f, np.eye(solver.flavors))))

    def magnetic(frame, axis, k, wrap):
        target = frame[sectors]
        if wrap and axis == 0:
            target = np.roll(target, -1, axis=0)
        if wrap and axis == 1:
            seam = np.exp(-2j*np.pi*(k[0] + np.arange(abs(p)))/p)
            target = seam[:, None, None]*target
        mapped = np.empty_like(frame)
        mapped[sectors] = factors[axis] @ target
        if axis == 0:
            mapped *= np.exp(2j*np.pi*k[1]/(p*mesh[0]))
        return mapped
    return magnetic


def _band_edges(solver, grid):
    low = np.full(solver.bands, np.inf)
    high = -low
    for k in grid.reshape(-1, 2):
        e = eigvalsh(solver.hamiltonian(k), subset_by_index=(0, solver.bands-1), driver='evr')
        low = np.minimum(low, e)
        high = np.maximum(high, e)
    return np.column_stack((low, high))


def _group_cherns(solver, grid, groups):
    """For each [first,stop), return raw C, resolved C, minimum link σ and maximum |phase|."""
    values = {group: (0., 0., 1., 0.) for group in groups if group[0] == group[1]}
    groups = sorted(set(groups) - values.keys())
    if not groups:
        return values
    n1, n2 = grid.shape[:2]
    start, stop = min(g[0] for g in groups), max(g[1] for g in groups)
    transport = _transport(solver, (n1, n2))
    links = np.empty((2, n1, n2, len(groups)), complex)
    min_sv = np.ones(len(groups))

    def row(i):
        return [solver.solve(k, bands=stop).vectors[:, start:stop] for k in grid[i]]

    first = current = row(0)
    for i in range(n1):
        following = first if i == n1-1 else row(i+1)
        for axis in (0, 1):
            overlaps = []
            for j, frame in enumerate(current):
                neighbor = following[j] if axis == 0 else current[(j+1) % n2]
                wrap = (i == n1-1) if axis == 0 else (j == n2-1)
                mapped = transport(neighbor, axis, grid[i, j], wrap)
                overlaps.append(frame.conj().T @ mapped)
            overlaps = np.stack(overlaps)
            for g, (lo, hi) in enumerate(groups):
                sub = overlaps[:, lo-start:hi-start, lo-start:hi-start]
                smallest = np.linalg.svd(sub, compute_uv=False)[:, -1]
                min_sv[g] = min(min_sv[g], smallest.min())
                valid = smallest > 64*np.finfo(float).eps*(hi-lo)
                phases = np.ones(n2, complex)
                if valid.any():
                    # slogdet avoids magnitude underflow for high-rank projectors.
                    with np.errstate(divide='ignore', invalid='ignore'):
                        phases[valid] = np.linalg.slogdet(sub[valid])[0]
                links[axis, i, :, g] = phases
        current = following
    x, y = links
    phases = -np.angle(x * np.roll(y, -1, axis=0) * np.roll(x, -1, axis=1).conj() * y.conj())
    raw = phases.sum(axis=(0, 1))/(2*np.pi)
    max_phase = np.abs(phases).max(axis=(0, 1))
    for i, group in enumerate(groups):
        tol = 64*np.finfo(float).eps*(group[1]-group[0])
        c = raw[i] if min_sv[i] > tol else np.nan
        resolved = np.isfinite(c) and abs(c-round(c)) < 1e-6 and np.pi-max_phase[i] > tol
        values[group] = (c, float(round(c)) if resolved else np.nan, min_sv[i], max_phase[i])
    return values


def _calculate(config, point, reference):
    p, q = point.p, point.q
    task = config.spectrum
    selection = replace(task.selection, energy_window=None)
    solvers = [build_solver(b, p, q, local, zero_cutoff=task.zero_field_cutoff)
               for b, local in block_selections(config, selection, p, q, task.zero_field_cutoff)]
    # Full (b1/q,b2) torus. The spectrum uses a q-times shorter second interval.
    grid = magnetic_mesh(1, (point.nk1, point.nk2)).reshape(point.nk1, point.nk2, 2)
    lower, upper, ranks = common_gap_edges([_band_edges(s, grid) for s in solvers])
    dimension = sum(s.dimension for s in solvers)
    count = selection.count(q, dimension=dimension) or dimension
    filled = ranks.sum(axis=1)
    keep = filled < count
    lower, upper, ranks, filled = lower[keep], upper[keep], ranks[keep], filled[keep]
    refs = [filling_reference(s, reference)[0] for s in solvers]
    shape = ranks.shape
    occupied = np.empty((*shape, 4))
    relative = np.full(shape, np.nan)
    relative_quality = np.full((*shape, 2), np.nan)
    for b, (solver, ref) in enumerate(zip(solvers, refs, strict=True)):
        channel = ranks[:, b]
        groups = {(0, r) for r in channel}
        # At zero field an upper reference can be measured directly from the empty bands.
        holes = p == 0 and reference == 'top' and solver.bands == solver.dimension
        if holes:
            groups.update((r, solver.dimension) for r in channel)
        stats = _group_cherns(solver, grid, groups)
        for i, r in enumerate(channel):
            occupied[i, b] = stats[0, r]
            if p or reference == 'bottom':
                # Each complete kinetic LL multiplet has |p| states and C=sign(p).
                relative[i, b] = stats[0, r][1] - (ref/p if p else 0.)
                relative_quality[i, b] = stats[0, r][2:]
            elif holes:
                relative[i, b] = -stats[r, solver.dimension][1]
                relative_quality[i, b] = stats[r, solver.dimension][2:]
    gaps = np.empty(len(filled), dtype=GAP_COLUMNS)
    for name in GAP_COLUMNS.names:
        if GAP_COLUMNS[name].kind == 'f':
            gaps[name] = np.nan
    gaps['p'], gaps['q'], gaps['nk1'], gaps['nk2'] = p, q, point.nk1, point.nk2
    gaps['filled_bands'], gaps['reference_bands'] = filled, sum(refs)
    delta = filled - sum(refs)
    gaps['nu_rel'] = delta/q
    gaps['lower_eV'], gaps['upper_eV'], gaps['width_eV'] = lower, upper, upper-lower
    gaps['C_occ_raw'], gaps['C_occ'] = occupied[:, :, 0].sum(axis=1), occupied[:, :, 1].sum(axis=1)
    gaps['C_loop'] = relative.sum(axis=1)
    gaps['min_link_singular_value'] = occupied[:, :, 2].min(axis=1)
    gaps['max_plaquette_rad'] = occupied[:, :, 3].max(axis=1)
    gaps['loop_min_link_singular_value'] = relative_quality[:, :, 0].min(axis=1)
    gaps['loop_max_plaquette_rad'] = relative_quality[:, :, 1].max(axis=1)
    if p:
        integral = delta == np.floor(delta)
        residue = (delta[integral].astype(int)*pow(p, -1, q)) % q
        gaps['C_natural'][integral] = np.where(2*residue <= q, residue, residue-q)
    return dict(gaps=gaps, channel_filled_bands=ranks, channel_C_occ=occupied[:, :, 1],
                channel_C_loop=relative, selected_bands=count, channel_reference_bands=refs,
                channel_dimensions=[s.dimension for s in solvers],
                channel_selected_bands=[s.bands for s in solvers])


def _match_scan(data, result, point):
    """Join only the same occupied ranks with overlapping physical energy intervals."""
    gaps = result['gaps']
    rows = {r: i for i, r in enumerate(gaps['filled_bands'])}
    if 'gap_chern' in data:
        labels = data['gap_chern']
        labels = labels[(labels['p'] == point.p) & (labels['q'] == point.q)]
        fields = (labels['filled_bands'], labels['lower_eV'], labels['upper_eV'], labels['C'])
        channels = labels['channel_filled_bands'] if 'channel_filled_bands' in labels.dtype.names else None
    elif 'wannier_gap_chern' in data:
        fan = data['wannier_gaps']
        mask = (fan[:, 0] == point.p) & (fan[:, 1] == point.q)
        fields = (fan[mask, 2], fan[mask, 4], fan[mask, 5], data['wannier_gap_chern'][mask])
        channels = None
        if 'gap_channel_band_ranges' in data:
            edges = data['gap_channel_band_ranges']
            edges = edges[(edges[:, 0] == point.p) & (edges[:, 1] == point.q)]
            channels = np.column_stack([np.searchsorted(edges[edges[:, 2] == b, 5], fields[1], side='right')
                                        for b in range(result['channel_filled_bands'].shape[1])])
    else:
        return
    for j, (rank, lo, hi, c) in enumerate(zip(*fields, strict=True)):
        if rank not in rows:
            continue
        i = rows[rank]
        gaps['scan_lower_eV'][i], gaps['scan_upper_eV'][i] = lo, hi
        if (max(lo, gaps['lower_eV'][i]) < min(hi, gaps['upper_eV'][i])
                and (channels is None or np.array_equal(channels[j], result['channel_filled_bands'][i]))):
            gaps['C_diophantine'][i] = c


def run_chern_loop(config, emit=print, *, resume=None):
    task = config.spectrum
    points = task.chern_loop
    reference = task.gap_chern.density_reference if task.gap_chern else task.density_reference
    directory = config.input_path.parent/'data'
    signatures = []
    if resume is not None:
        for pt in points:
            blocks = [resume.signature('chern_loop', pt.p, pt.q, [], config=b, cutoff=task.zero_field_cutoff)
                      for b in config.block_configs()]
            sources = {f: resume.sources['src/'+f] for f in
                       ('chern_loop.py', 'config.py', 'external.py', 'gap_chern.py', 'wannier.py')}
            signatures.append(dict(kind='chern_loop', **asdict(pt), blocks=blocks, sources=sources,
                                   reference=reference, n_bands=task.selection.n_bands,
                                   bands_per_cell=task.selection.bands_per_cell))
        resume.prepare('chern_loop', signatures, emit)
    results = []
    with np.load(directory/'spectrum.npz', allow_pickle=False) as archive:
        names = ('gap_chern',) if task.gap_chern else ('wannier_gaps', 'wannier_gap_chern', 'gap_channel_band_ranges')
        scan = {name: archive[name] for name in names if name in archive.files}
    for i, point in enumerate(points):
        cache = resume.path(signatures[i]) if resume is not None else None
        reused = cache is not None and cache.exists() and not resume.force
        emit(f'{"Reuse" if reused else "Compute"} determinant loops at {point.p}/{point.q}, '
             f'full mesh {point.nk1} x {point.nk2}')
        if reused:
            with np.load(cache, allow_pickle=False) as saved:
                result = dict(saved)
        else:
            result = _calculate(config, point, reference)
            if cache is not None:
                save_npz(cache, **result)
        if resume is not None:
            resume.event('chern_loop', point.p, point.q, reused)
        _match_scan(scan, result, point)
        results.append(result)
    packed = {key: np.concatenate([r[key] for r in results]) for key in
              ('gaps', 'channel_filled_bands', 'channel_C_occ', 'channel_C_loop')}
    packed.update({key: np.array([r[key] for r in results]) for key in
                   ('selected_bands', 'channel_dimensions', 'channel_selected_bands', 'channel_reference_bands')})
    packed.update(flux_pairs=[(pt.p, pt.q) for pt in points], k_mesh=[(pt.nk1, pt.nk2) for pt in points],
                  density_reference=reference, channel_labels=[b.label for b in config.external_flavors])
    gaps = packed['gaps']
    names = GAP_COLUMNS.names
    paths = [save_npz(directory/'chern_loop.npz', **packed),
             save_table(directory/'chern_loop.dat', np.column_stack([gaps[n] for n in names]),
                        f'Full-zone determinant loops. Signed electron reference = {reference}.\n'+' '.join(names))]
    return paths, dict(mesh_domain='full (b1/q,b2)', density_reference=reference,
                       gap_count=len(gaps), resolved_occupied=int(np.isfinite(gaps['C_occ']).sum()),
                       matched_scan_labels=int(np.isfinite(gaps['C_diophantine']).sum()))
