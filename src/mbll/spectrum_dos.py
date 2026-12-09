"""Gaussian spectral measures per primitive cell on a rational flux scan."""
from dataclasses import asdict
import hashlib

import numpy as np
from scipy.integrate import trapezoid
from scipy.special import ndtr
from threadpoolctl import threadpool_limits

from .geometry import FLUX_QUANTUM_T_A2
from .perturbative_density import _require_gap
from .perturbative_dos import dos_and_count, interpolate_mesh, primitive_poles
from .resume import calculation_signature, digest, source_hashes
from .sampling import magnetic_mesh, mesh_shape
from .storage import save_npz, save_table


def sampled_gaussian(grid, energies, q, n_k, eta):
    """Each archived (magnetic momentum, subband) carries 1/(q*n_k) states."""
    values = np.asarray(energies).ravel()
    if not np.all(np.isfinite(values)):
        raise ValueError('The selected spectrum contains a nonfinite eigenvalue')
    sigma = eta/np.sqrt(2*np.log(2))
    dos, count = np.zeros(len(grid)), np.zeros(len(grid))
    batch = max(1, 262144//len(grid))
    for start in range(0, values.size, batch):
        t = (grid[:, None]-values[start:start+batch])/sigma
        dos += np.exp(-.5*t*t).sum(axis=1)
        count += ndtr(t).sum(axis=1)
    return dos/(q*n_k*sigma*np.sqrt(2*np.pi)), count/(q*n_k)


def _energy_axis(settings, energies):
    bounds = settings.energy_window_eV
    if bounds is None:
        pad = 10*settings.eta_eV
        bounds = float(energies.min())-pad, float(energies.max())+pad
    size = max(2, int(np.ceil((bounds[1]-bounds[0])/settings.energy_step_eV))+1)
    return np.linspace(*bounds, size)


def exact_scan(task, archive, grid):
    pairs = archive['flux_pairs']
    if not np.array_equal(pairs, task.fluxes):
        raise ValueError('Spectrum and DOS have different flux lists')
    offsets = archive['flux_offsets']
    energies, ranks = archive['energy_eV'], archive['band']
    dos = np.empty((len(pairs), len(grid)))
    counts = np.empty_like(dos)
    meshes, rank_edges, rank_means, rank_offsets, masses = [], [], [], [0], []
    for i, (p, q) in enumerate(pairs):
        shape = mesh_shape(q, task.k_mesh, task.k_mesh_min)
        n_k = int(np.prod(shape))
        sl = slice(offsets[i], offsets[i+1])
        # run_spectrum saves all global ranks contiguously at each momentum.
        bands = energies[sl].reshape(n_k, -1)
        if not np.all(ranks[sl].reshape(bands.shape) == np.arange(bands.shape[1])):
            raise ValueError(f'Incomplete spectrum ranks at flux {p}/{q}')
        dos[i], counts[i] = sampled_gaussian(grid, energies[sl], q, n_k, task.dos.eta_eV)
        meshes.append(shape)
        masses.append(bands.shape[1]/q)
        rank_offsets.append(rank_offsets[-1]+bands.shape[1])
        rank_edges.append(np.column_stack((bands.min(axis=0), bands.max(axis=0))))
        rank_means.append(bands.mean(axis=0))
    return dict(dos_per_cell_eV=dos, idos_per_cell=counts, k_mesh=np.asarray(meshes),
        mass_per_cell=np.asarray(masses), rank_offsets=np.asarray(rank_offsets),
        rank_edges_eV=np.concatenate(rank_edges), rank_mean_eV=np.concatenate(rank_means))


def _pole_signature(config, weak, sources):
    grid = calculation_signature(config, 'dos_poles', 0, 1, magnetic_mesh(1, weak.k_mesh),
                                 sources, cutoff=weak.cutoff)
    return digest(dict(grid=grid, order=weak.order, sources=[
        sources['src/perturbative_dos.py'], sources['src/perturbative_density.py']]))


def _zero_field_poles(config, weak, path, signature, force, emit):
    if path.exists() and not force:
        with np.load(path, allow_pickle=False) as old:
            if str(old['signature']) == signature:
                emit('Reuse primitive-cell magnetic resolvent residues')
                return old['band_edges_eV'], old['residues']
    # Small dense products dominate the ordered resolvent recursion.
    with threadpool_limits(limits=config.solver.threads or 1, user_api='blas'):
        energies, poles = primitive_poles(config.model, weak, emit, workers=weak.workers)
    save_npz(path, band_edges_eV=energies, residues=poles, k_mesh=weak.k_mesh,
             cutoff=weak.cutoff, signature=signature, signed_field_variable='b=eB/hbar in Angstrom^-2')
    return energies, poles


def weak_coefficients(grid, energies, poles, area, weak, eta):
    """Continuum star-resolvent coefficients in powers of signed flux per cell."""
    fine = interpolate_mesh(energies, weak.integration_mesh)
    lowest = fine[:, :, 0].ravel()
    gap = float(fine[:, :, 1].min()-lowest.max())
    _require_gap(lowest.max(), fine[:, :, 1].min(), 'Interpolated isolated lowest-band DOS')
    n = np.arange(weak.order+1)
    scaled = poles*((2*np.pi/area)**n)[:, None]
    weights = interpolate_mesh(scaled, weak.integration_mesh).reshape(-1, *poles.shape[-2:])
    mass = weights[:, :, 0].mean(axis=0)
    if abs(mass[1]) > .5:
        raise ValueError('Assigning q levels requires a zero-Chern isolated band. '
                         f'The linear spectral-weight coefficient is {mass[1]:.5g} states per flux.')
    # The same primitive BZ integral serves every member of the scan.
    with threadpool_limits(limits=1, user_api='blas'):
        dos, count = dos_and_count(grid, lowest, weights, eta, 'gaussian')
    return dict(dos_coeff_per_cell_eV=dos, idos_coeff_per_cell=count, mass_coeff_per_cell=mass,
                primitive_band_edges_eV=np.array([lowest.min(), lowest.max()]), primitive_gap_eV=gap)


def flux_expansion(coeff, fluxes, truncations):
    powers = np.asarray(fluxes)[:, None]**np.arange(len(coeff))
    return np.asarray([powers[:, :n+1] @ coeff[:n+1] for n in truncations])


def _cached_coefficients(path, signature):
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            if 'coefficient_signature' in data and str(data['coefficient_signature']) == signature:
                return {key: data[key] for key in ('dos_coeff_per_cell_eV', 'idos_coeff_per_cell',
                    'mass_coeff_per_cell', 'primitive_band_edges_eV', 'primitive_gap_eV')}
    return None


def _zero_mesh_check(grid, energies, pairs, exact, eta):
    zero = np.flatnonzero(pairs[:, 0] == 0)
    if not zero.size:
        return {}
    i = zero[0]
    native = exact['k_mesh'][i]
    primitive = np.array(energies.shape[:2])
    if np.any(primitive % native):
        return {}
    # Both uniform meshes use the same Gamma-centered fractional convention.
    idx = [(np.arange(m)-m//2)*(n//m)+n//2 for n, m in zip(primitive, native)]
    values = energies[:, :, 0][np.ix_(*idx)]
    curve, _ = sampled_gaussian(grid, values, 1, values.size, eta)
    reference = exact['dos_per_cell_eV'][i]
    norm = np.linalg.norm(reference)
    return dict(zero_native_k_mesh=native, zero_native_dos_per_cell_eV=curve,
                zero_native_relative_L2=float(np.linalg.norm(curve-reference)/norm) if norm else np.nan)


def filling_crossings(grid, count, targets):
    """First and last roots and multiplicity of the sampled, piecewise-linear IDOS."""
    first = np.full(len(targets), np.nan)
    last = first.copy()
    multiplicity = np.zeros(len(targets), dtype=int)
    steps = np.diff(grid)
    for j, target in enumerate(targets):
        diff = count-target
        equal = np.flatnonzero(diff == 0)
        # Store both ends if a level lies on an exactly flat interval.
        runs = np.split(equal, np.flatnonzero(np.diff(equal) != 1)+1) if equal.size else []
        on_grid = [grid[idx] for run in runs for idx in np.unique(run[[0, -1]])]
        crossing = np.flatnonzero(((diff[:-1] < 0) & (diff[1:] > 0)) |
                                  ((diff[:-1] > 0) & (diff[1:] < 0)))
        roots = grid[crossing]-diff[crossing]*steps[crossing]/(count[crossing+1]-count[crossing])
        roots = np.r_[on_grid, roots]
        if roots.size:
            multiplicity[j] = roots.size
            last[j] = roots.max()
            # A cropped lower tail cannot establish a first passage.
            if count[0] <= target:
                first[j] = roots.min()
    return first, last, multiplicity


def rank_comparison(grid, exact, perturbative, pairs):
    """Invert each DOS separately at the midpoint and quartiles of every filling bin."""
    offsets = exact['rank_offsets']
    if not np.array_equal(np.diff(offsets), pairs[:, 1]):
        raise ValueError('The lowest-band perturbative comparison needs all q sampled ranks at each flux')
    count_curves = [exact['idos_per_cell'], *perturbative['idos_per_cell']]
    shape = (len(count_curves), int(offsets[-1]), 3)
    first, last, multiplicity = np.empty(shape), np.empty(shape), np.empty(shape, dtype=int)
    fractions = np.array([.25, .50, .75])
    fillings = np.empty(shape[1:])
    for i, (_, q) in enumerate(pairs):
        sl = slice(offsets[i], offsets[i+1])
        fillings[sl] = (np.arange(q)[:, None]+fractions)/q
        for method, cdf in enumerate(count_curves):
            roots = filling_crossings(grid, cdf[i], fillings[sl].ravel())
            for out, values in zip((first, last, multiplicity), roots):
                out[method, sl] = values.reshape(q, 3)
    return dict(filling_per_cell=fillings, first_crossing_eV=first, last_crossing_eV=last,
                crossing_count=multiplicity, rank_offsets=offsets)


def _error_table(grid, flux_pairs, exact, weak, ranks):
    rows = []
    exact_dos = exact['dos_per_cell_eV']
    for i, (p, q) in enumerate(flux_pairs):
        sl = slice(*ranks['rank_offsets'][i:i+2])
        norm = trapezoid(exact_dos[i]**2, grid)
        for j, n in enumerate(weak['orders']):
            d = weak['dos_per_cell_eV'][j, i]
            mid = ranks['first_crossing_eV'][j+1, sl, 1]
            roots = ranks['crossing_count'][j+1, sl, 1]
            delta = mid-exact['rank_mean_eV'][sl]
            finite = np.isfinite(delta)
            rmse = np.sqrt(np.mean(delta[finite]**2)) if finite.any() else np.nan
            smooth_delta = mid-ranks['first_crossing_eV'][0, sl, 1]
            available = np.isfinite(smooth_delta)
            smooth_rmse = np.sqrt(np.mean(smooth_delta[available]**2)) if available.any() else np.nan
            rows.append((p, q, p/q, n, d.min(), d.max(), trapezoid(np.maximum(-d, 0.), grid),
                trapezoid(d, grid), weak['mass_per_cell'][j, i], trapezoid(exact_dos[i], grid),
                np.sqrt(trapezoid((d-exact_dos[i])**2, grid)/norm) if norm > 0 else np.nan,
                np.count_nonzero(roots > 1), np.count_nonzero(~finite), rmse, smooth_rmse))
    return np.asarray(rows)


def _level_table(path, pairs, exact, weak, ranks):
    index = np.concatenate([np.arange(1, q+1) for _, q in pairs])
    columns = [*np.repeat(pairs, pairs[:, 1], axis=0).T, index, ranks['filling_per_cell'][:, 1],
               *exact['rank_edges_eV'].T, exact['rank_mean_eV'], ranks['first_crossing_eV'][0, :, 1]]
    names = ['p', 'q', 'rank_1based', 'filling', 'LL_min_eV', 'LL_max_eV', 'LL_mean_eV', 'LL_quantile_eV']
    for j, n in enumerate(weak['orders'], 1):
        columns.extend((ranks['first_crossing_eV'][j, :, 1], ranks['last_crossing_eV'][j, :, 1],
                        ranks['crossing_count'][j, :, 1]))
        names.extend((f'N{n}_first_eV', f'N{n}_last_eV', f'N{n}_crossings'))
    return save_table(path, np.column_stack(columns), ' '.join(names))


def run_spectrum_dos(config, emit=print, *, resume=None):
    task = config.spectrum
    settings, directory = task.dos, config.input_path.parent/'data'
    spectrum = directory/'spectrum.npz'
    sources = resume.sources if resume is not None else source_hashes()
    weak = settings.perturbation
    pole_id = _pole_signature(config, weak, sources) if weak else None
    with spectrum.open('rb') as stream:
        spectrum_id = hashlib.file_digest(stream, 'sha256').hexdigest()
    if resume is not None:
        view = resume.view_signature('spectrum_dos', dict(spectrum=spectrum_id, poles=pole_id,
            settings=asdict(settings), plot_window=task.plot_window))
        previous = resume.previous_view('spectrum_dos', view)
        if previous is not None:
            emit('Reuse Gaussian flux-scan DOS and figures')
            return previous
        resume.begin_view('spectrum_dos')
    with np.load(spectrum, allow_pickle=False) as saved:
        grid = _energy_axis(settings, saved['energy_eV'])
        pairs = saved['flux_pairs']
        exact = exact_scan(task, saved, grid)
    phi = pairs[:, 0]/pairs[:, 1]
    common = dict(energy_eV=grid, flux_pairs=pairs, flux=phi, field_T=phi*FLUX_QUANTUM_T_A2/config.model.lattice.area,
                  kernel='gaussian', eta_eV=settings.eta_eV, sigma_eV=settings.eta_eV/np.sqrt(2*np.log(2)),
                  primitive_cell_area_A2=config.model.lattice.area, dos_unit='states / (eV primitive cell)')
    paths = [save_npz(directory/'spectrum_dos.npz', **common, **exact, spectrum_sha256=spectrum_id)]
    info = dict(flux_count=len(phi), energy_points=len(grid), eta_eV=settings.eta_eV,
        eigenvalue_weight='1/(q*N_k) per primitive cell', energy_window_eV=grid[[0,-1]].tolist())
    emit(f'Gaussian Bloch-LL DOS from the spectrum meshes at {len(phi)} fluxes')
    perturbative, ranks = None, None
    if weak:
        raw_path = directory/'spectrum_dos_poles.npz'
        force = resume is not None and resume.force
        energies, poles = _zero_field_poles(config, weak, raw_path, pole_id, force, emit)
        weak_path = directory/'spectrum_dos_perturbation.npz'
        coeff_id = digest(dict(poles=pole_id, mesh=weak.integration_mesh, eta=settings.eta_eV,
            energy_axis=[float(grid[0]), float(grid[-1]), len(grid)], source=sources['src/spectrum_dos.py']))
        coeff = None if force else _cached_coefficients(weak_path, coeff_id)
        if coeff is None:
            emit(f'Gaussian primitive-BZ integral on {weak.integration_mesh}, {len(grid)} energies')
            coeff = weak_coefficients(grid, energies, poles, config.model.lattice.area, weak, settings.eta_eV)
        else:
            emit('Reuse Gaussian continuum DOS and IDOS coefficients on the common energy grid')
        orders = np.unique([*range(2, weak.order+1, 2), weak.order])
        perturbative = dict(coeff, orders=orders,
            dos_per_cell_eV=flux_expansion(coeff['dos_coeff_per_cell_eV'], phi, orders),
            idos_per_cell=flux_expansion(coeff['idos_coeff_per_cell'], phi, orders),
            mass_per_cell=flux_expansion(coeff['mass_coeff_per_cell'], phi, orders))
        perturbative.update(_zero_mesh_check(grid, energies, pairs, exact, settings.eta_eV))
        ranks = rank_comparison(grid, exact, perturbative, pairs)
        stats = _error_table(grid, pairs, exact, perturbative, ranks)
        paths.extend([raw_path, save_npz(weak_path, **common, **perturbative, coefficient_signature=coeff_id,
            pole_signature=pole_id, cutoff=weak.cutoff, k_mesh=weak.k_mesh, integration_mesh=weak.integration_mesh),
            save_npz(directory/'spectrum_dos_levels.npz', flux_pairs=pairs, **ranks,
                methods=['Bloch-LL Gaussian', *[f'order {n}' for n in orders]],
                rank_edges_eV=exact['rank_edges_eV'], rank_mean_eV=exact['rank_mean_eV']),
            _level_table(directory/'spectrum_dos_levels.dat', pairs, exact, perturbative, ranks),
            save_table(directory/'spectrum_dos_errors.dat', stats, 'p q flux order dos_min dos_max '
                'negative_mass_per_cell signed_window_mass_per_cell all_energy_mass_per_cell exact_window_mass_per_cell '
                'relative_L2_DOS ambiguous_midpoints missing_midpoints rms_vs_kmean_eV rms_vs_LL_quantile_eV')])
        info.update(orders=orders.tolist(), primitive_gap_eV=float(coeff['primitive_gap_eV']),
                    rank_count=int(ranks['rank_offsets'][-1]), interpolation='piecewise-linear integrated DOS',
                    first_passage='lowest crossing of each absolute filling, multiplicity retained')
    if config.plot.enabled:
        from .spectrum_dos_plot import plot_scan_dos
        paths.extend(plot_scan_dos(config, common, exact, perturbative, ranks))
    if resume is not None:
        resume.finish_view('spectrum_dos', view, paths, info)
    return paths, info
