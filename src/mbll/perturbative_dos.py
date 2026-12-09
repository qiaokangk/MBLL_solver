"""Lowest isolated band DOS from the magnetic star inverse of z-H.

Only zero-field plane-wave eigenpairs are used. At each primitive momentum we
retain the principal part of tr R_n at the first band. Other bands enter all
intermediate matrix products. This spectral projection excludes their Lorentz
tails without dropping their virtual contributions.
"""
from dataclasses import asdict
from functools import lru_cache
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.linalg import eigh
from scipy.signal import resample
from scipy.special import ndtr, ndtri
from .geometry import FLUX_QUANTUM_T_A2
from .perturbative_density import _BlochDerivatives, _partial_orders, _require_gap, _star_products
from .resume import digest, model_signature
from .sampling import magnetic_mesh
from .storage import save_npz, save_table
from .zero_field import PlaneWaveModel


@lru_cache(maxsize=16)
def _resolvent_plan(order, h_keys):
    """Leibniz terms of (z-H) star R = 1, with the ordinary H_0 R on the left."""
    steps = []
    for n in range(order+1):
        for x, y in _partial_orders(order-n):
            target = (n, x, y)
            if target == (0, 0, 0):
                continue
            terms = {}
            for left, right, factor in _star_products(n, x, y):
                if left in h_keys:
                    # Align powers in Laurent series with different pole orders.
                    shift = 2*(n-right[0]) + x+y-right[1]-right[2]
                    terms.setdefault(left, []).append((right, shift, factor))
            steps.append((target, terms))
    return steps


def band_poles(energies, derivatives, order):
    """Return c[n,l-1] multiplying (z-epsilon_0)^(-l) in tr R_n.

    For a momentum derivative (x,y) at field order n, w=2n+x+y.
    Keep powers -w-1 through 2*order-w-1. Each left multiplication by R_0
    lowers the exponent by at most one and increases w by at least one.
    Thus the retained regular terms suffice for every requested residue.
    """
    energies = np.asarray(energies)
    dim, length = len(energies), 2*order+1
    delta = energies[0]-energies[1:]
    if dim > 1:
        _require_gap(energies[0], energies[1], 'Lowest-band resolvent pole')
    root = np.zeros((length, dim, dim), complex)
    root[0, 0, 0] = 1.
    virtual = np.arange(1, dim)
    regular = 1./delta
    for slot in range(1, length):
        root[slot, virtual, virtual] = regular
        regular = -regular/delta
    jets = {(0, 0, 0): root}
    poles = np.zeros((order+1, length))
    poles[0, 0] = 1.
    # Scalar Hessians multiply the entire jet elementwise.
    identity = np.eye(dim)
    h = {key: a[0, 0] if np.array_equal(a, a[0, 0]*identity) else a
         for key, a in derivatives.items()}
    for target, terms in _resolvent_plan(order, tuple(sorted(h))):
        source = np.zeros((length+1, dim, dim), complex)
        for left, products in terms.items():
            combined = np.zeros_like(source)
            for right, shift, factor in products:
                combined[shift:] += factor*jets[right][:length+1-shift]
            matrix = h[left]
            source += matrix*combined if np.ndim(matrix) == 0 else matrix @ combined
        # Divide each eigenbasis row by z-epsilon_a. For a=0 this shifts
        # the series. For virtual bands use (delta_a + u) R = source.
        value = np.empty_like(root)
        value[:, 0] = source[1:, 0]
        if dim > 1:
            value[0, 1:] = source[0, 1:]/delta[:, None]
            for slot in range(1, length):
                value[slot, 1:] = (source[slot, 1:]-value[slot-1, 1:])/delta[:, None]
        jets[target] = value
        n, x, y = target
        if x == y == 0:
            principal = value[:2*n+1][::-1].trace(axis1=1, axis2=2)
            poles[n, :2*n+1] = principal.real
    return poles


def _pole_samples(model, task, points):
    solver = PlaneWaveModel(model, task.cutoff)
    symbols = _BlochDerivatives(solver, task.order)
    energies = np.empty((len(points), 2))
    poles = np.empty((len(points), task.order+1, 2*task.order+1))
    for index, k in enumerate(points):
        h = solver.hamiltonian(k)
        e, u = eigh(h if np.any(h.imag) else h.real, driver='evd')
        energies[index] = e[:2]
        poles[index] = band_poles(e, symbols.band_derivatives(k, u), task.order)
    return energies, poles


def _pole_batch(args):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1, user_api='blas'):
        return _pole_samples(*args)


def primitive_poles(model, task, emit=print, *, workers=1):
    points = magnetic_mesh(1, task.k_mesh)
    emit(f'Zero-field magnetic resolvent: {len(points)} primitive momenta, '
         f'plane-wave cutoff {task.cutoff:g}, field order {task.order}, {workers} worker(s)')
    if workers == 1:
        energies, poles = _pole_samples(model, task, points)
    else:
        from concurrent.futures import ProcessPoolExecutor
        from multiprocessing import get_context
        workers = min(workers, len(points))
        batches = [(model, task, part) for part in np.array_split(points, workers)]
        with ProcessPoolExecutor(workers, mp_context=get_context('spawn')) as pool:
            results = list(pool.map(_pole_batch, batches))
        energies, poles = (np.concatenate(items) for items in zip(*results))
    _require_gap(energies[:, 0].max(), energies[:, 1].min(), 'Isolated lowest-band DOS')
    return energies.reshape(*task.k_mesh, 2), poles.reshape(*task.k_mesh, *poles.shape[1:])


def interpolate_mesh(values, shape):
    """Periodic Fourier interpolation of smooth pole locations and residues."""
    for axis, size in enumerate(shape):
        if values.shape[axis] != size:
            values = resample(values, size, axis=axis)
    return values


def energy_grid(edges, eta, step, q, kernel='lorentzian'):
    """Resolve the band and extend into both Lorentz tails for all q quantiles."""
    lo, hi = float(np.min(edges))-4*eta, float(np.max(edges))+4*eta
    if kernel == 'gaussian':
        pad = max(4*eta, -ndtri(.25/q)*eta/np.sqrt(2*np.log(2)))
        lo, hi = np.min(edges)-pad, np.max(edges)+pad
    bulk = np.linspace(lo, hi, max(2, int(np.ceil((hi-lo)/step))+1))
    if kernel == 'gaussian':
        return bulk
    tail = 2*eta/np.tan(np.pi/(2*q)) if q > 1 else eta
    extent = max(tail, step)
    tail_points = max(2, int(np.ceil(np.log(extent/step)/np.log1p(.035)))+1)
    offsets = np.geomspace(step, extent, tail_points)
    return np.unique(np.r_[lo-offsets[::-1], bulk, hi+offsets])


def dos_and_count(grid, poles_at, weights, eta, kernel='lorentzian'):
    """Broaden the Laurent coefficients and integrate from minus infinity.

    weights[k,n,l-1] are pole residues already multiplied by the signed field
    power. The arithmetic mean is the normalized primitive BZ integral.
    """
    if kernel not in ('lorentzian', 'gaussian'):
        raise ValueError('Unknown broadening kernel')
    grid = np.asarray(grid)
    bands = np.asarray(poles_at).ravel()
    nk, n_orders, n_poles = weights.shape
    if len(bands) != nk:
        raise ValueError('Mismatch between pole weights and energies')
    dos = np.zeros((n_orders, len(grid)))
    count = np.zeros_like(dos)
    batch = max(1, 262144//nk)
    # Store only active orders for a given inverse power.
    columns = []
    for pole in range(n_poles):
        active = np.flatnonzero(np.any(weights[:, :, pole] != 0, axis=0))
        columns.append((active, np.ascontiguousarray(weights[:, active, pole].T/nk)))
    for start in range(0, len(grid), batch):
        sl = slice(start, start+batch)
        offset = grid[sl, None]-bands
        active, w = columns[0]
        if kernel == 'gaussian':
            # A pole of order j+1 acts as (-d/dE)^j / j! on the kernel.
            sigma = eta/np.sqrt(2*np.log(2))
            t = offset/sigma
            count[active, sl] = w @ ndtr(t).T
            previous = np.zeros_like(t)
            derivative = np.exp(-.5*t*t)/(np.sqrt(2*np.pi)*sigma)
            for j, (active, w) in enumerate(columns):
                dos[active, sl] += w @ derivative.T
                if j:
                    count[active, sl] -= (w @ previous.T)/j
                previous, derivative = derivative, (t*derivative/sigma-previous/sigma**2)/(j+1)
            continue
        inv = 1./(offset+1j*eta)
        count[active, sl] = w @ (np.arctan2(eta, -offset).T/np.pi)
        power = inv
        for pole, (active, w) in enumerate(columns, start=1):
            imag = np.ascontiguousarray(power.imag.T/np.pi)
            dos[active, sl] -= w @ imag
            if pole < n_poles:
                following, v = columns[pole]
                count[following, sl] += (v @ imag)/pole
                power = power*inv
    return dos, count


def filling_quantiles(grid, dos, count, q):
    targets = (np.arange(q)+.5)/q
    if not (np.all(np.isfinite(dos)) and np.all(np.isfinite(count))):
        raise ArithmeticError('Nonfinite DOS or integrated DOS')
    if np.any(count[:, 0] >= targets[0]) or np.any(count[:, -1] <= targets[-1]):
        raise ValueError('Integrated DOS grid does not bracket every subband midpoint')
    levels = []
    for d, c in zip(dos, count):
        # Include every crossing of the requested fillings. Signed perturbative
        # tails outside this interval are retained in the archived DOS.
        lo = max(0, np.flatnonzero(c >= targets[0])[0]-2)
        hi = min(len(c), np.flatnonzero(c <= targets[-1])[-1]+3)
        if np.min(d[lo:hi]) < 0 or np.any(np.diff(c[lo:hi]) <= 0):
            raise ValueError('The truncated DOS is not monotone across the requested fillings. '
                             'Check the meshes, field and eta_eV.')
        levels.append(PchipInterpolator(c[lo:hi], grid[lo:hi])(targets))
    return targets, np.array(levels)


def run_perturbative_dos(config, emit=print, *, resume=None):
    task, model = config.dos, config.model
    directory = config.input_path.parent/'data'
    raw_path = directory/'dos_zero_field_poles.npz'
    lattice = model.lattice
    signature = ''
    reused = False
    if resume is not None:
        grid_id = resume.signature('dos_poles', 0, 1, magnetic_mesh(1, task.k_mesh), cutoff=task.cutoff)
        signature = digest(dict(grid=grid_id, order=task.order, sources=[
            resume.sources['src/perturbative_dos.py'], resume.sources['src/perturbative_density.py']]))
        view = resume.view_signature('dos', dict(poles=signature, settings=asdict(task)))
        previous = resume.previous_view('dos', view)
        if previous is not None:
            resume.event('dos', task.p, task.q, True)
            emit('Reuse the weak-field DOS and filling quantiles')
            return previous
        resume.begin_view('dos')
        if raw_path.exists() and not resume.force:
            with np.load(raw_path, allow_pickle=False) as data:
                if str(data['signature']) == signature:
                    energies, poles = data['band_edges_eV'], data['residues']
                    reused = True
    if not reused:
        energies, poles = primitive_poles(model, task, emit)
        save_npz(raw_path, band_edges_eV=energies, residues=poles, k_mesh=task.k_mesh,
                 signed_field_variable='b=eB/hbar in Angstrom^-2', signature=signature)
    fine_edges = interpolate_mesh(energies, task.integration_mesh)
    poles_at = fine_edges[:, :, 0].ravel()
    next_edge = float(fine_edges[:, :, 1].min())
    _require_gap(poles_at.max(), next_edge, 'Interpolated isolated lowest-band DOS')
    orders = np.arange(task.order+1)
    b = (2*np.pi/lattice.area)*task.p/task.q
    scaled = poles*(b**orders)[:, None]
    weights = interpolate_mesh(scaled, task.integration_mesh).reshape(-1, *poles.shape[-2:])
    masses = weights[:, :, 0].mean(axis=0).cumsum()
    if not np.allclose(masses, 1., atol=1e-7, rtol=0):
        raise ValueError(f'The isolated group must carry one state per cell to assign q levels. '
                         f'Found {masses.tolist()}. Check the gap, Chern number and mesh.')
    edges = [float(poles_at.min()), float(poles_at.max())]
    info = dict(asdict(task), band_edges_eV=edges, next_band_min_eV=next_edge,
                mass_per_cell=masses.tolist(), method='magnetic star resolvent of zero-field plane waves')
    columns = ' '.join(f'N{n}' for n in orders)
    paths = [raw_path]
    for kernel in task.kernels:
        suffix = '' if kernel == 'lorentzian' else '_'+kernel
        grid = energy_grid(poles_at, task.eta_eV, task.energy_step_eV, task.q, kernel)
        emit(f'Integrating {kernel} DOS at {len(grid)} energies, HWHM={task.eta_eV:g} eV')
        terms, counts = dos_and_count(grid, poles_at, weights, task.eta_eV, kernel)
        dos, idos = terms.cumsum(axis=0), counts.cumsum(axis=0)
        targets, levels = filling_quantiles(grid, dos, idos, task.q)
        paths.append(save_npz(directory/f'dos{suffix}.npz', energy_eV=grid, orders=orders,
            dos_terms_per_cell_eV=terms, dos_per_cell_eV=dos, idos_terms_per_cell=counts,
            idos_per_cell=idos, filling_midpoints=targets, quantile_energy_eV=levels,
            mass_per_cell=masses, band_edges_eV=edges, next_band_min_eV=next_edge, kernel=kernel,
            p=task.p, q=task.q, eta_eV=task.eta_eV, model_signature=model_signature(model),
            field_T=task.p/task.q*FLUX_QUANTUM_T_A2/lattice.area,
            k_mesh=task.k_mesh, integration_mesh=task.integration_mesh, cutoff=task.cutoff))
        paths.append(save_table(directory/f'dos_levels{suffix}.dat',
            np.column_stack((np.arange(1, task.q+1), targets, levels.T)),
            'subband(1-based)  filling_midpoint_per_cell  energy_eV: '+columns))
        if config.plot.enabled:
            from .plotting import plot_perturbative_dos
            paths.extend(plot_perturbative_dos(config, grid, dos, targets, levels, edges, kernel, 'dos'+suffix))
    if resume is not None:
        resume.event('dos', task.p, task.q, reused)
        resume.finish_view('dos', view, paths, info)
    return paths, info
