"""Occupied electron number density on one chemical cell at a fixed flux."""
import numpy as np
from scipy.linalg import eigvalsh
from .calculation import build_solver
from .config import Selection
from .resume import digest
from .sampling import magnetic_mesh, magnetic_coordinates
from .storage import save_npz
from .wavefunctions import folded_occupied_density
from .zero_field import PlaneWaveModel


def _plane_wave_density(solver, vectors, xi1, xi2):
    orbitals = len(solver.indices)
    coefficients = vectors.reshape(orbitals, -1)
    rows = max(1, 262144 // (len(xi2)*max(orbitals, coefficients.shape[1])))
    density = np.empty((len(xi1), len(xi2)))
    y = xi2[None, :]
    for start in range(0, len(xi1), rows):
        strip = slice(start, start+rows)
        x = xi1[strip, None]
        # The common Bloch phase cancels in the local density.
        angles = x[..., None]*solver.indices[:, 0] + y[..., None]*solver.indices[:, 1]
        basis = np.exp(2j*np.pi*angles)/np.sqrt(solver.geometry.area)
        amplitudes = basis.reshape(-1, orbitals) @ coefficients
        density[strip] = np.sum(abs(amplitudes)**2, axis=1).reshape(len(x), len(xi2))
    return density


def filling_occupations(spectra, filling, q):
    """Globally fill equally weighted reduced-zone states, including a Fermi multiplet."""
    spectrum = np.sort(np.concatenate([energies.ravel() for energies in spectra]))
    target = filling*q*len(spectra[0])
    nearest = round(target)
    if abs(target-nearest) <= 4*np.spacing(target):
        target = nearest
    if not 0 <= target <= spectrum.size:
        raise ValueError('Requested filling exceeds the retained states')
    if target == 0:
        return [np.zeros_like(e) for e in spectra], (None, float(spectrum[0]))
    if target == spectrum.size:
        return [np.ones_like(e) for e in spectra], (float(spectrum[-1]), None)
    edge = spectrum[int(np.ceil(target))-1]
    tolerance = 8*np.finfo(float).eps*np.max(abs(spectrum))
    lower = np.searchsorted(spectrum, edge-tolerance, side='left')
    upper = np.searchsorted(spectrum, edge+tolerance, side='right')
    fraction = (target-lower)/(upper-lower)
    weights = [np.where(e < edge-tolerance, 1., np.where(e <= edge+tolerance, fraction, 0.))
               for e in spectra]
    if upper == target:
        return weights, (float(spectrum[upper-1]), float(spectrum[upper]))
    mu = float(spectrum[lower:upper].mean())
    return weights, (mu, mu)


def block_density(solver, points, occupations, xi1, xi2):
    """Cell-normalized wavefunctions, averaged over the full magnetic BZ."""
    density = np.zeros((len(xi1), len(xi2)))
    for k, weights in zip(points, occupations, strict=True):
        count = np.count_nonzero(weights)
        if count == 0:
            continue
        vectors = solver.solve(k, bands=int(count)).vectors
        vectors *= np.sqrt(weights[:count])
        if isinstance(solver, PlaneWaveModel):
            density += _plane_wave_density(solver, vectors, xi1, xi2)
        else:
            density += folded_occupied_density(solver, k, vectors, xi1, xi2)
    q = 1 if isinstance(solver, PlaneWaveModel) else solver.q
    return density/(q*len(points))


def _fixed_filling_maps(config, points, xi1, xi2, emit):
    task = config.density
    blocks = config.block_configs()
    def make_solver(block):
        return build_solver(block, task.p, task.q, Selection(), zero_cutoff=task.zero_field_cutoff)
    # Retain at most one dense flavor solver across the energy and wavefunction passes.
    single = make_solver(blocks[0]) if len(blocks) == 1 else None
    spectra = []
    for flavor, block in zip(config.external_flavors, blocks):
        solver = single or make_solver(block)
        emit(f'Density energies for {flavor.label}: {len(points)} momenta, dimension {solver.dimension}')
        spectra.append(np.array([eigvalsh(solver.hamiltonian(k), driver='evr', overwrite_a=True)
                                 for k in points]))
        del solver
    occupations, interval = filling_occupations(spectra, task.filling, task.q)
    maps = []
    for flavor, block, weights in zip(config.external_flavors, blocks, occupations):
        solver = single or make_solver(block)
        emit(f'Density wavefunctions for {flavor.label}: {task.q} translation partners, '
             f'{weights.sum()/(task.q*len(points)):.10g} electrons per cell')
        maps.append(block_density(solver, points, weights, xi1, xi2))
        del solver
    counts = np.array([np.count_nonzero(w, axis=1) for w in occupations])
    sums = np.array([w.sum(axis=1) for w in occupations])
    return maps, counts, sums, interval


def run_density(config, emit=print, *, resume=None):
    task = config.density
    points = magnetic_coordinates(magnetic_mesh(task.q, task.k_mesh), task.q)
    xi1, xi2 = [(np.arange(n)+.5)/n for n in task.grid_size]
    path = config.input_path.parent/'data'/'density.npz'
    blocks = config.block_configs()
    signature = ''
    reused = False
    if resume is not None:
        grids = [resume.signature('density', task.p, task.q, points, cutoff=task.zero_field_cutoff,
                                  config=block) for block in blocks]
        signature = digest(dict(grids=grids, filling=task.filling, grid_size=task.grid_size,
                                density=resume.sources['src/density.py'],
                                orbitals=resume.sources['src/wavefunctions.py'] if task.p else None))
        view = resume.view_signature('density', dict(grid=signature, x=task.plot_x_window_A, y=task.plot_y_window_A))
        previous = resume.previous_view('density', view)
        if previous is not None:
            emit('Reuse occupied density and its outputs')
            resume.event('density', task.p, task.q, True)
            return previous
        resume.begin_view('density')
        if not resume.force and path.exists():
            with np.load(path, allow_pickle=False) as saved:
                if str(saved['calculation_signature']) == signature:
                    density = saved['rho_per_A2']
                    sums = saved['occupation_sums']
                    interval = tuple(float(x) if np.isfinite(x) else None for x in saved['fermi_interval_eV'])
                    reused = True

    lattice = config.model.lattice
    if not reused:
        maps, counts, sums, interval = _fixed_filling_maps(config, points, xi1, xi2, emit)
        density = np.sum(maps, axis=0)
        bounds = np.asarray(interval, dtype=float)
        save_npz(path, xi1=xi1, xi2=xi2, rho_per_A2=density, rho_by_flavor_per_A2=maps,
                 occupied_counts=counts, occupation_sums=sums, k_magnetic_fractional=points, p=task.p, q=task.q,
                 filling=task.filling, fermi_interval_eV=bounds, mu_eV=bounds.mean(),
                 a1_A=lattice.a1, a2_A=lattice.a2, calculation_signature=signature)
    expected = float(sums.sum()/(task.q*len(points)))
    integrated = float(lattice.area*density.mean())
    info = dict(p=task.p, q=task.q, filling=task.filling, fermi_interval_eV=list(interval),
                mu_eV=None if None in interval else float(np.mean(interval)), k_mesh=list(task.k_mesh),
                grid_size=list(task.grid_size), electrons_per_cell=expected,
                integrated_electrons_per_cell=integrated, integration_error=integrated-expected)
    emit(f'Density per chemical cell: integral={integrated:.10g}, occupied-state count={expected:.10g}')
    paths = [path]
    if config.plot.enabled:
        from .plotting import plot_density
        paths.extend(plot_density(config, task, density))
    if resume is not None:
        resume.event('density', task.p, task.q, reused)
        resume.finish_view('density', view, paths, info)
    return paths, info
