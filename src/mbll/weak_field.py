"""Isolated-band-group weak-field expansion and direct MBLL benchmarks."""

import tomllib
from dataclasses import dataclass, replace
from fractions import Fraction
import numpy as np
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits
from .calculation import build_solver
from .compare import rank_slice
from .config import Selection, load_config
from .geometry import FLUX_QUANTUM_T_A2
from .perturbative_density import (
    _BlochDerivatives,
    _bz_quadrature,
    _graph_coefficients,
    _real_density,
)
from .plane_wave_basis import plane_wave_cutoff
from .sampling import explicit_fluxes, magnetic_coordinates, magnetic_mesh, mesh_shape
from .storage import save_npz, save_table
from .validation import boolean, integer, int_pair, keys, number
from .wavefunctions import folded_occupied_density
from .zero_field import PlaneWaveModel


def coefficients(model, edge, bands, cutoff, mesh, order, shape, max_dimension):
    """Use the selected states as the first columns in the local graph chart.

    The complement includes states on both sides of a central subspace.
    Derivatives and inner products always use the full plane-wave Hilbert space.
    """
    from .plane_wave_basis import circular_plane_waves

    dim = model.flavors * len(circular_plane_waves(model.lattice, cutoff)[0])
    if dim > max_dimension or bands >= dim:
        raise ValueError(
            'Weak-field plane-wave dimension must fit solver.max_dimension and include remote states'
        )
    pw = PlaneWaveModel(model, cutoff)
    take = rank_slice(edge, dim, bands)
    selected = np.arange(take.start, take.stop)
    indices = np.r_[selected, np.setdiff1d(np.arange(dim), selected)]
    symbols = _BlochDerivatives(pw, order)
    matrices = np.zeros((order + 1, dim, dim), complex)
    energy = np.zeros(order + 1)
    # Outer edges and nearest excluded states bound the two indirect gaps.
    lower_remote, group_min, group_max, upper_remote = -np.inf, np.inf, -np.inf, np.inf
    points, weights = _bz_quadrature(mesh)
    for k, weight in zip(points, weights, strict=True):
        h = pw.hamiltonian(k)
        e, v = eigh(h if np.any(h.imag) else h.real, driver='evd', overwrite_a=True)
        if take.start:
            lower_remote = max(lower_remote, e[take.start - 1])
        if take.stop < dim:
            upper_remote = min(upper_remote, e[take.stop])
        group_min = min(group_min, e[take.start])
        group_max = max(group_max, e[take.stop - 1])
        if min(group_min - lower_remote, upper_remote - group_max) <= 1e-12:
            raise ValueError(
                'Selected group lacks an indirect zero-field gap on this mesh and PW cutoff'
            )
        e, v = e[indices], v[:, indices]
        derivatives = symbols.band_derivatives(k, v)
        projectors = (
            np.diag(np.arange(dim) < bands),
            *_graph_coefficients(e, bands, derivatives, order),
        )
        for n, projector in enumerate(projectors):
            matrices[n] += weight * (v @ projector @ v.conj().T)
            term = e @ projector.diagonal().real
            # Ordered kinetic words may also have explicit field-dependent Weyl symbols.
            for j in range(1, n + 1):
                hj = derivatives.get((j, 0, 0))
                if hj is not None:
                    term += np.einsum('ij,ji->', hj, projectors[n - j]).real
            energy[n] += weight * term
    area = pw.geometry.area
    power = (2 * np.pi / area) ** np.arange(order + 1)
    matrices *= power[:, None, None]
    return dict(
        rho_n_dimless=np.stack([area * _real_density(P, pw, shape) for P in matrices]),
        tr_phi=matrices.trace(axis1=1, axis2=2).real,
        u_phi_eV=energy * power,
        cutoff=cutoff,
        k_mesh=mesh,
        order=order,
        grid_size=shape,
        occ_indices=selected,
        area_A2=area,
        B1_T=FLUX_QUANTUM_T_A2 / area,
        W0_eV=group_max - group_min,
        gap_below_eV=group_min - lower_remote,
        gap_above_eV=upper_remote - group_max,
    )


def finite_field(config, pair, edge, bands, chern, mesh, want_map, shape):
    p, q = pair
    solver = build_solver(config, p, q, Selection())
    points = magnetic_coordinates(magnetic_mesh(q, mesh), q)
    count = bands * q + chern * p
    if count < 1:
        raise ValueError(f'The selected gap has no positive rank count at {p}/{q}')
    take = rank_slice(edge, solver.dimension, count)
    lower = max(0, take.start - 1)
    upper = min(solver.dimension, take.stop + 1)
    xi1, xi2 = [(np.arange(n) + 0.5) / n for n in shape]
    rho = np.zeros(shape) if want_map else None
    energy = 0.0
    previous, lo, hi, following = -np.inf, np.inf, -np.inf, np.inf
    for k in points:
        kw = dict(subset_by_index=(lower, upper - 1), check_finite=False, overwrite_a=True)
        if want_map:
            e, v = eigh(solver.hamiltonian(k), **kw)
            rho += folded_occupied_density(
                solver, k, v[:, take.start - lower : take.stop - lower], xi1, xi2
            )
        else:
            e = eigh(solver.hamiltonian(k), eigvals_only=True, **kw)
        group = e[take.start - lower : take.stop - lower]
        energy += group.sum()
        lo, hi = min(lo, group[0]), max(hi, group[-1])
        if lower < take.start:
            previous = max(previous, e[0])
        if upper > take.stop:
            following = min(following, e[-1])
    norm = q * len(points)
    if want_map:
        rho *= solver.geometry.area / norm
    return energy / norm, min(lo - previous, following - hi), rho, solver.flavor_levels


def susceptibilities(energy, phi, sign):
    order = len(energy) - 1
    diff = np.zeros((order + 1, len(phi)))
    eff = np.zeros_like(diff)
    for n in range(2, order + 1):
        diff[n] = diff[n - 1] - sign * n * (n - 1) * energy[n] * phi ** (n - 2)
        eff[n] = eff[n - 1] - (sign * 2 * energy[n] * phi ** (n - 2) if n % 2 == 0 else 0)
    return diff, eff


@dataclass(frozen=True)
class ResponseFit:
    max_abs_flux: float
    degree: int
    half_span: float
    min_points: int

    @classmethod
    def read(cls, table):
        keys(table, ('max_abs_flux', 'degree', 'half_span', 'min_points'), 'response')
        return cls(
            number(table.get('max_abs_flux', 0.08), 'response.max_abs_flux', positive=True),
            integer(table.get('degree', 3), 'response.degree', 1),
            number(table.get('half_span', 0.022), 'response.half_span', positive=True),
            integer(table.get('min_points', 7), 'response.min_points', 4),
        )


def magnetic_response(phis, energies, open_gap, sign, even, settings):
    """Fit the zero-field energy and differentiate only the sampled, gapped branch."""
    good = open_gap & np.isfinite(energies) & (phis != 0)
    x, y = phis[good], energies[good]
    within = abs(x) <= settings.max_abs_flux
    fit_x, fit_y = x[within], y[within]
    if even:
        radii = np.unique(abs(fit_x))
        fit_y = np.array([fit_y[abs(fit_x) == r].mean() for r in radii])
        fit_x = radii**2
    step = 2 if even else 1
    coeff = np.full(max(4, step * settings.degree + 1), np.nan)
    if len(fit_x) > settings.degree:
        # Remove a constant first to retain precision when the magnetic correction is tiny.
        baseline = fit_y.mean()
        fit = np.polynomial.Polynomial.fit(fit_x, fit_y - baseline, settings.degree).convert().coef
        fit[0] += baseline
        coeff[:] = 0.0
        coeff[np.arange(len(fit)) * step] = fit
    local = np.full_like(phis, np.nan)
    secant = np.full_like(phis, np.nan)
    for j in np.flatnonzero(good):
        t = phis[j]
        dist = abs(x - t)
        near = np.flatnonzero(dist <= settings.half_span)
        if len(near) < settings.min_points:
            near = np.argsort(dist)[: settings.min_points]
        if len(near) >= 4 and np.ptp(x[near]) >= 0.012:
            shifted = y[near] - y[near].mean()
            curve = np.polynomial.Polynomial.fit(x[near] - t, shifted, 3).convert()
            local[j] = -2 * sign * curve.coef[2]
        opposite = np.flatnonzero(np.isclose(x, -t, atol=1e-14, rtol=0))
        if len(opposite) or even:
            partner = y[opposite[0]] if len(opposite) else energies[j]
            secant[j] = -sign * ((energies[j] - coeff[0]) + (partner - coeff[0])) / t**2
    return coeff, local, secant


def run_weak(path, out):
    from .plotting import _figure

    with path.open('rb') as f:
        cfg = tomllib.load(f)
    cfg = keys(
        cfg,
        (
            'case_input',
            'reference',
            'bands_per_cell',
            'chern',
            'electron_sign',
            'even_energy',
            'order',
            'cutoff',
            'k_mesh',
            'grid_size',
            'density_fluxes',
            'energy_fluxes',
            'reference_k_mesh',
            'reference_k_mesh_min',
            'reference_c_ll',
            'reference_n_ll_min',
            'response',
            'plot',
            'dpi',
        ),
        'weak',
    )
    config = load_config(path.parent / cfg['case_input'])
    if len(config.external_flavors) != 1:
        raise ValueError('Choose one independent valley block for the weak-field band group')
    edge = cfg.get('reference', 'bottom')
    if edge not in ('bottom', 'top', 'neutrality'):
        raise ValueError('weak reference must be bottom, top or neutrality')
    n = integer(cfg.get('bands_per_cell', 1), 'bands_per_cell', 1)
    c = integer(cfg.get('chern', 0), 'chern')
    sign = integer(cfg.get('electron_sign', 1), 'electron_sign')
    if sign not in (-1, 1):
        raise ValueError('electron_sign must be +1 or -1')
    even = boolean(cfg.get('even_energy', False), 'even_energy')
    response = ResponseFit.read(cfg.get('response', {}))
    shape = int_pair(cfg.get('grid_size', [32, 32]), 'grid_size', 2)
    order = integer(cfg.get('order', 2), 'order', 1)
    mesh = int_pair(cfg.get('k_mesh', [24, 24]), 'k_mesh', 1)
    cutoff = plane_wave_cutoff(cfg.get('cutoff', 6.0), 'cutoff')
    density = set(explicit_fluxes(cfg['density_fluxes'])) if cfg.get('density_fluxes') else set()
    energy = set(explicit_fluxes(cfg['energy_fluxes'])) if cfg.get('energy_fluxes') else set()
    pairs = sorted(density | energy, key=lambda pair: Fraction(*pair))
    if any(p == 0 for p, q in pairs):
        raise ValueError(
            'Finite-field benchmarks take nonzero pairs. u_phi_eV[0] is the zero-field energy.'
        )
    K = int_pair(
        cfg.get('reference_k_mesh', config.spectrum.k_mesh if config.spectrum else [4, 4]),
        'reference_k_mesh',
        1,
    )
    m = int_pair(cfg.get('reference_k_mesh_min', [1, 1]), 'reference_k_mesh_min', 1)

    basis = replace(config.basis, boundary_plans={}, selected_levels={}, probe_results={})
    if 'reference_c_ll' in cfg or 'reference_n_ll_min' in cfg:
        scale = number(cfg.get('reference_c_ll', basis.flux_scale), 'reference_c_ll')
        if scale < 0 or basis.energy_window:
            raise ValueError('LL reference overrides require a scaled continuum basis and nonnegative reference_c_ll')
        basis = replace(
            basis,
            n_levels=integer(
                cfg.get('reference_n_ll_min', basis.n_levels), 'reference_n_ll_min', 1
            ),
            flux_scale=scale,
        )
    basis.prepare(config.model, pairs, config.solver.max_dimension)
    config = replace(config, basis=basis)
    with threadpool_limits(limits=config.solver.threads or None):
        coeff = coefficients(
            config.model, edge, n, cutoff, mesh, order, shape, config.solver.max_dimension
        )
        save_npz(out / 'coefficients.npz', **coeff, chern=c, electron_sign=sign)
        save_table(out / 'coefficients.dat',
                   np.column_stack((np.arange(order + 1), coeff['tr_phi'], coeff['u_phi_eV'])),
                   'n charge_per_cell_per_phi_to_n energy_eV_per_cell_per_phi_to_n')
        if not pairs:
            return
        energies, gaps, counts, maps, map_pairs, errors = [], [], [], [], [], []
        for pair in pairs:
            phi = float(Fraction(*pair))
            en, gap, rho, levels = finite_field(
                config, pair, edge, n, c, mesh_shape(pair[1], K, m), pair in density, shape
            )
            energies.append(en)
            gaps.append(gap)
            counts.append(levels)
            if rho is not None:
                partial = np.cumsum(
                    coeff['rho_n_dimless'] * phi ** np.arange(order + 1)[:, None, None], axis=0
                )
                errors.append(np.sqrt(np.mean((partial - rho) ** 2, axis=(1, 2))))
                maps.append(rho)
                map_pairs.append(pair)
    phis = np.array([p / q for p, q in pairs])
    u = np.asarray(energies)
    gap = np.asarray(gaps)
    fit, exact_diff, exact_eff = magnetic_response(phis, u, gap > 0, sign, even, response)
    # eV * Angstrom^2 / Phi0^2 -> SI nA/T; use the exact h/e in Wb.
    factor = (
        1.602176634e-19 * coeff['area_A2'] * 1e-20 / (6.62607015e-34 / 1.602176634e-19) ** 2 * 1e9
    )
    diff, eff = susceptibilities(coeff['u_phi_eV'], phis, sign)
    save_npz(
        out / 'finite_field.npz',
        flux_pairs=np.asarray(pairs, int).reshape(-1, 2),
        phi=phis,
        energy_eV=u,
        gap_eV=gap,
        open_gap=gap > 0,
        flavor_levels=counts,
        density_pairs=np.asarray(map_pairs, int).reshape(-1, 2),
        rho_ll_dimless=maps,
        rms_err_by_N=errors,
        chi_diff=diff,
        chi_eff=eff,
        chi_diff_LL=exact_diff,
        chi_eff_LL=exact_eff,
        chi_unit='eV S0/Phi0^2',
        chi_to_nA_T=factor,
        energy_fit_eV=fit,
        fit_degree=response.degree,
        fit_even_energy=even,
        fit_max_abs_flux=response.max_abs_flux,
        derivative_half_span=response.half_span,
        derivative_min_points=response.min_points,
    )
    if boolean(cfg.get('plot', True), 'plot'):
        dpi = integer(cfg.get('dpi', 160), 'dpi', 1)
        fig, ax = _figure()
        if maps:
            for pair, err in zip(map_pairs, errors):
                ax.semilogy(
                    np.arange(order + 1), np.maximum(err, 1e-16), '.-', label=f'{pair[0]}/{pair[1]}'
                )
            ax.set(xlabel='Expansion order', ylabel='Cell-density RMS error')
            if len(maps) <= 10:
                ax.legend()
            fig.savefig(out / 'density_error.png', dpi=dpi)
            fig, ax = _figure()
            for j in range(order + 1):
                error_at_order = np.maximum(np.asarray(errors)[:, j], 1e-16)
                ax.semilogy([p / q for p, q in map_pairs], error_at_order, '.-', label=f'Order {j}')
            ax.set(xlabel='Flux per cell (h/e)', ylabel='Cell-density RMS error')
            ax.legend()
            fig.savefig(out / 'density_flux_error.png', dpi=dpi)
        for series, direct, label, filename in (
            (diff, exact_diff, 'Differential', 'susceptibility.png'),
            (eff, exact_eff, 'Field-averaged', 'effective_susceptibility.png'),
        ):
            fig, ax = _figure()
            for j in range(2, order + 1):
                if (even or series is eff) and j % 2:
                    continue
                ax.plot(phis, series[j] * factor, '.-', label=f'Order {j}')
            ax.plot(phis, direct * factor, 'k.', label='MBLL')
            ax.set(xlabel='Flux per cell (h/e)', ylabel=f'{label} susceptibility (nA/T)')
            ax.legend()
            fig.savefig(out / filename, dpi=dpi)
    print(
        f'{path.stem}: {len(pairs)} finite fields, {len(maps)} density maps, integrated slope {coeff["tr_phi"][1]:.8g}'
    )
