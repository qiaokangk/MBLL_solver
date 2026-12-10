"""Standalone TOML schema. Disabled task tables are deliberately not parsed."""
from dataclasses import dataclass, field, replace
from pathlib import Path
import tomllib
import numpy as np
from .continuum import ContinuumModel, PolynomialKinetic, OrderedTerm, FourierPotential
from .boundary import BoundaryFilter, calibrate_boundary
from .geometry import Lattice, LLGeometry, validate_flux
from .energy_cutoff import EnergyWindow, select_levels
from .cutoff import scaled_basis_size
from .sampling import parse_path, rational_fluxes, explicit_fluxes, thin_fluxes
from .plane_wave_basis import plane_wave_cutoff, circular_plane_waves
from .validation import integer, number, pair, int_pair, matrix, keys, boolean, window, momentum_centers


@dataclass(frozen=True)
class BasisConfig:
    n_levels: int = 200
    flux_scale: float = 200/3
    boundary_filter: BoundaryFilter | None = None
    boundary_plans: dict = field(default_factory=dict, compare=False, repr=False)

    energy_window: EnergyWindow | None = None
    selected_levels: dict = field(default_factory=dict, compare=False, repr=False)
    probe_results: dict = field(default_factory=dict, compare=False, repr=False)

    def levels(self, p, q):
        if self.energy_window is not None:
            return self.selected_levels[p, q]
        return scaled_basis_size(p, q, minimum=self.n_levels, flux_scale=self.flux_scale)

    def prepare(self, model, fluxes, dimension_limit=10000, *, calibrated_signs=()):
        for sign in (-1, 1):
            members = [(p, q) for p, q in fluxes if p*sign > 0]
            if sign in calibrated_signs or not members or (self.boundary_filter is None and self.energy_window is None):
                continue
            p, q = max(members, key=lambda flux: abs(flux[0]/flux[1]))
            geometry = LLGeometry(model.a1, model.a2, p, q)
            if self.boundary_filter is None:
                from .boundary import ladder_offsets
                from .kinetic import normal_coefficients
                offsets = ladder_offsets(normal_coefficients(model.kinetic, geometry), model.flavors)
                if offsets and any(offsets):
                    self.boundary_plans[sign] = dict(offsets=offsets, method='kinetic ladder shifts',
                                                     attempts=[], reference_flux=(p,q))
                continue
            self.boundary_plans[sign] = calibrate_boundary(
                model.kinetic, geometry,
                self.energy_window.max_levels if self.energy_window else self.levels(p, q),
                self.boundary_filter)
        if self.energy_window:
            for p, q in set(fluxes):
                if p == 0 or (p, q) in self.selected_levels:
                    continue
                offsets = self.flavor_levels(p, q, model.flavors, n_levels=0)
                count, probe = select_levels(model, LLGeometry(model.a1, model.a2, p, q),
                                             offsets, self.energy_window, self.n_levels, dimension_limit)
                self.selected_levels[p, q] = count
                self.probe_results[f'{p}/{q}'] = probe

    def flavor_levels(self, p, q, flavors, *, n_levels=None):
        count = self.levels(p, q) if n_levels is None else n_levels
        plan = self.boundary_plans.get(1 if p > 0 else -1)
        offsets = plan['offsets'] if plan else (0,)*flavors
        return tuple(count+int(offset) for offset in offsets)


@dataclass(frozen=True)
class SolverConfig:
    threads: int = 0
    max_dimension: int = 10000


@dataclass(frozen=True)
class PlotConfig:
    enabled: bool = True
    dpi: int = 600


@dataclass(frozen=True)
class Selection:
    n_bands: int | None = None
    bands_per_cell: int | None = None
    energy_window: tuple[float, float] | None = None

    def count(self, q, *, dimension=None):
        if self.bands_per_cell is not None:
            requested = q*self.bands_per_cell
            return requested if dimension is None else min(requested, dimension)
        return self.n_bands


@dataclass(frozen=True)
class BandTask:
    p: int
    q: int
    labels: tuple[str, ...]
    vertices: np.ndarray
    n_k: int
    selection: Selection
    plot_window: tuple[float, float] | None = None
    convergence_levels: tuple[int, ...] = ()
    zero_field_cutoff: float | None = None


@dataclass(frozen=True)
class WannierDensityPlot:
    spread: tuple[float, float] = (.005, .005)
    grid_size: tuple[int, int] = (600, 600)


@dataclass(frozen=True)
class GapChern:
    gap_threshold_eV: float
    density_reference: str
    max_abs_chern: int | None = 5
    fill_alpha: float = .65
    fill_unassigned: bool = False
    cutoff_pixels: float = 1.


@dataclass(frozen=True)
class LoopPoint:
    p: int
    q: int
    nk1: int
    nk2: int


@dataclass(frozen=True)
class SpectrumDOSPerturbation:
    order: int
    cutoff: float
    k_mesh: tuple[int, int]
    integration_mesh: tuple[int, int]
    workers: int = 1


@dataclass(frozen=True)
class SpectrumDOS:
    eta_eV: float
    energy_step_eV: float
    energy_window_eV: tuple[float, float] | None
    perturbation: SpectrumDOSPerturbation | None


@dataclass(frozen=True)
class SpectrumTask:
    fluxes: tuple[tuple[int, int], ...]
    selection: Selection
    k_mesh: tuple[int, int]
    k_mesh_min: tuple[int, int] = (1, 1)
    zero_field_cutoff: float | None = None
    plot_window: tuple[float, float] | None = None
    gap_threshold: float | None = None
    ranges: bool = False
    max_flux_step: float | None = None
    candidate_count: int = 0
    dimensions: tuple[int, ...] = ()
    density_reference: str = 'bottom'
    wannier_density_plot: WannierDensityPlot | None = None
    gap_chern: GapChern | None = None
    dos: SpectrumDOS | None = None
    flux_mode: str = 'legacy'
    mesh_overrides: tuple = ()
    electron_filling_axis: tuple[float, float] | None = None
    chern_loop: tuple[LoopPoint, ...] = ()


@dataclass(frozen=True)
class LatticeTask:
    p: int = 1
    q: int = 1


@dataclass(frozen=True)
class DensityPerturbation:
    k_mesh: tuple[int, int]
    cutoff: float
    filling_tolerance: float = 1e-6
    order: int = 2

    @property
    def compare_ll(self):
        return self.order <= 4

    @property
    def task_name(self):
        return 'density_perturbation' if self.compare_ll else 'density_convergence'


@dataclass(frozen=True)
class DensityTask:
    p: int
    q: int
    filling: float
    k_mesh: tuple[int, int]
    grid_size: tuple[int, int]
    zero_field_cutoff: float | None
    plot_x_window_A: tuple[float, float] | None = None
    plot_y_window_A: tuple[float, float] | None = None
    perturbation: DensityPerturbation | None = None

    @property
    def needs_exact(self):
        return self.perturbation is None or self.perturbation.compare_ll


@dataclass(frozen=True)
class DOSTask:
    p: int
    q: int
    order: int
    cutoff: float
    k_mesh: tuple[int, int]
    integration_mesh: tuple[int, int]
    eta_eV: float
    energy_step_eV: float
    kernels: tuple[str, ...]


@dataclass(frozen=True)
class ExternalFlavor:
    label: str
    color: str
    model: ContinuumModel
    basis: BasisConfig


@dataclass(frozen=True)
class Comparison:
    models: tuple[Path, ...]
    reference: str
    bands_per_cell: int

@dataclass(frozen=True)
class RunConfig:
    input_path: Path
    input_text: str
    model: ContinuumModel
    basis: BasisConfig
    solver: SolverConfig
    plot: PlotConfig
    band: BandTask | None
    zero_field_band: BandTask | None
    spectrum: SpectrumTask | None
    lattice_plot: LatticeTask | None
    external_flavors: tuple[ExternalFlavor, ...]
    density: DensityTask | None = None
    dos: DOSTask | None = None

    model_source: tuple[str, str] | None = None

    source_path: Path | None = None
    comparison: Comparison | None = None

    def block_configs(self):
        """Each block uses its own kinetic boundary calibration at the same physical flux."""
        if len(self.external_flavors) == 1:
            return (self,)
        return tuple(replace(self, model=f.model, basis=f.basis, external_flavors=(f,))
                     for f in self.external_flavors)


def _active(parent, name, *, default=False):
    table = parent.get(name, {})
    if not isinstance(table, dict):
        raise ValueError(f'[{name}] must be a table with enabled = true/false')
    if not boolean(table.get('enabled', default), f'{name}.enabled'):
        return None
    return table


def _real_array(value, name):
    a = np.asarray(value)
    if a.dtype.kind not in 'iuf' or not np.all(np.isfinite(a)):
        raise ValueError(f'{name} must contain finite real numbers')
    return a.astype(float)


def _coefficient(table, flavors, real='real', imag='imag'):
    if real not in table and imag not in table:
        raise ValueError(f'Coefficient requires {real} and/or {imag}')
    return matrix(_real_array(table.get(real, 0.), real), flavors) + 1j*matrix(
        _real_array(table.get(imag, 0.), imag), flavors)


def _kinetic(table, flavors, lattice):
    if not isinstance(table, dict):
        raise ValueError('[kinetic] must be a table')
    kind = table.get('type', 'quadratic')
    center_fields = ('k0_inv_A', 'k0_fractional', 'momentum_offset_inv_A')
    present = [key for key in center_fields if key in table]
    if len(present) > 1:
        raise ValueError('Choose one of kinetic.k0_inv_A, kinetic.k0_fractional, or kinetic.momentum_offset_inv_A')
    k0 = table[present[0]] if present else None
    if 'k0_fractional' in table:
        # Fractions always refer to the chemical (b1,b2), independently of flux.
        k0 = momentum_centers(k0, flavors, name='kinetic.k0_fractional') @ lattice.reciprocal.T
        if table.get('frame', 'cartesian') == 'perp_parallel':
            parallel = lattice.a2/np.linalg.norm(lattice.a2)
            rotation = np.array([[parallel[1], -parallel[0]], parallel])
            k0 = k0 @ rotation.T
    if kind == 'quadratic':
        keys(table, ('type', 'frame', 'coefficient_eV_A2', 'offset_eV', 'momentum_offset_inv_A', 'k0_inv_A', 'k0_fractional'), 'kinetic')
        return PolynomialKinetic.quadratic(
            number(table.get('coefficient_eV_A2', .5), 'coefficient_eV_A2', positive=True),
            number(table.get('offset_eV', 0.), 'offset_eV'),
            k0, flavors, frame=table.get('frame', 'cartesian'))
    if kind != 'polynomial':
        raise ValueError('kinetic.type must be quadratic or polynomial')
    keys(table, ('type', 'frame', 'ordering', 'terms', 'k0_inv_A', 'k0_fractional'), 'kinetic')
    ordering = table.get('ordering', 'weyl')
    if ordering not in ('weyl', 'ordered'):
        raise ValueError('kinetic.ordering must be weyl or ordered')
    entries = table.get('terms')
    if not isinstance(entries, list) or not entries:
        raise ValueError('Polynomial kinetic requires [[kinetic.terms]]')
    coefficients, terms = {}, []
    for item in entries:
        keys(item, ('powers' if ordering == 'weyl' else 'word', 'real', 'imag'), 'kinetic.terms')
        c = _coefficient(item, flavors)
        if ordering == 'weyl':
            powers = int_pair(item.get('powers'), 'kinetic powers', 0)
            if powers in coefficients:
                raise ValueError(f'Duplicate kinetic powers {powers}')
            coefficients[powers] = c
        else:
            terms.append(OrderedTerm(item.get('word'), c))
    frame = table.get('frame', 'cartesian')
    return (PolynomialKinetic.weyl(coefficients, flavors, frame, k0=k0) if ordering == 'weyl'
            else PolynomialKinetic(terms, flavors, frame, k0=k0))


def _potential(table, flavors):
    keys(table, ('constant_eV', 'fourier'), 'potential')
    coefficients = {}
    if 'constant_eV' in table:
        coefficients[(0, 0)] = matrix(_real_array(table['constant_eV'], 'constant_eV'), flavors)
    entries = table.get('fourier', [])
    if not isinstance(entries, list):
        raise ValueError('Use [[potential.fourier]] tables')
    for item in entries:
        keys(item, ('g', 'real_eV', 'imag_eV', 'add_conjugate'), 'potential.fourier')
        g = int_pair(item.get('g'), 'Fourier g')
        v = _coefficient(item, flavors, 'real_eV', 'imag_eV')
        generated = {g: v}
        if boolean(item.get('add_conjugate', False), 'add_conjugate'):
            if g == (0, 0):
                raise ValueError('The g=0 term is self-conjugate. Omit add_conjugate')
            generated[tuple(-x for x in g)] = v.conj().T
        for key, value in generated.items():
            if key in coefficients:
                raise ValueError(f'Duplicate Fourier harmonic {key} (including generated conjugates)')
            coefficients[key] = value
    return FourierPotential(coefficients, flavors)


def _basis(table):
    keys(table, ('mode', 'n_levels', 'flux_scale', 'boundary_filter', 'E_min_eV', 'E_max_eV',
                 'padding_eV', 'energy_tolerance_eV', 'tail_weight', 'max_probe_levels'), 'basis')
    mode = table.get('mode', 'scaled')
    if mode not in ('scaled', 'energy_window'):
        raise ValueError('basis.mode must be scaled or energy_window')
    energy_keys = {'E_min_eV','E_max_eV','padding_eV','energy_tolerance_eV','tail_weight','max_probe_levels'}
    if mode == 'scaled' and energy_keys.intersection(table):
        raise ValueError('Kinetic energy-window options require basis.mode="energy_window"')
    energy = None
    if mode == 'energy_window':
        if 'flux_scale' in table:
            raise ValueError('flux_scale applies only to the scaled basis')
        low, high = [number(table[k], k) if k in table else None for k in ('E_min_eV','E_max_eV')]
        if (low is None and high is None) or (low is not None and high is not None and low >= high):
            raise ValueError('Provide one kinetic bound or two increasing energy bounds')
        padding = number(table.get('padding_eV', 0.), 'padding_eV')
        tail = number(table.get('tail_weight', 1e-8), 'tail_weight', positive=True)
        if padding < 0 or tail >= 1:
            raise ValueError('padding_eV must be nonnegative and tail_weight must lie in (0,1)')
        energy = EnergyWindow(low, high, padding,
            number(table.get('energy_tolerance_eV', 1e-8), 'energy_tolerance_eV', positive=True), tail,
            integer(table.get('max_probe_levels', 1024), 'max_probe_levels', 1))
    n_levels = integer(table.get('n_levels', 8 if energy else 200), 'basis.n_levels', 1)
    scale = number(table.get('flux_scale', n_levels/3), 'basis.flux_scale')
    if scale < 0:
        raise ValueError('basis.flux_scale must be nonnegative')
    active = _active(table, 'boundary_filter')
    boundary = None
    if active is not None:
        keys(active, ('enabled', 'method', 'energy_window_eV', 'probe_levels',
                      'boundary_levels', 'max_boundary_weight'), 'basis.boundary_filter')
        method = active.get('method', 'analytic')
        if method == 'analytic':
            boundary = BoundaryFilter()
        else:
            boundary = BoundaryFilter(method=method,
                energy_window=window(active.get('energy_window_eV'), 'basis.boundary_filter.energy_window_eV'),
                probe_levels=active.get('probe_levels'), boundary_levels=active.get('boundary_levels'),
                max_boundary_weight=active.get('max_boundary_weight'))
    return BasisConfig(n_levels=n_levels, flux_scale=scale, boundary_filter=boundary, energy_window=energy)


def _selection(table, *, spectrum=False, default_all=False):
    fields = ['n_bands', 'bands_per_cell'] if spectrum else ['n_bands']
    present = [f for f in fields if f in table]
    if len(present) > 1:
        raise ValueError(f'Choose exactly one spectral selection from {fields}')
    post_window = window(table['energy_window_eV'], 'energy_window_eV') if spectrum and 'energy_window_eV' in table else None
    if not present:
        if spectrum:
            return Selection(energy_window=post_window)
        return Selection(n_bands=None if default_all else 8)
    name = present[0]
    if name == 'n_bands' and table[name] == 'all':
        return Selection(energy_window=post_window)
    return Selection(**{name: integer(table[name], name, 1)}, energy_window=post_window)


def _plot_window(table):
    return window(table['plot_energy_window_eV'], 'plot_energy_window_eV') if 'plot_energy_window_eV' in table else None


def _band(table, *, zero_field=False):
    location = 'zero_field_band' if zero_field else 'band'
    if 'energy_window_eV' in table:
        raise ValueError(f'{location}.energy_window_eV is no longer a band selection. '
                         'Use plot_energy_window_eV for display and n_bands="all" '
                         'or an integer for a fixed set of bands')
    common = ('enabled', 'k_path', 'n_k', 'n_bands', 'plot_energy_window_eV')
    fields = ('cutoff',) if zero_field else ('p', 'q', 'convergence', 'zero_field_cutoff')
    keys(table, common+fields, location)
    p, q = (0, 1) if zero_field else validate_flux(table.get('p'), table.get('q'))
    labels, vertices = parse_path(table.get('k_path'))
    n_k = integer(table.get('n_k', 60), f'{location}.n_k', 2)
    selection = _selection(table)
    convergence = None if zero_field else _active(table, 'convergence')
    counts = ()
    if convergence is not None:
        if p == 0:
            raise ValueError('band.convergence refines Fock states. At zero field, refine zero_field_cutoff')
        keys(convergence, ('enabled', 'n_levels'), 'band.convergence')
        values = convergence.get('n_levels')
        if not isinstance(values, list) or not values:
            raise ValueError('band.convergence.n_levels requires a nonempty array')
        counts = tuple(sorted(set(integer(v, 'convergence n_levels', 1) for v in values)))
        if selection.n_bands is None:
            raise ValueError('band.convergence requires an integer n_bands for index-wise energy comparison')
    cutoff_key = 'cutoff' if zero_field else 'zero_field_cutoff'
    zero_cutoff = plane_wave_cutoff(table.get(cutoff_key, 6.), f'{location}.{cutoff_key}') if p == 0 else None
    return BandTask(p, q, labels, vertices, n_k, selection, _plot_window(table), counts, zero_cutoff)


def block_dimension(model, basis, p, q, cutoff=None, n_levels=None):
    if p == 0:
        return model.flavors*len(circular_plane_waves(model.lattice, cutoff)[0])
    return abs(p)*sum(basis.flavor_levels(p, q, model.flavors, n_levels=n_levels))


def _density(table):
    keys(table, ('enabled', 'p', 'q', 'filling', 'k_mesh', 'grid_size', 'zero_field_cutoff',
                 'plot_x_window_A', 'plot_y_window_A', 'perturbation'), 'density')
    p, q = validate_flux(table.get('p'), table.get('q'))
    filling = number(table.get('filling'), 'density.filling')
    if filling < 0.:
        raise ValueError('density.filling must be nonnegative (electrons per chemical cell)')
    perturbation = None
    weak = _active(table, 'perturbation')
    if weak is not None:
        keys(weak, ('enabled', 'k_mesh', 'cutoff', 'filling_tolerance', 'order'), 'density.perturbation')
        if not filling.is_integer():
            raise ValueError('density.perturbation requires integer filling in a zero-field band gap')
        order = integer(weak.get('order', 2), 'density.perturbation.order', 1)
        perturbation = DensityPerturbation(
            int_pair(weak.get('k_mesh', [24, 24]), 'density.perturbation.k_mesh', 1),
            plane_wave_cutoff(weak.get('cutoff', 4.), 'density.perturbation.cutoff'),
            number(weak.get('filling_tolerance', 1e-6), 'density.perturbation.filling_tolerance', positive=True),
            order)
    return DensityTask(p, q, filling,
                       int_pair(table.get('k_mesh', [4, 4]), 'density.k_mesh', 1),
                       int_pair(table.get('grid_size', [64, 64]), 'density.grid_size', 2),
                       plane_wave_cutoff(table.get('zero_field_cutoff', 6.), 'density.zero_field_cutoff')
                       if p == 0 else None,
                       window(table['plot_x_window_A'], 'density.plot_x_window_A') if 'plot_x_window_A' in table else None,
                       window(table['plot_y_window_A'], 'density.plot_y_window_A') if 'plot_y_window_A' in table else None,
                       perturbation)


def _dos(table):
    keys(table, ('enabled', 'p', 'q', 'order', 'cutoff', 'k_mesh', 'integration_mesh',
                 'eta_eV', 'energy_step_eV', 'kernels'), 'dos')
    p, q = validate_flux(table.get('p'), table.get('q'))
    order = integer(table.get('order', 4), 'dos.order', 0)
    mesh = int_pair(table.get('k_mesh', [24, 24]), 'dos.k_mesh', 2)
    fine = int_pair(table.get('integration_mesh', mesh), 'dos.integration_mesh', 2)
    if any(f < m for f, m in zip(fine, mesh)):
        raise ValueError('dos.integration_mesh must cover at least the input k_mesh')
    eta = number(table.get('eta_eV'), 'dos.eta_eV', positive=True)
    step = number(table.get('energy_step_eV', eta/16), 'dos.energy_step_eV', positive=True)
    kernels = table.get('kernels', ['lorentzian'])
    if (not isinstance(kernels, list) or not kernels
            or any(k not in ('lorentzian', 'gaussian') for k in kernels)
            or len(set(kernels)) != len(kernels)):
        raise ValueError('dos.kernels accepts lorentzian and gaussian, each at most once')
    return DOSTask(p, q, order, plane_wave_cutoff(table.get('cutoff', 4.), 'dos.cutoff'),
                   mesh, fine, eta, step, tuple(kernels))


def _spectrum_dos(table, selection, blocks, zero_cutoff, mesh):
    if table is None:
        return None
    keys(table, ('enabled', 'eta_eV', 'energy_step_eV', 'energy_window_eV', 'perturbation'), 'spectrum.dos')
    eta = number(table.get('eta_eV'), 'spectrum.dos.eta_eV', positive=True)
    step = number(table.get('energy_step_eV', eta/16), 'spectrum.dos.energy_step_eV', positive=True)
    bounds = window(table['energy_window_eV'], 'spectrum.dos.energy_window_eV') if 'energy_window_eV' in table else None
    weak = _active(table, 'perturbation')
    settings = None
    if weak is not None:
        loc = 'spectrum.dos.perturbation'
        keys(weak, ('enabled', 'order', 'cutoff', 'k_mesh', 'integration_mesh', 'workers'), loc)
        if len(blocks) != 1 or selection.bands_per_cell != 1:
            raise ValueError(f'{loc} compares one isolated lowest band of one external flavor. Set bands_per_cell = 1.')
        k_mesh = int_pair(weak.get('k_mesh', [max(2, n) for n in mesh]), loc+'.k_mesh', 2)
        fine = int_pair(weak.get('integration_mesh', k_mesh), loc+'.integration_mesh', 2)
        if any(f < m for f, m in zip(fine, k_mesh)):
            raise ValueError(f'{loc}.integration_mesh must cover at least k_mesh')
        settings = SpectrumDOSPerturbation(integer(weak.get('order', 4), loc+'.order', 1),
            plane_wave_cutoff(weak.get('cutoff', zero_cutoff), loc+'.cutoff'), k_mesh, fine,
            integer(weak.get('workers', 1), loc+'.workers', 1))
    return SpectrumDOS(eta, step, bounds, settings)


def _loop_points(table):
    if table is None:
        return ()
    location = 'spectrum.chern_loop'
    keys(table, ('enabled', 'points'), location)
    entries = table.get('points')
    if not isinstance(entries, list) or not entries:
        raise ValueError(f'{location}.points requires a nonempty list of tables')
    points = []
    seen = set()
    for entry in entries:
        keys(entry, ('p', 'q', 'nk1', 'nk2'), location+'.points')
        flux = validate_flux(entry.get('p'), entry.get('q'))
        if flux in seen:
            raise ValueError(f'Duplicate loop flux {flux[0]}/{flux[1]}')
        seen.add(flux)
        points.append(LoopPoint(*flux, integer(entry.get('nk1'), location+'.nk1', 2),
                                integer(entry.get('nk2'), location+'.nk2', 2)))
    return tuple(points)


def _spectrum(table, blocks, extra_fluxes=(), dimension_limit=10000):
    keys(table, ('enabled', 'fluxes', 'flux_min', 'flux_max', 'q_max', 'include_zero',
                 'max_flux_step', 'flux_mode', 'mesh_override', 'k_mesh', 'k_mesh_min', 'zero_field_cutoff',
                 'n_bands', 'bands_per_cell', 'energy_window_eV', 'plot_energy_window_eV',
                 'wannier', 'ranges', 'gap_chern', 'chern_loop', 'dos'), 'spectrum')
    mode = table.get('flux_mode', 'explicit' if 'fluxes' in table else 'legacy')
    if mode not in ('legacy', 'complete', 'explicit') or (mode == 'explicit') != ('fluxes' in table):
        raise ValueError('Use legacy/complete with interval bounds or explicit with fluxes')
    if mode == 'complete' and 'max_flux_step' in table:
        raise ValueError('Complete enumeration includes every reduced fraction. Omit max_flux_step.')
    if 'fluxes' in table:
        if set(table) & {'flux_min', 'flux_max', 'q_max', 'include_zero'}:
            raise ValueError('Choose spectrum.fluxes or flux_min/flux_max/q_max')
        fluxes = explicit_fluxes(table['fluxes'])
    else:
        fluxes = rational_fluxes(table.get('flux_min'), table.get('flux_max'), table.get('q_max'),
            include_zero=boolean(table.get('include_zero', True), 'include_zero'))
    if not fluxes:
        raise ValueError('No reduced fluxes in the requested spectrum interval')
    mesh = int_pair(table.get('k_mesh', [4, 4]), 'k_mesh', 1)
    mesh_min = int_pair(table.get('k_mesh_min', [1, 1]), 'k_mesh_min', 1)
    zero_cutoff = None
    loop = _loop_points(_active(table, 'chern_loop'))
    loop_fluxes = [(point.p, point.q) for point in loop]
    if any(p == 0 for p, q in (*fluxes, *loop_fluxes)):
        zero_cutoff = plane_wave_cutoff(table.get('zero_field_cutoff', 6.), 'zero_field_cutoff')
    candidate_count = len(fluxes)
    primary = [*fluxes, *extra_fluxes]
    primary_set = set(primary)
    additional = [f for f in loop_fluxes if f not in primary_set]
    for block in blocks:
        block.basis.prepare(block.model, primary, dimension_limit)
        if additional:
            # Off-scan checks share the scan's component offsets at each calibrated field sign.
            signs = {int(np.sign(p)) for p, q in primary if p}
            block.basis.prepare(block.model, additional, dimension_limit, calibrated_signs=signs)
    dimensions = {(p, q): max(block_dimension(b.model, b.basis, p, q, zero_cutoff) for b in blocks)
                  for p, q in fluxes}
    max_step = number(table['max_flux_step'], 'spectrum.max_flux_step', positive=True) if 'max_flux_step' in table else None
    fluxes = thin_fluxes(fluxes, [dimensions[pair] for pair in fluxes], max_step)
    selection = _selection(table, spectrum=True)
    for p, q in loop_fluxes:
        sizes = [block_dimension(b.model, b.basis, p, q, zero_cutoff) for b in blocks]
        if max(sizes) > dimension_limit:
            raise ValueError(f'Loop flux {p}/{q} exceeds solver.max_dimension={dimension_limit}')
        if selection.n_bands is not None and selection.n_bands > sum(sizes):
            raise ValueError(f'Loop flux {p}/{q} has fewer than spectrum.n_bands states')
    ranges = _active(table, 'ranges')
    if ranges is not None:
        keys(ranges, ('enabled',), 'spectrum.ranges')
    wannier = _active(table, 'wannier')
    threshold = None
    reference = 'bottom'
    density_plot = None
    electron_axis = None
    if wannier is not None:
        keys(wannier, ('enabled', 'gap_threshold_eV', 'density_reference', 'density_plot', 'electron_filling_axis'),
             'spectrum.wannier')
        reference = wannier.get('density_reference', 'bottom')
        if reference not in ('bottom', 'top', 'neutrality'):
            raise ValueError('spectrum.wannier.density_reference must be bottom, top or neutrality')
        if 'electron_filling_axis' in wannier:
            electron_axis = window(wannier['electron_filling_axis'], 'spectrum.wannier.electron_filling_axis')
        threshold = number(wannier.get('gap_threshold_eV', 0.), 'gap_threshold_eV')
        if threshold < 0:
            raise ValueError('gap_threshold_eV must be nonnegative')
        threshold = 0.  # Older inputs may specify a width floor; retain every positive gap.
        density = _active(wannier, 'density_plot')
        if density is not None:
            location = 'spectrum.wannier.density_plot'
            keys(density, ('enabled', 'spread', 'grid_size'), location)
            spread = tuple(pair(density.get('spread', [.005, .005]), location+'.spread'))
            if min(spread) <= 0:
                raise ValueError(location+'.spread must contain two positive widths')
            density_plot = WannierDensityPlot(spread,
                int_pair(density.get('grid_size', [600, 600]), location+'.grid_size', 2))
    chern = _active(table, 'gap_chern')
    gap_chern = None
    if chern is not None:
        keys(chern, ('enabled', 'gap_threshold_eV', 'density_reference', 'max_abs_chern', 'fill_alpha', 'fill_unassigned', 'cutoff_pixels'), 'spectrum.gap_chern')
        chern_reference = chern.get('density_reference', reference)
        if chern_reference not in ('bottom', 'top', 'neutrality'):
            raise ValueError('spectrum.gap_chern.density_reference must be bottom, top or neutrality')
        minimum_gap = number(chern.get('gap_threshold_eV', threshold if wannier is not None else 0.),
                             'spectrum.gap_chern.gap_threshold_eV')
        if minimum_gap < 0:
            raise ValueError('spectrum.gap_chern.gap_threshold_eV must be nonnegative')
        limit = integer(chern.get('max_abs_chern', GapChern.max_abs_chern),
                        'spectrum.gap_chern.max_abs_chern', 0)
        alpha = number(chern.get('fill_alpha', .65), 'spectrum.gap_chern.fill_alpha')
        if not 0 <= alpha <= 1:
            raise ValueError('spectrum.gap_chern.fill_alpha must lie between 0 and 1')
        boolean(chern.get('fill_unassigned', False), 'spectrum.gap_chern.fill_unassigned')
        pixels = number(chern.get('cutoff_pixels', 1.), 'spectrum.gap_chern.cutoff_pixels')
        if pixels < 0:
            raise ValueError('spectrum.gap_chern.cutoff_pixels must be nonnegative')
        gap_chern = GapChern(0., chern_reference, limit, alpha, False, pixels)
    overrides = []
    for entry in table.get('mesh_override', []):
        keys(entry, ('p', 'q', 'shape'), 'spectrum.mesh_override')
        pair_at = validate_flux(entry.get('p'), entry.get('q'))
        if pair_at not in fluxes or any(f == pair_at for f, _ in overrides):
            raise ValueError('Mesh override must refer to a unique selected flux')
        overrides.append((pair_at, int_pair(entry.get('shape'), 'mesh_override.shape', 1)))
    return SpectrumTask(fluxes, selection, mesh, mesh_min, zero_cutoff,
                        _plot_window(table) or selection.energy_window, threshold, ranges is not None, max_step,
                        candidate_count, tuple(dimensions[pair] for pair in fluxes), reference, density_plot,
                        gap_chern, _spectrum_dos(_active(table, 'dos'), selection, blocks,
                                                table.get('zero_field_cutoff', 6.), mesh), mode, tuple(overrides),
                        electron_filling_axis=electron_axis, chern_loop=loop)


def load_config(path, *, input_text=None):
    path = Path(path).expanduser().resolve()
    text = path.read_bytes().decode('utf-8') if input_text is None else input_text
    d = tomllib.loads(text)
    keys(d, ('name', 'flavors', 'model_file', 'external_flavors', 'external_flavor', 'lattice', 'kinetic', 'potential', 'basis', 'solver',
             'plot', 'band', 'zero_field_band', 'spectrum', 'comparison', 'lattice_plot', 'density', 'dos'), 'root')
    name = d.get('name', path.parent.name)
    if not isinstance(name, str) or not name.strip():
        raise ValueError('name must be a nonempty string')
    flavors = integer(d.get('flavors', 1), 'flavors', 1)
    lattice = d.get('lattice', {})
    keys(lattice, ('a1_A', 'a2_A'), 'lattice')
    geometry = Lattice(pair(lattice.get('a1_A'), 'a1_A'), pair(lattice.get('a2_A'), 'a2_A'))
    band_table, spectrum_table = _active(d, 'band'), _active(d, 'spectrum')
    zero_band_table = _active(d, 'zero_field_band')
    density_table = _active(d, 'density')
    density = _density(density_table) if density_table is not None else None
    dos_table = _active(d, 'dos')
    dos = _dos(dos_table) if dos_table is not None else None
    exact_density = density if density is not None and density.needs_exact else None
    magnetic_band = band_table is not None and band_table.get('p') != 0
    magnetic_task = magnetic_band or spectrum_table is not None or (exact_density is not None and exact_density.p != 0)
    basis = _basis(d.get('basis', {})) if magnetic_task else BasisConfig()
    entries = [d]
    model_source = None
    if 'model_file' in d:
        from .model_file import model_filename, read_model_blocks
        filename = model_filename(d['model_file'])
        if 'kinetic' in d or 'potential' in d:
            raise ValueError('model_file and inline kinetic/potential are mutually exclusive')
        model_text = (path.parent/filename).read_bytes().decode('utf-8')
        model_source = (filename, model_text)
        entries = read_model_blocks(model_text, flavors, filename)
        if 'external_flavors' in d and integer(d['external_flavors'], 'external_flavors', 1) != len(entries):
            raise ValueError('external_flavors disagrees with model_file channel count')
        if 'external_flavor' in d:
            metadata = d['external_flavor']
            if not isinstance(metadata, list) or len(metadata) != len(entries):
                raise ValueError('Expected one external_flavor metadata table per model_file channel')
            for entry, meta in zip(entries, metadata):
                keys(meta, ('label', 'color'), 'external_flavor')
                entry.update(meta)
    elif 'external_flavors' in d or 'external_flavor' in d:
        count = integer(d.get('external_flavors'), 'external_flavors', 1)
        entries = d.get('external_flavor')
        if not isinstance(entries, list) or len(entries) != count:
            raise ValueError('Supply one [[external_flavor]] table per external_flavors entry')
        if 'kinetic' in d or 'potential' in d:
            raise ValueError('Specify kinetic and potential within each external_flavor table')
        for entry in entries:
            keys(entry, ('label', 'color', 'kinetic', 'potential'), 'external_flavor')
            if not all(isinstance(entry.get(key), dict) for key in ('kinetic', 'potential')):
                raise ValueError('Each external_flavor requires both kinetic and potential tables')
    blocks = []
    for i, entry in enumerate(entries):
        label = entry.get('label', f'Flavor {i+1}')
        color = entry.get('color', 'black')
        if not isinstance(label, str) or not label.strip():
            raise ValueError('external_flavor.label must be a nonempty string')
        if 'color' in entry:
            from .plot_style import matplotlib_runtime
            if not isinstance(color, str) or not matplotlib_runtime().colors.is_color_like(color):
                raise ValueError('external_flavor.color must be a Matplotlib color string')
        model = ContinuumModel(name, geometry.a1, geometry.a2,
            _kinetic(entry.get('kinetic', {}), flavors, geometry), _potential(entry.get('potential', {}), flavors))
        blocks.append(ExternalFlavor(label, color, model, replace(basis, boundary_plans={}, selected_levels={}, probe_results={})))
    band = _band(band_table) if band_table is not None else None
    zero_band = _band(zero_band_table, zero_field=True) if zero_band_table is not None else None
    solver = SolverConfig()
    if any(t is not None for t in (band, zero_band, spectrum_table, density, dos)):
        s = d.get('solver', {})
        keys(s, ('threads', 'max_dimension'), 'solver')
        solver = SolverConfig(threads=integer(s.get('threads', 0), 'threads', 0),
                              max_dimension=integer(s.get('max_dimension', 10000), 'solver.max_dimension', 1))
    active_plot = _active(d, 'plot', default=True)
    plot = PlotConfig(False)
    if active_plot is not None:
        keys(active_plot, ('enabled', 'dpi'), 'plot')
        plot = PlotConfig(True, integer(active_plot.get('dpi', 600), 'plot.dpi', 1))
    fixed_fluxes = [(task.p, task.q) for task in (band, exact_density) if task is not None and task.p]
    spectrum = _spectrum(spectrum_table, blocks, fixed_fluxes, solver.max_dimension) if spectrum_table is not None else None
    if spectrum is not None and spectrum.dos is not None and spectrum.dos.perturbation is not None:
        pw = block_dimension(blocks[0].model, basis, 0, 1, spectrum.dos.perturbation.cutoff)
        if pw < 2 or pw > solver.max_dimension:
            raise ValueError('spectrum.dos.perturbation must retain at least two states and fit solver.max_dimension')
    if spectrum is None:
        for block in blocks:
            block.basis.prepare(block.model, fixed_fluxes, solver.max_dimension)
    if exact_density is not None:
        capacity = sum(block_dimension(b.model, b.basis, density.p, density.q, density.zero_field_cutoff)
                       for b in blocks)/density.q
        if density.filling > capacity:
            raise ValueError(f'density.filling exceeds the retained capacity of {capacity:g} electrons per cell')
    if density is not None and density.perturbation is not None:
        dimensions = [block_dimension(b.model, b.basis, 0, 1, density.perturbation.cutoff) for b in blocks]
        if max(dimensions) > solver.max_dimension:
            raise ValueError('density.perturbation plane-wave dimension exceeds solver.max_dimension')
        if density.filling >= sum(dimensions):
            raise ValueError('density.perturbation needs empty plane-wave bands above the occupied subspace')
    if dos is not None:
        if len(blocks) != 1:
            raise ValueError('The lowest-band DOS task takes one independent external flavor')
        dimension = block_dimension(blocks[0].model, basis, 0, 1, dos.cutoff)
        if dimension < 2 or dimension > solver.max_dimension:
            raise ValueError('dos.cutoff must retain a second band and fit solver.max_dimension')
    lattice_table = _active(d, 'lattice_plot')
    lattice_task = None
    if lattice_table is not None:
        keys(lattice_table, ('enabled', 'p', 'q'), 'lattice_plot')
        lattice_task = LatticeTask(*validate_flux(lattice_table.get('p', 1), lattice_table.get('q', 1)))
    if all(task is None for task in (band, zero_band, spectrum, lattice_task, density, dos)):
        raise ValueError('Enable at least one of [band], [zero_field_band], [spectrum], [lattice_plot], [density], [dos]')
    if band is not None and any(n <= b.basis.levels(band.p, band.q) for b in blocks for n in band.convergence_levels):
        raise ValueError('band.convergence.n_levels must all exceed the primary Fock count')
    comparison = None
    c = _active(d, 'comparison')
    if c is not None:
        keys(c, ('enabled', 'models', 'reference', 'bands_per_cell'), 'comparison')
        paths = c.get('models')
        ref = c.get('reference', 'bottom')
        if ref not in ('bottom', 'top', 'neutrality'):
            raise ValueError('comparison.reference must be bottom, top or neutrality')
        if not isinstance(paths, list) or not paths or not all(isinstance(v,str) and v for v in paths):
            raise ValueError('comparison.models requires an array of TB model TOML paths')
        if len(blocks) != 1 or spectrum is None:
            raise ValueError('Peierls comparison requires one continuum block and an active spectrum')
        comparison = Comparison(tuple((path.parent/v).resolve() for v in paths), ref,
                                integer(c.get('bands_per_cell'), 'comparison.bands_per_cell', 1))
    return RunConfig(path, text, blocks[0].model, blocks[0].basis, solver, plot, band, zero_band,
                     spectrum, lattice_task, tuple(blocks), density, dos, model_source, path, comparison)
