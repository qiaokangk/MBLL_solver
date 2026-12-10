"""Single-system Zeeman spectra and Wannier diagrams for independent or coupled spins."""
import argparse
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
import sys
import tomllib

import numpy as np
from scipy.linalg import eigvalsh
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from mbll.band_ranges import draw_band_ranges
from mbll.calculation import build_solver
from mbll.chern_spectrum import minimum_display_width, wannier_window
from mbll.config import load_config, Selection
from mbll.resume import model_signature
from mbll.gap_chern import ChannelSlice, label_channel, label_gaps, sum_channel_gaps, wannier_gap_table
from mbll.geometry import FLUX_QUANTUM_T_A2
from mbll.plotting import _figure, _range_figure
from mbll.sampling import explicit_fluxes, mesh_shape, magnetic_mesh, magnetic_coordinates
from mbll.spectrum import sampled_band_ranges
from mbll.storage import save_npz
from mbll.zeeman import zeeman_model, MU_B_EV_T


def scan_pairs(cfg, case):
    if case['demo']:
        pairs = [(0, 1), (1, 8), (1, 6), (1, 5)]
        if not case['coupled_spin']:
            pairs += [(-p, q) for p, q in pairs if p]
        return explicit_fluxes(pairs)
    return tuple((p, q) for p, q in cfg.spectrum.fluxes
                 if not case['coupled_spin'] or abs(Fraction(p, q)) <= Fraction(1, 5))


def solve_edges(cfg, case, pairs, field):
    cfg.basis.prepare(cfg.model, pairs, cfg.solver.max_dimension)
    all_edges, reference = [], []
    for job, (p, q) in enumerate(pairs, 1):
        shape = dict(cfg.spectrum.mesh_overrides).get((p, q), mesh_shape(q, cfg.spectrum.k_mesh, cfg.spectrum.k_mesh_min))
        uv = magnetic_coordinates(magnetic_mesh(q, shape), q)
        model = cfg.model
        if case['coupled_spin']:
            model = zeeman_model(model, field*p/q, spin_z=[.5, -.5, .5, -.5], orbital_z=0, g_s=case['g_s'])
        solver = build_solver(replace(cfg, model=model), p, q, Selection(), zero_cutoff=cfg.spectrum.zero_field_cutoff)
        indices = (0, 2*q-1) if case['coupled_spin'] else None
        e = np.array([eigvalsh(solver.hamiltonian(k), subset_by_index=indices, overwrite_a=True,
                               check_finite=False) for k in uv])
        all_edges.append(sampled_band_ranges(p, q, e))
        print(f'Spin spectrum {job}/{len(pairs)}: flux={p}/{q}, mesh={shape}, dimension={solver.dimension}', flush=True)
        reference.append(solver.dimension/(2 if case['valleys_per_spin'] == 2 else 1))
    return all_edges, reference


def flux_groups(rows):
    return np.split(rows, np.flatnonzero(np.any(rows[1:, :2] != rows[:-1, :2], axis=1))+1)


def load_orbital_edges(path, cfg, case, pairs):
    if case['coupled_spin']:
        raise ValueError('Coupled spins require diagonalizing the Zeeman Hamiltonian or its saved spin spectrum')
    with np.load(path, allow_pickle=False) as data:
        if not np.array_equal(data['flux_pairs'], pairs):
            raise ValueError('The orbital archive must cover the complete parent labeling scan')
        parent = load_config(path.with_name('input.used.toml'))
        if (len(parent.external_flavors) != 1 or model_signature(parent.model) != model_signature(cfg.model)
                or parent.spectrum.zero_field_cutoff != cfg.spectrum.zero_field_cutoff):
            raise ValueError('The orbital archive must use the same continuum Hamiltonian and plane-wave cutoff')
        meshes, levels = [], []
        for p, q in pairs:
            meshes.append(dict(cfg.spectrum.mesh_overrides).get((p,q), mesh_shape(q, cfg.spectrum.k_mesh,
                                                                                  cfg.spectrum.k_mesh_min)))
            levels.append(cfg.basis.flavor_levels(p, q, cfg.model.flavors) if p else (0,)*cfg.model.flavors)
        if not (np.array_equal(data['k_mesh_shapes'], meshes)
                and np.array_equal(data['flavor_levels_per_flux'][:, 0], levels)):
            raise ValueError('The orbital archive must use the selected meshes and oscillator cutoffs')
        edges = flux_groups(data['band_ranges'])
        dimensions = data['dimensions']
        for pair, bands, size in zip(pairs, edges, dimensions, strict=True):
            if not ((bands[:, :2] == pair).all() and np.array_equal(bands[:, 2], np.arange(size))):
                raise ValueError('The independent-spin construction requires every orbital band')
    return edges, dimensions/(2 if case['valleys_per_spin'] == 2 else 1)


def independent_spin_data(pairs, all_edges, reference, case, field):
    # Label each complete orbital scan before field reversal, multiplicity, and the low-field crop.
    labeled = label_channel(pairs, [a[:, 3:5] for a in all_edges], reference)
    blocks = dict(zip(pairs, labeled, strict=True))
    mult = case['valleys_per_spin']
    signed = set(pairs) | {(-p, q) for p, q in pairs}
    pairs = sorted((x for x in signed if abs(Fraction(*x)) <= Fraction(1, 5)), key=lambda x: Fraction(*x))
    ranges = {'up': [], 'down': []}
    labels = {'up': [], 'down': []}
    refs = []
    for p, q in pairs:
        a = blocks[(abs(p), q) if mult == 2 else (p, q)]
        b = a if mult == 2 else blocks[-p, q]
        z = (case['g_s']/2+case['orbital_z_up'])*MU_B_EV_T*field*p/q
        cu = a.chern_by_count*np.sign(p) if mult == 2 else a.chern_by_count
        cd = cu if mult == 2 else -b.chern_by_count
        refs.append([a.reference, b.reference])
        for name, block, delta, chern in [('up', a, z, cu), ('down', b, -z, cd)]:
            n = len(block.edges)
            ranges[name].append(np.column_stack((np.full(n,p), np.full(n,q), np.arange(n), block.edges+delta)))
            labels[name].append(chern)  # Includes both exterior sectors (ranks 0 and n).
    return dict(flux_pairs=np.asarray(pairs), channel_multiplicities=[mult, mult], channel_references=refs,
                band_ranges_up=np.concatenate(ranges['up']), band_ranges_down=np.concatenate(ranges['down']),
                occupied_chern_up=np.concatenate(labels['up']), occupied_chern_down=np.concatenate(labels['down']))


def spin_gap_data(data, case):
    pairs, window = data['flux_pairs'], case['window_eV']
    if case['coupled_spin']:
        if 'band_ranges' not in data:
            raise ValueError('Supply the coupled-spin archive for this case')
        gaps, links = label_gaps(pairs, data['band_ranges'], np.zeros(len(pairs)), window=window)
        method = 'descending_q'
    else:
        if 'channel_references' not in data:
            raise ValueError('This old spin archive only stores windowed spin edges. Use --orbital-spectrum '
                             'with the complete parent spectrum, or run the spin profile again.')
        channels = []
        for index, name in enumerate(('up', 'down')):
            groups = flux_groups(data['band_ranges_'+name])
            sizes = [len(g)+1 for g in groups]
            labels = np.split(data['occupied_chern_'+name], np.cumsum(sizes)[:-1])
            refs = np.asarray(data['channel_references'])[:, index]
            channels.append([ChannelSlice(g[:, 3:5], ref, c)
                             for g, ref, c in zip(groups, refs, labels, strict=True)])
        gaps, links = sum_channel_gaps(pairs, channels, data['channel_multiplicities'], window=window)
        method = 'channel_sum'
    fan, labels = wannier_gap_table(gaps, 1, window)
    return dict(gap_label_method=method, gap_chern=gaps, gap_chern_links=links, wannier_gaps=fan,
                wannier_gap_chern=labels, plot_window_eV=window)


def spin_fan(data, cfg, case, window, filling=None):
    gaps = data['wannier_gaps']
    labels = np.asarray(data['wannier_gap_chern'])
    fig, ax, _ = _range_figure()
    minimum = minimum_display_width(ax, window, cfg.plot.dpi, case.get('cutoff_pixels', 1.))
    keep = wannier_window(gaps[:, 4], gaps[:, 5], gaps[:, 3], window, filling)
    keep &= np.isfinite(labels) & (labels != 0) & (gaps[:, 6] >= minimum)
    g = gaps[keep]
    if len(g):
        ax.scatter(g[:, 0]/g[:, 1], g[:, 3], s=8*g[:, 6]/g[:, 6].max(), c=labels[keep], cmap='coolwarm')
    pairs = np.asarray(data['flux_pairs'])
    flux = pairs[:, 0]/pairs[:, 1]
    ax.set(xlim=(flux.min()-.006, flux.max()+.006), xlabel='Flux per cell (h/e)',
           ylabel='Occupied filling relative to reference')
    if filling is not None:
        ax.set_ylim(*filling)
    return fig


def compute(profile, case, out, *, archive=None, orbital_spectrum=None):
    cfg = load_config(profile)
    field = FLUX_QUANTUM_T_A2/cfg.model.lattice.area
    if archive is not None:
        with np.load(archive, allow_pickle=False) as saved:
            data = dict(saved)
    else:
        pairs = scan_pairs(cfg, case)
        if orbital_spectrum is not None:
            edges, refs = load_orbital_edges(orbital_spectrum, cfg, case, pairs)
        else:
            edges, refs = solve_edges(cfg, case, pairs, field)
        data = (dict(flux_pairs=np.asarray(pairs), band_ranges=np.concatenate(edges)) if case['coupled_spin']
                else independent_spin_data(pairs, edges, refs, case, field))
    data.update(spin_gap_data(data, case), flux_unit_T=field, dpi=cfg.plot.dpi,
                cutoff_pixels=case.get('cutoff_pixels', 1.))
    if 'zoom_window_eV' in case:
        data.update(zoom_window_eV=case['zoom_window_eV'], zoom_filling=case['zoom_filling'])
    if archive is None or archive.resolve() != (out/'spin.npz').resolve():
        save_npz(out/'spin.npz', **data)
    fig, ax = _figure()
    groups = ([(data['band_ranges'], '#244765', 'coupled spins')] if case['coupled_spin'] else
              [(data['band_ranges_up'], '#b2182b', 'spin up'), (data['band_ranges_down'], '#2166ac', 'spin down')])
    for rows, color, name in groups:
        draw_band_ranges(ax, rows, color, limits=case['window_eV'], label=name)
    ax.autoscale_view()
    ax.set_ylim(*case['window_eV'])
    ax.set(xlabel='Flux per cell (h/e)', ylabel='Energy (eV)')
    ax.legend()
    fig.savefig(out/'spin.png', dpi=cfg.plot.dpi)
    spin_fan(data, cfg, case, case['window_eV']).savefig(out/'spin_gaps.png', dpi=cfg.plot.dpi)
    if 'zoom_window_eV' in case:
        spin_fan(data, cfg, case, case['zoom_window_eV'], case['zoom_filling']).savefig(
            out/'spin_gaps_zoom.png', dpi=cfg.plot.dpi)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='Case spin_quick.toml or spin_paper.toml')
    parser.add_argument('--out', type=Path)
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument('--archive', type=Path, help='Redraw from the channel edges in spin.npz')
    sources.add_argument('--orbital-spectrum', type=Path, help='Reuse a complete independent-spin parent spectrum.npz')
    args = parser.parse_args()
    file = args.input.resolve()
    with file.open('rb') as stream:
        case = tomllib.load(stream)
    out = args.out or file.parent/'out'/file.stem
    out.mkdir(parents=True, exist_ok=True)
    try:
        with threadpool_limits(1):
            compute(file.parent/case['case_input'], case, out, archive=args.archive, orbital_spectrum=args.orbital_spectrum)
    except (ValueError, OSError) as error:
        parser.exit(1, f'{parser.prog}: {error}\n')
