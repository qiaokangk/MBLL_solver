"""Single-system parent-band Zeeman spectra and common gaps for spin and valley branches."""

import argparse
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
import sys
import tomllib
import numpy as np
from threadpoolctl import threadpool_limits
from scipy.linalg import eigvalsh

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from mbll.band_ranges import draw_band_ranges
from mbll.calculation import build_solver
from mbll.config import load_config, Selection
from mbll.gap_chern import ChannelSlice, label_channel, label_gaps, sum_channel_gaps, gap_window
from mbll.geometry import FLUX_QUANTUM_T_A2
from mbll.plotting import _figure
from mbll.sampling import explicit_fluxes, mesh_shape, magnetic_mesh, magnetic_coordinates
from mbll.spectrum import sampled_band_ranges
from mbll.storage import save_npz
from mbll.zeeman import zeeman_model, MU_B_EV_T


def compute(profile, case, out):
    cfg = load_config(profile)
    sn = case['coupled_spin']
    source = cfg.spectrum.fluxes
    limit = Fraction(1, 5)
    short = case['demo']
    if short:
        pairs = explicit_fluxes(
            [[0, 1], [1, 8], [1, 6], [1, 5]]
            if sn
            else [[-1, 5], [-1, 6], [-1, 8], [0, 1], [1, 8], [1, 6], [1, 5]]
        )
    else:
        pairs = tuple(x for x in source if abs(Fraction(*x)) <= limit) if sn else source
    cfg.basis.prepare(cfg.model, pairs, cfg.solver.max_dimension)
    field = FLUX_QUANTUM_T_A2 / cfg.model.lattice.area
    win = case['window_eV']
    all_edges = []
    reference = []
    for p, q in pairs:
        shape = mesh_shape(q, cfg.spectrum.k_mesh, cfg.spectrum.k_mesh_min)
        uv = magnetic_coordinates(magnetic_mesh(q, shape), q)
        if sn:
            model = zeeman_model(
                cfg.model,
                field * p / q,
                spin_z=[0.5, -0.5, 0.5, -0.5],
                orbital_z=0,
                g_s=case['g_s'],
            )
        else:
            model = cfg.model
        target = replace(cfg, model=model)
        solver = build_solver(target, p, q, Selection(), zero_cutoff=cfg.spectrum.zero_field_cutoff)
        indices = (0, 2 * q - 1) if sn else None
        e = np.array(
            [
                eigvalsh(
                    solver.hamiltonian(k),
                    subset_by_index=indices,
                    overwrite_a=True,
                    check_finite=False,
                )
                for k in uv
            ]
        )
        all_edges.append(sampled_band_ranges(p, q, e))
        reference.append(
            0 if sn else solver.dimension / (2 if case['valleys_per_spin'] == 2 else 1)
        )
    if sn:
        edges = np.concatenate(all_edges)
        gaps, links = label_gaps(pairs, edges, reference, window=win)
        datasets = {'band_ranges': edges}
        groups = [(edges, '#244765', 'coupled spins')]
    else:
        # The source calculation labels each whole orbital branch before combining
        # spin sectors and cropping to the small-field plotting interval.
        labeled = label_channel(pairs, [a[:, 3:5] for a in all_edges], reference)
        blocks = dict(zip(pairs, labeled))
        multi = case['valleys_per_spin']
        signed = set(pairs) | {(-p, q) for p, q in pairs}
        pairs = sorted(
            (x for x in signed if abs(Fraction(*x)) <= limit), key=lambda x: Fraction(*x)
        )
        ups, downs, ue, de = [], [], [], []
        for p, q in pairs:
            a = blocks[(abs(p), q) if multi == 2 else (p, q)]
            b = a if multi == 2 else blocks[-p, q]
            z = (case['g_s'] / 2 + case['orbital_z_up']) * MU_B_EV_T * field * p / q
            au = a.chern_by_count * np.sign(p) if multi == 2 else a.chern_by_count
            bd = au if multi == 2 else -b.chern_by_count
            ups.append(ChannelSlice(a.edges + z, a.reference, au))
            downs.append(ChannelSlice(b.edges - z, b.reference, bd))
            for dest, edge in ((ue, a.edges + z), (de, b.edges - z)):
                ranks = np.flatnonzero((edge[:, 0] <= win[1]) & (edge[:, 1] >= win[0]))
                dest.append(
                    np.column_stack(
                        (np.full(len(ranks), p), np.full(len(ranks), q), ranks, edge[ranks])
                    )
                )
        gaps, links = gap_window(*sum_channel_gaps(pairs, (ups, downs), [multi, multi]), win)
        ue, de = np.concatenate(ue), np.concatenate(de)
        datasets = dict(band_ranges_up=ue, band_ranges_down=de)
        groups = [(ue, '#b2182b', 'spin up'), (de, '#2166ac', 'spin down')]
    save_npz(
        out / 'spin.npz',
        flux_pairs=pairs,
        flux_unit_T=field,
        gap_chern=gaps,
        gap_chern_links=links,
        plot_window_eV=win,
        **datasets,
    )
    fig, ax = _figure()
    for rows, color, name in groups:
        draw_band_ranges(ax, rows, color, label=name)
    ax.autoscale_view()
    ax.set_ylim(*win)
    ax.set(xlabel='Flux per cell (h/e)', ylabel='Energy (eV)')
    ax.legend()
    fig.savefig(out / 'spin.png', dpi=cfg.plot.dpi)
    fig, ax = _figure()
    keep = np.isfinite(gaps['C']) & (gaps['C'] != 0)
    if np.any(keep):
        g = gaps[keep]
        widths = g['upper_eV'] - g['lower_eV']
        ax.scatter(g['p'] / g['q'], g['nu'], s=8 * widths / widths.max(), c=g['C'], cmap='coolwarm')
    ax.set(xlabel='Flux per cell (h/e)', ylabel='Common-gap filling per cell')
    fig.savefig(out / 'spin_gaps.png', dpi=cfg.plot.dpi)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='Case spin_quick.toml or spin_paper.toml')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    file = args.input.resolve()
    with file.open('rb') as stream:
        case = tomllib.load(stream)
    out = args.out or file.parent / 'out' / file.stem
    out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(1):
        compute(file.parent / case['case_input'], case, out)
