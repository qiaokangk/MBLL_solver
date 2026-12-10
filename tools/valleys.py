"""Symmetry-related zero-field paths, valence Chern numbers and conduction-pair maps."""

import argparse
from pathlib import Path
import sys
import numpy as np
from scipy.linalg import eigh, eigvalsh
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from mbll.config import load_config
from mbll.plotting import _figure
from mbll.sampling import magnetic_mesh, sample_path
from mbll.storage import save_npz
from mbll.zero_field import PlaneWaveModel
from mbll.zero_field_chern import chern_grid


def valley_paths(pw, task, symmetry, out, dpi):
    points, distance, nodes = sample_path(task.vertices, pw.geometry.reciprocal, task.n_k)
    c3 = np.array([[-1, -1], [1, 0]])
    related = (
        [points, -points]
        if symmetry == 'tr'
        else [points @ np.linalg.matrix_power(c3, (-i) % 3).T for i in range(3)]
    )
    names = ['+K', '−K'] if symmetry == 'tr' else ['M0', 'M1', 'M2']
    count = task.selection.count(1, dimension=pw.dimension) or pw.dimension
    groups = [
        [
            eigvalsh(pw.hamiltonian(k), subset_by_index=(0, count - 1), check_finite=False)
            for k in path
        ]
        for path in related
    ]
    save_npz(
        out / 'valleys.npz',
        k_fractional=points,
        path_distance_inv_A=distance,
        valley_energy_eV=groups,
        path_node_indices=nodes,
        path_node_labels=task.labels,
        valleys=names,
    )
    fig, ax = _figure()
    for group, name, color, style in zip(
        groups, names, ['#a12f28', '#32659b', '#307558'], ['-', '--', ':']
    ):
        values = np.asarray(group)
        if task.plot_window:
            lo, hi = task.plot_window
            values = values[:, (values.max(axis=0) >= lo) & (values.min(axis=0) <= hi)]
        lines = ax.plot(distance, values, color=color, linestyle=style, linewidth=0.9)
        if lines:
            lines[0].set_label(name)
    ax.set_xticks(distance[nodes], ['Γ' if name == 'Gamma' else name for name in task.labels])
    ax.set(xlim=(distance[0], distance[-1]), ylabel='Energy (eV)', ylim=task.plot_window)
    ax.legend()
    fig.savefig(out / 'valleys.png', dpi=dpi)


def valence_chern(pw, n, out):
    states, gaps = [], []
    for k in magnetic_mesh(1, (n, n)):
        e, v = eigh(
            pw.hamiltonian(k),
            subset_by_index=(pw.dimension - 4, pw.dimension - 1),
            check_finite=False,
        )
        states.append(v[:, -1:-4:-1])
        gaps.append(np.diff(e)[::-1])
    frame = np.reshape(states, (n, n, -1, pw.n_components, 3))
    c, plaquette, link = chern_grid(frame, pw.indices)
    save_npz(
        out / 'chern.npz',
        chern=c,
        max_abs_plaquette_rad=plaquette,
        min_link_abs=link,
        minimum_direct_gaps_eV=np.min(gaps, axis=0),
        mesh=n,
        labels=['V1', 'V2', 'V3', 'V1–3'],
    )
    print('C(V1,V2,V3,V1–3):', np.round(c, 6), 'largest plaquette (rad):', plaquette.max())


def pair_map(pw, n, out, dpi, saddle_fractions):
    axis = np.arange(n) / n
    uv = np.stack(np.meshgrid(axis, axis, indexing='ij'), axis=-1)
    e = np.array(
        [
            eigvalsh(pw.hamiltonian(k), subset_by_index=(0, 3), check_finite=False)
            for k in uv.reshape(-1, 2)
        ]
    ).reshape(n, n, 4)
    avg = e[:, :, :2].mean(axis=-1)
    derivative = np.array(
        [(np.roll(avg, -1, i) - np.roll(avg, 1, i)) * n / 2 for i in (0, 1)]
    ).reshape(2, -1)
    gradient = np.linalg.solve(pw.geometry.reciprocal.T, derivative)
    values = np.linalg.eigvalsh(gradient @ gradient.T / n**2)
    fractions = np.asarray(saddle_fractions, dtype=float)
    width = np.ptp(avg)
    save_npz(
        out / 'pair_map.npz',
        axis=axis,
        energy_meV=1000 * e,
        pair_mean_eV=avg,
        reciprocal=pw.geometry.reciprocal,
        cutoff=pw.cutoff,
        velocity_ratio=np.sqrt(values[1] / values[0]),
        saddle_fractions=fractions,
        saddle_contour_meV=1000 * (avg.min() + width * fractions),
    )
    fig, ax = _figure()
    normalized = np.pad((avg - avg.min()) / width, ((0, 1), (0, 1)), mode='wrap')
    periodic_axis = np.arange(n + 1) / n
    image = ax.pcolormesh(
        periodic_axis, periodic_axis, normalized.T, shading='auto', cmap='viridis'
    )
    ax.contour(
        periodic_axis,
        periodic_axis,
        normalized.T,
        levels=[0.2, 0.4, 0.6, 0.8],
        colors='white',
        linewidths=0.5,
    )
    if len(fractions):
        for level, color, style in (
            (fractions[1], '#bc3331', 'solid'),
            (fractions[0], '#253d88', 'dashed'),
        ):
            ax.contour(
                periodic_axis,
                periodic_axis,
                normalized.T,
                levels=[level],
                colors=color,
                linestyles=style,
                linewidths=1.1,
            )
    ax.set(xlim=(0, 1), ylim=(0, 1))
    fig.colorbar(image, ax=ax, label='Pair-averaged dispersion / bandwidth (from minimum)')
    ax.set(xlabel='k₁', ylabel='k₂', aspect='equal')
    fig.savefig(out / 'pair_map.png', dpi=dpi)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--symmetry', choices=('tr', 'c3'), required=True)
    parser.add_argument(
        '--chern-mesh', type=int, help='Compute the three highest +K valence-band Chern numbers'
    )
    parser.add_argument(
        '--map-size', type=int, help='Compute the lowest conduction-pair map on an N × N grid'
    )
    parser.add_argument(
        '--map-cutoff',
        type=float,
        help='Independent PW cutoff for the pair map, in G_min (default: path cutoff)',
    )
    parser.add_argument('--out', type=Path)
    parser.add_argument(
        '--saddle-fractions',
        type=float,
        nargs=2,
        default=(),
        metavar=('LOW', 'HIGH'),
        help='Two contour energies as fractions of the pair-mean bandwidth from its minimum',
    )
    args = parser.parse_args()
    if args.saddle_fractions and not (
        args.map_size and 0 <= args.saddle_fractions[0] <= args.saddle_fractions[1] <= 1
    ):
        parser.error('--saddle-fractions needs --map-size and 0 <= LOW <= HIGH <= 1')
    cfg = load_config(args.input.resolve())
    task = cfg.zero_field_band
    if task is None:
        parser.error('Enable zero_field_band in the input')
    if any(n is not None and n < 3 for n in (args.chern_mesh, args.map_size)):
        parser.error('Mesh counts must be at least three')
    out = args.out or args.input.parent / 'out' / args.input.stem / 'valleys'
    out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(1):
        pw = PlaneWaveModel(cfg.model, task.zero_field_cutoff)
        valley_paths(pw, task, args.symmetry, out, cfg.plot.dpi)
        if args.chern_mesh:
            valence_chern(pw, args.chern_mesh, out)
        if args.map_size:
            map_model = (
                pw if args.map_cutoff is None else PlaneWaveModel(cfg.model, args.map_cutoff)
            )
            pair_map(map_model, args.map_size, out, cfg.plot.dpi, args.saddle_fractions)
