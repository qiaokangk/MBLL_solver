"""Dispersion, open orbits and magnetic subbands of an anisotropic triangular lattice."""

from pathlib import Path
import tomllib
import numpy as np
from .tb.model import Hopping, Model
from .tb.magnetic import bloch_hamiltonian, magnetic_energies
from .sampling import explicit_fluxes, magnetic_coordinates, magnetic_mesh, mesh_shape
from .spectrum import sampled_band_ranges
from .gap_chern import label_gaps
from .storage import save_npz
from .validation import keys, number, int_pair, integer


def build_model(name, t_perp, t_par):
    a1 = np.array([np.sqrt(3.0) / 2.0, -0.5])
    a2 = np.array([0.0, 1.0])
    tau = np.array([[0.0, 0.0]])
    bonds = [
        (0, 1, t_par),
        (0, -1, t_par),
        (1, 0, t_perp),
        (-1, 0, t_perp),
        (1, 1, t_perp),
        (-1, -1, t_perp),
    ]
    hoppings = tuple(
        Hopping(j=i, alpha1=0, alpha2=0, ell1=e1, ell2=e2, amplitude=complex(amp))
        for i, (e1, e2, amp) in enumerate(bonds)
    )
    return Model(name=name, a1=a1, a2=a2, tau=tau, hoppings=hoppings)


def open_orbit_fraction(t_perp, t_par):
    """Analytic open-orbit energy fraction for t_par > 0 on the C2x triangular lattice."""
    if t_par <= 0:
        return 0.0
    r = abs(t_perp / t_par)
    e_max = 2.0 * t_par + 4.0 * abs(t_perp)
    if r >= 2.0:
        e_min = 2.0 * t_par - 4.0 * abs(t_perp)
    else:
        e_min = -2.0 * t_par - (t_perp**2) / t_par
    bw = e_max - e_min
    if r >= 1.0:
        return 0.0, (e_min, e_max), None
    lo_open = -2.0 * t_par
    hi_open = 2.0 * t_par - 4.0 * abs(t_perp)
    return (hi_open - lo_open) / bw, (e_min, e_max), (lo_open, hi_open)


def make_path(n_seg=100):
    # Gamma -> M (b1/2) -> K (b1/3+b2/3) -> M' (b2/2) -> Gamma
    nodes = np.array(
        [
            [0.0, 0.0],
            [0.5, 0.0],
            [1.0 / 3.0, 1.0 / 3.0],
            [0.0, 0.5],
            [0.0, 0.0],
        ]
    )
    labels = ['Gamma', 'M', 'K', "M'", 'Gamma']
    b1 = np.array([4.0 * np.pi / np.sqrt(3.0), 0.0])
    b2 = np.array([2.0 * np.pi / np.sqrt(3.0), 2.0 * np.pi])
    rec = np.column_stack((b1, b2))
    k_list, dist_list, idx = [], [], [0]
    d0 = 0.0
    for seg in range(len(nodes) - 1):
        start, stop = nodes[seg], nodes[seg + 1]
        ts = np.linspace(0.0, 1.0, n_seg + 1)
        if seg > 0:
            ts = ts[1:]
        pts = start[None, :] + ts[:, None] * (stop - start)[None, :]
        step = np.linalg.norm(rec @ (stop - start))
        ds = d0 + ts * step
        k_list.append(pts)
        dist_list.append(ds)
        d0 += step
        idx.append(sum(len(x) for x in k_list) - 1)
    return (
        np.vstack(k_list),
        np.concatenate(dist_list),
        np.asarray(idx, dtype=int),
        np.asarray(labels),
    )


def run_triangular(path, out):
    from .band_ranges import draw_band_ranges
    from .plotting import _figure
    from .validation import boolean
    from threadpoolctl import threadpool_limits

    cfg = tomllib.loads(path.read_text())
    keys(cfg, ('flux_file', 'n_path', 'map_size', 'plot', 'dpi', 'model'), 'triangular')
    pairs = explicit_fluxes(np.loadtxt(path.parent / cfg['flux_file'], dtype=int, ndmin=2).tolist())
    nmap = integer(cfg.get('map_size', 96), 'map_size', 2)
    dpi = integer(cfg.get('dpi', 160), 'dpi', 1)
    path_k, distance, nodes, labels = make_path(integer(cfg.get('n_path', 100), 'n_path', 2))
    coords = np.arange(nmap) / nmap
    x, y = np.meshgrid(coords, coords, indexing='ij')
    tiles = np.column_stack((x.ravel(), y.ravel()))
    for spec in cfg['model']:
        keys(spec, ('name', 't_perp', 't_parallel', 'k_mesh'), 'model')
        perpendicular = number(spec['t_perp'], 't_perp')
        parallel = number(spec['t_parallel'], 't_parallel', positive=True)
        K = int_pair(spec.get('k_mesh', [24, 24]), 'k_mesh', 1)
        model = build_model(spec['name'], perpendicular, parallel)
        zero = bloch_hamiltonian(model, path_k)[:, 0, 0].real
        bz = bloch_hamiltonian(model, tiles)[:, 0, 0].real.reshape(nmap, nmap)
        ranges = []
        with threadpool_limits(limits=1):
            for p, q in pairs:
                points = magnetic_mesh(q, mesh_shape(q, K))
                e = (
                    magnetic_energies(model, p, q, magnetic_coordinates(points, q))
                    if p
                    else bloch_hamiltonian(model, points)[:, 0, 0].real[:, None]
                )
                ranges.append(sampled_band_ranges(p, q, e))
        fractions = []
        for edges in ranges:
            spread = edges[-1, 4] - edges[0, 3]
            resolved = np.maximum(0.0, edges[1:, 3] - edges[:-1, 4]).sum()
            fractions.append(resolved / spread if spread > 0 else 0.0)
        br = np.concatenate(ranges)
        gaps, links = label_gaps(pairs, br, np.zeros(len(pairs)))
        fraction, band_edges, bounds = open_orbit_fraction(perpendicular, parallel)
        save_npz(
            out / (model.name + '.npz'),
            k_fractional=path_k,
            path_distance=distance,
            path_node_indices=nodes,
            path_node_labels=labels,
            zero_field_e=zero,
            bz_map_e=bz,
            axis=coords,
            flux_pairs=pairs,
            flux_mode='explicit',
            band_ranges=br,
            gap_chern=gaps,
            gap_chern_links=links,
            k_mesh=K,
            gap_fractions=fractions,
            open_orbit_fraction=fraction,
            band_edges=band_edges,
            open_window=[] if bounds is None else bounds,
            t_par=parallel,
            t_perp=perpendicular,
        )
        if boolean(cfg.get('plot', True), 'plot'):
            from .chern_spectrum import draw_chern_gaps

            fig, ax = _figure()
            draw_band_ranges(ax, br, '#244765')
            ax.set(
                xlim=(min(p / q for p, q in pairs) - 0.01, max(p / q for p, q in pairs) + 0.01),
                ylim=(band_edges[0] - 0.15, band_edges[1] + 0.15),
                xlabel='Flux per cell (h/e)',
                ylabel='Energy (t)',
            )
            fields = dict(gap_chern=gaps, band_ranges=br, flux_pairs=np.asarray(pairs))
            draw_chern_gaps(ax, fields, links, 5, window_eV=band_edges, band_width=0.6, dpi=dpi)
            fig.savefig(out / (model.name + '_spectrum.png'), dpi=dpi)
            fig, ax = _figure()
            ax.plot(distance, zero, color='#244765')
            if bounds:
                ax.axhspan(*bounds, color='#fbb952', alpha=0.35)
            ax.set_xticks(distance[nodes], ['Γ' if label == 'Gamma' else label for label in labels])
            ax.set(xlim=(0, distance[-1]), ylabel='Energy (t)')
            fig.savefig(out / (model.name + '_path.png'), dpi=dpi)
            fig, ax = _figure()
            image = ax.pcolormesh(x, y, bz, shading='nearest', cmap='viridis')
            ax.contour(x, y, bz, levels=7, colors='white', linewidths=0.45)
            saddles = sorted(set((-2 * parallel, 2 * parallel - 4 * abs(perpendicular))))
            for j, saddle in enumerate(saddles):
                if bz.min() < saddle < bz.max():
                    ax.contour(
                        x,
                        y,
                        bz,
                        levels=[saddle],
                        colors=['#f54946' if j else '#192d85'],
                        linewidths=0.9,
                    )
            fig.colorbar(image, ax=ax, label='Energy (t)')
            ax.set(
                xlabel='k1 (primitive reciprocal units)',
                ylabel='k2 (primitive reciprocal units)',
                aspect='equal',
            )
            fig.savefig(out / (model.name + '_dispersion.png'), dpi=dpi)
        print(f'{model.name}: {len(pairs)} fluxes, open-orbit fraction {fraction:.6f}')
