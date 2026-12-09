"""Wannier–Peierls benchmarks at identical flux, magnetic k and filling rank."""

import numpy as np
from .sampling import magnetic_coordinates
from .spectrum import sampled_band_ranges, spectrum_meshes
from .storage import save_npz, save_table
from .tb.model import load_model
from .tb.magnetic import magnetic_energies, bloch_hamiltonian


def rank_slice(reference, dimension, count):
    if count > dimension:
        raise ValueError(f'Target contains {count} levels, basis has {dimension}')
    if reference == 'neutrality' and (dimension - count) % 2:
        raise ValueError('Central ranks have a half-integral offset')
    start = {'bottom': 0, 'top': dimension - count, 'neutrality': (dimension - count) // 2}[
        reference
    ]
    return slice(start, start + count)


def compare_zero_field_path(config, model, directory):
    """Evaluate both models on the chemical path selected in the continuum case."""
    from scipy.linalg import eigvalsh
    from .config import block_dimension
    from .zero_field import PlaneWaveModel

    task = config.zero_field_band
    with np.load(config.input_path.parent / 'data/zero_field_band.npz') as archive:
        points = archive['k_fractional']
        distance = archive['path_distance_inv_A']
        nodes, labels = archive['path_node_indices'], archive['path_node_labels']
        continuum = archive['energy_eV']
    count, ref = config.comparison.bands_per_cell, config.comparison.reference
    dimension = block_dimension(config.model, config.basis, 0, 1, task.zero_field_cutoff)
    target = rank_slice(ref, dimension, count)
    if target.stop <= continuum.shape[1]:
        matched = continuum[:, target]
    else:
        pw = PlaneWaveModel(config.model, task.zero_field_cutoff)
        matched = np.asarray(
            [
                eigvalsh(pw.hamiltonian(k), subset_by_index=(target.start, target.stop - 1))
                for k in points
            ]
        )
    tight_binding = np.linalg.eigvalsh(bloch_hamiltonian(model, points))
    subspace = rank_slice(ref, model.n_orbitals, count)
    save_npz(
        directory / 'zero_field_path.npz',
        k_fractional=points,
        path_distance_inv_A=distance,
        path_node_indices=nodes,
        path_node_labels=labels,
        tb_eV=tight_binding,
        matched_mbll_eV=matched,
        matched_tb_eV=tight_binding[:, subspace],
        mbll_ranks=np.arange(target.start, target.stop),
        tb_ranks=np.arange(subspace.start, subspace.stop),
    )
    if config.plot.enabled:
        from .plotting import _figure

        fig, ax = _figure()
        mbll_lines = ax.plot(distance, matched, color='#2166ac', linewidth=1.3)
        tb_lines = ax.plot(
            distance, tight_binding[:, subspace], '--', color='#b2182b', linewidth=0.9
        )
        ax.legend([mbll_lines[0], tb_lines[0]], ['Continuum', 'Wannier'])
        ax.set_xticks(distance[nodes], ['Γ' if name == 'Gamma' else name for name in labels])
        ax.set(xlim=(distance[0], distance[-1]), ylabel='Energy (eV)')
        fig.savefig(directory / 'zero_field_path.png', dpi=config.plot.dpi)


def compare(config):
    task = config.comparison
    base = config.input_path.parent
    with np.load(base / 'data/spectrum.npz') as ll:
        results = {
            key: ll[key]
            for key in ('flux_pairs', 'flux_offsets', 'k1', 'k2', 'energy_eV', 'band', 'dimensions')
        }
    if not np.array_equal(config.spectrum.fluxes, results['flux_pairs']):
        raise ValueError('Flux list differs between continuum calculation and comparison')
    for path in task.models:
        model = load_model(path)
        # Wannier90 expresses the oriented plane in a frame with a1 along x.
        tb_cell = np.stack([model.a1, model.a2])
        ll_cell = np.stack([config.model.a1, config.model.a2])
        if not np.allclose(tb_cell @ tb_cell.T, ll_cell @ ll_cell.T, rtol=1e-12, atol=1e-10):
            raise ValueError(f'{path.name} has a different oriented primitive cell')
        rows, tb_ranges, selected_tb_ranges, ll_ranges, metrics = [], [], [], [], []
        for i, (p, q, _, points) in enumerate(spectrum_meshes(config.spectrum)):
            span = slice(*results['flux_offsets'][i : i + 2])
            nk = len(points)
            levels = results['energy_eV'][span].reshape(nk, -1)
            for j, key in enumerate(('k1', 'k2')):
                if not np.all(results[key][span].reshape(levels.shape) == points[:, j, None]):
                    raise ValueError(f'Magnetic momentum mismatch at {p}/{q}')
            count = task.bands_per_cell * q
            ll_slice = rank_slice(task.reference, int(results['dimensions'][i]), count)
            if ll_slice.stop > levels.shape[1]:
                raise ValueError('Spectrum selection omits the requested continuum ranks')
            if not np.array_equal(
                results['band'][span].reshape(levels.shape)[0], np.arange(levels.shape[1])
            ):
                raise ValueError('Continuum archive must contain absolute, sorted ranks')
            tb_slice = rank_slice(task.reference, model.n_orbitals * q, count)
            tb = (
                magnetic_energies(model, p, q, magnetic_coordinates(points, q))
                if p
                else np.linalg.eigvalsh(bloch_hamiltonian(model, points))
            )
            # Keep the wider TB spectrum for the appendix and the matched target for Fig. 7.
            tb_ranges.append(sampled_band_ranges(p, q, tb))
            tb, cont = tb[:, tb_slice], levels[:, ll_slice]
            selected_tb_ranges.append(sampled_band_ranges(p, q, tb))
            ll_ranges.append(sampled_band_ranges(p, q, cont))
            k, rank = np.indices(cont.shape).reshape(2, -1)
            delta = tb - cont
            rows.append(
                np.column_stack(
                    (
                        np.full(len(k), p),
                        np.full(len(k), q),
                        points[k],
                        rank + ll_slice.start,
                        rank + tb_slice.start,
                        cont.ravel(),
                        tb.ravel(),
                        delta.ravel(),
                    )
                )
            )
            metrics.append([p, q, delta.mean(), np.sqrt(np.mean(delta**2)), np.max(abs(delta))])
        rows, metrics = np.concatenate(rows), np.array(metrics)
        zero = rows[rows[:, 0] == 0, 6]
        width = np.ptp(zero) if len(zero) else np.nan
        metrics = np.column_stack(
            (metrics, 100 * metrics[:, 3] / width if width > 0 else np.full(len(metrics), np.nan))
        )
        directory = base / 'comparison' / model.name
        directory.mkdir(parents=True, exist_ok=True)
        if config.zero_field_band:
            compare_zero_field_path(config, model, directory)
        columns = 'p q k1 k2 mbll_rank tb_rank mbll_eV tb_eV delta_eV'
        save_npz(
            directory / 'matched.npz',
            levels=rows,
            columns=columns.split(),
            rms=metrics,
            flux_pairs=results['flux_pairs'],
            flux_mode=config.spectrum.flux_mode,
            tb_ranges=np.concatenate(tb_ranges),
            matched_tb_ranges=np.concatenate(selected_tb_ranges),
            matched_mbll_ranges=np.concatenate(ll_ranges),
            zero_field_bandwidth_eV=width,
            centers_fractional=model.tau,
        )
        save_table(
            directory / 'rms.dat', metrics, 'p q mean_delta_eV rms_eV max_abs_eV rms_percent_W0'
        )
        if config.plot.enabled:
            from .band_ranges import draw_band_ranges
            from .plotting import _figure

            fig, ax = _figure()
            draw_band_ranges(ax, np.concatenate(ll_ranges), '#2166ac', label='MBLL', width=1.4)
            draw_band_ranges(
                ax, np.concatenate(selected_tb_ranges), '#b2182b', label='Peierls', width=0.65
            )
            ax.autoscale_view()
            ax.set(xlabel='Flux per cell (h/e)', ylabel='Energy (eV)')
            ax.legend()
            fig.savefig(directory / 'comparison.png', dpi=config.plot.dpi)
            if np.isfinite(width) and width > 0:
                fig, ax = _figure()
                ax.plot(metrics[:, 0] / metrics[:, 1], metrics[:, 5], '.-', linewidth=0.8)
                ax.set(
                    xlabel='Flux per cell (h/e)',
                    ylabel='Matched RMS error (% of zero-field bandwidth)',
                )
                fig.savefig(directory / 'rms.png', dpi=config.plot.dpi)
        print(f'{model.name}: {len(rows)} matched levels, {directory}')
