"""Audit internal gaps and the scatter artist of a single-case Wannier diagram."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import tomllib
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from mbll import plotting
from mbll.config import load_config


def positive_gaps(data, reference):
    """Independent enumeration, using zero-based ranks and indirect extrema at each flux."""
    bands = data['band_ranges']
    boundaries = np.flatnonzero((bands[1:, :2] != bands[:-1, :2]).any(axis=1)) + 1
    rows = []
    for (p, q), block, dimension in zip(data['flux_pairs'], np.split(bands, boundaries),
                                        data['dimensions'], strict=True):
        np.testing.assert_array_equal(block[:, 2], np.arange(len(block)))
        assert (block[:, :2] == [p, q]).all()
        lower, upper = block[:-1, 4], block[1:, 3]
        rank = np.flatnonzero(upper > lower) + 1
        # The supplied neutrality case is the chiral four-component TBG model.
        ref = {'bottom': 0, 'top': dimension, 'neutrality': dimension / 2}[reference]
        density = (rank - ref) / q * (-1 if reference == 'top' else 1)
        rows.append(np.column_stack((np.full(len(rank), p), np.full(len(rank), q), rank, density,
                                     lower[rank-1], upper[rank-1], upper[rank-1]-lower[rank-1])))
    return np.concatenate(rows)


def in_energy(lower, upper, window):
    if window is None:
        return np.ones(len(lower), bool)
    return (upper > window[0]) & (lower < window[1])


def order(rows):
    return np.lexsort((rows[:, 2], rows[:, 1], rows[:, 0]))


def check_tables(data, all_gaps, window, sign):
    """Match flux, filled rank, density, both edges and width; check C and link indexing."""
    expected = all_gaps[in_energy(all_gaps[:, 4], all_gaps[:, 5], window)]
    g, links = data['gap_chern'], data['gap_chern_links']
    inside = in_energy(g['lower_eV'], g['upper_eV'], window)
    assert np.all((links >= 0) & (links < len(g)))
    # A cropped Chern table can also contain the exterior endpoint of a link into the window.
    assert inside[links].any(axis=1).all()
    assert np.isin(np.flatnonzero(~inside), links).all()
    g = g[inside]
    chern_rows = np.column_stack((g['p'], g['q'], g['filled_bands'], sign*g['nu'], g['lower_eV'],
                                  g['upper_eV'], g['upper_eV']-g['lower_eV']))
    fan = data['wannier_gaps']
    indices, ci, fi = order(expected), order(chern_rows), order(fan)
    np.testing.assert_array_equal(chern_rows[ci], expected[indices])
    np.testing.assert_array_equal(fan[fi], expected[indices])
    np.testing.assert_array_equal(data['wannier_gap_chern'][fi], g['C'][ci])
    assigned = g[np.isfinite(g['C'])]
    np.testing.assert_array_equal(assigned['filled_bands']-assigned['reference_bands'],
                                  assigned['p']*assigned['C']+assigned['q']*assigned['s'])
    cherns = np.empty(len(expected))
    cherns[indices] = g['C'][ci]
    return expected, cherns


def thin_tables(data, floor):
    """Reproduce a self-consistent old export, including row indices of the surviving links."""
    damaged = dict(data)
    g = data['gap_chern']
    keep = g['upper_eV']-g['lower_eV'] > floor
    links = data['gap_chern_links']
    damaged['gap_chern'] = g[keep]
    damaged['gap_chern_links'] = (np.cumsum(keep)-1)[links[keep[links].all(axis=1)]]
    keep = data['wannier_gaps'][:, 6] > floor
    damaged['wannier_gaps'] = data['wannier_gaps'][keep]
    damaged['wannier_gap_chern'] = data['wannier_gap_chern'][keep]
    return damaged


def visible_mask(rows, labels, window, bounds, pixel_width, limit, *, open_bounds, stages=None):
    energy = in_energy(rows[:, 4], rows[:, 5], window)
    if open_bounds:
        filling = energy & (rows[:, 3] > bounds[0]) & (rows[:, 3] < bounds[1])
    else:
        filling = energy & (rows[:, 3] >= bounds[0]) & (rows[:, 3] <= bounds[1])
    chern = filling & np.isfinite(labels) & (labels != 0)
    keep = chern & (rows[:, 6] > 0) & (rows[:, 6] >= pixel_width)
    if limit == 0:
        keep[:] = False
    if stages is not None:
        stages.update(energy_overlap=int(energy.sum()), filling_window=int(filling.sum()),
                      finite_nonzero_chern=int(chern.sum()), pixel_and_color=int(keep.sum()))
    return keep


def scatter_rows(rows, labels, window, bounds, pixel_width, limit, *, open_bounds):
    keep = visible_mask(rows, labels, window, bounds, pixel_width, limit, open_bounds=open_bounds)
    selected = rows[keep]
    return selected[np.argsort(selected[:, 6], kind='stable')]


def write_rows(path, all_gaps, report_window, labels, drawn):
    reported = in_energy(all_gaps[:, 4], all_gaps[:, 5], report_window)
    chern = np.full(len(reported), np.nan)
    chern[reported] = labels
    visible = np.zeros(len(reported), bool)
    visible[reported] = drawn
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, np.column_stack((all_gaps, chern, reported, visible)), delimiter='\t',
               fmt=['%d', '%d', '%d', '%.17g', '%.17g', '%.17g', '%.17g', '%g', '%d', '%d'],
               header='p q filled_rank filling lower_eV upper_eV width_eV C in_report drawn')


def audit(config, archive, floor=None, zoom=None, filling=None, rows_path=None):
    task = config.spectrum
    if len(config.external_flavors) != 1 or task.density_reference != task.gap_chern.density_reference:
        raise ValueError('This orbital audit expects one coupled block and matching filling references')
    with np.load(archive, allow_pickle=False) as source:
        data = dict(source)
    raw = positive_gaps(data, task.density_reference)
    sign = -1 if task.density_reference == 'top' else 1
    if zoom is not None:
        task = replace(task, plot_window=zoom, selection=replace(task.selection, energy_window=zoom))
    source = thin_tables(data, floor) if floor is not None else data
    report = dict(fluxes=len(data['flux_pairs']), positive_internal=len(raw),
                  source_chern=len(source['gap_chern']), source_fan=len(source['wannier_gaps']))
    wanted = raw[in_energy(raw[:, 4], raw[:, 5], task.selection.energy_window)]
    def edge_keys(columns):
        return set(map(tuple, columns))
    wanted_keys = edge_keys(wanted[:, [0, 1, 2, 4, 5]])
    actual = source['gap_chern']
    actual = actual[in_energy(actual['lower_eV'], actual['upper_eV'], task.selection.energy_window)]
    chern_keys = edge_keys(np.column_stack([actual[k] for k in ('p', 'q', 'filled_bands', 'lower_eV', 'upper_eV')]))
    fan = source['wannier_gaps']
    fan_keys = edge_keys(fan[in_energy(fan[:, 4], fan[:, 5], task.selection.energy_window)][:, [0, 1, 2, 4, 5]])
    report.update(missing_chern=len(wanted_keys-chern_keys), extra_chern=len(chern_keys-wanted_keys),
                  missing_fan=len(wanted_keys-fan_keys), extra_fan=len(fan_keys-wanted_keys))
    clean = None
    if floor is not None:
        clean, clean_labels = check_tables(data, raw, config.spectrum.selection.energy_window, sign)
    render = plotting._render_spectrum

    def plot_rows(rows):
        if task.electron_filling_axis is not None and sign < 0:
            rows = rows.copy()
            rows[:, 3] *= -1
        return rows

    def checked_render(config, task, prepared, **kwargs):
        expected, labels = check_tables(prepared, raw, task.selection.energy_window, sign)
        if clean is not None:
            overlap = in_energy(clean[:, 4], clean[:, 5], task.selection.energy_window)
            common = in_energy(expected[:, 4], expected[:, 5], config.spectrum.selection.energy_window)
            np.testing.assert_array_equal(expected[common], clean[overlap])
            np.testing.assert_array_equal(labels[common], clean_labels[overlap])
        report.update(chern=len(prepared['gap_chern']), fan=len(expected))
        ranges = data['band_ranges']
        window = task.plot_window or (ranges[:, 3].min(), ranges[:, 4].max())
        expected = plot_rows(expected)
        axis = task.electron_filling_axis or prepared['wannier_density_bounds']
        bounds = filling if filling is not None else axis
        limit = task.gap_chern.max_abs_chern
        if limit is None:
            limit = int(np.abs(labels[np.isfinite(labels)]).max(initial=0))

        def check_artist(config, fig, stem):
            if stem == 'wannier':
                ax = fig.axes[0]
                if bounds[0] < bounds[1]:
                    np.testing.assert_array_equal(ax.get_ylim(), bounds)
                ticks = [float(y) for y in ax.get_yticks() if bounds[0] <= y <= bounds[1]]
                if task.electron_filling_axis is not None:
                    assert r'\nu_{\rm rel}' in ax.get_ylabel()
                    assert len(ax.get_yticks(minor=True)) == 0
                    if bounds[1]-bounds[0] >= 1:
                        assert all(y.is_integer() for y in ticks)
                    if 1 <= bounds[1]-bounds[0] <= 4:
                        np.testing.assert_array_equal(ticks, np.arange(np.ceil(bounds[0]), np.floor(bounds[1])+1))
                height = ax.get_position().height * fig.get_figheight() * config.plot.dpi
                pixel_width = task.gap_chern.cutoff_pixels * (window[1]-window[0]) / height
                stages = {}
                shown = visible_mask(expected, labels, window, bounds, pixel_width, limit,
                                     open_bounds=filling is not None, stages=stages)
                if rows_path is not None:
                    write_rows(rows_path, plot_rows(raw), task.selection.energy_window, labels, shown)
                actual = np.vstack([c.get_offsets() for c in ax.collections]) if ax.collections else np.empty((0, 2))
                sizes = np.concatenate([c.get_sizes() for c in ax.collections]) if ax.collections else np.empty(0)
                # The main view clips the axes after plotting. A zoom selects its open interval first.
                selected_bounds = filling if filling is not None else (-np.inf, np.inf)
                indices = np.flatnonzero(visible_mask(expected, labels, window, selected_bounds, pixel_width,
                                                      limit, open_bounds=filling is not None))
                indices = indices[np.argsort(expected[indices, 6], kind='stable')]
                selected = expected[indices]
                coords = np.column_stack((selected[:, 0]/selected[:, 1], selected[:, 3]))
                np.testing.assert_array_equal(actual, coords)
                if len(sizes):
                    from mbll.chern_spectrum import display_colors
                    np.testing.assert_allclose(sizes, 30*selected[:, 6]/expected[:, 6].max(), rtol=1e-13, atol=0)
                    rgb = np.vstack([c.get_facecolors()[:, :3] for c in ax.collections])
                    np.testing.assert_array_equal(rgb, display_colors(labels[indices], limit, task.gap_chern.fill_alpha))
                on_axis = (actual[:, 1] >= bounds[0]) & (actual[:, 1] <= bounds[1])
                assert on_axis.sum() == shown.sum()
                before = scatter_rows(plot_rows(source['wannier_gaps']), source['wannier_gap_chern'], window, bounds,
                                      pixel_width, limit, open_bounds=filling is not None)
                report.update(energy_eV=list(window), filling=list(bounds), pixel_eV=float(pixel_width),
                              ticks=ticks, ylabel=ax.get_ylabel(), scatter_points=len(actual),
                              at_axis_edges=[int((actual[:, 1] == edge).sum()) for edge in bounds],
                              source_visible=len(before), drawn=int(on_axis.sum()), stages=stages)
            fig.clear()
            return []

        with patch.object(plotting, '_save', check_artist):
            return render(config, task, prepared, **kwargs)

    with patch.object(plotting, '_render_spectrum', checked_render):
        plotting.plot_spectrum(config, task, source, filling_window=filling)
    return report


def common_spin_rows(data, case):
    """Sweep the union of spin band intervals and count completed bands of each spin."""
    from spin_spectra import flux_groups
    edges = [flux_groups(data['band_ranges_'+spin]) for spin in ('up', 'down')]
    multiplicity = np.array([case['valleys_per_spin']]*2)
    np.testing.assert_array_equal(data['channel_multiplicities'], multiplicity)
    occupied = [np.split(data['occupied_chern_'+spin], np.cumsum([len(b)+1 for b in channel])[:-1])
                for channel, spin in zip(edges, ('up', 'down'), strict=True)]
    rows, counts, assignments = [], [], []
    for k, (p, q) in enumerate(data['flux_pairs']):
        blocks = [channel[k][:, 3:] for channel in edges]
        # Below an internal common gap, every started band of either spin has ended.
        intervals = np.concatenate(blocks)
        sorted_edges = intervals[np.argsort(intervals[:, 0], kind='stable')]
        low = np.maximum.accumulate(sorted_edges[:, 1])[:-1]
        high = sorted_edges[1:, 0]
        low, high = low[low < high], high[low < high]
        n = np.column_stack([np.searchsorted(b[:, 0], low, side='right') for b in blocks])
        refs = np.array([len(b)/(2 if case['valleys_per_spin'] == 2 else 1) for b in blocks])
        np.testing.assert_array_equal(refs, data['channel_references'][k])
        c = np.column_stack([occupied[i][k][n[:, i]] for i in range(2)])
        assigned = np.isfinite(c)
        residues = np.remainder((n-refs-p*c)[assigned], q)
        np.testing.assert_array_equal(residues, np.zeros_like(residues))
        rank = n @ multiplicity
        filling = (rank - refs @ multiplicity)/q
        rows.append(np.column_stack((np.full(len(n),p), np.full(len(n),q), rank, filling, low, high, high-low)))
        counts.append(n)
        assignments.append(c)
        opposite = len(data['flux_pairs'])-1-k
        np.testing.assert_array_equal(data['flux_pairs'][opposite], [-p, q])
        np.testing.assert_array_equal(edges[0][k][:, 3:], edges[1][opposite][:, 3:])
        np.testing.assert_array_equal(occupied[0][k], -occupied[1][opposite])
    return np.concatenate(rows), np.concatenate(counts), np.concatenate(assignments)


def audit_spin(profile, archive, floor, rows_path=None):
    from spin_spectra import spin_gap_data, spin_fan
    with profile.open('rb') as stream:
        case = tomllib.load(stream)
    cfg = load_config(profile.parent/case['case_input'])
    with np.load(archive, allow_pickle=False) as source:
        data = dict(source)
    g = data['gap_chern']
    window = case['window_eV']
    if case['coupled_spin']:
        assert 'channel_C' not in g.dtype.names
        # The M-valley spin components mix in a single Hamiltonian. Its reference is the bottom.
        all_gaps = positive_gaps(dict(data, dimensions=np.zeros(len(data['flux_pairs']))), 'bottom')
    else:
        all_gaps, counts, cherns = common_spin_rows(data, case)
        inside = in_energy(all_gaps[:, 4], all_gaps[:, 5], window)
        saved = g[in_energy(g['lower_eV'], g['upper_eV'], window)]
        np.testing.assert_array_equal(saved['channel_filled_bands'], counts[inside])
        np.testing.assert_array_equal(saved['channel_C'], cherns[inside])
        np.testing.assert_array_equal(saved['C'], cherns[inside] @ data['channel_multiplicities'])
    check_tables(data, all_gaps, window, 1)
    damaged = thin_tables(data, floor) if floor is not None else data
    rebuilt = dict(damaged, **spin_gap_data(damaged, case))
    expected, labels = check_tables(rebuilt, all_gaps, window, 1)
    np.testing.assert_array_equal(labels, data['wannier_gap_chern'])
    report = dict(fluxes=len(data['flux_pairs']), positive_internal=len(all_gaps),
                  chern=len(g), fan=len(expected), legacy_nonzero=int(np.count_nonzero(np.isfinite(g['C']) & (g['C'] != 0))))
    views = [('main', window, None)]
    if 'zoom_window_eV' in case:
        views.append(('zoom', case['zoom_window_eV'], case['zoom_filling']))
    for name, energy, filling in views:
        fig = spin_fan(rebuilt, cfg, case, energy, filling)
        ax = fig.axes[0]
        threshold = case.get('cutoff_pixels', 1.)*(energy[1]-energy[0])/(ax.get_position().height*fig.get_figheight()*cfg.plot.dpi)
        # An autoscaled spin axis has no input filling restriction. Its limits are
        # a result of drawing and cannot decide which points the oracle expects.
        bounds = (-np.inf, np.inf) if filling is None else filling
        stages = {}
        shown = visible_mask(expected, labels, energy, bounds, threshold, None, open_bounds=filling is not None,
                             stages=stages)
        if rows_path is not None:
            path = rows_path if name == 'main' else rows_path.with_stem(rows_path.stem + '-zoom')
            write_rows(path, all_gaps, window, labels, shown)
        selected = scatter_rows(expected, labels, energy, bounds, threshold, None, open_bounds=filling is not None)
        coords = np.column_stack((selected[:, 0]/selected[:, 1], selected[:, 3]))
        actual = np.vstack([c.get_offsets() for c in ax.collections]) if ax.collections else np.empty((0,2))
        sort = lambda xy: xy[np.lexsort((xy[:, 1],xy[:, 0]))]
        np.testing.assert_array_equal(sort(actual), sort(coords))
        before = scatter_rows(damaged['wannier_gaps'], damaged['wannier_gap_chern'], energy, bounds, threshold, None,
                              open_bounds=filling is not None)
        report[name] = dict(energy_eV=energy, filling_window=filling, axis_filling=list(ax.get_ylim()),
                            pixel_eV=float(threshold),
                            source_visible=len(before), drawn=len(actual), stages=stages)
        fig.clear()
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--rows', type=Path, help='Write every positive internal gap with its report and scatter flags to a TSV')
    parser.add_argument('--spin', action='store_true', help='Audit a spin profile and its spin.npz')
    parser.add_argument('--simulate-floor', type=float, help='Remove gap records at or below this width (eV)')
    parser.add_argument('--energy-window', type=float, nargs=2)
    parser.add_argument('--filling-window', type=float, nargs=2)
    args = parser.parse_args()
    if args.spin:
        archive = args.archive or args.input.parent / 'out' / args.input.stem / 'spin.npz'
        report = audit_spin(args.input.resolve(), archive, args.simulate_floor, args.rows)
    else:
        config = load_config(args.input.resolve())
        archive = args.archive or args.input.parent / 'out' / args.input.stem / 'data/spectrum.npz'
        report = audit(config, archive, args.simulate_floor, args.energy_window, args.filling_window, args.rows)
    print(json.dumps(report, indent=2))
