"""Gap-table completeness on calculation, resume, and archived redraw paths."""
from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import tomlkit

from mbll import plotting
from mbll.cli import main
from mbll.config import WannierDensityPlot, load_config
from mbll.spectrum import archive_gap_data
from mbll.storage import save_npz

ROOT = Path(__file__).resolve().parents[1]


def test_electron_filling_axis_clips_after_pixel_selection(monkeypatch):
    cfg = load_config(ROOT/'cases/mote2/full.toml')
    task = replace(cfg.spectrum, ranges=False, gap_chern=None, fluxes=((0, 1), (1, 3)),
                   plot_window=(0., .01), wannier_density_plot=WannierDensityPlot(
                                                                      grid_size=(32, 32)))
    holes = np.array([0., 1.5, 3., 4., 2., 1., 2.5])
    widths = np.array([.002, .003, .004, .005, 1.e-9, .003, .003])
    gaps = np.array([[1, 3, i, n, .001, .001+w, w] for i, (n, w) in enumerate(zip(holes, widths))])
    data = dict(wannier_density_bounds=[0., 4.], wannier_gaps=gaps,
                wannier_gap_chern=np.array([1, -1, 2, -2, 1, 0, np.nan]))
    monkeypatch.setattr(plotting, '_save', lambda config, fig, stem: [fig.axes[0]])
    ordinary, ordinary_density = plotting._render_spectrum(cfg, replace(task, electron_filling_axis=None), data)
    main, density = plotting._render_spectrum(cfg, task, data)
    zoom, _ = plotting._render_spectrum(cfg, task, data, filling_window=(-3, 0))
    assert ordinary.get_ylabel().startswith('$n_h$')
    assert main.get_ylabel().startswith(r'$\nu_{\rm rel}$')
    np.testing.assert_array_equal(main.get_yticks(), [-3, -2, -1, 0])
    np.testing.assert_array_equal(main.get_yticks(minor=True), [])
    # Keep both boundaries and even the off-screen point in the main collection.
    # The subpixel gap, zero C and unassigned C never reach the collection.
    original, signed = ordinary.collections[0], main.collections[0]
    np.testing.assert_array_equal(original.get_offsets()[:, 1], [0, 1.5, 3, 4])
    np.testing.assert_array_equal(signed.get_offsets(), original.get_offsets()*[1, -1])
    np.testing.assert_array_equal(signed.get_facecolors(), original.get_facecolors())
    np.testing.assert_array_equal(signed.get_sizes(), original.get_sizes())
    np.testing.assert_array_equal(main.get_ylim(), [-3, 0])
    np.testing.assert_array_equal(zoom.collections[0].get_offsets(), [[1/3, -1.5]])
    np.testing.assert_array_equal(density.get_ylim(), [-3, 0])
    np.testing.assert_array_equal(density.images[0].get_extent()[2:], [-4, 0])
    np.testing.assert_allclose(density.images[0].get_array(), ordinary_density.images[0].get_array()[::-1])
    np.testing.assert_array_equal(data['wannier_gaps'][:, 3], holes)


@pytest.mark.parametrize(('case', 'bounds'), [('tbg', (-2, 2)), ('mote2', (-3, 0)), ('wse2', (-3, 0))])
def test_example_electron_filling_limits(case, bounds):
    assert load_config(ROOT/f'cases/{case}/full.toml').spectrum.electron_filling_axis == bounds


def test_thresholded_archive_and_export_reuse(tmp_path):
    case = ROOT/'cases/square'
    doc = tomlkit.parse((case/'quick.toml').read_text())
    doc['model_file'] = str(case/'model.dat')
    doc['comparison']['enabled'] = False
    doc['spectrum'].pop('plot_energy_window_eV', None)
    doc['spectrum']['gap_chern']['cutoff_pixels'] = 0
    for name in ('wannier', 'gap_chern'):
        doc['spectrum'][name]['gap_threshold_eV'] = .02
    source = tmp_path/'case.toml'
    source.write_text(tomlkit.dumps(doc))
    dest = tmp_path/'spectrum'
    command = ['run', str(source), '--out', str(dest)]
    main(command)
    path = dest/'data/spectrum.npz'
    with np.load(path) as z:
        complete = dict(z)
    fan = complete['wannier_gaps']
    labels = complete['wannier_gap_chern']
    candidates = np.flatnonzero((fan[:, 0] != 0) & np.isfinite(labels) & (labels != 0))
    small = candidates[np.argmin(fan[candidates, 6])]
    floor = np.nextafter(fan[small, 6], np.inf)
    missing_point = [fan[small, 0]/fan[small, 1], fan[small, 3]]
    for name in ('wannier', 'gap_chern'):
        doc['spectrum'][name]['gap_threshold_eV'] = 0.
    source.write_text(tomlkit.dumps(doc))
    main(command)
    def resumed():
        return json.loads((dest/'data/run.json').read_text())['results']['spectrum']['resume']
    assert resumed() == dict(reused_grids=5, calculated_grids=0)
    cfg = load_config(source)
    with np.load(path) as z:
        np.testing.assert_array_equal(z['wannier_gaps'], fan)
        np.testing.assert_array_equal(z['gap_chern'], complete['gap_chern'])

    g = complete['gap_chern']
    keep = g['upper_eV']-g['lower_eV'] > floor
    links = complete['gap_chern_links']
    stale = dict(gap_chern=g[keep], gap_chern_links=(keep.cumsum()-1)[links[keep[links].all(axis=1)]])
    keep = fan[:, 6] > floor
    sparse_fan = dict(wannier_gaps=fan[keep], wannier_gap_chern=complete['wannier_gap_chern'][keep])
    # Either source table can be truncated independently, or both together. Old tags survive.
    for delta in (stale, sparse_fan, dict(stale, **sparse_fan)):
        saved = dict(complete, wannier_density_bounds=[99., 100.], **delta)
        rebuilt = archive_gap_data(cfg, cfg.spectrum, saved)
        np.testing.assert_array_equal(rebuilt['wannier_density_bounds'], complete['wannier_density_bounds'])
        for name in ('gap_chern', 'gap_chern_links', 'wannier_gaps', 'wannier_gap_chern'):
            np.testing.assert_array_equal(rebuilt[name], complete[name])
    save_npz(path, **saved)
    sparse_bytes = path.read_bytes()
    artists = []
    save = plotting._save
    def collect(config, fig, stem):
        if stem == 'wannier':
            artists.extend(fig.axes[0].collections[0].get_offsets())
        return save(config, fig, stem)
    with patch.object(plotting, '_save', collect):
        main(['replot', str(source), '--archive', str(path), '--out', str(tmp_path/'redraw')])
    assert any(np.array_equal(xy, missing_point) for xy in artists)
    assert path.read_bytes() == sparse_bytes
    main(command)  # Identical input and all output paths still present.
    assert resumed() == dict(reused_grids=5, calculated_grids=0)
    with np.load(path) as z:
        np.testing.assert_array_equal(z['gap_chern'], complete['gap_chern'])
        np.testing.assert_array_equal(z['wannier_gaps'], fan)
    figure = dest/'figure/wannier.png'
    expected_png = figure.read_bytes()
    figure.write_bytes(b'previous drawing')
    main(command)
    assert resumed()['calculated_grids'] == 0
    assert figure.read_bytes() == expected_png

    # Older Wannier-only spectra can lack a range export and a labeling tag.
    old = {k: v for k, v in saved.items() if not k.startswith('gap_chern') and k != 'gap_label_method'}
    old['band_ranges'] = np.empty((0, 5))
    rebuilt = archive_gap_data(cfg, replace(cfg.spectrum, gap_chern=None, ranges=False), old)
    np.testing.assert_array_equal(rebuilt['wannier_gaps'], fan)
    # Only spectrum intervals are needed for a bottom-reference redraw.
    edges_only = tmp_path/'edges.npz'
    save_npz(edges_only, flux_pairs=complete['flux_pairs'], band_ranges=complete['band_ranges'])
    main(['replot', str(source), '--archive', str(edges_only), '--out', str(tmp_path/'edges')])
    assert (tmp_path/'edges/figure/wannier.png').is_file()
    assert not (tmp_path/'edges/figure/spectrum.png').exists()

    holes = archive_gap_data(cfg, replace(cfg.spectrum, density_reference='top'), saved)
    np.testing.assert_array_equal(holes['gap_chern'], complete['gap_chern'])
    dimensions = dict(zip(map(tuple, saved['flux_pairs']), saved['dimensions'], strict=True))
    np.testing.assert_array_equal(holes['wannier_gaps'][:, 3],
                                  [(dimensions[p, q]-r)/q for p, q, r in fan[:, :3]])


def test_direct_sum_archive_uses_complete_channel_edges(tmp_path):
    source = tmp_path/'channels.toml'
    source.write_text("""n_channels = 2
channel = [
    {kinetic={coefficient_eV_A2=1.0}, potential={}},
    {kinetic={coefficient_eV_A2=2.0}, potential={}},
]
[lattice]
a1_A=[15,0]
a2_A=[0,15]
[basis]
n_ll_min=8
c_ll=1
[spectrum]
enabled=true
fluxes=[[1,3],[1,2],[1,1]]
k_mesh=[3,3]
n_bands=5
[spectrum.ranges]
enabled=true
[spectrum.wannier]
enabled=true
[spectrum.gap_chern]
enabled=true
[plot]
enabled=false
""")
    out = tmp_path/'result'
    main(['run', str(source), '--out', str(out)])
    cfg = load_config(source)
    with np.load(out/'data/spectrum.npz') as z:
        data = dict(z)
    g = data['gap_chern']
    assert data['gap_label_method'] == 'channel_sum' and len(g) > 0
    broken = dict(data, gap_chern=g[:0], gap_chern_links=np.empty((0,2), int),
                  wannier_gaps=data['wannier_gaps'][:0], wannier_gap_chern=data['wannier_gap_chern'][:0])
    recovered = archive_gap_data(cfg, cfg.spectrum, broken)
    np.testing.assert_array_equal(recovered['gap_chern'], g)
    np.testing.assert_array_equal(recovered['gap_chern']['channel_C'].sum(axis=1), g['C'])
    # Before full pre-merge channel edges were exported, the joint band-count cutoff
    # could hide a different local state at each momentum. The checkpoints retain them.
    old = {k:v for k,v in broken.items() if not k.startswith('gap_channel_')}
    with pytest.raises(ValueError, match='original channel checkpoints'):
        archive_gap_data(cfg, cfg.spectrum, old)
    restored = archive_gap_data(replace(cfg, input_path=out/source.name), cfg.spectrum, old)
    np.testing.assert_array_equal(restored['gap_chern'], g)

    combined = {key: data[key] for key in ('flux', 'energy_eV', 'band_ranges')}
    for draw in (plotting.draw_spectrum_points, plotting.draw_spectrum_ranges):
        fig, ax = plotting._figure()
        draw(ax, cfg, cfg.spectrum, combined)
        assert len(ax.collections) == 1
        assert ax.get_legend() is None
        fig.clear()


def test_spin_intersections_and_zoom_filters(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'tools'))
    from spin_spectra import spin_gap_data, spin_fan
    cfg = load_config(ROOT/'cases/tbg/full.toml')
    pairs = np.array([[1, 3]])
    def bands(intervals):
        return np.column_stack((np.ones(3), np.full(3, 3), np.arange(3), intervals))
    archive = dict(flux_pairs=pairs, channel_multiplicities=[2, 2], channel_references=[[0, 0]],
                   band_ranges_up=bands([[0, .001], [.004, .005], [.010, .011]]),
                   band_ranges_down=bands([[0, .002], [.003, .0045], [.006, .008]]),
                   occupied_chern_up=[0, 1, -1, 0], occupied_chern_down=[0, 1, -1, 0],
                   gap_label_method='channel_sum', wannier_gap_chern=[], wannier_gaps=np.empty((0, 7)))
    case = dict(coupled_spin=False, window_eV=[.0049, .009], cutoff_pixels=.5)
    repaired = spin_gap_data(archive, case)
    g = repaired['gap_chern']
    np.testing.assert_array_equal(g['channel_filled_bands'], [[2, 2], [2, 3]])
    np.testing.assert_array_equal(g['C'], [-4, -2])
    np.testing.assert_array_equal(g['filled_bands'], [8, 10])
    np.testing.assert_array_equal(g['lower_eV'], [.005, .008])
    np.testing.assert_array_equal(g['upper_eV'], [.006, .010])
    with pytest.raises(ValueError, match='--orbital-spectrum'):
        spin_gap_data({'band_ranges_up': archive['band_ranges_up'], 'flux_pairs': pairs}, case)

    # Boundaries in filling are open. An energy edge may straddle the window.
    # Other points have zero C, an unresolved label, no intersection, or subpixel width.
    fan = np.array([[1, 3, i, n, a, b, b-a] for i, (n, a, b) in enumerate([
        (0., -.002, .001), (1., .001, .004), (-1., .001, .004),
        (.25, .001, .004), (.3, .001, .004), (.4, .011, .012), (.5, .002, .00200000001)])])
    data = dict(flux_pairs=[[0, 1], [1, 3]], wannier_gaps=fan, wannier_gap_chern=[1, 1, 1, 0, np.nan, 1, 1])
    fig = spin_fan(data, cfg, case, [0, .01], [-1, 1])
    np.testing.assert_array_equal(fig.axes[0].collections[0].get_offsets(), [[1/3, 0.]])
