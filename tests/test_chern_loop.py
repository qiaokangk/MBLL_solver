from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest
import tomlkit

from mbll.chern_loop import _calculate, _transport
from mbll.cli import main
from mbll.config import LoopPoint, load_config
from mbll.continuum import ContinuumModel, FourierPotential, PolynomialKinetic
from mbll.model import BlochLL


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('p', [2, -2])
def test_physical_links_against_magnetic_cell_integral(p):
    model = ContinuumModel('oblique', [8, 1], [2, 9], PolynomialKinetic.quadratic(1., flavors=2),
                           FourierPotential(flavors=2))
    solver = BlochLL(model, 3, p=p, q=5, flavor_levels=(3, 2))
    mesh = (7, 11)
    apply = _transport(solver, mesh)
    rng = np.random.default_rng(17)
    a, b = rng.normal(size=(2, solver.dimension)) + 1j*rng.normal(size=(2, solver.dimension))
    a, b = a/np.linalg.norm(a), b/np.linalg.norm(b)
    u = np.arange(48)/48
    x, y = solver.q*u[:, None], u[None, :]
    k = np.array([.31, -.17])
    left = solver.wavefunction(a, k, x, y)
    for axis in (0, 1):
        step = np.eye(2)[axis]/mesh[axis]
        phase = np.exp(-2j*np.pi*(step[0]*x/solver.q + step[1]*y))
        for wrap in (False, True):
            target = k + step - (np.eye(2)[axis] if wrap else 0)
            right = solver.wavefunction(b, target, x, y)
            integral = np.mean(np.sum(left.conj()*right, axis=-1)*phase)*solver.q*solver.geometry.area
            np.testing.assert_allclose(np.vdot(a, apply(b[:, None], axis, k, wrap)[:, 0]),
                                       integral, atol=2e-12, rtol=0)


def test_free_ll_branches_and_per_flux_resume(tmp_path):
    # Each complete LL has |p| folded partners and C=sign(p).
    points = [dict(p=p, q=q, nk1=12, nk2=16) for p, q in ((1, 4), (2, 3), (-2, 3))]
    doc = dict(lattice=dict(a1_A=[10, 0], a2_A=[0, 10]), basis=dict(n_levels=8, flux_scale=0),
               plot=dict(enabled=False), spectrum=dict(enabled=True, n_bands=7, k_mesh=[3, 3],
               fluxes=[[pt['p'], pt['q']] for pt in points], gap_chern=dict(enabled=True),
               chern_loop=dict(enabled=True, points=points)))
    source = tmp_path/'model.toml'
    source.write_text(tomlkit.dumps(doc))
    out = tmp_path/'out'
    command = ['run', str(source), '--out', str(out)]
    main(command)
    with np.load(out/'data/chern_loop.npz') as z, np.load(out/'data/spectrum.npz') as scan:
        rows = z['gaps']
        for p, q in z['flux_pairs']:
            g = rows[(rows['p'] == p) & (rows['q'] == q)]
            other = scan['gap_chern']
            other = other[(other['p'] == p) & (other['q'] == q)]
            expected_ranks = np.arange(abs(p), 7, abs(p))
            np.testing.assert_array_equal(g['filled_bands'], expected_ranks)
            np.testing.assert_array_equal(g['C_loop'], expected_ranks/p)
            np.testing.assert_allclose(g['C_occ_raw'], expected_ranks/p, atol=1e-12)
            np.testing.assert_array_equal(g['C_diophantine'], other['C'])
        assert np.any(rows['C_loop'] != rows['C_natural'])
    doc['spectrum']['chern_loop']['points'][0]['nk1'] = 24
    source.write_text(tomlkit.dumps(doc))
    main(command)
    events = json.loads((out/'data/run.json').read_text())['resume_events']
    assert all(e['action'] == 'reuse' for e in events if e['task'] == 'spectrum')
    assert [e['action'] for e in events if e['task'] == 'chern_loop'] == ['calculate', 'reuse', 'reuse']


def test_common_gaps_signed_top_and_off_scan_flux(tmp_path):
    source = tmp_path/'channels.toml'
    source.write_text("""external_flavors=2
external_flavor=[
  {kinetic={coefficient_eV_A2=1.0},potential={}},
  {kinetic={coefficient_eV_A2=2.2},potential={}},
]
[lattice]
a1_A=[10,0]
a2_A=[2,9]
[basis]
n_levels=4
flux_scale=0
[plot]
enabled=false
[spectrum]
enabled=true
fluxes=[[2,5]]
n_bands=7
[spectrum.wannier]
enabled=true
density_reference="top"
[spectrum.chern_loop]
enabled=true
points=[{p=2,q=5,nk1=9,nk2=13},{p=-2,q=5,nk1=11,nk2=15}]
""")
    out = tmp_path/'run'
    main(['run', str(source), '--out', str(out)])
    with np.load(out/'data/chern_loop.npz') as z:
        np.testing.assert_array_equal(z['selected_bands'], [7, 7])
        np.testing.assert_array_equal(z['channel_dimensions'], [[8, 8], [8, 8]])
        for p in [2, -2]:
            mask = z['gaps']['p'] == p
            g = z['gaps'][mask]
            np.testing.assert_array_equal(g['filled_bands'], [2, 4, 6])
            np.testing.assert_array_equal(g['C_occ'], g['filled_bands']/p)
            np.testing.assert_array_equal(g['C_loop'], (g['filled_bands']-16)/p)
            np.testing.assert_array_equal(z['channel_C_occ'][mask], z['channel_filled_bands'][mask]/p)
            if p < 0:
                assert np.isnan(g['C_diophantine']).all()
            else:
                assert np.isfinite(g['C_diophantine']).all()


def test_zero_field_sewing_and_unresolved_links(tmp_path):
    profile = ROOT/'cases/square/quick.toml'
    cfg = load_config(profile)
    pt = LoopPoint(0, 1, 9, 11)
    task = replace(cfg.spectrum, selection=replace(cfg.spectrum.selection, n_bands=3, bands_per_cell=None,
                                                    energy_window=(9., 10.)))
    g = _calculate(replace(cfg, spectrum=task), pt, 'bottom')['gaps']
    assert len(g) and np.all(g['upper_eV'] < 9.)
    np.testing.assert_array_equal(g['C_loop'], 0)
    assert np.min(g['min_link_singular_value']) > .1
    # With only G=0, both plane-wave seams lose the entire Bloch frame.
    src = tmp_path/'zero.toml'
    src.write_text("""flavors=2
[lattice]
a1_A=[10,0]
a2_A=[0,10]
[kinetic]
type="polynomial"
terms=[{powers=[0,0],real=[[0,0],[0,1]]}]
[spectrum]
enabled=true
fluxes=[[1,3]]
zero_field_cutoff=0.2
[spectrum.chern_loop]
enabled=true
points=[{p=0,q=1,nk1=3,nk2=4}]
""")
    zero = load_config(src)
    g = _calculate(zero, zero.spectrum.chern_loop[0], 'bottom')['gaps']
    assert len(g) == 1 and g['min_link_singular_value'][0] == 0
    assert np.isnan(g['C_occ_raw'][0]) and np.isnan(g['C_loop'][0])


@pytest.mark.parametrize('points', ['[]', '[{p=2,q=4,nk1=5,nk2=5}]', '[{p=1,q=3,nk1=1,nk2=5}]',
                                    '[{p=1,q=3,nk1=4,nk2=4},{p=1,q=3,nk1=6,nk2=6}]'])
def test_loop_input_validation(tmp_path, points):
    source = tmp_path/'case.toml'
    source.write_text('[lattice]\na1_A=[10,0]\na2_A=[0,10]\n[spectrum]\nenabled=true\n'
                      'fluxes=[[1,3]]\n[spectrum.chern_loop]\nenabled=true\npoints='+points)
    with pytest.raises(ValueError):
        load_config(source)
