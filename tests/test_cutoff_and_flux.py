from dataclasses import replace
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import numpy as np
import pytest
import tomlkit
from threadpoolctl import threadpool_limits
from mbll.calculation import build_solver
from mbll.cli import main
from mbll.config import BasisConfig, Selection, load_config
from mbll.energy_cutoff import EnergyWindow
from mbll.sampling import explicit_fluxes, rational_fluxes, thin_fluxes

ROOT = Path(__file__).resolve().parents[1]


def test_complete_and_legacy():
    got = rational_fluxes('-2/3', '1/2', 5)
    assert got == (
        (-2, 3),
        (-3, 5),
        (-1, 2),
        (-2, 5),
        (-1, 3),
        (-1, 4),
        (-1, 5),
        (0, 1),
        (1, 5),
        (1, 4),
        (1, 3),
        (2, 5),
        (1, 2),
    )
    assert rational_fluxes('2/6', '1/3', 8) == ((1, 3),)
    assert rational_fluxes(0, 0, 2, include_zero=False) == ()
    assert rational_fluxes('1.2', 2, 2) == ((3, 2), (2, 1))
    assert explicit_fluxes([[1, 3], [-1, 3], [0, 1]]) == ((-1, 3), (0, 1), (1, 3))
    with pytest.raises(ValueError, match='duplicates'):
        explicit_fluxes([[1, 3], [1, 3]])
    with pytest.raises(ValueError, match='reduced'):
        explicit_fluxes([[2, 6]])
    assert thin_fluxes(got, [1] * len(got), 0.26) != got
    assert all(Fraction(*x) < Fraction(*y) for x, y in zip(got, got[1:]))
    for fixture in sorted((ROOT / 'tests/references').glob('*.json')):
        ref = json.loads(fixture.read_text())
        if 'paper_fluxes' not in ref:
            continue
        cfg = load_config(ROOT / 'cases' / fixture.stem / 'paper.toml')
        pairs = np.ascontiguousarray(cfg.spectrum.fluxes, dtype='<i8')
        assert cfg.spectrum.flux_mode == 'legacy'
        expected = ref['paper_fluxes']
        assert len(pairs) == expected['count']
        assert hashlib.sha256(pairs.tobytes()).hexdigest() == expected['sha256_little_endian_int64']


def test_window_and_complete_cli(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = ROOT / 'templates/window.toml'
    main(['run', str(source), '--out', str(tmp_path)])
    with np.load(tmp_path / 'data/spectrum.npz') as a:
        assert str(a['flux_mode']) == 'complete'
        np.testing.assert_array_equal(a['flux_pairs'], [[-1, 3], [0, 1], [1, 3]])
        actual = a['n_levels_per_flux']
        assert actual[0] == actual[2] > 0 and actual[1] == 0
        assert a['dimensions'][1] > 1
        np.testing.assert_array_equal(a['flavor_levels_per_flux'][:, 0, 0], actual)
    replay = load_config(tmp_path / 'data/input.used.toml')
    assert replay.model.flavors == 1
    main(['run', str(source), '--out', str(tmp_path)])
    assert all(
        e['action'] == 'reuse'
        for e in json.loads((tmp_path / 'data/run.json').read_text())['resume_events']
    )


@pytest.mark.parametrize(
    'case,low,high,pad,tol',
    [
        ('square', None, 0.55, 14.0, 2e-7),
        ('mote2', -0.060, None, 0.70, 5e-6),
        ('snse2_aa', None, 0.022, 0.45, 3e-6),
        ('tbg', -0.035, 0.035, 0.55, 5e-5),
    ],
)
def test_interacting_subbands_and_gaps(case, low, high, pad, tol):
    cfg = load_config(ROOT / 'cases' / case / 'quick.toml')
    basis = BasisConfig(n_levels=8, energy_window=EnergyWindow(low, high, pad, 1e-8, 1e-8, 700))
    cfg = replace(cfg, basis=basis)
    with threadpool_limits(1):
        basis.prepare(cfg.model, [(-1, 3), (1, 3)], cfg.solver.max_dimension)
        for p in (-1, 1):
            count = basis.levels(p, 3)
            flavors = basis.flavor_levels(p, 3, cfg.model.flavors)
            report = basis.probe_results[f'{p}/3']
            assert report['kinetic_states'] != count and report['tail_weight'] <= 1e-8
            if case == 'tbg':
                assert tuple(n - count for n in flavors) == (
                    (0, 1, 0, 1) if p > 0 else (1, 0, 1, 0)
                )
            grids = []
            for truncation in (count, count + 24):
                solver = build_solver(cfg, p, 3, Selection(), n_levels=truncation)
                levels = []
                for k in ((0.0, 0.0), (0.2, -0.1)):
                    e = np.linalg.eigvalsh(solver.hamiltonian(k))
                    levels.append(
                        e[
                            (e >= (low if low is not None else -np.inf))
                            & (e <= (high if high is not None else np.inf))
                        ]
                    )
                grids.append(np.stack(levels))
            small, large = grids
            np.testing.assert_allclose(small, large, atol=tol, rtol=0)

            def gaps(e):
                return e.min(axis=0)[1:] - e.max(axis=0)[:-1]

            assert np.any(gaps(large) > tol)
            gap_error = max(abs(gaps(small) - gaps(large)))
            assert gap_error < 2 * tol
            print(
                f'{case} {p}/3 N={count}, levels {np.max(abs(small-large)):.3e}, gaps {gap_error:.3e} eV'
            )


def test_one_sided_unbounded_dirac():
    cfg = load_config(ROOT / 'cases/tbg/quick.toml')
    basis = BasisConfig(n_levels=8, energy_window=EnergyWindow(None, 0.05, 0.0, 1e-8, 1e-8, 80))
    with pytest.raises(ValueError, match='kinetic tail'):
        basis.prepare(cfg.model, [(1, 3)])


def test_narrow_window_at_high_oscillator_index():
    model = load_config(ROOT / 'cases/square/quick.toml').model
    # T = 3.80998212 (πx² + πy²). At φ = 1/3 the magnetic length squared is 300/(2π) Å².
    n = 37
    energy = 3.80998212 * (2 * n + 1) * 2 * np.pi / 300
    basis = BasisConfig(
        n_levels=2,
        energy_window=EnergyWindow(energy - 0.0001, energy + 0.0001, 0.0, 1e-8, 1e-8, 250),
    )
    basis.prepare(model, [(1, 3)])
    assert basis.probe_results['1/3']['kinetic_states'] == 1
    assert basis.levels(1, 3) >= n + 1


def test_nested_model_and_comparison_paths_survive_snapshot(tmp_path, monkeypatch):
    case = tmp_path / 'new_case'
    models = case / 'models'
    models.mkdir(parents=True)
    square = ROOT / 'cases/square'
    doc = tomlkit.parse((square / 'quick.toml').read_text())
    doc['model_file'] = 'models/scalar.dat'
    (models / 'scalar.dat').write_bytes((square / 'model.dat').read_bytes())
    wannier = models / 'wannier'
    wannier.mkdir()
    for name in ('model.toml', 'wannier_tb.dat'):
        (wannier / name).write_bytes((square / 'wannier' / name).read_bytes())
    doc['comparison']['models'] = ['models/wannier/model.toml']
    doc['plot']['enabled'] = False
    path = case / 'case.toml'
    path.write_text(tomlkit.dumps(doc))
    monkeypatch.chdir(tmp_path)
    first = tmp_path / 'first'
    main(['compare', str(path), '--out', str(first)])
    snapshot = first / 'data/input.used.toml'
    saved = load_config(snapshot)
    assert saved.comparison.models == ((wannier / 'model.toml').resolve(),)
    (models / 'scalar.dat').unlink()
    second = tmp_path / 'replay'
    main(['compare', str(snapshot), '--out', str(second)])
    filename = 'comparison/square_wannier/matched.npz'
    with np.load(first / filename) as a, np.load(second / filename) as b:
        np.testing.assert_array_equal(a['levels'], b['levels'])
