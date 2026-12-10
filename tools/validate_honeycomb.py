"""Check momentum sampling of the honeycomb scalar potential."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import tomlkit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from mbll.config import load_config

INPUT = ROOT / 'cases/honeycomb/paper.toml'
EA = 0.0761996424


def run_mesh(folder, fluxes, overrides=None):
    cfg = tomlkit.parse(INPUT.read_text())
    cfg['model_file'] = str(INPUT.with_name('model.dat'))
    for key in ('band', 'zero_field_band', 'comparison', 'plot'):
        cfg[key]['enabled'] = False
    cfg['solver']['threads'] = 1
    s = cfg['spectrum']
    for key in ('flux_min', 'flux_max', 'q_max', 'include_zero', 'max_flux_step'):
        s.pop(key, None)
    s.update(flux_mode='explicit', fluxes=[list(pair) for pair in fluxes])
    configured = s.pop('mesh_override', [])
    if overrides is None:
        overrides = {(v['p'], v['q']): list(v['shape']) for v in configured}
    selected = [dict(p=p, q=q, shape=overrides[p, q]) for p, q in fluxes if (p, q) in overrides]
    if selected:
        s['mesh_override'] = selected
    s['wannier']['enabled'] = False
    s['gap_chern']['enabled'] = False

    folder.mkdir(parents=True, exist_ok=True)
    source = folder / 'honeycomb.toml'
    source.write_text(tomlkit.dumps(cfg))
    with (folder / 'validation.log').open('w') as log:
        subprocess.run(
            [sys.executable, str(ROOT / 'solver.py'), 'run', str(source), '--out', str(folder)],
            stdout=log, check=True,
        )
    return folder / 'data/spectrum.npz'


def validate(root):
    fixture = json.loads((ROOT / 'tests/references/honeycomb.json').read_text())
    edges = np.asarray(fixture['spectra']['mbll']['edges_eV'])
    target = (edges[3, 0] - edges[2, 1]) / EA
    results = []
    for mesh in (9, 18, 24, 36):
        overrides = None if mesh == 18 else {(1, 3): [mesh, mesh]}
        if mesh == 9:
            overrides = {}  # Use the reference grid scaled by q.
        path = run_mesh(root / f'mesh_{mesh}', [(1, 3)], overrides)
        with np.load(path) as data:
            np.testing.assert_array_equal(data['k_mesh_shapes'][0], [mesh, mesh])
            near = np.column_stack((data['k1'], data['k2']))
            k_corner = np.array([-1 / 3, 1 / 3])
            for corner in (k_corner, -k_corner):
                assert np.min(np.linalg.norm(near - corner, axis=1)) < 1e-14
            br = data['band_ranges'][:, 3:5]
            value = float((br[3, 0] - br[2, 1]) / EA)
            result = dict(reference_mesh=27, actual_mesh=[mesh, mesh], gap_Ea=value,
                          gap_error_Ea=abs(value - target),
                          max_edge_error_eV=float(np.max(abs(br - edges))))
            results.append(result)
            print(result, flush=True)
            if mesh != 9:
                for corner in ((1 / 6, -1 / 6), (-1 / 6, 1 / 6)):
                    assert np.min(np.linalg.norm(near - corner, axis=1)) < 1e-14
                np.testing.assert_allclose(value, target, atol=2e-7, rtol=0)
    (root / 'honeycomb.json').write_text(json.dumps(results, indent=2) + '\n')


def validate_low_q(root):
    fluxes = [pair for pair in load_config(INPUT).spectrum.fluxes if pair[1] <= 8]
    selected = run_mesh(root / 'low_q_profile', fluxes)
    uniform = run_mesh(root / 'low_q_24', fluxes, dict.fromkeys(fluxes, [24, 24]))
    with np.load(selected) as actual, np.load(uniform) as dense:
        np.testing.assert_array_equal(actual['flux_pairs'], fluxes)
        np.testing.assert_array_equal(dense['flux_pairs'], fluxes)
        a, b = actual['band_ranges'], dense['band_ranges']
        np.testing.assert_array_equal(a[:, :3], b[:, :3])
        errors = np.abs(a[:, 3:] - b[:, 3:])
        report = []
        for pair, shape in zip(fluxes, actual['k_mesh_shapes'], strict=True):
            rows = np.all(a[:, :2] == pair, axis=1)
            report.append(dict(p=pair[0], q=pair[1], actual_mesh=shape.tolist(),
                               max_edge_difference_eV=float(errors[rows].max())))
        (root / 'low_q.json').write_text(json.dumps(report, indent=2) + '\n')
        print(f'{len(fluxes)} fluxes, maximum edge difference vs 24 × 24: {errors.max():.5g} eV')
        np.testing.assert_allclose(a[:, 3:], b[:, 3:], atol=1e-8, rtol=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('out/honeycomb_meshes'))
    parser.add_argument('--low-q', action='store_true',
                        help='Also check all configured fluxes with q ≤ 8 on a 24 × 24 mesh.')
    args = parser.parse_args()
    validate(args.out.resolve())
    if args.low_q:
        validate_low_q(args.out.resolve())
