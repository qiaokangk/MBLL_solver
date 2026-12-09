"""Recompute a paper flux using packaged inputs and independently archived numbers."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
import tomlkit

ROOT = Path(__file__).resolve().parents[1]


def validate(name, work):
    path = ROOT / 'cases' / name / 'paper.toml'
    doc = tomlkit.parse(path.read_text())
    fixture = json.loads((ROOT / 'tests/references' / f'{name}.json').read_text())
    p, q = fixture['p'], fixture['q']
    s = doc['spectrum']
    for key in ('flux_min', 'flux_max', 'q_max', 'include_zero', 'max_flux_step'):
        s.pop(key, None)
    s.update(fluxes=[[p, q]], flux_mode='explicit')
    # This archive combines the original point table and refined 24 x 24 extrema.
    # Multiples of 8 and 3 include both sets of momenta. The default public mesh
    # is checked separately against the same revised gap.
    if name == 'honeycomb':
        s['mesh_override'] = [dict(p=p, q=q, shape=[24, 24])]
    for key in ('zero_field_band', 'band', 'plot'):
        doc[key]['enabled'] = False
    doc['solver']['threads'] = 1
    doc['model_file'] = str(path.parent / doc['model_file'])
    compare = doc['comparison']['enabled']
    if compare:
        doc['comparison']['models'] = [str(path.parent / v) for v in doc['comparison']['models']]
    folder = work / name
    folder.mkdir(parents=True, exist_ok=True)
    local = folder / 'test.toml'
    local.write_text(tomlkit.dumps(doc))
    with (folder / 'validation.log').open('w') as log:
        subprocess.run(
            [
                sys.executable,
                '-m',
                'mbll',
                'compare' if compare else 'run',
                str(local),
                '--out',
                str(folder),
            ],
            stdout=log,
            check=True,
        )
    summary = {}
    for label, reference in fixture['spectra'].items():
        expected = np.asarray(reference['levels_eV'])
        n = len(expected)
        if label == 'mbll':
            with np.load(folder / 'data/spectrum.npz') as a:
                rows = a['band_ranges']
                start = {'bottom': 0, 'top': len(rows) - n, 'neutrality': (len(rows) - n) // 2}[
                    fixture['reference']
                ]
                edges = rows[start : start + n, 3:5]
                mask = (a['k1'] == reference['k'][0]) & (a['k2'] == reference['k'][1])
                levels = a['energy_eV'][mask][start : start + n]
        else:
            models = list((folder / 'comparison').glob('*/matched.npz'))
            if len(models) > 1:
                match = 'clover' if label.startswith('clover') else 'ten_sym'
                models = [m for m in models if match in m.parent.name]
            with np.load(models[0]) as a:
                points = a['levels']
                k = np.asarray(reference['k'])
                levels = points[np.all(points[:, 2:4] == k, axis=1), 7]
                all_tb = points[:, 7].reshape(-1, n)
                edges = np.column_stack((all_tb.min(axis=0), all_tb.max(axis=0)))
        np.testing.assert_allclose(levels, expected, atol=2e-11, rtol=0)
        summary[label + '_point_error_eV'] = float(np.max(abs(levels - expected)))
        if 'edges_eV' in reference:
            np.testing.assert_allclose(edges, reference['edges_eV'], atol=2e-10, rtol=0)
            summary[label + '_edge_error_eV'] = float(np.max(abs(edges - reference['edges_eV'])))
        if name == 'honeycomb' and label == 'mbll':
            gap = (edges[3, 0] - edges[2, 1]) / 0.0761996424
            np.testing.assert_allclose(gap, 0.0914012, atol=2e-7, rtol=0)
            summary['third_gap_Ea'] = gap
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases', nargs='*', help='Default: all nine continuum cases')
    parser.add_argument('--out', type=Path, help='Keep computations and JSON report')
    args = parser.parse_args()
    cases = args.cases or sorted(p.stem for p in (ROOT / 'tests/references').glob('*.json'))
    with tempfile.TemporaryDirectory() as temp:
        work = (args.out or Path(temp)).resolve()
        report = {}
        for name in cases:
            report[name] = validate(name, work)
            print(name, json.dumps(report[name]), flush=True)
        if args.out:
            (work / 'reference_results.json').write_text(json.dumps(report, indent=2) + '\n')
