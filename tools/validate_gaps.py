"""Recompute the square half-flux gap, TBG flat–remote gap and signed MoTe2 gap."""

import argparse
from pathlib import Path
import subprocess
import sys
import numpy as np
import tomlkit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from mbll.storage import save_json


def run(case, pair, output):
    source = ROOT / 'cases' / case / 'paper.toml'
    d = tomlkit.parse(source.read_text())
    d['model_file'] = str(source.with_name('model.dat'))
    t = d['comparison']
    t['models'] = [str(source.parent / p) for p in t['models']]
    for key in ('band', 'zero_field_band', 'plot'):
        d[key]['enabled'] = False
    d['solver']['threads'] = 1
    spec = d['spectrum']
    for key in ('flux_min', 'flux_max', 'q_max', 'max_flux_step', 'include_zero'):
        spec.pop(key, None)
    spec.update(flux_mode='explicit', fluxes=[list(pair)])
    folder = output / case
    folder.mkdir(parents=True, exist_ok=True)
    local = folder / 'gap.toml'
    local.write_text(tomlkit.dumps(d))
    with (folder / 'run.log').open('w') as log:
        subprocess.run(
            [sys.executable, str(ROOT / 'solver.py'), 'compare', str(local), '--out', str(folder)],
            stdout=log,
            check=True,
        )
    with np.load(folder / 'data/spectrum.npz') as z:
        edges = {'mbll': z['band_ranges'][:, 3:5]}
    for model in (folder / 'comparison').glob('*/matched.npz'):
        with np.load(model) as z:
            edges[model.parent.name] = z['tb_ranges'][:, 3:5]
    return edges


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('out/magnetic_gaps'))
    dest = p.parse_args().out.resolve()
    report = {}
    # Original paper band_ranges, in eV. Half-flux TBG compares the upper gap
    # to the first remote state. The clover basis contains only the flat pair.
    specs = [
        ('square', (1, 2), {'mbll': 0.06718081481422628, 'tb': 3.635980405647388e-15}),
        ('tbg', (1, 2), {'mbll': 0.02445976124324664, 'tb': 0.009365810164430147}),
        ('mote2', (-1, 5), {'mbll': 0.00015811558298845646}),
    ]
    for case, pair, refs in specs:
        report[case] = {}
        for model, edges in run(case, pair, dest).items():
            name = 'mbll' if model == 'mbll' else 'tb'
            if name not in refs or 'clover' in model:
                continue
            index = (
                1 if case == 'square' else len(edges) // 2 + 2 if case == 'tbg' else len(edges) - 5
            )
            gap = float(edges[index, 0] - edges[index - 1, 1])
            np.testing.assert_allclose(gap, refs[name], rtol=0, atol=2e-10)
            report[case][model] = gap
            print(case, pair, model, gap, 'eV', flush=True)
    save_json(dest / 'results.json', report)
