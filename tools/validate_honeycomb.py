"""Check K-point sampling and the revised third honeycomb gap at phi=1/3."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tomlkit
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EA = 0.0761996424


def validate(root):
    path = ROOT / 'cases/honeycomb/paper.toml'
    fixture = json.loads((ROOT / 'tests/references/honeycomb.json').read_text())
    edges = np.asarray(fixture['spectra']['mbll']['edges_eV'])
    target = (edges[3, 0] - edges[2, 1]) / EA
    results = []
    for mesh in (9, 18, 24, 36):
        cfg = tomlkit.parse(path.read_text())
        cfg['model_file'] = str(path.with_name('model.dat'))
        for key in ('band', 'zero_field_band', 'comparison', 'plot'):
            cfg[key]['enabled'] = False
        cfg['solver']['threads'] = 1
        s = cfg['spectrum']
        for key in ('flux_min', 'flux_max', 'q_max', 'include_zero', 'max_flux_step'):
            s.pop(key, None)
        s.update(flux_mode='explicit', fluxes=[[1, 3]])
        if mesh == 9:
            s.pop('mesh_override')
        elif mesh != 18:
            s['mesh_override'][0]['shape'] = [mesh, mesh]
        folder = root / f'mesh_{mesh}'
        folder.mkdir(parents=True, exist_ok=True)
        source = folder / 'honeycomb.toml'
        source.write_text(tomlkit.dumps(cfg))
        with (folder / 'validation.log').open('w') as log:
            subprocess.run(
                [sys.executable, '-m', 'mbll', 'run', str(source), '--out', str(folder)],
                stdout=log,
                check=True,
            )
        with np.load(folder / 'data/spectrum.npz') as a:
            near = np.column_stack((a['k1'], a['k2']))
            k_corner = np.array([-1 / 3, 1 / 3])  # (2/3,1/3) modulo magnetic translations
            assert np.min(np.linalg.norm(near - k_corner, axis=1)) < 1e-14
            assert np.min(np.linalg.norm(near + k_corner, axis=1)) < 1e-14
            br = a['band_ranges'][:, 3:5]
            value = float((br[3, 0] - br[2, 1]) / EA)
            result = dict(
                reference_mesh=27,
                actual_mesh=a['k_mesh_shapes'][0].tolist(),
                gap_Ea=value,
                gap_error_Ea=abs(value - target),
                max_edge_error_eV=float(np.max(abs(br - edges))),
            )
            results.append(result)
            print(result, flush=True)
            if mesh != 9:
                for corner in ((1 / 6, -1 / 6), (-1 / 6, 1 / 6)):
                    assert np.min(np.linalg.norm(near - corner, axis=1)) < 1e-14
                np.testing.assert_allclose(value, target, atol=2e-7, rtol=0)
    (root / 'honeycomb.json').write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('out/honeycomb_meshes'))
    validate(parser.parse_args().out.resolve())
