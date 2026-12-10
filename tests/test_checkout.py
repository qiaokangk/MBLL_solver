"""Exercise the checkout's Python entry point and exported files."""

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from mbll.cli import main


def test_command_uses_its_own_checkout(tmp_path):
    root = Path(__file__).resolve().parents[1]
    # A different mbll on the caller's import path must not supply this calculation.
    (tmp_path / 'mbll.py').write_text('raise ImportError("wrong checkout")\n')
    output = tmp_path / 'results'
    subprocess.run(
        [sys.executable, str(root/'solver.py'), 'run', str(root/'cases/square/quick.toml'), '--out', str(output)],
        cwd=tmp_path,
        env={**os.environ, 'PYTHONPATH': str(tmp_path)},
        check=True,
    )
    with np.load(output/'data/spectrum.npz') as result:
        assert len(result['band_ranges']) and np.isfinite(result['energy_eV']).all()


def test_hofstadter_band_filenames_on_fresh_and_resumed_runs(tmp_path):
    source = tmp_path / 'two_channels.toml'
    source.write_text("""external_flavors = 2
external_flavor = [
    {kinetic = {coefficient_eV_A2 = 1.0}, potential = {}},
    {kinetic = {coefficient_eV_A2 = 2.0}, potential = {}},
]
[lattice]
a1_A = [10, 0]
a2_A = [0, 10]
[basis]
n_levels = 6
flux_scale = 1
[spectrum]
enabled = true
fluxes = [[0, 1], [1, 1]]
k_mesh = [2, 2]
n_bands = 4
[spectrum.ranges]
enabled = true
[plot]
enabled = true
""")
    out = tmp_path / 'result'
    command = ['run', str(source), '--out', str(out)]
    main(command)
    with np.load(out / 'data/spectrum.npz') as data:
        for filename, column in [('hofstadter_bands', 'band_ranges'),
                                 ('hofstadter_bands_by_flavor', 'external_band_ranges')]:
            np.testing.assert_array_equal(np.loadtxt(out / 'data' / (filename + '.dat')), data[column])
    for ext in ['png', 'pdf']:
        assert (out / 'figure' / f'spectrum.{ext}').stat().st_size > 0
        assert (out / 'figure' / f'hofstadter_bands.{ext}').stat().st_size > 0

    # Recreate the previous release's file layout and list of managed outputs.
    legacy = {
        'data/hofstadter_bands.dat': 'data/spectrum_ranges.dat',
        'data/hofstadter_bands_by_flavor.dat': 'data/spectrum_external_ranges.dat',
        'figure/hofstadter_bands.png': 'figure/spectrum_ranges.png',
        'figure/hofstadter_bands.pdf': 'figure/spectrum_ranges.pdf',
    }
    state_file = out / 'data/resume.json'
    state = json.loads(state_file.read_text())
    view = state['tasks']['spectrum']
    for current, old in legacy.items():
        (out / current).rename(out / old)
    view['outputs'] = [legacy.get(path, path) for path in view['outputs']]
    state_file.write_text(json.dumps(state))

    main(command)
    manifest = json.loads((out / 'data/run.json').read_text())
    assert manifest['resume']['calculated_grids'] == 0
    assert set(legacy).issubset(manifest['outputs'])
    assert set(legacy.values()).isdisjoint(manifest['outputs'])
    assert all((out / current).is_file() and not (out / old).exists() for current, old in legacy.items())
