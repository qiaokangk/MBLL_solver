"""Compatibility of published TOML inputs and their calculation settings."""
from pathlib import Path

import numpy as np
import pytest
import tomlkit

from mbll.config import load_config
from mbll.resume import parameter_changes
from mbll.weak_field import run_weak
from mbll.workflow import plan


def test_legacy_names_preserve_channel_order_and_ll_counts(tmp_path):
    channels = [dict(label=label, kinetic=dict(coefficient_eV_A2=a), potential={})
                for label, a in [('up', 1.0), ('down', 2.0)]]
    band = dict(enabled=True, p=-1, q=3, k_path='G 0 0\nX 0.5 0', n_bands=2)
    lattice = dict(a1_A=[10, 0], a2_A=[0, 10])
    previous = tomlkit.dumps({
        'flavors': 2, 'external_flavors': 2, 'external_flavor': channels,
        'lattice': lattice, 'basis': {'n_levels': 5, 'flux_scale': 3.5},
        'band': {**band, 'convergence': {'enabled': True, 'n_levels': [14, 18]}},
    })
    current = tomlkit.dumps({
        'n_components': 2, 'n_channels': 2, 'channel': channels,
        'lattice': lattice, 'basis': {'n_ll_min': 5, 'c_ll': 3.5},
        'band': {**band, 'convergence': {'enabled': True, 'n_ll': [14, 18]}},
    })

    source = tmp_path / 'case.toml'
    old = load_config(source, input_text=previous)
    new = load_config(source, input_text=current)
    assert plan(old) == plan(new)
    assert [(b.label, b.model.flavors) for b in new.external_flavors] == [('up', 2), ('down', 2)]
    assert new.basis.levels(1, 1) == 5
    assert new.basis.levels(-1, 3) == 11
    assert new.band.convergence_levels == (14, 18)
    assert parameter_changes(previous, current) == []
    changes = parameter_changes(previous, current.replace('c_ll = 3.5', 'c_ll = 4'))
    assert [c['parameter'] for c in changes] == ['basis.c_ll']

    with pytest.raises(ValueError, match='both n_levels and n_ll_min'):
        load_config(source, input_text=current.replace('n_ll_min = 5', 'n_ll_min = 5\nn_levels = 6'))
    with pytest.raises(ValueError, match='Unknown keys in.*basis'):
        load_config(source, input_text=current.replace('n_ll_min = 5', 'n_ll = 5'))


def test_external_model_infers_channels_and_reads_component_indices(tmp_path):
    (tmp_path / 'model.dat').write_text("""2
cartesian weyl 0 1 0
0 0 1 1 2 0
cartesian weyl 0 1 0
0 0 2 2 3 0
""")
    options = dict(n_components=2, model_file='model.dat', channel=[dict(label='K'), dict(label='Kp')],
                   lattice=dict(a1_A=[10, 0], a2_A=[0, 10]), lattice_plot=dict(enabled=True))
    source = tmp_path / 'case.toml'
    blocks = load_config(source, input_text=tomlkit.dumps(options)).external_flavors
    assert [b.label for b in blocks] == ['K', 'Kp']
    for block, diagonal in zip(blocks, [[2, 0], [0, 3]], strict=True):
        np.testing.assert_array_equal(block.model.kinetic.terms[0].coefficient, np.diag(diagonal))
    with pytest.raises(ValueError, match='n_channels disagrees'):
        load_config(source, input_text=tomlkit.dumps({**options, 'n_channels': 1}))


def test_weak_reference_accepts_both_ll_spellings(tmp_path):
    case = Path(__file__).resolve().parents[1] / 'cases/square/quick.toml'
    settings = dict(case_input=str(case), cutoff=2.5, k_mesh=[3, 3], grid_size=[4, 4],
                    energy_fluxes=[[1, 3], [1, 1]], reference_k_mesh=[2, 2], plot=False)
    source = tmp_path / 'weak.toml'
    old = dict(reference_n_levels=5, reference_flux_scale=3.5)
    new = dict(reference_n_ll_min=5, reference_c_ll=3.5)
    energies = []
    for name, overrides in [('old', old), ('new', new)]:
        source.write_text(tomlkit.dumps({**settings, **overrides}))
        run_weak(source, tmp_path / name)
        with np.load(tmp_path / name / 'finite_field.npz') as data:
            np.testing.assert_array_equal(data['flavor_levels'], [[11], [5]])
            energies.append(data['energy_eV'])
    np.testing.assert_array_equal(energies[0], energies[1])

    source.write_text(tomlkit.dumps({**settings, **new, 'reference_flux_scale': 0}))
    with pytest.raises(ValueError, match='both reference_flux_scale and reference_c_ll'):
        run_weak(source, tmp_path / 'invalid')
