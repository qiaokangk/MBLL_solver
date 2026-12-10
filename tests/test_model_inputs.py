"""Model inputs for coupled components, independent channels and LL cutoffs."""
from pathlib import Path

import numpy as np
import pytest
import tomlkit

from mbll.config import load_config
from mbll.weak_field import run_weak


def test_channel_order_and_ll_counts(tmp_path):
    channels = [dict(label=label, kinetic=dict(coefficient_eV_A2=a), potential={})
                for label, a in [('up', 1.0), ('down', 2.0)]]
    band = dict(enabled=True, p=-1, q=3, k_path='G 0 0\nX 0.5 0', n_bands=2)
    lattice = dict(a1_A=[10, 0], a2_A=[0, 10])
    document = tomlkit.dumps({
        'n_components': 2, 'n_channels': 2, 'channel': channels,
        'lattice': lattice, 'basis': {'n_ll_min': 5, 'c_ll': 3.5},
        'band': {**band, 'convergence': {'enabled': True, 'n_ll': [14, 18]}},
    })

    source = tmp_path / 'case.toml'
    cfg = load_config(source, input_text=document)
    assert [(b.label, b.model.n_components) for b in cfg.channels] == [('up', 2), ('down', 2)]
    assert cfg.basis.n_ll(1, 1) == 5
    assert cfg.basis.n_ll(-1, 3) == 11
    assert cfg.band.convergence_n_ll == (14, 18)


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
    blocks = load_config(source, input_text=tomlkit.dumps(options)).channels
    assert [b.label for b in blocks] == ['K', 'Kp']
    for block, diagonal in zip(blocks, [[2, 0], [0, 3]], strict=True):
        np.testing.assert_array_equal(block.model.kinetic.terms[0].coefficient, np.diag(diagonal))
    with pytest.raises(ValueError, match='n_channels disagrees'):
        load_config(source, input_text=tomlkit.dumps({**options, 'n_channels': 1}))


def test_weak_reference_uses_its_own_ll_cutoff(tmp_path):
    case = Path(__file__).resolve().parents[1] / 'cases/square/quick.toml'
    settings = dict(case_input=str(case), cutoff=2.5, k_mesh=[3, 3], grid_size=[4, 4],
                    energy_fluxes=[[1, 3], [1, 1]], reference_k_mesh=[2, 2], plot=False,
                    reference_n_ll_min=5, reference_c_ll=3.5)
    source = tmp_path / 'weak.toml'
    source.write_text(tomlkit.dumps(settings))
    run_weak(source, tmp_path / 'out')
    with np.load(tmp_path / 'out/finite_field.npz') as data:
        np.testing.assert_array_equal(data['component_n_ll'], [[11], [5]])
