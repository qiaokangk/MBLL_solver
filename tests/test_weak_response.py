"""Independent energy-fit coefficients from the data behind Appendix C.5."""

from pathlib import Path
import tomllib

import numpy as np
import pytest
from mbll.weak_field import ResponseFit, magnetic_response

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ('case', 'group', 'archive'),
    [
        ('square', '', 'square'),
        ('triangular', '', 'triangular'),
        ('snse2_aa', '', 'snse2_aa'),
        ('snse2_ab', '', 'snse2_ab'),
        ('mote2', 'v1_', 'mote2_v1'),
        ('mote2', 'v12_', 'mote2_v12'),
        ('wse2', 'v1_', 'twse2_v1'),
        ('wse2', 'v12_', 'twse2_v12'),
    ],
)
def test_paper_response_fit(case, group, archive):
    profile = ROOT / 'cases' / case / f'weak_{group}paper.toml'
    cfg = tomllib.loads(profile.read_text())
    with np.load(ROOT / 'tests/references/weak_energy_fits.npz') as a:
        phi, energy, expected = (a[archive + key] for key in ('_phi', '_u_eV', '_c_eV'))
    # These archived series already select the insulating branch.
    fit, curvature, secant = magnetic_response(
        phi,
        energy,
        np.isfinite(energy),
        cfg['electron_sign'],
        cfg['even_energy'],
        ResponseFit.read(cfg['response']),
    )
    np.testing.assert_allclose(fit[:3], expected, atol=2e-12, rtol=1e-9)
    assert np.isfinite(curvature).any()
    j = np.argmin(abs(phi - 0.1))
    opposite = np.flatnonzero(np.isclose(phi, -phi[j]))
    other = energy[opposite[0]] if len(opposite) else energy[j]
    reference = -cfg['electron_sign'] * (other + energy[j] - 2 * expected[0]) / phi[j] ** 2
    np.testing.assert_allclose(secant[j], reference, atol=2e-10, rtol=1e-9)
