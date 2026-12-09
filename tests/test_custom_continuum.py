"""Analytic spectrum of a user-supplied two-component continuum Hamiltonian."""
from itertools import product

import numpy as np

from mbll.cli import main


def test_coupled_free_particles_on_an_oblique_lattice(tmp_path, monkeypatch):
    case = tmp_path / 'coupled_particles'
    case.mkdir()
    # H = 0.07 I + A (Kx² + Ky²). The Hermitian matrix A has eigenvalues 1 and 3.
    (case / 'kinetic.dat').write_text("""1
cartesian weyl 0 8 2
2 0 1 1 2.6 0
2 0 2 2 1.4 0
2 0 1 2 0 0.8
2 0 2 1 0 -0.8
0 2 1 1 2.6 0
0 2 2 2 1.4 0
0 2 1 2 0 0.8
0 2 2 1 0 -0.8
0 0 1 1 0.07 0
0 0 2 2 0.07 0
""")
    config = case / 'input.toml'
    config.write_text("""flavors = 2
model_file = "kinetic.dat"
[lattice]
a1_A = [9.0, 0.0]
a2_A = [2.5, 10.0]
[basis]
n_levels = 14
flux_scale = 1
[spectrum]
enabled = true
fluxes = [[-2,3], [0,1], [2,3]]
k_mesh = [3,3]
k_mesh_min = [2,2]
n_bands = 10
zero_field_cutoff = 2.5
[plot]
enabled = false
""")
    monkeypatch.chdir(tmp_path)
    main(['run', str(config)])

    cell = np.array([[9., 0.], [2.5, 10.]])
    reciprocal = 2 * np.pi * np.linalg.inv(cell).T
    g = np.array(list(product(range(-4, 5), repeat=2))) @ reciprocal
    lengths = np.linalg.norm(g, axis=1)
    g = g[lengths <= 2.5 * np.min(lengths[lengths > 0])]
    coefficients = np.array([1., 3.])
    with np.load(case / 'out/input/data/spectrum.npz') as data:
        np.testing.assert_array_equal(data['flux_pairs'], [[-2, 3], [0, 1], [2, 3]])
        for i, (p, q) in enumerate(data['flux_pairs']):
            section = slice(*data['flux_offsets'][i:i + 2])
            levels = data['energy_eV'][section].reshape(-1, 10)
            momenta = np.column_stack((data['k1'][section][::10], data['k2'][section][::10]))
            for k, actual in zip(momenta, levels, strict=True):
                if p == 0:
                    k_squared = np.sum((g + k @ reciprocal) ** 2, axis=1)
                    expected = np.sort(np.outer(k_squared, coefficients).ravel())
                else:
                    inverse_length_sq = 2 * np.pi * abs(p / q) / abs(np.linalg.det(cell))
                    ladder = (2 * np.arange(14) + 1) * inverse_length_sq
                    expected = np.repeat(np.sort(np.outer(ladder, coefficients).ravel()), abs(p))
                np.testing.assert_allclose(actual, 0.07 + expected[:10], atol=2e-12, rtol=0)
