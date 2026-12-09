"""Real-space magnetic Bloch projection from the manuscript phase check."""

from pathlib import Path
import numpy as np
import pytest
from mbll.tb.model import load_model
from mbll.tb.magnetic import magnetic_hamiltonian, bloch_hamiltonian
from mbll.compare import rank_slice
from mbll.sampling import magnetic_coordinates

ROOT = Path(__file__).resolve().parents[1]


def projected_block(shifts, hopping, centers, p, q, uv, magnetic_cell=(0, 0)):
    """Apply the real-space hopping to Eq. (49) at one bra cell, using archive coordinates."""
    n = len(centers)
    block = np.zeros((q * n, q * n), dtype=complex)
    link, alpha, beta = np.nonzero(hopping)
    amplitude = hopping[link, alpha, beta]
    # uv is in (b1/q, b2/q). Position below is in primitive lattice coordinates.
    kx, ky = np.asarray(uv) / q

    def coefficient(position, winding, orbital):
        phase = kx * position[:, 0] + ky * position[:, 1] - p * winding * centers[orbital, 1]
        return np.exp(2j * np.pi * phase)

    for s in range(q):
        bra_cell = np.array([magnetic_cell[0] * q + s, magnetic_cell[1]])
        ket_cells = bra_cell + shifts[link]
        winding, ket_sector = np.divmod(ket_cells[:, 0], q)
        bra = bra_cell + centers[alpha]
        ket = ket_cells + centers[beta]
        bond = np.exp(1j * np.pi * (p / q) * (bra[:, 0] + ket[:, 0]) * (ket[:, 1] - bra[:, 1]))
        left = coefficient(bra, magnetic_cell[0], alpha)
        right = coefficient(ket, winding, beta)
        np.add.at(
            block, (s * n + alpha, ket_sector * n + beta), left.conj() * amplitude * bond * right
        )
    return block


@pytest.mark.parametrize('case', ['kagome', 'snse2_ab', 'mote2'])
def test_real_space_projection(case):
    model = load_model(ROOT / 'cases' / case / 'wannier/model.toml')
    shifts = sorted({(h.ell1, h.ell2) for h in model.hoppings})
    lookup = {r: i for i, r in enumerate(shifts)}
    h = np.zeros((len(shifts), model.n_orbitals, model.n_orbitals), complex)
    for bond in model.hoppings:
        h[lookup[bond.ell1, bond.ell2], bond.alpha1, bond.alpha2] += bond.amplitude
    uv = np.array([0.271, -0.319])
    for p, q in [(0, 1), (1, 1), (-1, 3), (2, 5)]:
        k = magnetic_coordinates(uv, q)
        actual = magnetic_hamiltonian(model, p, q, k)
        for cell in [(0, 0), (-2, 1)]:
            expected = projected_block(np.asarray(shifts), h, model.tau, p, q, uv, cell)
            np.testing.assert_allclose(expected, expected.conj().T, atol=2e-12, rtol=0)
            np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=0)
        if p == 0:
            np.testing.assert_allclose(actual, bloch_hamiltonian(model, uv), atol=2e-12)


def test_tbg_central_pair():
    ten = load_model(ROOT / 'cases/tbg/ten_sym/model.toml')
    clover = load_model(ROOT / 'cases/tbg/clover/model.toml')
    for q in (1, 3, 5):
        assert rank_slice('neutrality', q * ten.n_orbitals, 2 * q) == slice(4 * q, 6 * q)
        assert rank_slice('neutrality', q * clover.n_orbitals, 2 * q) == slice(0, 2 * q)
