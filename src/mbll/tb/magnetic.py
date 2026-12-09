"""Straight-bond Peierls phases and magnetic folding from hofstadter_tb."""
from __future__ import annotations
from math import gcd
import numpy as np
from numpy.typing import NDArray
from .model import Model

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]
_TWO_PI = 2.0*np.pi


def _validate_flux(p: int, q: int, *, require_reduced: bool = True) -> None:
    if isinstance(p, bool) or not isinstance(p, int):
        raise ValueError("'p' must be an integer.")
    if isinstance(q, bool) or not isinstance(q, int) or q < 1:
        raise ValueError("'q' must be a positive integer.")
    divisor = gcd(abs(p), q)
    if require_reduced and divisor != 1:
        raise ValueError(
            f"p={p} and q={q} must be coprime; use p={p // divisor}, "
            f"q={q // divisor}."
        )


def _as_k_points(k_points: object) -> tuple[FloatArray, bool]:
    points = np.asarray(k_points, dtype=np.float64)
    single_point = points.ndim == 1
    if single_point:
        points = points[None, :]
    if points.ndim != 2 or points.shape[0] == 0 or points.shape[1] != 2:
        raise ValueError("'k_points' must have shape (2,) or (N_k, 2).")
    if not np.all(np.isfinite(points)):
        raise ValueError("'k_points' must contain only finite values.")
    return np.ascontiguousarray(points), single_point


class _MagneticHamiltonianBuilder:
    """Cache the k-independent matrix-element data for one fixed flux."""

    __slots__ = (
        "base_value",
        "column",
        "delta1",
        "delta2",
        "dimension",
        "q",
        "row",
    )

    def __init__(
        self,
        model: Model,
        p: int,
        q: int,
        *,
        require_reduced: bool = True,
    ) -> None:
        _validate_flux(p, q, require_reduced=require_reduced)
        n_hoppings = model.n_hoppings
        self.dimension = q * model.n_orbitals
        self.q = q
        alpha = np.fromiter(
            (hopping.alpha1 for hopping in model.hoppings),
            dtype=np.intp,
            count=n_hoppings,
        )
        alpha_prime = np.fromiter(
            (hopping.alpha2 for hopping in model.hoppings),
            dtype=np.intp,
            count=n_hoppings,
        )
        ell1 = np.fromiter(
            (hopping.ell1 for hopping in model.hoppings),
            dtype=np.int64,
            count=n_hoppings,
        )
        ell2 = np.fromiter(
            (hopping.ell2 for hopping in model.hoppings),
            dtype=np.int64,
            count=n_hoppings,
        )
        amplitude = np.fromiter(
            (hopping.amplitude for hopping in model.hoppings),
            dtype=np.complex128,
            count=n_hoppings,
        )

        # Wannier90 convention: h_ab(ell) = <0, a | H | ell, b>.
        self.delta1 = (
            ell1 + model.tau[alpha_prime, 0] - model.tau[alpha, 0]
        )
        self.delta2 = (
            ell2 + model.tau[alpha_prime, 1] - model.tau[alpha, 1]
        )
        s_prime = np.arange(q, dtype=np.int64)[None, :]
        s = (s_prime - ell1[:, None]) % q
        self.row = np.asarray(
            s * model.n_orbitals + alpha[:, None],
            dtype=np.int32,
        )
        self.column = np.asarray(
            s_prime * model.n_orbitals + alpha_prime[:, None],
            dtype=np.int32,
        )
        flux = p / q
        translation_phase = np.exp(
            1j
            * _TWO_PI
            * flux
            * (s_prime - s - ell1[:, None])
            * model.tau[alpha_prime, 1][:, None]
        )
        peierls_phase = np.exp(
            1j
            * np.pi
            * flux
            * (
                2.0 * s
                + 2.0 * model.tau[alpha, 0][:, None]
                + self.delta1[:, None]
            )
            * self.delta2[:, None]
        )
        self.base_value = amplitude[:, None] * translation_phase * peierls_phase

    def matrices(self, points: FloatArray) -> ComplexArray:
        """Evaluate all k-dependent matrix elements for one point batch."""

        matrices = np.zeros(
            (points.shape[0], self.dimension, self.dimension),
            dtype=np.complex128,
        )
        k_phase = np.exp(
            1j
            * _TWO_PI
            * (
                points[:, 0, None] * self.delta1[None, :] / self.q
                + points[:, 1, None] * self.delta2[None, :]
            )
        )
        for index in range(self.delta1.size):
            matrices[:, self.row[index], self.column[index]] += (
                k_phase[:, index, None] * self.base_value[index, None, :]
            )
        return matrices

    def sparse_matrix(self, point: FloatArray) -> object:
        """Evaluate one k point directly as a compressed sparse matrix."""

        try:
            from scipy import sparse
        except ImportError as error:
            raise ImportError(
                "'spectrum_window' mode requires SciPy; install it with "
                "'python3 -m pip install scipy'."
            ) from error

        k_phase = np.exp(
            1j
            * _TWO_PI
            * (
                point[0] * self.delta1 / self.q
                + point[1] * self.delta2
            )
        )
        values = (k_phase[:, None] * self.base_value).ravel()
        matrix = sparse.coo_matrix(
            (values, (self.row.ravel(), self.column.ravel())),
            shape=(self.dimension, self.dimension),
        ).tocsr()
        matrix.sum_duplicates()
        matrix.eliminate_zeros()
        matrix.sort_indices()
        return matrix


def magnetic_hamiltonian(
    model: Model,
    p: int,
    q: int,
    k_points: object,
) -> ComplexArray:
    """Evaluate the article's explicit oblique-gauge matrix element."""

    points, single_point = _as_k_points(k_points)
    matrices = _MagneticHamiltonianBuilder(model, p, q).matrices(points)
    return matrices[0] if single_point else matrices


def magnetic_energies(
    model: Model,
    p: int,
    q: int,
    k_points: object,
    *,
    batch_size: int = 128,
) -> FloatArray:
    """Return sorted eigenvalues without retaining every magnetic matrix."""

    _validate_flux(p, q)
    points, single_point = _as_k_points(k_points)
    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or batch_size < 1
    ):
        raise ValueError("'batch_size' must be a positive integer.")

    dimension = q * model.n_orbitals
    energies = np.empty((points.shape[0], dimension), dtype=np.float64)

    # Bound the temporary stack to roughly 256 MiB.  Previously a fixed batch
    # of 128 could allocate many GiB for a large q before diagonalization began.
    bytes_per_matrix = np.dtype(np.complex128).itemsize * dimension * dimension
    memory_limited_batch = max(1, (256 * 1024**2) // bytes_per_matrix)
    effective_batch = min(batch_size, memory_limited_batch)
    builder = _MagneticHamiltonianBuilder(model, p, q)
    for start in range(0, points.shape[0], effective_batch):
        stop = min(start + effective_batch, points.shape[0])
        energies[start:stop] = np.linalg.eigvalsh(
            builder.matrices(points[start:stop])
        )
    return energies[0] if single_point else energies


def bloch_hamiltonian(model: Model, k_points: FloatArray) -> ComplexArray:
    """Return H0(k) in the article's atomic Bloch convention."""

    k_points, single_point = _as_k_points(k_points)
    # h_ab(ell) = <0, a | H | ell, b>, so the physical displacement is
    # ell_1*a1 + ell_2*a2 + tau_b - tau_a.
    delta = np.array(
        [
            [hopping.ell1, hopping.ell2]
            + model.tau[hopping.alpha2]
            - model.tau[hopping.alpha1]
            for hopping in model.hoppings
        ]
    )
    phases = np.exp(1j * _TWO_PI * (k_points @ delta.T))
    matrices = np.zeros(
        (k_points.shape[0], model.n_orbitals, model.n_orbitals),
        dtype=np.complex128,
    )
    for index, hopping in enumerate(model.hoppings):
        matrices[:, hopping.alpha1, hopping.alpha2] += (
            hopping.amplitude * phases[:, index]
        )
    return matrices[0] if single_point else matrices
