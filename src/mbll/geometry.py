"""Oblique LL geometry; real-space fractions refer to the chemical cell."""
from dataclasses import dataclass
from math import gcd
import numpy as np
from .validation import integer, pair


FLUX_QUANTUM_T_A2 = 4.1356676969e5


def validate_flux(p, q, *, nonzero=False):
    p, q = integer(p, 'p'), integer(q, 'q', 1)
    if gcd(abs(p), q) != 1:
        raise ValueError('p/q must be reduced, with q > 0 (zero field is 0/1)')
    if nonzero and p == 0:
        raise ValueError('The magnetic Fock basis requires nonzero flux. Use plane waves at 0/1')
    return p, q


@dataclass(frozen=True)
class Lattice:
    a1: object
    a2: object

    def __post_init__(self):
        a1, a2 = pair(self.a1, 'a1'), pair(self.a2, 'a2')
        cell = np.column_stack((a1, a2))
        if np.linalg.det(cell) <= 0 or np.linalg.cond(cell) > 1e6:
            raise ValueError('Lattice must be nonsingular and positively oriented')
        object.__setattr__(self, 'a1', a1)
        object.__setattr__(self, 'a2', a2)

    @property
    def chemical(self):
        return np.column_stack((self.a1, self.a2))

    @property
    def reciprocal(self):
        return 2*np.pi*np.linalg.inv(self.chemical).T

    @property
    def area(self):
        return float(np.linalg.det(self.chemical))

    def magnetic_reciprocal(self, q):
        return self.reciprocal @ np.diag([1/integer(q, 'q', 1), 1.])

    def spectral_reciprocal(self, q):
        """Reciprocal vectors b1/q, b2/q for sampling distinct energies."""
        return self.reciprocal/integer(q, 'q', 1)


@dataclass(frozen=True)
class LLGeometry(Lattice):
    p: int
    q: int

    def __post_init__(self):
        super().__post_init__()
        p, q = validate_flux(self.p, self.q, nonzero=True)
        object.__setattr__(self, 'p', p)
        object.__setattr__(self, 'q', q)

    @property
    def flux(self):
        return self.p/self.q

    @property
    def sign(self):
        return 1 if self.p > 0 else -1

    @property
    def magnetic_length(self):
        return np.sqrt(self.area/(2*np.pi*abs(self.flux)))

    @property
    def lam(self):
        return np.linalg.norm(self.a2)*self.magnetic_length/self.area

    @property
    def gamma(self):
        return float(np.dot(self.a1, self.a2)/np.dot(self.a2, self.a2))

    @property
    def parallel(self):
        return self.a2/np.linalg.norm(self.a2)

    @property
    def perpendicular(self):
        e = self.parallel
        return np.array([e[1], -e[0]])

    def zeta(self, transfer):
        v1, v2 = pair(transfer, 'transfer')
        return (2*np.pi*self.lam*(v1-self.gamma*v2)
                + 1j*v2/(self.flux*self.lam))/np.sqrt(2)
