"""Local continuum input algebra. Energies are eV and momenta are inverse Å.

An ordered word xyx denotes Kx Ky Kx, with the rightmost factor acting first.
All matrix coefficients act in component space.
"""
from dataclasses import dataclass
from itertools import combinations
from math import comb
import numpy as np
from .validation import integer, pair, matrix, number, momentum_centers
from .geometry import Lattice


@dataclass(frozen=True)
class OrderedTerm:
    word: str
    coefficient: object


class PolynomialKinetic:
    """Hermitian polynomial in Cartesian or perpendicular/parallel components."""

    def __init__(self, terms, n_components=1, frame='cartesian', *, k0=None):
        self.n_components = integer(n_components, 'n_components', 1)
        if frame not in ('cartesian', 'perp_parallel'):
            raise ValueError('frame must be cartesian or perp_parallel')
        self.frame = frame
        centers = momentum_centers(k0, self.n_components)
        words = {}
        for term in terms:
            if not isinstance(term.word, str) or set(term.word) - set('xy'):
                raise ValueError('Ordered words may contain only x and y')
            current = {'': matrix(term.coefficient, n_components)}
            for letter in term.word:
                following = {}
                shift = -centers[:, :, 'xy'.index(letter)]
                for word, value in current.items():
                    following[word+letter] = following.get(word+letter, 0) + value
                    shifted = value*shift
                    if np.any(shifted):
                        following[word] = following.get(word, 0) + shifted
                current = following
            for word, value in current.items():
                words[word] = words.get(word, 0) + value
        for word, value in words.items():
            if not np.allclose(words.get(word[::-1], np.zeros_like(value)),
                               value.conj().T, atol=1e-13, rtol=1e-12):
                raise ValueError(f'Kinetic polynomial is not Hermitian at word {word!r}')
        self.terms = tuple(OrderedTerm(w, v) for w, v in words.items() if np.any(v))
        self.degree = max((len(t.word) for t in self.terms), default=0)

    @classmethod
    def weyl(cls, coefficients, n_components=1, frame='cartesian', *, k0=None):
        n_components = integer(n_components, 'n_components', 1)
        centers = momentum_centers(k0, n_components)
        expanded = {}
        for powers, value in coefficients.items():
            if len(powers) != 2:
                raise ValueError('Kinetic powers must be pairs')
            m, n = (integer(v, 'power', 0) for v in powers)
            c = matrix(value, n_components)
            for r in range(m+1):
                for s in range(n+1):
                    shifted = (c*comb(m, r)*comb(n, s)
                               *(-centers[:, :, 0])**(m-r)
                               *(-centers[:, :, 1])**(n-s))
                    if np.any(shifted):
                        expanded[r, s] = expanded.get((r, s), 0) + shifted
        terms = []
        for (m, n), c in expanded.items():
            if not np.allclose(c, c.conj().T, atol=1e-13, rtol=1e-12):
                raise ValueError('Expanded Weyl symbol coefficients must be Hermitian')
            for positions in combinations(range(m+n), m):
                word = ['y'] * (m+n)
                for i in positions:
                    word[i] = 'x'
                terms.append(OrderedTerm(''.join(word), c / comb(m+n, m)))
        return cls(terms, n_components, frame)

    @classmethod
    def quadratic(cls, coefficient, offset=0., momentum_offset=(0., 0.), n_components=1, *, frame='cartesian'):
        c = number(coefficient, 'quadratic coefficient', positive=True)
        e = number(offset, 'kinetic offset')
        return cls.weyl({(2, 0): c, (0, 2): c, (0, 0): e}, n_components, frame, k0=momentum_offset)

    def directions(self, a2):
        if self.frame == 'cartesian':
            return np.eye(2)
        parallel = pair(a2, 'a2') / np.linalg.norm(a2)
        return np.array([[parallel[1], -parallel[0]], parallel])

    def symbol(self, momentum, a2):
        k = self.directions(a2) @ pair(momentum, 'momentum')
        out = np.zeros((self.n_components, self.n_components), complex)
        for term in self.terms:
            out += term.coefficient * k[0]**term.word.count('x') * k[1]**term.word.count('y')
        return out


class FourierPotential:
    """Chemical reciprocal coefficients V[g1,g2], explicitly including both signs."""

    def __init__(self, coefficients=None, n_components=1):
        self.n_components = integer(n_components, 'n_components', 1)
        self.coefficients = {}
        for g, value in (coefficients or {}).items():
            if len(g) != 2:
                raise ValueError('Fourier indices must be integer pairs')
            key = tuple(integer(v, 'Fourier index') for v in g)
            self.coefficients[key] = matrix(value, n_components)
        for g, v in self.coefficients.items():
            opposite = self.coefficients.get(tuple(-x for x in g), np.zeros_like(v))
            if not np.allclose(opposite, v.conj().T, atol=1e-13, rtol=1e-12):
                raise ValueError(f'Potential is not Hermitian at harmonic {g}')

    def translated(self, displacement):
        d = pair(displacement, 'chemical displacement')
        return FourierPotential({g: v*np.exp(-2j*np.pi*np.dot(g, d))
                                 for g, v in self.coefficients.items()}, self.n_components)


@dataclass(frozen=True)
class ContinuumModel:
    name: str
    a1: object
    a2: object
    kinetic: PolynomialKinetic
    potential: FourierPotential

    def __post_init__(self):
        Lattice(self.a1, self.a2)
        if self.kinetic.n_components != self.potential.n_components:
            raise ValueError('Kinetic and potential component counts differ')

    @property
    def lattice(self):
        return Lattice(self.a1, self.a2)

    @property
    def n_components(self):
        return self.kinetic.n_components
