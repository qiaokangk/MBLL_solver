"""Exact normal ordering before Fock projection (note, kinetic matrix section)."""
from math import comb, factorial
import numpy as np
from .validation import integer, matrix


def weyl_normal_coefficients(coefficients, magnetic_length, sign, n_components=1):
    """Eq. normal_ordered_HB0 for coefficients in (perp, parallel) axes.

    Returns L[(p,q)] multiplying (a†)^p a^q; p,q here are powers, not flux.
    """
    if not np.isfinite(magnetic_length) or magnetic_length <= 0 or sign not in (-1, 1):
        raise ValueError('Use positive magnetic length and sign = +/-1')
    out = {}
    for (m1, m2), value in coefficients.items():
        m1, m2 = integer(m1, 'power', 0), integer(m2, 'power', 0)
        d = m1+m2
        prefactor = matrix(value, n_components)*1j**m1*sign**m2/(np.sqrt(2)*magnetic_length)**d
        for r in range(m1+1):
            for t in range(m2+1):
                p, q = r+t, d-r-t
                factor = (-1)**(m1-r)*comb(m1, r)*comb(m2, t)
                for j in range(min(p, q)+1):
                    key = p-j, q-j
                    out[key] = out.get(key, 0) + prefactor*factor*factorial(j)*comb(p,j)*comb(q,j)/2**j
    return out


def normal_coefficients(kinetic, geometry):
    """Normal order arbitrary explicit words, retaining excursions above cutoff."""
    directions = kinetic.directions(geometry.a2)
    scale = np.sqrt(2)*geometry.magnetic_length
    # Each Cartesian/frame momentum equals creation*a† + annihilation*a.
    create = (1j*(directions @ geometry.perpendicular)
              + geometry.sign*(directions @ geometry.parallel))/scale
    annihilate = create.conjugate()
    result = {}
    for term in kinetic.terms:
        current = {(0, 0): 1.0+0j}
        for letter in reversed(term.word):
            index = 'xy'.index(letter)
            following = {}
            for (r, s), value in current.items():
                for key, coefficient in (((r+1, s), create[index]),
                                          ((r, s+1), annihilate[index]),
                                          ((r-1, s), r*annihilate[index])):
                    if coefficient != 0:
                        following[key] = following.get(key, 0) + value*coefficient
            current = following
        for key, value in current.items():
            result[key] = result.get(key, 0) + value*term.coefficient
    return result


def oscillator_matrix(coefficients, n_ll, n_components=1):
    """Projection of infinite-space normal monomials, including the top row."""
    n_ll = integer(n_ll, 'n_ll', 1)
    blocks = np.zeros((n_ll, n_components, n_ll, n_components), complex)
    for (p, q), coefficient in coefficients.items():
        p, q = integer(p, 'creation power', 0), integer(q, 'annihilation power', 0)
        value = matrix(coefficient, n_components)
        # Products of a few square roots avoid factorial overflow at n>=171.
        for n in range(q, n_ll):
            row = n-q+p
            if row >= n_ll:
                continue
            factor = 1.
            for j in range(q):
                factor *= np.sqrt(n-j)
            for j in range(1, p+1):
                factor *= np.sqrt(n-q+j)
            blocks[row, :, n, :] += factor*value
    return blocks.reshape(n_ll*n_components, n_ll*n_components)


def kinetic_matrix(kinetic, geometry, n_ll):
    return oscillator_matrix(normal_coefficients(kinetic, geometry), n_ll, kinetic.n_components)


def has_chiral_component_symmetry(kinetic):
    """Whether a diagonal component grading anticommutes with every kinetic term."""
    graph = np.zeros((kinetic.n_components, kinetic.n_components), dtype=bool)
    for term in kinetic.terms:
        coefficient = abs(term.coefficient)
        active = coefficient > 64*np.finfo(float).eps*coefficient.max(initial=0.)
        if np.any(np.diag(active)):
            return False
        graph |= active | active.T
    colors = {}
    for seed in range(kinetic.n_components):
        if seed in colors:
            continue
        colors[seed] = 1
        pending = [seed]
        while pending:
            node = pending.pop()
            for neighbor in np.flatnonzero(graph[node]):
                if neighbor not in colors:
                    colors[neighbor] = -colors[node]
                    pending.append(neighbor)
                elif colors[neighbor] == colors[node]:
                    return False
    return True
