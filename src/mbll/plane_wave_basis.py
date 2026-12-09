"""Circular reciprocal-space cutoff, in units of the shortest nonzero G."""
import numpy as np
from .validation import number


def plane_wave_cutoff(value, name='plane_wave_cutoff'):
    cutoff = number(value, name)
    if cutoff < 0:
        raise ValueError(f'{name} must be nonnegative')
    return cutoff


def cutoff_epsilon(cutoff):
    return 1e-12*max(1., cutoff)


def circular_plane_waves(lattice, cutoff):
    """Return integer G indices, lengths/G_min, and G_min in inverse Angstrom.

    Gauss reduction finds the shortest lattice vector, including combinations
    of the input primitive vectors. Enumerating in this reduced basis also
    keeps the search small for highly oblique primitive cells.
    """
    cutoff = plane_wave_cutoff(cutoff)
    reciprocal = lattice.reciprocal
    reduced = reciprocal.copy()
    transform = np.eye(2, dtype=int)
    while True:
        if np.dot(reduced[:, 1], reduced[:, 1]) < np.dot(reduced[:, 0], reduced[:, 0]):
            reduced = reduced[:, ::-1].copy()
            transform = transform[:, ::-1].copy()
        multiple = int(np.rint(np.dot(reduced[:, 0], reduced[:, 1])
                               / np.dot(reduced[:, 0], reduced[:, 0])))
        if multiple == 0:
            break
        reduced[:, 1] -= multiple*reduced[:, 0]
        transform[:, 1] -= multiple*transform[:, 0]
    shortest = float(np.linalg.norm(reduced[:, 0]))
    radius = cutoff+cutoff_epsilon(cutoff)
    bounds = np.ceil(radius*shortest*np.linalg.norm(np.linalg.inv(reduced), axis=1)).astype(int)
    n1, n2 = np.meshgrid(np.arange(-bounds[0], bounds[0]+1),
                         np.arange(-bounds[1], bounds[1]+1), indexing='ij')
    reduced_indices = np.column_stack((n1.ravel(), n2.ravel()))
    lengths = np.linalg.norm(reduced_indices @ reduced.T, axis=1)/shortest
    keep = lengths <= radius
    indices = reduced_indices[keep] @ transform.T
    order = np.lexsort((indices[:, 1], indices[:, 0]))
    return indices[order], lengths[keep][order], shortest
