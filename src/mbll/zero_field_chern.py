"""Chern numbers of isolated band subspaces on a periodic plane-wave mesh."""
import numpy as np


def chern_grid(states, indices, groups=None):
    """Forward links sewn by u(k+b)=exp(-i b.r)u(k), with positive (b1,b2)."""
    if groups is None:
        n = states.shape[-1]
        groups = [(i,) for i in range(n)] + [tuple(range(n))]
    points = {tuple(g): i for i, g in enumerate(indices)}
    links = []
    for axis, shift in enumerate(np.eye(2, dtype=int)):
        following = np.roll(states, -1, axis=axis)
        overlaps = np.einsum('ijgfa,ijgfb->ijab', states.conj(), following, optimize=True)
        other_g = np.array([points.get(tuple(g+shift), -1) for g in indices])
        keep = other_g >= 0
        left = np.take(states, -1, axis=axis)[:, keep]
        right = np.take(states, 0, axis=axis)[:, other_g[keep]]
        boundary = [slice(None), slice(None)]
        boundary[axis] = -1
        overlaps[tuple(boundary)] = np.einsum('jgfa,jgfb->jab', left.conj(), right, optimize=True)
        determinants = []
        for group in groups:
            subspace = overlaps[..., group, :][..., :, group]
            determinants.append(np.linalg.det(subspace))
        links.append(np.stack(determinants, axis=-1))
    x, y = links
    if min(abs(x).min(), abs(y).min()) < 1e-10:
        raise ValueError('Vanishing Berry link, increase the mesh before assigning a Chern number')
    # A=i<u|du> gives minus the phase of the positively oriented forward-overlap product.
    phases = -np.angle(x*np.roll(y,-1,axis=0)*np.roll(x,-1,axis=1).conj()*y.conj())
    return (np.sum(phases, axis=(0,1))/(2*np.pi), np.max(abs(phases), axis=(0,1)),
            np.minimum(abs(x).min(axis=(0,1)), abs(y).min(axis=(0,1))))
