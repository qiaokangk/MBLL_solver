"""Neighbor overlaps and finite-difference Wannier positions on a two-dimensional k grid."""

import numpy as np

DIRECTIONS = np.array([[1, 0], [0, 1], [1, 1]])


def adj(a):
    return a.conj().swapaxes(-2, -1)


def overlaps(w, coords, lookup, g, n, stride=1, directions=DIRECTIONS):
    norb = w.shape[-1]
    positive, neighbors, folds = [], [], []
    for direction in directions * stride:
        dest = np.ravel_multi_index(((coords + direction) % n).T, (n, n))
        wrap = (coords + direction - coords[dest]) // n
        np.testing.assert_array_equal(coords + direction, coords[dest] + n * wrap)
        m = np.empty((len(coords), norb, norb), complex)
        for translation in np.unique(wrap, axis=0):
            right = np.array([lookup.get(tuple(v + translation), -1) for v in g])
            left = np.flatnonzero(right >= 0)
            subset = np.flatnonzero(np.all(wrap == translation, axis=1))
            for take in np.array_split(subset, max(1, (len(subset) + 63) // 64)):
                source = w[take[:, None], left].reshape(len(take), -1, norb)
                target = w[dest[take, None], right[left]].reshape(len(take), -1, norb)
                m[take] = adj(source) @ target
        positive.append(m)
        neighbors.append(dest)
        folds.append(wrap)
    return np.array(positive), np.array(neighbors), np.array(folds)


def mv_centers(m, b, weight):
    diagonal = np.diagonal(m, axis1=-2, axis2=-1)
    if np.min(abs(diagonal)) < 1e-10:
        raise ValueError("A diagonal Wannier-gauge link has an undefined phase")
    # Opposite links are adjoints at the neighboring point, so their BZ sums coincide.
    if np.ndim(weight):
        return -2 * np.einsum("jn,jd->nd", np.angle(diagonal).mean(axis=1), weight[:, None] * b)
    return -2 * weight * np.einsum("jn,jd->nd", np.angle(diagonal).mean(axis=1), b)


def berry_connection(m, neighbors, b, weight):
    norb = m.shape[-1]
    result = np.zeros((m.shape[1], norb, norb, 2), complex)
    idx = np.arange(norb)
    for link, dest, step, coeff in zip(m, neighbors, b, np.broadcast_to(weight, len(b))):
        reverse = adj(link[np.argsort(dest)])
        v = 1j * (link - reverse)
        v[:, idx, idx] = -np.angle(link[:, idx, idx]) + np.angle(reverse[:, idx, idx])
        result += ((v + adj(v)) / 2)[..., None] * (coeff * step)
    return result


def primitive_stencil(cell, n):
    """Find positive moment-complete link weights on a reduced 2D reciprocal basis."""
    step = 2 * np.pi * np.linalg.inv(cell).T / n
    directions = np.eye(2, dtype=int)
    while True:
        vectors = directions @ step
        if vectors[1] @ vectors[1] < (vectors[0] @ vectors[0]) * (1 - 1e-13):
            directions = directions[::-1].copy()
            continue
        tilt = (vectors[0] @ vectors[1]) / (vectors[0] @ vectors[0])
        if abs(tilt) <= 0.5 + 1e-13:
            break
        directions[1] -= int(np.rint(tilt)) * directions[0]
    tensor = 0.5 * np.linalg.inv(vectors @ vectors.T)
    extra = abs(tensor[0, 1])
    if extra > 1e-13 * np.max(np.diag(tensor)):
        sign = 1 if tensor[0, 1] > 0 else -1
        directions = np.vstack([directions, directions[0] + sign * directions[1]])
        weights = np.r_[np.diag(tensor) - extra, extra]
    else:
        weights = np.diag(tensor)
    b = directions @ step
    np.testing.assert_allclose(2 * b.T @ (weights[:, None] * b), np.eye(2), atol=3e-13, rtol=0)
    return directions, b, weights


def real_space_position(m, neighbors, b, weights, n, offset=(0.0, 0.0), order=None):
    connection = berry_connection(m, neighbors, b, weights)
    if order is not None:
        connection = connection[np.argsort(order)]
    freq = np.rint(np.fft.fftfreq(n) * n).astype(int)
    shifts = np.stack(np.meshgrid(freq, freq, indexing="ij"), axis=-1).reshape(-1, 2)
    shape = connection.shape[1:]
    r = (np.fft.fft2(connection.reshape(n, n, *shape), axes=(0, 1)) / n**2).reshape(-1, *shape)
    r *= np.exp(-2j * np.pi * shifts @ np.asarray(offset) / n)[:, None, None, None]
    return shifts, r


def frame_positions(frame, indices, points, n, cell):
    """Get positions for a regular Gamma-centered construction grid in the common G basis."""
    coords = np.rint(points * n).astype(int)
    np.testing.assert_allclose(coords, points * n, atol=2e-11, rtol=0)
    np.testing.assert_array_equal(np.ravel_multi_index((coords % n).T, (n, n)), np.arange(n * n))
    directions, b, weights = primitive_stencil(cell, n)
    lookup = {tuple(vector): i for i, vector in enumerate(indices)}
    m, neighbors, folds = overlaps(frame, coords, lookup, indices, n, directions=directions)
    centers = mv_centers(m, b, weights)
    shifts, r = real_space_position(m, neighbors, b, weights, n)
    idx = np.arange(m.shape[-1])
    np.testing.assert_allclose(r[0, idx, idx], centers, atol=3e-10, rtol=0)
    links = dict(
        mesh=n,
        cell_A=cell,
        k_fractional=points,
        positive_steps=directions,
        positive_b_inv_A=b,
        weight_A2=weights,
        neighbor_index=neighbors,
        reciprocal_fold=folds,
        M_positive=m,
    )
    position = dict(
        mesh=n,
        cell_A=cell,
        shifts=shifts,
        r_A=r,
        centers_cartesian_A=centers,
        centers_fractional=centers @ np.linalg.inv(cell),
    )
    return links, position
