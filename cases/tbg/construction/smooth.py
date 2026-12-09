"""Neighbor-overlap gauge smoothing on the sewn primitive Brillouin torus."""

import numpy as np


def smooth_frame(frame, hgrid, indices, sites, iterations):
    m = int(round(len(frame) ** 0.5))
    ng, nf, n = frame.shape[1:]
    base = frame.reshape(m, m, ng, nf, n)
    freq = np.fft.fftfreq(m)
    index = {tuple(g): i for i, g in enumerate(indices)}
    directions = ((1, 0), (0, 1), (1, 1))
    connections = []
    for di, dj in directions:
        link = np.empty((m, m, n, n), complex)
        for i, j in np.ndindex(m, m):
            ii, jj = (i + di) % m, (j + dj) % m
            wrap = np.rint([freq[i] + di / m - freq[ii], freq[j] + dj / m - freq[jj]]).astype(int)
            if wrap.any():
                new = np.array([index.get(tuple(g + wrap), -1) for g in indices])
                ok = new >= 0
                left = base[i, j, ok].reshape(-1, n)
                right = base[ii, jj, new[ok]].reshape(-1, n)
            else:
                left = base[i, j].reshape(-1, n)
                right = base[ii, jj].reshape(-1, n)
            link[i, j] = left.conj().T @ right
        phase = np.exp(2j * np.pi * (sites @ [di, dj]) / m)
        connections.append((di, dj, link, phase))
        connections.append(
            (-di, -dj, np.roll(link.conj().swapaxes(-1, -2), (di, dj), axis=(0, 1)), phase.conj())
        )
    unitary = np.broadcast_to(np.eye(n), (m, m, n, n)).copy().astype(complex)
    for step in range(iterations):
        avg = unitary.copy()
        for di, dj, link, phase in connections:
            avg += (link @ np.roll(unitary, (-di, -dj), axis=(0, 1))) * phase
        u, _, vh = np.linalg.svd(avg)
        unitary = u @ vh
    u = unitary.reshape(-1, n, n)
    frame[:] = (frame.reshape(len(frame), -1, n) @ u).reshape(frame.shape)
    return u.conj().swapaxes(-1, -2) @ hgrid @ u
