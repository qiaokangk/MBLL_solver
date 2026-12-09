"""Layer–spin trial pair and home-cell spinors for the two SnSe2 stackings."""
import numpy as np

SPIN_TR = np.kron(np.eye(2), [[0,1],[-1,0]])


def local_doublet(model, kappa, site):
    potential = sum(v*np.exp(2j*np.pi*np.dot(g, site))
                    for g, v in model.potential.coefficients.items())
    eig, vec = np.linalg.eigh(potential)
    low = vec[:, :2]
    up = low @ low[0].conj()
    up /= np.linalg.norm(up)
    down = np.exp(4j*np.pi*(kappa @ site))*(SPIN_TR @ up.conj())
    chi = np.column_stack((up, down))
    np.testing.assert_allclose(chi.conj().T @ chi, np.eye(2), atol=1e-12)
    np.testing.assert_allclose(potential @ chi, eig[0]*chi, atol=1e-12)
    return chi


def trials(pw, k, kappa, chi, a_m, site, width):
    p = k + pw.indices
    q = (p[:, None, :] - kappa) @ pw.geometry.reciprocal.T
    scaled = q*(a_m*width)
    gaussian = np.exp(-.5*(scaled**2).sum(axis=-1))
    phase = np.exp(-2j*np.pi*(p @ site))
    even = (gaussian*phase[:, None])[:, :, None]*chi
    odd = -1j*scaled[:, :, 1, None]*even
    columns = np.concatenate([even, odd], axis=2).reshape(pw.dimension, 4)
    return columns/np.linalg.norm(columns, axis=0)


def home_orbitals(frame, g, k, mesh, cell, site):
    """FFT on the entire Born-von Karman torus. Keep complex maps near the home site."""
    div = 32
    size = mesh*div
    axis = np.fft.fftfreq(size)*mesh
    pq = np.rint(k*mesh).astype(int)[:, None, :] + mesh*g
    i, j = pq.transpose(2, 0, 1)
    patch = [np.flatnonzero(abs(axis-u) <= 1.8) for u in site]
    patch = [idx[np.argsort(axis[idx])] for idx in patch]
    du, dv = [(axis-s+mesh/2)%mesh-mesh/2 for s in site]
    xy = (du[:, None, None]*cell[0] + dv[None, :, None]*cell[1])/np.linalg.norm(cell[0])
    spinors, centers, rms, outer, norms = [], [], [], [], []
    for n in range(frame.shape[-1]):
        prob = np.zeros((size, size))
        maps = []
        for f in range(4):
            table = np.zeros((size, size), complex)
            table[i, j] = frame[:, :, f, n]
            wave = np.fft.ifft2(table)*div**2
            maps.append(wave[np.ix_(*patch)].T.copy())
            prob += abs(wave)**2/div**2
        norm = prob.sum()
        np.testing.assert_allclose(norm, 1., atol=2e-10)
        prob /= norm
        delta = np.array([du @ prob.sum(axis=1), dv @ prob.sum(axis=0)])
        center_shift = delta @ cell/np.linalg.norm(cell[0])
        centered = ((xy-center_shift)**2).sum(axis=2)
        spinors.append(maps)
        norms.append(norm)
        centers.append(site+delta)
        rms.append(np.sqrt((prob*centered).sum()))
        outer.append(prob[centered > 1].sum())
    return dict(u=axis[patch[0]], v=axis[patch[1]], spinors_sqrt_cell_area=np.array(spinors),
                centers_fractional=centers, rms_radius_a=rms, probability_beyond_a=outer, norm=norms)
