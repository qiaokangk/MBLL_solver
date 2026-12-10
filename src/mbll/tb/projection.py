"""Fourier and position conventions of the continuum Wannier construction."""
import numpy as np
from ..storage import save_text
from ..model_file import read_model_blocks


def real_space(frame, indices, points, m, sites, cell):
    """Transform the home-cell Wannier spinors. The FFT gives sqrt(cell area) times each component."""
    subdivisions = max(32, 2 * int(abs(indices).max()) + 4)
    size = m * subdivisions
    uv = np.fft.fftfreq(size) * m
    quarter = np.flatnonzero(abs(uv) <= 2.6)
    quarter = quarter[np.argsort(uv[quarter])]
    indices_k = np.rint(points * m).astype(int)[:, None, :] + m * indices[None, :, :]
    i, j = indices_k.transpose(2, 0, 1)
    patch = np.ix_(quarter, quarter)
    moduli = np.empty((len(sites), frame.shape[2], len(quarter), len(quarter)))
    maps, centroids, norms, tails = [], [], [], []
    for orbital, site in enumerate(sites):
        density = np.zeros((size, size))
        for component in range(frame.shape[2]):
            table = np.zeros((size, size), complex)
            table[i, j] = frame[:, :, component, orbital]
            modulus = abs(np.fft.ifft2(table) * subdivisions**2)
            moduli[orbital, component] = modulus[patch].T
            density += modulus ** 2
        prob = density / subdivisions**2
        norms.append(float(prob.sum()))
        if abs(norms[-1] - 1) > 2.0e-6:
            raise ValueError('FFT orbital lost normalization')
        dx, dy = ((uv - v + m / 2) % m - m / 2 for v in site)
        offset = np.array([dx @ prob.sum(1), dy @ prob.sum(0)])
        centroids.append(site + offset)
        far = (
            (dx[:, None] * cell[0, 0] + dy[None, :] * cell[1, 0]) ** 2
            + (dx[:, None] * cell[0, 1] + dy[None, :] * cell[1, 1]) ** 2
        ) > (m / 3 * np.linalg.norm(cell[0])) ** 2
        tails.append(float(prob[far].sum()))
        maps.append(density[patch].T)
    return dict(
        fractional_axis=uv[quarter],
        component_modulus_sqrt_cell_area=moduli,
        density_times_cell_area=maps,
        centers_fractional=np.asarray(centroids),
        fft_norms=norms,
        outer_probability=tails,
    )


def fourier(hgrid):
    m = len(hgrid)
    coeff = np.fft.fft2(hgrid, axes=(0, 1)) / m**2
    minus = -np.arange(m) % m
    coeff = (coeff + coeff[np.ix_(minus, minus)].swapaxes(-1, -2).conj()) * 0.5
    ix = np.rint(np.fft.fftfreq(m) * m).astype(int)
    r = np.stack(np.meshgrid(ix, ix, indexing='ij'), axis=-1).reshape(-1, 2)
    return r, coeff.reshape(len(r), *hgrid.shape[-2:])


def hopping_distances(shifts, centers, cell):
    displacement = shifts[:, None, None, :] + centers[None, None, :, :] - centers[None, :, None, :]
    return np.linalg.norm(displacement @ cell, axis=-1) / np.linalg.norm(cell[0])


def export_w90(directory, cell, centers, shifts, hopping):
    """Wannier90 hr/tb formats. The tb position blocks implement the diagonal Peierls embedding."""
    directory.mkdir(exist_ok=True, parents=True)
    n = len(centers)
    order = np.lexsort((shifts[:, 1], shifts[:, 0]))
    r, h = shifts[order], hopping[order]
    counts = [str(n), str(len(r))]
    counts.extend(' '.join(['1'] * min(15, len(r) - i)) for i in range(0, len(r), 15))
    label = 'Continuum Wannier projection, eV and Angstrom. Diagonal position embedding for Peierls coupling.'
    hrlines = [label, *counts]
    tblines = [label, *(' '.join(f'{x:.14e}' for x in (*a, 0.0)) for a in cell), '0 0 1', *counts]
    positions = []
    cart = centers @ cell
    for (x, y), mat in zip(r, h):
        record = f'{x:5d} {y:5d} 0'
        tblines.extend(['', record])
        positions.extend(['', record])
        for b in range(n):
            for a in range(n):
                val = mat[a, b]
                row = f'{a+1:3d} {b+1:3d} {val.real: .15e} {val.imag: .15e}'
                hrlines.append(record + ' ' + row)
                tblines.append(row)
                u, v = cart[a] if x == y == 0 and a == b else (0.0, 0.0)
                positions.append(f'{a+1} {b+1} {u:.15e} 0 {v:.15e} 0 0 0')
    save_text(directory / 'wannier_hr.dat', '\n'.join(hrlines) + '\n')
    save_text(directory / 'wannier_tb.dat', '\n'.join(tblines + positions) + '\n')


def _harmonic_gaussians(model, centers):
    """Fourier widths of local oscillator ground states at the potential minima."""
    terms = {term.word: term.coefficient.item() for term in model.kinetic.terms}
    c = terms.get('xx', 0.).real
    if c <= 0 or not np.isclose(c, terms.get('yy', 0.)) or set(terms) - {'xx', 'yy', ''}:
        raise ValueError('The trial orbitals require a scalar isotropic quadratic kinetic energy.')
    harmonics = model.potential.coefficients
    g = np.asarray(list(harmonics))
    wavevectors = g @ model.lattice.reciprocal.T
    v = np.array([matrix.item() for matrix in harmonics.values()])
    widths = []
    for center in centers:
        weights = (v*np.exp(2j*np.pi*(g @ center))).real
        hessian = -wavevectors.T @ (weights[:, None]*wavevectors)
        curvature, axes = np.linalg.eigh(hessian)
        if min(curvature) <= 0:
            raise ValueError(f'The trial site {center} requires a positive potential curvature.')
        widths.append((axes*np.sqrt(2*c/curvature)) @ axes.T)
    return np.asarray(widths)


def fractional_centers(config):
    name, text = config.model_source
    model = config.model
    block = read_model_blocks(text, model.n_components, name)[0]['kinetic']
    ii = np.arange(model.n_components)
    coords = block['k0_inv_A'][ii,ii]
    cart = coords @ model.kinetic.directions(model.a2)
    return cart @ np.linalg.inv(model.lattice.reciprocal.T)
