"""Cell-normalized folded Bloch sums in chemical fractional coordinates."""
import numpy as np
from .validation import integer, pair


def oscillator_functions(z, n_levels):
    """Normalized Hermite functions, stable without factorials/Hermite overflow."""
    z = np.asarray(z, float)
    n_levels = integer(n_levels, 'n_levels', 1)
    out = np.empty((*z.shape, n_levels))
    log_seed = -.25*np.log(np.pi) - z*z/2
    scaled = np.any(log_seed < np.log(np.finfo(float).tiny))
    previous = np.zeros_like(z)
    if scaled:
        # A Gaussian below float range can grow to a resolved high-n orbital.
        # Keep the seed and recurrence scale separate up to the turning point.
        log2_seed = log_seed/np.log(2.)
        exponent = np.zeros(z.shape, dtype=int)
        current = np.ones_like(z)
    else:
        current = np.exp(log_seed)
    for n in range(n_levels):
        out[..., n] = current*np.exp2(log2_seed+exponent) if scaled else current
        following = np.sqrt(2/(n+1))*z*current - np.sqrt(n/(n+1))*previous
        previous, current = current, following
        if scaled:
            _, shift = np.frexp(np.maximum(abs(previous), abs(current)))
            previous, current = np.ldexp(previous, -shift), np.ldexp(current, -shift)
            exponent += shift
    return out


def _image_indices(g, n_levels, k2, x, tolerance):
    extent = g.lam*(np.sqrt(2*n_levels+1)+np.sqrt(2*np.log(1/tolerance)))
    centers = abs(g.flux)*x+g.sign*k2
    lower = int(np.floor(centers.min()-abs(g.flux)*extent))-1
    upper = int(np.ceil(centers.max()+abs(g.flux)*extent))+1
    return range(lower, upper+1)


def folded_basis(geometry, n_levels, k_fractional, xi1, xi2, *, tolerance=1e-13):
    """Return (...,n,r), normalized on [0,q] x [0,1] with measure Omega0.

    The one-flux sum acquires 1/sqrt(|p|) for a single magnetic cell.
    Images cover the classical turning point plus a Gaussian tail margin;
    decrease tolerance and refine quadrature to verify wavefunction convergence.
    """
    n_levels = integer(n_levels, 'n_levels', 1)
    k1, k2 = pair(k_fractional, 'k_fractional')
    if not np.isfinite(tolerance) or not 0 < tolerance < 1:
        raise ValueError('tolerance must be in (0,1)')
    x, y = np.asarray(xi1, float), np.asarray(xi2, float)
    shape = np.broadcast_shapes(x.shape, y.shape)
    if x.size == 0 or y.size == 0 or not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError('Coordinates must be finite and nonempty')
    g = geometry
    out = np.zeros((*shape, n_levels, abs(g.p)), complex)
    theta1 = (k1+np.arange(abs(g.p)))/abs(g.p)
    for s in _image_indices(g, n_levels, k2, x, tolerance):
        eta = k2-s*g.sign
        rho = x+eta/g.flux
        oscillator = oscillator_functions(rho/g.lam, n_levels)
        phase = np.exp(2j*np.pi*eta*y+1j*np.pi*g.flux*g.gamma*rho*rho)
        out += (phase[..., None, None]*oscillator[..., :, None]
                *np.exp(2j*np.pi*s*theta1))
    return out/np.sqrt(abs(g.p)*g.area*g.lam)


def folded_occupied_density(solver, k, vectors, xi1, xi2):
    """Sum the q translated probabilities using the separable cylinder orbitals."""
    g = solver.geometry
    folded = abs(g.p)
    coefficients = solver.fock_coefficients(vectors)
    # Sum the folding sectors with exp(+2 pi i s r/|p|) once per residue.
    if folded > 1:
        coefficients = folded*np.fft.ifft(coefficients, axis=1)
    coefficients = coefficients.transpose(1, 0, 2, 3).reshape(folded, solver.max_n_levels, -1)
    x_all = (np.arange(g.q)[:, None]+xi1).ravel()
    density = np.empty((len(x_all), len(xi2)))
    channels = coefficients.shape[-1]
    rows = max(1, 1048576 // max(solver.max_n_levels, len(xi2)*channels))
    for start in range(0, len(x_all), rows):
        strip = slice(start, start+rows)
        x = x_all[strip]
        psi = np.zeros((len(x), len(xi2), channels), complex)
        for s in _image_indices(g, solver.max_n_levels, k[1], x, 1e-13):
            eta = k[1]-s*g.sign
            shifted = x+eta/g.flux
            orbitals = oscillator_functions(shifted/g.lam, solver.max_n_levels)
            projected = orbitals @ coefficients[s % folded]
            phase_x = np.exp(2j*np.pi*s*k[0]/folded+1j*np.pi*g.flux*g.gamma*shifted**2)
            phase_y = np.exp(2j*np.pi*eta*xi2)
            psi += (projected*phase_x[:, None])[:, None, :]*phase_y[None, :, None]
        density[strip] = np.sum(abs(psi)**2, axis=-1)
    return density.reshape(g.q, len(xi1), len(xi2)).sum(axis=0)/(folded*g.area*g.lam)
