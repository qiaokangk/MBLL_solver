"""Projected infinite-oscillator displacement, not exp of a truncated ladder."""
import numpy as np
from scipy.special import gammaln
from .validation import integer, pair


def form_factor(zeta, n_levels):
    """F[bra n', ket n] from Eq. form_factor_laguerre.

    Normalized Laguerre recurrence combines the Gaussian, powers and factorial
    ratio before evaluation, avoiding factorial overflow at large cutoffs.
    """
    n_levels = integer(n_levels, 'n_levels', 1)
    z = complex(zeta)
    if not np.isfinite(z):
        raise ValueError('zeta must be finite')
    if z == 0:
        return np.eye(n_levels, dtype=complex)
    out = np.zeros((n_levels, n_levels), complex)
    # Eq. form_factor_large_transfer_bound. The entire block is below the
    # smallest float64 subnormal here. Check components before squaring z.
    zero_radius = 2*np.sqrt(n_levels-1)+np.sqrt(4*(n_levels-1)+2*746.)
    if max(abs(z.real), abs(z.imag)) > zero_radius or abs(z) > zero_radius:
        return out
    radius = abs(z)
    x = radius*radius
    d = np.arange(n_levels)
    roots = np.sqrt(np.arange(n_levels+1, dtype=float))
    log_two = np.log(2.)
    seed_log = -x/2+d*np.log(radius)-gammaln(d+1)/2
    exponent = np.floor(seed_log/log_two).astype(np.int64)
    radial = np.exp(seed_log-exponent*log_two)
    difference = radial.copy()
    upper_phase = (1j*z/radius)**d
    lower_phase = upper_phase.conj()*np.where(d % 2, -1, 1)
    # Eqs. normalized_laguerre_recurrence and form_factor_exponential_scale.
    # Rescale each diagonal every step. This works even where longdouble has
    # the same exponent range as float64 (including Apple Silicon).
    for m in range(n_levels):
        length = n_levels-m
        _, shift = np.frexp(np.maximum(abs(radial), abs(difference)))
        radial = np.ldexp(radial, -shift)
        difference = np.ldexp(difference, -shift)
        exponent += shift
        value = np.ldexp(radial, exponent)
        out[m, m:] = value*upper_phase[:length]
        out[m:, m] = value*lower_phase[:length]
        denominator = roots[m+1]*roots[m+1:n_levels]
        next_difference = ((m+d[:length-1])*difference[:-1]-x*radial[:-1])/denominator
        radial = roots[m+1]/roots[m+1:n_levels]*radial[:-1]+next_difference
        difference = next_difference
        exponent = exponent[:-1]
    if not np.all(np.isfinite(out)):
        raise ArithmeticError('Form-factor recurrence overflow; reduce cutoff/transfer')
    return out


def guiding_center_entries(geometry, harmonic, k_fractional):
    """Nonzero row and phase for each folded column, Eq. folded_harmonic_phase_argument."""
    if len(harmonic) != 2:
        raise ValueError('Harmonic must be an integer pair')
    m1, m2 = (integer(v, 'harmonic') for v in harmonic)
    k1, k2 = pair(k_fractional, 'k_fractional')
    p, q = geometry.p, geometry.q
    r = np.arange(abs(p))
    theta = 2*np.pi*(m2*(k1+r)/p - m1/geometry.flux*(k2-m2/2))
    return (r+q*m1) % abs(p), np.exp(1j*theta)


def guiding_center_matrix(geometry, harmonic, k_fractional):
    """Dense form of the folded index shift and phase."""
    rows, phases = guiding_center_entries(geometry, harmonic, k_fractional)
    out = np.zeros((len(rows), len(rows)), complex)
    out[rows, np.arange(len(rows))] = phases
    return out


def plane_wave_matrix(geometry, harmonic, k_fractional, n_levels):
    return np.kron(form_factor(geometry.zeta(harmonic), n_levels),
                   guiding_center_matrix(geometry, harmonic, k_fractional))


def cylinder_matrix(geometry, transfer, eta, eta_prime, n_levels, *, atol=1e-12):
    """Oscillator block for a cylinder transfer; delta is a Kronecker delta.

    On the infinite plane this returns the coefficient of the Dirac delta
    at eta_prime=eta+nu2, not an integral-normalized finite matrix.
    """
    nu1, nu2 = pair(transfer, 'transfer')
    if not np.all(np.isfinite([eta, eta_prime])):
        raise ValueError('Cylinder momenta must be finite')
    f = form_factor(geometry.zeta(transfer), n_levels)
    if not np.isclose(eta_prime, eta+nu2, atol=atol, rtol=0):
        return np.zeros_like(f)
    return np.exp(-2j*np.pi*nu1/geometry.flux*(eta+nu2/2))*f


def one_flux_matrix(geometry, transfer, theta, n_levels):
    """Return (reduced target theta, oscillator block), including sewing phase."""
    nu1, nu2 = pair(transfer, 'transfer')
    theta = pair(theta, 'theta')
    if np.any(theta < 0) or np.any(theta >= 1):
        raise ValueError('Source theta must be in [0,1)^2')
    target = (theta+np.array([nu1/abs(geometry.flux),nu2])) % 1
    delta2 = target[1]-theta[1]-nu2
    phase = np.exp(-2j*np.pi*geometry.sign*target[0]*delta2
                   -2j*np.pi*nu1/geometry.flux*(theta[1]+nu2/2))
    return target, phase*form_factor(geometry.zeta(transfer), n_levels)
