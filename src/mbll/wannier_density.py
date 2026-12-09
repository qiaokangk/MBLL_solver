"""Gaussian rendering of sampled Wannier gap weights."""
import numpy as np


def gaussian_gap_density(gaps, flux_limits, density_limits, spread, grid_size):
    """Sum gap-weighted Gaussians on pixel centers and normalize the peak to one.

    Axis order is (flux, filling). Each spread is a standard deviation as a
    fraction of that axis span. Kernels extend to five standard deviations.
    The returned image has shape (filling pixels, flux pixels).
    """
    nx, ny = grid_size
    x0, x1 = flux_limits
    y0, y1 = density_limits
    x = x0+(np.arange(nx)+.5)*(x1-x0)/nx
    y = y0+(np.arange(ny)+.5)*(y1-y0)/ny
    sx, sy = spread[0]*(x1-x0), spread[1]*(y1-y0)
    # Include both cutoff edges consistently when a pixel lies at five sigma.
    tolerance = 16*np.finfo(float).eps
    tx = tolerance*max(abs(x0), abs(x1), x1-x0)
    ty = tolerance*max(abs(y0), abs(y1), y1-y0)
    intensity = np.zeros((ny, nx))
    for gap in gaps:
        flux, filling, weight = gap[0]/gap[1], gap[3], gap[6]
        ix0, ix1 = np.searchsorted(x, [flux-5*sx-tx, flux+5*sx+tx])
        iy0, iy1 = np.searchsorted(y, [filling-5*sy-ty, filling+5*sy+ty])
        gx = np.exp(-.5*((x[ix0:ix1]-flux)/sx)**2)
        gy = np.exp(-.5*((y[iy0:iy1]-filling)/sy)**2)
        intensity[iy0:iy1, ix0:ix1] += weight*gy[:, None]*gx[None, :]
    peak = intensity.max()
    if peak > 0:
        intensity /= peak
    return intensity
