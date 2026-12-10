"""Construct isolated scalar, valence or SnSe2 Kramers-pair Wannier models."""

import argparse
from pathlib import Path
import sys
import tomllib
import numpy as np
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from mbll.config import load_config
from mbll.storage import save_npz, save_text
from mbll.tb.kramers_pair import local_doublet, trials, home_orbitals
from mbll.tb.links import frame_positions
from mbll.tb.projection import (
    _harmonic_gaussians,
    fractional_centers,
    real_space,
    fourier,
    hopping_distances,
    export_w90,
)
from mbll.zero_field import PlaneWaveModel


def build(config, opts, out):
    kind = opts['projection']
    if kind not in ('scalar', 'valence', 'kramers_pair'):
        raise ValueError('TBG uses cases/tbg/construct.py for its two symmetry-adapted frames')
    pw = PlaneWaveModel(config.model, opts['plane_wave_cutoff'])
    sites = np.array(opts['centers'])
    cell = np.array([config.model.a1, config.model.a2])
    a = np.linalg.norm(cell[0])
    reciprocal = pw.geometry.reciprocal
    m = opts['mesh']
    if m < 3 or m % 2 == 0:
        raise ValueError('Use an odd construction mesh of at least three')
    freq = np.fft.fftfreq(m)
    points = np.stack(np.meshgrid(freq, freq, indexing='ij'), axis=-1).reshape(-1, 2)
    n = 2 if kind == 'kramers_pair' else len(sites)
    if kind == 'scalar':
        widths = _harmonic_gaussians(config.model, sites)
    else:
        kappa = fractional_centers(config)
        if kind == 'kramers_pair':
            spinors = local_doublet(config.model, kappa, sites[0])
        else:
            spinors = []
            for site in sites:
                potential = sum(
                    v * np.exp(2j * np.pi * (np.dot(g, site)))
                    for g, v in config.model.potential.coefficients.items()
                )
                spin = np.linalg.eigh(potential)[1][:, -1]
                spinors.append(spin * np.exp(-1j * np.angle(spin[np.argmax(abs(spin))])))
    frame = np.empty((len(points), len(pw.indices), pw.n_components, n), complex)
    hgrid = np.empty((len(points), n, n), complex)
    inds = (pw.dimension - n, pw.dimension - 1) if kind == 'valence' else (0, n - 1)
    minimum = 1.0
    for i, k in enumerate(points):
        mom = pw.indices + k
        phase = np.exp(-2j * np.pi * mom @ sites.T)
        if kind == 'scalar':
            cart = mom @ reciprocal.T
            trial = phase * np.exp(-0.5 * np.einsum('gi,aij,gj->ga', cart, widths, cart))
        elif kind == 'kramers_pair':
            trial = trials(pw, k, kappa, spinors, a, sites[0], np.array(opts['width_a']))[:, :n]
        else:
            cart = (mom[:, None, :] - kappa) @ reciprocal.T
            env = np.exp(-0.5 * (opts['width_a'] * a) ** 2 * (cart**2).sum(axis=-1))
            trial = (env[:, :, None] * phase[:, None, :] * np.asarray(spinors).T).reshape(-1, n)
        trial /= np.linalg.norm(trial, axis=0)
        e, v = eigh(pw.hamiltonian(k), subset_by_index=inds, check_finite=False)
        u, s, vh = np.linalg.svd(v.conj().T @ trial, full_matrices=False)
        minimum = min(minimum, s[-1])
        if s[-1] < 1e-9:
            raise ValueError(f'Rank-deficient trial projection at momentum {k}')
        w = u @ vh
        frame[i] = (v @ w).reshape(len(pw.indices), pw.n_components, n)
        hgrid[i] = w.conj().T @ (e[:, None] * w)
    if kind == 'kramers_pair':
        density = home_orbitals(frame, pw.indices, points, m, cell, sites[0])
    else:
        density = real_space(frame, pw.indices, points, m, sites, cell)
    _, position = frame_positions(frame, pw.indices, points, m, cell)
    centers = position['centers_fractional']
    shifts, hopping = fourier(hgrid.reshape(m, m, n, n))
    mask = hopping_distances(shifts, centers, cell) <= opts['hopping_cutoff_a'] + 1e-9
    cut = np.where(mask, hopping, 0)
    active = np.any(abs(cut) > 1e-12, axis=(1, 2))
    export_w90(out, cell, centers, shifts[active], cut[active])
    save_npz(out / 'orbitals.npz', **density, cell_A=cell, trial_centers=sites)
    save_npz(
        out / 'fit.npz',
        shifts=shifts,
        hopping_eV=hopping,
        keep=mask,
        centers_fractional=centers,
        sigma_min=minimum,
    )
    save_text(
        out / 'model.toml',
        'name = "projected"\n[wannier90]\ntag = "wannier"\nhopping_tolerance = 1e-12\n',
    )
    print(
        f'{kind}: {n} orbitals, {len(shifts[active])} translations, minimum singular value {minimum:.6g}'
    )


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', type=Path)
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    file = args.input.resolve()
    with file.open('rb') as f:
        options = tomllib.load(f)
    with threadpool_limits(1):
        build(
            load_config(file.parent / options['case_input']),
            options,
            args.out or file.parent / 'out' / file.stem,
        )
