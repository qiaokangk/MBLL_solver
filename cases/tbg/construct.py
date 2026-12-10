"""Build the paper's ten-band and two-band clover Wannier Hamiltonians."""

import argparse
from pathlib import Path
import sys
import tomllib
import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from mbll.config import load_config
from mbll.storage import save_text
from mbll.tb.projection import export_w90, hopping_distances
from construction.ten import build_symmetric
from construction.clover import build as build_clover


def build(profile, choice, out):
    with profile.open('rb') as stream:
        opts = tomllib.load(stream)
    cfg = load_config(profile.parent / opts['case_input'])
    cell = np.array([cfg.model.a1, cfg.model.a2])
    for name in ('ten_sym', 'clover') if choice == 'both' else (choice,):
        folder = out / name
        if name == 'ten_sym':
            build_symmetric(
                cfg, opts, folder, opts['edge_width_eV'], opts['mesh'], opts['refit_width_eV']
            )
            radius = opts['hopping_cutoff_a']
        else:
            build_clover(cfg, opts, opts['clover_mesh'], opts['clover_iterations'], folder)
            radius = opts['clover_radius']
        with np.load(folder / 'centers.npz') as data:
            centers = data['centers_fractional']
        with np.load(folder / 'uncut.npz') as data:
            shifts, hopping = data['shifts'], data['hopping']
        cut = np.where(hopping_distances(shifts, centers, cell) <= radius + 1e-9, hopping, 0.0)
        keep = np.any(abs(cut) > 1e-12, axis=(1, 2))
        export_w90(folder, cell, centers, shifts[keep], cut[keep])
        save_text(folder / 'model.toml', f'name = "{name}"\n[wannier90]\ntag = "wannier"\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', type=Path)
    p.add_argument('--model', choices=('both', 'ten_sym', 'clover'), default='both')
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    file = args.input.resolve()
    with threadpool_limits(1):
        build(file, args.model, args.out or file.parent / 'out' / file.stem)
