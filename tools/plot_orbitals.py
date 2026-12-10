"""Draw the individual home-cell Wannier orbitals used to construct a paper TB input."""

import argparse
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from mbll.plotting import _figure


def plot(source, out, dpi):
    with np.load(source) as data:
        cell = data['cell_A']
        if 'spinors_sqrt_cell_area' in data:
            u, v = data['u'], data['v']
            component = np.abs(data['spinors_sqrt_cell_area'])
        else:
            u = v = data['fractional_axis']
            component = data['component_modulus_sqrt_cell_area']
        centers = data['centers_fractional']
    x, y = (np.stack(np.meshgrid(u, v), axis=-1) @ cell).transpose(2, 0, 1)
    out.mkdir(parents=True, exist_ok=True)
    for i, orbital in enumerate(component):
        fig, ax = _figure()
        im = ax.pcolormesh(x, y, np.sum(orbital**2, axis=0), shading='auto', cmap='magma')
        ax.scatter(*(centers[i] @ cell), marker='+', color='white', s=25)
        ax.set(xlabel='x (Å)', ylabel='y (Å)', aspect='equal')
        fig.colorbar(im, ax=ax, label='Cell area × probability density')
        fig.savefig(out / f'orbital_{i+1}.png', dpi=dpi)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('orbitals', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--dpi', type=int, default=160)
    args = parser.parse_args()
    plot(args.orbitals, args.out or args.orbitals.parent / 'out/orbitals', args.dpi)
