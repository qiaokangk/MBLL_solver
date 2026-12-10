"""Sparse text input for independent continuum Hamiltonian blocks."""

from pathlib import Path
import numpy as np


def read_model_blocks(text, n_components, filename):
    rows = ((n, line.split('#', 1)[0].split()) for n, line in enumerate(text.splitlines(), 1))
    rows = ((n, fields) for n, fields in rows if fields)
    line = 0

    def fields(count):
        nonlocal line
        try:
            line, values = next(rows)
        except StopIteration:
            raise ValueError('unexpected end of model file') from None
        if len(values) != count:
            raise ValueError(f'expected {count} fields, found {len(values)}')
        return values

    def indices(a, b):
        i, j = int(a) - 1, int(b) - 1
        if not (0 <= i < n_components and 0 <= j < n_components):
            raise ValueError(f'internal component indices must lie in 1..{n_components}')
        return i, j

    def put(table, key, i, j, value):
        if key not in table:
            table[key] = np.full((n_components, n_components), np.nan + 0j)
        if not np.isnan(table[key][i, j]):
            raise ValueError(f'duplicate matrix element {key}, {i+1}, {j+1}')
        table[key][i, j] = value

    def complex_value(re, im):
        z = complex(float(re), float(im))
        if not np.isfinite(z):
            raise ValueError('nonfinite coefficient')
        return z

    blocks = []
    try:
        channels = int(fields(1)[0])
        if channels < 1:
            raise ValueError('expected at least one independent channel')
        for _ in range(channels):
            frame, order, *counts = fields(5)
            nc, nt, nv = map(int, counts)
            if min(nc, nt, nv) < 0 or order not in ('weyl', 'ordered'):
                raise ValueError('invalid block counts or polynomial ordering')
            centers = np.zeros((n_components, n_components, 2))
            used = set()
            for _ in range(nc):
                a, b, x, y = fields(4)
                i, j = indices(a, b)
                pair = (i, j)
                if pair in used:
                    raise ValueError('duplicate momentum center')
                used.add(pair)
                centers[i, j] = (float(x), float(y))
            terms, potentials = {}, {}
            for _ in range(nt):
                if order == 'weyl':
                    x, y, a, b, re, im = fields(6)
                    key = (int(x), int(y))
                else:
                    word, a, b, re, im = fields(5)
                    key = '' if word == '1' else word
                i, j = indices(a, b)
                put(terms, key, i, j, complex_value(re, im))
            for _ in range(nv):
                x, y, a, b, re, im = fields(6)
                g = (int(x), int(y))
                i, j = indices(a, b)
                z = complex_value(re, im)
                put(potentials, g, i, j, z)
                if g != (0, 0) or i != j:
                    put(potentials, (-g[0], -g[1]), j, i, z.conjugate())
            # The inline schema requires at least one monomial, including T=0.
            if not terms:
                terms[(0, 0) if order == 'weyl' else ''] = np.zeros((n_components, n_components), complex)
            for matrix in (*terms.values(), *potentials.values()):
                matrix[np.isnan(matrix)] = 0
            monomial = 'powers' if order == 'weyl' else 'word'
            kinetic = dict(
                type='polynomial',
                frame=frame,
                ordering=order,
                k0_inv_A=centers,
                terms=[{monomial: k, 'real': v.real, 'imag': v.imag} for k, v in terms.items()],
            )
            potential = dict(
                fourier=[dict(g=k, real_eV=v.real, imag_eV=v.imag) for k, v in potentials.items()]
            )
            blocks.append(dict(kinetic=kinetic, potential=potential))
        extra = next(rows, None)
        if extra:
            line = extra[0]
            raise ValueError('unexpected rows after the declared blocks')
    except ValueError as exc:
        raise ValueError(f'{filename}:{line}: {exc}') from exc
    return blocks


def model_filename(value):
    if (
        not isinstance(value, str)
        or not value.strip()
        or '\\' in value
        or Path(value).suffix != '.dat'
    ):
        raise ValueError('model_file must be a path to a .dat model (relative to the input or absolute)')
    return value
