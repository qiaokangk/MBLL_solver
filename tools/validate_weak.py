"""Recompute isolated-group weak-field coefficients against archived benchmarks."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import tomlkit

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / 'tests' / 'references'


def validate(case, group, out, order, finite):
    source = ROOT / 'cases' / case
    stem = 'weak_' + (group + '_' if group else '')
    reference = json.loads((source / (stem + 'reference.json')).read_text())
    if not 1 <= order <= reference['order']:
        raise ValueError(
            f"{case}/{group} has archived coefficients through order {reference['order']}"
        )
    cfg = tomlkit.parse((source / (stem + 'paper.toml')).read_text())
    # The quick profile supplies the same physical Hamiltonian and limits BLAS threads.
    cfg.update(
        case_input=str(source / 'quick.toml'),
        order=order,
        density_fluxes=[[1, 10]] if finite else [],
        energy_fluxes=[],
        plot=finite,
    )
    folder = out / (case + ('_' + group if group else ''))
    folder.mkdir(parents=True, exist_ok=True)
    local = folder / f'order{order}.toml'
    local.write_text(tomlkit.dumps(cfg))
    subprocess.run(
        [sys.executable, str(ROOT / 'solver.py'), 'weak', str(local), '--out', str(folder)],
        check=True,
    )

    report = {}
    with np.load(folder / 'coefficients.npz') as data:
        end = order + 1
        arrays = (
            ('max_energy_error_eV', data['u_phi_eV'], reference['u_phi_eV'][:end], 2e-9),
            ('max_trace_error', data['tr_phi'], reference['tr_phi'][:end], 1e-6),
            (
                'max_density_pixel_error',
                data['rho_n_dimless'][:, 0, 0],
                reference['density_first_pixel'][:end],
                2e-6,
            ),
        )
        for key, measured, expected, atol in arrays:
            report[key] = float(np.max(abs(measured - expected)))
            np.testing.assert_allclose(measured, expected, atol=atol, rtol=2e-7)
        if order >= 2:
            report['u2_eV'] = float(data['u_phi_eV'][2])
        if case == 'square':
            with np.load(FIXTURES / 'weak_square_coefficients.npz') as fixture:
                expected = fixture['rho_n_dimless'][:end]
                measured = data['rho_n_dimless'][: len(expected)]
                report['highest_full_map_order'] = len(expected) - 1
                report['max_density_coefficient_grid_error'] = float(
                    np.max(abs(measured - expected))
                )
                np.testing.assert_allclose(measured, expected, atol=2e-6, rtol=2e-7)

    if finite:
        with (
            np.load(folder / 'finite_field.npz') as data,
            np.load(FIXTURES / 'weak_square_p1_q10.npz') as fixture,
        ):
            np.testing.assert_array_equal(data['density_pairs'], [fixture['flux_pair']])
            density = data['rho_ll_dimless'][0]
            energy_error = abs(float(data['energy_eV'][0] - fixture['u_eV']))
            rho_rms = float(np.sqrt(np.mean((density - fixture['rho']) ** 2)))
            report.update(
                direct_energy_error_eV=energy_error,
                direct_density_grid_rms=rho_rms,
                direct_charge=float(density.mean()),
                perturbative_density_rms_at_last_order=float(data['rms_err_by_N'][0, -1]),
            )
            np.testing.assert_allclose(density.mean(), 1.0, atol=1e-8, rtol=0)
            np.testing.assert_allclose(
                data['rms_err_by_N'][0], fixture['rms_err_by_N'][:end], atol=3e-6, rtol=0
            )
            if energy_error > 3e-10 or rho_rms > 3e-6:
                raise ValueError(f'Square finite-field reference mismatch at flux 1/10: {report}')
    print(f'{case} {group}', json.dumps(report), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases', nargs='*', help='Examples: square, triangular, mote2/v1')
    parser.add_argument('--out', type=Path, default=Path('out/weak_validation'))
    parser.add_argument(
        '--order', type=int, default=2, help='Highest perturbation order to recompute'
    )
    parser.add_argument(
        '--finite',
        action='store_true',
        help='Compare the archived square density and energy at 1/10',
    )
    args = parser.parse_args()
    cases = args.cases or ['square', 'triangular']
    if args.finite and cases != ['square']:
        parser.error('--finite requires the square case')
    result = {}
    for label in cases:
        case, _, group = label.partition('/')
        result[label] = validate(case, group, args.out.resolve(), args.order, args.finite)
    (args.out / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
