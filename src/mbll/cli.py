"""Public command-line interface."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from filelock import FileLock, Timeout
from threadpoolctl import threadpool_limits


def main(argv=None, *, prog='mbll'):
    parser = argparse.ArgumentParser(prog=prog)
    commands = parser.add_subparsers(dest='command', required=True)
    descriptions = {
        'run': 'Compute continuum bands, spectra and enabled single-case figures',
        'replot': 'Redraw spectrum figures from an archived spectrum.npz and the case input',
        'check': 'Validate the input and print fluxes, basis sizes and meshes',
        'compare': 'Compute the continuum and matched Wannier–Peierls levels',
        'weak': 'Compute the isolated-subspace weak-field expansion and finite-field benchmarks',
        'triangular': 'Compute anisotropic triangular tight-binding spectra from hopping amplitudes',
    }
    for name, description in descriptions.items():
        sub = commands.add_parser(name, help=description)
        sub.add_argument('input', type=Path, help='Path to the case TOML')
        if name != 'check':
            sub.add_argument(
                '--out', type=Path, help='Output directory (default: CASE/out/INPUT_STEM)'
            )
        if name == 'replot':
            sub.add_argument('--archive', type=Path, help='Spectrum NPZ (default: CASE/out/INPUT_STEM/data/spectrum.npz)')
            sub.add_argument('--energy-window', nargs=2, type=float, metavar=('LOW', 'HIGH'),
                             help='Display energy window in eV')
            sub.add_argument('--filling-window', nargs=2, type=float, metavar=('LOW', 'HIGH'),
                             help='Open interval in plotted filling per cell, overriding the Wannier axis limits')
        if name in ('run', 'compare'):
            sub.add_argument(
                '--recompute', action='store_true', help='Ignore existing numerical checkpoints'
            )
    args = parser.parse_args(argv)
    path = args.input.resolve()
    from .config import load_config
    from .workflow import plan, run

    try:
        if args.command == 'check':
            print(json.dumps(plan(load_config(path)), indent=2))
            return
        output = (args.out or path.parent / 'out' / path.stem).resolve()
        output.mkdir(parents=True, exist_ok=True)
        with FileLock(output / '.mbll.lock', timeout=0):
            if args.command == 'replot':
                import numpy as np
                from .plotting import plot_spectrum
                config = load_config(path)
                task = config.spectrum
                if task is None:
                    raise ValueError('Enable [spectrum] in the input to redraw a spectrum archive')
                for bounds in (args.energy_window, args.filling_window):
                    if bounds and not (np.isfinite(bounds).all() and bounds[0] < bounds[1]):
                        raise ValueError('Window endpoints must be finite and strictly increasing')
                if args.energy_window:
                    task = replace(task, plot_window=tuple(args.energy_window),
                                   selection=replace(task.selection, energy_window=tuple(args.energy_window)))
                archive = (args.archive or path.parent / 'out' / path.stem / 'data' / 'spectrum.npz').resolve()
                with np.load(archive, allow_pickle=False) as data:
                    pairs = tuple((int(p), int(q)) for p, q in data['flux_pairs'])
                    task = replace(task, fluxes=pairs)
                    plot_spectrum(replace(config, input_path=output / path.name), task, data,
                                  filling_window=args.filling_window,
                                  archive_config=replace(config, input_path=archive.parent.parent / path.name))
            elif args.command == 'weak':
                from .weak_field import run_weak

                run_weak(path, output)
            elif args.command == 'triangular':
                from .triangular import run_triangular

                run_triangular(path, output)
            else:
                config = load_config(path)
                if args.command == 'compare' and config.comparison is None:
                    raise ValueError('Enable [comparison] and supply at least one Wannier model')
                config = replace(config, input_path=output / path.name)
                run(config, recompute=args.recompute)
                if args.command == 'compare':
                    from .compare import compare

                    with threadpool_limits(limits=config.solver.threads or None):
                        compare(config)
        print(output)
    except Timeout:
        parser.exit(1, f'Another calculation is writing to {output}\n')
    except (ValueError, OSError, ArithmeticError) as error:
        parser.exit(1, f'{parser.prog}: {error}\n')
