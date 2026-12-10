"""Task dispatch and provenance for continuum solver runs."""
import argparse
from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import time
import numpy as np
import scipy
from .config import load_config, block_dimension
from .band import run_band
from .zero_field_band import run_zero_field_band
from .spectrum import run_spectrum
from .chern_loop import run_chern_loop
from .spectrum_dos import run_spectrum_dos
from .density import run_density
from .perturbative_density import run_perturbative_density
from .perturbative_dos import run_perturbative_dos
from .storage import save_json, save_text
from .geometry import FLUX_QUANTUM_T_A2
from .sampling import mesh_shape
from .plane_wave_basis import circular_plane_waves
from .resume import Resume, SCHEMA


def _save_input(config, data_dir):
    target = data_dir/'input.used.toml'
    if config.model_source is None and config.comparison is None:
        save_text(target, config.input_text)
        return
    from tomlkit import parse, dumps
    document = parse(config.input_text)
    content = config.model_source[1] if config.model_source else ''
    models = config.comparison.models if config.comparison else ()
    model_paths = [os.path.relpath(path, data_dir) for path in models]
    version = hashlib.sha256('\0'.join((config.input_text, content, *model_paths)).encode()).hexdigest()
    snapshot = data_dir/'inputs'/version
    if config.model_source:
        document['model_file'] = 'model.dat'
        save_text(snapshot/'model.dat', content)
    if models:
        document['comparison']['models'] = [os.path.relpath(path, snapshot) for path in models]
    save_text(snapshot/'original.toml', config.input_text)
    save_text(snapshot/target.name, dumps(document))
    with tempfile.TemporaryDirectory(dir=data_dir) as stage:
        link = Path(stage)/'input-link'
        link.symlink_to((snapshot/target.name).relative_to(data_dir))
        os.replace(link, target)


def plan(config):
    jobs = {}
    for name, t in (('band', config.band), ('zero_field_band', config.zero_field_band)):
        if t is not None:
            jobs[name] = dict(p=t.p, q=t.q, n_levels=config.basis.levels(t.p, t.q) if t.p else None,
                             flavor_levels=list(config.basis.flavor_levels(t.p, t.q, config.model.flavors)) if t.p else None,
                             basis_type='fock' if t.p else 'plane_wave',
                             n_k=t.n_k, k_points=(len(t.vertices)-1)*t.n_k)
            if t.p == 0:
                jobs[name].update(plane_wave_cutoff=t.zero_field_cutoff,
                                 dimension=config.model.flavors*len(circular_plane_waves(
                                     config.model.lattice, t.zero_field_cutoff)[0]))
    if config.spectrum is not None:
        jobs['spectrum'] = dict(flux_mode=config.spectrum.flux_mode, flux_pairs=[list(f) for f in config.spectrum.fluxes],
            candidate_flux_count=config.spectrum.candidate_count,
            max_flux_step=config.spectrum.max_flux_step,
            zero_field_cutoff=config.spectrum.zero_field_cutoff,
            dimensions=list(config.spectrum.dimensions),
            ranges=config.spectrum.ranges,
            gap_chern=(asdict(config.spectrum.gap_chern) if config.spectrum.gap_chern else None),
            wannier=config.spectrum.gap_threshold is not None,
            electron_filling_axis=config.spectrum.electron_filling_axis,
            wannier_density_plot=(asdict(config.spectrum.wannier_density_plot)
                                  if config.spectrum.wannier_density_plot is not None else None),
            density_reference=config.spectrum.density_reference if config.spectrum.gap_threshold is not None else None,
            basis_type=['fock' if p else 'plane_wave' for p, q in config.spectrum.fluxes],
            n_levels=[config.basis.levels(p, q) if p else None for p, q in config.spectrum.fluxes],
            flavor_levels=[list(config.basis.flavor_levels(p, q, config.model.flavors)) if p else None
                           for p, q in config.spectrum.fluxes],
            k_mesh=[list(dict(config.spectrum.mesh_overrides).get((p,q),mesh_shape(q, config.spectrum.k_mesh, config.spectrum.k_mesh_min)))
                    for p, q in config.spectrum.fluxes])
        if config.spectrum.dos is not None:
            jobs['spectrum_dos'] = dict(asdict(config.spectrum.dos), kernel='gaussian',
                flux_count=len(config.spectrum.fluxes), normalization='per primitive cell')
        if config.spectrum.chern_loop:
            jobs['chern_loop'] = dict(mesh_domain='full (b1/q,b2)', points=[
                dict(**asdict(pt), block_dimensions=[block_dimension(b.model, b.basis, pt.p, pt.q,
                     config.spectrum.zero_field_cutoff) for b in config.external_flavors])
                for pt in config.spectrum.chern_loop], selection=asdict(config.spectrum.selection))
    if config.lattice_plot is not None:
        jobs['lattice_plot'] = dict(p=config.lattice_plot.p, q=config.lattice_plot.q)
    if config.density is not None:
        task = config.density
        if task.needs_exact:
            jobs['density'] = dict(asdict(task), basis_type='fock' if task.p else 'plane_wave',
                full_mbz_points=task.q*task.k_mesh[0]*task.k_mesh[1],
                block_dimensions=[block_dimension(b.model, b.basis, task.p, task.q, task.zero_field_cutoff)
                                  for b in config.external_flavors])
            jobs['density'].pop('perturbation')
        weak = task.perturbation
        if weak is not None:
            jobs[weak.task_name] = dict(asdict(weak), p=task.p, q=task.q, filling=task.filling,
                grid_size=list(task.grid_size), basis_type='plane_wave',
                block_dimensions=[block_dimension(b.model, b.basis, 0, 1, weak.cutoff)
                                  for b in config.external_flavors])
    if config.dos is not None:
        t = config.dos
        jobs['dos'] = dict(asdict(t), basis_type='plane_wave', primitive_band=1,
                          dimension=block_dimension(config.model, config.basis, 0, 1, t.cutoff))
    if len(config.external_flavors) > 1:
        for name in ('band', 'zero_field_band', 'spectrum'):
            if name not in jobs:
                continue
            task = getattr(config, name)
            fluxes = task.fluxes if name == 'spectrum' else [(task.p, task.q)]
            blocks = [dict(label=b.label, color=b.color, dimensions=[
                block_dimension(b.model, b.basis, p, q, task.zero_field_cutoff) for p, q in fluxes])
                for b in config.external_flavors]
            for settings, b in zip(blocks, config.external_flavors):
                settings['flavor_levels'] = [list(b.basis.flavor_levels(p, q, b.model.flavors)) if p else None
                                              for p, q in fluxes]
            jobs[name].pop('flavor_levels', None)
            jobs[name]['external_flavors'] = blocks
            jobs[name]['total_dimensions'] = [sum(dims) for dims in zip(*(b['dimensions'] for b in blocks))]
            if name != 'spectrum':
                jobs[name]['dimension'] = jobs[name]['total_dimensions'][0]
    return jobs


def _density_increment_figures(config, resume):
    """Render corrections from the archived signed terms independently of the eigensolvers."""
    from .plotting import plot_density_increments
    task = config.density
    name = 'density_increments'
    path = config.input_path.parent/'data'/f'{task.perturbation.task_name}.npz'
    with np.load(path, allow_pickle=False) as data:
        signature = resume.view_signature(name, dict(grid=str(data['calculation_signature']),
                                          x=task.plot_x_window_A, y=task.plot_y_window_A))
        previous = resume.previous_view(name, signature)
        if previous is not None:
            return previous[0]
        steps = data['rho_terms_per_A2'][1:]
    resume.begin_view(name)
    paths = plot_density_increments(config, task, steps)
    resume.finish_view(name, signature, paths, {})
    return paths


def run(config, *, recompute=False):
    directory = config.input_path.parent
    data_dir = directory/'data'
    data_dir.mkdir(parents=True, exist_ok=True)
    resume = Resume(config, force=recompute)
    exact_density = config.density if config.density is not None and config.density.needs_exact else None
    weak = config.density and config.density.perturbation
    uses_fock = any(task is not None and task.p for task in (config.band, exact_density)) or (
        config.spectrum is not None and (any(p for p, q in config.spectrum.fluxes)
                                         or any(pt.p for pt in config.spectrum.chern_loop)))
    metadata = dict(status='running', started_utc=datetime.now(timezone.utc).isoformat(),
                    input_path=(config.source_path or config.input_path).name,
                    python=sys.executable, python_version=sys.version, numpy=np.__version__, scipy=scipy.__version__,
                    units=dict(length='Angstrom', energy='eV'),
                    basis_type='fock' if uses_fock else 'plane_wave',
                    basis_policy=('kinetic energy window' if config.basis.energy_window else
                                  'max(minimum, ceil(flux_scale*q/abs(p)))' if uses_fock
                                  else 'circular zero-field plane-wave cutoff'),
                    boundary_plans=config.basis.boundary_plans,
                    external_flavors=[dict(label=b.label, color=b.color, kinetic_probes=b.basis.probe_results, boundary_plans=b.basis.boundary_plans)
                                      for b in config.external_flavors],
                    threads=config.solver.threads,
                    max_dimension=config.solver.max_dimension,
                    plan=plan(config), results={}, outputs=[], resume_schema=SCHEMA,
                    parameter_changes=resume.changes, resume_events=resume.events)
    if config.model_source is not None:
        metadata['model_file'] = dict(name=config.model_source[0])
    started = time.perf_counter()
    paths = []
    with (data_dir/'run.log').open('w', encoding='utf-8', buffering=1) as log:
        def emit(message):
            print(message, flush=True)
            log.write(str(message)+'\n')
        emit(f'Model: {config.model.name}')
        emit(f'Input: {config.input_path}')
        emit(f'Python: {sys.executable}')
        emit(f'Enabled tasks: {", ".join(metadata["plan"])}')
        emit('Threads: library defaults (0)' if config.solver.threads == 0 else f'Threads: {config.solver.threads}')
        emit(f'Maximum Hamiltonian dimension: {config.solver.max_dimension}')
        if uses_fock:
            emit('Nonzero-field basis: FOCK')
        for block in config.external_flavors:
            for sign, boundary in block.basis.boundary_plans.items():
                label = f'{block.label}, ' if len(config.external_flavors) > 1 else ''
                emit(f'Fock boundary matching: {label}sign={sign:+d}, {boundary["method"]}, '
                     f'flavor offsets={list(boundary["offsets"])}')
                for attempt in boundary['attempts']:
                    emit(f'  Kinetic probe: N={attempt["probe_levels"]}, '
                         f'edge states={attempt["edge_states"]}, maximum boundary weight={attempt["maximum_weight"]:.3e}')
        try:
            resume.announce(emit)
            resume.migrate_legacy(emit)
            resume.retain_latest(emit)
            save_json(data_dir/'run.json', metadata)
            _save_input(config, data_dir)
            context = nullcontext()
            if config.solver.threads > 0:
                from threadpoolctl import threadpool_limits
                context = threadpool_limits(limits=config.solver.threads)
            with context:
                if config.lattice_plot is not None:
                    task = config.lattice_plot
                    lattice = config.model.lattice
                    geometry = dict(a1_A=lattice.a1.tolist(), a2_A=lattice.a2.tolist(),
                                    chemical_area_A2=lattice.area, p=task.p, q=task.q,
                                    field_T=task.p/task.q*FLUX_QUANTUM_T_A2/lattice.area,
                                    chemical_reciprocal_inv_A=lattice.reciprocal.tolist(),
                                    magnetic_reciprocal_inv_A=lattice.magnetic_reciprocal(task.q).tolist())
                    view = resume.view_signature('lattice_plot', geometry)
                    previous = resume.previous_view('lattice_plot', view)
                    if previous is not None:
                        outputs = previous[0]
                        emit('Reuse lattice diagrams: parameters unchanged')
                    else:
                        resume.begin_view('lattice_plot')
                        outputs = [save_json(data_dir/'lattice.json', geometry)]
                        if config.plot.enabled:
                            from .plotting import plot_cells
                            outputs.extend(plot_cells(config, task))
                        resume.finish_view('lattice_plot', view, outputs, geometry)
                    paths.extend(outputs)
                    metadata['results']['lattice_plot'] = geometry
                for name, task, execute in (('band', config.band, run_band),
                                             ('zero_field_band', config.zero_field_band, run_zero_field_band),
                                             ('density', exact_density, run_density),
                                             (weak.task_name if weak else 'density_perturbation', weak, run_perturbative_density),
                                             ('dos', config.dos, run_perturbative_dos),
                                             ('spectrum', config.spectrum, run_spectrum),
                                             ('chern_loop', config.spectrum if config.spectrum and
                                              config.spectrum.chern_loop else None, run_chern_loop),
                                             ('spectrum_dos', config.spectrum and config.spectrum.dos, run_spectrum_dos)):
                    if task is not None:
                        outputs, info = execute(config, emit, resume=resume)
                        if weak is not None and name == weak.task_name and config.plot.enabled:
                            outputs.extend(_density_increment_figures(config, resume))
                        paths.extend(outputs)
                        metadata['results'][name] = info
                        metadata['outputs'] = [str(p.relative_to(directory)) for p in paths]
                        save_json(data_dir/'run.json', metadata)
            metadata['status'] = 'completed'
        except (Exception, KeyboardInterrupt) as exc:
            metadata['status'] = 'failed'
            metadata['error'] = f'{type(exc).__name__}: {exc}'
            emit(f'Failed: {exc}')
            raise
        finally:
            metadata['elapsed_s'] = time.perf_counter()-started
            metadata['resume'] = dict(
                reused_grids=sum(e['action'] == 'reuse' for e in resume.events),
                calculated_grids=sum(e['action'] == 'calculate' for e in resume.events))
            metadata['outputs'] = [str(p.relative_to(directory)) for p in paths]
            save_json(data_dir/'run.json', metadata)
        for path in paths:
            emit(f'Output {os.path.relpath(path)}')
        emit(f'Resume summary: {metadata["resume"]["reused_grids"]} grids reused, '
             f'{metadata["resume"]["calculated_grids"]} grids calculated')
        emit(f'Completed in {metadata["elapsed_s"]:.2f} s')
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description='Standalone oblique Bloch-LL calculations from a case TOML.')
    parser.add_argument('input', type=Path, nargs='?', default=Path('input.toml'),
                        help='TOML path (default: ./input.toml). Output stays beside this file.')
    parser.add_argument('--check', action='store_true', help='Validate active input tables and print tasks without calculating')
    parser.add_argument('--recompute', action='store_true', help='Recalculate enabled tasks even when numerical checkpoints exist')
    args = parser.parse_args(argv)
    try:
        config = load_config(args.input)
        if args.check:
            import json
            print(json.dumps(plan(config), indent=2))
        else:
            run(config, recompute=args.recompute)
        return 0
    except KeyboardInterrupt:
        print('Interrupted', file=sys.stderr)
        return 130
    except (ValueError, OSError, ArithmeticError, ImportError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 1
