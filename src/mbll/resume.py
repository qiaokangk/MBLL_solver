"""Parameter-aware reuse of the latest calculation and per-flux checkpoints."""
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import tomllib
import numpy as np
from .config import load_config
from .sampling import magnetic_mesh, mesh_shape, parse_path, sample_path
from .storage import save_npz, save_json
from .validation import LEGACY_INPUT_KEYS


SCHEMA = 1
COMMON_SOURCES = ('continuum.py', 'geometry.py', 'solver.py', 'calculation.py', 'sampling.py')
MAGNETIC_SOURCES = ('model.py', 'kinetic.py', 'energy_cutoff.py', 'boundary.py', 'fock_basis.py', 'form_factors.py')
ZERO_SOURCES = ('zero_field.py', 'plane_wave_basis.py')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def source_hashes():
    return {f'src/{p.name}': hashlib.sha256(p.read_bytes()).hexdigest()
            for p in Path(__file__).parent.glob('*.py')}


def _matrix(a):
    a = np.asarray(a, complex)
    return [np.where(a.real == 0, 0., a.real).tolist(),
            np.where(a.imag == 0, 0., a.imag).tolist()]


def model_signature(model):
    return digest(dict(a1=np.asarray(model.a1, float).tolist(), a2=np.asarray(model.a2, float).tolist(),
        flavors=model.flavors, frame=model.kinetic.frame,
        kinetic=[(t.word, _matrix(t.coefficient)) for t in sorted(model.kinetic.terms, key=lambda t: t.word)],
        potential=[(g, _matrix(v)) for g, v in sorted(model.potential.coefficients.items()) if np.any(v)]))


def calculation_signature(config, kind, p, q, points, sources, *, cutoff=None, n_levels=None):
    names = COMMON_SOURCES + (MAGNETIC_SOURCES if p else ZERO_SOURCES)
    signature = dict(schema=SCHEMA, kind=kind, model=model_signature(config.model), p=p, q=q,
                     points=np.asarray(points, float).tolist(),
                     sources={name: sources.get('src/'+name) for name in names})
    if p:
        signature.update(basis='fock',
            n_levels=config.basis.levels(p, q) if n_levels is None else n_levels,
            flavor_levels=list(config.basis.flavor_levels(p, q, config.model.flavors, n_levels=n_levels)),
            boundary_filter=asdict(config.basis.boundary_filter) if config.basis.boundary_filter else None)
    else:
        signature.update(basis='plane_wave', cutoff=float(cutoff))
    return signature


def _flatten(value, prefix=''):
    if isinstance(value, dict):
        aliases = LEGACY_INPUT_KEYS.get(prefix or 'root', {})
        flattened = {}
        for name, child in value.items():
            key = aliases.get(name, name)
            flattened.update(_flatten(child, f'{prefix}.{key}' if prefix else key))
        return flattened
    if isinstance(value, list):
        return {k: v for i, child in enumerate(value)
                for k, v in _flatten(child, f'{prefix}[{i}]').items()}
    return {prefix: value}


def parameter_changes(previous_text, current_text):
    previous = tomllib.loads(previous_text) if previous_text is not None else {}
    current = tomllib.loads(current_text)
    old, new = _flatten(previous), _flatten(current)
    changes = []
    for key in sorted(old.keys() | new.keys()):
        if key in old and key in new and old[key] == new[key]:
            continue
        parent = key.split('.')[0]
        table = current.get(parent, {})
        if isinstance(table, dict) and table.get('enabled') is False and not key.endswith('.enabled'):
            effect = 'ignored while module is disabled'
        elif key.startswith('channel[') and key.endswith(('.color', '.label')):
            effect = 'update channel metadata and figures'
        elif (key in ('name', 'spectrum.gap_chern.max_abs_chern',
                    'spectrum.gap_chern.fill_alpha', 'spectrum.gap_chern.fill_unassigned',
                    'spectrum.gap_chern.cutoff_pixels')
              or key.startswith(('plot.', 'density.plot_x_window_A', 'density.plot_y_window_A'))
              or 'plot_energy_window_eV' in key):
            effect = 'figures only'
        elif key in ('spectrum.wannier.gap_threshold_eV', 'spectrum.gap_chern.gap_threshold_eV'):
            effect = 'legacy input, all positive gaps retained'
        elif key.startswith('solver.'):
            effect = 'execution settings only'
        elif (key.startswith('basis.boundary_filter.') and not key.endswith('.enabled') and
              not current.get('basis', {}).get('boundary_filter', {}).get('enabled', False)):
            effect = 'ignored while boundary matching is disabled'
        elif (key.startswith('basis.boundary_filter.') and
              key.split('.')[-1].split('[')[0] not in ('enabled', 'method') and
              current.get('basis', {}).get('boundary_filter', {}).get('method', 'analytic') == 'analytic'):
            effect = 'ignored by analytic boundary matching'
        elif key.startswith('basis.boundary_filter.'):
            effect = 'recalculate affected Fock Hamiltonians'
        elif (key.startswith('spectrum.wannier.') and key != 'spectrum.wannier.enabled' and
              not current.get('spectrum', {}).get('wannier', {}).get('enabled', False)):
            effect = 'ignored while Wannier diagrams are disabled'
        elif key.startswith('spectrum.wannier.density_plot.'):
            active = current.get('spectrum', {}).get('wannier', {}).get('density_plot', {}).get('enabled', False)
            effect = ('ignored while the Wannier density plot is disabled'
                      if not active and not key.endswith('.enabled') else 'figures only')
        elif key.startswith('spectrum.wannier.electron_filling_axis['):
            effect = 'figures only'
        elif key.startswith('spectrum.chern_loop.'):
            effect = 'update determinant loops at the requested fluxes and full-zone meshes'
        elif key.startswith('spectrum.dos.'):
            effect = 'update the flux-scan DOS from sampled eigenvalues and optional zero-field residues'
        elif key.startswith(('spectrum.wannier.', 'spectrum.ranges.', 'spectrum.gap_chern.', 'spectrum.energy_window_eV')):
            effect = 'postprocess saved eigenvalues and band extrema'
        elif any(token in key for token in ('n_bands', 'bands_per_cell', 'energy_window_eV')):
            effect = 'select saved states, calculate only if coverage is insufficient'
        elif key.startswith(('spectrum.flux', 'spectrum.q_max', 'spectrum.include_zero', 'spectrum.max_flux_step')):
            effect = 'reschedule fluxes, reuse matching flux checkpoints'
        elif key.startswith(('basis.', 'spectrum.k_mesh', 'spectrum.zero_field_cutoff')):
            effect = 'reuse matching checkpoints, calculate missing effective bases or meshes'
        elif key.endswith('.enabled'):
            effect = 'enable or disable task, retain completed checkpoints'
        elif parent in ('band', 'zero_field_band'):
            effect = 'path calculation or labels, reuse if sampled coordinates match'
            if (key.endswith('.k_path') and key in old and key in new and
                    previous.get(parent, {}).get('enabled', False)):
                if np.array_equal(parse_path(old[key])[1], parse_path(new[key])[1]):
                    effect = 'path labels only'
        elif parent == 'lattice_plot':
            effect = 'cell diagrams only'
        elif key.startswith('density.perturbation.'):
            effect = 'update the weak-field density comparison'
        elif parent == 'density':
            effect = 'recalculate the occupied real-space density'
        else:
            effect = 'recalculate affected Hamiltonians'
        changes.append(dict(parameter=key, previous=old.get(key), current=new.get(key), effect=effect))
    return changes


def can_reuse(arrays, meta, selection, q):
    """Check actual state coverage, independently of display windows."""
    coverage, dimension = meta['coverage'], meta['info']['dimension']
    count = selection.count(q, dimension=dimension)
    count = dimension if count is None else count
    available = coverage.get('count')
    return available is not None and available >= count and meta['global_ranks']


def selected_diagnostics(info, weights, visible):
    info = deepcopy(info)
    info.update(minimum_states_per_k=int(visible.sum(axis=1).min()),
                maximum_states_per_k=int(visible.sum(axis=1).max()),
                maximum_boundary_weight=float(np.max(weights[visible], initial=0.)))
    return info


class Resume:
    def __init__(self, config, *, force=False):
        self.config, self.force = config, force
        self.directory = config.input_path.parent/'data'
        self.sources = source_hashes()
        old_input = self.directory/'input.used.toml'
        archived_input = old_input.resolve()
        original = archived_input.with_name('original.toml')
        self.previous_text = ((original if original.exists() and old_input.is_symlink() else old_input).read_text()
                              if old_input.exists() else None)
        self.changes = parameter_changes(self.previous_text, config.input_text)
        if self.previous_text and config.model_source is not None:
            name, content = config.model_source
            if tomllib.loads(self.previous_text).get('model_file') == name:
                archived = archived_input.parent/tomllib.loads(archived_input.read_text())['model_file']
                if archived.is_file() and archived.read_bytes() != content.encode():
                    self.changes.append(dict(parameter='model_file', file=name,
                        effect='recalculate changed model blocks'))
        state = self.directory/'resume.json'
        self.state = json.loads(state.read_text()) if state.exists() else dict(schema=SCHEMA, tasks={})
        self.events = []

    def announce(self, emit):
        if self.previous_text is None:
            emit('Resume: no previous input snapshot')
        elif not self.changes:
            emit('Resume: no input parameter changes (comments and formatting ignored)')
        else:
            emit(f'Resume: {len(self.changes)} parameter changes')
            for change in self.changes:
                if 'file' in change:
                    emit(f'  Model parameters changed in {change["file"]}')
                else:
                    emit(f'  {change["parameter"]}: {json.dumps(change["previous"])} -> '
                         f'{json.dumps(change["current"])}; {change["effect"]}')
        if self.force:
            emit('Resume: --recompute requested, bypassing numerical checkpoints')

    def signature(self, kind, p, q, points, *, cutoff=None, n_levels=None, config=None):
        return calculation_signature(config or self.config, kind, p, q, points, self.sources,
                                     cutoff=cutoff, n_levels=n_levels)

    def path(self, signature):
        return self.directory/'cache'/f'{signature["kind"]}_p{signature["p"]}_q{signature["q"]}_{digest(signature)[:24]}.npz'

    def checkpoint_description(self, signature, info):
        basis = 'PW' if signature['p'] == 0 else info['basis_type'].upper()
        details = [f'basis={basis}', f'dimension={info["dimension"]}']
        if 'n_levels' in info:
            details.append(f'N_Fock={info["n_levels"]}')
        if 'flavor_levels' in info:
            details.append(f'flavor levels={info["flavor_levels"]}')
        path = self.path(signature).relative_to(self.config.input_path.parent)
        return ', '.join([*details, f'cache={path}'])

    def _task_signatures(self, config, name):
        task = getattr(config, name)
        if task is None:
            return []
        if name == 'spectrum':
            return [self.signature('spectrum', p, q,
                magnetic_mesh(q, mesh_shape(q, task.k_mesh, task.k_mesh_min)),
                cutoff=task.zero_field_cutoff, config=b) for p, q in task.fluxes for b in config.block_configs()]
        points, _, _ = sample_path(task.vertices,
            config.model.lattice.spectral_reciprocal(task.q), task.n_k)
        return [self.signature('band', task.p, task.q, points,
            cutoff=task.zero_field_cutoff, n_levels=n, config=b)
            for n in (None, *task.convergence_levels) for b in config.block_configs()]

    def _prune_checkpoints(self, emit):
        keep = {path for paths in self.state['checkpoints'].values() for path in paths}
        removed = 0
        for path in (self.directory/'cache').glob('*.npz'):
            if path.name not in keep:
                path.unlink()
                removed += 1
        if removed:
            emit(f'Resume: removed {removed} obsolete checkpoints from data/cache')

    def retain_latest(self, emit):
        """Migrate historical caches to one latest checkpoint set per task."""
        if 'checkpoints' not in self.state:
            manifest = self.directory/'run.json'
            previous = json.loads(manifest.read_text()) if manifest.exists() else {}
            executed = set(previous.get('results', {}))
            executed.update(e['task'] for e in previous.get('resume_events', []))
            checkpoints = {}
            for name in ('band', 'zero_field_band', 'spectrum'):
                text = self.state['tasks'].get(name, {}).get('input_text')
                if name in executed:
                    text = self.previous_text
                if text is None:
                    continue
                try:
                    if 'model_file' in tomllib.loads(text):
                        if text != self.previous_text:
                            continue
                        config = load_config(self.directory/'input.used.toml')
                    else:
                        config = load_config(self.config.input_path, input_text=text)
                except (ValueError, OSError):
                    continue
                checkpoints[name] = sorted({self.path(s).name for s in self._task_signatures(config, name)})
            self.state['checkpoints'] = checkpoints
            save_json(self.directory/'resume.json', self.state)
        self._prune_checkpoints(emit)

    def prepare(self, name, signatures, emit):
        """Retain only this task's current grids, including unfinished grids."""
        paths = sorted({self.path(s).name for s in signatures})
        if self.state['checkpoints'].get(name) != paths:
            self.state['checkpoints'][name] = paths
            self.state['tasks'].pop(name, None)
            # Record the new set before deletion or computation. A restart
            # must continue this set even if the first changed grid failed.
            save_json(self.directory/'resume.json', self.state)
        self._prune_checkpoints(emit)

    def load(self, signature, selection, q):
        if self.force:
            return None
        path = self.path(signature)
        if not path.exists():
            return None
        with np.load(path, allow_pickle=False) as archive:
            meta = json.loads(str(archive['cache_metadata']))
            arrays = {key: archive[key] for key in archive.files if key != 'cache_metadata'}
        if meta['signature'] != signature or not can_reuse(arrays, meta, selection, q):
            return None
        return arrays, meta

    def save(self, signature, arrays, info, selection, *, global_ranks=True, **extra):
        coverage = (dict(window=list(selection.energy_window)) if selection.energy_window is not None
                    else dict(count=arrays['energy_eV'].shape[1]))
        meta = dict(signature=signature, input_text=self.config.input_text,
                    coverage=coverage, global_ranks=global_ranks, info=info, **extra)
        save_npz(self.path(signature), **arrays, cache_metadata=json.dumps(meta, allow_nan=False))
        return arrays, meta

    def event(self, task, p, q, reused, *, n_levels=None, block_id=None):
        event = dict(task=task, p=p, q=q, action='reuse' if reused else 'calculate', n_levels=n_levels)
        if block_id is not None and len(self.config.external_flavors) > 1:
            event['external_flavor'] = block_id
        self.events.append(event)

    def view_signature(self, name, value):
        files = ('plotting.py', 'plot_style.py', 'band.py' if name in ('band', 'zero_field_band') else 'spectrum.py', 'wannier.py', 'external.py')
        if name == 'spectrum':
            files += ('wannier_density.py', 'gap_chern.py', 'band_ranges.py', 'chern_key.py', 'chern_spectrum.py')
        if name in ('density', 'density_perturbation', 'density_convergence', 'density_increments', 'dos'):
            files = ('plotting.py', 'plot_style.py')
        if name == 'spectrum_dos':
            files = ('spectrum_dos.py', 'spectrum_dos_plot.py', 'plotting.py', 'plot_style.py', 'band_ranges.py')
        return digest(dict(value=value, name=self.config.model.name, plot=asdict(self.config.plot),
                           external_flavors=[(b.label, b.color) for b in self.config.external_flavors],
                           sources={f: self.sources.get('src/'+f) for f in files}))

    def rename_range_exports(self):
        """Move previous, solver-owned band-edge files when their new names are free."""
        names = {'data/spectrum_ranges.dat': 'data/hofstadter_bands.dat'}
        if len(self.config.external_flavors) > 1:
            names['data/spectrum_external_ranges.dat'] = 'data/hofstadter_bands_by_flavor.dat'
        if self.config.plot.enabled:
            for ext in ('png', 'pdf'):
                names[f'figure/spectrum_ranges.{ext}'] = f'figure/hofstadter_bands.{ext}'
        old_outputs = names.keys() & self.state['tasks'].get('spectrum', {}).get('outputs', ())
        if not old_outputs:
            return
        for old in old_outputs:
            source, target = self.directory.parent / old, self.directory.parent / names[old]
            if (source.is_file() and not source.is_symlink()
                    and not target.exists() and not target.is_symlink()):
                source.rename(target)
        self.begin_view('spectrum')

    def previous_view(self, name, signature):
        state = self.state['tasks'].get(name)
        if (not self.force and state is not None and state['signature'] == signature and
                all((self.config.input_path.parent/p).exists() for p in state['outputs'])):
            return ([self.config.input_path.parent/p for p in state['outputs']], deepcopy(state['info']))
        return None

    def finish_view(self, name, signature, paths, info):
        self.state['tasks'][name] = dict(signature=signature,
            outputs=[str(p.relative_to(self.config.input_path.parent)) for p in paths], info=info,
            input_text=self.config.input_text)
        save_json(self.directory/'resume.json', self.state)

    def begin_view(self, name):
        # Several exports belong to one task. Invalidate the old export stamp
        # before replacing any of them, including when the user later reverts
        # parameters after an interrupted export. Numerical caches stay valid.
        if name in self.state['tasks']:
            del self.state['tasks'][name]
            save_json(self.directory/'resume.json', self.state)

    def migrate_legacy(self, emit):
        """Import existing exports only with their recorded input and solver code."""
        manifest = self.directory/'run.json'
        if self.force or self.previous_text is None or not manifest.exists():
            return
        previous = json.loads(manifest.read_text())
        if previous.get('resume_schema') == SCHEMA and any((self.directory/'cache').glob('*.npz')):
            return
        if previous.get('input_sha256') != hashlib.sha256(self.previous_text.encode()).hexdigest():
            return
        try:
            if 'model_file' in tomllib.loads(self.previous_text):
                old = load_config(self.directory/'input.used.toml')
                archived_hash = hashlib.sha256(old.model_source[1].encode()).hexdigest()
                if previous.get('model_file', {}).get('sha256') != archived_hash:
                    return
            else:
                old = load_config(self.config.input_path, input_text=self.previous_text)
        except (ValueError, OSError):
            emit('Resume: previous input schema cannot be read, starting new checkpoints')
            return
        if len(old.external_flavors) > 1:
            return  # A joint export cannot be imported as a single-block checkpoint.
        hashes = previous.get('source_sha256', {})
        def compatible(p):
            names = COMMON_SOURCES + (MAGNETIC_SOURCES if p else ZERO_SOURCES)
            return all(hashes.get('src/'+name) == self.sources.get('src/'+name) for name in names)
        imported = 0
        for name in ('band', 'zero_field_band'):
            task = getattr(old, name)
            if task is None or name not in previous.get('results', {}) or not compatible(task.p):
                continue
            stem = f'band_p{task.p}_q{task.q}' if name == 'band' else name
            path = self.directory/f'{stem}.npz'
            if f'data/{stem}.npz' not in previous.get('outputs', []) or not path.exists():
                continue
            with np.load(path, allow_pickle=False) as archive:
                arrays = dict(archive)
            points = arrays['k_fractional']
            signature = self.signature('band', task.p, task.q, points, cutoff=task.zero_field_cutoff, config=old)
            if self.path(signature).exists():
                continue
            meta = dict(signature=signature, input_text=self.previous_text,
                        coverage=dict(count=arrays['energy_eV'].shape[1]), global_ranks=True,
                        info=previous['results'][name])
            save_npz(self.path(signature), **arrays, cache_metadata=json.dumps(meta, allow_nan=False))
            imported += 1
        task = old.spectrum
        path = self.directory/'spectrum.npz'
        if task is not None and 'spectrum' in previous.get('results', {}) and path.exists() and 'data/spectrum.npz' in previous.get('outputs', []):
            with np.load(path, allow_pickle=False) as archive:
                saved = dict(archive)
            records = previous['results']['spectrum']['records']
            global_ranks = previous['results']['spectrum']['band_index'] == 'zero-based global sorted rank'
            for i, (p, q) in enumerate(saved['flux_pairs'].tolist()):
                if not compatible(p):
                    continue
                record = records[i]
                points = magnetic_mesh(q, tuple(record['k_mesh']))
                signature = self.signature('spectrum', p, q, points, cutoff=task.zero_field_cutoff, config=old)
                if self.path(signature).exists():
                    continue
                start, stop = saved['flux_offsets'][i:i+2]
                bands = saved['band'][start:stop]
                width = int(bands.max(initial=-1)+1)
                energies = np.full((len(points), width), np.nan)
                weights = np.full_like(energies, np.nan)
                lookup = {tuple(k): j for j, k in enumerate(points)}
                rows = np.array([lookup[k] for k in zip(saved['k1'][start:stop], saved['k2'][start:stop])], int)
                energies[rows, bands] = saved['energy_eV'][start:stop]
                weights[rows, bands] = saved['boundary_weight'][start:stop]
                if not width or not global_ranks or not np.all(np.isfinite(energies)):
                    continue
                arrays = dict(energy_eV=energies, boundary_weight=weights)
                coverage = dict(count=width)
                meta = dict(signature=signature, input_text=self.previous_text, coverage=coverage,
                            global_ranks=global_ranks, info=record)
                save_npz(self.path(signature), **arrays, cache_metadata=json.dumps(meta, allow_nan=False))
                imported += 1
        if imported:
            emit(f'Resume: imported {imported} existing calculation grids into data/cache')
