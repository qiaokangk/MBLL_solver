"""Publication figures with rasterized spectral data in PDF and PNG output."""
import numpy as np
from .plot_style import SINGLE_COLUMN_WIDTH, publication_plot


def _figure(figsize=(SINGLE_COLUMN_WIDTH, 2.6), *, layout='constrained', ncols=1, sharey=False):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import AutoMinorLocator, MaxNLocator
    fig = Figure(figsize=figsize, layout=layout)
    FigureCanvasAgg(fig)
    axes = fig.subplots(ncols=ncols, sharey=sharey)
    for ax in np.atleast_1d(axes):
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(MaxNLocator(nbins=5))
            axis.set_minor_locator(AutoMinorLocator(2))
    return fig, axes


def _save(config, fig, stem):
    directory = config.input_path.parent/'figure'
    directory.mkdir(parents=True, exist_ok=True)
    paths = [directory/f'{stem}.png', directory/f'{stem}.pdf']
    fig.savefig(paths[0], dpi=config.plot.dpi)
    fig.savefig(paths[1], dpi=config.plot.dpi, metadata={'Title': f'{config.model.name}: {stem}',
                                   'Creator': 'bloch_LL_oblique'})
    fig.clear()
    return paths


@publication_plot
def plot_band(config, task, distance, indices, energies, stem, *, block_ids=None, local_ranks=None):
    from matplotlib.ticker import NullLocator
    fig, ax = _figure()
    for i, flavor in enumerate(config.external_flavors):
        curves = energies
        if len(config.external_flavors) > 1:
            row, col = np.nonzero(block_ids == i)
            if not row.size:
                continue
            ranks = local_ranks[row, col]
            curves = np.full((len(distance), ranks.max()+1), np.nan)
            curves[row, ranks] = energies[row, col]
        if task.plot_window is not None:
            lo, hi = task.plot_window
            curves = curves[:, (np.nanmin(curves, axis=0) <= hi) & (np.nanmax(curves, axis=0) >= lo)]
        lines = ax.plot(distance, curves, color=flavor.color, linewidth=.8,
                        linestyle=('-', '--', '-.', ':')[i % 4], marker='None')
        if lines:
            lines[0].set_label(flavor.label)
    if len(config.external_flavors) > 1:
        ax.legend(loc='upper left', ncol=2, fontsize=7, handlelength=1.8, frameon=True)
    for tick in distance[indices]:
        ax.axvline(tick, color='0.84', linewidth=.45, zorder=0)
    labels = [r'$\Gamma$' if label.lower() in ('g', 'gamma') else label for label in task.labels]
    ax.set_xticks(distance[indices], labels)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(distance[0], distance[-1])
    ax.set_xlabel(r'$\mathbf{k}$')
    ax.set_ylabel(r'$E$ (eV)')
    title = rf'$\Phi/\Phi_0={task.p}/{task.q}$' if task.p else r'$B=0$'
    ax.set_title(title, loc='right', pad=4.)
    if task.plot_window is not None:
        ax.set_ylim(*task.plot_window)
    return _save(config, fig, stem)


@publication_plot
def plot_perturbative_dos(config, energy, dos, filling, levels, edges, kernel, stem):
    task = config.dos
    fig, (ax, levels_ax) = _figure((7.1, 2.85), ncols=2)
    styles = [('#226c8c', ':'), ('#785586', '-.'), ('#a23b2a', '-')]
    shown = sorted({0, min(2, task.order), task.order})
    for (color, style), n in zip(styles, shown):
        label = r'$B=0$' if n == 0 else f'Order {n}'
        markers = dict(marker='o', ms=3., mfc='none', mew=.7,
                       markevery=max(1, len(energy)//25), zorder=4) if n == 0 else {}
        ax.plot(energy*1000, dos[n], color=color, ls=style, label=label, **markers)
        levels_ax.plot(filling, levels[n]*1000, color=color, ls=style)
    ax.set(xlabel='Energy (meV)', ylabel=r'DOS (states / cell / eV)',
           xlim=1000*np.array([edges[0]-4*task.eta_eV, edges[1]+4*task.eta_eV]))
    levels_ax.set(xlabel='Filling (electrons / cell)', ylabel='Quantile energy (meV)')
    ax.legend(frameon=True, loc='upper left')
    fig.suptitle(rf'$\phi={task.p}/{task.q}$, {kernel.capitalize()} HWHM {1000*task.eta_eV:g} meV')
    return _save(config, fig, stem)


def _spectrum_axes(task, ax):
    lo, hi = task.fluxes[0][0]/task.fluxes[0][1], task.fluxes[-1][0]/task.fluxes[-1][1]
    pad = .02*max(hi-lo, .1)
    ax.set_xlim(lo-pad, hi+pad)
    ax.set_xlabel(r'$\Phi/\Phi_0$')
    ax.set_ylabel(r'$E$ (eV)')
    if task.plot_window is not None:
        ax.set_ylim(*task.plot_window)


def _range_figure(*, key_width_pt=0.):
    # Keep the spectrum itself at the same print dimensions in both views.
    height = 2.8
    width = SINGLE_COLUMN_WIDTH + key_width_pt/72.
    fig, ax = _figure((width, height), layout=None)
    left, right, bottom, top = .59, .12, .40, .13  # inches
    panel_height = (height-bottom-top)/height
    ax.set_position([left/width, bottom/height, (SINGLE_COLUMN_WIDTH-left-right)/width,
                     panel_height])
    key_ax = None
    if key_width_pt:
        key_ax = fig.add_axes([SINGLE_COLUMN_WIDTH/width, bottom/height,
                               key_width_pt/(72.*width), panel_height])
    return fig, ax, key_ax


def _gap_colormap():
    from matplotlib.colors import LinearSegmentedColormap, to_rgba
    return LinearSegmentedColormap.from_list('gap_blue_alpha',
        [to_rgba('#084594', 0.), to_rgba('#084594', 1.)])


def _gap_colorbar(fig, ax, mappable, label):
    from matplotlib.ticker import MaxNLocator
    bar = fig.colorbar(mappable, ax=ax, label=label, fraction=.047, pad=.035)
    bar.locator = MaxNLocator(nbins=4)
    bar.update_ticks()
    bar.ax.tick_params(which='both', direction='in', length=2.5, width=.6, labelsize=8.)


def _wannier_axes(task, data, ax):
    from matplotlib.ticker import MaxNLocator
    _spectrum_axes(task, ax)
    ax.set_ylim(*data['wannier_density_bounds'])
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    label = {'bottom': r'$n_e$ (per chemical cell)',
             'top': r'$n_h$ (per chemical cell)',
             'neutrality': r'$\nu$ (per chemical cell)'}[task.density_reference]
    ax.set_ylabel(label)


def _gap_chern_map(config, task, data, *, omit_labels=()):
    from .band_ranges import BAND_WIDTH_PT, draw_band_ranges
    from .chern_key import ChernKey
    from .chern_spectrum import draw_chern_gaps, visible_gap_links
    gaps = data['gap_chern']
    links = visible_gap_links(gaps, data['gap_chern_links'], task.plot_window)
    limit = task.gap_chern.max_abs_chern
    if limit is None:
        limit = int(np.abs(gaps['C'][np.isfinite(gaps['C'])]).max(initial=0))
    key = ChernKey(limit, task.gap_chern.fill_alpha)
    fig, ax, key_ax = _range_figure(key_width_pt=key.width_pt)
    has_gaps = draw_chern_gaps(ax, data, links, limit, window_eV=task.plot_window, band_width=BAND_WIDTH_PT,
                               fill_alpha=task.gap_chern.fill_alpha, fill_unassigned=task.gap_chern.fill_unassigned,
                               omit_labels=omit_labels, dpi=config.plot.dpi, cutoff_pixels=task.gap_chern.cutoff_pixels)
    key.draw(key_ax, task.gap_chern.density_reference)
    draw_band_ranges(ax, data['band_ranges'], '#25282c', limits=task.plot_window)
    if not has_gaps:
        ax.text(.5, .97, 'No labeled gap in this window', transform=ax.transAxes,
                ha='center', va='top', fontsize=8, bbox=dict(facecolor='white', edgecolor='none', alpha=.85))
    ax.autoscale_view()
    _spectrum_axes(task, ax)
    return _save(config, fig, 'spectrum_gap_chern')


def draw_spectrum_points(ax, config, task, data):
    visible = np.ones(data['energy_eV'].size, dtype=bool)
    if task.plot_window is not None:
        lo, hi = task.plot_window
        visible = (data['energy_eV'] >= lo) & (data['energy_eV'] <= hi)
    for i, flavor in enumerate(config.external_flavors):
        show = visible & (data['external_flavor'] == i) if 'external_flavor' in data else visible
        ax.scatter(data['flux'][show], data['energy_eV'][show], s=.7, color=flavor.color,
                   label=flavor.label, linewidths=0., rasterized=True)
    if len(config.external_flavors) > 1:
        ax.legend(loc='upper right', ncol=2, markerscale=5, fontsize=7, handletextpad=.3, frameon=True)
    _spectrum_axes(task, ax)


def draw_spectrum_ranges(ax, config, task, data):
    from .band_ranges import draw_band_ranges
    for i, flavor in enumerate(config.external_flavors):
        subset = data['band_ranges']
        if 'external_band_ranges' in data:
            local = data['external_band_ranges']
            subset = local[local[:, 2] == i]
        draw_band_ranges(ax, subset, flavor.color, limits=task.plot_window, label=flavor.label)
    if len(config.external_flavors) > 1:
        ax.legend(loc='upper right', ncol=2, markerscale=5, fontsize=7, handletextpad=.3, frameon=True)
    ax.autoscale_view()
    _spectrum_axes(task, ax)


def _archived_wannier_reference(task, data):
    # Some field archives saved only the Chern reference and the full subband ranges.
    reference = task.density_reference
    if reference == str(data.get('gap_chern_density_reference', '')):
        refs = data['gap_chern_reference_bands']
    elif reference == 'bottom':
        refs = np.zeros(len(data['flux_pairs']))
    else:
        raise ValueError(f'This spectrum archive has no reference counts for {reference} filling')
    sign = -1 if reference == 'top' else 1
    by_flux = dict(zip(map(tuple, data['flux_pairs']), refs, strict=True))
    bands = data['band_ranges']
    window = task.selection.energy_window
    if window is not None:
        bands = bands[(bands[:, 4] > window[0]) & (bands[:, 3] <= window[1])]
    offsets = np.array([by_flux[p,q] for p,q in bands[:, :2]])
    first = sign*(bands[:, 2]-offsets)/bands[:, 1]
    last = first+sign/bands[:, 1]
    bounds = (min(first.min(initial=0.), last.min(initial=0.)), max(first.max(initial=0.), last.max(initial=0.)))
    return dict(wannier_reference_bands=refs, wannier_density_sign=sign, wannier_density_bounds=bounds)


@publication_plot
def plot_spectrum(config, task, data, *, omit_gap_labels=()):
    # Standalone case plotters can open archives produced before denominator-ordered labels.
    from collections import ChainMap
    if task.gap_threshold is not None and 'wannier_reference_bands' not in data and 'gap_chern_reference_bands' in data:
        data = ChainMap(_archived_wannier_reference(task, data), data)
    if (len(data.get('external_flavor_labels', ())) > 1 and
            str(data.get('gap_label_method', '')) != 'channel_sum' and
            (task.gap_chern is not None or task.gap_threshold is not None)):
        from .spectrum import relabel_external_archive
        data = ChainMap(relabel_external_archive(config, task, data, task.selection.energy_window), data)
    elif ('gap_chern_reference_bands' in data or 'wannier_reference_bands' in data) and (
            'gap_label_method' not in data or (task.gap_threshold is not None and 'wannier_gap_chern' not in data)):
        from .gap_chern import label_gaps, wannier_gap_table
        ranges = data['band_ranges']
        if not len(ranges):
            # Older Wannier-only runs stored eigenvalues in momentum-major, band-minor order.
            from .spectrum import sampled_band_ranges
            pairs, offsets = data['flux_pairs'], data['flux_offsets']
            energies, ranks = data['energy_eV'], data['band']
            ranges = np.concatenate([sampled_band_ranges(p, q, energies[i:j].reshape(-1, int(ranks[j-1])+1))
                                     for (p, q), i, j in zip(pairs, offsets[:-1], offsets[1:], strict=True)])
        updated = {}
        table = None
        window = task.selection.energy_window
        if task.gap_chern is not None:
            table, links = label_gaps(data['flux_pairs'], ranges,
                                      data['gap_chern_reference_bands'], window=window)
            updated.update(gap_chern=table, gap_chern_links=links)
        if task.gap_threshold is not None:
            refs = data['wannier_reference_bands']
            if table is None or not np.array_equal(refs, data['gap_chern_reference_bands']):
                table, _ = label_gaps(data['flux_pairs'], ranges, refs, window=window)
            updated['wannier_gaps'], updated['wannier_gap_chern'] = wannier_gap_table(
                table, data['wannier_density_sign'], window)
        data = ChainMap(updated, data)
    paths = []
    fig, ax = _figure((SINGLE_COLUMN_WIDTH, 2.8))
    draw_spectrum_points(ax, config, task, data)
    paths.extend(_save(config, fig, 'spectrum'))
    if task.ranges and len(data['band_ranges']):
        fig, ax, _ = _range_figure()
        draw_spectrum_ranges(ax, config, task, data)
        paths.extend(_save(config, fig, 'hofstadter_bands'))
    if task.gap_chern is not None:
        paths.extend(_gap_chern_map(config, task, data, omit_labels=omit_gap_labels))
    if task.gap_threshold is not None:
        from .config import GapChern
        from .chern_key import ChernKey
        from .chern_spectrum import draw_wannier_points, minimum_display_width
        gaps = data['wannier_gaps']
        labels = data['wannier_gap_chern']
        settings = task.gap_chern or GapChern(0., task.density_reference)
        limit = settings.max_abs_chern
        if limit is None:
            limit = int(np.abs(labels[np.isfinite(labels)]).max(initial=0))
        key = ChernKey(limit, settings.fill_alpha)
        fig, ax, key_ax = _range_figure(key_width_pt=key.width_pt)
        key.draw(key_ax, task.density_reference)
        if len(gaps):
            window = task.plot_window
            if window is None:
                bands = data['band_ranges']
                window = (bands[:, 3].min(), bands[:, 4].max()) if len(bands) else (gaps[:, 4].min(), gaps[:, 5].max())
            threshold = minimum_display_width(ax, window, config.plot.dpi, settings.cutoff_pixels)
            visible = (gaps[:, 4] < window[1]) & (gaps[:, 5] > window[0])
            area = 30./gaps[:, 6].max()
            gaps, labels = gaps[visible], labels[visible]
            draw_wannier_points(ax, gaps[:, 0]/gaps[:, 1], gaps[:, 3], gaps[:, 6], labels,
                                limit, settings.fill_alpha, area, minimum_width=threshold)
        else:
            ax.text(.5, .5, 'No open gaps on this mesh', ha='center', va='center', transform=ax.transAxes)
        _wannier_axes(task, data, ax)
        paths.extend(_save(config, fig, 'wannier'))
        if task.wannier_density_plot is not None:
            paths.extend(plot_wannier_density(config, task, data))
    return paths


@publication_plot
def plot_wannier_density(config, task, data):
    from matplotlib.colors import PowerNorm
    from .wannier_density import gaussian_gap_density
    fig, ax = _figure((SINGLE_COLUMN_WIDTH, 2.8))
    _wannier_axes(task, data, ax)
    gaps = data['wannier_gaps']
    if len(gaps):
        settings = task.wannier_density_plot
        xlim, ylim = ax.get_xlim(), ax.get_ylim()
        intensity = gaussian_gap_density(gaps, xlim, ylim, settings.spread, settings.grid_size)
        image = ax.imshow(intensity, extent=(*xlim, *ylim), origin='lower', aspect='auto',
                          cmap=_gap_colormap(), norm=PowerNorm(.5, vmin=0., vmax=1.),
                          interpolation='bilinear', interpolation_stage='data', rasterized=True)
        _gap_colorbar(fig, ax, image, r'$I_{\rm gap}/I_{\rm max}$')
    else:
        ax.text(.5, .5, 'No resolved gaps on this mesh', ha='center', va='center', transform=ax.transAxes)
    return _save(config, fig, 'wannier_density')


def _periodic_density_image(density, inverse_cell, extent, shape):
    """Bilinearly sample the periodic midpoint grid at Cartesian pixel centers."""
    from scipy.ndimage import affine_transform
    xmin, xmax, ymin, ymax = extent
    ny, nx = shape
    dx, dy = (xmax-xmin)/nx, (ymax-ymin)/ny
    grid = np.asarray(density.shape)[:, None]*inverse_cell
    # Output indices are (y, x), while input indices are (xi1, xi2).
    matrix = grid @ [[0., dx], [dy, 0.]]
    offset = grid @ [xmin+dx/2, ymin+dy/2] - .5
    return affine_transform(density, matrix, offset, output_shape=shape,
                            order=1, mode='grid-wrap', prefilter=False)


def _density_window(config, task):
    cell = config.model.lattice.chemical
    outline = (np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]) - .5) @ cell.T
    half_width = float(np.linalg.norm(cell, axis=0).max())
    xmin, xmax = task.plot_x_window_A or (-half_width, half_width)
    ymin, ymax = task.plot_y_window_A or (-half_width, half_width)
    return (xmin, xmax, ymin, ymax), np.linalg.inv(cell), outline


def _draw_density(ax, density, window, pixels, cmap, vmin, vmax):
    from matplotlib.patheffects import withStroke
    from matplotlib.ticker import MaxNLocator
    extent, inverse, outline = window
    xmin, xmax, ymin, ymax = extent
    scale = pixels/max(xmax-xmin, ymax-ymin)
    shape = (max(1, int(np.ceil((ymax-ymin)*scale))), max(1, int(np.ceil((xmax-xmin)*scale))))
    image = _periodic_density_image(density, inverse, extent, shape)
    mesh = ax.imshow(image, origin='lower', extent=extent, interpolation='none',
                     cmap=cmap, vmin=vmin, vmax=vmax)
    ax.plot(*outline.T, color='white', linewidth=.9, linestyle='--',
            path_effects=[withStroke(linewidth=1.45, foreground='.2', alpha=.75)])
    ax.set(xlim=(xmin, xmax), ylim=(ymin, ymax), aspect='equal')
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
    return mesh


@publication_plot
def plot_density(config, task, density):
    """Tile the chemical-cell density across the Cartesian viewing window."""
    window = _density_window(config, task)
    xmin, xmax, ymin, ymax = window[0]
    width, height = xmax-xmin, ymax-ymin
    height_inches = float(np.clip(2.25*height/width+.8, 1.8, 4.8))
    fig, ax = _figure((SINGLE_COLUMN_WIDTH+.5, height_inches))
    fig.set_layout_engine('compressed')
    scale = config.plot.dpi*min(fig.get_figwidth()/width, fig.get_figheight()/height)
    peak = float(density.max())
    mesh = _draw_density(ax, density, window, scale*max(width, height), 'viridis', 0., peak or 1.)
    if peak:
        fig.colorbar(mesh, ax=ax, label=r'$\rho_\nu$ (Å$^{-2}$)', shrink=.82)
    else:
        ax.text(.5, .5, r'$\rho_\nu=0$', color='white', ha='center', va='center', transform=ax.transAxes)
    ax.set_xlabel(r'$x$ (Å)')
    ax.set_ylabel(r'$y$ (Å)')
    ax.set_title(rf'$\Phi/\Phi_0={task.p}/{task.q},\quad \nu={task.filling:g}$')
    return _save(config, fig, 'density')


@publication_plot
def plot_perturbative_density(config, task, cumulative, difference):
    """Use a shared density scale and symmetric, individually labeled residual scales."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    columns = len(cumulative)
    fig = Figure(figsize=(2.35*columns+.25, 5.6), layout='constrained')
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, columns, sharex=True, sharey=True)
    window = _density_window(config, task)
    pixels = 2.2*config.plot.dpi
    low = min(0., float(cumulative.min()))
    high = float(cumulative.max()) or 1.
    for order in range(columns):
        ax = axes[0, order]
        density_mesh = _draw_density(ax, cumulative[order], window, pixels, 'viridis', low, high)
        ax.set_title(rf'$\rho_{{\leq {order}}}$')
        ax = axes[1, order]
        peak = float(np.max(abs(difference[order])))
        exponent = int(np.floor(np.log10(peak))) if peak else 0
        unit = 10.**exponent
        limit = peak/unit if peak else 1.
        mesh = _draw_density(ax, difference[order]/unit, window, pixels, 'RdBu_r', -limit, limit)
        ax.set_title(rf'$\rho_{{\rm exact}}-\rho_{{\leq {order}}}$')
        ax.set_xlabel(r'$x$ (Å)')
        ticks = [-limit, 0., limit] if peak else [0.]
        bar = fig.colorbar(mesh, ax=ax, location='bottom', shrink=.85, aspect=24, ticks=ticks)
        bar.set_ticklabels([f'{v:.2g}' for v in ticks])
        bar.set_label(rf'$10^{{{exponent}}}$ Å$^{{-2}}$' if exponent else r'Å$^{-2}$')
    for ax in axes[:, 0]:
        ax.set_ylabel(r'$y$ (Å)')
    fig.colorbar(density_mesh, ax=axes[0].tolist(), location='bottom', shrink=.55, aspect=44,
                 label=r'$\rho$ (Å$^{-2}$)')
    fig.suptitle(config.model.name + rf'    $\Phi/\Phi_0={task.p}/{task.q},\quad \nu={task.filling:g}$',
                 fontsize=11)
    return _save(config, fig, 'density_perturbation')


@publication_plot
def plot_density_convergence(config, task, total, steps, rms, maximum):
    """Show the cumulative density, its field-induced change and successive increments."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator
    fig = Figure(figsize=(9.2, 3.15), layout='constrained')
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 3, gridspec_kw={'width_ratios': [1, 1, 1.45]})
    window = _density_window(config, task)
    order = len(steps)
    change = steps.sum(axis=0)
    peak = float(abs(change).max())
    power = int(np.floor(np.log10(peak))) if peak else 0
    unit = 10.**power
    limit = peak/unit if peak else 1.
    panels = [(total, 'viridis', 0., float(total.max()) or 1., rf'$\rho_{{\leq {order}}}$', r'Å$^{-2}$'),
              (change/unit, 'RdBu_r', -limit, limit, rf'$\rho_{{\leq {order}}}-\rho_0$',
               rf'$10^{{{power}}}$ Å$^{{-2}}$' if power else r'Å$^{-2}$')]
    for ax, (field, cmap, lo, hi, title, label) in zip(axes[:2], panels):
        mesh = _draw_density(ax, field, window, 2.2*config.plot.dpi, cmap, lo, hi)
        ax.set(xlabel=r'$x$ (Å)', title=title)
        bar = fig.colorbar(mesh, ax=ax, location='bottom', shrink=.93, aspect=23, label=label)
        bar.locator = MaxNLocator(nbins=4)
        bar.update_ticks()
    axes[0].set_ylabel(r'$y$ (Å)')
    ax = axes[2]
    n = np.arange(1, order+1)
    for values, marker, color, label in ((rms, 'o', '#204f83', 'RMS'),
                                         (maximum, 's', '#ae532c', 'Maximum')):
        ax.scatter(n, values, s=17, marker=marker, facecolors='none', edgecolors=color, label=label)
        # Connect orders of equal parity so near-cancelling odd terms remain visible.
        for parity in (0, 1):
            mask = n % 2 == parity
            ax.plot(n[mask], values[mask], color=color, linewidth=.65)
    positives = rms[rms > 0]
    if len(positives) == order:
        ax.set_yscale('log')
    elif len(positives):
        ax.set_yscale('symlog', linthresh=positives.min()/2)
    ax.set(xlabel='Expansion order $n$', ylabel=r'$|\Delta\rho_n|$ (Å$^{-2}$)',
           title='Successive density increments')
    ax.xaxis.set_major_locator(MaxNLocator(nbins=min(order, 10), integer=True))
    ax.legend(loc='best')
    fig.suptitle(config.model.name+rf'    $\Phi/\Phi_0={task.p}/{task.q},\quad\nu={task.filling:g}$')
    return _save(config, fig, 'density_convergence')


@publication_plot
def plot_density_increments(config, task, steps):
    """Plot each signed flux-weighted term on its own symmetric physical scale."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import ListedColormap
    from matplotlib.figure import Figure
    count = len(steps)
    rows = (count+4)//5
    columns = (count+rows-1)//rows
    fig = Figure(figsize=(max(3.3, 1.95*columns+.38), 2.45*rows+.36), layout='constrained')
    FigureCanvasAgg(fig)
    axes = fig.subplots(rows, columns, sharex=True, sharey=True, squeeze=False)
    window = _density_window(config, task)
    # Read down each column. For ten orders this places each odd order above the next even one.
    for index, ax in enumerate(axes.T.flat):
        if index >= count:
            ax.remove()
            continue
        order = index+1
        step = steps[index]
        peak = float(np.max(abs(step)))
        # Normalize only for display. The endpoint labels restore the signed physical units
        # even for a correction many orders below the floating-point spacing of rho_0.
        field = step/peak if peak else step
        cmap = 'RdBu_r' if peak else ListedColormap(['#f7f7f7'])
        mesh = _draw_density(ax, field, window, 2*config.plot.dpi, cmap, -1., 1.)
        ax.set_title(rf'$\rho_{{\leq {order}}}-\rho_{{\leq {index}}}$')
        if index < rows:
            ax.set_ylabel(r'$y$ (Å)')
        if order % rows == 0 or order == count:
            ax.tick_params(labelbottom=True)
            ax.set_xlabel(r'$x$ (Å)')
        ticks = [-1., 0., 1.] if peak else [0.]
        bar = fig.colorbar(mesh, ax=ax, location='bottom', shrink=.91, aspect=23, ticks=ticks)
        mantissa, exponent = f'{peak:.2e}'.split('e')
        bar.set_ticklabels([f'−{mantissa}', '0', mantissa] if peak else ['0'])
        power = int(exponent)
        bar.set_label(rf'$10^{{{power}}}$ Å$^{{-2}}$' if power else r'Å$^{-2}$')
    separator = '\n' if columns < 3 else '    '
    fig.suptitle(config.model.name+separator+rf'$\Phi/\Phi_0={task.p}/{task.q},\quad \nu={task.filling:g}$',
                 fontsize=10.5)
    return _save(config, fig, 'density_increments')


@publication_plot
def plot_cells(config, task):
    lattice = config.model.lattice
    def polygon(vectors):
        a, b = vectors.T
        return np.array([[0., 0.], a, a+b, b, [0., 0.]])
    paths = []
    direct = lattice.chemical
    reciprocal = lattice.reciprocal
    real_sets = [(direct, 'Chemical', '#2468a0'),
                 (direct @ np.diag([task.q, 1]), 'Magnetic', '#d77626')]
    reciprocal_sets = [(reciprocal, 'Chemical', '#2468a0'),
                       (lattice.magnetic_reciprocal(task.q), 'Magnetic', '#d77626')]
    if task.p:
        real_sets.append((direct @ np.diag([task.q/abs(task.p), 1]), 'One flux', '#238447'))
        reciprocal_sets.append((reciprocal @ np.diag([abs(task.p)/task.q, 1]), 'One flux', '#238447'))
    for sets, stem, xlabel, ylabel in (
            (real_sets, 'lattice', r'$x$ (Å)', r'$y$ (Å)'),
            (reciprocal_sets, 'reciprocal_cells', r'$k_x$ (Å$^{-1}$)', r'$k_y$ (Å$^{-1}$)')):
        # Preserve Cartesian aspect without large empty margins around an
        # elongated cell. Reserve space for the axis labels and shared legend.
        extent = np.ptp(np.concatenate([polygon(vectors) for vectors, _, _ in sets]), axis=0)
        height = float(np.clip((SINGLE_COLUMN_WIDTH-.55)*extent[1]/extent[0]+.65, 1.55, 5.6))
        fig, ax = _figure((SINGLE_COLUMN_WIDTH, height))
        for i, (vectors, label, color) in enumerate(sets):
            points = polygon(vectors)
            ax.plot(points[:, 0], points[:, 1], color=color, label=label,
                    linewidth=1., linestyle=('-', '--', ':')[i])
        ax.set_aspect('equal')
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.01), ncol=len(sets),
                  columnspacing=1., fontsize=7.5, borderaxespad=0.)
        ax.margins(.12)
        paths.extend(_save(config, fig, stem))
    return paths
