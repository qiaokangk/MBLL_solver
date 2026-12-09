"""Flux-resolved DOS maps and filling estimates on the spectrum flux grid."""
import numpy as np
from .band_ranges import draw_band_ranges
from .plot_style import publication_plot
from .plotting import _figure, _save, _spectrum_axes


DOS_LABEL = 'States / (eV primitive cell)'
FLUX_LABEL = r'$\Phi/\Phi_0$'
MULTIPLE = '#b44c13'


def _panels(rows, cols):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure(figsize=(2.65*cols+.50, 2.30*rows+.45), layout='constrained')
    FigureCanvasAgg(fig)
    return fig, fig.subplots(rows, cols, sharey=True, squeeze=False)


def _contour(ax, phi, energy, values, levels, cmap, norm, extend='neither'):
    ax.set_rasterization_zorder(0)
    return ax.contourf(phi, energy, values.T, levels=levels, cmap=cmap, norm=norm,
                       extend=extend, zorder=-1, antialiased=False)


def _plot_exact(config, common, exact):
    from matplotlib.colors import Normalize
    fig, ax = _figure((4.1, 2.8))
    flux, energy = common['flux'], common['energy_eV']
    d = exact['dos_per_cell_eV']
    if len(flux) == 1:
        ax.plot(energy, d[0], color='black')
        ax.set(xlabel=r'$E$ (eV)', ylabel=DOS_LABEL)
    else:
        upper = max(d.max(), np.finfo(float).eps)
        artist = _contour(ax, flux, energy, d, np.linspace(0, upper, 61), 'viridis', Normalize(0, upper))
        fig.colorbar(artist, ax=ax, label=DOS_LABEL)
        ax.set(xlabel=FLUX_LABEL, ylabel=r'$E$ (eV)')
        if config.spectrum.plot_window is not None:
            ax.set_ylim(config.spectrum.plot_window)
    ax.set_title('Bloch–LL Gaussian DOS')
    return _save(config, fig, 'spectrum_dos')


def _plot_comparison(config, common, curves, names):
    from matplotlib.colors import Normalize, SymLogNorm
    from matplotlib.ticker import FuncFormatter, MaxNLocator
    flux, energy = common['flux'], common['energy_eV']
    if len(flux) == 1:
        fig, ax = _figure((4.2, 2.9))
        for name, curve in zip(names, curves):
            ax.plot(energy, curve[0], label=name)
        ax.legend(frameon=True)
        ax.set(xlabel=r'$E$ (eV)', ylabel=DOS_LABEL)
        return _save(config, fig, 'spectrum_dos_comparison')
    limits = config.spectrum.plot_window
    visible = np.ones(len(energy), bool) if limits is None else (energy >= limits[0]) & (energy <= limits[1])
    if not visible.any():
        visible[:] = True
    inset = np.abs(flux) <= .1000000001
    zoom = inset.sum() >= 3 and not inset.all()
    fig, axes = _panels(2 if zoom else 1, len(names))
    scale = max(curves[0][:, visible].max(), 1e-10)
    bound = max(np.abs(curve[:, visible]).max() for curve in curves)
    bound = max(bound, scale)
    core = scale/4
    norm = SymLogNorm(linthresh=core, linscale=4., vmin=-bound, vmax=bound, base=10)
    for row, axrow in enumerate(axes):
        if row == 0:
            select = np.ones(len(flux), bool)
            levels = norm.inverse(np.linspace(0, 1, 100))
            row_norm, extend = norm, 'both'
        else:
            select = inset
            zoom_peak = max(curves[0][select][:, visible].max(), 1e-10)
            levels = np.linspace(-zoom_peak, zoom_peak, 100)
            row_norm, extend = Normalize(-zoom_peak, zoom_peak), 'both'
        for j, (ax, curve) in enumerate(zip(axrow, curves)):
            artist = _contour(ax, flux[select], energy, curve[select], levels, 'RdBu_r', row_norm, extend)
            ax.set(xlabel=FLUX_LABEL, xlim=(flux[select][0], flux[select][-1]))
            if limits is not None:
                ax.set_ylim(limits)
            if j == 0:
                ax.set_ylabel(r'$E$ (eV)')
            if row == 0:
                ax.set_title(names[j])
            ax.xaxis.set_major_locator(MaxNLocator(5))
        bar = fig.colorbar(artist, ax=list(axrow), pad=.012, fraction=.025, aspect=25)
        if row == 0:
            # Label powers of ten without crowding the nearly linear region at zero.
            lo = int(np.ceil(np.log10(core)))
            hi = int(np.floor(np.log10(bound)))
            ticks = 10.**np.arange(lo, hi+1, max(1, (hi-lo+2)//3))
            if core/10**(lo-1) <= 6:
                ticks = np.r_[10.**(lo-1), ticks]
            bar.set_ticks(np.r_[-ticks[::-1], 0., ticks])
            bar.formatter = FuncFormatter(lambda x, pos: ('0' if x == 0 else
                (r'$-10^{%d}$' if x < 0 else r'$10^{%d}$') % round(np.log10(abs(x)))))
            bar.set_label(DOS_LABEL+' · symmetric log')
        else:
            ticks = MaxNLocator(nbins=6, symmetric=True).tick_values(-zoom_peak, zoom_peak)
            bar.set_ticks(ticks[np.abs(ticks) <= zoom_peak])
            bar.set_label(DOS_LABEL+' · linear')
        bar.update_ticks()
    return _save(config, fig, 'spectrum_dos_comparison')


def _plot_ranges(config, common, exact, ranks, names):
    from matplotlib.lines import Line2D
    pairs = np.repeat(common['flux_pairs'], np.diff(ranks['rank_offsets']), axis=0)
    fig, axes = _panels(2, len(names))
    first, counts = ranks['first_crossing_eV'], ranks['crossing_count']
    limit = config.spectrum.plot_window
    finite = first[np.isfinite(first)]
    if limit is not None and finite.size:
        pad = .015*(limit[1]-limit[0])
        limit = (min(limit[0], finite.min()-pad), max(limit[1], finite.max()+pad))
    for row, axrow in enumerate(axes):
        for col, ax in enumerate(axrow):
            if row == 0 and col == 0:
                edges = exact['rank_edges_eV']
                ambiguous = np.zeros(len(edges), bool)
                subtitle = 'sampled band extrema'
            elif row == 0:
                edges = first[col][:, [1, 1]]
                ambiguous = counts[col, :, 1] > 1
                subtitle = 'filling midpoints'
            else:
                edges = first[col][:, [0, 2]]
                ambiguous = (counts[col] > 1).any(axis=1)
                subtitle = 'central 50% of each filling bin'
            rows = np.column_stack((pairs, edges))
            valid = np.isfinite(edges).all(axis=1)
            for mask, color in ((~ambiguous, 'black'), (ambiguous, MULTIPLE)):
                draw_band_ranges(ax, rows[mask & valid], color, limits=limit)
            ax.autoscale_view()
            _spectrum_axes(config.spectrum, ax)
            if limit is not None:
                ax.set_ylim(limit)
            if col:
                ax.set_ylabel('')
            if row == 0:
                ax.set_title(names[col]+'\n'+subtitle)
            else:
                ax.set_title(subtitle)
    key = Line2D([], [], color=MULTIPLE, marker='o', markersize=4, ls='none',
                 label='Multiple filling crossings (lowest crossing shown)')
    fig.legend(handles=[key], loc='outside lower center', frameon=False)
    return _save(config, fig, 'spectrum_dos_ranges')


@publication_plot
def plot_scan_dos(config, common, exact, weak, ranks):
    paths = _plot_exact(config, common, exact)
    if weak is not None:
        names = ['Bloch–LL', *[f'Through $B^{n}$' for n in weak['orders']]]
        paths.extend(_plot_comparison(config, common, [exact['dos_per_cell_eV'], *weak['dos_per_cell_eV']], names))
        paths.extend(_plot_ranges(config, common, exact, ranks, names))
    return paths
