"""Draw Chern-labeled Hofstadter gaps from the saved subband edges and flux links."""
import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import to_rgb
from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import MathTextParser
from matplotlib.textpath import TextPath
from matplotlib.patheffects import withStroke
from matplotlib.patches import PathPatch, Polygon, Rectangle
from matplotlib.path import Path
from matplotlib.transforms import Affine2D, Bbox


# The endpoints and neutral center are fixed at C/Cmax = -1, 0 and +1.
_COOL = ('#93c66b', '#6fc185', '#56b99b', '#31a69d', '#0e929b',
         '#087d93', '#0070a1', '#275fa5', '#385196', '#424286')
_WARM = ('#e5c448', '#f2ac32', '#ea9925', '#e18618', '#d7730c',
         '#d45b28', '#cb4439', '#b73641', '#a12c46', '#892548')
_RAMP_RGB = np.array([to_rgb(color) for color in (*reversed(_COOL), '#f3ecc6', *_WARM)])
_RAMP_STOPS = np.linspace(-1., 1., len(_RAMP_RGB))
GAP_GRAY = (.71, .71, .71)
_KEY_MATH = MathTextParser('path')


def gap_color(chern, limit):
    """Sample the common color ramp at C/limit for one label or an array of labels."""
    values = np.asarray(chern, dtype=float)
    positions = values/max(1, limit)  # a zero limit displays only the neutral swatch
    rgb = np.stack([np.interp(positions, _RAMP_STOPS, channel) for channel in _RAMP_RGB.T], axis=-1)
    return np.where((np.abs(values) <= limit)[..., None], rgb, GAP_GRAY)


def chern_label(value):
    """MathText supplies the typeset plus and minus glyphs in every gap label."""
    return f'${int(value):+d}$' if value else '$0$'


def label_swatch(ax, value, center, *, fontsize, color):
    """Place the center of the printed glyphs at the center of the colored cell."""
    label = chern_label(value)
    # MathText rounds the baseline at the final point size, including for signed integers.
    layout = _KEY_MATH.parse(label, dpi=72, prop=FontProperties(size=fontsize))
    ink = Bbox.union([TextPath((x, y), chr(code), size=size, prop=FontProperties(fname=font.fname)).get_extents()
                      for font, size, code, x, y in layout.glyphs])
    offset = (-(ink.x0+ink.x1)/2, -(ink.y0+ink.y1)/2)
    return ax.annotate(label, center, xytext=offset, textcoords='offset points',
                       ha='left', va='baseline', fontsize=fontsize, color=color)


def label_band_cherns(ax, distance, energies, node, values, *, color):
    """Center each label on the symmetry line, just below its zero-field band."""
    fontsize = ax.xaxis.label.get_size()
    width_pt = ax.get_position().width*ax.figure.get_figwidth()*72
    x = distance[node]
    for n, value in enumerate(values, 1):
        signed = f'{value:+d}' if value else '0'
        label = rf'$C={signed}$'
        ink = TextPath((0, 0), label, size=fontsize).get_extents()
        radius = .5*(ink.width+1)*np.ptp(distance)/width_pt
        band = energies[:, -n]
        local = band[np.abs(distance-x) <= radius]
        edge = min(local.min(), *np.interp([x-radius, x+radius], distance, band))
        ax.annotate(label, (x, edge), xytext=(0, -1.3), textcoords='offset points',
                    ha='center', va='top', fontsize=fontsize, color=color, zorder=5,
                    path_effects=[withStroke(linewidth=1.55, foreground='white')])


def text_color(rgb):
    """Choose the higher-contrast ink from black and white for each swatch."""
    rgb = np.asarray(rgb)
    linear = np.where(rgb > .04045, ((rgb+.055)/1.055)**2.4, rgb/12.92)
    return 'black' if linear @ [.2126, .7152, .0722] >= np.sqrt(.0525)-.05 else 'white'


def visible_gap_links(gaps, links, window_eV):
    if window_eV is None:
        return links
    lo, hi = window_eV
    left, right = gaps[links[:, 0]], gaps[links[:, 1]]
    return links[(np.maximum(left['upper_eV'], right['upper_eV']) > lo)
                 & (np.minimum(left['lower_eV'], right['lower_eV']) < hi)]


def _gap_chains(gaps, links):
    """Trace each edge once, starting a new polygon at branches and merges."""
    incoming, outgoing = {}, {}
    for i, j in links:
        incoming[j] = incoming.get(j, 0) + 1
        outgoing.setdefault(i, []).append(j)
    for start, successors in outgoing.items():
        if incoming.get(start, 0) == len(successors) == 1:
            continue
        for nxt in successors:
            chain = [start, nxt]
            while incoming[nxt] == 1 and len(outgoing.get(nxt, ())) == 1:
                nxt = outgoing[nxt][0]
                chain.append(nxt)
            yield gaps[chain]


def display_colors(chern, limit=5, fill_alpha=.65):
    """Opaque signed colors with a white zero and a common endpoint at twice the key range."""
    values = np.asarray(chern, dtype=float)
    magnitude = np.abs(values)
    step = max(1, limit // 5)
    # Color anchors are shared by standard and doubled keys.
    if limit > 0:
        core = np.interp(magnitude, [step, limit], [4., 1.])
        tail = np.clip(2. - magnitude / limit, 0., 1.)
        position = np.where(magnitude <= limit, core, tail)
        raw = gap_color(np.sign(values) * position, 5)
        strength = np.minimum(1., magnitude / step)[..., None]
        return 1. - fill_alpha * strength * (1. - raw)
    return np.ones(values.shape + (3,))


def minimum_display_width(ax, window, dpi=600, cutoff_pixels=1.):
    height_px = ax.get_position().height * ax.figure.get_figheight() * dpi
    return cutoff_pixels * (window[1]-window[0]) / height_px


def wannier_window(lower, upper, filling, energy_window, filling_window=None):
    """Keep gaps intersecting the energy window and strictly inside an optional filling zoom."""
    keep = upper > lower
    if energy_window is not None:
        keep &= (upper > energy_window[0]) & (lower < energy_window[1])
    if filling_window is not None:
        keep &= (filling > filling_window[0]) & (filling < filling_window[1])
    return keep


def draw_wannier_points(ax, flux, filling, widths, chern, limit, fill_alpha, area_per_energy,
                        *, minimum_width=0.):
    """Plot resolved nonzero integer gaps in the same opaque colors as the spectrum."""
    keep = np.flatnonzero(np.isfinite(chern) & (chern != 0) & (widths > 0) & (widths >= minimum_width))
    if limit == 0:
        keep = keep[:0]
    order = keep[np.argsort(widths[keep], kind='stable')]
    return ax.scatter(flux[order], filling[order], s=area_per_energy*widths[order],
                      c=display_colors(chern[order], limit, fill_alpha), linewidths=0, rasterized=True)


def _label_sites(branch, ink_width, ink_height, dx, dy, low, high):
    """Rank horizontal positions by clearance from the band edges at the scale of the ink."""
    flux = branch['p']/branch['q']
    width = flux[-1]-flux[0]
    radius, height = .5*ink_width*dx, ink_height*dy
    if width < 1.35*radius:
        return None
    margin = min(radius, width/3)
    x = np.linspace(flux[0]+margin, flux[-1]-margin, 65)
    lower = np.maximum(np.interp(x, flux, branch['lower_eV']), low)
    upper = np.minimum(np.interp(x, flux, branch['upper_eV']), high)
    center = .5*(lower+upper)
    # A broad pocket with clearance at both ends is preferable to a steeper branch.
    clearance = upper-lower
    for offset in (-radius, radius):
        edge = np.minimum(center-np.interp(x+offset, flux, branch['lower_eV']),
                          np.interp(x+offset, flux, branch['upper_eV'])-center)
        clearance = np.minimum(clearance, 2*edge)
    gap = upper-lower
    weight = np.clip(clearance/height, .25, 1.)
    score = gap*weight*(1-.24*abs(2*x-flux[0]-flux[-1])/width)
    score[(gap < .65*height) | (center < low+.55*height) | (center > high-.55*height)] = -np.inf
    valid = np.flatnonzero(np.isfinite(score))
    order = valid[np.argsort(-score[valid], kind='stable')]
    return x[order], center[order], radius, .5*height


def _label_broad_gaps(ax, gaps, links, flux_limits, bounds_eV, limit, energy_scale, labelsize, fill_alpha, exclude,
                      *, omit_labels=(), face_color=None):
    flux_low, flux_high = flux_limits
    flux_span = flux_high-flux_low
    low, high = bounds_eV
    if flux_span <= 0 or high <= low:
        return
    box = ax.get_position()
    width_pt, height_pt = 72*ax.figure.get_size_inches()*[box.width, box.height]
    dx, dy = flux_span/width_pt, (high-low)/height_pt
    for intercept, chern in omit_labels:
        left = gaps[links[:, 0]]
        links = links[(left['s'] != intercept) | (left['C'] != chern)]
    sizes, candidates = {}, []
    for branch in _gap_chains(gaps, links):
        chern = int(branch['C'][0])
        if chern not in sizes:
            ink = TextPath((0, 0), chern_label(chern), size=labelsize).get_extents()
            sizes[chern] = ink.width+1.3, ink.height+1.1
        ink_width, ink_height = sizes[chern]
        flux = branch['p']/branch['q']
        height = np.maximum(0., np.minimum(high, branch['upper_eV'])-np.maximum(low, branch['lower_eV']))
        area_pt2 = np.dot(np.diff(flux), .5*(height[1:]+height[:-1]))/(dx*dy)
        if area_pt2 < max(1.65*ink_width*ink_height, .009*width_pt*height_pt):
            continue
        sites = _label_sites(branch, ink_width, ink_height, dx, dy, low, high)
        if sites is not None and len(sites[0]):
            candidates.append((area_pt2, chern, sites))

    # A separate connected gap can carry the same integer at a different filling or field.
    # Try alternate sites when the broadest part is under an inset or an existing label.
    occupied = [(flux_low+(x+w/2)*flux_span, low+(y+h/2)*(high-low), w*flux_span/2, h*(high-low)/2)
                for x, y, w, h in exclude]
    for _, chern, (xx, yy, rx, ry) in sorted(candidates, key=lambda item: -item[0]):
        free = np.ones(xx.size, dtype=bool)
        for x0, y0, rx0, ry0 in occupied:
            free &= (np.abs(xx-x0) > rx+rx0+2*dx) | (np.abs(yy-y0) > ry+ry0+2*dy)
        if free.any():
            i = np.flatnonzero(free)[0]
            x, y = xx[i], yy[i]
            rgb = face_color(chern) if face_color is not None else 1-fill_alpha+fill_alpha*gap_color(chern, limit)
            ax.text(x, y*energy_scale, chern_label(chern), ha='center', va='center', fontsize=labelsize,
                    path_effects=[withStroke(linewidth=1., foreground='white', alpha=.9)],
                    color=text_color(rgb), zorder=4)
            occupied.append((x, y, rx, ry))


def draw_chern_gaps(ax, data, links, limit, *, window_eV, band_width, energy_scale=1.,
                    labelsize=7., fill_alpha=.65, fill_unassigned=False, label_exclude=(), omit_labels=(),
                    dpi=600, cutoff_pixels=1.):
    """Shade assigned gaps resolved at output size and mark the widest visible branches."""
    gaps = data['gap_chern']
    if not len(gaps):
        return False
    if window_eV is None:
        ranges = data['band_ranges']
        window_eV = (ranges[:, 3].min(), ranges[:, 4].max()) if len(ranges) else (
            gaps['lower_eV'].min(), gaps['upper_eV'].max())
    low, high = window_eV
    width = gaps['upper_eV']-gaps['lower_eV']
    keep = (np.isfinite(gaps['C']) & (width > 0) &
            (width >= minimum_display_width(ax, window_eV, dpi, cutoff_pixels)) &
            (gaps['upper_eV'] > low) & (gaps['lower_eV'] < high))
    if limit == 0:
        keep &= gaps['C'] == 0
    # Remove links touching a hidden gap. Filtering must never join new neighbors.
    links = np.asarray(links, dtype=int).reshape(-1, 2)
    left, right = links.T
    links = (np.cumsum(keep)-1)[links[keep[left] & keep[right] & (gaps['C'][left] == gaps['C'][right])]]
    gaps = gaps[keep]
    if len(links):
        left, right = gaps[links[:, 0]], gaps[links[:, 1]]
        x, xx = left['p']/left['q'], right['p']/right['q']
        vertices = np.stack([np.column_stack((flux, edge*energy_scale)) for flux, edge in (
            (x, left['lower_eV']), (xx, right['lower_eV']),
            (xx, right['upper_eV']), (x, left['upper_eV']))], axis=1)
        ax.add_collection(PolyCollection(vertices, facecolors=display_colors(left['C'], limit, fill_alpha),
                                         edgecolors='none', antialiaseds=False, rasterized=True, zorder=1))
        pairs = data['flux_pairs']
        flux = pairs[:, 0]/pairs[:, 1]
        _label_broad_gaps(ax, gaps, links, (flux.min(), flux.max()), window_eV, limit, energy_scale,
                          labelsize, fill_alpha, label_exclude, omit_labels=omit_labels,
                          face_color=lambda c: display_colors(c, limit, fill_alpha))
    isolated = np.ones(len(gaps), dtype=bool)
    isolated[links.ravel()] = False
    points = gaps[isolated]
    if len(points):
        ax.vlines(points['p']/points['q'], points['lower_eV']*energy_scale, points['upper_eV']*energy_scale,
                  colors=display_colors(points['C'], limit, fill_alpha), linewidth=band_width,
                  rasterized=True, zorder=2)
    return bool(len(gaps))


def draw_extended_key(ax, limit=5, fill_alpha=.65, *, vertical=False, relative=False, title_below=False, compact=False):
    """Draw one swatch per integer, with a one-cell gradient and a solid tip at either end."""
    label_step = max(1, limit // 5)
    n = 2 * limit + 1
    label_tips = label_step == 1 and not compact
    shoulder = 1. if limit else 0.
    tip_length = shoulder * (.75 if vertical else .25)
    tail = shoulder + tip_length
    extent = (-tail, n+tail)
    title = r'$C_{\rm rel}$' if relative else r'$C_{\rm occ}$'
    if vertical:
        ax.set(xlim=(0, 1), ylim=extent)
        transform = Affine2D().rotate_deg(90).translate(1, 0) + ax.transData
        ax.set_title(title, fontsize=8, pad=2)
    else:
        ax.set(xlim=extent, ylim=(0, 1))
        transform = ax.transData
        if title_below:
            ax.annotate(title, (.5, 0), xycoords='axes fraction', xytext=(0, -2.2),
                        textcoords='offset points', ha='center', va='top', fontsize=8)
        else:
            ax.text(-tail-.3, .5, title, ha='right', va='center')
    ax.set_axis_off()
    ink = '#252930'
    vertices = [(-shoulder, 0), (n+shoulder, 0), (n+tail, .5),
                (n+shoulder, 1), (-shoulder, 1), (-tail, .5)]
    end_color = np.rint(255 * display_colors(2*limit, limit, fill_alpha)) / 255
    background = Polygon(vertices, closed=True, facecolor=end_color, edgecolor='none',
                         transform=transform, snap=False, zorder=0)
    ax.add_patch(background)
    for i, c in enumerate(range(-limit, limit+1)):
        rgb = display_colors(c, limit, fill_alpha)
        ax.add_patch(Rectangle((i, 0), 1, 1, facecolor=rgb, edgecolor='none',
                               transform=transform, snap=False))
        if c % label_step == 0 or abs(c) == limit:
            ax.text(i+.5, .5, chern_label(c), ha='center', va='center', color=text_color(rgb),
                    fontsize=6.7 if label_step > 1 else 7.5, transform=transform)

    strokes = [background.get_path()]
    if limit:
        magnitudes = np.linspace(limit, 2*limit, 256)
        for start, values, label in ((-shoulder, -magnitudes[::-1], rf'$<-{limit}$'),
                                     (n, magnitudes, rf'$>{limit}$')):
            ramp = np.rint(255 * display_colors(values, limit, fill_alpha)).astype(np.uint8)
            gradient = ax.imshow(ramp[None, :, :], origin='lower', aspect='auto', interpolation='nearest',
                                 extent=(start, start+shoulder, 0, 1), transform=transform, zorder=1)
            gradient.set_clip_path(background)
            if label_tips:
                ax.text(start+.5*shoulder, .5, label, transform=transform, color=ink,
                        ha='center', va='center', fontsize=6 if vertical else 7.5)
        strokes.extend(Path([(edge, 0), (edge, 1)]) for edge in range(n+1))

    # One stroke gives the cells and the straight sides of the caps a continuous edge.
    ax.add_patch(PathPatch(Path.make_compound_path(*strokes), fill=False, edgecolor=ink,
                           linewidth=.45, capstyle='butt', joinstyle='miter', snap=False,
                           clip_on=False, transform=transform, zorder=2))
