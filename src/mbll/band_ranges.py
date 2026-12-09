"""Round-ended magnetic subband ranges of constant width in print points."""
import numpy as np
from matplotlib.artist import allow_rasterization
from matplotlib.collections import PathCollection
from matplotlib.path import Path
from matplotlib.transforms import IdentityTransform


BAND_WIDTH_PT = 0.60


class _BandRanges(PathCollection):
    """Fill both semicircles and their connecting strip as one closed outline."""

    def __init__(self, ranges, color, width=BAND_WIDTH_PT):
        super().__init__([], facecolors=color, edgecolors='none', linewidths=0,
                         transform=IdentityTransform(), snap=False, rasterized=True, zorder=3)
        self.ranges = ranges  # sorted and unique (flux, lower, upper)
        self.width = width
        self.flux_breaks = np.flatnonzero(np.diff(ranges[:, 0])) + 1

    @allow_rasterization
    def draw(self, renderer):
        # Limits, layout, and the PDF raster layer's DPI are final only at draw time.
        lower = self.axes.transData.transform(self.ranges[:, [0, 1]])
        upper = self.axes.transData.transform(self.ranges[:, [0, 2]])
        if self.axes.yaxis_inverted():
            lower, upper = upper, lower
        arc = Path.arc(0, 180)
        offsets = arc.vertices * renderer.points_to_pixels(self.width/2)
        offsets[[0, -1], 1] = 0  # both seams lie exactly on the band edge
        top = upper[:, None, :] + offsets
        bottom = lower[:, None, :] - offsets
        outlines = np.concatenate((top, bottom, top[:, :1]), axis=1)
        codes = np.r_[arc.codes, Path.LINETO, arc.codes[1:], Path.CLOSEPOLY]
        # One compound fill per flux/color avoids darkening coincident levels.
        self.set_paths([Path(group.reshape(-1, 2), np.tile(codes, len(group)))
                        for group in np.split(outlines, self.flux_breaks)])
        super().draw(renderer)


def draw_band_ranges(ax, rows, color, *, energy_scale=1., limits=None, label=None, width=BAND_WIDTH_PT):
    """Use the band edges as cap centers. Equal edges give one disk of the same diameter."""
    lower, upper = rows[:, -2]*energy_scale, rows[:, -1]*energy_scale
    flux = rows[:, 0]/rows[:, 1]
    if limits is not None:
        visible = (upper >= limits[0]) & (lower <= limits[1])
        flux, lower, upper = flux[visible], lower[visible], upper[visible]
    if len(flux):
        ranges = np.unique(np.column_stack((flux, lower, upper)), axis=0)
        ax.update_datalim(np.vstack((ranges[:, :2], ranges[:, [0, 2]])))
        ax.add_collection(_BandRanges(ranges, color, width), autolim=False)
    if label is not None:
        ax.plot([], [], ls='none', marker='o', markersize=width,
                markeredgewidth=0, color=color, label=label)
