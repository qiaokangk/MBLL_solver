"""Standalone Chern key for the spectrum and Wannier diagram."""
import numpy as np

from .chern_spectrum import GAP_GRAY, display_colors, draw_extended_key, text_color
from .config import GapChern


def gap_color(chern, limit=GapChern.max_abs_chern):
    return display_colors(chern, limit, fill_alpha=1.)


class ChernKey:
    def __init__(self, limit, fill_alpha=1.):
        self.limit = limit
        self.fill_alpha = fill_alpha
        self.colors = display_colors(np.arange(-limit, limit+1), limit, fill_alpha)
        self.width_pt = max(32., 15. + 5.*len(str(limit)))

    def draw(self, ax, reference):
        box = ax.get_position()
        ax.set_position([box.x0+.10*box.width, box.y0+.055*box.height,
                         .80*box.width, .87*box.height])
        draw_extended_key(ax, self.limit, self.fill_alpha, vertical=True, relative=reference != 'bottom')
