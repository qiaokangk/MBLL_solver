"""Publication typography matching the figures in the Bloch-LL note."""
from functools import wraps
from pathlib import Path
import os
import tempfile


SINGLE_COLUMN_WIDTH = 3.4  # inches, approximately 86 mm
PUBLICATION_STYLE = {
    'font.family': 'STIXGeneral',
    'font.size': 8.5,
    'mathtext.fontset': 'stix',
    'text.usetex': False,
    'axes.labelsize': 9.,
    'axes.titlesize': 8.5,
    'axes.titleweight': 'normal',
    'axes.linewidth': .65,
    'axes.labelpad': 3.,
    'axes.grid': False,
    'axes.formatter.use_mathtext': True,
    'axes.unicode_minus': True,
    'xtick.labelsize': 8.,
    'ytick.labelsize': 8.,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.top': True,
    'ytick.right': True,
    'xtick.major.size': 3.,
    'ytick.major.size': 3.,
    'xtick.minor.size': 1.7,
    'ytick.minor.size': 1.7,
    'xtick.major.width': .6,
    'ytick.major.width': .6,
    'xtick.minor.width': .45,
    'ytick.minor.width': .45,
    'xtick.major.pad': 2.5,
    'ytick.major.pad': 2.5,
    'lines.linewidth': .8,
    'lines.solid_capstyle': 'round',
    'legend.fontsize': 8.,
    'legend.frameon': False,
    'legend.handlelength': 1.8,
    'legend.handletextpad': .4,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'savefig.facecolor': 'white',
    'savefig.dpi': 600,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'pdf.use14corefonts': False,
    'path.simplify': False,
}


def matplotlib_runtime():
    os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir())/'bloch_ll_matplotlib'))
    import matplotlib as mpl
    return mpl


def publication_plot(function):
    """Apply style through creation and export, then restore caller settings."""
    @wraps(function)
    def wrapped(*args, **kwargs):
        with matplotlib_runtime().rc_context(PUBLICATION_STYLE):
            return function(*args, **kwargs)
    return wrapped
