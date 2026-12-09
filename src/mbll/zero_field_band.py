"""Optional chemical-Brillouin-zone bands using the local plane-wave solver."""
from .band import calculate_band


def run_zero_field_band(config, emit=print, *, resume=None):
    return calculate_band(config, config.zero_field_band, 'zero_field_band', emit, resume=resume)
