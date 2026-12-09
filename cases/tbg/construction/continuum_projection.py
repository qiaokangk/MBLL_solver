"""Physical length scales, zero-field Hamiltonian, and layer momenta for TBG."""
import numpy as np
from mbll.zero_field import PlaneWaveModel
from mbll.tb.projection import fractional_centers


class Projection:
    def __init__(self, cfg, options, cutoff):
        self.pw = PlaneWaveModel(cfg.model,cutoff)
        self.a = np.linalg.norm(cfg.model.a1)
        self.b = cfg.model.lattice.reciprocal
        self.centers = np.array(options['centers'])
        self.width = options['width_a'] * self.a
        self.k0 = fractional_centers(cfg)
        self.frozen = options['frozen_eV']
        self.hamiltonian = self.pw.hamiltonian
