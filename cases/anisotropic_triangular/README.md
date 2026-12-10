# Anisotropic triangular tight binding

This nearest-neighbor model has one orbital per triangular cell. The real hopping along a₂ is t∥ and the hopping along a₁ and a₁+a₂ is t⊥. The zero-field dispersion is 2t∥cos θ₂ + 2t⊥[cos θ₁ + cos(θ₁+θ₂)], where θᵢ = k·aᵢ. Energies are reported in units of t = max(t∥, |t⊥|). The Peierls Hamiltonian uses the same implementation as the continuum–Wannier comparisons.

| Model | t⊥/t | t∥/t | Reference magnetic mesh | Open-orbit energy fraction |
|---|---:|---:|---|---:|
| AB-like | 1 | 0.4 | 24 × 24 | 0 |
| Isotropic | 1 | 1 | 24 × 24 | 0 |
| Intermediate | 0.5 | 1 | 12 × 96 | 0.320000 |
| AA-like | −0.2 | 1 | 12 × 96 | 0.661157 |

Run from the repository root.

```sh
python solver.py triangular cases/anisotropic_triangular/quick.toml
python solver.py triangular cases/anisotropic_triangular/paper.toml
```

The quick calculation samples six fluxes. The full profile reads the 249 reduced fractions in `paper_fluxes.dat`, including zero and one, and uses a 401-point zero-field path and a 96 × 96 Brillouin-zone map. Each case writes an NPZ file with the path energies, torus dispersion, fluxes, band extrema, gap labels and open-orbit window, plus individual `*_path.png`, `*_dispersion.png` and `*_spectrum.png` figures under `out/quick/` or `out/paper/`.

The two M-valley continuum examples also provide momentum-space maps of the lowest conduction pair. [AA-tSnSe₂](../snse2_aa) · [AB-tSnSe₂](../snse2_ab)
