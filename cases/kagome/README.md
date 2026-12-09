# Kagome scalar potential

Figures 3d, 7, 9d and 10d. The first and second Fourier shells have amplitudes 10 Eₐ and 5 Eₐ. Minima lie at a₁/2, a₂/2 and (a₁+a₂)/2. The kinetic coefficient is ℏ²/(2mₑ)=3.80998212 eV Å², a=10 Å and Eₐ=0.0761996424 eV. [Wang and Vafek](https://doi.org/10.1103/PhysRevB.108.245109)

Lowest three bands, three Wannier orbitals.

The paper profile uses a 36 × 36 reference magnetic mesh, q_max=100, the closed range [0, 1], and N=ceil(48/|φ|). The zero-field path cutoff is 6 G_min. Its archived continuum input is `kagome/input.used.toml` in the figure data. The quick profile uses the same physical parameters, a 2.5 G_min plane-wave disk and 5 fluxes.

Run from the repository root.

```sh
mbll run cases/kagome/quick.toml
mbll compare cases/kagome/quick.toml
python tools/build_wannier.py cases/kagome/projection_quick.toml
python tools/plot_orbitals.py cases/kagome/wannier/orbitals.npz
```

Replace `quick` with `paper` in a profile name for the production calculation. The continuum outputs point energies and band extrema in `out/quick/data/spectrum.npz` and individual figures under `out/quick/figure/`. Peierls results are under `out/quick/comparison/`. Wannier construction writes a separate `out/projection_quick/` containing regenerated input files.
