# Honeycomb scalar potential

Positive first-shell amplitude 10 Eₐ gives two minima per cell at ±(a₁+a₂)/3. The kinetic coefficient is ℏ²/(2mₑ)=3.80998212 eV Å², a=10 Å and Eₐ=0.0761996424 eV. [Wang and Vafek](https://doi.org/10.1103/PhysRevB.108.245109)

Lowest two bands, two Wannier orbitals.

The full profile uses a 27 × 27 reference magnetic mesh, q_max=100, the closed range [0, 1], and N=ceil(48/|φ|). The zero-field path cutoff is 6 G_min. The quick profile uses the same physical parameters, a 2.5 G_min plane-wave disk and 5 fluxes.

The full profile starts at 27 × 27 and uses an actual 18 × 18 mesh at φ=1/3. At this flux the default 9 × 9 grid contains K. The finer grid also samples the extrema at ±(1/6,−1/6) in spectral coordinates. Grids of 18, 24 and 36 points per axis all give Δ₃=0.0914011864 Eₐ. The quick profile uses an actual 6 × 6 mesh at 1/3, with its reduced LL basis.

Run from the repository root.

```sh
mbll run cases/honeycomb/quick.toml
mbll compare cases/honeycomb/quick.toml
python tools/build_wannier.py cases/honeycomb/projection_quick.toml
python tools/plot_orbitals.py cases/honeycomb/wannier/orbitals.npz
```

Replace `quick` with `paper` in a profile name for the production calculation. The continuum outputs point energies and band extrema in `out/quick/data/spectrum.npz` and individual figures under `out/quick/figure/`. Peierls results are under `out/quick/comparison/`. Wannier construction writes a separate `out/projection_quick/` containing regenerated input files.
