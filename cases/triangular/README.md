# Triangular scalar potential

Each of the three first-star cosine terms has Fourier coefficient −3 Eₐ. The kinetic coefficient is ℏ²/(2mₑ)=3.80998212 eV Å², a=10 Å and Eₐ=0.0761996424 eV. [Wang and Vafek](https://doi.org/10.1103/PhysRevB.108.245109)

Lowest band, one Wannier orbital.

The full profile uses a 36 × 36 reference magnetic mesh, q_max=100, the closed range [0, 1], and N=ceil(48/|φ|). The zero-field path cutoff is 6 G_min. The quick profile uses the same physical parameters, a 2.5 G_min plane-wave disk and 5 fluxes.

Run from the repository root.

```sh
python solver.py run cases/triangular/quick.toml
python solver.py compare cases/triangular/quick.toml
python tools/build_wannier.py cases/triangular/projection_quick.toml
python tools/plot_orbitals.py cases/triangular/wannier/orbitals.npz
python solver.py weak cases/triangular/weak_quick.toml
```

Replace `quick` with `paper` in a profile name for the production calculation. The continuum outputs point energies and band extrema in `out/quick/data/spectrum.npz` and individual figures under `out/quick/figure/`. Peierls results are under `out/quick/comparison/`. Wannier construction writes a separate `out/projection_quick/` containing regenerated input files. Each weak profile has its own output folder with density coefficients, finite-field references and susceptibility figures.
