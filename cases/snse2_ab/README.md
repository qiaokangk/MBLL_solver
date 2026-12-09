# AB-tSnSe₂, 3.89°

Figures 5b, 6b, 7, 8, 15–16 and 18b. Călugăru et al., relaxed finite-angle first-harmonic fit 2 in Supplementary Fig. S37(b) and Table S15. Single M valley η=0, basis (layer 1 ↑, layer 1 ↓, layer 2 ↑, layer 2 ↓). a₀=3.811 Å and aM=√217 a₀. The AB tunneling phases and rotated mass tensors are in model.dat. [Călugăru et al.](https://doi.org/10.1038/s41586-025-09187-5)

The lowest Kramers pair supplies two Wannier orbitals with hopping radius 5aM. Rotate zero-field momenta by C₃ to obtain the other two valleys. Finite-field filling here is per valley.

The paper profile uses a 24 × 24 reference magnetic mesh, q_max=50, the closed range [0, 1], and N=ceil(36/|φ|). The zero-field path cutoff is 6 G_min. Its archived continuum input is `snse2_ab/input.used.toml` in the figure data. The quick profile uses the same physical parameters, a 2.5 G_min plane-wave disk and 5 fluxes.

Run from the repository root.

```sh
mbll run cases/snse2_ab/quick.toml
mbll compare cases/snse2_ab/quick.toml
python tools/build_wannier.py cases/snse2_ab/projection_quick.toml
python tools/plot_orbitals.py cases/snse2_ab/wannier/orbitals.npz
mbll weak cases/snse2_ab/weak_quick.toml
python tools/valleys.py cases/snse2_ab/quick.toml --symmetry c3 --map-size 8
python tools/spin_spectra.py cases/snse2_ab/spin_quick.toml
```

Replace `quick` with `paper` in a profile name for the production calculation. The continuum outputs point energies and band extrema in `out/quick/data/spectrum.npz` and individual figures under `out/quick/figure/`. Peierls results are under `out/quick/comparison/`. Wannier construction writes a separate `out/projection_quick/` containing regenerated input files. Each weak profile has its own output folder with density coefficients, finite-field references and susceptibility figures. Spin spectra and common gaps are stored in `out/spin_quick/spin.npz`. To reproduce the Fig. 6 pair map, run `python tools/valleys.py cases/snse2_ab/paper.toml --symmetry c3 --map-size 48 --map-cutoff 4.5 --saddle-fractions 0.29065 0.29065`.

The contour arguments are the normalized lower and upper saddle energies used for panel 6b. The map file records those contours in meV using the recomputed pair-mean bandwidth.
