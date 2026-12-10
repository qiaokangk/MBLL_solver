# AA-tSnSe₂, 3.89°

Călugăru et al., relaxed finite-angle first-harmonic fit 2 in Supplementary Fig. S31(b) and Table S11. Single M valley η=0, basis (layer 1 ↑, layer 1 ↓, layer 2 ↑, layer 2 ↓). a₀=3.811 Å and aM=√217 a₀. Both layer-dependent mass tensors, their momentum shifts and all Fourier matrices are in model.dat. [Călugăru et al.](https://doi.org/10.1038/s41586-025-09187-5)

The lowest Kramers pair supplies two Wannier orbitals with hopping radius 5aM. Rotate zero-field momenta by C₃ to obtain the other two valleys. Finite-field filling here is per valley.

The full profile uses a 12 × 96 reference magnetic mesh, q_max=50, the closed range [0, 1], and N=ceil(36/|φ|). The zero-field path cutoff is 6 G_min. The quick profile uses the same physical parameters, a 2.5 G_min plane-wave disk and 5 fluxes.

Run from the repository root.

```sh
python solver.py run cases/snse2_aa/quick.toml
python solver.py compare cases/snse2_aa/quick.toml
python tools/build_wannier.py cases/snse2_aa/projection_quick.toml
python tools/plot_orbitals.py cases/snse2_aa/wannier/orbitals.npz
python solver.py weak cases/snse2_aa/weak_quick.toml
python tools/valleys.py cases/snse2_aa/quick.toml --symmetry c3 --map-size 8
python tools/spin_spectra.py cases/snse2_aa/spin_quick.toml
```

Replace `quick` with `paper` in a profile name for the production calculation. The continuum outputs point energies and band extrema in `out/quick/data/spectrum.npz` and individual figures under `out/quick/figure/`. Peierls results are under `out/quick/comparison/`. Wannier construction writes a separate `out/projection_quick/` containing regenerated input files. Each weak profile has its own output folder with density coefficients, finite-field references and susceptibility figures. Spin spectra and common gaps are stored in `out/spin_quick/spin.npz`. To map the mean energy of the conduction pair, run `python tools/valleys.py cases/snse2_aa/paper.toml --symmetry c3 --map-size 48 --map-cutoff 4.5 --saddle-fractions 0.0001 0.6526`.

The contour arguments set the lower and upper saddle energies as fractions of the pair-mean bandwidth. The map file records those contours in meV using the recomputed pair-mean bandwidth.
