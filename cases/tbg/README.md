# Twisted bilayer graphene, 1.05°

Figures 4a, 7, 8, 11–12 and 17a. Song–Bernevig Bistritzer–MacDonald model, +K, one spin, basis (A1,B1,A2,B2). The intralayer Pauli matrices are unrotated. ℏvF = 5.944 eV Å, |K| = 1.703 Å⁻¹ and w₀/w₁ = 88/110 meV. The positive-field ladder has (N,N+1) per layer. [Song and Bernevig](https://doi.org/10.1103/PhysRevLett.129.047601)

The continuum keeps remote bands. Both TB models target the central pair. The 33 × 33 ten-band construction retains four remote states on each side, uses plane-wave radius 4.5 and hopping radius 14aM. The clover model uses a shifted 81 × 81 mesh, radius 5.5 and hopping radius 10aM.

The paper profile uses a 24 × 24 reference magnetic mesh, q_max=50, the closed range [0, 1], and N=ceil(50/|φ|). The zero-field path cutoff is 6 G_min. Its archived continuum input is `tbg_song_bernevig/input.used.toml` in the figure data. The quick profile uses the same physical parameters, a 2.5 G_min plane-wave disk and 5 fluxes.

Run from the repository root.

```sh
mbll run cases/tbg/quick.toml
mbll compare cases/tbg/quick.toml
python cases/tbg/construct.py cases/tbg/projection_quick.toml
python tools/plot_orbitals.py cases/tbg/ten_sym/orbitals.npz
python tools/plot_orbitals.py cases/tbg/clover/orbitals.npz
mbll weak cases/tbg/weak_quick.toml
python tools/valleys.py cases/tbg/quick.toml --symmetry tr
python tools/spin_spectra.py cases/tbg/spin_quick.toml
```

Replace `quick` with `paper` in a profile name for the production calculation. The continuum outputs point energies and band extrema in `out/quick/data/spectrum.npz` and individual figures under `out/quick/figure/`. Peierls results are under `out/quick/comparison/`. Wannier construction writes a separate `out/projection_quick/` containing regenerated input files. Each weak profile has its own output folder with density coefficients, finite-field references and susceptibility figures. Spin spectra and common gaps are stored in `out/spin_quick/spin.npz`.
