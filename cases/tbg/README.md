# Twisted bilayer graphene, 1.05°

Song–Bernevig Bistritzer–MacDonald model, +K, one spin, basis (A1,B1,A2,B2). The intralayer Pauli matrices are unrotated. ℏvF = 5.944 eV Å, |K| = 1.703 Å⁻¹ and w₀/w₁ = 88/110 meV. The positive-field ladder has (N,N+1) per layer. [Song and Bernevig](https://doi.org/10.1103/PhysRevLett.129.047601)

The continuum keeps remote bands. Both TB models target the central pair. The 33 × 33 ten-band construction retains four remote states on each side, uses plane-wave radius 4.5 and hopping radius 14aM. The clover model uses a shifted 81 × 81 mesh, radius 5.5 and hopping radius 10aM.

The full profile uses a 24 × 24 reference magnetic mesh, q_max=50, the closed range [0, 1], and N=ceil(50/|φ|). The zero-field path cutoff is 6 G_min. The quick profile uses the same physical parameters, a 2.5 G_min plane-wave disk and 5 fluxes.

Run from the repository root.

```sh
python solver.py run cases/tbg/quick.toml
python solver.py compare cases/tbg/quick.toml
python cases/tbg/construct.py cases/tbg/projection_quick.toml
python tools/plot_orbitals.py cases/tbg/ten_sym/orbitals.npz
python tools/plot_orbitals.py cases/tbg/clover/orbitals.npz
python solver.py weak cases/tbg/weak_quick.toml
python tools/valleys.py cases/tbg/quick.toml --symmetry tr
python tools/spin_spectra.py cases/tbg/spin_quick.toml
```

Replace `quick` with `paper` in a profile name for the production calculation. The continuum outputs point energies and band extrema in `out/quick/data/spectrum.npz` and individual figures under `out/quick/figure/`. Peierls results are under `out/quick/comparison/`. Wannier construction writes a separate `out/projection_quick/` containing regenerated input files. Each weak profile has its own output folder with density coefficients, finite-field references and susceptibility figures. Spin spectra and common gaps are stored in `out/spin_quick/spin.npz`.

The production Wannier diagram shows relative electron filling from −2 to 2 for one spin and one valley. The central-pair zoom uses ±4.43628441 meV and the open filling interval (−1, 1). The spin profile includes both valleys per spin and writes `spin_gaps_zoom.png` over (−4, 4). [Redraw commands and point counts](../../docs/wannier-gaps.md#signed-filling-in-the-moiré-orbital-diagrams)
