# AA-tMoTe₂, 3.15°

The AA continuum calculation uses a 3.15° moiré cell and the FH+SH amplitudes fitted at 3.89° in Table I of Jia et al. The +K spin-up basis is (bottom, top). The valence kinetic mass is 0.62 mₑ. V₁ = 7.94, w₁ = −10.77, V₂ = 20.0 and w₂ = 10.21 meV, ψ = −88.43°. The monolayer constant is 3.52 Å. [Jia et al.](https://doi.org/10.1103/PhysRevB.109.205121)

The Wannier target contains the three highest valence bands. The highest two individual Chern numbers are +1 and −1. Weak-field inputs distinguish V1 and V1–2.

The production Wannier diagram uses relative electron filling from −3 to 0. Zero is the valence top. The quick profile displays the positive hole count. [Redraw commands and point counts](../../docs/wannier-gaps.md#signed-filling-in-the-moiré-orbital-diagrams)

The full profile uses a 24 × 24 reference magnetic mesh, q_max=50, the closed range [-1, 1], and N=ceil(36/|φ|). The zero-field path cutoff is 6 G_min. The quick profile uses the same physical parameters, a 2.5 G_min plane-wave disk and 6 fluxes.

Run from the repository root.

```sh
python solver.py run cases/mote2/quick.toml
python solver.py compare cases/mote2/quick.toml
python tools/build_wannier.py cases/mote2/projection_quick.toml
python tools/plot_orbitals.py cases/mote2/wannier/orbitals.npz
python solver.py weak cases/mote2/weak_v12_quick.toml
python solver.py weak cases/mote2/weak_v1_quick.toml
python tools/valleys.py cases/mote2/quick.toml --symmetry tr --chern-mesh 12
python tools/spin_spectra.py cases/mote2/spin_quick.toml
```

Replace `quick` with `paper` in a profile name for the production calculation. The continuum outputs point energies and band extrema in `out/quick/data/spectrum.npz` and individual figures under `out/quick/figure/`. Peierls results are under `out/quick/comparison/`. Wannier construction writes a separate `out/projection_quick/` containing regenerated input files. Each weak profile has its own output folder with density coefficients, finite-field references and susceptibility figures. Spin spectra and common gaps are stored in `out/spin_quick/spin.npz`. To check Chern-number convergence, repeat the valley command with `paper.toml` on 24 × 24 and 48 × 48 meshes.
