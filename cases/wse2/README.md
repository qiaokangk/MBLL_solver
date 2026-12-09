# AA-tWSe₂, commensurate 3.15°

Figures 4c, 8 and 17c. The zero-bias calculation uses the first-star parameters of Devakul et al. and the +K convention of Eqs. (1)–(3) in the Methods of Xia et al. The commensurate cell has m=10 (3.149657°) and the spin-up basis is (bottom, top). The valence mass is 0.45 mₑ, V = 9 meV, w = 18 meV, ψ = +128° and a₀ = 3.317 Å. [Devakul et al.](https://doi.org/10.1038/s41467-021-27042-9) · [Xia et al.](https://doi.org/10.1038/s41586-024-08116-2)

Each of the three highest +K valence bands has C=+1. Their total C=+3 obstructs an isolated three-band single-valley Wannier description. The paper benchmarks this case with MBLL and the weak-field expansion.

The paper profile uses a 24 × 24 reference magnetic mesh, q_max=50, the closed range [-1, 1], and N=ceil(36/|φ|). The zero-field path cutoff is 6 G_min. Its archived continuum input is `twse2_3p15/input.used.toml` in the figure data. The quick profile uses the same physical parameters, a 2.5 G_min plane-wave disk and 6 fluxes.

Run from the repository root.

```sh
mbll run cases/wse2/quick.toml
mbll weak cases/wse2/weak_v12_quick.toml
mbll weak cases/wse2/weak_v1_quick.toml
python tools/valleys.py cases/wse2/quick.toml --symmetry tr --chern-mesh 12
python tools/spin_spectra.py cases/wse2/spin_quick.toml
```

Replace `quick` with `paper` in a profile name for the production calculation. The continuum outputs point energies and band extrema in `out/quick/data/spectrum.npz` and individual figures under `out/quick/figure/`. Each weak profile has its own output folder with density coefficients, finite-field references and susceptibility figures. Spin spectra and common gaps are stored in `out/spin_quick/spin.npz`. For the paper valence topology, repeat the valley command with `paper.toml` and `--chern-mesh 24` and `48`.
