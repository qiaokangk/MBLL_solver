# Example systems

These are the systems studied in the accompanying manuscript. Its citation will be added when the preprint is available. Continuum parameters and their literature sources are given in each model file.

| Case | System |
|---|---|
| [Square](square/full.toml) | Square scalar potential |
| [Triangular](triangular/full.toml) | Triangular scalar potential |
| [Honeycomb](honeycomb/full.toml) | Honeycomb scalar potential |
| [Kagome](kagome/full.toml) | Kagome scalar potential |
| [TBG](tbg/full.toml) | Twisted bilayer graphene, central flat bands |
| [AA-tMoTe₂](mote2/full.toml) | Twisted MoTe₂, K-valley valence bands |
| [AA-tWSe₂](wse2/full.toml) | Twisted WSe₂, K-valley valence bands |
| [AA-tSnSe₂](snse2_aa/full.toml) | AA-stacked twisted SnSe₂, M-valley conduction bands |
| [AB-tSnSe₂](snse2_ab/full.toml) | AB-stacked twisted SnSe₂, M-valley conduction bands |
| [Anisotropic triangular](anisotropic_triangular/full.toml) | Triangular tight-binding model with inequivalent bond directions |

Run a continuum case with `python solver.py run cases/<case>/full.toml`. Use `compare` when the input includes a Wannier model. The TBG ten-band and clover models both select the same central pair. The square case also includes a short [quick input](square/quick.toml).

Additional inputs are named by calculation. From the repository root, for example

```sh
python solver.py weak cases/square/weak.toml
python tools/spin_spectra.py cases/mote2/spin.toml
python tools/build_wannier.py cases/square/projection.toml
python solver.py triangular cases/anisotropic_triangular/full.toml
```
