# Code and data provenance

The examples contain their continuum Hamiltonians, numerical settings and optional Wannier inputs. The paths below identify the datasets and research code used to prepare them. Numerical reference files record the original archive names and checksums.

## Calculation methods

- **Continuum spectra.** The zero-field branch diagonalizes plane waves. At nonzero flux MBLL gives the energies, magnetic subband edges and gaps. The SnSe₂ valley maps use the mean of the two lowest zero-field conduction bands.
- **Tight binding.** The matched spectra use straight-bond Peierls phases with Wannier hopping amplitudes and centers. The anisotropic triangular example takes its hoppings directly from the input. Orbital maps come from the separate zero-field projection calculations.
- **Weak field.** A zero-field density-matrix expansion gives the energy and density coefficients of an isolated band group. Direct finite-field MBLL energies and densities provide an independent comparison.
- **Spin and valleys.** The moiré examples can compute spin-resolved spectra and common gaps. The SnSe₂ Hamiltonians include the coupled spins in the continuum basis.

## Model and benchmark sources

| Public case | Continuum source under `bloch_LL_oblique/cases` | Reference archive under `draft/plot_figures/data` |
|---|---|---|
| square, triangular, honeycomb, kagome | Corresponding scalar case | Same names |
| tbg | `tbg_bm/theta_1p05_song_bernevig`, positive-field production scan | `tbg_song_bernevig` |
| mote2 | `mote2`, +K FH+SH valence fit | `mote2` |
| wse2 | `tWSe2`, zero-bias commensurate m=10 fit | `twse2_3p15` |
| snse2_aa | `snse2_aa/theta_3p89/field`, valley 0 | `snse2` |
| snse2_ab | `snse2_ab/theta_3p89/field`, valley 0 | `snse2_ab` |
| anisotropic_triangular | `snse2_ab/theta_3p89/field/anisotropic_triangular.py` | `snse2_anisotropy` |
| weak-field cases | Zero-field density-matrix recursion and finite-field wave functions | `weak_field_suite/pert_*`, `density_ll_*`, `energy_ll_*` |

The continuum model files serialize the kinetic monomials, their element-wise momentum origins, and the Fourier matrices from the selected `input.used.toml`. Each model header names the basis and fit. The reference fixtures give the original spectrum filename and SHA-256 alongside the numerical extracts. Honeycomb uses its revised extrema. The changed public grid is documented in its case README.

The square, triangular, honeycomb, kagome and MoTe₂ Wannier inputs originate from each continuum case's `wannier/`. Both SnSe₂ inputs use `wannier/2band/` at 3.89°. TBG uses the ten-band `models/ten_sym/wannier` and two-band `models/clover_localized_r10/wannier` at the Song–Bernevig parameters. Its orbital maps come from `wannier_comparison/tbg_supplement/data/1p05_song_bernevig/{ten_sym,clover_localized}`. The map checksums and byte-preserved hopping file checksums are listed in the [data manifest](data_sources.json).

## Code and scholarly attribution

- The continuum solver, input reader, single-case plotting, density and gap tracking derive from the `bloch_LL_oblique` research working tree, parent commit `ec0057246d559843914f616ea59c0b618d85f888`. `wannier_comparison`, the 3.89° SnSe₂ scripts and the TBG projection scripts supply the projection, FFT, overlap-center and magnetic phase checks. [Research repository](https://github.com/qiaokangk/bloch_LL_oblique)
- The Wannier90 importer, hopping model, zero-field Bloch matrix and oblique-gauge magnetic Hamiltonian derive from the research checkout’s vendored `wannier_comparison/hofstadter_tb` working-tree snapshot. Its upstream parent is `hshiai/hofstadter_tb` commit `70e204df7d448c645c8508d1d1834c639eadfbc7`. On 2026-12-11 the maintainer confirmed that the upstream collaborators permitted this implementation to be distributed as part of MBLL_solver. [Upstream](https://github.com/hshiai/hofstadter_tb) · [Shi et al., gauge-covariant magnetic Bloch sums](https://arxiv.org/abs/2609.05646) · [Original code hashes](tb_snapshot.json)
- The weak-field command uses the research solver's zero-field Bloch derivatives, graph-projector recursion and full magnetic translation sum. The isolated-group driver, choice of ranks, energy trace and finite-field comparison are assembled here from those routines and the manuscript equations. Its full profiles retain the archived perturbative meshes, cutoffs, orders, group definitions and requested rational fields. The fine finite-field meshes and oscillator constants for every point were not recorded in those NPZ files. The public input exposes the chosen finite-field settings. [Gonze and Zwanziger](https://doi.org/10.1103/PhysRevB.84.064445)
- The scalar, TBG, MoTe₂, WSe₂ and SnSe₂ case READMEs identify their physical parameter sets. [Wang and Vafek](https://doi.org/10.1103/PhysRevB.108.245109) · [Song and Bernevig](https://doi.org/10.1103/PhysRevLett.129.047601) · [Jia et al.](https://doi.org/10.1103/PhysRevB.109.205121) · [Xia et al.](https://doi.org/10.1038/s41586-024-08116-2) · [Călugăru et al.](https://doi.org/10.1038/s41586-025-09187-5)

## Code and data permissions

The project-owned solver code is licensed under MIT. The embedded TB implementation is distributed with the upstream collaborators’ permission. [License scope and MIT text](../LICENSE.md)

The separately sourced projection and TB example code, nine packaged Wannier data sets and TB benchmark extracts have separate entries in the permissions checklist. It records outstanding public redistribution terms alongside the source files. [File-by-file permission checklist (中文)](permissions-checklist.md)
