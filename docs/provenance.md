# Provenance and paper correspondence

The numerical reference is the manuscript source `draft/main.tex`, its captions and `draft/appendices.tex`, together with the inputs and NPZ archives selected by `draft/plot_figures/sync_case_data.py`. The source paths below identify the research checkout used for migration. Everything required to run these cases is in this repository.

| Figures | Calculation behind the plotted data | Independent inputs here |
|---|---|---|
| 3–5 | Zero-field continuum plane waves, finite-field MBLL energies, band extrema, filling and gap tracking | Nine `model.dat` files and the corresponding `paper.toml` files. Symmetry-related zero-field paths and valence Chern numbers use `tools/valleys.py` |
| 6a,b | Pair-averaged zero-field continuum dispersion on one SnSe₂ M-valley torus | AA and AB SnSe₂ models, 48 × 48 map |
| 6d–g | Independent nearest-neighbor triangular TB calculation with straight-bond Peierls phases | Hoppings, actual rational fluxes, path and meshes in `cases/anisotropic_triangular` |
| 7 | Rank- and momentum-matched Peierls minus MBLL energies | Eight continuum cases with nine Wannier benchmarks. Normalization uses each continuum target's sampled zero-field bandwidth |
| 8a,b | Zero-field perturbative density matrices compared with densities from occupied finite-field MBLL eigenvectors | Four scalar/SnSe₂ groups, the central TBG pair, MoTe₂ V1 and V1–2, WSe₂ V1–2 |
| 8c–f | Isolated-group energy expansion and independent finite-field MBLL energy differences | Square, both SnSe₂ stackings and V1/V1–2 in each K-valley TMD |
| 9–16 | Zero-field Wannier orbitals and hopping models, then matched zero-field and magnetic spectra | `orbitals.npz` and Wannier90 `wannier_tb.dat` files adjacent to each other. Projection inputs and builders reproduce the individual frames |
| 17–18 | Uniform parent-band Zeeman terms and common gaps of spin/valley branches, or coupled-spin MBLL for SnSe₂ | The five moiré cases' `spin_*.toml` and `tools/spin_spectra.py` |

### Production input selection

| Public case | Continuum source under `bloch_LL_oblique/cases` | Figure data folder under `draft/plot_figures/data` |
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

### Code and scholarly attribution

- The continuum solver, input reader, single-case plotting, density and gap tracking derive from the `bloch_LL_oblique` research working tree, parent commit `ec0057246d559843914f616ea59c0b618d85f888`. `wannier_comparison`, the 3.89° SnSe₂ scripts and the TBG projection scripts supply the projection, FFT, overlap-center and magnetic phase checks. [Research repository](https://github.com/qiaokangk/bloch_LL_oblique)
- The Wannier90 importer, hopping model, zero-field Bloch matrix and oblique-gauge magnetic Hamiltonian derive from the manuscript's vendored `wannier_comparison/hofstadter_tb` working-tree snapshot. Its upstream checkout was `hofstader/hofstadter_tb` at parent commit `70e204df7d448c645c8508d1d1834c639eadfbc7`. The upstream snapshot manifest accompanies the migrated modules. [Upstream](https://github.com/hshiai/hofstadter_tb) · [Shi et al., gauge-covariant magnetic Bloch sums](https://arxiv.org/abs/2609.05646) · [Original code hashes](tb_snapshot.json)
- The weak-field command uses the research solver's zero-field Bloch derivatives, graph-projector recursion and full magnetic translation sum. The isolated-group driver, choice of ranks, energy trace and finite-field comparison are assembled here from those routines and the manuscript equations. Its paper profiles preserve the archived perturbative meshes, cutoffs, orders, group definitions and requested rational fields. The fine finite-field meshes and oscillator constants for every point were not recorded in those NPZ files. The public input exposes the chosen finite-field settings. [Gonze and Zwanziger](https://doi.org/10.1103/PhysRevB.84.064445)
- The scalar, TBG, MoTe₂, WSe₂ and SnSe₂ case READMEs identify their physical parameter sets. [Wang and Vafek](https://doi.org/10.1103/PhysRevB.108.245109) · [Song and Bernevig](https://doi.org/10.1103/PhysRevLett.129.047601) · [Jia et al.](https://doi.org/10.1103/PhysRevB.109.205121) · [Xia et al.](https://doi.org/10.1038/s41586-024-08116-2) · [Călugăru et al.](https://doi.org/10.1038/s41586-025-09187-5)

The project license is pending the maintainer's decision. The two research source snapshots contained no project-level license file. Original attribution, headers and numerical input data accompany the migration. The maintainer's checklist identifies the upstream TB modules, the group projection code, and the nine Wannier data sets to discuss with contributors before publication. Software dependencies keep their respective licenses. [Permission checklist (中文)](permissions-checklist.md)
