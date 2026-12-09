# Numerical validation

The regression fixtures are small numerical extracts from the archived spectra and response calculations. They include source filenames and checksums. The commands below read the packaged models, diagonalize them, and compare the results with those extracts. All energy differences below are absolute. These values were measured on macOS arm64 with Python 3.13.5, NumPy 2.2.5 and SciPy 1.16.0. Floating-point differences depend on BLAS and LAPACK.

## Run the checks

Activate the environment from the README and run from the checkout root.

```sh
python -m pip install -e '.[test]'
python -m pytest -q
python tools/validate_reference.py --out out/reference
python tools/validate_gaps.py
python tools/validate_honeycomb.py
python tools/validate_weak.py square triangular mote2/v1 snse2_aa
python tools/validate_weak.py square --order 6 --finite --out out/weak_sixth
```

The tests include a signed end-to-end scan with zero-field routing, a reload from the saved input in another working directory, a Wannier comparison replayed from a snapshot with nested relative paths, and an exact check of the ordered flux lists in all nine full continuum profiles. The tests also cover a narrow kinetic window containing only the 37th excited oscillator, opposite curvatures, signed Dirac truncations, anisotropic kinetic mixing, translated-cell magnetic phases and the two TBG rank selections and eight weak-field energy fits.

A separate analytic test supplies a new two-component Hamiltonian on an oblique lattice through the public input format. The matrix multiplying Kx² + Ky² has eigenvalues 1 and 3 eV Å². The test compares ten sorted subbands at every sampled momentum to the folded free dispersions at zero field and the two Landau ladders at φ = ±2/3, including the two guiding-center states per level. [Analytic continuum test](../tests/test_custom_continuum.py)

## Representative magnetic energies

At φ = 1/3, the comparison uses the production oscillator basis and the archived k mesh. For honeycomb a 24 × 24 mesh contains both the original sampled momentum and the refined band extrema. The maximum deviation from the archived continuum edges in the target band group is listed below. All nine Wannier reference spectra also reproduce their archived matched energies at the selected momentum within 2 × 10⁻¹¹ eV.

| Case | Largest continuum edge difference (eV) |
|---|---:|
| Square | 0 |
| Triangular | 0 |
| Honeycomb | 9.77 × 10⁻¹⁵ |
| Kagome | 4.55 × 10⁻¹⁵ |
| TBG | 1.08 × 10⁻¹⁵ |
| AA-tMoTe₂ | 0 |
| AA-tWSe₂ | 3.26 × 10⁻¹⁶ |
| AA-tSnSe₂ | 6.14 × 10⁻¹⁶ |
| AB-tSnSe₂ | 1.32 × 10⁻¹⁵ |

The physical difference between methods is appreciable at some fields. At half flux, the square MBLL gap is 0.067180815 eV and the one-orbital Peierls gap is 3.64 × 10⁻¹⁵ eV. For TBG, the upper gap from the central pair to the first remote band is 24.459761 meV for MBLL and 9.365810 meV for the ten-band model. The clover basis spans just the central pair. At −1/5, the sampled MoTe₂ gap below the top five fixed ranks is 0.158116 meV. Each of these numbers agrees with its respective archive to within 2 × 10⁻¹⁰ eV.

For honeycomb a 27 × 27 reference mesh gives an actual 9 × 9 mesh at q=3. It includes both K corners and gives a third gap of 0.3683726882 Eₐ. Sampling the folded extrema at ±(1/6,−1/6) gives 0.09140118640356 Eₐ on each of 18 × 18, 24 × 24 and 36 × 36 meshes. The revised archive gives 0.09140118640347 Eₐ. The full profile therefore specifies an actual 18 × 18 grid at 1/3. [Honeycomb settings](../cases/honeycomb/README.md)

## Oscillator cutoffs and Peierls phases

The energy-window tests diagonalize the full interacting Hamiltonian at k=(0,0) and (0.2,−0.1) for both signs of 1/3. They compare every level in the requested window and all adjacent sampled gaps with a basis enlarged by 24 oscillators per component. The table gives the larger change over both fields. The explicit kinetic padding is in eV. Other windows and periodic potentials require their own convergence test.

| Model | Window (eV) | Padding (eV) | Common N | Max level change (eV) | Max gap change (eV) |
|---|---|---:|---:|---:|---:|
| Square | upper 0.55 | 14 | 95 | 4.38 × 10⁻⁸ | 2.63 × 10⁻⁸ |
| MoTe₂ | lower −0.060 | 0.70 | 204 | 1.79 × 10⁻⁶ | 1.21 × 10⁻⁶ |
| AA-tSnSe₂ | upper 0.022 | 0.45 | 121 | 8.20 × 10⁻⁷ | 6.68 × 10⁻⁷ |
| TBG | [−0.035, 0.035] | 0.55 | 92 | 1.66 × 10⁻⁵ | 2.04 × 10⁻⁵ |

In TBG the positive-field counts are (92,93,92,93) and reverse within each layer at negative field. The phase tests project straight real-space Peierls bonds independently onto magnetic Bloch states in two translated bra cells. For kagome, MoTe₂ and AB-SnSe₂ the resulting matrices agree with the production magnetic Hamiltonian at fields 0, 1, −1/3 and 2/5 within 2 × 10⁻¹² eV. Both TBG Wannier models compare the same 2q central continuum levels.

## Triangular hopping models, valley maps and weak-field expansion

```sh
mbll triangular cases/anisotropic_triangular/paper.toml
python tools/valleys.py cases/snse2_aa/paper.toml --symmetry c3 --map-size 48 --map-cutoff 4.5 --saddle-fractions 0.0001 0.6526
python tools/valleys.py cases/snse2_ab/paper.toml --symmetry c3 --map-size 48 --map-cutoff 4.5 --saddle-fractions 0.29065 0.29065
```

All four triangular TB models ran at all 249 configured flux points. Each produces 5,456 band ranges. The largest edge difference from the reference archive is 8.89 × 10⁻¹⁶ t. The gap fractions, integer labels and links agree at every field. Open-orbit bandwidth fractions are 0, 0, 0.320000 and 0.661157. Both SnSe₂ 48 × 48 continuum maps agree point by point with the archived four bands. The velocity ratios are 4.33887586 (AA) and 1.51322621 (AB). The three-valley paths use a separate 6 G_min cutoff. The maximum path-energy difference is 9.52 × 10⁻¹⁵ eV.

On the archived perturbative meshes, the second-order energy coefficients for square, triangular, MoTe₂ V1 and AA-SnSe₂ are −0.000851749906, 0.033376423938, −0.004546585681 and 0.004595120358 eV per cell, respectively. The largest difference over orders 0–2 is 2.18 × 10⁻¹⁶ eV per cell. For square, every 32 × 32 density coefficient through order six and each energy coefficient agrees with the archive on the reference installation. The largest integrated-charge coefficient difference is 9.52 × 10⁻¹⁴.

At φ=1/10 the square finite-field energy differs by 2.38 × 10⁻¹¹ eV per cell, and the RMS difference between direct density maps is 1.61 × 10⁻⁶ in S₀ρ. The computed map integrates to one electron per cell. Within this run the sixth-order density differs from direct MBLL by 9.76249 × 10⁻⁵ RMS. The weak-field archives specify perturbative quadratures, orders, group ranks and fluxes. They do not give the fine MBLL mesh and oscillator constant at each finite reference field. The public weak profiles explicitly set the continuum reference mesh and inverse-flux coefficient. [Weak-field method and provenance](provenance.md)

The weak-field energy fits were also tested using the independent archived MBLL energy series. The even-energy fits use degree 3 in φ² through 1/30 for square, degree 2 through 1/46 for triangular, and degree 1 through 1/30 for both SnSe₂ stackings. The signed-field fits use degree 4 (V1) or 6 (V1–2) through |φ|=1/10 for MoTe₂, and degree 4 through |φ|=1/30 for both WSe₂ groups. The recomputed intercepts, linear and quadratic coefficients agree with the recorded values within 2 × 10⁻¹² eV plus a relative tolerance of 10⁻⁹. This check uses archived input energies and independently tests the extraction from them.

## Coverage of the runs

A fresh clone from the private GitHub remote was installed into an isolated Python 3.13.5 environment with NumPy 2.5.5, SciPy 1.18.1 and Matplotlib 3.11.2. All 21 tests passed. In this installation all nine quick spectra produced figures, all nine Wannier comparisons produced matched tables and zero-field path overlays, and a copy of the input template ran from outside the checkout. The maximum 1/3 continuum edge difference across cases was 1.46 × 10⁻¹⁴ eV. The 18, 24 and 36 honeycomb meshes all gave 0.09140118640355 Eₐ. In the square sixth-order test the largest difference in a density coefficient anywhere on the grid was 8.63 × 10⁻¹⁰, and the direct finite-field density RMS difference was 1.61 × 10⁻⁶.

The quick profiles for all nine continuum models produced numerical spectra and single-case figures. All eight eligible continuum cases ran through the comparison command and produced nine Wannier benchmarks. The quick runs also cover the nine weak-field band groups, the five spin profiles, the five valley extensions, all nine Wannier constructions including both TBG models, and their orbital plots. Each case README gives the commands and output paths.

The production square Wannier construction ran on its 39 × 39 mesh with a 7 G_min disk and a hopping radius of 6a. The reconstruction gave the archived 25 bonds and the same center. Its energies at Γ, (0.21,−0.27) and (0.5,0.5) agree with the distributed Wannier model to 3.45 × 10⁻¹⁵ eV.

The complete production runs performed here comprise the four triangular hopping scans, the two SnSe₂ continuum maps and three-valley paths, and the square Wannier construction. The full nine continuum butterflies, full-field Wannier comparisons, other production Wannier projections, full-field spin scans and complete high-order weak-field and direct-reference sweeps remain to be rerun. The individual tests above identify the production fluxes, orders and grids that have been checked.
