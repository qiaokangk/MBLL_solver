# MBLL solver

Compute Hofstadter subbands of a two-dimensional periodic continuum Hamiltonian on an oblique lattice. A magnetic Bloch Landau-level basis handles nonzero rational flux. A reciprocal plane-wave solver handles zero field. The same case can supply Wannier hopping data for a Peierls comparison and specify an isolated band group for a weak-field expansion.

## Install and run the square lattice

Use Python 3.11 or newer. Run the following from a checkout. The calculation runs locally on a CPU.

```sh
git clone https://github.com/qiaokangk/MBLL_solver.git
cd MBLL_solver
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
mbll run cases/square/quick.toml
```

Open `cases/square/out/quick/figure/spectrum.png` to see the five sampled fluxes. The same directory contains the zero-field dispersion and a Wannier diagram of the gaps. The underlying subband edges are in `cases/square/out/quick/data/spectrum_ranges.dat`. Each row gives the numerator, denominator, zero-based band rank, minimum and maximum energy in eV.

## Run a moiré model or replace it with your own

```sh
mbll check cases/mote2/quick.toml
mbll run cases/mote2/quick.toml
cp -R templates my_model
mbll run my_model/input.toml --out my_model/out/first_run
```

The MoTe₂ case reads a two-layer kinetic operator and periodic potential from `cases/mote2/model.dat`. In your copy, edit `model.dat`, set the number of internal components in `input.toml`, and set the two real-space lattice vectors in ångströms. Then choose a flux range, band selection and basis cutoff. `mbll check` reports the resulting signed fluxes, meshes and Hamiltonian dimensions. Relative model paths are resolved at the TOML file, so an absolute input path works from any working directory. The template lists available fields, defaults, units and conditions. [Annotated input](templates/input.toml) · [External Hamiltonian format](docs/input.md)

## Compare magnetic subbands

```sh
mbll compare cases/tbg/quick.toml
mbll compare cases/honeycomb/quick.toml
```

Each Wannier model produces a `comparison/<model>/matched.npz` table with both energies, both absolute ranks and the shared magnetic momentum. `rms.dat` gives the error at each flux. `comparison.png` overlays matched ranges and `rms.png` shows the RMS in percent of the sampled zero-field target bandwidth when the scan includes zero. If a chemical-zone path is enabled, `zero_field_path.npz` and its figure compare the two zero-field dispersions on that path. For TBG, the ten-orbital and two-orbital clover comparisons use exactly the same continuum flat pair. [Peierls convention and ranks](docs/input.md#wannierpeierls-comparisons)

## Paper cases

Run `mbll run cases/NAME/quick.toml` for a short calculation, or replace `quick.toml` with `paper.toml` for the production settings. Both read the same physical Hamiltonian. The full scans can involve thousands of oscillator states per component. Each case README gives commands, model provenance, numerical parameters and outputs.

| Case | Continuum result | Independent comparison or expansion |
|---|---|---|
| [Square](cases/square) | Fig. 3a, lowest band | One Wannier orbital, Figs. 7, 9–10. Weak field, Fig. 8 |
| [Triangular](cases/triangular) | Fig. 3b, lowest band | One orbital, Figs. 7, 9–10. Weak field, Fig. 8 |
| [Honeycomb](cases/honeycomb) | Fig. 3c, lowest pair | Two orbitals, Figs. 7, 9–10. Revised third gap at 1/3 |
| [Kagome](cases/kagome) | Fig. 3d, lowest three | Three orbitals, Figs. 7, 9–10 |
| [TBG, 1.05°](cases/tbg) | Fig. 4a, +K | Ten-band and clover, Figs. 7, 11–12. Weak field, Fig. 8 |
| [AA-tMoTe₂, 3.15°](cases/mote2) | Fig. 4b, +K valence | Three orbitals, Figs. 7, 13–14. Weak field, Fig. 8 |
| [AA-tWSe₂, 3.15°](cases/wse2) | Fig. 4c, +K valence | Valence-group weak field, Fig. 8 |
| [AA-tSnSe₂, 3.89°](cases/snse2_aa) | Fig. 5a, M-valley conduction pair. Fig. 6a dispersion | Two orbitals, Figs. 7, 15–16. Weak field, Fig. 8 |
| [AB-tSnSe₂, 3.89°](cases/snse2_ab) | Fig. 5b, M-valley conduction pair. Fig. 6b dispersion | Two orbitals, Figs. 7, 15–16. Weak field, Fig. 8 |
| [Anisotropic triangular hopping](cases/anisotropic_triangular) | Fig. 6c–g specifies a nearest-neighbor TB model | Four hopping ratios, computed directly with the Peierls solver |

The moiré cases also include the spin-resolved calculations of Figs. 17–18. Figure numbers refer to the manuscript accompanying this implementation. The repository generates individual system figures. [Source mapping and credits](docs/provenance.md)

## Weak-field expansion and Fig. 6

```sh
mbll weak cases/square/weak_quick.toml
mbll weak cases/mote2/weak_v1_quick.toml
mbll triangular cases/anisotropic_triangular/quick.toml
```

The weak-field command expands the isolated-group density operator on a zero-field plane-wave mesh. It computes real-space density and energy coefficients through the requested order, then compares with finite-field MBLL states at the specified fluxes. `coefficients.npz` contains the integrated charge, energy and density coefficients. `finite_field.npz` contains the direct energies and densities, gap status, density errors and two definitions of sheet susceptibility. The triangular command computes zero-field dispersions, open-orbit windows and magnetic subbands for the four hopping ratios. [Weak-field inputs](templates/weak.toml) · [Calculation and normalization](docs/input.md#weak-field-expansion)

## Verify a checkout

```sh
python -m pip install -e '.[test]'
python -m pytest -q
python tools/validate_reference.py --out out/reference
python tools/validate_honeycomb.py
python tools/validate_gaps.py
python tools/validate_weak.py
python tools/validate_weak.py square --order 6 --finite --out out/weak_sixth
```

The verification commands recompute data from the packaged inputs. The reference values are small extracts from the archives used for the figures. [Numerical results and scope of the reruns](docs/validation.md)
