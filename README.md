# MBLL solver

Compute magnetic subbands and gaps for a two-dimensional periodic continuum Hamiltonian. Supply the lattice vectors, the kinetic operator and the Fourier coefficients of the potential. The solver uses a magnetic Bloch Landau-level basis at rational flux and a plane-wave basis at zero field. It supports oblique cells, anisotropic kinetics and coupled internal components.

## Run a first spectrum

Use Python 3.11 or newer with NumPy ≥1.24, SciPy ≥1.10, Matplotlib ≥3.7, threadpoolctl ≥3, tomlkit ≥0.12 and filelock ≥3. From the repository root, run the square-lattice example on a CPU.

```sh
python solver.py run cases/square/quick.toml
```

Open `cases/square/out/quick/figure/spectrum.png` to see the sampled energies at five fluxes, including zero. In the same folder, `hofstadter_bands.png` shows the span of each subband from its lowest to highest sampled energy. The band edges are in `data/hofstadter_bands.dat` and the momentum-resolved energies are in `data/spectrum.npz`, both under `cases/square/out/quick/`.

## Supply your own continuum model

Copy the `templates` directory to `my_model`, then check and run its input.

```sh
python solver.py check my_model/input.toml
python solver.py run my_model/input.toml
```

The template already contains a working scalar Hamiltonian. Set the primitive vectors in ångströms and the number of components in `input.toml`. In `model.dat`, specify the momentum centers, kinetic matrix elements and periodic potential in your chosen basis. For example, the two-layer MoTe₂ model uses the same format for a matrix-valued potential and interlayer tunneling.

```sh
python solver.py check cases/mote2/quick.toml
python solver.py run cases/mote2/quick.toml
```

Choose explicit fluxes, a thinned scan or all reduced fractions in a bounded interval. Use a flux-scaled oscillator count or a kinetic energy window to set the basis. `python solver.py check` prints the planned fluxes, meshes and dimensions. To run from another directory, pass the paths to `solver.py` and your input TOML. Paths inside the TOML resolve relative to that file. [Annotated input template](templates/input.toml) · [Model format, units and basis conventions](docs/input.md)

## Compare with a Wannier model

```sh
python solver.py compare cases/honeycomb/quick.toml
python solver.py compare cases/tbg/quick.toml
```

Add a Wannier90 hopping file and its orbital centers to compare Peierls and continuum subbands at the same flux, momentum and filling. Under the case output directory, `comparison/<model>/matched.npz` stores paired energies and absolute band ranks, `rms.dat` gives the error at each flux, and `comparison.png` overlays the ranges. The TBG example compares two different Wannier bases against the same pair of central flat bands. [Peierls phases and band matching](docs/input.md#wannierpeierls-comparisons)

## Weak-field expansion

```sh
python solver.py weak cases/square/weak_quick.toml
```

Select an isolated band group to compute the expansion of its density and energy about zero field. `coefficients.npz` stores the expansion coefficients, and `finite_field.npz` contains the direct MBLL benchmarks at the requested fluxes. [Weak-field template](templates/weak.toml) · [Normalization and observables](docs/input.md#weak-field-expansion)

The examples include four scalar lattices, five moiré continuum models and an anisotropic triangular hopping model. Their directories contain the physical parameters, quick and production settings, and commands for the supported calculations. [Browse the examples](cases/README.md)

## Run the tests

The test suite also requires pytest ≥7.

```sh
python -m pytest -q
```

The numerical checks also compare selected subbands, gaps and weak-field coefficients against stored reference values. [Validation commands and results](docs/validation.md) · [Code and data credits](docs/provenance.md)

The project-owned solver code is available under MIT. To cite a calculation, give the solver version or Git commit and the source of the model parameters you used. [License and permissions](LICENSE.md) · [Software citation](CITATION.cff)
