# MBLL solver

Compute magnetic subbands and gaps for a two-dimensional periodic continuum Hamiltonian. Supply the lattice vectors, the kinetic operator and the Fourier coefficients of the potential. The solver uses a magnetic Bloch Landau-level basis at rational flux and a plane-wave basis at zero field. It supports oblique cells, anisotropic kinetics and coupled internal components.

## Install and run a first spectrum

From a checkout, install with Python 3.11 or newer and run the square-lattice example on a CPU.

```sh
git clone https://github.com/qiaokangk/MBLL_solver.git
cd MBLL_solver
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
mbll run cases/square/quick.toml
```

Open `cases/square/out/quick/figure/spectrum.png` to see the lowest band split into magnetic subbands at five fluxes, including zero. The adjacent `data/spectrum_ranges.dat` gives the signed flux numerator, denominator, zero-based band rank and sampled lower and upper energies in eV. The momentum-resolved energies are in `data/spectrum.npz`.

## Supply your own continuum model

```sh
cp -R templates my_model
mbll check my_model/input.toml
mbll run my_model/input.toml
```

The template already contains a working scalar Hamiltonian. Set the primitive vectors in ångströms and the number of components in `input.toml`. In `model.dat`, specify the momentum centers, kinetic matrix elements and periodic potential in your chosen basis. For example, the two-layer MoTe₂ model uses the same format for a matrix-valued potential and interlayer tunneling.

```sh
mbll check cases/mote2/quick.toml
mbll run cases/mote2/quick.toml
```

Choose explicit fluxes, a thinned scan or all reduced fractions in a bounded interval. Use a flux-scaled oscillator count or a kinetic energy window to set the basis. `mbll check` prints the planned fluxes, meshes and dimensions. Input paths resolve relative to the TOML file. [Annotated input template](templates/input.toml) · [Model format, units and basis conventions](docs/input.md)

## Compare with a Wannier model

```sh
mbll compare cases/honeycomb/quick.toml
mbll compare cases/tbg/quick.toml
```

Add a Wannier90 hopping file and its orbital centers to compare Peierls and continuum subbands at the same flux, momentum and filling. Under the case output directory, `comparison/<model>/matched.npz` stores paired energies and absolute band ranks, `rms.dat` gives the error at each flux, and `comparison.png` overlays the ranges. The TBG example compares two different Wannier bases against the same pair of central flat bands. [Peierls phases and band matching](docs/input.md#wannierpeierls-comparisons)

## Weak-field expansion

```sh
mbll weak cases/square/weak_quick.toml
```

Select an isolated band group to compute the expansion of its density and energy about zero field. `coefficients.npz` stores the expansion coefficients, and `finite_field.npz` contains the direct MBLL benchmarks at the requested fluxes. [Weak-field template](templates/weak.toml) · [Normalization and observables](docs/input.md#weak-field-expansion)

The examples include four scalar lattices, five moiré continuum models and an anisotropic triangular hopping model. Their directories contain the physical parameters, quick and production settings, and commands for the supported calculations. [Browse the examples](cases/README.md)

## Verify an installation

```sh
python -m pip install -e '.[test]'
python -m pytest -q
```

The numerical checks also compare selected subbands, gaps and weak-field coefficients against stored reference values. [Validation commands and results](docs/validation.md) · [Code and data credits](docs/provenance.md)
