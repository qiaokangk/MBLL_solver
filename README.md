# MBLL solver

Compute magnetic subbands and gap Chern numbers for two-dimensional periodic continuum models. The solver uses magnetic Bloch Landau levels at rational flux and plane waves at zero field.

## Run a spectrum

Use Python 3.11 or newer with NumPy, SciPy, Matplotlib, threadpoolctl, tomlkit and filelock. From the repository root run

```sh
python solver.py run cases/square/quick.toml
```

Open `cases/square/out/quick/figure/spectrum.png` for the energy scatter or `hofstadter_bands.png` for the band edges. Numerical results are under `data/` in the same output directory.

## Use a model

Each continuum case has a `full.toml` for the lattice and calculation settings and a `model.dat` for the kinetic and potential matrices. Model paths resolve relative to the input file. Check a configuration, run it, or compare continuum and Wannier bands with

```sh
python solver.py check cases/mote2/full.toml
python solver.py run cases/mote2/full.toml
python solver.py compare cases/square/quick.toml
```

To supply your own Hamiltonian, copy the annotated input and model templates together and edit them. Use ångströms and eV. The two matrix indices start at one. [Input template](templates/input.toml) · [Model format](templates/model.dat) · [Example systems](cases/README.md)

## Check selected gaps

Add this table to an enabled spectrum, or turn it on in the square quick input.

```toml
[spectrum.chern_loop]
enabled = true
points = [{p=1, q=3, nk1=12, nk2=18}]
```

Each grid spans the full magnetic Brillouin zone along `b1/q` and `b2`. The solver checks every positive internal gap among the selected bands. In `data/chern_loop.dat`, compare `C_loop` with `C_diophantine` from the scan or `C_natural` from the single-flux window. Increase the grid to check convergence. [License and credits](LICENSE.md)
