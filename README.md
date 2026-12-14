# MBLL solver

The solver uses magnetic Bloch Landau levels (MBLL) to compute Hofstadter subbands, wave functions and gap Chern numbers for periodic continuum models on arbitrary two-dimensional Bravais lattices. It applies a uniform perpendicular field before band projection, retaining mixing with remote bands of the continuum Hamiltonian. The same basis also treats band groups with nonzero total Chern number.

## Run a spectrum

Use Python 3.11 or newer with NumPy, SciPy, Matplotlib, threadpoolctl, tomlkit and filelock. From the repository root run

```sh
python solver.py run cases/square/quick.toml
```

Open `cases/square/out/quick/figure/spectrum.png` for the energy scatter or `hofstadter_bands.png` for the band edges. Numerical results are under `data/` in the same output directory.

In `data/spectrum.npz`, `n_ll_per_flux` gives the common oscillator count at each flux. The array `component_n_ll_per_flux` gives the actual count for each flux, channel and internal component, in that order.

## Magnetic Bloch Landau levels

For an electron of charge $-e$ with $e>0$, the model in a vector potential $\mathbf A$ is

$$
H_B=T_{\mathrm{ord}}(\mathbf K)+\sum_{\mathbf G} V_{\mathbf G}\,e^{i\mathbf G\cdot\mathbf r},
\qquad \mathbf K=-i\nabla+\frac{e}{\hbar}\mathbf A .
$$

The kinetic matrix $T$ can describe Dirac cones, anisotropic masses and higher-order dispersions. The model file specifies the momentum centers and the operator ordering (Weyl or explicit products). Each reciprocal vector $\mathbf G=m_1\mathbf b_1+m_2\mathbf b_2$ carries a Fourier matrix $V_{\mathbf G}$ that can couple layers, sublattices or spins, with $V_{-\mathbf G}=V_{\mathbf G}^{\dagger}$.

For a primitive cell of area $S_0$, write the signed flux as $\phi=B_z S_0/\Phi_0=p/q$, where $\Phi_0=h/e$ and $p/q$ is reduced with $q>0$. For $p\ne 0$, the magnetic cell spans $q\mathbf a_1$ and $\mathbf a_2$. In a lattice-adapted oblique Landau gauge, the basis at magnetic momentum $\mathbf k$ has an oscillator index $n$, a guiding-center index $r=0,\ldots,|p|-1$ and an internal component $\alpha$. Its Hamiltonian is

$$
H_{n'r'\alpha,\,nr\beta}(\mathbf k)
=\delta_{r'r}\,\mathcal T^{\alpha\beta}_{n'n}
+\sum_{\mathbf G}(V_{\mathbf G})_{\alpha\beta}\,
F_{n'n}(\mathbf G)\,D_{r'r}(\mathbf G,\mathbf k).
$$

The kinetic block $\mathcal T$ acts on the oscillator and internal indices. Each potential harmonic factors into a cyclotron form factor $F$ and a magnetic translation $D$ acting on the guiding centers. Keeping $N_\alpha^{\mathrm{LL}}$ oscillators on component $\alpha$ gives a matrix of dimension $|p|\sum_\alpha N_\alpha^{\mathrm{LL}}$. Its eigenvectors and the explicit basis orbitals determine the real-space wave functions. Magnetic translations repeat the energies, so sampling the strip spanned by $\mathbf b_1/q$ and $\mathbf b_2/q$ covers the spectrum.

At nonzero flux the scaled basis uses $N^{\mathrm{LL}}=\max\{N_{\min}^{\mathrm{LL}},\lceil c_{\mathrm{LL}}/|\phi|\rceil\}$, with `n_ll_min` and `c_ll` set in `[basis]`. For a Dirac cone, component-dependent offsets to this common count preserve oscillator pairing. In energy-window mode the solver chooses the count from the kinetic spectrum, subject to the same minimum. At zero flux it uses a plane-wave basis. [Energy-window input](templates/window.toml)

## Use a model

Each continuum case has a `full.toml` for the lattice and calculation settings and a `model.dat` for the kinetic and potential matrices. Model paths resolve relative to the input file. A scan can use explicit fluxes, the legacy sampling rule, or all reduced fractions in an interval up to a maximum denominator. Check a configuration and run it with

```sh
python solver.py check cases/mote2/full.toml
python solver.py run cases/mote2/full.toml
```

To supply your own Hamiltonian, copy the annotated input and model templates together and edit them. Set `n_components` to the dimension $M$ of the kinetic and Fourier matrices within one coupled block. Independent spin or valley blocks are channels. A model file gives its channel count on the first data line. Use ångströms and eV. The two matrix indices start at one. [Input template](templates/input.toml) · [Model format](templates/model.dat) · [Example systems](cases/README.md)

## Gaps and Chern numbers

The indirect gap above subband $j$ is $\Delta_j=\min_{\mathbf k} E_{j+1}(\mathbf k)-\max_{\mathbf k} E_j(\mathbf k)$ on the sampled mesh. A positive width gives an open gap. For independent spin or valley channels, a global gap requires a common energy interval. If $N_{\mathrm{occ}}$ magnetic subbands are filled, each contributes $1/q$ electron per primitive cell. Along a connected gap the filling satisfies

$$
\nu_{\mathrm{occ}}=\frac{N_{\mathrm{occ}}}{q}=s+C_{\mathrm{occ}}\phi,
\qquad s,C_{\mathrm{occ}}\in\mathbb{Z} .
$$

The slope in the Wannier diagram gives the occupied Chern number. For a valence-band top or a neutrality reference, the corresponding slope uses signed electron filling $\nu_{\mathrm{rel}}=(N_{\mathrm{occ}}-N_{\mathrm{ref}})/q$. At a single flux the filling fixes $C$ only modulo $q$. The solver follows overlapping gap intervals across neighboring fluxes to select the branch, so the label can depend on flux sampling.

To check that choice directly at selected fluxes, add this table to an enabled spectrum or turn it on in the square quick input.

```toml
[spectrum.chern_loop]
enabled = true
points = [{p=1, q=3, nk1=12, nk2=18}]
```

For each open internal gap among the selected bands, the solver uses occupied-state overlap determinants to sum the Berry phases of plaquettes across the full magnetic Brillouin zone $(\mathbf b_1/q,\mathbf b_2)$. The overlaps include the momentum dependence of the MBLL basis and its boundary phases. In `data/chern_loop.dat`, compare `C_loop` with `C_diophantine` from the scan. At nonzero flux, `C_natural` gives the single-flux representative in $(-q/2,q/2]$. Increase `nk1` and `nk2` to check loop convergence.

## Wannier–Peierls comparison and weak-field response

`compare` applies Peierls phases to Wannier hoppings using the orbital centers. It compares subband energies at the same fluxes and magnetic momenta as the continuum calculation. For an isolated band group, `weak` uses the Gonze–Zwanziger expansion of the periodic density operator about zero field. Its coefficients give the local density response and the energy curvature that determines orbital susceptibility.

```sh
python solver.py compare cases/square/quick.toml
python solver.py weak templates/weak.toml
```

## Citation

If you use the MBLL solver in your research, please cite the following paper.

- Tianyu Qiao, Hao Shi, and Xi Dai, *Hofstadter solver for general continuum models: Applications to scalar and moiré lattices* (2026). [arXiv:2612.17679](https://arxiv.org/abs/2612.17679) · [BibTeX](https://arxiv.org/bibtex/2612.17679)

For the Wannier–Peierls comparison (`compare`) or the anisotropic triangular tight-binding example, please also cite the Hofstadter TB paper and software.

- Hao Shi, Tianyu Qiao, Wangqian Miao, Jin-Tao Jin, Quansheng Wu, and Xi Dai, *Gauge-covariant magnetic Bloch sums for general multiorbital Hofstadter models* (2026). [arXiv:2609.05646](https://arxiv.org/abs/2609.05646) · [BibTeX](https://github.com/hshiai/hofstadter_tb#citation)
- *Hofstadter TB* (software). [hshiai/hofstadter_tb](https://github.com/hshiai/hofstadter_tb)

[License and credits](LICENSE.md)
