# Input and output conventions

## Continuum Hamiltonian

The chemical cell has right-handed Cartesian vectors `a1_A`, `a2_A` in Å and reciprocal vectors satisfying `aᵢ·bⱼ = 2πδᵢⱼ`. Energies and Fourier coefficients are in eV. The dimensionless signed flux is `φ = B_z S₀/(h/e)` with positive cell area S₀. Input and output energies for the dichalcogenide valence bands are electron energies. The label V1 denotes the highest of them.

A main TOML file selects the lattice, internal dimension `flavors`, external model path, basis, calculation and plotting tasks. Each coupled block uses the internal basis order stated on the first line of its model file. Independent external channels are direct sums. The scalar, moiré, and inline alternatives use the same internal representations. See the fully commented [TOML template](../templates/input.toml).

### Sparse external model

A UTF-8 text file with suffix `.dat` contains one integer channel count and then the following records for every channel. Blank lines and text after `#` are ignored. Matrix indices `i,j` start at **one**. Omitted entries and centers are zero.

```text
frame ordering n_centers n_kinetic n_Fourier
i j k0x k0y                 # repeat n_centers times
m n i j real imag           # repeat n_kinetic times for weyl
g1 g2 i j real imag         # repeat n_Fourier times
```

- `frame = cartesian` uses laboratory x,y. In `perp_parallel`, the second coordinate is along a₂ and the first is its clockwise perpendicular. Centers are components in that frame in Å⁻¹. A center is attached to a **matrix element**. Specify centers for both off-diagonal kinetic entries when a shifted Dirac cone couples A and B. To convert primitive reciprocal fractions `u,v`, form `u b₁ + v b₂` and take its components in the chosen frame.
- With `weyl`, integers `m,n ≥ 0` give the completely symmetrized powers of `Kx−k0x, Ky−k0y`. Coefficients have units eV Åᵐ⁺ⁿ. With `ordered`, replace the two powers by one word of `x,y`, e.g. `xy i j real imag`. The rightmost operator acts first. Use the external word `1` for the identity. Supply the complete Hermitian kinetic polynomial. Adjoint words have reversed letter order and adjoint flavor matrices. The parser checks Hermiticity after expanding the centers.
- A Fourier record gives the (i,j) element of V_G in `V(r) = Σ_G V_G exp(+iG·r)`, with `G = g1 b₁ + g2 b₂`. Enter exactly one representative of each pair `(G,i,j), (−G,j,i)`. The reader supplies the conjugate, including at G=0 for off-diagonal entries. At G=0 the diagonal is real. Explicit duplicates are rejected. Zero-field plane waves are `exp[i(k+G)·r]`.
- A zero kinetic operator has zero kinetic records. Include one block header for every independent channel. The optional main-input `[[external_flavor]]` tables assign labels and colors in block order. Inline polynomial tables, Fourier blocks, and their explicit `add_conjugate` switch are illustrated in the TOML template.

A complete four-component Dirac model and a shifted two-layer valence model are provided in [TBG](../cases/tbg/model.dat) and [MoTe₂](../cases/mote2/model.dat).

## Flux and momentum

`spectrum.flux_mode = "legacy"` constructs reduced fractions in the configured interval. Optional `max_flux_step` removes expensive interior points as long as their remaining neighbors stay within that separation. Ties prefer removal of the larger denominator. Gaps in the original list can exceed the threshold. The endpoints of the generated list survive thinning.

`"complete"` enumerates **all** reduced p/q in the closed interval with 1 ≤ q ≤ q_max, sorts by the exact rational value and keeps each fraction once. Quote endpoints such as `"-2/3"` and `"1/3"` to express exact fractions. Decimal endpoints use the decimal representation of the parsed number. Negative, positive and integer fluxes are supported. The unique zero is 0/1 and is included when in range and `include_zero=true`. A singleton interval is valid if it contains an eligible rational. An empty scan is rejected. Complete mode excludes cost thinning. `"explicit"` takes a list of already reduced signed pairs with positive denominators, sorts them and rejects duplicate entries.

Meshes are Γ-centered. Spectrum coordinates `k1,k2` refer to `(b₁/q,b₂/q)`. Magnetic Hamiltonian APIs use `(b₁/q,b₂)`, so their second fractional coordinate is `k2/q`. At zero field both use `(b₁,b₂)` and the solver uses the chemical plane-wave disk. Each reference mesh count K becomes `max(k_mesh_min,ceil(K/q))`. A per-flux `mesh_override` supplies the **actual** shape. The computed pairs, actual meshes, Hamiltonian dimensions, common LL counts and per-channel per-flavor counts are exported in `data/spectrum.npz`. A zero in the LL-count array marks a plane-wave calculation.

## Oscillator truncation

`basis.mode = "scaled"` uses `N = max(n_levels,ceil(flux_scale/|φ|))`. In `"energy_window"`, give `E_min_eV`, `E_max_eV`, or one finite side. A lower-bounded kinetic operator accepts an upper limit alone. An upper-bounded valence operator accepts a lower limit alone. A two-sided Dirac spectrum takes both. `n_levels` sets a lower bound on the oscillator count. `padding_eV` enlarges the kinetic target to account for mixing by the periodic potential. For a runnable lower-bounded example including negative field and zero, use `python solver.py run templates/window.toml`.

At each nonzero flux the solver normal-orders the **kinetic operator T**. For each connected kinetic block it bounds the high-index sector using T, −T, or the squared shifted operator. It checks kinetic eigenvalues and the norm of their discarded oscillator support in nested bases. This distinguishes the required oscillator index from the count of eigenvalues in the window. States outside the window are retained. Indeterminate tail bounds or exhausted probe/dimension limits produce an error. Recognizable chiral ladders retain their component shifts in energy-window mode. For +K TBG the layer counts are (N,N+1) at positive field and (N+1,N) at negative field.

The kinetic tolerances apply to T. Check the interacting spectrum over your energy interval with a larger common count or padding. A strong potential can couple a low band to many remote oscillators. The regression suite compares the window subbands and indirect gaps after adding 24 oscillators. The run manifest records probe sizes, kinetic discrepancies, boundary weights and component offsets. `spectrum.energy_window_eV` controls gap processing and plotting independently of these basis settings. [Measured convergence](validation.md)

## Wannier–Peierls comparisons

`[comparison]` lists model TOMLs relative to the continuum input. Each packaged model uses a Wannier90 `tag_tb.dat` and, when present, `tag_wsvec.dat` relative to its own TOML. The formatted TB file contains lattice vectors, hopping matrices, and position matrix elements. The importer reads orbital centers from diagonal R=0 positions, applies Wigner–Seitz degeneracies and image multiplicities, checks Hermitian partners and retains bonds above `hopping_tolerance` (default 10⁻¹² eV). The manual TB alternative specifies oriented `a1,a2` in Å, fractional `tau`, and hopping lines `j alpha1 alpha2 ell1 ell2 Re Im`. Manual orbital indices start at **zero**. Both Hermitian hopping partners are required.

The hopping is ⟨0,α|H|ℓ,β⟩. The bond displacement in the zero-field Bloch phase is ℓ+τβ−τα. In the oblique Landau gauge, the Peierls factor from bra position x to ket position y is exp[iπφ(x₁+y₁)(y₂−x₂)] in fractional real-space coordinates. Magnetic-cell wrapping supplies an additional orbital-center phase. The real-space projection test includes negative flux, translated bra cells, intercell bonds and displaced centers. Import and diagonalization run in Python without an external Wannier90 or TB executable.

The continuum and TB solvers receive the same sampled momenta at every flux. Match the lowest, highest or central `q*bands_per_cell` energy ranks using `reference = "bottom", "top", "neutrality"`. Supply enough absolute continuum ranks to cover the comparison. For TBG, the ten-band slice is [4q,6q) and the clover slice is [0,2q). Both compare to the central 2q continuum levels. The reported RMS averages over these levels and momenta. The percentage uses the same target group at zero flux. Each case's projection recipe can regenerate the Wannier inputs into its output directory.

## Weak-field expansion

The weak-field input points to a continuum case, selects one isolated group and supplies its total Chern number C. The zero-field plane-wave recursion gives the coefficients of the group density, its charge per primitive cell and its band energy u(φ) in eV per cell. The density grid uses fractional coordinates at cell midpoints and reports S₀ρ. At nonzero flux the matched group has `q*bands_per_cell + p*C` states. The MBLL reference sums all q translation partners for density and divides the energy sum by q per sampled momentum. The group must have a common insulating gap at zero. The output `open_gap` flags the resolved finite-field branch used for fitting.

The derivative response is proportional to −u″(φ) and the symmetric response to −[u(φ)+u(−φ)−2u(0)]/φ². `electron_sign=-1` converts the valence-electron energy sum to the hole-energy convention. The NPZ includes the eV·S₀/Φ₀² unit and its conversion to nA/T. Local cubic fits supply finite-field differential estimates. The weak input’s `[response]` table sets the maximum absolute flux and the polynomial degree for a free-intercept energy fit. The independent variable is φ² for an even-energy group and signed φ otherwise. The fit requires more distinct in-window abscissas than the requested degree. The intercept sets the finite-field baseline for the symmetric difference. Local derivatives use the listed half-width and nearest-point count, require at least four usable fields and a flux span of 0.012. The output records the fit settings and the fitted energy coefficients in ascending powers of signed φ. Quick inputs are deliberately coarse and their Středa slopes can differ appreciably from the converged integer.

## Output directories

With `[spectrum.ranges]` enabled, `data/hofstadter_bands.dat` lists the flux numerator and denominator, zero-based band rank, and minimum and maximum sampled energies in eV. For multiple independent external flavors, `data/hofstadter_bands_by_flavor.dat` gives the edges by flavor and local band rank. The corresponding arrays in `data/spectrum.npz` are `band_ranges` and `external_band_ranges`. With plotting enabled, `figure/spectrum.png` shows the individual energies and `figure/hofstadter_bands.png` shows the intervals when requested. Both plots are also written as PDFs.

For `python solver.py run` and `python solver.py compare`, `data/run.json` records the input and source hashes, schedule, basis and cache activity. `data/input.used.toml` resolves to an immutable continuum snapshot with its own `model.dat` and original TOML. Keep the case's Wannier files for TB comparisons. Figures live in `figure/` and matched spectra in `comparison/`. A rerun of the same calculation reuses compatible checkpoints. `--recompute` bypasses the numerical cache. Concurrent runs should use distinct output directories.

## Wannier diagrams from a spectrum archive

A gap at filled rank `r` extends from the maximum sampled energy of band `r-1` to the minimum of band `r`. Both bands must be present and the upper edge must exceed the lower edge. The solver assigns labels across the full flux scan before applying the report window. `gap_chern` includes the exterior endpoint of a link that enters that window. `wannier_gaps` contains only intersecting gaps. Its columns are `p, q, r, filling, lower_eV, upper_eV, width_eV`. The equally ordered `wannier_gap_chern` array gives the electron Chern label. With a top reference the archive stores positive hole filling, which is also the default plot coordinate.

In `[spectrum.wannier]`, set `electron_filling_axis = [LOW, HIGH]` to display signed relative electron filling per chemical cell. At flux $p/q$, the ordinate is $\nu_{\rm rel}=(r-r_{\rm ref})/q$. For `density_reference = "top"`, the valence top is zero and one removed electron per cell gives $\nu_{\rm rel}=-1$. The two limits crop the plot after scatter selection and include point centers at either edge. The Gaussian density view uses the same axis. Omit the setting for the default carrier axis and automatic limits.

The scatter requires a finite nonzero Chern label and overlap with the energy display window. Its minimum width in eV is `cutoff_pixels * energy_span_eV / panel_height_pixels`, using the output DPI. Setting `[spectrum.gap_chern].cutoff_pixels = 0` displays every positive gap satisfying the other filters. A positive color limit controls the palette. Labels beyond it still contribute points. A color limit of zero suppresses nonzero-C points. The older nonnegative `gap_threshold_eV` fields under `spectrum.wannier` and `spectrum.gap_chern` are accepted for input compatibility. Both normalize to zero. Python callers can explicitly select the historical overlap tracker with `label_gaps(..., min_overlap=...)`, whose separate width argument applies to that algorithm.

Redraw with the case input that produced the spectrum. The command reads the archive and writes the figures under `--out/figure/`. An optional energy zoom recalculates the pixel threshold at that scale. `--filling-window LOW HIGH` overrides the axis limits and selects points strictly inside the interval in the plotted filling convention. Use this for an isolated central group.

```sh
python solver.py replot cases/kagome/quick.toml --archive cases/kagome/out/quick/data/spectrum.npz --out out/kagome-redraw
python solver.py replot cases/tbg/paper.toml --archive cases/tbg/out/paper/data/spectrum.npz --energy-window -0.00443628441 0.00443628441 --filling-window -1 1 --out out/tbg-flat
```

Redraw derives the Chern labels, links and Wannier rows from band edges. Older Wannier-only files can also supply complete momentum-resolved band energies. For independent external blocks the archive stores complete pre-merge edges in `gap_channel_band_ranges` and per-block reference counts in `gap_channel_reference_<reference>`. A legacy archive with locally truncated bands also needs the original channel checkpoints. A subsequent `run` or `compare` checks the contents of the spectrum archive, gap table and gap figures before reusing them. Changed exports are regenerated from compatible numerical grids. [Audit and reproducible point counts](wannier-gaps.md)
