# Wannier-diagram gap audit

The checks use the seven packaged continuum inputs and their own spectral extrema. All counts below refer to one standalone plot at the input's output DPI. The 20 meV experiment removes rows from a copy of both derived tables, remaps link indices, and keeps the original `gap_label_method` and `wannier_gap_chern` fields. Replotting that copy with release commit `48953f8` reproduced the lost points.

## Orbital spectra

For each flux the audit independently forms every positive interval between adjacent sampled bands. It compares `(p, q, filled rank, lower edge, upper edge)`, the signed filling, the width and the Chern congruence. It applies the display energy and filling limits, the nonzero-C rule and the physical pixel threshold to the independently enumerated rows. It then reads the coordinates and relative marker areas from the Matplotlib scatter collection.

| Full input or view | Fluxes | All positive internal gaps | Rebuilt Chern rows | Rebuilt Wannier rows | One pixel (meV) | Points with the old 20 meV table | Points after redraw, before axis clipping |
|---|---:|---:|---:|---:|---:|---:|---:|
| Honeycomb | 513 | 32,968 | 32,968 | 32,968 | 0.55883 | 5,464 | 23,814 |
| Kagome | 513 | 49,657 | 49,657 | 49,657 | 0.78740 | 6,690 | 31,425 |
| TBG | 249 | 1,060,562 | 46,709 | 46,645 | 0.08811 | 452 | 13,486 |
| TBG central pair | 249 | 1,060,562 | 11,157 | 11,157 | 0.003909 | 0 | 7,740 |
| MoTe₂ | 497 | 732,868 | 51,077 | 51,040 | 0.02423 | 0 | 22,213 |
| WSe₂ | 497 | 767,633 | 39,365 | 39,298 | 0.03084 | 0 | 26,623 |
| AA-SnSe₂ | 249 | 6,676 | 6,676 | 6,676 | 0.11747 | 0 | 794 |
| AB-SnSe₂ | 249 | 10,237 | 10,237 | 10,237 | 0.11747 | 0 | 2,608 |

The complete, unmodified release outputs already contain the positive gaps in the reporting window. Their original scatter counts agree with the last column. The TBG and TMD Chern tables include some extra link endpoints outside that window. Those endpoints belong to the spectrum shading. The Wannier scatter only takes rows whose open energy interval intersects the display window.

The scalar plots use the full sampled energy extent and fillings 0–2 (honeycomb) and 0–3 (kagome). TBG uses −100 to 100 meV and a neutrality reference. The central view uses ±4.43628441 meV, 1.2 times the zero-field flat-pair extrema, with strict filling −1 < ν < 1. Of the 11,157 gaps intersecting the TBG zoom energy window, 10,659 lie strictly inside the filling window, 10,413 have finite nonzero C, and 7,740 reach the 3.909 µeV pixel threshold. MoTe₂ and WSe₂ use −20 to 35 meV and −50 to 20 meV respectively. Their archives count holes from the valence top. Both SnSe₂ plots use −10 to 150 meV and the bottom reference of the spin-mixed Hamiltonian. In honeycomb the actual 18 × 18 mesh at φ = 1/3 gives the third gap 6.964737719 meV, or 0.0914011864 Eₐ. Its occupied Chern number is +3. The restored scatter contains the point (1/3, 1).

## Signed filling in the moiré orbital diagrams

The three production profiles use signed relative electron filling per chemical cell. In MoTe₂ and WSe₂ the top of the valence bands is zero. Moving down by one electron per cell takes the plotted filling to −1. The main views crop the axes after drawing all pixel-resolved nonzero-C gaps. Both axis edges are included. The TBG central-pair zoom selects the open interval (−1, 1) at its magnified energy scale.

| View | Filling ticks | Scatter points | Point centers in view | At lower / upper edge |
|---|---|---:|---:|---:|
| TBG | −2, −1, 0, 1, 2 | 13,486 | 10,166 | 10 / 10 |
| TBG central pair | −1, 0, 1 | 7,740 | 7,740 | 0 / 0 |
| AA-MoTe₂ | −3, −2, −1, 0 | 22,213 | 18,426 | 0 / 0 |
| AA-WSe₂ | −3, −2, −1, 0 | 26,623 | 25,110 | 27 / 0 |

These commands use production spectra saved under `out/paper-run/<case>/data/`. For a run saved in the default case directory, omit `--archive` to read `cases/<case>/out/paper/data/spectrum.npz`. Each redraw writes `figure/wannier.png` and `figure/wannier.pdf` below its output directory.

```sh
python solver.py replot cases/tbg/paper.toml --archive out/paper-run/tbg/data/spectrum.npz --out out/fig4-filling/tbg
python solver.py replot cases/tbg/paper.toml --archive out/paper-run/tbg/data/spectrum.npz --energy-window -0.004436284409858623 0.004436284409857647 --filling-window -1 1 --out out/fig4-filling/tbg-flat
python solver.py replot cases/mote2/paper.toml --archive out/paper-run/mote2/data/spectrum.npz --out out/fig4-filling/mote2
python solver.py replot cases/wse2/paper.toml --archive out/paper-run/wse2/data/spectrum.npz --out out/fig4-filling/wse2
```

To reproduce the counts, use `python tools/validate_wannier.py` with the same case, archive and zoom arguments, omitting `--out`. It compares every scatter coordinate, marker area and Chern color to the independent gap enumeration and reports the axis limits, ticks and number of point centers on each edge.

## Calculation, reuse and archived redraw

All seven quick profiles ran from empty directories with a 20 meV legacy field in *both* input tables. Their 37 flux grids produced the complete gap tables. Changing the two fields to zero reused the outputs. A second fresh solve with both fields omitted reproduced the tables and the Wannier PNG byte for byte in all seven cases. Replacing the archive in that same directory with a filtered copy restored all rows from those 37 checkpoints with zero new diagonalizations. The full-size orbital replay reused 2,767 flux grids.

Previously, the spectrum view could reuse a filtered NPZ or old figure if the settings matched and the files existed. The standalone plotter could accept an incomplete table if its labeling metadata and label array existed. A truncated Chern table with an intact Wannier table affected the shaded spectrum alone. Truncating the Wannier rows affected the scatter and density plot. The tests cover each table separately, both together, and an independently replaced figure.

From the repository root, the first three commands reproduce both the baseline and filtered-table experiment using a small input. The production example uses the same entry points.

```sh
python solver.py run cases/kagome/quick.toml
python tools/validate_wannier.py cases/kagome/quick.toml --simulate-floor 0.02
python -m pytest -q tests/test_wannier_gaps.py
python solver.py run cases/honeycomb/paper.toml --out out/gap-audit/honeycomb
python tools/validate_wannier.py cases/honeycomb/paper.toml --archive out/gap-audit/honeycomb/data/spectrum.npz --simulate-floor 0.02
python solver.py replot cases/honeycomb/paper.toml --archive out/gap-audit/honeycomb/data/spectrum.npz --out out/gap-audit/redraw
```

For an archive that already has missing rows, omit `--simulate-floor`. The report compares both original tables to the positive intervals and checks the actual redrawn scatter. Add `--rows out/gap-audit/rows.tsv` to save every positive internal interval with its flux, rank, filling, edges, report membership and final scatter flag. The C column is NaN outside the report or for an unresolved assignment. To audit the TBG zoom, pass `--energy-window -0.00443628441 0.00443628441 --filling-window -1 1` to either the orbital validator or `replot`.

## Zeeman spectra and common gaps

For TBG, MoTe₂ and WSe₂ the spin branches are independent. The audit sorts the band intervals from both branches by their lower edges, sweeps their union, and counts the occupied ranks of each spin at every common gap. It checks both individual Chern labels, their multiplicity-weighted sum, and field reversal of the spin edges and labels. TBG has two valleys per spin, uses signed filling relative to neutrality, and its central zoom takes −4 < ν < 4. The TMD spin diagrams use signed electron filling relative to the valence top. For each SnSe₂ stacking the Zeeman term is included in the four-component Hamiltonian. The audit enumerates adjacent joint band ranks from the bottom. The largest matrix element of the commutator of a potential Fourier coefficient with S_z/ℏ is 1.2252 meV for AA and 3.8784 meV for AB, so separate up and down band counts would be ill-defined.

The previous spin figure included finite nonzero-C link endpoints outside the energy window and applied no pixel floor. The new figure uses half a pixel for the independent-spin examples and one pixel for the coupled-spin examples. The counts in the following table use complete source data throughout. Both TBG zooms recompute the pixel width at the magnified energy scale.

| Full spin profile | Fluxes | Previous standalone points | Current points | Central zoom |
|---|---:|---:|---:|---:|
| TBG | 95 | 18,884 | 10,176 | 6,088 |
| MoTe₂ | 95 | 14,162 | 10,264 | — |
| WSe₂ | 95 | 11,998 | 10,080 | — |
| AA-SnSe₂ | 48 | 1,622 | 224 | — |
| AB-SnSe₂ | 48 | 1,945 | 941 | — |

The three independent-spin production scans used complete orbital parent spectra. Both SnSe₂ production scans diagonalized the coupled Hamiltonian at all 48 configured fields from 0 to 1/5. AA was distributed by flux and assembled in flux order before labeling. The AA and AB band edges yield 1,649 and 1,990 positive internal gaps, respectively. Their zero-field edges agree with the corresponding orbital spectra.

The five quick spin inputs also ran directly. In the order TBG, MoTe₂, WSe₂, AA-SnSe₂ and AB-SnSe₂ their original / current counts were 282 / 278, 174 / 172, 202 / 200, 32 / 21 and 32 / 26. Every original quick Chern row and link agrees with the new computation.

```sh
python tools/spin_spectra.py cases/tbg/spin_quick.toml
python tools/validate_wannier.py cases/tbg/spin_quick.toml --spin --simulate-floor 0.02
python tools/spin_spectra.py cases/tbg/spin_quick.toml --archive cases/tbg/out/spin_quick/spin.npz --out out/gap-audit/spin-redraw
python tools/spin_spectra.py cases/tbg/spin_paper.toml --orbital-spectrum cases/tbg/out/paper/data/spectrum.npz
python tools/spin_spectra.py cases/snse2_aa/spin_paper.toml
```

An older independent-spin `spin.npz` contains only the bands overlapping its display window. Use its complete orbital parent with `--orbital-spectrum` to recover exterior ranks and Chern labels. New spin archives store the full channel edges, references, multiplicities and occupied Chern numbers. Old coupled-spin archives already contain the joint band edges needed by `--archive`.
