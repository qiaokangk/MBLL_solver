# Example models

Start with `python solver.py run cases/square/quick.toml` from the checkout root. Each continuum example has a `model.dat` Hamiltonian, a short `quick.toml` and a `paper.toml` for the full numerical settings. Both profiles use the same physical model. The case guides give the fluxes, meshes, basis cutoffs and available comparisons.

| Example | Band group and optional calculations |
|---|---|
| [Square](square/README.md) | Lowest band, one Wannier orbital and weak-field expansion |
| [Triangular](triangular/README.md) | Lowest band, one Wannier orbital and weak-field expansion |
| [Honeycomb](honeycomb/README.md) | Lowest pair, two Wannier orbitals and a mesh-convergence check at one-third flux |
| [Kagome](kagome/README.md) | Lowest three bands and three Wannier orbitals |
| [Twisted bilayer graphene, 1.05°](tbg/README.md) | Single-valley Dirac model with ten-orbital and clover descriptions of the same central pair |
| [AA-tMoTe₂, 3.15°](mote2/README.md) | K-valley valence states, three Wannier orbitals and weak-field expansion |
| [AA-tWSe₂, 3.15°](wse2/README.md) | K-valley valence states, Chern numbers and weak-field expansion |
| [AA-tSnSe₂, 3.89°](snse2_aa/README.md) | Anisotropic M-valley conduction pair with two Wannier orbitals |
| [AB-tSnSe₂, 3.89°](snse2_ab/README.md) | M-valley conduction pair with stacking-dependent tunneling and two Wannier orbitals |

For a tight-binding calculation directly from lattice hoppings, run `python solver.py triangular cases/anisotropic_triangular/quick.toml`. The input sets the along-chain and oblique hoppings for each model. [Anisotropic triangular tight binding](anisotropic_triangular/README.md)
