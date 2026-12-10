# MBLL_solver licensing

## Project-owned code

The MBLL_solver contributors license the code they own under the MIT License reproduced below. This includes the original continuum and weak-field solvers, their input readers, command-line interface, plotting and validation routines, and the associated software documentation. The grant applies to recipients of the current private repository as well as to recipients of a public release.

## Collaborator code and research data

- The collaborators who developed `hshiai/hofstadter_tb` have given MBLL_solver permission to distribute its embedded implementation in `src/mbll/tb/model.py`, `src/mbll/tb/wannier90_io.py` and `src/mbll/tb/magnetic.py` as part of this project. These files are outside the project MIT grant. For reuse under other terms, contact their rights holders. [Upstream source](https://github.com/hshiai/hofstadter_tb) · [Source snapshot](docs/tb_snapshot.json)
- The separately sourced Wannier projection and construction code, Peierls checks and anisotropic triangular TB example have their own provenance. The nine Wannier data sets and the TB energy extracts in fixtures and validation scripts are also outside the project MIT grant. Public redistribution terms for these materials await confirmation from their respective rights holders. [File-by-file permissions](docs/permissions-checklist.md) · [Code and data provenance](docs/provenance.md)
- External software dependencies retain their own licenses.

## MIT License

Copyright (c) 2026 MBLL_solver contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
