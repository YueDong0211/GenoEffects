# Third-party components

Noto Sans and Noto Sans SC are distributed under SIL Open Font License 1.1. The fonts, provenance and notices accompany the installed payload in `assets/fonts/` and `LICENSES/`.

The five figure-audit utilities in `publication_support/` come from Nature Skills at revision `19be8d45e0d5233aa44be6d4572e655b9914ff54`. Their Apache-2.0 license, provenance and exact-file digests are distributed alongside them. [Nature Skills](https://github.com/Yuan1z0825/nature-skills/tree/19be8d45e0d5233aa44be6d4572e655b9914ff54)

The native Python extensions were generated with Cython 3.2.4 and linked using Zig 0.14.1 for musl Linux. The compiler-generated support code is covered by the applicable upstream terms. Cython, Zig, musl, LLVM and R API notices are collected in `LICENSES/`. The R entry points call the host R C API. R and its method-specific packages are installed separately. [Cython](https://github.com/cython/cython/tree/3.2.4) · [Zig](https://ziglang.org/) · [musl](https://musl.libc.org/) · [R](https://www.r-project.org/)

Each offline Python dependency wheel retains its original license and notices in its distribution metadata. The core includes NumPy, SciPy and threadpoolctl. pip bootstraps the installer. Optional software, including Biopython, plotting and spreadsheet tools, R packages, OrthoFinder and PyMuPDF, is obtained separately under its respective terms. PyMuPDF is available under AGPL or a commercial license. [PyMuPDF licensing](https://pymupdf.readthedocs.io/en/latest/about.html#license-and-copyright)

A prior ORYVIA MIT notice remains available in `LICENSES/ORYVIA_previous_MIT.txt`. The current first-party binary distribution terms are in `LICENSE`.

