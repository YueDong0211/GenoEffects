# GenoEffects 0.1.0.post1 for Linux

This release contains the corrected Python wheel, an offline installer and two utilities for existing 0.1.0 installations. The fitted statistical model is unchanged. The correlated observation model now exports its joint log likelihood and observation counts in a one-row table. When a method describes its statistical assumptions, its evidence points to records distributed with this installation.

## Install

On **CPython 3.12, x86-64 musl Linux**, put the [original offline ZIP](https://github.com/YueDong0211/GenoEffects/releases/download/v0.1.0/GenoEffects-0.1.0-linux-x86_64-musl-cp312.zip) alongside the extracted maintenance kit. From the kit directory run:

```sh
python3 install.py ./GenoEffects-0.1.0-linux-x86_64-musl-cp312.zip "$HOME/genoeffects-0.1.0.post1"
"$HOME/genoeffects-0.1.0.post1/bin/genoeffects" --version
```

The installer validates the original archive's SHA-256, uses its local dependency wheels and verifies the installed environment. It requires a new directory and runs without network access. The original analysis and environment remain available. On **glibc Linux** use a fresh CPython 3.12 environment and install the included wheel with pip. For offline installation provide a wheelhouse with NumPy, SciPy and threadpoolctl compatible with your interpreter and operating system:

```sh
python3.12 -m venv "$HOME/genoeffects-0.1.0.post1"
"$HOME/genoeffects-0.1.0.post1/bin/python" -m pip install --no-index --find-links /path/to/glibc-wheelhouse ./genoeffects-0.1.0.post1-py3-none-any.whl
```

## Recover a table from a completed 0.1.0 fit

```sh
python3 export_observation_summary.py saved-result/result.json --output likelihood-summary.tsv
```

The converter uses Python's standard library. The TSV includes the joint log likelihood, its state, the measurement unit when available, and counts by observation type. For archived results, keep the original `calculation` folder next to `result.json` so the input checksum and measurement unit can be verified. No refit or internet connection is necessary.

## Clean cache or remove a dedicated installation

Run `python3.12 genoeffects-maintain.py clean` to preview application cache. For a core package uninstall, use `python3.12 genoeffects-maintain.py uninstall --prefix /path/to/venv`. The latter keeps the virtual environment, unrelated study files and other packages. Add `--apply` after inspecting the candidates. To remove an entire dedicated original 0.1.0 offline installation, supply its verified installer with `--dedicated-kit /path/to/GenoEffects-0.1.0-linux-x86_64-musl-cp312.zip`. An active worker or unexpected user file blocks full-directory removal. The dedicated-kit operation applies to the matching original native installation.

## Verification and citation

The kit includes a SHA-256 manifest for the files above, the author's licence, third-party notices and the per-method execution results for the 0.1.0 binary. Extract to a new directory and run `sha256sum -c SHA256SUMS.txt` before installation. The public [operating guide](https://github.com/YueDong0211/GenoEffects/blob/maintenance-v0.1.0-1/docs/OPERATING_REPORT.md) explains the 48 core fits and six external R fits. R packages and external programs are installed separately for the methods that use them.

For this maintenance build cite Yue Dong, GenoEffects 0.1.0.post1, [tag maintenance-v0.1.0-1](https://github.com/YueDong0211/GenoEffects/releases/tag/maintenance-v0.1.0-1). [DOI 10.5281/zenodo.25054001](https://doi.org/10.5281/zenodo.25054001) identifies the archived 0.1.0 base release.
