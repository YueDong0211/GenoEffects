# GenoEffects 0.1.0

## Release downloads

- [Linux offline installer](https://github.com/YueDong0211/GenoEffects/releases/download/v0.1.0/GenoEffects-0.1.0-linux-x86_64-musl-cp312.zip)
- [CPython 3.12 musllinux x86-64 wheel](https://github.com/YueDong0211/GenoEffects/releases/download/v0.1.0/genoeffects-0.1.0-cp312-cp312-musllinux_1_2_x86_64.whl)
- [Corresponding third-party source and licences (237 MiB, for inspection or redistribution, optional for installation)](https://github.com/YueDong0211/GenoEffects/releases/download/v0.1.0/GenoEffects-0.1.0-third-party-sources.zip)
- [SHA-256 checksums](SHA256SUMS.txt)

These links target this tag's release assets when the maintainer makes them available. GitHub's automatic source archives are snapshots of the repository files. Choose the Linux offline installer or the wheel above to run GenoEffects.

GenoEffects estimates marker effects from genotype and phenotype tables or from signed association estimates with sampling standard errors. It includes effect estimation, transfer across environments, method-specific models, and workflows that save machine-readable results.

## Source, paper and citation

Install the source edition in a CPython 3.12 virtual environment with `python -m pip install .`. The [build guide](docs/BUILDING.md) covers offline source installation, the native Linux wheel and the offline installer. The [file-level provenance table](docs/provenance/SOURCE_PROVENANCE.tsv) identifies matches and changes against earlier MIT releases. The [licence and provenance notes](docs/provenance/README.md) describe the scope of those comparisons and retained third-party rights.

Read the [research manuscript](docs/paper/MANUSCRIPT.md) with its [supplementary counts](docs/paper/SUPPLEMENTARY_COUNTS.tsv). The version DOI reserved for GenoEffects 0.1.0 is [10.5281/zenodo.25054001](https://doi.org/10.5281/zenodo.25054001).


The [operating and verification report](docs/OPERATING_REPORT.md) describes the tested installation routes, optional engines and interpretation of results. The [tool index](docs/TOOL_INDEX.md) lists inputs, outputs, platform availability and method attribution.

## Install on Linux

This edition requires x86-64 Linux, musl 1.2 or later, and CPython 3.12 with the venv module. The offline archive supplies the core Python dependency wheels. Extract the archive and run the following command from its directory.

```sh
sh install.sh "$HOME/.local/share/genoeffects-0.1.0"
GE="$HOME/.local/share/genoeffects-0.1.0/bin/genoeffects"
"$GE" --version
"$GE" doctor --verify-payload
"$GE" self-test --output installation-check.json
```

Choose a new installation directory and a new filename for the self-test receipt. The self-test uses synthetic observations. It verifies payload integrity, fitted effects and posterior stages, workflow reuse, and how the pipeline reports incomplete results. The same wheel can be installed from the extracted archive into an existing compatible virtual environment.

```sh
python -m pip install --no-index --find-links wheelhouse ./genoeffects-0.1.0-cp312-cp312-musllinux_1_2_x86_64.whl
```

## Run an analysis

```sh
"$GE" example --profile core --directory example-inputs
"$GE" analyze --request example-inputs/scientific_minimal.json --output example-results
"$GE" method --list
"$GE" catalog --output method-catalog.json
"$GE" effects --help
"$GE" summary-effects --help
```

The method list contains 54 entries. Each method accepts `--example` to print its input format. To run one, write its example to a JSON file and supply that path to `--request`.

```sh
"$GE" method matched_filter --example > request.json
"$GE" method matched_filter --request request.json --output matched-filter-result
```

Use a new output directory for each analysis. Run `genoeffects --help` for the full command list. The GenoEffects wheel contains native first-party scientific modules, data-format examples and third-party notices. The fitted leaf calibration contains the parameters required for prediction.

The [input guide](docs/INPUTS.md) covers genotype representations and effect units. The [command-line guide](docs/CLI_WORKFLOWS.md) shows how to inspect and run registered methods.

## Optional software

The offline core uses NumPy, SciPy and threadpoolctl. The six method IDs `bayesian_causal_forest`, `bayesian_horseshoe`, `bayesian_mr_cause`, `bayesian_sparse`, `generalized_kinship` and `regulatory_network` require external R and their method-specific packages. The mash and FarmCPU routes also require R packages. Use `HAP_RSCRIPT` to select Rscript and supply `--r-library /absolute/path` before the command to select a separate R package library. The installed `runtime_r.lock.json` and `runtime_bayesian.lock.json` record versions, sources and checksums. Install the packages in that library on a compatible Linux system. Diagnostic `doctor --native` checks the mash profile. It does not test the other optional methods individually.

Figure, PDF, spreadsheet, sequence and external-program routes can require additional Python packages or executables. Use the wheel metadata for supported extras and the command help for input requirements. Optional components require a local installation or a previously populated dependency cache when offline.

## Citation and permissions

The [third-party source companion](https://github.com/YueDong0211/GenoEffects/releases/download/v0.1.0/GenoEffects-0.1.0-third-party-sources.zip) supplies both Alpine GCC source snapshots, packaging recipes and patches for the runtime libraries embedded in the offline NumPy and SciPy wheels. It also preserves the upstream NumPy and SciPy sources and their component licences. The [third-party source notice](THIRD_PARTY_SOURCE.md) lists the versions, attribution and verification steps.

For permission to redistribute the author’s binaries or to run or publish a comparative benchmark, contact [Yue Dong](mailto:yuedong02@outlook.com). The [licence for the original components](LICENSE) is available before installation.

Cite GenoEffects version 0.1.0, Yue Dong, and the methods used. The [citation record](CITATION.cff) identifies this edition. The offline archive contains the full binary terms in `LICENSE` and third-party credits in `THIRD_PARTY_NOTICES.md`.
