# GenoEffects

Estimate marker effects and their uncertainty from individual genotypes and phenotypes, or from signed GWAS estimates with sampling standard errors. GenoEffects runs from a Linux shell. It can fit one method from a JSON request or take a study through estimation and export.

**[Download the offline kit](https://github.com/YueDong0211/GenoEffects/releases/download/v0.1.0/GenoEffects-0.1.0-linux-x86_64-musl-cp312.zip)** · [Source installation](docs/BUILDING.md) · [User guide](docs/USER_GUIDE.md) · [Input formats](docs/INPUTS.md) · [Method catalogue](docs/TOOL_INDEX.md) · [Research report](docs/paper/MANUSCRIPT.md)

<picture>
  <source media="(max-width: 640px)" srcset="docs/figures/fixed-interval-coverage-narrow.png">
  <img src="docs/figures/fixed-interval-coverage.png" width="100%" alt="Coverage in ten simulated datasets. Posterior intervals cover about one quarter of fixed marker–trait projections. Pointwise Student intervals cover more than ninety per cent. Each dot represents one dataset.">
</picture>

*Fixed-design example.* Across ten seeds, the 5th–95th posterior percentiles covered 357 of 1,440 fixed marker–trait projections. Pointwise 90% Student intervals covered 1,363. The gap matters when deciding which interval to report for a fixed slope. [Counts by seed](docs/paper/SUPPLEMENTARY_COUNTS.tsv) · [Replay the experiment](tests/benchmarks/benchmark_projection_interval_coverage.py)

## Install on your Linux system

| System | Installation |
| --- | --- |
| x86-64 Linux, musl 1.2+, CPython 3.12 with `venv` | Download the **offline kit** above. It includes the core dependency wheels. An existing compatible environment can use the [native wheel](https://github.com/YueDong0211/GenoEffects/releases/download/v0.1.0/genoeffects-0.1.0-cp312-cp312-musllinux_1_2_x86_64.whl). |
| Ubuntu or another glibc distribution | Follow the [source build guide](docs/BUILDING.md). The source edition was tested on Ubuntu 24.04 with CPython 3.12.3. The [operating guide](docs/OPERATING_REPORT.md) also gives an Alpine container route. |

For the offline kit, compare the ZIP's SHA-256 with the [release checksums](SHA256SUMS.txt). Extract it into an empty directory, open a shell there and choose an unused installation path.

```sh
sh install.sh "$HOME/.local/share/genoeffects-0.1.0"
GE="$HOME/.local/share/genoeffects-0.1.0/bin/genoeffects"
"$GE" --version
"$GE" doctor --verify-payload
"$GE" self-test --output installation-check.json
```

**Maintenance.** The [cleanup and uninstall guide](docs/MAINTENANCE.md) includes one-command removal for the package, its identified cache, or a verified dedicated environment.

## From inputs to results

Use a fresh working directory for the example below. The first command writes a small study with known inputs. The second checks the request. The third estimates the effects and writes the results.

```sh
"$GE" example --profile core --directory example-study
"$GE" effects --request example-study/scientific_minimal.json \
  --steps posterior_value --validate
"$GE" effects --request example-study/scientific_minimal.json \
  --steps posterior_value -o example-results
```

Open `completion_receipt.json` in the output directory to see which stages completed. Inspect `pattern_results.tsv` for estimates and `output_index.json` for the file map. In a pipeline, `effects` returns 0 for completion, 2 for a partial scientific result, 1 for failure and 64 for invalid usage. [Commands and JSON examples](docs/CLI_WORKFLOWS.md)

| Your input | Start with | What to specify |
| --- | --- | --- |
| Individual-level genotypes and traits | `effects` | Match sample IDs and declare genotype encoding and phenotype units. A carrier indicator and an allele count have different meanings. |
| Signed single- or multi-trait GWAS estimates | `summary-effects` | Supply sampling standard errors, align the effect allele and name the traits. |
| Proteomes, coding sequences or rooted gene trees | `orthogroups` | Supply species and sequence identifiers. Sequence search uses OrthoFinder, DIAMOND and MCL; existing trees support pair-level evidence. |
| One analysis in a larger pipeline | `method --list` | Inspect an ID with `method ID --describe`; use `method ID --example` for its request format. |

The offline core uses NumPy, SciPy and threadpoolctl. Across two Alpine guests, all 54 registered methods ran their synthetic examples. Forty-eight ran with the core dependencies and six used separately installed R packages. Other routes, including `mashr` or FarmCPU, also call external software. The [tool index](docs/TOOL_INDEX.md) and [operating guide](docs/OPERATING_REPORT.md) identify these requirements.

## Evidence, citation and support

The report compares posterior means with an independent R `ashr` calculation, tests interval coverage against known targets and evaluates a frozen predictor at a separate rice site. In that field test the 17-marker model had a higher RMSE than the historical mean (44.094 vs 42.919 cm across 58 cultivar–year means). The [manuscript](docs/paper/MANUSCRIPT.md) gives the sampling units, baselines and uncertainty. [Supplementary data](docs/paper/SUPPLEMENTARY_COUNTS.tsv)

Cite the release you used and the methods fitted in your analysis. For the current release: **Yue Dong (2026). GenoEffects, version 0.1.0.post1. Zenodo. https://doi.org/10.5281/zenodo.25059151**

| Release | Version DOI |
| --- | --- |
| 0.1.0.post1 | [10.5281/zenodo.25059151](https://doi.org/10.5281/zenodo.25059151) |
| 0.1.0 | [10.5281/zenodo.25054001](https://doi.org/10.5281/zenodo.25054001) |
| All versions (resolves to the latest) | [10.5281/zenodo.25054000](https://doi.org/10.5281/zenodo.25054000) |

[Citation file](CITATION.cff) · [Issues and installation help](https://github.com/YueDong0211/GenoEffects/issues)

Source is available under the [author’s licence](LICENSE). Redistribution and comparative benchmarking of the covered code or binaries require written permission. Earlier MIT components retain their grant, and third-party components retain their licences. [Source provenance](docs/provenance/README.md) · [Third-party notices](THIRD_PARTY_SOURCE.md) · [Optional upstream sources, 237 MiB](https://github.com/YueDong0211/GenoEffects/releases/download/v0.1.0/GenoEffects-0.1.0-third-party-sources.zip)

[Project website](https://yuedong0211.github.io/ORYVIA-Workstation/#genoeffects) · [ORYVIA for Windows](https://github.com/YueDong0211/ORYVIA-Workstation)
