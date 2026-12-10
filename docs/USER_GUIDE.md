# GenoEffects user guide

GenoEffects is a command-line tool for estimating marker effects. A study can begin with individual genotypes and phenotypes, a table of unshrunk estimates and standard errors, or a request for a single method. The Windows application has a separate installer and catalogue. This guide follows the independent Linux distribution.

## Choose an installation

| Target | Files to obtain | How to install |
| --- | --- | --- |
| x86-64 musl Linux, CPython 3.12, offline | The 0.1.0 offline ZIP **and** the 0.1.0.post1 maintenance kit | Extract the maintenance kit into its own directory. Keep the original ZIP intact. Run the command below to install the updated wheel with the dependency wheels in the original ZIP. |
| Ubuntu or another glibc system, CPython 3.12 | The Python wheel inside the maintenance kit | Create a fresh virtual environment and use its Python to install that wheel. For an offline machine, supply a glibc-compatible wheelhouse with NumPy, SciPy and threadpoolctl. |
| Reproducing an analysis made with the original native 0.1.0 build | The tagged native wheel or original offline ZIP | Use the original release, record the version, and follow its installation instructions. An independent utility can recover the joint-likelihood table from a completed 0.1.0 fit. |

Compare the SHA-256 of each download with the list from its own release. Set the paths in this example to the downloaded ZIP and an unused destination. Run it from the extracted maintenance kit on a compatible musl system. [Original offline kit](https://github.com/YueDong0211/GenoEffects/releases/tag/v0.1.0) · [Maintenance release](https://github.com/YueDong0211/GenoEffects/releases/tag/maintenance-v0.1.0-1) · [Build requirements](BUILDING.md)

```sh
python3 install.py /path/to/GenoEffects-0.1.0-linux-x86_64-musl-cp312.zip "$HOME/genoeffects-0.1.0.post1"
GE="$HOME/genoeffects-0.1.0.post1/bin/genoeffects"
"$GE" --version
"$GE" doctor --verify-payload
```

## Complete a first analysis

In a new working directory, generate the packaged core example, verify the request, then fit it. Use the same `GE` as above, or set it to the executable from your own virtual environment.

```sh
"$GE" example --profile core --directory example-study
"$GE" effects --request example-study/scientific_minimal.json \
  --steps posterior_value --validate
"$GE" effects --request example-study/scientific_minimal.json \
  --steps posterior_value --output example-results
```

Read `example-results/completion_receipt.json` for the outcome, `pattern_results.tsv` for effect estimates and `output_index.json` for the file map. The `effects` command returns **0** for completion, **2** for a partial scientific result, **1** for failure and **64** for invalid usage. In a batch pipeline, handle a partial result explicitly before passing tables to the next program. Preserve the request and its relative input paths. [Bash and scheduler workflows](CLI_WORKFLOWS.md)

## Move from the example to your own data

| Data available | Entry point | Verify before fitting |
| --- | --- | --- |
| A genotype matrix and a phenotype table | `genoeffects effects` | Matched material IDs, observed trait values, counted allele or carrier definition, and the measurement unit. |
| Signed effects with sampling SEs | `genoeffects summary-effects` | Effect allele, direction, unit and positive SE on the same scale as each estimate. Align alleles and traits before pooling. |
| A single analysis in a larger pipeline | `genoeffects method --list` | Use `--describe` for the required observations, valid parameters, estimation target and dependency. |
| Protein sequences, coding sequences or rooted gene trees | `genoeffects orthogroups` | Species and sequence IDs. The sequence-search route requires external software. Existing gene trees can support pair-level evidence. |

The individual-level effects route accepts diploid integer dosages in dosage mode. A four-copy allele count, fractional dosage, carrier indicator or base label has a different interpretation. The block GLM has its own ploidy and dosage options. Never infer the counted allele or ploidy from the largest integer present. Keep missing calls distinct from observed zeroes. [Formats and effect units](INPUTS.md) · [Full catalogue and external engines](TOOL_INDEX.md)

For a single-method example, inspect the contract before reading or editing its JSON request. Here the synthetic robust-loss example uses independent observational units. Confirm that assumption from the design before declaring it for real data.

```sh
"$GE" method robust_loss --describe
"$GE" method robust_loss --example > robust-loss.json
"$GE" method robust_loss --request robust-loss.json \
  --set independent_units_confirmed=true -o robust-loss-results
```

The method result is in `result.json`; `output_index.json` identifies exported tables. Under the correlated Gaussian observation model, all observed coordinates contribute **one joint log likelihood**. Read the unit, likelihood state and observed/missing counts with that value. Independent-observation models can also report a term for each observation. The maintenance guide provides the archived-result converter. [Likelihood export and recovery](CLI_WORKFLOWS.md#export-an-observation-likelihood)

## Choose the uncertainty measure

Use the sampling SE to describe estimation uncertainty in the unshrunk regression. Use a posterior SD, interval or local false sign rate for uncertainty under the fitted shrinkage model. Record the posterior model, effect allele, trait direction and scale. For a fixed regression slope, choose a confidence interval with the appropriate design assumptions. For simultaneous coverage, state the family of contrasts. Selection on the same data changes the interpretation.

Read the replication unit in any performance comparison. In the independent rice-site evaluation, the 17-marker prediction had an RMSE of **44.094 cm** across **58 cultivar–year means**. The historical-mean and ordinary regression baselines gave **42.919 cm** and **43.834 cm**. These measurements concern transfer to that site and that unit of prediction. They provide no estimate of single-plant error. [Research report](paper/MANUSCRIPT.md) · [Supplementary counts](paper/SUPPLEMENTARY_COUNTS.tsv) · [Method-by-method validation](validation/linux-methods-0.1.0.tsv)

## Troubleshoot, maintain and cite the installation

| Symptom | Action |
| --- | --- |
| pip rejects a native wheel | Check Python version, CPU architecture and the system C library. Choose a compatible distribution from the installation table. |
| A requested method needs an R package | Read its method description, install the specified backend and record its version. The 54 registered method examples include six with external R backends. |
| An estimate or its SE is missing | Inspect the paired records, units, allele coding and number of informative observations. Keep the measurement missing when the observations cannot identify it. |
| Results are partial or an output path exists | Inspect the receipt and stage diagnostics. Resolve the specific input or dependency error and use a new output directory. |

For a one-command cache cleanup, run `python3 genoeffects-maintain.py clean --apply` from the extracted maintenance kit. To uninstall the package from a shared environment, run `python3 genoeffects-maintain.py uninstall --prefix /path/to/venv --apply`. Omitting `--apply` previews the candidate files. The dedicated-environment removal procedure also verifies the original offline archive. Keep published results and user-owned R libraries outside a disposable environment. [Maintenance instructions](MAINTENANCE.md)

For publication, retain the request, software and backend versions, sample definition, exclusions, covariates, directions of effect, output index and completion receipt. Cite GenoEffects and the upstream method fitted. For a reproducible bug report, include the command and a minimal synthetic request. [Citation](../CITATION.cff) · [Licence](../LICENSE) · [Report a problem](https://github.com/YueDong0211/GenoEffects/issues/new/choose)
