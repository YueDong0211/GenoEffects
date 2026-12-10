# Running and checking an ORYVIA or GenoEffects analysis

Use this guide to confirm which software ran, whether the calculation finished, and what the exported intervals describe. Follow the terms supplied with your copy of the software and with any data you import.

The English feature index lists inputs, principal outputs, documented entry points and third-party methods for each analysis. Use the actual command list and help supplied with your installed edition. [Feature and dependency index](TOOL_INDEX.md)

## Citing the software and the underlying methods

Record the product name, Yue Dong as the software author, and the version that produced the output. Use the citation record supplied with that edition. Cite the statistical method used in the analysis as well. For example, a GenoEffects analysis that fits mashr should credit the authors of multivariate adaptive shrinkage and identify the installed mashr version in addition to citing GenoEffects. A workstation analysis can use different engines, so the software name alone does not identify the fitted model.

Two earlier deposits have version-specific citations. The October 17 archive contains the workstation release v2026.10.17.2. The October 25 archive contains the MIT launcher release 2026.10.24.3. Cite one of these records if its files were used. A later GenoEffects analysis has its own version and citation record. [October workstation](https://doi.org/10.5281/zenodo.23431746) · [October launcher](https://doi.org/10.5281/zenodo.23634679)

## What the installation checks cover

The Windows installer was tested in ordinary current-user mode on a hosted Windows Server system. Microsoft Edge opened the English method library and selected an entry. The installed local service completed the GLM example, reported its genomic-inflation diagnostic, imported a summary-statistics table and exported a QQ plot as PDF. Native multi-trait shrinkage was exercised on a separate Windows system using the same installer and an independently installed R and mashr.

The GenoEffects 0.1.0 release wheel and offline archive were installed independently on x86-64 Alpine Linux. The offline installation ran with networking disabled. The release wheel completed 54 synthetic fits across two dependency profiles. The core profile completed 48; the R profile completed the other six with R 4.5.0 and each method's R packages installed. All 54 returned exit code 0 and reported completion. In the archived release one Gaussian likelihood example returned the joint result only in JSON. The [conversion instructions](CLI_WORKFLOWS.md#export-an-observation-likelihood) recover that result as a table and describe the corrected source export.

The [method-level results](validation/linux-methods-0.1.0.tsv) identify the profile and outcome for each method. The [public Linux checks](https://github.com/YueDong0211/GenoEffects/actions/workflows/linux-install.yml) exercise the installed source on Ubuntu, reproduce the projection counts and repeat the released Alpine installation. To repeat the fits locally, run `python tests/run_method_examples.py --suite core` in the checkout with the installed command on PATH. Use `--suite r --r-library /path/to/your/library` on a system with the optional R packages.

The binary terms permit analysis of your own data and publication of your own results. Prior written permission from Yue Dong is required to redistribute the covered original binaries or conduct or publish a comparative benchmark of those binaries. Historical MIT-licensed material and third-party components keep their own terms. [Edition permissions and licence files](../README.md#citation-and-permissions)

## ORYVIA Workstation on Windows

1. Obtain the installer and its SHA-256 checksum from the authorised distributor. In PowerShell, run `Get-FileHash -Algorithm SHA256 -LiteralPath 'path-to-your-installer.exe'` and compare the complete digest before opening the installer.
2. Start ORYVIA Workstation. Record the version and choose the analysis that matches the input. For individual-level genotype and phenotype tables, check the matched material identifiers, genotype coding and phenotype units before fitting.
3. Declare the counted allele, adjustment variables and analysis population. For signed effects, also specify which direction is favourable. Review dropped samples and nonestimable markers in the results.
4. Export the analysis request, settings and results after the job completes. Preserve the completion status alongside the data and software identifiers. A partial result can contain useful estimates for some traits and missing estimates for others.

## GenoEffects on Linux

In the environment containing an authorised installation, run the following commands. The first identifies the installed build, the second checks its packaged files and the third displays the available effect-analysis options.

```bash
genoeffects --version
genoeffects doctor --verify-payload
genoeffects effects --help
```

For a local installation check, create the built-in synthetic example in a fresh writable directory, validate its request, then fit it. Use a new output directory for each run.

```bash
genoeffects example --profile core --directory example-study
genoeffects effects --request example-study/scientific_minimal.json \
  --steps posterior_value --validate
genoeffects effects --request example-study/scientific_minimal.json \
  --steps posterior_value -o example-results
```

Open `completion_receipt.json` for the run status, `pattern_results.tsv` for the estimates and `output_index.json` for the exported files. In the `effects` command, exit code 0 indicates completion, 2 indicates a partial scientific result, 1 indicates failure, and 64 indicates invalid usage. Keep the saved request when moving an analysis between systems. Record the identities and versions of optional backends used by that request.

### Using the musl wheel on an Ubuntu host

The GenoEffects 0.1.0 wheel is built for x86-64 Linux, musl 1.2 or later and CPython 3.12. On x86-64 Ubuntu, the tested Linux environment uses an Alpine container. The host needs a working Docker installation, permission to run Docker, Python 3 to extract the archive and enough space for the installed environment, inputs and outputs. Transfer the offline ZIP and its checksum from the authorised distributor. Pull the container image while connected, or load a previously transferred copy of the same image on the offline machine. The digest below identifies the image used for verification.

Run the following in a fresh directory as your usual, non-root Ubuntu user. Put the ZIP in that directory. The first container can write the synthetic example to the input directory. It installs GenoEffects under the persistent work directory and writes the installation receipt there.

```bash
image='python:3.12-alpine3.22@sha256:a190708a2dec1bd18b1decb539f8e8f5407abaa9bf39cacda583f7f8c11db322'
docker pull "$image"
kit="$PWD/genoeffects-kit"
work="$PWD/genoeffects-work"
inputs="$PWD/genoeffects-inputs"
mkdir "$kit" "$work" "$inputs"
archive='GenoEffects-0.1.0-linux-x86_64-musl-cp312.zip'
printf '%s  %s\n' '0b51e0b4788a068fbba59e99240246080e0369777cd196cb534f64d82d56284b' "$archive" | sha256sum --check -
python3 -m zipfile -e "$archive" "$kit"
test "$(id -u)" -ne 0
docker run --rm --network none --user "$(id -u):$(id -g)" \
  -e HOME=/work/home -w /work \
  -v "$kit:/kit:ro" -v "$work:/work" -v "$inputs:/inputs" \
  "$image" sh -eu -c '
    mkdir -p "$HOME"
    sh /kit/install.sh /work/env
    /work/env/bin/genoeffects self-test --output /work/install-check.json
    /work/env/bin/genoeffects example --profile core --directory /inputs/example-study
  '
```

A second container can reuse the same installation. Mount inputs read-only and keep the work directory writable. Keep the installation mounted at `/work` on every invocation, as the environment records that path.

```bash
docker run --rm --network none --user "$(id -u):$(id -g)" \
  -e HOME=/work/home -w /work \
  -v "$work:/work" -v "$inputs:/inputs:ro" \
  "$image" sh -eu -c '
    ge=/work/env/bin/genoeffects
    "$ge" effects --request /inputs/example-study/scientific_minimal.json \
      --steps posterior_value --validate
    "$ge" effects --request /inputs/example-study/scientific_minimal.json \
      --steps posterior_value --output /work/example-results
  '
```

The example inputs stay in `genoeffects-inputs` and the results stay in `genoeffects-work/example-results` after the containers exit. For your own study, put the request and its referenced tables together under `genoeffects-inputs`, preserve their relative paths, and select a fresh result directory under `/work`. The two `docker run` commands work without container network access. The initial `docker pull` needs access to a registry unless the image is already present.

## Reading an effect estimate

In a quantitative-trait scan, `beta` is the fitted marker slope before shrinkage, after adjustment for the covariates in the model. With allele dosage as the predictor, its units are trait units per additional counted allele. With a 0/1 carrier indicator, the slope is the adjusted carrier–noncarrier difference in trait units. Record the allele or carrier definition and the trait direction. A posterior column such as `benefit_mean` can reverse the original sign when a lower trait value is favourable.

The sampling standard error (`se`) estimates how much the fitted slope would vary across repeated samples under the stated model. The posterior standard deviation (`posterior_sd`) describes the spread of the effect under its fitted posterior, conditional on the observations and the estimated prior. Use the sampling SE for a regression test and the posterior distribution for a credible interval. The Workstation summary importer preserves an absent SE as missing. GenoEffects summary-effects requires a finite, positive SE for an effect estimate used in its fit. [Stephens, *Biostatistics* (2017)](https://pmc.ncbi.nlm.nih.gov/articles/PMC5379932/)

A marker fitted one at a time gives a marginal association conditional on the recorded covariates. Linkage disequilibrium (LD) can give several correlated markers similar slopes when they tag the same underlying signal. These rows share study material. Report the number of distinct individuals or lines as well as the number of marker–trait rows. Where observations repeat within an individual, family or site, retain that grouping when specifying the model or estimating uncertainty. A marginal scan alone cannot resolve which linked variant causes the trait difference. [Young, *PLOS Biology* (2024)](https://doi.org/10.1371/journal.pbio.3002568)

## P values, adjusted P values and sign probabilities

A two-sided P value compares the observed test statistic with its reference distribution under the null hypothesis. For a prespecified slope in ordinary linear regression with independent normal errors of equal variance, the null statistic for a zero slope is `t = beta / se`, and `P = 2 Pr(Tν ≥ |t|)` with residual degrees of freedom ν. Other models can use a different reference distribution. For imported results, retain the supplied P value and the originating test.

Benjamini–Hochberg (BH) adjustment uses the full family of valid P values included in the adjustment. Sort those m values in ascending order. At rank i, the adjusted value is the smaller of 1 and the minimum of `m × P(j) / j` over ranks j from i to m. Applying a common threshold controls the expected fraction of false discoveries among rejections under valid null P values and independence, or under the positive dependence conditions of Benjamini and Yekutieli. The Workstation import table keeps the supplied probability in `p_value` and the adjusted value for the accepted rows in `input_subset_bh_q`. Record which tests were supplied. As a hand calculation, the three P values 0.02, 0.07 and 0.60 give adjusted values 0.06, 0.105 and 0.60. [Benjamini and Hochberg (1995)](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x) · [Benjamini and Yekutieli (2001)](https://doi.org/10.1214/aos/1013699998)

The local false sign rate (`lfsr`) answers a directional question for one effect. Under the fitted posterior it is the smaller of `Pr(β ≤ 0 | data)` and `Pr(β ≥ 0 | data)`. An effect exactly equal to zero counts as an error for either strict sign claim. Report the posterior direction together with the lfsr. This probability depends on the likelihood and fitted prior. BH-adjusted P values instead summarize the position of a test in its declared testing family. [Stephens, *Biostatistics* (2017)](https://pmc.ncbi.nlm.nih.gov/articles/PMC5379932/)

## Reading a GWAS diagnostic

For a panel of markers, the genomic inflation factor compares a median association statistic with its expected null median. Its magnitude depends on sample structure and can also increase with sample size and polygenic signal. Use the sampling design, relatedness estimates and QQ plot when choosing a covariance model. A value above 1.1 on its own does not identify a confounder or justify rescaling every test statistic. Retain the fitted model and the reported diagnostic with the results. [Yang et al., *European Journal of Human Genetics* (2011)](https://doi.org/10.1038/ejhg.2011.39)

## Choosing an interval

| Question | Setting and interpretation |
| --- | --- |
| Where does the fitted model place the effect? | `--credible-mass` sets the target central probability. For target c the reported endpoints are the (1 − c)/2 and (1 + c)/2 posterior quantiles. The closed interval contains at least c of the fitted mass; a spike at zero can increase that probability. |
| What sampling interval describes one prespecified marginal effect? | Select the pointwise Student reference. Read `raw_reference_lower` and `raw_reference_upper` on the original effect scale. Its interpretation depends on the fitted sampling model. |
| Which intervals cover a prespecified set of comparisons together? | In Workstation, choose **Simultaneous coverage**. In GenoEffects, use `--reference-interval-scope within_trait` or `whole_analysis` and supply the desired family level with `--reference-confidence-level`. Read `simultaneous_reference_lower` and `simultaneous_reference_upper`. The program applies the family adjustment. |

When a kinship covariance is estimated from the outcomes, the Student reference is approximate. Fix the intended candidate family and traits before reviewing their effects.

The [fixed-design stress test](paper/MANUSCRIPT.md#the-interval-and-its-target-determined-observed-coverage) illustrates this choice. In the eight additional datasets the central 90% EB interval covered 292 of 1,152 fixed marker projections; the pointwise Student reference covered 1,091. For a fixed projection use the reference interval columns. For directional assessment report lfsr with the sampling model and residual degrees of freedom. At five residual degrees of freedom the ratio of observed to model-expected wrong signs was 2.189 even after Student-tail matching in the sign simulation. That low-df result does not support a calibrated sign-error claim.

For pointwise coverage, one repetition succeeds when the interval for a prespecified marker contains that marker's target. For simultaneous coverage, a repetition succeeds only when **every** interval covers its own target in the prespecified family. Under a Bonferroni construction with m comparisons and family confidence 1 − α, each two-sided interval allocates α/(2m) to each tail. This bound permits correlated markers if the individual reference intervals are valid. A coverage claim about an entire future group also counts success once per complete group and requires a design that represents future groups. An average across marker rows cannot establish that claim. [NIST, Bonferroni intervals](https://www.itl.nist.gov/div898/handbook/prc/section4/prc473.htm)

## Replaying a result

Keep the original input files or their checksums, the request, program version, counted allele and measurement units together. Rerun the same request in a new directory. Compare matched row identifiers, estimates, standard errors, interval scope and completion states. If two outputs differ, check input hashes, model settings, missing-data handling and backend versions before interpreting the difference biologically.
