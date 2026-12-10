# ORYVIA Workstation and GenoEffects for marker association and effect estimation: a numerical, simulation and rice field evaluation

**Yue Dong**  
**Research software report · 10 December 2026**

## Abstract

ORYVIA Workstation and GenoEffects link marker association to empirical Bayes effect estimation on Windows and Linux. The evaluation combined comparison with independent R and regression implementations, simulation against known effect targets and a frozen prediction in a different rice environment. Under a simulated kinship null, an ordinary linear model rejected 18.75% of 79,989 eligible marker tests at the nominal 5% level. A mixed model with null-fitted kinship covariance rejected 5.08%. In a fixed-design stress test, 90% empirical Bayes credible intervals covered 65 of 288 marker–trait projections in two datasets and 292 of 1,152 in eight additional datasets. Pointwise Student intervals covered 272 and 1,091, respectively. In a separate experiment using observed rice genotypes and simulated phenotypes, simultaneous 90% intervals covered a complete prespecified family in 3,665/4,000 null simulations and 3,907/4,000 simulations with two contributing markers. In Fuyang, China, a frozen 17-marker predictor had a cluster-weighted error of 44.094 cm across 58 cultivar–year means, compared with 42.919 cm for the historical mean. The software can reproduce specified numerical models and report distinct forms of uncertainty. The results also identify settings where posterior intervals are too narrow for a fixed-effect interpretation and where a marker score adds no predictive benefit.

## Introduction

A quantitative-trait association table usually contains a signed slope, a standard error and a P value for each marker. A breeder considering the next field trial may also want to know the probability of assigning the wrong sign or the accuracy of a prediction in a new environment. Each question needs a different target and a different validation design. Markers in linkage disequilibrium can tag the same underlying effect. A collection of marker rows measured on the same plants therefore provides limited independent evidence about prediction in a new field.

ORYVIA Workstation provides a Windows interface for matching genotypes to phenotypes, fitting models, inspecting results and exporting analyses. GenoEffects provides a Linux command line for a shared scientific core. Yue Dong's contributions include the software, its genotype and phenotype intake, the connections between fitting and effect estimation, result export and the validation workflows described here. The underlying association models, adaptive shrinkage, multivariate shrinkage and multiplicity adjustments have established authors and implementations. This study evaluates the behavior of the two products under specified conditions. [Kang et al. (2010)](https://doi.org/10.1038/ng.548) · [Stephens (2017)](https://doi.org/10.1093/biostatistics/kxw041) · [Urbut et al. (2019)](https://doi.org/10.1038/s41588-018-0268-8)

## Methods

### Association and effect estimation

Individual-level analyses start with a genotype matrix, a phenotype table and any declared design covariates. Sample identifiers align the tables. The quantitative-trait general linear model (GLM) fits the marker alongside those covariates. With dosage coding, the slope is in trait units per additional counted allele. With a binary carrier indicator, it is the covariate-adjusted carrier–noncarrier difference. The mixed linear model (MLM) fits the covariance under the null once per trait using a genomic relationship matrix, then uses that covariance to scan markers. Both a large true polygenic component and unmodelled structure can increase the genomic inflation factor. The tested editions report inflation as a diagnostic and preserve the requested model. [Kang et al. (2010)](https://doi.org/10.1038/ng.548) · [Yang et al. (2011)](https://doi.org/10.1038/ejhg.2011.39)

The effect-estimation step uses signed estimates and their sampling standard errors. Its single-trait empirical Bayes model fits a zero-centred normal mixture with a point mass at zero. The current default favours mass on zero and, when finite residual degrees of freedom are available, matches the observed Student tail probability to a normal reference before fitting. Posterior means, standard deviations and quantiles condition on the fitted prior. The local false sign rate, or lfsr, is the smaller posterior probability of an effect being nonpositive or nonnegative. Calling a strictly positive or negative sign on a true zero counts as an error. For multivariate shrinkage the optional R route calls `mashr`. The external package implements the underlying multivariate model. [Stephens (2017)](https://doi.org/10.1093/biostatistics/kxw041) · [Urbut et al. (2019)](https://doi.org/10.1038/s41588-018-0268-8)

### Quantities used in the comparisons

Let $b_j$ be the estimated slope for marker $j$ and $s_j>0$ its sampling standard error in the original trait units per unit of genotype. The shrinkage model uses fixed component standard deviations $\tau_k$, with $\tau_0=0$. Write $\phi(x;0,v)$ for a normal density with variance $v$. For the working sampling errors $\tilde s_j$, the program chooses nonnegative weights summing to one by maximising

$$
\ell(\pi)=\sum_j \log\!\left[\sum_k\pi_k\,\phi(b_j;0,\tilde s_j^2+\tau_k^2)\right]+(\lambda_0-1)\log\pi_0 .
$$

The default $\lambda_0=10$ favours the zero component. Setting $\lambda_0=1$ omits the penalty. With linked markers the sum is a marginal composite objective. Under the finite-degree-of-freedom rule, $\tilde s_j=|b_j|/z_j$, where $z_j=\Phi^{-1}(F_{\nu_j}(|b_j|/s_j))$, $F_{\nu}$ is the central Student distribution function, and $\Phi$ is the standard normal distribution function. The implementation evaluates extreme tails on the log scale. Near zero it uses the limit $s_j\phi(0;0,1)/f_{\nu_j}(0)$, where $f_\nu$ is the Student density. For rows with unknown degrees of freedom the automatic rule carries the original $s_j$ forward. Tail matching aligns one observed tail area. It leaves uncertainty in the fitted prior outside the posterior intervals. [Stephens (2017)](https://doi.org/10.1093/biostatistics/kxw041) · [mashr input specification](https://stephenslab.github.io/mashr/reference/mash_set_data.html)

For the external field comparison, let $e_{ig}=y_{ig}-\hat y_{ig}$ denote a cultivar–year prediction error in genetic cluster $g$. If $n_g$ means were observed in that cluster, the reported error in centimetres is $\sqrt{G^{-1}\sum_{g=1}^G n_g^{-1}\sum_{i=1}^{n_g} e_{ig}^2}$. In this study $G=16$. The resampling unit is the cluster, so four measurements of one cultivar in different years cannot contribute four independent clusters.

### Simulation designs and independent numerical references

**Confounding and detection.** In the first design, 200 independent null datasets contained 150 individuals and 400 markers each. All genetic effects were zero. Kinship accounted for half of the simulated residual variance and neither model used principal components. In a separate design, each of 32 paired replicates contained 120 individuals from two population groups, 320 markers, a null phenotype and a phenotype with one effect of 0.65 per allele copy. The comparison included the unadjusted GLM, a GLM with one genotype principal component, and the MLM. For the latter experiment the endpoints were the presence of any Bonferroni-positive marker in the null scan and detection of the injected marker. The unit of replication was a simulated dataset.

**Numerical and sign checks.** An independent R comparison used `ashr` with three synthetic datasets of 128 estimates and component standard deviations of 0, 0.2, 0.6 and 1.8. The comparison recorded maximum absolute differences with mixture weights held fixed and with the weights fitted. A separate sign-calibration experiment generated 600 datasets of 2,000 markers per setting, with 70% true zeros. A call required lfsr below 0.05. Dividing observed wrong signs by the sum of the reported lfsr values gives the observed-to-expected error ratio. The ideal ratio is one. Confidence limits for the ratio used 2,000 resamples of complete datasets.

**Marginal and family coverage.** For the fixed-design stress test, the target for each marker was its coefficient in a separate projection of the known conditional phenotype mean on that marker and the design covariates. The recorded genotypes and covariates determine this target. It can include contributions from correlated markers. Each dataset contributed 72 marker patterns and two traits. The comparison used central 90% posterior credible intervals and pointwise 90% Student confidence intervals for the unshrunk slope. The calculations restored the measured trait direction before checking the endpoints. Two original datasets and eight additional datasets were evaluated separately.

A second experiment held the observed dosages at 17 rice loci fixed for 136 materials. Each repetition generated two quantitative phenotypes with Gaussian errors independent between materials and correlation 0.55 across traits. Thirty-two of the 34 planned marker–trait contrasts were estimable. All 34 counted in the Bonferroni adjustment. Success required coverage of all 32 estimable projections in the same repetition. Each scenario comprised ten batches of 400 phenotype pairs. A separate QR regression calculation evaluated every pair. The product engine and QR calculation were compared on the first pair of each batch. Confidence limits for the coverage proportion use the exact binomial interval across independent phenotype pairs conditional on the fixed design. [Dunn (1961)](https://doi.org/10.1080/01621459.1961.10482090) · [NIST, simultaneous confidence intervals](https://www.itl.nist.gov/div898/handbook/prc/section4/prc473.htm)

**Reference groups.** A separate simulation used a full group of eight latent effects as the unit to be covered in a future draw. Reference groups provided known true effects and could contain dependent members. The procedure used the lowest member conformity score in each group and a prespecified effect-magnitude stratification. The intended guarantee was 90% future-group coverage with 95% confidence over an independent reference panel under the same within-stratum sampling law. Panels of 99 and 499 reference groups were evaluated on the same future groups within each seed. The design included sparse Gaussian effects, skewed continuous effects and heavy-tailed observation errors. Each mechanism contributed 256 independently generated seeds and 1,536 future groups per seed. The two reference budgets do not double that denominator. [Vovk (2012)](https://proceedings.mlr.press/v25/vovk12.html)

**External field outcome.** Models trained on 2009–2011 data were frozen before scoring height in Fuyang in 2012, 2013, 2017 and 2018. The field outcome came from the four Fuyang columns in supplementary Table 3 of Huang and colleagues. The source sampled three plants per plot and supplied a cultivar–year mean. Matching required a unique normalised cultivar name and country of origin in the genotyped material. Known discovery accessions were excluded from the primary comparison. The wet/dry forecast averaging rule and genotype eligibility criteria were fixed before scoring. The primary models were the historical mean, ordinary regression on the fixed genetic score, ordinary regression on all 17 markers, and the frozen model that adds a genetic adjustment to its historical forecast. Mean squared errors were calculated within genetic cluster and averaged equally across clusters before taking the square root. The paired error comparison resampled all records of a cluster together. [Huang et al. (2025), field study and supplementary tables](https://doi.org/10.3390/ijms26136249) · [Wang et al. (2018), 3K rice collection](https://doi.org/10.1038/s41586-018-0063-9)

## Results

### Population structure altered both false positives and detection

At the 5% threshold, the GLM rejected 18.75% of 79,989 estimable marker tests under the kinship null. The MLM rejected 5.08%. The average genomic inflation factor was 2.516 for the GLM and 0.994 for the MLM, whose across-dataset standard deviation was 0.094. These rejection percentages pool correlated markers within datasets. The 200 independently simulated datasets define the replication count.

In the two-group design, at least one Bonferroni-positive null marker occurred in 32/32 unadjusted GLM scans, 1/32 scans with one principal component, and 1/32 MLM scans. The injected marker was detected in 16/32, 27/32 and 22/32 scans, respectively. One principal component captured the confounder in this design. The relationship matrix in the MLM included the chromosome carrying the signal, which matters when interpreting the detection comparison.

### Agreement with R did not ensure calibration at small residual degrees of freedom

With the mixture weights held fixed, the largest discrepancy across the three `ashr` comparisons was 5.33 × 10⁻¹⁵ for the posterior mean and 6.66 × 10⁻¹⁶ for lfsr. When the mixture weights were fitted in each implementation, the maxima were 6.19 × 10⁻⁷ and 4.25 × 10⁻⁷, respectively. Both programs can reproduce the same conditional calculation and still inherit its assumptions about the standard errors.

| Noise and SE treatment | Selected calls | Wrong signs | Sum of lfsr | Observed/expected errors (95% interval) |
| --- | ---: | ---: | ---: | ---: |
| Independent errors, known SE | 64,997 | 472 | 492.9 | 0.958 (0.874–1.040) |
| Groups of four with correlation 0.75, known SE | 64,970 | 469 | 493.3 | 0.951 (0.857–1.050) |
| Independent errors, estimated SE, 10 df, no adjustment | 86,649 | 7,653 | 695.7 | 11.000 (10.742–11.253) |
| Same estimated SE, Student-tail matching | 34,350 | 572 | 522.9 | 1.094 (1.004–1.185) |

Tail matching reduced wrong signs at 10 residual degrees of freedom while reducing correctly signed calls from 78,996 to 33,778. With independent errors the adjusted ratios at 7 and 5 degrees of freedom were 1.335 and 2.189. The remaining underestimation matters when a sign call changes which lines advance to a subsequent trial.

### The interval and its target determined observed coverage

| Interval for the marker projection | Original two datasets | Eight additional datasets |
| --- | ---: | ---: |
| Central 90% EB interval, current defaults | 65/288 (22.57%) | 292/1,152 (25.35%) |
| Central 90% EB interval, uniform mixture-weight prior and unadjusted SE | 136/288 (47.22%) | 601/1,152 (52.17%) |
| Pointwise 90% Student interval for the unshrunk slope | 272/288 (94.44%) | 1,091/1,152 (94.70%) |

Both product source entry points gave the same counts for every seed and setting. There were ten independent datasets. The denominator of 1,440 marker–trait rows counts correlated projections across those datasets. The default interval runs from the 5th to the 95th posterior percentile. A point mass at zero can put more than 90% of the fitted posterior mass between those endpoints. The interval covered roughly one quarter of the fixed-design targets. Covering all the effects in a family is a separate event.

| Simulated conditional mean on observed rice dosages | All estimable contrasts covered by pointwise intervals | All estimable contrasts covered by simultaneous intervals | Exact 95% interval for simultaneous coverage |
| --- | ---: | ---: | ---: |
| Null | 389/4,000 (9.73%) | 3,665/4,000 (91.63%) | 90.72–92.47% |
| Two contributing markers | 1,002/4,000 (25.05%) | 3,907/4,000 (97.68%) | 97.16–98.12% |

The simultaneous intervals averaged 1.83 times the width of the pointwise intervals. Across the 20 engine checks the largest absolute difference from the independent QR lower limit was 2.22 × 10⁻¹⁵. Under valid individual references the family adjustment allows dependence between markers. When the covariance is itself estimated from the outcomes, the Student reference is approximate.

The future-group simulation addressed a third target. It contained 393,216 future groups per mechanism and 1,179,648 across the three mechanisms. In the prespecified strong stratum under sparse Gaussian effects, the procedure covered all eight effects in 33,011/33,754 groups (97.80%) with 99 reference groups and 31,454/33,754 (93.19%) with 499. Average member widths across the sparse Gaussian scenario were 1.692 and 1.364 in simulated effect units, respectively. The smaller panel required a more conservative order statistic. These results apply to the generated groups with known true effects. A second noisy measurement of an unknown biological effect cannot directly provide the truth labels that this guarantee requires.

### A frozen height score did not improve prediction in Fuyang

Seventeen cultivars in 16 genetic clusters contributed 58 cultivar–year means with available measurements. Cluster-weighted root mean squared error (RMSE) was **42.919 cm** for the historical mean, **44.027 cm** for regression on the fixed score, **43.834 cm** for ordinary regression on the 17 markers and **44.094 cm** for the frozen genetic adjustment. Relative to the historical mean, the adjustment increased mean squared error by 102.21 cm². The 95% percentile interval from 10,000 resamples of the 16 genetic clusters was 23.63–189.11 cm². The observed mean exceeded the historical mean by 25.65 cm, while the mean genetic adjustment moved the forecast down by 1.40 cm.

### Installation and scope of software execution

The fixed-design comparison used the 2026.12.10.5 Workstation source and GenoEffects 0.1.0.dev9+native.28.4, executed separately with Python 3.13.7, NumPy 2.5.4 and SciPy 1.18.1. The source implementations share numerical code. Their agreement tests delivery consistency. The independent QR calculation and R implementation provide separate numerical references. The calibration and field experiments above were evaluated against their recorded inputs and outputs.

The Windows 2026.12.10.6 installer was tested using a standard current-user installation on Windows Server 2022. The installed GLM returned 1,200 marker–trait rows from the packaged two-trait example. The local service preserved imported P values and missing standard errors. Edge rendered the method catalogue, which contained 101 entries, 84 callable. In a separate Windows installation, external R 4.5.2 and `mashr` 0.2.79 fitted 48 marker–trait combinations using supplied error covariance. Those runs tested different optional-dependency configurations.

Two fresh GitHub-hosted Windows Server 2022 Datacenter x64 machines (OS build 10.0.20348, runner image 20261129.381.1) tested the 2026.12.10.7 installer. Each run stopped the service between starts and verified two distinct service instances. Both rendered the English method catalogue in Edge (101 entries, 84 callable) and exported the two-trait GLM. For a two-row import, both retained P values of 0.80 and 0.03, returned Benjamini–Hochberg adjusted values of 0.80 and 0.06, and plotted the original P values in the QQ PDF. An external R 4.5.2 installation with `mashr` 0.2.79 produced byte-for-byte identical output for the same 48 marker–trait combinations in the two Windows releases.

| Hosted run ID | Installation and dependency check | Verified service starts | GLM rows |
| --- | --- | ---: | ---: |
| 48565419929 | Standard current-user setup, two installed runtime files verified | 2 | 1,200 |
| 48565426672 | Offline setup rejected an empty cache (exit 7), then accepted the original NumPy wheel in the adjacent `wheel-cache` directory | 2 | 1,200 |

The GenoEffects 0.1.0 wheel and offline kit were tested on x86-64 musl Linux with CPython 3.12. Across two offline Alpine 3.22 guests, all 54 named methods completed their own synthetic example and produced result JSON. A later check of the exported table contents identified one exception: the correlated Gaussian observation-likelihood example wrote the joint value to JSON but left its observations TSV empty. The [updated source and stand-alone converter](../CLI_WORKFLOWS.md#export-an-observation-likelihood) export the joint value and observation counts without refitting. Forty-eight ran with the core dependencies. Six required external R 4.5.0 and the relevant packages. The six optional fits used horseshoe, GHS, MCMCglmm, susieR, bcf and CAUSE, which retain their developers’ method and implementation credits. A hosted Ubuntu 24.04 system repeated the 48 core fits inside Alpine. A separate installation used the offline kit in an unprivileged container with networking disabled. The Python source edition also installed from a clean snapshot into a virtual environment on Ubuntu 24.04 with glibc 2.39 and CPython 3.12.3. Four installed-package regression tests passed, including an independent check of the ordering of two subnormal P values. A fresh analysis produced output and the matched-filter example wrote its result table. Completing a bundled example establishes that the documented path runs. The calibration and field comparisons cover the endpoints and datasets specified above.

## Discussion

The null simulations show why study design matters for deciding how to adjust association tests. A kinship adjustment brought rejection close to its nominal level in one null design. In a different design, a single principal component detected the injected signal more often than the tested mixed model. The same EB computation that matched an external implementation closely underestimated sign errors when residual degrees of freedom were small, and its credible intervals undercovered fixed-design marginal slopes. Users comparing a family of selected effects should declare the target and family before seeing the outcomes.

Field transfer imposed an additional requirement. A predictor trained across earlier seasons had to reproduce height in a new location, where the mean had shifted by more than 25 cm. The genetic adjustment was small and in the opposite direction. Four trial years at one site and a modest number of eligible genetic clusters limit the geographic inference. Name and origin matching also leave potential uncertainty about seed-lot identity. These outcomes support reporting an environment-specific baseline alongside a marker-based prediction and treating the sampled plant, genotyped line, genetic cluster and field environment as distinct units.

## Data, software and attribution

Yue Dong is the author of this report and the named author of the two software editions. The article reports original analyses of simulated data and a secondary analysis of existing rice observations. Credit for the Fuyang experiment belongs to Huang and colleagues, and credit for the 3K genome resource belongs to its contributors. The Fuyang article is distributed under CC BY 4.0 and identifies the field supplement in its data statement. Obtain the field supplement and genotype resources from their original providers and follow their respective terms. This report distributes aggregate analyses. The supplementary table accompanying this manuscript contains simulation counts and computational comparison summaries. In the field analysis, the original supplementary ZIP was identified by SHA-256 `0eb93fc9bba2521f6b04ddb0f14456ca307f8f5e896601a1d4dcc21f622fe9f7`. [Fuyang supplement](https://mdpi-res.com/d_attachment/ijms/ijms-26-06249/article_deploy/ijms-26-06249-s001.zip) · [3K rice genome resource](https://doi.org/10.1038/s41586-018-0063-9)

For source-based replay, the product benchmark `tests/benchmarks/benchmark_projection_interval_coverage.py` generates the two sets of fixed-design projection counts. Each edition includes an operating report and a tool index with the inputs, outputs, platform availability and external dependencies of its documented methods. The operating report gives commands to run a synthetic study and explains how to interpret the exported fields. Each software citation should identify the product, version and scientific model used. Two earlier records establish the history of the October workstation and its separate launcher. Each gives a DOI for that specific deposit. The software licence supplied with a given edition and the permissions of each external package apply to its files. [Historical Workstation](https://doi.org/10.5281/zenodo.23431746) · [Historical launcher](https://doi.org/10.5281/zenodo.23634679)

For the GenoEffects simulation replay, run the following command at the top of the source tree with NumPy and SciPy installed. The replay in the archived v0.1.0 source checks 80 supplementary counts and reports the number verified. The current [replay script](../../tests/benchmarks/benchmark_projection_interval_coverage.py) also writes `totals.current_default` and `totals.historical_settings`, each split into the original and additional datasets. The 20 entries in `seed_rows` give the numerator and denominator for each of ten seeds under both settings.

```sh
python -B tests/benchmarks/benchmark_projection_interval_coverage.py > projection-coverage.json
```

To check the installed GenoEffects program, run `genoeffects doctor --verify-payload`, then `genoeffects self-test --output installation-check.json` in a fresh writable directory. For the Windows example, open **Tutorials**, select the two-trait association lesson and run the GLM. Check the exported trait and marker identifiers along with the row count. The identities below refer to the software actually tested in this study. Each later build requires its own installation record.

**Supplementary material.** [Aggregate simulation results](SUPPLEMENTARY_COUNTS.tsv) records the data needed to recompute the interval counts by seed and batch, the sign-calibration ratios and the external numerical comparison. The published field input is linked above. File identities for the tested binary builds are given below.

| Tested artefact | SHA-256 |
| --- | --- |
| ORYVIA Workstation 2026.12.10.6, Windows x64 Setup | `d27b65311df295b0d13ee048a91f88baa96713b3fe4bb91f477a598f833ad633` |
| ORYVIA Workstation 2026.12.10.7, Windows x64 Setup | `0260745330a8a0f28abe227f0c202a133131607db9c65b48a813ba998b59011a` |
| GenoEffects 0.1.0, CPython 3.12 musllinux x86-64 wheel | `36d2cf91ce341da1066ce26553f845aec3e556212fcbff978c0edee862dcf1a5` |
| GenoEffects 0.1.0, offline musl x86-64 kit | `0b51e0b4788a068fbba59e99240246080e0369777cd196cb534f64d82d56284b` |
