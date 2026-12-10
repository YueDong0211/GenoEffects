# GenoEffects command-line workflows

See the [installation instructions](../README.md) and [input guide](INPUTS.md) for genotype values, ploidy and effect units.

## Reviewing genomic inflation

The QQ plot and genomic inflation factor λGC are diagnostics. Even without confounding, a polygenic trait can show inflation that increases with sample size. Interpret λGC with the sampling design and observed relatedness before choosing a covariance model. [Yang et al. (2011)](https://doi.org/10.1038/ejhg.2011.39)

## Run a method on its own

`genoeffects method --list` prints the methods you can run. Choose an ID, then inspect its input contract and accepted settings. For example, `robust_loss` compares effect estimates under different residual loss functions. Try the synthetic case before supplying your own observations:

```bash
set -o pipefail
genoeffects method --list
genoeffects method robust_loss --describe
genoeffects method robust_loss --example |
  genoeffects method robust_loss --request - --set independent_units_confirmed=true -o loss-output
```

Each method description includes the equations registered for this version and their references. Match records within a method by `formula_ids` when building a pipeline.

## Export an observation likelihood

The Gaussian observation model evaluates one joint density over the observed coordinates. Correlated coordinates share that likelihood. For example, two observed coordinates and one missing coordinate yield a single log likelihood and a missing count of one. In the independent-observations model, the calculation also supplies the individual log contributions.

The current source writes a `likelihood_summary` table with the log likelihood, its state, the observation unit and counts of observed, missing, censored and truncated values. GenoEffects 0.1.0 stored this summary in JSON; its correlated Gaussian example produced an empty observations TSV. To recover the summary from a completed 0.1.0 fit, run the [standalone converter](../tools/export_observation_summary.py) with Python 3.8 or later. This reads the saved calculation without refitting it.

```sh
python3 tools/export_observation_summary.py result/result.json --output likelihood-summary.tsv
```

The converter also accepts `calculation/observation_likelihood.json`. With an archived result it verifies the saved input digest before recovering the unit. When that input is absent, it exports the available values, leaves the unit empty and reports the missing unit on standard error. A negative-infinite log likelihood at a known support violation is represented by a blank numeric cell and `likelihood_state=outside_support`. An all-missing Gaussian vector has log likelihood zero and `likelihood_state=no_observations`. Keep the state and counts with the numeric column. An existing output path is rejected.

The SuSiE and Bayesian causal forest command-line examples include synthetic individual-level measurements. The CAUSE example uses a fixed seed, 100,000 independent simulated markers, non-overlapping summary samples and a null causal effect. Save the example and run `--validate` to check allele alignment, marker sets and input declarations. Fitting requires the corresponding native R package.

`--request -` reads JSON from standard input. To edit a request and keep its provenance, save `--example` to a file, replace its synthetic observations, then use `--request your-request.json --validate` before running it into a new directory. Each `--set KEY=JSON` replaces one documented setting for that invocation. This synthetic example declares independent observational units; for real data, make that declaration only if the sampling design supports it. Inspect `loss-output/result.json` and `loss-output/output_index.json` for the estimates, diagnostics and file map.

