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

The SuSiE and Bayesian causal forest command-line examples include synthetic individual-level measurements. The CAUSE example uses a fixed seed, 100,000 independent simulated markers, non-overlapping summary samples and a null causal effect. Save the example and run `--validate` to check allele alignment, marker sets and input declarations. Fitting requires the corresponding native R package.

`--request -` reads JSON from standard input. To edit a request and keep its provenance, save `--example` to a file, replace its synthetic observations, then use `--request your-request.json --validate` before running it into a new directory. Each `--set KEY=JSON` replaces one documented setting for that invocation. This synthetic example declares independent observational units; for real data, make that declaration only if the sampling design supports it. Inspect `loss-output/result.json` and `loss-output/output_index.json` for the estimates, diagnostics and file map.

