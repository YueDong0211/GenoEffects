# Compare one frozen genetic score across expression scales

This optional workflow estimates a first-stage association from measurements of the same accessions. It requires Python 3.10+, NumPy and SciPy, installed by the workstation and the scientific package. The response can be FLC or another quantitative trait for which the supplied scale and covariates are meaningful.

### Individual measurements

Supply one UTF-8 TSV row per material. The columns are `sample_id`, `score` and either:

- `expression` and `reference` for nonnegative reported expression and a positive, sample-specific library reference in matching units. The workflow compares log₂(1 + expression) and log₂(1 + expression / reference).
- One or more named `y_*` columns for responses that are already on prespecified scales. For example, `y_log2` and `y_rank`. The workflow uses those supplied values directly.

Optional `pc_*` columns enter both models with an intercept. All scales must have the same samples in the same order. Missing or non-finite inputs stop the run. A kinship TSV starts with `sample_id`, followed by one column per material. Its row IDs and column IDs must exactly match the measurement table. The matrix must be symmetric and positive semidefinite. Document the marker set, kinship normalization, assay, tissue, units, collection conditions, frozen-score provenance, allele orientation, and cohort exclusions.

```bash
python3 expression_strength.py individual --table samples.tsv --kinship kinship.tsv --cohort leaf-field-trial --score-id discovery-fold2 --out strength
```

Omit `--kinship` for an ordinary linear first stage. `strength/strength.json` gives the slope and its standard error, squared t statistic (F for a single score), residual degrees of freedom, partial R² and an unadjusted 95% interval for each declared scale. These are fixed-model statistics when a covariance weight has been estimated. A constant adjusted score, saturated design, or response without residual variation produces `not_estimable` with the reason. The workflow imports no outcome-trait associations, makes no automatic scale selection and estimates no causal ratio.

For the kinship model, V(h) = (1−h)I + hK. For each response the algorithm profiles residual likelihood under the covariate-only model and compares a bounded interior estimate with the endpoints 0 and 0.999. The resulting V is held fixed for the regression with and without the externally frozen score. In the whitened fits, F = (SSE₀ − SSE₁) / (SSE₁ / df), where df = n − rank([covariates, score]) including the intercept, provided that the added score increases rank by one. At fixed covariance this equals the squared score t statistic. The estimation of h makes t-based inference approximate. The dense calculation and downloadable per-sample requests are bounded at 1,200 observations.

For each estimable scale, the workflow writes null and full requests for the installed command or workstation. In the workstation method library choose residual diagnostics and import the generated request. The supplied design is already whitened, including its intercept. `whitened_residual` in the downloaded table can be squared and summed to reconstruct each SSE.

```bash
genoeffects method inference_diagnostics --request strength/reported-null.json -o results/null
genoeffects method inference_diagnostics --request strength/reported-full.json -o results/full
```

### Join dosage-transfer output directly

The `projected` command reads a `dosage-transfer project` TSV and joins on both the original material ID and the named frozen score. Use the individual-measurement table above with its `score` column removed. Preserve string IDs including leading zeros. For measured scores from a matching chip or other reference assay, supply an optional TSV with columns `sample_id`, `score_id`, `value`. Confirm the same discovery weights, counted alleles, centering and score unit for both sources before combining them. A measured zero is a valid score. Directly measured values take precedence.

```bash
python3 expression_strength.py projected --table leaf-measurements.tsv --dosage projected.tsv --measured chip-scores.tsv --kinship kinship.tsv --cohort leaf-trial --score-id FLC2 --use-reconstruction --out leaf-strength
```

By default, eligible projected materials use their directly called dosages with discovery-mean filling. Pass `--use-reconstruction` to use the optional reconstructed scores. A diagnostic-only projection stops the fit unless the material has a directly measured score. With `--omit-diagnostic`, unsupported projections (including the default direct route with no usable calls) are explicitly excluded. A material whose ID does not match either table still stops the run. Sample membership, not phenotype magnitude, determines which materials enter the fit.

The output retains `matched.tsv`, the exact joined rows passed to the first stage, and `score-sources.tsv`, one entry for every submitted material. Each request includes source-file hashes, the selected scoring route and the counts from each source. When the explicit exclusion option changes the cohort, the workflow subsets both axes of the supplied kinship matrix to the same individuals and writes `matched-kinship.tsv`. With this option, the supplied PCs and kinship reference remain fixed; if your protocol requires recalculating them on the retained individuals, recompute them and resubmit the retained cohort. Existing `individual` and `summary` inputs remain usable.


### Summary-only input

```bash
python3 expression_strength.py summary --table estimates.tsv --out summary
```

Required TSV columns are `cohort_id, score_id, sample_set_sha256, adjustment_id, scale, effect_unit, beta, se, df`. The first four identify the same matched analysis and must agree across rows. `sample_set_sha256` is the lowercase SHA-256 of the UTF-8 JSON array of sorted material IDs, without spaces or ASCII escaping. Use the hash exported by the individual workflow when available. The program checks the supplied declarations; summary estimates alone cannot establish sample identity or reproduce adjustments. Provide ordinary or appropriately weighted single-score model standard errors, not robust Wald errors under an ordinary F label. An invalid negative standard error stops the run; an unestimable variance or residual df is reported explicitly. Each scale retains its own units.

