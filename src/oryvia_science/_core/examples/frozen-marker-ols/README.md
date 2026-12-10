# Historical multi-marker regression

Estimate a separate coefficient for each declared diploid marker using dated historical phenotypes. Forecast new materials at a new trial from their genotypes, with no target-season phenotypes. This companion calls the same native, unpenalized least-squares solver available in the ORYVIA method library and Linux CLI. Use it alongside the historical mean, fixed-score and hierarchical forecasts. Its performance depends on how closely the new trial matches the historical fields.

### Prepare and fit

Use UTF-8 tab-separated text. Choose the response definition, recorded measurement unit, growing season and last eligible date before examining target outcomes. Each accepted historical record represents one accession's average measurement in one field trial.

| Input | Columns and meaning |
|---|---|
| `markers.tsv` | `marker counted_allele center` in fitting order. Use unique marker IDs, A/C/G/T counting alleles, and mean dosages established in the discovery or historical reference panel before prediction. |
| `genotypes.tsv` | `sample_id`, followed by columns named `marker:counted_allele`, e.g. `m1:A`. An identifier such as `5:3179631:C:T` is accepted as written. If its counting allele is T, its dosage column is `5:3179631:C:T:T`. Each value is the counted-allele dosage from 0 to 2. Retain `NA`, `.` or an empty field for missing calls. |
| `history.tsv` | `sample_id group trial season available_date trait unit value`, optionally `fold`. Dates use YYYY-MM-DD. Each material belongs to one genetic group. A known set of duplicate/related accessions can share a group. Use globally consistent group IDs. |
| `targets.tsv` | `sample_id group trial season forecast_date trait unit` only. Supply a separate genotype table containing those material IDs. Harmonize assemblies and counting alleles first. |

For each training group, the adapter averages both the centered dosages and observed responses over that group's historical accession-by-trial records. Native ORYVIA fits an intercept and the marker coefficients to those group means with equal weights across groups. A missing dosage contributes its prespecified panel mean. The default minimum called fraction per material is 0.8, adjustable at preparation. For a completely absent locus, declare its dosage column and fill it with `NA`; also compare an analysis that removes it from both panels. Inference requires the grouped training design to have full column rank, with more groups than fitted coefficients. The point predictions here do not carry a calibrated out-of-location prediction interval.

```bash
python3 marker_ols.py prepare --markers markers.tsv --genotypes history-genotypes.tsv \
  --history history.tsv --trait height --unit cm --season DS --before 2012-01-01 \
  --out training-request.json
genoeffects method inference_diagnostics --request training-request.json -o fitted
```

In the workstation, select **Inference diagnostics → Residual projection** in the method library, import the same native request and download the full result JSON. On Linux, supply the native `result.json` from the output directory to the next command. Keep the request and result for reproducibility.

### Predict and compare

```bash
python3 marker_ols.py predict --fit fitted/result.json --genotypes target-genotypes.tsv \
  --targets targets.tsv --out forecasts.tsv
```

The output reports each accession's `call_rate` and `pred_ols` in the original phenotype units. Identifiers and dates allow later joins to field observations. The adapter checks chronological separation and excludes overlapping trial, material and group IDs. Verify identity across datasets using accession passports or genotypes before attaching different panel prefixes. Prefixes distinguish independently numbered groups and do not establish biological independence.

For an ensemble that was fixed before validation, run `prepare --omit-fold F` with each historical group fold ID, fit each request in native ORYVIA, and repeat `--fit` once for each resulting JSON. Predictions receive equal weight across those fits. For a prespecified equal mix of seasonal models, supply the same fold set for every season, give target records the season value `mixed` and pass `--mix-seasons`. Choose the seasonal rule before scoring.

For a comparison against material history, join `pred_ols` by `sample_id` and trial to the [material-history workflow](../material-history/README.md) as an extra target prediction. After harvest, submit its resulting request to **Multi-objective loss** for the paired error comparison. Retain an unrelated, previously unseen site or year for an independent assessment of any model chosen after inspecting results.


