# Material-history benchmark

For an accession with earlier field trials, predict its phenotype as its mean over those trials. A new accession receives the mean of the historical accession means. Every historical accession has the same weight in the population comparison, including accessions with measurements from multiple trials. This benchmark estimates the expected measured phenotype of a material under transfer. It carries both genetic and historical environmental effects.

### Input

Use UTF-8, tab-delimited text with headers. Keep accession identifiers as exact strings, including leading zeros. Run one target trial, season, unit and phenotype definition per request. Use an identical season ID for the same growing campaign across sites. Season labels consisting of years or year ranges, such as `2022-2024`, are checked for calendar overlap. A forecast for a calendar year or whole year range must be dated no later than its first target year. For named campaigns such as dry-season trials, record a dated field protocol to establish chronology.

| Table | Required columns |
|---|---|
| `history.tsv` | `sample_id trial_id season_id available_date trait unit value` |
| `targets.tsv` | `sample_id group trial_id season_id trait unit` |
| `observations.tsv` | `sample_id trial_id available_date trait unit value` |

Dates use YYYY-MM-DD. The history table takes one material mean for each prior trial. Collapse field replicates to the prespecified trial means before import. Exact duplicate records count once. Conflicting duplicates stop the run. History and observation files can specify an additional `source` column; the observation file can also include `season_id`. A trial and campaign in the target must be absent from history; all historical values must have been available before the forecast date. Use the recorded availability date when claiming a real-time forecast. Label retrospective trials with uncertain availability as retrospective.

Optional target columns such as `pred_ols` and `pred_hier` carry estimates frozen under the same date and data restrictions. The program can check the column format and chronology of supplied records. Users are responsible for provenance of external predictions, consistent accession names, trait protocols, trial dates and growing seasons.

### Forecast and evaluate

The companion workflow runs with Python 3.9 or newer and the standard library. Use a new output directory each time.

```bash
python3 material_history.py freeze --history history.tsv --targets targets.tsv --forecast-date 2022-01-01 --out preseason
python3 material_history.py score --frozen preseason/frozen.json --observations observations.tsv --out harvest
genoeffects method multiobjective_loss --request harvest/request.json -o comparison
```

On Windows, invoke the same file with Python. In the workstation, open the method library, select multi-objective loss and import `harvest/request.json`. Inspect grouped RMSE, MAE and mean-squared-error gain relative to the population mean. For dated multiple years on the same plants, aggregate repeated years according to the trial design. Distinguish those records from mutually independent validation cohorts.



### Missing measurements at harvest

The default requires a measurement for every frozen target. When field records are incomplete, add `--allow-missing-outcomes` to the **score** command. A blank, `NA`, a period in the value column, or an absent material row denotes an unavailable observation. Keep a measured zero as `0`. Sample IDs must belong to the frozen cohort and occur at most once. An empty measured set cannot produce a score.

The receipt lists every missing ID and reason, with planned and measured counts for each group. Predictions stay frozen. Interpretation is conditional on the measured members, weighted equally across the surviving groups. When field losses depend on the trait, their unobserved values may change the comparison. The scoring request and result carry the evaluated population and group counts for audit.


### How much could the missing plants change the conclusion?

At **freeze** time, optionally supply `--outcome-range LOW HIGH --range-source "field protocol or independent reference"`. The limits use the declared phenotype unit. The application checks the range against measured outcomes. It leaves each missing measurement unknown within that range.

For a material with candidate prediction *a*, historical reference *b* and outcome *y*, the reduction in squared error equals *(y − b)² − (y − a)² = (a − b)(2y − a − b)*. This is affine in *y*. Taking its smaller and larger endpoint at each missing material and summing with the original, frozen group weights gives the attainable limits for the whole trial. A positive lower limit means the candidate wins for every allowed completion. An interval spanning zero means the unobserved plants could change its ranking. These are bounds for a finite cohort under the stated support, not sampling confidence intervals. Endpoints for different candidates need not be reached by the same completed dataset. A common physical range is appropriate only if it applies to all enrolled plants.

The receipt and the scoring request's provenance contain `full_cohort_gain_bounds` with the unit, range source and exact rational endpoints based on the decimal representation of the stored values. Numeric endpoints outside the floating-point display range are null; the exact endpoints remain available. This implements support-based partial identification for a paired prediction comparison. [Horowitz and Manski, *Identification and estimation of statistical functionals using incomplete data*](https://www.sciencedirect.com/science/article/pii/S030440760500062X)

