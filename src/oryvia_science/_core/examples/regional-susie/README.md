# Regional multi-signal fine-mapping from one large cohort

For a quantitative trait with independent Gaussian residuals, this workflow reads one regional dosage table in blocks. It removes fixed covariates, then fits the same fixed-prior two-signal model from within-cohort sufficient statistics. There is no reference LD panel. The input retains dosage and phenotype units. A credible set identifies competing markers within the declared region.

Install GenoEffects with its native susieR **0.14.2** dependency. The preparation step requires Python 3.12+ and NumPy. Export the editable workflow with `genoeffects example --profile regional --directory workflows`.

## Data and commands

Use a UTF-8 tab-separated table (optionally gzip). Include a unique text `sample_id`, `phenotype`, zero or more `cov_*` columns and two to 512 `marker_*` columns. Sort rows lexicographically by identifier, preserving leading zeros. Each genotype is the measured or explicitly prepared dosage of a named effect allele on the 0–2 scale. Record the allele and trait definition in your own study metadata. Select a common set of complete individuals before export. If missing genotypes have been imputed, document the method. The program rejects blanks, duplicate sample IDs, identical marker directions and invalid covariate rank.

```bash
cd workflows/regional-susie
python3 prepare_region.py --table region.tsv.gz --unit cm --request --out region.request.json
genoeffects method bayesian_sparse --request region.request.json -o regional-result
```

The same request opens in the workstation method library. For direct R use, omit `--request` to write sufficient statistics instead. Then run `Rscript --vanilla regional_susie.R statistics.json config.json fit.json`. Use new output filenames. Both routes report posterior inclusion probabilities, effects in trait units per dosage, approximate posterior standard deviations and purity-filtered credible sets. A nonconverged fit is marked partial.

## Model and scale

The covariate design $C$ includes an intercept. Let $Z$ contain marker dosages standardized using sample standard deviations before covariate adjustment. For any orthonormal residual basis $Q$ of $C$, use $X_*=Q^T Z$, $y_*=Q^T y$, and $m=n-\operatorname{rank}(C)$. Block Householder QR recovers $G=X_*^T X_*$, $g=X_*^T y_*$ and $t=y_*^T y_*$ without storing $Q$ or an individual-by-individual matrix. The Gaussian log likelihood, up to an additive constant, is $-m\log(\sigma^2)/2-(t-2b^Tg+b^TGb)/(2\sigma^2)$. The working prior scale is tied to $t/m$. Because susieR 0.14.2 scales the prior by $t/(m-1)$, the sufficient-statistics call multiplies the supplied relative prior variance by $(m-1)/m$.

The supplied configuration fixes two single-effect components and their prior variances, initializes noise variance at $t/m$, and estimates residual variance. Change `config.json` before generating the request to choose component count, prior scale, coverage, purity or convergence settings. Regional inputs cannot support kinship adjustment, individual phenotype predictions, refitting after changing the cohort, or individual-level cross-validation. Use the individual-data route for those analyses. Different sample-specific LD, outcome scaling and ancestry can change the scientific conclusions.

The likelihood equivalence follows Zou et al. and the blocked QR reduction follows Demmel et al. Mixture posterior estimates use the authors' IBSS implementation. [SuSiE sufficient statistics](https://doi.org/10.1371/journal.pgen.1010299) · [Tall-skinny QR](https://doi.org/10.1137/080731992)

The output retains native single-effect labels (L1, L2, …), their log Bayes factors and the purity of retained or excluded sets. A component log Bayes factor refers to its fitted residual update.
