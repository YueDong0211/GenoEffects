# Transfer a frozen genetic score between assay platforms

Use a set of accessions genotyped on both platforms to check how much information the new assay retains. The reference input contains paired DNA measurements. It accepts genotype calls, marker identities and the original score definition. Phenotypes and expression have no input field. Two scores are always available on projection: one retains trustworthy measured calls and fills missing dosages with the original reference mean; the other adds optional inferences from nearby tag genotypes.

### Required files

Use Python 3.9+ and NumPy. Input NPZ files must contain numeric or fixed-length Unicode arrays such as `np.asarray(ids, dtype=str)`. Make each row a unique accession. Use one assembly and give each marker, tag and fingerprint a unique allele-aware ID, for example `5:3128672:T:G`, where the last allele is counted. Harmonize strand and reference coordinates before constructing the arrays. This workflow takes diploid hard calls, including heterozygotes. Encode missing as −1, then use 0, 1 and 2 for called allele counts. A numeric zero is a measured zero.

| NPZ array | Contents |
|---|---|
| `ids` | Unique accession IDs in row order. |
| `markers`, `tags`, `fingerprint_names` | Unique column IDs for score loci, genotype predictors and background fingerprints. Use separate loci for the background fingerprints. |
| `direct`, `fallback` | Two accession-by-score-marker call matrices from the new assay. A missing source can be an all-−1 matrix. |
| `tag_calls` | Accession-by-tag calls on the new assay. Tags may coincide with score loci if their allele labels agree. |
| `fingerprint` | Genome-wide background allele counts for grouping related material. Genotyping panels must use the same alleles. |
| `truth` | Paired, independent reference-platform hard calls. Include only in the calibration archive. |

The score JSON consists of `markers` and a list of `scores`. For each score supply `id`, `weights`, `centers`, `location` and `scale`. Both vectors follow the marker order. `centers` are the discovery-panel mean dosages, `location` is the mean of its weighted raw scores, and `scale` is the positive discovery-panel standard deviation. The score is `(sum_j weight_j × dosage_j − location) / scale`. Keep these parameters fixed for all accessions. The tools report error in units of this historical standard deviation.

```bash
OPENBLAS_NUM_THREADS=1 python3 dosage_transfer.py fit \
  --reference calibration.npz --scores scores.json --out frozen
python3 dosage_transfer.py project \
  --model frozen/model.npz --input new_accessions.npz --out projections.tsv
```

Run the same script using the workstation Python on Windows. Choose new output paths. The model archive contains the technical projection, frozen score definitions and identity fingerprints for checking new accessions. `heldout.tsv` permits an independent check of each paired score. `validation.json` reports the selected penalties, which direct and fallback markers survived each outer fold, within-fold improvements and a paired interval. For a retained external comparison, use `direct_meanfill` and `reconstructed` as separate candidate columns; preserve each sample's `status`. For held-out native loss evaluation, import the true score, the two forecasts and fingerprint group as an [ORYVIA multi-objective loss](../material-history/README.md) request.

### Training and validation

1. Cluster calibration accessions by connected components of the background-fingerprint identity graph. The defaults require 100 jointly called loci and at least 97% identity for an edge. Every pair of calibration accessions needs sufficient shared fingerprints so that grouping can assess it. Assign whole groups to five deterministic folds. Paired DNA measurements refer to the same accession. Genuine missing or conflicting sample IDs require resolution before fitting.
2. In each training split, compare each platform with reference calls. The defaults require 30 comparable calls and 97% agreement at a score locus. Direct calls have priority over the secondary platform. To require evidence for both alleles, add `--min-carriers 5`: five distinct paired records must carry each allele within that split. Historical defaults should be adapted in a separate training cohort when allele frequency or platform errors differ.
3. Select a tag if at least 80% of that training split has calls and its observed dosages vary. Tags at score loci additionally undergo the same within-training concordance check. Subtract the training mean and divide by the population-form standard deviation of called dosages. A missing predictor has centered value zero. Keep trusted measured responses. At each locus fit the remaining prediction by minimizing the sum of squared errors plus λ times the squared coefficient norm, with an unpenalized intercept and only rows with reference calls at that locus. Clip novel inferred dosages to the diploid range. An accession with no observed retained tag obtains its direct score.
4. Choose λ from 0.1, 1, 10 and 100 by inner genetic-group validation on cells missing from the accepted assay calls. Each inner split computes its own trust mask, retained tags, scales and regression coefficients. The outer test fold supplies reference truth only after predictions are made. A tie selects the larger penalty. For calibration stocks use their held-out values. Final fitting pools the calibration stocks for future accessions.
5. To evaluate a full score, reference calls must be complete at every nonzero-weight marker. The paired loss difference is the squared error of direct mean filling minus that of reconstruction. The 95% interval resamples genetic groups 10,000 times, weighting groups equally. For each frozen score, a positive lower limit and an estimable reference R² enable optional reconstruction within the represented technical conditions. A score with fewer than three complete reference genetic groups is reported as diagnostic only. Its companions retain their own decisions. Previous model files carry one conservative shared decision, which remains available when projecting from them. The interval measures variation among these held-out groups conditional on the fitted validation procedure. A different assay or a population with different haplotype relationships needs its own paired validation.

A sample too close to the calibration set, lacking a comparable fingerprint, or below the training range of retained-tag call rate receives `diagnostic_only`. In `projections.tsv`, `called_after_qc` counts measured loci with nonzero weight in that row’s score (earlier output counted the entire marker panel), `tag_called_fraction` records predictor coverage and `max_calibration_identity` gives the highest identity when every calibration accession is comparable. The two candidate scores and their source calls remain available for sensitivity analysis. Strong chip-to-sequencing concordance addresses transport of the *genetic score*. Strength of association with expression must be assessed on independent expression measurements.


