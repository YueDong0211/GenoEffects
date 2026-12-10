# ORYVIA Workstation and GenoEffects feature index

This English index describes the documented user interfaces of ORYVIA Workstation and GenoEffects. Editions differ in which methods and external engines they supply. Use the installed method list and the terms accompanying your copy to identify the features available to you. The software combines project-specific analyses and utilities with implementations of published methods. Attribution in each row names the origin of the analysis. It does not transfer rights in third-party software or datasets. [Operating guide](OPERATING_REPORT.md)

## Commands and workflows

Run `genoeffects --help` for the installed command list and `genoeffects method --list` for named analyses. The commands below use the displayed names, followed by any subcommand listed in the local help.

For the 0.1.0 Linux edition, the [per-method execution table](validation/linux-methods-0.1.0.tsv) lists all 54 callable identifiers and their completed synthetic fits. The broader scientific catalogue includes nine workflow descriptions and eight historical method references in addition to those 54. An example in the core profile can be replayed with the standard Python dependencies. The six entries marked “external R” were fitted in a second installation with their R packages.

| Command | Input | Output or action | Contribution or dependency |
| --- | --- | --- | --- |
| `gwas` | Individual genotypes, an optional variant map and, for association, phenotypes and covariates. | Marker effects and tests, axes and loadings, projected coordinates or signed LD. The stages are `scan`, `pca`, `project` and `ld`. | Project implementation of regression, mixed models, PCA and LD. The PLINK 2 backend requires its executable. |
| `bridge-qc` | Two genotyping platforms measured on shared materials, matched markers and platform annotations. | Concordance and marker masks for comparing platforms. | Project adaptation of paired QC and reference-axis projection. |
| `bridge-review` | Raw and masked projections, reference coordinates and held-out group identifiers. | Paired group errors and a reported projection choice. | Project assessment of fixed reference-axis projections. |
| `effect-transfer` | Source effects and independent calibration measurements, or individual training phenotypes and target genotypes. | A fitted calibration, predictions, forecast scores, or a projected baseline. Actions are `train`, `predict`, `score` and `project-baseline`. | Project implementation of cross-environment calibration and scoring. General predictive-scoring principles are established. |
| `effects` | Aligned genotype and phenotype matrices with optional covariates and relatedness. | Adjusted effects and, for the chosen steps, posterior summaries, diagnostics and result tables. | Project numerical core. Optional joint shrinkage calls R mashr. |
| `summary-effects` | Effect estimates with positive standard errors and, where available, reported probabilities and residual degrees of freedom. | Posterior effects, uncertainty and sign probabilities with source diagnostics. | Project normal-mixture fit grounded in adaptive shrinkage. |
| `quartet` | Four aligned sequences or the accepted quartet alignment format. | Candidate quartet topologies with JC69 likelihoods and fit diagnostics. | Project implementation of the published JC69-based model comparison. |
| `orthogroups` | Representative proteomes or coding sequences, or rooted gene trees and species/leaf mappings. | Orthogroup membership or pair-level tree/topology evidence according to the supplied input. | Sequence graph mode calls OrthoFinder with DIAMOND and MCL. CDS translation needs Biopython. Tree-summary mode takes supplied trees. |
| `leaf-chlorophyll` | Optical measurements with recorded geometry and study identity, plus calibration chlorophyll for training. | A fitted optical model or chlorophyll predictions. Actions are `train` and `predict`. | Project study-balanced optical calibration using published validation principles. |
| `method` | A listed method ID and its matching JSON request. Discovery also supplies a synthetic request or describes the contract. | Method-specific estimates, diagnostics and TSV exports. Discovery, example generation and validation are separate from fitting. | Project dispatcher. Each statistical model and optional dependency has its own row below. |
| `analyze` | An analysis request with referenced input files or a supported synthetic example. | A validation response or a result directory and optional replay archive. | Project workflow orchestrator. |
| `pipeline` | A manifest and referenced task inputs, or settings for a new synthetic demonstration. | Task status, results, resumable execution or a scheduler script. Actions are `demo`, `validate`, `run`, `template` and `summarize`. | Project orchestration. Optional scheduler templates support Slurm and PBS. |
| `example` | A named packaged profile and an empty destination. | Editable synthetic tables and a request. | Project example generator. |
| `catalog` | A new destination for the method catalogue. | Machine-readable inputs and settings. | Project registry export. |
| `doctor` | An installed environment and optional request to verify the payload or test the native R bridge. | Dependency and integrity status for that installation. | Project diagnostic wrapper around the host runtimes. |
| `clean` | The program’s own run-state directory, with optional explicit approval to remove listed cache entries. | A cache inventory or a cleanup acknowledgement. | Project maintenance utility. |
| `self-test` | An installed scientific package and its disposable synthetic example. | A pass/fail report for the packaged pipeline exercise. | Project acceptance utility. |

## Methods by research question

Each row describes an input, an output and a documented route in the evaluated desktop and scientific interfaces. An entry labelled as a linked workflow is available through the named broader workflow. The project-specific construction or adaptation named in the final column describes the software contribution. Literature names credit the underlying work.

### Annotation, reference genomes and reads

| Method | Input → principal output | Documented route | Attribution and requirements |
| --- | --- | --- | --- |
| Reference mapping and shared attribution (`annotation_discrimination`) | Uploaded annotations + saved pattern membership → Reference matches and attribution shared by competing annotations | Biological questions and evidence · No GenoEffects command in this edition | Project adaptation · RAP-DB 2008 update |
| FASTQ short-read alignment (Bowtie 2) (`read_mapping`) | FASTQ + reference FASTA, output SAM and QC summary → Compressed SAM alignments, read-level counts and alignment QC | FASTQ read alignment · No GenoEffects command in this edition | Implementation of a published method · Langmead & Salzberg 2012. Requires Bowtie 2 and its index builder. |
| Reference genome library and assembly audit (NCBI) (`reference_library`) | NCBI datasets package (FASTA, GFF3, assembly report) → Versioned assembly and annotation records with an assembly audit | Reference genomes and gene trees · No GenoEffects command in this edition | Project utility · NCBI GFF3 specification. Requires network for NCBI retrieval or a local reference archive. |
| LD intervals and annotations (`regional_annotation`) | Matched genotype, assembly, GFF3 annotation, lead variant → LD-linked intervals, overlapping genes and annotation tables | Step-by-step GWAS · Loci and candidate genes · `analyze` | Implementation of a published method · Chang et al. 2015 (PLINK 2) |

### Association testing

| Method | Input → principal output | Documented route | Attribution and requirements |
| --- | --- | --- | --- |
| Multi-model, multi-trait batch comparison (`batch_gwas`) | Current workflow dataset, models GLM/MLM → Trait-by-model association tables and a run-status ledger | Stress, population and evolution analyses · `analyze --example batch_gwas` | Project utility · Kang et al. 2010 |
| Carrier interactions and ordered contrasts (`carrier_comparison`) | Two carrier columns + phenotype (aligned) → Carrier and interaction contrasts with covariance sensitivity | Research method library · `method carrier_comparison` | Implementation of a published method · Cordell 2002 |
| Categorical counts and exact tests (`categorical_association`) | 2×2 counts, labels, independent or paired → Contingency tables, effect summaries and exact-test results | Research method library · `method categorical_association` | Implementation of a published method · Fay 2010 |
| FarmCPU multi-locus scan (native rMVP) (`farmcpu`) | Same as the step-by-step workflow, native R with rMVP → rMVP marker effects, selected background markers and association probabilities | Step-by-step GWAS · `analyze` | Implementation of a published method · Liu et al. 2016. Requires native R (rMVP, bigmemory). |
| Generalized kinship and repeat model (`generalized_kinship`) | Binary/ordinal/count outcome, kinship, repeats (aligned) → Posterior fixed and random effects with chain diagnostics | Research method library · `method generalized_kinship` | Implementation of a published method · Hadfield 2010. Requires native R (MCMCglmm, posterior). |
| Locus-wide haplotype test (`hap_omnibus`) | Phenotype + haplotype category columns (aligned) → One locus-level joint test across haplotype categories | Research method library · `method hap_omnibus` | Project adaptation · Kang et al. 2010 |
| Multi-phenotype set association (`multitrait_set`) | Variant set + several phenotypes (aligned) → Multitrait, set-level association tests | Research method library · `method multitrait_set` | Implementation of a published method · Dutta et al. 2019 |
| Ordered phenotype analysis (`ordinal_association`) | Ordered phenotype + genotype/category columns (aligned) → Ordered-category effects, fitted probabilities and model diagnostics | Research method library · `method ordinal_association` | Implementation of a published method · McCullagh 1980 |
| Population structure: Tracy–Widom test and principal components (`structure_tw_pca`) | Genotype matrix (skipped for VCF) → Reference principal components and eigenvalue significance estimates | New analysis · `gwas pca` | Implementation of a published method · Patterson, Price & Reich 2006 |
| Two-table GLM GWAS with automatic structure covariates (`two_table_glm`) | Genotype + phenotype (+ covariates), output association.tsv, Manhattan/QQ, λGC → Marker effects, standard errors, probabilities and usable sample counts | New analysis · `gwas scan` | Implementation of a published method · Price et al. 2006 (PCs as covariates for PC adjustment) |
| Phenotypic variance · vQTL / vGWAS (`variance_association`) | Sample IDs, trait or counts, genotype calls, groups (TSV import) → Dispersion association tests and model-specific sensitivity checks | Research method library · No GenoEffects command in this edition | Project-specific construction · Rönnegård & Valdar 2011 |
| Variant-set association (`variant_set`) | Variant set dosages + phenotype (aligned) → Set-level association tests with the specified variant grouping | Research method library · `method variant_set` | Implementation of a published method · Lee, Wu & Lin 2012 |
| Step-by-step GWAS: GLM and MLM (EMMAX/P3D, VanRaden kinship, LOCO) (`workflow_glm_mlm`) | VCF or matrices + phenotype + covariates, output scans, LD intervals, genes, figures → Adjusted marker effects, standard errors and multiple-testing summaries | Step-by-step GWAS · `analyze` | Implementation of a published method · Kang et al. 2010 |

### Causal inference and Mendelian randomization

| Method | Input → principal output | Documented route | Attribution and requirements |
| --- | --- | --- | --- |
| Bayesian causal forests (`bayesian_causal_forest`) | Binary exposure, continuous outcome, pre-exposure covariates → Posterior treatment effects, potential outcomes and overlap diagnostics | Research method library · `method bayesian_causal_forest` | Implementation of a published method · Hahn, Murray & Carvalho 2020. Requires native R (bcf). |
| Bayesian causal standardization (`bayesian_gformula`) | Binary exposure, continuous outcome, pre-exposure covariates (aligned) → Standardised effects, potential outcomes and balance diagnostics | Research method library · `method bayesian_gformula` | Implementation of a published method · Keil et al. 2018 |
| Bayesian Mendelian randomization · CAUSE (`bayesian_mr_cause`) | Two GWAS/QTL summary tables: beta, SE, alleles, LD-pruned variant sets (JSON) → Sharing and causal model comparison, estimates and diagnostic records | Research method library · `method bayesian_mr_cause` | Implementation of a published method · Morrison et al. 2020. Requires native R (CAUSE). |
| Weak-IV and causal policy sensitivity (`causal_identification`) | Instrument summaries and joint covariance (JSON) → Weak-instrument confidence sets or policy sensitivity for the selected design | Research method library · `method causal_identification` | Implementation of a published method · Anderson & Rubin 1949 |

### Conditional analysis and fine-mapping

| Method | Input → principal output | Documented route | Attribution and requirements |
| --- | --- | --- | --- |
| Sparse Bayesian candidate groups (`bayesian_sparse`) | Aligned carrier/dosage matrix + one trait (individual-level SuSiE) → Credible sets, inclusion summaries and convergence diagnostics | Research method library · `method bayesian_sparse` | Implementation of a published method · Wang et al. 2020. Requires native R (susieR). |
| Conditional and joint association (`conditional_joint`) | Aligned carrier/dosage matrix + one trait → Conditional effect estimates and joint association diagnostics | Research method library · `method conditional_joint` | Project adaptation · Wang et al. 2026 (Manc-COJO) |
| Regional fine-mapping with external LD (`regional_ld_sensitivity`) | Regional z-scores + external LD matrix with alleles (JSON) → Effect or fine-mapping sensitivity across LD representations | Research method library · No GenoEffects command in this edition | Project adaptation · Zou et al. (SuSiE-RSS) |

### Data input, conversion and quality control

| Method | Input → principal output | Documented route | Attribution and requirements |
| --- | --- | --- | --- |
| Marker and sample QC, LD pruning (`association_qc`) | Genotype matrix or VCF, thresholds for MAF, MAC, missingness → Sample and marker exclusions, allele frequencies and an LD-pruned set | Step-by-step GWAS · `analyze` | Implementation of a published method · Marees et al. 2018 |
| Format recognition, coding and sample matching (two-table intake) (`core_intake`) | Genotype: TSV/CSV/XLSX matrix, VCF(.gz), PLINK .bed/.bim/.fam, .ped/.map, .raw, HapMap, phenotype and covariate tables → Aligned identifiers, recognised genotype coding and reported exclusions | New analysis · `gwas scan` | Project utility · Chang et al. 2015 (PLINK 2 formats) |
| Genotype conversion (VCF, PLINK, dosage) to analysis matrices (`genotype_conversion`) | VCF GT/DS, PLINK sets, dosage tables, GFF3 for annotation → Aligned analysis matrices with allele coding and conversion records | Step-by-step GWAS · Format detection and conversion · `analyze` | Project utility · Chang et al. 2015 |
| GWAS summary-statistics import and harmonisation (`gwas_summary_import`) | PLINK 2, GEMMA, rMVP, standard template (beta, SE, P, alleles) → Harmonised marker effects, supplied probabilities and missingness diagnostics | Import GWAS summary statistics · `summary-effects` | Project utility · Chang et al. 2015 |
| Paired genotyping-platform marker QC and projection review (`paired_platform_qc`) | Reference and target platform genotypes on paired materials + variant map → Marker agreement, masking choices and held-out projection comparisons | No library button. See command-line route · `bridge-qc, bridge-review` | Project adaptation · Price et al. 2006 (PCA projection) |
| Observed genotype agreement (`sample_identity`) | Genotype matrix + sample IDs → Pairwise genotype concordance and possible identity conflicts | Step-by-step GWAS · Research method library · `method sample_identity` | Implementation of a published method · Chang et al. 2015 |
| Table inspection and normalisation (`table_intake`) | CSV/TSV/TXT/XLSX/XLS, sample rows, sample columns or long tables, roles phenotype, genotype, haplotype, GWAS, annotation, variant map, covariates, kinship, groups → Normalised rectangular tables, assigned roles and import diagnostics | Format detection and conversion · `analyze` | Project utility. Requires Excel readers for spreadsheets. |
| Trait distributions and extreme values (`trait_profile`) | Phenotype table → Trait distributions, missingness and flagged extremes | New analysis · `gwas scan` | Implementation of a published method · descriptive summary, extreme-value rule: Leys et al. 2013 (MAD), Tukey 1977 fences (book) |

### Effect estimation and posterior summaries

| Method | Input → principal output | Documented route | Attribution and requirements |
| --- | --- | --- | --- |
| Adjusted association effects (`adjusted_association`) | Aligned genotype/haplotype + phenotype matrices, optional covariates, kinship (TSV/CSV/XLSX) → Adjusted marker effects, standard errors, tests and estimability flags | Effect estimation · Run effect estimation · `effects` | Project-specific construction · Kang et al. 2010 |
| Global–local Bayesian shrinkage (`bayesian_horseshoe`) | Aligned marker matrix + one trait → Shrunken coefficients, posterior intervals and chain diagnostics | Research method library · `method bayesian_horseshoe` | Implementation of a published method · Carvalho, Polson & Scott 2010. Requires native R (horseshoe, posterior). |
| Joint Bayesian shrinkage effects (`bayesian_joint`) | Aligned carrier/dosage matrix + one trait, optional covariates, kinship → Joint coefficient estimates, intervals and fitted observations | Research method library · `method bayesian_joint` | Implementation of a published method · Pérez & de los Campos 2014 (BGLR) |
| Finite-df effect posterior from a fixed panel (`finite_df_projection`) | One trait, aligned carriers/dosages, noise panel, external prior → Finite-degrees-of-freedom posterior summaries for marker projections | Research method library · No GenoEffects command in this edition | Project adaptation · Cochran 1934 |
| Joint posterior condition contrasts (`joint_contrasts`) | Native mash result + comparable contrast coefficients → Between-condition posterior effect contrasts and uncertainty | Biological questions and evidence · No GenoEffects command in this edition | Project adaptation · Urbut et al. 2019 |
| List size and posterior risk (`list_risk`) | Saved posterior result → Selected list size and posterior expected error by threshold | Ranking sensitivity and risk · Research method library · `method list_risk` | Project-specific construction · Müller, Parmigiani & Rice 2007 |
| Haplotype effects after holding out an orthogroup (`orthogroup_prior_refit`) | Normalized genotypes, phenotypes, OG annotations → Effect comparisons after an orthogroup is held out of prior fitting | Research method library · No GenoEffects command in this edition | Project adaptation · Urbut et al. 2019. Requires native R (mashr) for the corresponding joint backend. |
| Posterior sampling replay (`posterior_check`) | Saved posterior result → Replay summaries and discrepancies across posterior draws | Ranking sensitivity and risk · Research method library · `method posterior_check` | Project adaptation · Massart 1990 |
| Posterior effects and credible intervals (`posterior_recovery`) | Adjusted effects and SEs from the same run, optional mashr backend → Posterior effect, credible interval and local false sign probability | Run effect estimation · Candidates and effects · `effects` | Project-specific construction · Stephens 2017 |
| Posterior rank resolution (rank intervals from marginal quantiles) (`posterior_resolution`) | Saved posterior result → Rank ranges derived from marginal posterior quantiles | Posterior effect comparison · Run effect estimation · `effects --steps posterior_resolution` | Project-specific construction · Klein, Wright & Wieczorek 2020 |
| Posterior target and lower-tail effects (`posterior_value`) | Saved posterior result (components, pattern rows) → Posterior expected target value and lower-tail effect summaries | Ranking sensitivity and risk · Research method library · `method posterior_value` | Project-specific construction · Rockafellar & Uryasev 2002 |
| Ranking preference sensitivity (`ranking_sensitivity`) | Saved pattern rows → Rank changes under alternative preferences or weights | Ranking sensitivity and risk · Research method library · `method ranking_sensitivity` | Project adaptation · SciPy rankdata |
| Response geometry and subspaces (`response_geometry`) | Saved multi-condition posterior result → Principal angles, fitted subspaces and residual components | Posterior effect comparison · Research method library · `method response_geometry` | Project adaptation · Björck & Golub 1973 (principal angles) |
| Response shape and effective dimension (`response_similarity`) | Saved posterior mean profiles → Response-profile similarity and effective dimensionality | Research method library · `method response_similarity` | Project adaptation · Roy & Vetterli 2007 (effective rank) |
| Posterior sign-state agreement (`sign_state_agreement`) | Saved posterior results from several model settings → Posterior sign-state agreement and disagreement summaries | Posterior effect comparison · Research method library · `method sign_state_agreement` | Project adaptation · Hill 1973 (inverse-Simpson effective number), Levin & Peres 2017, ch. 4 (total variation) |
| Subgroup support and identifiability (`subgroup_support`) | Aligned dataset, saved result, subgroup labels → Counts, support and identifiability flags by subgroup | Biological questions and evidence · No GenoEffects command in this edition | Project adaptation · Kang et al. 2010 |
| Posterior effects from summary statistics (normal-mixture EB) (`summary_posterior`) | Beta + sampling SE table → Posterior summaries from effect estimates and positive standard errors | Import GWAS summary statistics · `summary-effects` | Project-specific construction · Stephens 2017 |

### Figures, custom formulas and workflow orchestration

| Method | Input → principal output | Documented route | Attribution and requirements |
| --- | --- | --- | --- |
| Custom formulas (derived columns and rankings) (`formula_diy`) | Saved result tables + user expression → Derived columns and rankings from the supplied expression | Custom formulas · No GenoEffects command in this edition | Project utility |
| Task manifests, resumable batches and scheduler arrays (`hpc_pipeline`) | scientific_tasks.json manifest → Task status, scheduler script or resumed result collection | Standalone workflow script · `pipeline` | Project utility |
| Publication figures from saved results (`publication_figures`) | Saved results → Rendered figure and the underlying exportable table | Figures and export · No GenoEffects command in this edition | Project utility. Requires figure-rendering dependencies. |
| Standard GWAS figures (Manhattan, QQ, volcano, LD) (`standard_gwas_figures`) | Association results → Manhattan, QQ, volcano or LD figures and their source values | Figures and export · Step-by-step GWAS · `analyze` | Implementation of a published method · Devlin & Roeder 1999 (genomic control). Requires figure-rendering dependencies. |

### Measurement quality and study design

| Method | Input → principal output | Documented route | Attribution and requirements |
| --- | --- | --- | --- |
| Count signal and measured background (`background_likelihood`) | Counts with exposures, background channel → Paired on/off rates and a profile-likelihood comparison | Research method library · No GenoEffects command in this edition | Implementation of a published method · Li & Ma 1983 |
| Minimum-cost measurements for an estimable contrast (`contrast_support_plan`) | Design, target contrast, candidate blocks (JSON) → A costed measurement plan and contrast estimability checks | Research method library · No GenoEffects command in this edition | Project adaptation · Searle 1965 |
| Count distributions and zeros (`count_shape_diagnostics`) | Untruncated counts, unit IDs, train/test roles → Observed and expected count shapes, zeros and dispersion diagnostics | Research method library · No GenoEffects command in this edition | Implementation of a published method · Cameron & Trivedi 1990 |
| Leaf chlorophyll optical calibration (study-balanced) (`leaf_chlorophyll`) | Reflectance G, R, RE, NIR per leaf, calibration table with species and study → Optical calibration model or chlorophyll predictions on its stated scale | Dedicated leaf-physiology page · `leaf-chlorophyll` | Project adaptation · Jiang et al. 2018 (validation protocol) |
| Measurement quality against frozen predictions (`measurement_qc`) | Observed values, frozen predictions, calibration blocks (JSON/TSV) → Agreement, bias or repeatability summaries against a specified reference | Research method library · No GenoEffects command in this edition | Project adaptation · Lei et al. 2018 |
| Measurement and cohort sensitivity (`measurement_sensitivity`) | Sample × trait matrix + measurement SDs → Effect sensitivity to measurement error or cohort perturbation | Stress, population and evolution analyses · Research method library · `method measurement_sensitivity` | Implementation of a published method · Efron 1979 |
| Scale selection and predictive residuals (`normalization_review`) | Scale, predictors, development groups, confirmation set → Scale-specific fits, residuals and prediction errors | Research method library · No GenoEffects command in this edition | Project adaptation · Duan 1983 |
| Observed, missing and censored likelihood (`observation_likelihood`) | Observed vector, mean, covariance, censoring (JSON) → Likelihood components under observed, missing or censored outcomes | Research method library · `method observation_likelihood` | Implementation of a published method · Rubin 1976 |
| Candidate identifiability and measurement design (`pair_identifiability`) | Binary carrier matrix, phenotype mask, candidate pairs → Pairwise separation diagnostics and candidate follow-up measurements | Research method library · `method pair_identifiability` | Project-specific construction · Frisch & Waugh 1933 |
| Reference-channel background correction (`reference_noise_filter`) | Paired target/reference readings from one batch (TSV) → Background-corrected signal and reference-channel checks | Research method library · No GenoEffects command in this edition | Project adaptation · Widrow et al. 1975, Capon 1969 (minimum-variance filter) |
| Integer allocation for stratified sampling (`stratified_sample_allocation`) | Stratum sizes, planning SDs, costs (JSON) → Integer sample allocation across strata for the specified budget | Research method library · No GenoEffects command in this edition | Implementation of a published method · Wright 2017 |
| Paired variance and replication (`variance_repeatability`) | Two readings per material on one scale → Paired variance, agreement or repeatability estimates | Research method library · No GenoEffects command in this edition | Implementation of a published method · Bland & Altman 1996 |

### Multi-omics integration

| Method | Input → principal output | Documented route | Attribution and requirements |
| --- | --- | --- | --- |
| Candidate-gene functional evidence (`functional_evidence`) | Candidate genes, background genes, GMT or gene–term table → Annotation-linked candidates and functional evidence summaries | Research method library · `method functional_evidence` | Implementation of a published method · Gene Ontology enrichment analysis |
| Paired allelic expression (`paired_allelic_balance`) | Allele-specific read counts + confirmed heterozygous genotypes → Within-pair allelic counts, imbalance estimates and tests | Research method library · No GenoEffects command in this edition | Implementation of a published method · van de Geijn et al. 2015 (WASP) |
| Population differences in traits and expression (`population_bias`) | Continuous outcome or expression, group, stratum, observation ID → Within- and between-population components of a measured difference | Research method library · No GenoEffects command in this edition | Project adaptation · Kitagawa 1955 |
| Single-table eQTL and variance scan (`quantitative_table_scan`) | One table: sample ID, measured value (trait or expression), marker calls (TSV) → Single-table mean or dispersion association tests | Research method library · No GenoEffects command in this edition | Project-specific construction · Rönnegård & Valdar 2011 |
| Regional colocalization · H0–H4 (`regional_colocalization`) | Regional SNP table: two traits' beta/SE (or z), N, one assembly (JSON) → Regional posterior hypotheses of shared or separate association | Research method library · `method regional_colocalization` | Implementation of a published method · Giambartolomei et al. 2014 |
| Conditional association network (`regulatory_network`) | Sample × variable matrix (traits or genes) → Posterior partial associations and conditional network summaries | Research method library · `method regulatory_network` | Implementation of a published method · Li, Craig & Bhadra 2019. Requires native R (GHS, posterior). |

### Multiplicity, robustness and inference diagnostics

| Method | Input → principal output | Documented route | Attribution and requirements |
| --- | --- | --- | --- |
| Bayesian bootstrap of adjusted effects (`bayesian_bootstrap`) | Completed effect run → Weighted draws and uncertainty summaries for adjusted effects | Run effect estimation · No GenoEffects command in this edition | Implementation of a published method · Rubin 1981 |
| Independent-cohort effect synthesis (`cohort_meta`) | Independent-cohort effects and SEs, shared estimand (JSON) → Combined effect and uncertainty with cohort heterogeneity | Research method library · `method cohort_meta` | Implementation of a published method · Röver, Knapp & Friede 2015 |
| Likelihood power-scaling sensitivity of the EB fit (`eb_power_sensitivity`) | Completed effect run → Effect and ranking changes under likelihood reweighting | Run effect estimation · `effects` | Implementation of a published method · Kallioinen et al. 2024 |
| Effect size and practical relevance (`effect_relevance`) | Signed effects, SEs, df, practical margin → Comparison of effect size with the declared practical margin | Research method library · No GenoEffects command in this edition | Implementation of a published method · Schuirmann 1987 |
| Adaptive confidence intervals for fixed effects (`external_tail_intervals`) | Estimates, SEs, df, external reference (JSON) → Adaptive frequentist interval endpoints under the selected design | Research method library · No GenoEffects command in this edition | Implementation of a published method · Yu & Hoff 2018 |
| Heteroskedasticity-consistent (HC3) sensitivity (`hc3_sensitivity`) | Completed effect run → Robust standard errors and sensitivity of the association test | Run effect estimation · `effects` | Implementation of a published method · MacKinnon & White 1985 |
| Cross-analysis test family · ACAT (`hypothesis_family`) | Declared test manifest with raw P values (JSON) → Combined or adjusted probabilities and a family definition | Research method library · `method hypothesis_family` | Implementation of a published method · Liu et al. 2019 (ACAT) |
| Residual and orthogonal remainder diagnostics (`inference_diagnostics`) | Observations, design, covariance or cross-fit folds (JSON) → Residual and orthogonality diagnostics for the specified model | Research method library · `method inference_diagnostics` | Project adaptation · Double/debiased machine learning (Chernozhukov et al.) |
| Material influence sensitivity (`material_influence`) | Saved adjusted model with aligned genotype/phenotype → Effect changes after deleting or reweighting individual materials | Candidates and effects · `effects` | Implementation of a published method · Sherman & Morrison 1950 |
| Omitted-variable (confounder) sensitivity threshold (`ovb_threshold`) | Completed effect run + practical threshold → Strength of an omitted association needed to alter the reported result | Run effect estimation · `effects` | Implementation of a published method · Cinelli & Hazlett 2020 |
| Null-model residual diagnostics (`residual_diagnostics`) | Workflow null model → Null residual distribution and fit diagnostics | Step-by-step GWAS · `analyze` | Implementation of a published method · NIST/SEMATECH e-Handbook §4.4 |
| Robust loss and material influence (`robust_loss`) | Material IDs, continuous phenotype, marker columns → Robust fitted effects, loss and influential-material summaries | Research method library · `method robust_loss` | Implementation of a published method · Huber 1973, Holland & Welsch 1977 |
| Sparse-effect interval calibration (`sparse_calibration`) | Aligned dataset + simulation design → Interval calibration diagnostics or complete-group intervals for the chosen design | Research method library · `method sparse_calibration` | Project adaptation · Morris, White & Crowther 2019 |

### Ordered signals, networks and contributions

| Method | Input → principal output | Documented route | Attribution and requirements |
| --- | --- | --- | --- |
| Attachment preferences in an ordered network (`attachment_comparison`) | Ordered edge-addition events (JSON) → Fitted attachment rules and their comparison on the ordered network | Research method library · No GenoEffects command in this edition | Implementation of a published method · Barabási & Albert 1999 |
| Connectivity under edge thinning (`bond_percolation`) | Nodes, edges, occupancies (JSON) → Connectivity as a function of edge retention | Research method library · No GenoEffects command in this edition | Implementation of a published method · Newman & Ziff 2001 |
| Conserved two-state counts (closed two-state process) (`conserved_counts`) | Counts of two states over time with fixed total (JSON) → Two-state count trajectories or transition summaries | Stress, population and evolution analyses · No GenoEffects command in this edition | Project adaptation · Gillespie 1977 |
| Held-out graph diffusion validation (`diffusion_validation`) | Node IDs, adjacency, signals, held-out nodes (JSON) → Held-out scores for the chosen graph smoothing rule | Research method library · `method diffusion_validation` | Implementation of a published method · Kondor & Lafferty 2002 |
| Fixed-graph filtering and noise-risk correction (`fixed_graph_risk`) | Profiles, external graph, sampling covariance (JSON) → Filtered signal and noise-corrected risk for the specified graph | Research method library · `method fixed_graph_risk` | Project adaptation · Stein 1981 |
| Weak-response template projection (`matched_filter`) | Candidate × condition profiles, template, noise covariance (JSON) → Template projection and a noise-calibrated detection statistic | Research method library · `method matched_filter` | Project adaptation · Kammoun et al. 2018 |
| Locus contributions and cancellation (`mobius_contributions`) | Scores for every locus subset (JSON) → Subset contributions and cancellation in the supplied set function | Research method library · No GenoEffects command in this edition | Implementation of a published method · Grabisch, Marichal & Roubens 2000 |
| Ordered effects: filtering and smoothing (`ordered_effect_filter`) | Effects and SEs along an ordered axis or a fixed tree (JSON) → Filtered and smoothed states for the ordered signal | Research method library · No GenoEffects command in this edition | Implementation of a published method · Kalman 1960 |
| Phase alignment in periodic observations (`phase_order`) | Phases per node and time (JSON) → Phase alignment and order statistics for periodic observations | Research method library · No GenoEffects command in this edition | Implementation of a published method · Kuramoto 1975 |
| Multiscale regional effect contrasts (`regional_signal_contrasts`) | Ordered effect sequence + windows (JSON) → Scale-specific contrasts of regional effect signals | Research method library · No GenoEffects command in this edition | Project adaptation · Shim & Stephens 2015 |
| Sparse linear reconstruction (`sparse_operator_recovery`) | Measurement operator, responses, holdout rows (JSON) → Reconstructed sparse coefficients, fitted signal and residual error | Research method library · No GenoEffects command in this edition | Implementation of a published method · Candès, Romberg & Tao 2006 |

### Phenotype structure, environment and G×E

| Method | Input → principal output | Documented route | Attribution and requirements |
| --- | --- | --- | --- |
| Environment main effects and interaction (`environment_structure`) | Genotype × environment matrix + environment metadata (TSV/JSON) → Environment and interaction summaries, stability measures and fitted responses | Genotype × environment interaction · Research method library · `method environment_structure` | Implementation of a published method · Finlay & Wilkinson 1963 (slope b_i), Wricke 1962 (ecovalence W_i), Eberhart & Russell 1966 (deviation), Gauch 1988 (AMMI), Yan et al. 2000 (GGE) |
| Joint G×E mixed model (`gxe_mixed`) | Replicate-level measurements, material, environment, block (aligned) → Environment-specific effects and genotype-by-environment contrasts | Research method library · `method gxe_mixed` | Implementation of a published method · Halekoh & Højsgaard 2014 |
| Phenotype graphs and graph Fourier analysis (`phenotype_graph`) | Sample × trait matrix (TSV) → Trait graph, graph spectrum and filtered or projected responses | Phenotype graph signal analysis · Research method library · `method phenotype_graph` | Implementation of a published method · Shuman et al. 2013 |
| Phenotype signal decomposition (`spectral_signal`) | Sample × condition numeric matrix → Signal components, reconstructed variation and spectrum | Research method library · `method spectral_signal` | Implementation of a published method · Owen & Perry 2009 |
| Paired response and reaction norms (`stress_response`) | Paired control/stress trait columns (TSV) → Paired response contrasts, reaction norms or stress indices | Stress, population and evolution analyses · Research method library · `method stress_response` | Implementation of a published method · Fischer & Maurer 1978 (SSI), Rosielle & Hamblin 1981 (TOL, MP), Fernandez 1992 (STI, GMP) |
| Subgroup double centring and shrinkage paths (`subgroup_signal`) | Aligned phenotype matrix + subgroup labels → Centred subgroup effects and shrinkage summaries | Candidates and effects · No GenoEffects command in this edition | Project adaptation · Cai, Candès & Shen 2010 |
| Multi-trait projection fidelity (`trait_projection_review`) | Several traits with units, training/holdout materials → Agreement and residual variation for frozen trait projections | Research method library · No GenoEffects command in this edition | Project adaptation · Schölkopf, Smola & Müller 1998 |

### Population genetics, evolution and comparative genomics

| Method | Input → principal output | Documented route | Attribution and requirements |
| --- | --- | --- | --- |
| Ancestral frequencies and drift variance (`ancestral_variance`) | Leaf sample size, parental frequencies, drift time → Leaf-count probabilities, moments and lineage summaries | Research method library · No GenoEffects command in this edition | Implementation of a published method · Kingman 1982 |
| Tree-conditioned Bayesian trait evolution (`bayesian_phylogeny`) | Rooted Newick tree + tip trait values (JSON) → Tree-conditioned trait parameters and tip summaries | Research method library · `method bayesian_phylogeny` | Implementation of a published method · Felsenstein 1985 |
| Bayesian temporal selection inference (`bayesian_selection`) | Allele counts over generations, sample sizes, Ne (JSON) → Temporal selection estimates, fitted counts and prior sensitivity | Research method library · `method bayesian_selection` | Implementation of a published method · Bollback et al. 2008 |
| Coalescent Laplace and neutral-block candidates (`coalescent_laplace`) | Neutral blocks with site patterns (JSON) → Composite scores, fitted parameters and block diagnostics | Research method library · `method coalescent_laplace` | Project-specific construction · Bisschop 2022 |
| Drift and selection scenarios (`domestication_simulation`) | Scenario: p0, N, generations, s, h, seed → Simulated frequency trajectories and comparisons across scenarios | Stress, population and evolution analyses · Research method library · `method domestication_simulation` | Implementation of a published method · Ewens 2004 (population-genetics text), Poisson random field tutorial (2008) (secondary) |
| Orthogroups and reciprocal best hits between assemblies (`genome_comparison`) | Proteomes or CDS FASTA per species, assemblies + annotation → Orthogroup membership, reciprocal-hit summaries or tree-pair evidence | Reference genomes and gene trees · `orthogroups` | Implementation of a published method · OrthoFinder (Emms & Kelly 2019). Requires OrthoFinder/DIAMOND/MCL for sequence search. Biopython for CDS. |
| Population summaries and distance trees (`population_structure`) | Dosage matrix + optional groups (TSV) → Population summaries, genetic distances and distance-based trees | Stress, population and evolution analyses · Research method library · `method population_structure` | Implementation of a published method · Bhatia et al. 2013 (Hudson FST) |
| Quartet topology comparison under JC69 (`quartet_topology`) | Four aligned DNA sequences, species tree, leaf map → Relative support and model fit for candidate quartet topologies | Reference genomes and gene trees · `quartet` | Implementation of a published method · Jukes & Cantor 1969 (JC69), Strimmer & von Haeseler 1997 (likelihood mapping) |
| Retention in paired syntenic regions (`synteny_retention`) | Paired syntenic blocks with callability (JSON) → Retention of matched features within paired syntenic regions | Research method library · No GenoEffects command in this edition | Project adaptation · Wang et al. 2012 (MCScanX) |

### Prediction, transfer and validation

| Method | Input → principal output | Documented route | Attribution and requirements |
| --- | --- | --- | --- |
| ORYVIA independent calibration and new-material prediction (`calibrated_prediction`) | Dosages/carriers + phenotype, disjoint train/calibration/test roles → New-material predictions, calibration residuals and prediction intervals | Research method library · `method calibrated_prediction` | Project-specific construction · Lei et al. 2018 |
| Cohort distribution shift (`distribution_shift`) | Material IDs, features, two groups → Two-cohort distribution discrepancy and diagnostic summaries | Research method library · `method distribution_shift` | Implementation of a published method · Gretton et al. 2012 |
| Cross-environment effect transfer (train, predict, score, project baseline) (`effect_transfer`) | Source and calibration effect tables, design JSON, targets, replicates, roster + dosages for projection → Frozen calibration, replication predictions, scores or projected baseline | Dedicated effect-transfer page · `effect-transfer` | Project-specific construction · Gneiting & Raftery 2007 |
| Decision tree with group holdout (`grouped_decision_tree`) | Features, outcome, group IDs (JSON) → Fitted tree, group-holdout predictions and prediction errors | Research method library · No GenoEffects command in this edition | Implementation of a published method · Breiman et al. (CART) |
| ORYVIA independent-split effect confirmation (`honest_association`) | Dosage/carrier panel + phenotype, independent split → Held-out confirmation estimates and prespecified family tests | Research method library · `method honest_association` | Project-specific construction · Wasserman & Roeder 2009 |
| Multiobjective loss and Laplace evaluation (`multiobjective_loss`) | Observed values, candidate predictions, groups (JSON) → Loss by objective, trade-offs and model-specific sensitivity summaries | Research method library · `method multiobjective_loss` | Project adaptation · Tilted losses, JMLR 24 (2023) |
| ORYVIA group-robust nested stacking (`nested_stacking`) | Dosages + one outcome + prespecified panel + groups (aligned) → Group-held-out predictions, stacking weights and prediction loss | Research method library · `method nested_stacking` | Project-specific construction · van der Laan et al. 2007 |
| Material and group validation (`phenotype_validation`) | Phenotype + genotype columns + groups (aligned) → Held-out predictions and errors by material or group | Research method library · `method phenotype_validation` | Implementation of a published method · Roberts et al. 2017 |
| Full-pipeline holdout validation (`pipeline_validation`) | Genotype + phenotype + groups (aligned) → Out-of-sample performance after refitting the specified pipeline | Research method library · `method pipeline_validation` | Project adaptation · Varma & Simon 2006 |
| Grouped review of iterative improvements (`recursive_model_review`) | Group and observation IDs, candidate losses, frozen confirmation list (TSV/JSON) → Grouped comparisons of successive model versions | Research method library · No GenoEffects command in this edition | Project-specific construction · Dwork et al. 2015 |
| Forecast variability in new material (`variance_forecast_review`) | Frozen mean model, calibration and target material → Observed versus predicted variability in new materials | Research method library · No GenoEffects command in this edition | Project adaptation · Gneiting 2011 |

## Optional engines and data services

| Feature | Provider or dependency | Role |
| --- | --- | --- |
| Core numerical runtime | Python, NumPy, SciPy and threadpoolctl | Calculation, numerical linear algebra and thread control. |
| Spreadsheet readers | openpyxl and xlrd | Read modern or legacy Excel tables. Delimited input uses the standard path. |
| Comparative readers | Biopython | Read or translate biological sequence formats, including CDS for the orthogroup route. |
| Rendering | Matplotlib and Pillow | Create figures or raster image exports. |
| PDF audit | PyMuPDF | Read rendered PDF text or geometry for export checking. |
| Joint shrinkage | R and mashr, with pandas on the Python bridge | Fit joint multivariate effects and covariance mixtures. The optional GenoEffects `native` Python extra installs pandas. |
| Single-trait R shrinkage | R and ashr | Optional upstream shrinkage engine and an external numerical comparator. |
| FarmCPU | R, rMVP and bigmemory | Native multi-locus association and genotype storage. |
| SuSiE | R and susieR | Sparse model fitting, inclusion probabilities and credible sets. |
| Bayesian causal forest | R and bcf | BART-based causal forest and potential outcomes. |
| Generalized kinship | R, MCMCglmm and posterior | Generalized mixed models with kinship and chain diagnostics. |
| Horseshoe | R, horseshoe and posterior | Continuous shrinkage regression and chain diagnostics. |
| Graphical horseshoe | R, GHS and posterior | Regularised partial-association networks and diagnostics. |
| CAUSE | R, cause and its dependency set | Compare causal and shared effects from paired summary studies. |
| Native R build support | R toolchain, R headers and jsonlite | Build/verify the selected R source closure and pass structured inputs. |
| Genotype utilities | PLINK 2 | Read or convert supported genotypes and run specifically selected external operations. |
| Read alignment | Bowtie 2 and its index builder | Index a reference and align FASTQ reads to SAM. |
| Orthogroup inference | OrthoFinder, DIAMOND and MCL | Search representative sequences and cluster the resulting graph. |
| Genome resources | NCBI Datasets assembly and annotation services | Fetch versioned records or import a previously obtained assembly package. |
| Desktop runtime | Microsoft Edge WebView2 | Display the Windows interface and provide the browser-to-launcher bridge. |
| Optional research assistant | Locally configured model service or configured provider | Generate conversational assistance or proposed analysis settings. |
| Scheduler integration | Slurm or PBS | Run generated array scripts on a suitably configured cluster. |

The software rights notice identifies the project’s original contributions. Native R packages, external executables, reference services and imported data retain their own attribution and terms. Scientific estimates also depend on the input coding, model and assumptions declared in each analysis.

