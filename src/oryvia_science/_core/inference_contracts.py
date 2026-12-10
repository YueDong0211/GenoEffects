"""Executable inference definitions for every callable method-library adapter.

Contract completeness is an interface/documentation audit, never a certificate
of statistical calibration, causal identification or scientific importance.
No contract fits a model, probes a native runtime or modifies an input payload.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
SCHEMA = 'oryvia.inference_contract.v1'
CONTRACTS = {}


def _add(method, estimand, unit, law, parameters, intervals, multiplicity,
         correction, can_verify, not_established, source, docs, tests, references):
    if method in CONTRACTS:
        raise ValueError('Duplicate inference contract: ' + method)
    CONTRACTS[method] = {'schema': SCHEMA, 'method_id': method,
        'estimand': estimand, 'analysis_unit': unit, 'likelihood_or_loss': law,
        'conditioning_and_parameter_roles': parameters, 'interval_type': intervals,
        'multiplicity': multiplicity, 'correction_applicability': correction,
        'validation_can_establish': can_verify,
        'validation_not_established': not_established,
        'source_anchors': source.split(';'), 'documentation': docs.split(';'),
        'validation_sources': tests.split(';'), 'reference_urls': references.split(';'),
        'audit_scope': 'Source-definition and interface coverage. Listed validation sources are evidence pointers, not a claim that every native or empirical check was executed for this result.'}


_add('bayesian_gformula',
 'ATE or ATT standardized over admitted subjects or exposed subjects for a declared binary intervention and continuous outcome.',
 'Independent subject; original subject IDs define exclusions and the empirical standardization population.',
 'Gaussian outcome regression with optional exposure-covariate interactions; reference prior p(beta,sigma^2) proportional to 1/sigma^2; analytic Student contrasts.',
 'Adjustment set and intervention are design declarations. Target covariate distribution is fixed to the admitted sample. Reference prior requires full rank, positive SSE and residual degrees of freedom; no kinship inherited.',
 'Pointwise equal-tail posterior intervals for conditional means and contrasts; exclude future residual prediction noise.',
 'No familywise or FDR correction across CATEs, exposures or repeated analysis choices.',
 'Causal interpretation requires consistency, positivity, adequate pre-exposure adjustment and independent errors. Regression adjustment alone does not establish identification.',
 'Dense regression/contrast and scale checks can establish analytic calculation under the declared model.',
 'Unmeasured confounding, causal identification in carrier data, transport to external populations and selected-exposure inference.',
 'causal_inference.py:analyze_causal', 'docs/causal_analysis.md', 'causal_inference_tests.py',
 'https://doi.org/10.1177/0962280217694665;https://miguelhernan.org/whatifbook')

_add('bayesian_mr_cause',
 'Genome-wide exposure-outcome causal parameter versus correlated-pleiotropy sharing model in native CAUSE.',
 'Harmonized SNP effect/SE pairs and explicitly declared parameter/fit variant sets; cohort/sample overlap is provenance, not independent SNP replication.',
 'Native CAUSE summary-effect mixture model allowing correlated and uncorrelated pleiotropy; native model-comparison output retained.',
 'Alleles, assembly, populations, LD sets, overlap and effect units must be supplied. q prior settings and numerical/runtime settings are distinct from exposure definitions.',
 'Native model-conditional credible summaries for causal/shared parameters; native predictive model-comparison uncertainty has a separate target.',
 'No correction for searching many exposures, outcomes or cis regions; native comparison is not a generic GWAS P value.',
 'Allele harmonization and LD/reference requirements apply before fitting. This adapter does not repair upstream stratification or justify genome-wide CAUSE on an arbitrary tiny region.',
 'Adapter tests can verify alignment, strict input scope, native invocation and preserved comparison outputs.',
 'Instrument validity, complete pleiotropy-model adequacy, causal identification and study-specific coverage.',
 'cause_mr.py:run_mr', 'docs/causal_analysis.md', 'cause_mr_tests.py',
 'https://doi.org/10.1038/s41588-020-0631-4;https://jean997.github.io/cause/')

_add('pair_identifiability',
 'OLS design rank and conditional carrier information for two binary columns after covariate projection, plus change from one existing unmeasured material.',
 'Original material with observed phenotype and complete paired carriers/covariates; candidate measurements add actual design rows only.',
 'Deterministic residual geometry R=(I-CC+)X and Gram/information norms; no outcome likelihood or effect fit.',
 'Pair IDs, covariates, observed/missing phenotype status and numerical rank tolerance determine the design. max_pairs/work limits are computational.',
 'No confidence or credible intervals and no power estimate.',
 'No hypothesis tests or multiplicity adjustment.',
 'Covariate residualization checks conditional estimability, not confounding control or kinship-adjusted information. Separate candidate row gains are not additive.',
 'Dense projection, row-order, rank and single-row update checks establish the declared OLS geometry.',
 'Effect magnitudes, measurement power, joint optimal measurement sets or separation of aliases without informative observations.',
 'pair_identifiability.py:analyze_pair_identifiability', 'docs/method_extensions.md', 'pair_identifiability_tests.py',
 'https://arxiv.org/abs/2009.06621;https://numpy.org/doc/stable/reference/generated/numpy.linalg.matrix_rank.html')

_add('posterior_value',
 'Saved-model lower-tail quantile/mean, expected excess and shortfall relative to a declared favorable-effect threshold.',
 'Candidate-trait-model saved marginal Gaussian mixture including exact point masses.',
 'Exact mixture CDF, generalized quantile and truncated-normal moments; no new likelihood, prior estimation or fitting.',
 'Saved mixture and favorable orientation remain fixed; tail probability is reporting preference and delta is an effect-unit threshold.',
 'Lower-tail quantile and average of the lowest declared probability mass; not a newly calibrated confidence interval.',
 'No frequentist multiple-testing correction or joint candidate probability.',
 'Point masses must retain boundary probability; SIMPLE/EM are summarized separately rather than independent replication.',
 'Mixture identities and analytic/reference integrals verify saved-distribution summaries.',
 'Prior-learning uncertainty, repeated-sampling coverage, post-selection calibration or biological utility of the chosen threshold.',
 'exploration_posterior.py:posterior_value', 'docs/METHODS.md', 'test_exploration_posterior.py',
 'https://doi.org/10.1093/biostatistics/kxw041')

_add('list_risk',
 'Posterior expected error/failure counts and mean risks for tied prefixes ordered by effect or target risk.',
 'Unique Pattern within one trait; each fitted posterior setting remains a dependent analysis of the same data.',
 'Linearity of posterior expectation applied to saved marginal failure probabilities; no independent-candidate likelihood.',
 'Input mixtures and primary means fixed. Per-candidate maxima across settings form sensitivity envelopes; ties enter as whole groups.',
 'No new intervals; expected counts and mean-risk envelopes are reported.',
 'Bayesian posterior expected proportions, not BH q values or a frequentist FDR guarantee.',
 'No independence is needed to sum marginal expected indicators. Envelopes do not define a third posterior or independent-model vote.',
 'Hand-counted prefix expectations, ties and mixture CDF checks establish these arithmetic summaries.',
 'Empirical discovery FDR, selection-aware error control, causal correctness or independence of posterior settings.',
 'exploration_posterior.py:list_risk', 'docs/METHODS.md', 'test_exploration_posterior.py',
 'https://doi.org/10.1093/oso/9780199214655.003.0014')

_add('posterior_check',
 'Numerical agreement of independent draws from each existing fitted posterior with its exact mixture distribution.',
 'Synthetic posterior draw; neither a new material nor a posterior predictive outcome.',
 'Component selection then Gaussian/atom draw from the saved mixture; two-sided empirical-CDF discrepancy and per-distribution DKW bound.',
 'draws/seed control Monte Carlo precision; eta is the per-posterior numerical bound level; top_n selects inspected distributions.',
 'Monte Carlo SE and DKW CDF discrepancy bound, not coefficient or observation-coverage intervals.',
 'DKW eta is per inspected posterior, with no simultaneous allocation across all inspected distributions.',
 'DKW requires independent simulation draws and exact saved CDF semantics. It tests distribution reconstruction, not the fitted biological model.',
 'Atom-aware empirical CDF, mean and threshold-probability simulation checks verify sampler/CDF consistency.',
 'Data-model fit, SBC, prior calibration, biological coverage, MCMC mixing or causal identification.',
 'exploration_posterior.py:posterior_check', 'docs/METHODS.md', 'test_exploration_posterior.py',
 'https://doi.org/10.1214/aop/1176990746;https://arxiv.org/abs/2403.16651')

_add('response_geometry',
 'RMS, directional coherence/cancellation, effective contributing conditions, identity-metric second moments and agreement between saved response subspaces.',
 'Complete candidate profile across commensurate traits within one source/model/estimand scope.',
 'Deterministic moments and SVD/principal-angle geometry of saved means; diagonal variance sum is sufficient only for identity-metric second moment.',
 'Comparable units/estimand confirmation and centering are explicit. All supported ranks retained rather than outcome-selected optimal factors.',
 'No new credible region or posterior joint-response probability; uncertainty fraction is descriptive.',
 'No multiple-testing procedure; rank paths are descriptive.',
 'Identity second moments need marginal variances; projected/general-metric uncertainty requires joint covariance and is not supplied by this calculation.',
 'Independent subspace/moment, unit and ID checks verify geometric quantities.',
 'Factor-model fit, projected joint uncertainty, biological pathway count or rank-selected prediction validity.',
 'crossdisciplinary_lab.py:geometry', 'docs/METHODS.md', 'crossdisciplinary_lab_tests.py',
 'https://doi.org/10.1090/S0025-5718-1973-0348991-3;https://doi.org/10.2307/1934352')

_add('sign_state_agreement',
 'Overlap of negative/zero/positive marginal posterior masses across saved settings and separately shared favorable mass.',
 'Matched candidate-trait-estimand/scale across two or more saved settings.',
 'Total variation of three-state distributions; agreement is sum of statewise minima, not a product likelihood.',
 'Sign orientation and exact zero atoms follow the saved distributions; settings are fixed sensitivity analyses on shared data.',
 'No intervals or posterior probability that the settings are independent or jointly correct.',
 'No hypothesis testing or multiple-testing correction.',
 'Total agreement can reflect shared null or adverse evidence; favorable agreement is retained separately. No independent replication correction is applied.',
 'Exact-state/atom, scale and paired-ID checks verify overlap arithmetic.',
 'Biological correctness, external replication, joint candidate state or evidence accumulation across settings.',
 'crossdisciplinary_lab.py:agreement', 'docs/METHODS.md', 'crossdisciplinary_lab_tests.py',
 'https://doi.org/10.1038/s41588-018-0268-8')

_add('response_similarity',
 'Signed cosine/shape distance, raw RMS differences and entropy/energy/stable spectral dimensions of saved posterior mean profiles.',
 'Complete candidate-condition profile within one model and common effect scale/estimand.',
 'Deterministic vector norms and SVD; entropy rank uses singular values, participation uses squared singular values.',
 'none/profile centering changes the descriptive target. max_pairs is output budget; zero direction is undefined rather than perfectly similar.',
 'No uncertainty intervals or pair-difference probabilities.',
 'No hypothesis-test family or multiplicity correction.',
 'Scale compatibility is required before geometry. Centering and signed direction must not be silently replaced by absolute similarity.',
 'Norm, zero-profile, SVD and row/column identity references verify deterministic summaries.',
 'Denoised truth, latent biological factor count, posterior pairwise contrasts or independent validation.',
 'historical_methods.py:response_similarity', 'docs/METHODS.md', 'historical_methods_tests.py',
 'https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.cosine.html')

_add('ranking_sensitivity',
 'Rank/tied Top-k membership changes over a finite simplex grid of preference weights on favorable empirical percentiles.',
 'Candidate within one trait and stability-availability stratum.',
 'Deterministic weighted percentile score and finite-grid enumeration; no fitted statistical likelihood or optimized truth weights.',
 'Weights are declared sensitivity preferences; grid_steps controls enumeration, top_k capacity, metric signs direction. Missing stability is a separate stratum.',
 'Finite-grid rank ranges, not confidence/credible bounds over all continuous weights.',
 'Top-k frequency is average fractional tie membership over the enumerated grid, not selection probability or FDR.',
 'Average ranks and fractional boundary ties preserve Top-k capacity. Correlated criteria may repeat information rather than add independent evidence.',
 'Direct grid/tie/count checks establish the enumerated sensitivity calculation.',
 'Optimal utility, posterior membership, continuous-simplex extrema or calibrated biological ranking.',
 'exploration.py:ranking_sensitivity', 'docs/METHODS.md', 'exploration_tests.py',
 'https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.rankdata.html')

_add('phenotype_graph',
 'Trait-graph Fourier components and retained/removed signal from heat or Tikhonov filtering of the supplied measurement matrix.',
 'Original material row across declared trait coordinates; graph nodes are traits, not independent biological replicates.',
 'Signed Laplacian with absolute degrees and spectral normalization; heat exp(-tau L) or Tikhonov inverse; optional fixed-graph GCV.',
 'Standardization/commensurate scale and graph construction alter the target. tau fixed/manual or selected on a path with the estimated graph held fixed.',
 'No coefficient/prediction confidence intervals; residual is a graph-dependent removed component.',
 'No inferential P values or multiplicity correction.',
 'GCV conditions on the fitted graph and does not independently validate graph learning or declare the removed component measurement noise.',
 'Spectral/energy/reconstruction and graph-invariance references establish the filter calculation.',
 'Noise identification, causal network direction, independent prediction or uncertainty from graph estimation.',
 'phenotype_graph.py:analyze', 'README_PHENOTYPE_GRAPH.md', 'phenotype_graph_tests.py',
 'https://doi.org/10.1109/MSP.2012.2235192;https://doi.org/10.1080/00401706.1979.10489751')

_add('environment_structure',
 'Equal-cell additive material/environment means, interaction SVD, response slope, ecovalence and deviation RMSE on measured environments.',
 'Unique material by declared environment cell for one comparable phenotype/unit/scale; complete selected rows.',
 'Descriptive double centering and SVD; OLS slope against the observed mean environmental index.',
 'Environment selection fixes the target matrix; display_dimensions is descriptive reconstruction complexity. No genotype or replicate-error model is inferred.',
 'Optional slope SE is conditional on the observed environmental index, not an unconditional sampling interval for a learned environment index.',
 'No F tests, significant-axis tests or multiple-testing correction.',
 'Complete-case exclusions and equal cell weighting define the scope. Single unreplicated cells do not identify replicate-error variance.',
 'Additive/interaction reconstruction, ecovalence and slope formulas can be checked independently.',
 'Genetic effects, GxE marker tests, predictive rank selection or environmental extrapolation.',
 'environment_structure.py:analyze_environment_structure', 'README_ENVIRONMENT_STRUCTURE.md', 'environment_structure_tests.py',
 'https://doi.org/10.1071/AR9630742;https://doi.org/10.1007/BF00288824')

_add('stress_response',
 'Paired measured stress-control change, separately defined yield indices and optional within-material observed-gradient regression.',
 'Independent original material retaining its paired measurements; environments are coordinates for a material slope.',
 'Arithmetic paired change and declared ratio-scale yield formulas; material-paired bootstrap; optional OLS against supplied gradient.',
 'Control/stress identity, favorable direction, ratio/yield confirmation and unit are design choices. Bootstrap count affects precision, not material count.',
 'Percentile interval for cohort mean paired change; optional pointwise conditional OLS mean versus future-observation intervals distinguished.',
 'No family adjustment across stress indices, materials or gradients.',
 'Yield/ratio indices require meaningful nonnegative ratio scale and valid denominators. Paired bootstrap resamples the material, not cells independently.',
 'Paired-index, bootstrap membership and independent conditional OLS checks establish formula behavior.',
 'Randomized stress causality, kinship-aware coverage, extrapolation beyond measured intensity or independent pathway effects.',
 'stress_response.py:analyze_stress', 'README_STRESS_RESPONSE.md', 'stress_response_tests.py',
 'https://doi.org/10.1071/AR9780897;https://doi.org/10.1214/aos/1176344552')

_add('measurement_sensitivity',
 'Changes in PCA subspaces or material paired-contrast rankings under declared additive measurement-error scenarios.',
 'Original material row; simulated perturbation repetitions are numerical scenarios, not new biological observations.',
 'X*=X+lambda*sigma*Z with supplied original-unit Gaussian measurement SD; optional row bootstrap, principal angles/Procrustes or rank/tie summaries.',
 'Measurement SD and noise-scale path are externally supplied sensitivity assumptions; standardization and PCA dimension fix comparison geometry.',
 'Scenario quantiles or bootstrap sensitivity ranges; no generic measurement-error-corrected coefficient interval.',
 'No discovery tests or multiplicity guarantee; fractional ties retain rank capacity.',
 'Supplied error law must match the intended measurement sensitivity. Perturbed matrices do not replace original observations or add GWAS sample size.',
 'Known perturbation seeds, subspace invariance and tie-weighted rank checks verify scenario propagation.',
 'True error distribution, latent phenotype recovery, automatic denoising benefit or biological replication.',
 'stress_response.py:analyze_perturbation', 'README_STRESS_RESPONSE.md', 'stress_response_tests.py',
 'https://www.bipm.org/documents/20126/2071204/JCGM_101_2008_E.pdf;https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.orthogonal_procrustes.html')

_add('population_structure',
 'ALT-frequency/heterozygosity summaries, between-group Hudson Fst ratio of sums, dosage/IBS distances and optional unrooted neighbor-joining representation.',
 'Diploid original material and supplied marker panel; pair distances use jointly observed markers; group allele-copy counts feed Hudson summaries.',
 'Descriptive allele-count estimators and genetic distances; NJ minimizes its deterministic agglomerative distance criterion, no generative phylogenetic likelihood.',
 'Diploid dosage confirmation required; IBS additionally requires hardcalls. min_pair_n/group_n and NJ budgets are eligibility/computation guards.',
 'No confidence intervals, divergence dates or selection probabilities.',
 'No genome-wide selection test or multiple-testing correction.',
 'Hudson allele-copy sampling correction is local to the estimator; negative estimates retained. Inbreeding, relatedness and ascertainment are not corrected by NJ.',
 'Allele-count, ratio-of-sums, distance and synthetic NJ references verify declared descriptive estimators.',
 'Population-history identification, species tree, selection evidence or treatment of all related genotypes as independent draws.',
 'population_evolution.py:analyze_population', 'README_POPULATION_EVOLUTION.md', 'population_evolution_tests.py',
 'https://scikit-allel.readthedocs.io/en/stable/stats/fst.html')

_add('domestication_simulation',
 'Allele-frequency trajectories and absorption summaries under declared diploid Wright-Fisher selection, drift and optional bottleneck.',
 'Independent simulated population trajectory; N is effective diploid individuals, 2N allele copies per generation.',
 'Deterministic selected gamete-frequency update followed by Binomial(2N,p_selected)/(2N) genetic drift.',
 'p0/N/s/h/generations/bottleneck are scenario assumptions; seed/replicates and retained trajectories control numerical evaluation.',
 'Across-simulation trajectory quantiles, not confidence or posterior intervals for observed history.',
 'No statistical test family or correction.',
 'No inference of N or selection from present-day ranks; finite-state drift and bottleneck reflect only the supplied scenario.',
 'Boundary, neutral drift and reproducible trajectory checks verify the simulator law.',
 'Actual domestication history, causal gene attribution, migration/selfing model adequacy or estimation from temporal data.',
 'population_evolution.py:simulate_domestication', 'README_POPULATION_EVOLUTION.md', 'population_evolution_tests.py',
 'https://doi.org/10.1093/genetics/16.2.97')

_add('sample_identity',
 'Per-pair agreement, jointly observed dosage distances and missingness support on the supplied panel.',
 'Original pair of material IDs and jointly called variants; exact ID equality is not inferred biological duplication.',
 'Deterministic call comparison, tolerance-based dosage agreement and normalized absolute difference; no identity likelihood.',
 'Dosage tolerance is a declared technical convention; max_pairs/comparisons are resource limits. One-sided and joint missingness remain separate.',
 'No identity-probability or confidence intervals.',
 'No testing or multiplicity correction.',
 'No-overlap agreement/distance is undefined, not zero. Continuous dosages and allele orientation must already be comparable.',
 'Direct count/missingness/distance and output-stream checks verify pair calculations.',
 'Biological sample equivalence, pedigree, contamination probability or cross-reference allele harmonization.',
 'sample_identity.py:analyze_sample_identity', 'README_SAMPLE_IDENTITY.md', 'sample_identity_tests.py',
 'https://www.cog-genomics.org/plink/2.0/distance')

_add('categorical_association',
 'Independent 2x2 association and conditional odds ratio, or paired binary discordance difference/odds under an explicit sampling design.',
 'Independent binomial group counts for Fisher/Barnard/Boschloo; matched discordant pairs for exact McNemar.',
 'Fixed-margin hypergeometric Fisher; nuisance-maximized binomial Barnard/Boschloo; Binomial(b+c,.5) McNemar.',
 'Table orientation and sampling design are fixed; optimization_points controls unconditional numerical maximization. No continuous phenotype is dichotomized here.',
 'Central conditional exact OR interval or transformed Clopper-Pearson discordance interval; not inversion of the two-sided probability-order Fisher test.',
 'Alternative tests of one supplied table are separate analyses; no across-table or post-choice multiplicity adjustment.',
 'Use paired inference only for paired records; independent-binomial unconditional tests need their sampling design. Zero/infinite boundaries retained without arbitrary pseudocounts.',
 'Exact small-table enumeration and official SciPy conventions verify test and interval calculations.',
 'Adjusted genetic effects, prevalence under case-control ascertainment, best-test selection validity or causal interpretation.',
 'categorical_association.py:analyze_contingency', 'README_CATEGORICAL_ASSOCIATION.md', 'categorical_association_tests.py',
 'https://doi.org/10.32614/RJ-2010-008;https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.fisher_exact.html')

_add('functional_evidence',
 'Over-representation of unique selected genes in supplied versioned memberships relative to genes eligible for the same selection procedure.',
 'Unique mapped gene in an explicit tested background; each eligible annotation term is one hypothesis.',
 'Upper-tail hypergeometric, equivalent to one-sided Fisher greater under uniform fixed-size gene selection.',
 'Species/release/namespace/propagation/background/mapping are design metadata; term-size bounds predefine eligibility; no automatic orthology or GO propagation.',
 'Enrichment fold and term P/q summaries; no causal-effect or probability-of-function intervals.',
 'BH or BY over every eligible supplied term, including zero overlaps; BH independence/PRDS, BY arbitrary dependence of valid P values.',
 'Multiplicity cannot fix nonuniform locus-driven gene selection. Explicit tested background is necessary but does not remove LD/region/length-induced selection bias.',
 'Independent hypergeometric/log-tail, count, mapping and family checks establish stated enrichment arithmetic.',
 'Region-aware biological enrichment calibration, function transfer validity, causal gene or mechanistic mediation.',
 'functional_evidence.py:analyze_functional_evidence', 'docs/method_extensions.md', 'functional_evidence_tests.py',
 'https://geneontology.org/docs/go-enrichment-analysis/;https://doi.org/10.1214/aos/1013699998')

_add('bayesian_joint',
 'Joint Gaussian association coefficients of standardized unique marker groups, returned in original phenotype/genotype units.',
 'Original material and exact observational alias group; nuisance covariates and supplied K define conditional effects.',
 'Gaussian regression with sigma-scaled independent Normal ridge prior on group coefficients; analytic Student posterior integrating residual scale and nuisance coefficients conditional on lambda/h.',
 'Default lambda and eligible h use restricted marginal likelihood; manual fixes them and data-driven uses training-fold predictive log density. Optional explicit finite hyperprior is marginalized in a separate result; it does not replace the original plug-in result. h is a background covariance fraction, not total heritability. Exact groups retain members.',
 'Conditional Student coefficient intervals and optional finite-hyperprior Student-mixture credible intervals are distinct. The existing full-design GLS t reference requires full rank/positive residual df. An explicitly enabled estimable-contrast GLS reference can retain row-space-identifiable original-unit targets in a singular design; other targets remain unavailable. Both exact t references require fixed correct Gaussian covariance and positive residual df. Optional simultaneous bias-aware intervals require externally fixed lambda/h and externally declared coefficient/nuisance-noise bounds; rejected with a hyperprior mixture.',
 'No genome-wide FWER/FDR correction or selected-panel frequentist coverage guarantee.',
 'K whitening and nuisance projection alter conditional geometry. Shrinkage is a prior choice, not a correction that recovers causal truth; active-effect undercoverage remains recorded.',
 'Independent dense posterior/GLS, estimable-function and original-unit checks establish the analytic fixed-hyperparameter calculation. Numerical rank and row-space tolerances are reported; near-collinear retained targets retain their variance. Self/cross response describes standardized fixed-hyperparameter geometry, not measured bias or a coverage score.',
 'Truth of external coefficient/noise bounds, continuous-hyperprior integration, upstream selection uncertainty, unrestricted sparse-active frequentist coverage, member attribution within aliases or causal effects.',
 'bayesian_joint.py:analyze_joint;joint_bias_aware.py:intervals;joint_hyperprior.py:analyze;estimable_gls.py:intervals', 'docs/bayesian_joint.md;docs/joint_bias_aware.md;docs/joint_hyperprior.md;docs/estimable_contrast_gls.md', 'tests/joint_effect_interval_tests.py;tests/joint_bias_aware_tests.py;tests/joint_hyperprior_tests.py;tests/estimable_gls_tests.py',
 'https://doi.org/10.1162/neco.1992.4.3.415;https://doi.org/10.1534/genetics.114.164442;https://doi.org/10.3982/ECTA14434;https://sites.stat.columbia.edu/gelman/book/;https://doi.org/10.32614/RJ-2015-016')

_add('bayesian_sparse',
 'Native SuSiE sparse joint association, candidate-group PIPs and single-effect credible sets under the supplied candidate universe.',
 'Original material transformed to orthonormal residual contrasts; indistinguishable columns remain grouped with member mapping.',
 'Native susieR Gaussian sum-of-single-effects likelihood and variational IBSS approximation after declared covariance whitening.',
 'L bounds components; prior/residual variance may be estimated or fixed. Data-driven L uses training prediction, not credible-set coverage. Covariance shape remains conditional.',
 'Model-conditional variational credible sets/PIPs and native summaries, not per-member causal probabilities.',
 'Credible-set mass is not BH/FWER control across loci or outcome-selected candidate panels.',
 'Whitening/projection must match individual-level data; a high alias-group PIP cannot distinguish source members. Purity/convergence checks address computation/resolution only.',
 'Native invocation, residual-geometry, PIP/credible-set reconstruction and convergence checks establish the executed model.',
 'Empirical credible-set coverage after selection, causal fine-mapping validity or multivariate mvSuSiE functionality.',
 'bayesian_sparse.py:analyze_sparse', 'docs/bayesian_extensions.md', 'bayesian_advanced_tests.py',
 'https://doi.org/10.1111/rssb.12388;https://stephenslab.github.io/susieR/reference/susie.html')

_add('bayesian_causal_forest',
 'Draw-wise sample-standardized ATE/ATT and conditional exposure contrasts for a declared binary intervention.',
 'Independent original subject with continuous outcome, binary exposure and pre-exposure covariates.',
 'Native bcf prognostic/effect tree ensembles Y=mu(C,e(C))+A*tau(C)+epsilon with Gaussian independent errors.',
 'Native tree priors and MCMC budgets recorded. Cross-fitted propensity uses covariates only; supplied scores must align. Propensity uncertainty and K dependence are not integrated.',
 'Pointwise MCMC posterior contrast/ATE/ATT intervals; conditional on admitted covariate population, model and propensity procedure.',
 'No familywise adjustment across CATEs, tested interventions or repeated model choices.',
 'Propensity adjustment addresses regularization-induced confounding within the model; positivity and causal adjustment assumptions remain design obligations.',
 'Native chain re-read, contrast standardization, Rhat/ESS/MCSE and leakage checks establish computation for evaluated inputs.',
 'Unmeasured-confounding identification, correlated-material inference, universal convergence or repeated-study coverage.',
 'bayesian_causal_forest.py:analyze_forest', 'docs/bayesian_extensions.md;docs/causal_analysis.md', 'bayesian_advanced_tests.py',
 'https://doi.org/10.1214/19-BA1195;https://cran.r-project.org/package=bcf')

_add('bayesian_phylogeny',
 'Shared root-location and Brownian trait-rate posterior conditional on supplied rooted tree topology/positive branch lengths.',
 'Observed tip trait aligned to one tree tip; tips are correlated through shared branch length.',
 'Multivariate Gaussian Brownian covariance with reference prior p(mu,rate) proportional to 1/rate; analytic Student location and inverse-gamma rate.',
 'Tree, branch units and trait scale fixed. credible_mass is reporting level. Improper reference prior requires nonconstant admitted traits and cannot define absolute evidence.',
 'Equal-tail model-conditional root/rate credible intervals; undefined posterior moments remain undefined.',
 'No multiplicity correction or absolute Bayes factor.',
 'Tree covariance handles shared ancestry only under Brownian assumptions; tree/branch uncertainty is neither estimated nor corrected.',
 'Independent tree-path covariance and analytic posterior references establish the conditional calculation.',
 'Tree discovery, divergence dating, model selection by absolute evidence, selection history or biological ancestral reconstruction validity.',
 'bayesian_evolution.py:analyze_phylogeny', 'docs/bayesian_extensions.md', 'bayesian_evolution_tests.py',
 'https://doi.org/10.1086/284325')

_add('bayesian_selection',
 'Discrete posterior on temporal selection coefficient s from allele-copy counts at declared generations.',
 'Temporal allele-copy sample and latent population count state j=0..2Ne; Ne is diploid effective population size.',
 'Exact finite Wright-Fisher HMM with Binomial transitions, Binomial sample emissions and proper declared grid prior; scaled forward sum over trajectories.',
 'Ne, dominance h, generations, initial-state prior and s-grid support are fixed scientific inputs; computational Ne limit does not justify shrinking real Ne.',
 'Equal-tail discrete-grid credible interval with boundary flags and alternate-prior sensitivity; conditional on supplied model inputs.',
 'No genome-wide selection correction or across-grid hypothesis-test P value.',
 'Finite-state summation avoids a diffusion approximation but does not correct migration, mutation, demography or observation overdispersion.',
 'Small-state enumeration, transition powers, likelihood/prior normalization and boundary checks establish finite-model computation.',
 'Selection from cross-sectional ranks, realistic population history, causal gene attribution or robustness to fixed Ne/h/prior misspecification.',
 'bayesian_evolution.py:analyze_selection', 'docs/bayesian_extensions.md', 'bayesian_evolution_tests.py',
 'https://doi.org/10.1534/genetics.112.147611;https://doi.org/10.1093/molbev/msw173')

_add('conditional_joint',
 'Adaptive individual-level conditional tagging associations and jointly refitted selected coefficients; optionally a separate fixed-design mean projection for every column of a predeclared complete input panel.',
 'Original material and unique estimable candidate columns under supplied covariates and optional frozen K covariance.',
 'Whitened Gaussian least squares, conditional t references, forward/backward search; data-driven moves decrease Gaussian BIC.',
 'Alpha divided by supplied unique estimable count is a per-step screening gate. BIC, signal cap and covariance settings have distinct selection/model/budget roles.',
 'Selected-path summaries are conditional plug-in t references, without selective correction. Explicit projection_reference instead uses full-panel RSS and n-rank([C,X]) for pointwise frequentist t intervals of the original marginal FWL mean projection. It requires no supplied K, h=0, full-rank finite aligned panel, positive residual variance, a correct complete Gaussian homoscedastic mean model, and outcome-independent full admitted design declared by the user but not verified by the software. It does not replace EB posteriors or selected coefficients.',
 'Per-step gate does not provide global adaptive FWER/FDR; BIC is a model-selection score, not multiplicity correction.',
 'Observed genotype cross-products avoid a Hardy-Weinberg variance substitution. This is not native multiancestry summary-statistic Manc-COJO.',
 'Dense conditional/joint regressions, rank and path checks establish declared computations. Optional complete-panel projection uses independent FWL/QR identities and prespecified Gaussian seed checks; these do not establish validity for omitted means, selection, heteroscedasticity or large-p singular panels.',
 'Post-selection error control, fine-mapping credible sets, cross-ancestry meta-analysis or causal interpretation.',
 'conditional_joint.py:analyze_conditional', 'docs/bayesian_extensions.md', 'conditional_joint_tests.py',
 'https://doi.org/10.1214/aos/1176344136;https://light156.github.io/multi-ancestry-COJO-docs/')

_add('spectral_signal',
 'Retained baseline/low-rank structure/residual of a complete measurement matrix and selected reconstruction complexity.',
 'Original sample by condition cell; held row-column blocks for bi-cross-validation.',
 'SVD reconstruction; BCV predicts A by B*D_k^+*C using fold-specific processing; optional known-white-noise Gavish-Donoho spectral shrinker.',
 'Rank manual or minimizes pooled held-cell BCV squared error; independently supplied Gaussian noise SD required for shrinker. No biological noise SD inferred from singular values.',
 'No coefficient or future-outcome intervals; BCV loss selects complexity, not independently evaluates selected procedure.',
 'No P values, significant-component testing or multiple-testing correction.',
 'Training means/scales avoid held-block leakage; asymptotic white-noise shrinkage assumptions must be explicitly confirmed. Removed weak components remain exported.',
 'Block prediction, decomposition identity and known singular-value rules verify numerical reconstruction.',
 'Outer validated prediction, biological pathway count, genuine-noise identification or general missing-data imputation.',
 'spectral_signal.py:analyze_spectral', 'docs/signal_methods.md', 'spectral_signal_tests.py',
 'https://doi.org/10.1214/08-AOAS227;https://doi.org/10.1109/TIT.2017.2653801')

_add('matched_filter',
 'Amplitude along a fixed template with retained off-template residual; the optional LD-forward route targets one declared genetic-score projection, not per-SNP joint effects.',
 'Candidate/profile across commensurate conditions; optional one-region standardized fixed-design marginal-effect vector with explicit same-cohort signed LD.',
 'Finite Gaussian template model with supplied Omega via Cholesky/QR. Optional m~N(R beta,sigma2 R/n), beta=a*t uses a=t-transpose-m/(t-transpose-R-t) without LD inversion.',
 'Sources, scales and template origin are explicit. LD-forward metadata are user declarations, not independently verified truths; known and plug-in noise variance roles differ. Same-data templates remain exploratory.',
 'Pointwise conditional Gaussian amplitude interval; excludes estimated-covariance/template uncertainty. Plug-in variance and same-data selection do not establish nominal calibration.',
 'No candidate-family detection threshold or imported radar/gravitational-wave significance correction.',
 'Nuisance projection changes declared directions only. LD-forward uses Rt and sigma2 R/n; arbitrary SE/RSS, external LD, ridge and jitter are not implemented. Centered design requires numerical LD rank<=n-1; extra covariate rank is not supplied. Strict alias constraints have arithmetic checks; unresolved near-zero/general null geometry has no established calibration label.',
 'Dense GLS, raw genetic-score regression, permutation/allele/unit invariance, alias and known-truth finite Monte Carlo checks establish the declared computations and restricted calibration.',
 'Data-derived-template error control, covariance-estimation uncertainty, hidden allele/LD authenticity, biological mechanism or general weak-signal recovery.',
 'matched_filter.py:analyze_matched;ld_template_projection.py:project_forward', 'docs/signal_methods.md;docs/ld_template_projection.md', 'matched_filter_tests.py;tests/ld_template_projection_tests.py',
 'https://doi.org/10.1103/PhysRevX.6.041015;https://doi.org/10.1103/PhysRevResearch.2.043298;https://doi.org/10.1214/17-AOAS1046;https://doi.org/10.1371/journal.pgen.1010299')

_add('ordinal_association',
 'Local-marker cumulative logit/probit association toward higher explicitly ordered phenotype category.',
 'Independent observation; each local marker and its null use a common complete cohort.',
 'Unpenalized ordered-category likelihood F(alpha_k-x*beta) with strictly ordered thresholds, no extra covariate intercept.',
 'Category order/link/adjustment are model definitions; independent-observation confirmation required. Numerical optimization does not fit K or POLMM.',
 'Observed-information pointwise Wald intervals and nested LRT; category probabilities are fitted in sample.',
 'Bonferroni and BH across all supplied local marker hypotheses including nonestimable members; no genome-wide or selection adjustment.',
 'Local multiplicity requires valid model-specific P values; proportional-slope/separation diagnostics do not correct kinship or post-selection.',
 'Likelihood/gradient/threshold checks and native MASS polr comparisons verify local unpenalized calculations.',
 'Related-material validity, stringent GWAS-tail calibration, causal effect or selected-panel selective inference.',
 'ordinal_association.py:analyze', 'docs/ordinal_association.md', 'ordinal_association_tests.py',
 'https://doi.org/10.1111/j.2517-6161.1980.tb01109.x;https://stat.ethz.ch/R-manual/R-devel/library/MASS/html/polr.html')

_add('hap_omnibus',
 'Global association of mutually exclusive categories at one declared locus and estimable original-unit category contrasts.',
 'One original material and one supplied category per material; no phase construction or arbitrary correlated-column aggregation.',
 'Nested OLS/GLS Gaussian models with same observations/nuisance/frozen covariance; partial F based on whitened ranks and RSS.',
 'K shape fixed manually or estimated under null by REML; requested and estimable category dimensions separate; category membership is scientific input.',
 'Pointwise t contrast intervals; plug-in F reference conditional on fitted covariance shape.',
 'One global test per request; contrasts are pointwise, with no correction across loci or selected categories.',
 'Whitening/rank adjustment must be shared across nested designs. Null-fitted covariance gives approximation, not a Kenward-Roger/Satterthwaite correction.',
 'Independent nested-design F and contrast calculations verify fixed-covariance mathematics.',
 'Automatic haplotyping, cross-locus selection correction, universal small-sample calibration or causal allelic effect.',
 'hap_omnibus.py:analyze', 'docs/hap_omnibus.md', 'hap_omnibus_tests.py',
 'https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.RegressionResults.compare_f_test.html')

_add('phenotype_validation',
 'Held-out continuous-score prediction error of a supplied-panel covariate/PC baseline and ridge learner.',
 'Original material or whole declared group in both inner and outer folds; one outer prediction per retained observation.',
 'Training squared loss per observation plus lambda*||b||^2, unpenalized adjustment; inner held-out error selects lambda.',
 'Imputation/scaling/variance screening/PCA refit in each training context. Supplied observed covariates must already match validation design.',
 'Descriptive pooled outer RMSE/MAE/R2 and coefficient sensitivity; no coefficient-coverage or prediction-interval guarantee.',
 'No hypothesis tests or multiple-testing correction; fold coefficient frequency is not PIP.',
 'Fold-local preprocessing avoids leakage within this learner; it does not redo upstream association/EB/candidate selection on a preselected panel.',
 'Independent ridge equations, fold-membership/leakage and original-unit checks verify this fixed-panel validator.',
 'Full upstream selection validation, independent replication, new-environment transfer or coefficient interval calibration.',
 'phenotype_validation.py:analyze', 'docs/phenotype_validation.md', 'phenotype_validation_tests.py',
 'https://pmc.ncbi.nlm.nih.gov/articles/PMC1397873/;https://doi.org/10.1111/ecog.02881')

_add('gxe_mixed',
 'Common, interaction and joint quantitative marker association across observed categorical environments, with declared environment contrasts.',
 'Long-table experimental record mapped to original material/environment and declared random material/cell/block/kinship kernels.',
 'Gaussian mixed covariance; marker-free null REML or fixed components; whitened nested partial F and environment-specific GLS slopes.',
 'Random kernels derive from design. default/data_driven differ numerical starts, manual fixes absolute components; null shape frozen for marker tests.',
 'Pointwise conditional t slopes/contrasts, plug-in F tests; optional fitted-null simulation for selected markers.',
 'Main/interaction/joint families retain every planned supplied marker. Unavailable fits keep raw P unavailable and use P=1 only for adjustment. BY allows arbitrary dependence if marginal P values are valid; BH requires independence or PRDS and is conditional reference output. Environment-pair contrasts use Holm over the complete planned contrast family. Prior marker selection is not reproduced.',
 'Null covariance re-estimated in optional parametric draws. No Kenward-Roger/Satterthwaite correction or automatic control across pages/models/traits.',
 'Dense GLS/REML and selected-marker fitted-null checks verify stated model/calculation in tested settings.',
 'Uniform low-MAC/variance-boundary/GWAS-tail calibration, new-environment extrapolation or mechanistic interaction.',
 'gxe_mixed.py:analyze', 'docs/gxe_mixed.md', 'gxe_mixed_tests.py;tests/gxe_contrast_tests.py',
 'https://doi.org/10.1038/ng.548;https://doi.org/10.1214/aos/1013699998;https://stat.ethz.ch/R-manual/R-devel/library/stats/html/p.adjust.html')

_add('generalized_kinship',
 'Conditional fixed-predictor associations and variance components for related binary/ordinal/count records.',
 'Original observation ID mapped to material with aligned K and optional identified material/block intercepts.',
 'Native MCMCglmm threshold/probit binary or ordinal likelihood; Poisson-lognormal counts. Fixed unit liability residual variance for threshold models.',
 'Explicit Normal fixed priors, parameter-expanded random priors and Poisson residual prior. K ridge changes the covariance and is never automatic. Count exposure must be equal; nonzero offset rejected.',
 'Pointwise MCMC equal-tail intervals in original predictor units on probit/log-count scale; free cutpoints and sampled variances monitored.',
 'No FWER/FDR correction over coefficients, traits or model choices; posterior sign is not an odds ratio or discovery rate.',
 'K/random effects address declared dependence only. MCMC diagnostic gates assess sampling, not causal adjustment or likelihood suitability.',
 'Input geometry, native RDS re-read, coefficient back-transform and full monitored-variable diagnostics verify supported native fits.',
 'Nonzero exposure offsets, zero-inflation/negative binomial models, genome-wide scalability, causal identification or all-study coverage.',
 'generalized_kinship.py:analyze', 'docs/generalized_kinship.md', 'generalized_kinship_tests.py',
 'https://doi.org/10.18637/jss.v033.i02;https://cran.r-project.org/web/packages/MCMCglmm/MCMCglmm.pdf')

_add('variant_set',
 'Separate burden and SKAT association of every prespecified biallelic ALT-dosage set with quantitative or binary outcome.',
 'Original material under Gaussian/fixed-K or independent logistic null; each declared set/test remains in the family.',
 'Fixed Gaussian design with estimated scale uses a residual-sphere reference. Known Gaussian variance uses chi-square or weighted chi-square; logistic scores use asymptotics or refitted bootstrap.',
 'MAF/QC/allele orientation/set membership and Beta(1,25) or manual dosage multipliers prespecified. Gaussian h fixed; variance known externally or estimated from null residuals. No binary K.',
 'Numerical quadrature error is computational uncertainty, not confidence interval; finite bootstrap probabilities retain resolution.',
 'Holm/Bonferroni/BH/BY over two tests for every declared set; unresolved members retained in adjustment family.',
 'Holm/Bonferroni arbitrary dependence; BH independence/PRDS, BY arbitrary dependence of valid P. Fitted logistic resampling is parametric, not SKAT-O or native SKATBinary correction.',
 'Independent score/eigenvalue, Imhof/analytic tails and binary-null refit checks verify implemented statistics and finite precision.',
 'Automatic causal variant localization, arbitrary extreme-tail resolution, universal sparse binary calibration or adaptive SKAT-O.',
 'variant_set.py:analyze', 'docs/variant_set.md', 'variant_set_tests.py',
 'https://doi.org/10.1016/j.ajhg.2011.05.029;https://cran.r-project.org/web/packages/SKAT/SKAT.pdf')

_add('multitrait_set',
 'Joint continuous-trait association of prespecified marker sets using linear/burden kernels and jointly calibrated kernel-choice omnibus.',
 'Original material with complete selected traits; row covariance fixed and shared; set/kernel hypothesis as testing unit.',
 'Separable Gaussian null; trace-one projected genotype kernels and trait-whitened trace statistics. Shared Gaussian null draws with trait covariance re-estimated when estimated for observation.',
 'Trait covariance fixed or null-estimated; supplied h fixed; weights/QC/set definitions prespecified; null draw count is probability resolution.',
 'Finite null-rank P values and descriptive marginal original-unit slopes/member-deletion changes; no member credible sets.',
 'One family of three tests per declared set including unresolved members; Holm default with Bonferroni/BH/BY options.',
 'Symmetric observed-plus-null rank transformation accounts for choosing between linear/burden; across-set correction is separate. BH assumptions still apply.',
 'Independent trace/GLS, known-covariance oracle, direct omnibus ranks and invertible trait-scale checks verify null construction.',
 'Native MultiSKAT equivalence in all options, pleiotropic causality, individual-member discovery or arbitrary non-Gaussian validity.',
 'multitrait_set.py:analyze', 'docs/multitrait_set.md', 'multitrait_set_tests.py',
 'https://doi.org/10.1002/gepi.22156;https://doi.org/10.1002/gepi.21663')

_add('pipeline_validation',
 'Outer held-out prediction of a full training-only GLM/MLM scan, EB rank, selected joint-GLS-ridge procedure.',
 'Original material or declared whole group in nested folds; original unselected panel is the discovery universe.',
 'Gaussian null GLS scan, finite normal-mixture EB composite likelihood and selected squared GLS loss plus n*lambda ridge penalty.',
 'Imputation/scaling/PCA/K/null REML/EB/selection relearned within every training set; top_k/lambda selected by inner prediction loss or prespecified.',
 'Outer predictive errors and selection/fit receipts; no calibrated coefficient intervals or future-outcome intervals.',
 'No discovery-error correction from predictive validation. Candidate ranks/posteriors remain training selection ingredients.',
 'Full-fold learning addresses predictive leakage for this Gaussian route only. Raw per-variant ridge/K representation is not made invariant by EB pattern deduplication.',
 'Independent full-pipeline equations, fold leakage challenges and replay establish training isolation and returned predictions.',
 'Association P/interval calibration, native mash/SuSiE full-fold refits, causal recovery or all possible population transfers.',
 'pipeline_validation.py:analyze', 'docs/pipeline_validation.md', 'pipeline_validation_tests.py',
 'https://pmc.ncbi.nlm.nih.gov/articles/PMC1397873/;https://doi.org/10.1111/ecog.02881')

_add('nested_stacking',
 'Outer held-out prediction of a convex combination of baseline, ridge and training-only GLM/MLM-EB joint predictors under a declared risk target.',
 'Original material or complete supplied group in both loops; group risk concerns supplied training groups.',
 'Squared inner-OOF risk on simplex weights; pooled, equal-group or epigraph minimax loss; all candidate fits use their own declared training models.',
 'Library is predeclared; weights trained on inner OOF data. Convex feasibility/gap certificate is numerical, not a predictive guarantee. Original-variant quotas/penalties/K retained.',
 'Descriptive outer metrics, candidate comparisons and training certificates; no coefficient or prediction intervals.',
 'No hypothesis tests; support frequencies are descriptive, not PIPs, FDR or independent replications.',
 'Whole-group splitting matches supplied transfer task. Minimax over training groups does not ensure worst-case performance on all unseen groups.',
 'Independent convex/oracle, alias-contract, leakage, paired-comparator and original-unit checks establish computation and training separation.',
 'Universal benefit over ridge, independent EB contribution, general group-shift robustness or sparse coefficient calibration.',
 'nested_stacking.py:analyze', 'docs/nested_stacking.md', 'nested_stacking_tests.py;tests/method_review_prediction_tests.py',
 'https://doi.org/10.2202/1544-6115.1309;https://arxiv.org/abs/1911.08731')

_add('calibrated_prediction',
 'Frozen point prediction with default marginal coverage, or optional PAC coverage reliability for one future iid material or complete group.',
 'Independent calibration material or one maximum residual score per complete calibration group; proper training/calibration/test roles fixed before fitting.',
 'Training-only stacking precedes calibration. Marginal rank is ceil((m+1)(1-alpha)); PAC uses the smallest k with P[Bin(m,1-alpha)>=k]<=delta, compared exactly at input decimal targets. Group scores are maxima.',
 'Alpha is the prespecified future miscoverage target. Optional PAC delta is prespecified calibration-sample failure probability, not a fitted parameter or posterior probability. Role fractions and model are fixed before calibration; original input definitions must match application.',
 'Future-outcome prediction intervals. k>m yields correct infinite interval, never maximum-residual truncation. Group target is whole-group simultaneous coverage.',
 'Coverage targets one declared future unit, not coefficient intervals, multiple future groups or each fixed x. PAC reliability is over calibration samples; an unbounded interval has zero calibration failure bound but no finite precision.',
 'Marginal validity requires exchangeability; PAC additionally requires iid calibration/future units conditional on independently fixed proper training. A complete group includes its size and sampling scheme. No correction for arbitrary population drift, relatedness or changed encoding is implied.',
 'Rank endpoints, exact small-binomial enumeration, Beta/order-statistic identities, role leakage, original-unit compilation, frozen-model checks and old-v2 marginal compatibility validate the implemented construction.',
 'Exchangeability or iid sampling in a real study, conditional/local coverage at each x, efficiency superiority, coefficient calibration or causal effects.',
 'calibrated_prediction.py:analyze', 'docs/calibrated_prediction.md', 'tests/calibrated_prediction_tests.py;tests/calibrated_prediction_pac_tests.py;tests/method_review_prediction_tests.py',
 'https://doi.org/10.1080/01621459.2017.1307116;https://arxiv.org/abs/2306.06342;https://proceedings.mlr.press/v25/vovk12.html')

_add('honest_association',
 'Fixed raw-covariate-adjusted marginal Gaussian marker slopes and repeated-split aggregated testing evidence.',
 'Independent original material; discovery/validation split per repetition, with full original marker-ID hypothesis family retained.',
 'Training-only GLM/MLM-EB discovery; independent raw-covariate marginal Gaussian OLS t confirmation; Bonferroni within selected split then quantile aggregation.',
 'Raw adjustment columns fixed across splits; discovery PCs/K do not redefine confirmation target. B/gamma/top_k/seed specified before viewing validation; failures/unselected entries have P=1.',
 'Separate pointwise t intervals for each split effect; shared-material splits do not produce an averaged independent-effect interval.',
 'Fixed-gamma aggregation or log-corrected adaptive gamma search over separately valid selected-family tests; full declared family and failure denominator retained.',
 'Gaussian independent-material marginal test validity underlies union-bound guarantee. This applies existing quantile argument, not an EB sure-screening joint-coefficient theorem.',
 'Independent OLS/t, exact aggregation endpoints, complete-family/failure and discovery leakage checks establish the declared confirmation calculation.',
 'Related-material confirmation, different joint/K-adjusted effect confirmation, arbitrary residual mixtures or improved universal power.',
 'honest_association.py:analyze', 'docs/honest_association.md', 'tests/honest_association_tests.py;tests/method_review_prediction_tests.py',
 'https://people.math.ethz.ch/~peterbu/Files/Manuscripts/pvaluesJASA2009.pdf;https://pmc.ncbi.nlm.nih.gov/articles/PMC2752029/')

_add('bayesian_horseshoe',
 'Original-unit joint association coefficients for exact candidate groups under continuous global-local shrinkage.',
 'Original material transformed to residual Gaussian contrasts; identical genotype columns share one group-total effect and prior.',
 'Native horseshoe Gaussian regression with local half-Cauchy scales, global half-Cauchy/truncated/fixed scale and Jeffreys/fixed residual variance options.',
 'K shape fixed or null-REML, conditional during native fit. Scaling/prior support and chain budgets explicit; this is not regularized horseshoe. Nuisance effects are conditional point estimates.',
 'Pointwise equal-tail coefficient posterior intervals/sign tails from original-unit draws; nuisance point rows intentionally have no posterior intervals.',
 'Local false-sign probability is model conditional, not PIP or genome-wide FDR/FWER.',
 'Alias grouping preserves one identifiable coefficient, not member attribution. MCMC gates assess every sampled coefficient/scale and do not establish active-effect frequentist coverage.',
 'Independent residual Gram, original-unit draw quantiles and native diagnostic re-read verify model computation.',
 'Sparse-active interval calibration after selection, regularized-slab behavior, causal recovery or universal sampler convergence.',
 'bayesian_horseshoe.py:analyze', 'docs/bayesian_horseshoe.md', 'bayesian_horseshoe_tests.py',
 'https://doi.org/10.1093/biomet/asq017;https://cran.r-project.org/src/contrib/Archive/horseshoe/horseshoe_0.2.0.tar.gz')

_add('sparse_calibration',
 'Repeated-sampling coverage/bias/width and failure rates for prespecified coefficient targets under explicit fixed design and truth.',
 'Independent simulated phenotype repetition; correlated coefficient targets averaged within repetition; exact aliases use group-total truth.',
 'Gaussian phenotype generator with declared mean coefficients and noise covariance; each selected model refit with its separate declared prior/loss.',
 'Truth/noise/seed/model list fixed before fits. Missing-design imputation explicit. Model hyperparameters relearned if that is the declared procedure, not retuned until coverage passes.',
 'Per-target exact binomial uncertainty and repetition-level summary MCSE; evaluated coefficient intervals retain their owning model types.',
 'No multiplicity correction to force coverage. The covered-and-valid event is counted over all requested repetitions, with a separate valid-only denominator. Zero valid intervals mean undefined conditional coverage, not zero statistical coverage. Non-estimable targets remain in the original family rather than being removed after fitting.',
 'Fixed-truth repeated sampling is not prior-predictive SBC. Correct model coefficients and identifiable group totals must be the target before comparing coverage. Covariance-shape equality, design rank, residual degrees of freedom and target estimability are checked separately; covariance equality alone does not establish applicability.',
 'Truth/noise regeneration, dense Gaussian/OLS oracles, alias sums and denominator checks establish benchmark accounting.',
 'Coverage in other designs, observed biological truth, universal prior calibration or removal of recorded active-effect undercoverage.',
 'sparse_calibration.py:analyze', 'docs/sparse_calibration.md', 'sparse_calibration_tests.py',
 'https://pmc.ncbi.nlm.nih.gov/articles/PMC6492164/;https://doi.org/10.1093/biomet/26.4.404')

_add('regulatory_network',
 'Undirected Gaussian partial correlations and precision summaries among continuous features conditional on supplied adjustments.',
 'Independent residual contrast after original-material row-covariance whitening and nuisance projection; feature pair is reported edge.',
 'Native GHS Gaussian precision likelihood using unnormalized residual scatter and residual sample dimension; graphical horseshoe off-diagonal shrinkage.',
 'Fixed row h/K and optional residual feature scaling recorded. Shrinkage priors and MCMC are native; distance threshold only labels coordinates, does not select a biological edge model.',
 'Pointwise posterior edge intervals, sign/magnitude probabilities; continuous prior means no exact-zero PIP.',
 'No familywise/FDR discovery guarantee across edges, distance labels or feature-panel choices.',
 'Covariate/row whitening must feed scatter with correct n-rank(D); a covariance divided by n would alter likelihood. Distance is annotation, not causal orientation.',
 'Dense OLS/GLS scatter and native RDS chain re-read verify transformations, edge summaries and sampling diagnostics.',
 'Directed regulation, long-range mechanism, native model adequacy or multiplicity-calibrated network recovery.',
 'regulatory_network.py:analyze', 'docs/regulatory_network.md', 'regulatory_network_tests.py',
 'https://doi.org/10.1080/10618600.2019.1575744;https://cran.r-project.org/package=GHS')

_add('carrier_comparison',
 'Prespecified two-carrier product association, or raw superiority/Cliff ordering compared separately with an explicitly scored adjusted mean contrast.',
 'Original material with binary carrier states; cross-group outcome pairs share materials and are not independent observations.',
 'Gaussian OLS/GLS product model retaining both main effects; empirical tie-weighted U ordering; optional stratified material bootstrap.',
 'Numeric/ordinal score meaning declared. K shape manual or reduced-null REML; raw ordering requires no category distances. min_cell_n is support guard, not power.',
 'Pointwise conditional t numeric contrasts; material-bootstrap percentile ordering range is descriptive under kinship. Fixed-shape deletions are sensitivity, not replication.',
 'BH across eligible declared interaction pairs only. No independent rank-test P for raw ordering and no cross-analysis selective correction.',
 'Product interaction is statistical, not mechanistic epistasis. Numeric score adjustment changes estimand; agreement of its sign with raw ordering does not equate effects.',
 'Four-cell differences, GLS/F, hand-counted ties, recoding and fixed-covariance deletion checks verify implemented comparisons.',
 'Biological epistasis, kinship-valid independent bootstrap, score-invariant adjusted effects or causal contrasts.',
 'carrier_comparison.py:analyze', 'docs/carrier_comparison.md', 'carrier_comparison_tests.py',
 'https://doi.org/10.1093/hmg/11.20.2463;https://doi.org/10.3102/10769986025002101')

_add('robust_loss',
 'Single-candidate adjusted conditional mean/location and sensitivity of that association to OLS, Huber and Student-t residual models.',
 'Confirmed independent original material; complete rows per candidate; no kinship or repeated-observation model.',
 'OLS squared residual loss; Huber loss at fixed initial OLS-MAD scale; Student-t likelihood jointly fits location/scale at fixed df with multiple starts.',
 'Huber c and Student df fixed/manual or inner-fold original-unit MAE selected; training means/scales/MAD local to folds. Different loss totals are not comparable likelihood scores.',
 'OLS homoskedastic Gaussian pointwise t intervals only; no uncalibrated Huber/t coefficient intervals supplied.',
 'No robust-model hypothesis family or multiplicity adjustment; CV minimum is tuning evidence rather than independent generalization.',
 'Robust residual weights reduce large-residual influence, not high-leverage design bias or confounding. Influence measures never automatically delete a material.',
 'Independent loss/score, dense OLS influence/deletion and training-fold checks verify implemented robust fits and local numerical stationarity.',
 'Global optimum of nonconvex t fit, adaptive-Huber theory guarantees, related-material validity or true-effect recovery.',
 'robust_loss.py:analyze', 'docs/ROBUST_LOSS.md', 'tests/robust_loss_tests.py',
 'https://doi.org/10.1214/aoms/1177703732;https://doi.org/10.1080/01621459.1989.10478852')

_add('distribution_shift',
 'Descriptive two-group feature mean/SMD differences and fixed-kernel MMD difference under a declared reference group.',
 'Original material; optional within-stratum label permutation, not whole-cluster or kinship resampling.',
 'Average within-group variance SMD and Gaussian-kernel unbiased-form MMD U statistic; pooled label-blind scaling/bandwidth.',
 'Reference group and bandwidth rule fixed; median heuristic uses no labels. Permutation count/seed determine attainable probability precision.',
 'No feature-effect confidence intervals. Permutation probability is diagnostic evidence for declared exchangeability, not effect magnitude.',
 'One multivariate MMD test per supplied comparison; no correction across repeated group/feature/bandwidth searches.',
 'Plus-one permutation P applies only with independent units and exchangeable labels, optionally within supplied strata. It does not reweight/correct genotype or erase biological differences.',
 'Independent SMD/kernel/U-statistic, blocked permutation and label-blind tuning checks verify diagnostics.',
 'Automatic batch correction, causal shift explanation, cluster-dependent test validity or predictive transport after detected shift.',
 'distribution_shift.py:analyze', 'docs/SHIFT_DIFFUSION.md', 'tests/distribution_shift_tests.py',
 'https://jmlr.org/papers/v13/gretton12a.html;https://doi.org/10.2202/1544-6115.1585')

_add('diffusion_validation',
 'Held-node signal prediction on an independent fixed external graph relative to training-mean baseline.',
 'Graph node with measured signal; final held nodes excluded from response fitting/tuning but their topology remains known.',
 'Spectrally normalized heat kernel and centered minimum-kernel-norm interpolation K_HT*K_TT^-1*(Y_T-mean_T), without extra ridge/noise model.',
 'External graph independence and commensurate units required; tau fixed/manual or selected on inner training-node prediction loss. tau=0 baseline is training mean.',
 'Descriptive held-node error and relative improvement, no independent-node confidence or generative diffusion intervals.',
 'No hypothesis tests or multiplicity adjustment across graph/tau searches.',
 'Inner holdout protects final values only if graph is not built/tuned from those signals. Fixed-graph transductive validation does not imply unseen-graph generalization.',
 'Independent kernel/interpolation, baseline/no-leakage and tau scale checks verify held-node calculations.',
 'Unknown-graph transport, measurement-noise removal, causal network recovery or validity of smoothed values as extra GWAS observations.',
 'diffusion_validation.py:analyze', 'docs/SHIFT_DIFFUSION.md', 'tests/diffusion_validation_tests.py',
 'https://doi.org/10.1007/978-3-540-45167-9_12;https://people.cs.uchicago.edu/~risi/papers/diffusion.html')

_add('cohort_meta',
 'Mean comparable unshrunk additive association and between-independent-cohort variance for each prespecified feature.',
 'Independent cohort effect/SE pair; feature family prespecified, units/build/estimand/allele orientation aligned.',
 'Normal-normal random-effects model b_c~N(mu,se_c^2+tau^2), REML tau^2 and modified Knapp-Hartung q*=max(1,q).',
 'Sampling SEs treated as supplied. Independence/overlap and common adjustment meaning declared. REML numerical bounds are search guards, not priors/caps.',
 'Approximate modified-KH t_(k-1) mean-effect interval; individual forest bars beta +/- one SE. Leave-cohort log density is normal plug-in diagnostic, not a calibrated prediction interval.',
 'Holm over all prespecified features, unresolved members keep family positions; no selection-by-significance family shrinkage.',
 'Allele sign flips require verified same forward reference alleles. KH widens small-k mean inference but does not fix cohort overlap, LD-target mismatch or posterior-SE substitution.',
 'Equal-SE closed form, REML/KKT and independent meta-analysis references verify optimization and uncertainty formulas.',
 'Dependent-cohort validity, selective-panel correction, native multiancestry COJO equivalence or universal random-effects coverage.',
 'cohort_meta.py:analyze', 'docs/cohort_meta.md', 'tests/cohort_meta_tests.py',
 'https://doi.org/10.1186/s12874-015-0091-1;https://wviechtb.github.io/metafor/reference/rma.uni.html')


_add('multiobjective_loss',
 'Empirical prediction-loss vector, observed-group worst loss, finite-candidate Pareto status and declared empirical loss transforms on one aligned outcome.',
 'One supplied evaluation row with a unique material ID; overlapping outer CV folds do not create independent replicates.',
 'Absolute prediction errors determine MAE, RMSE, observed-group MAE, empirical exponential-tilt risks and loss-distribution Laplace transforms. Optional scalarization uses explicit positive unit scales and nonnegative preference weights.',
 'The evaluation stage, material/equal-group target, tilt units, constraints, scales and preferences are explicit. Supplied predictions remain fixed; no refitting, automatic tilt tuning or posterior model learning occurs.',
 'No inferential interval is produced; transformed empirical losses and finite-candidate Pareto membership are descriptive.',
 'No significance test, FDR/FWER or calibrated winner-selection guarantee follows from the finite comparison.',
 'Candidates are compared on the full declared common rows; unavailable predictions keep the candidate unavailable rather than improving its denominator. Choosing a winner using outer/test outcomes requires further independent evaluation.',
 'Direct loss/weighted-mean oracles, Pareto trade-offs, empirical-transform identities, missing-candidate and unit-rescaling checks establish the finite supplied-data calculations.',
 'Generalization after test-set selection, superiority in unseen populations, causal mechanism, a posterior probability of model correctness or a tail-risk guarantee from the low-loss Laplace transform.',
 'multiobjective_loss.py:analyze;multiobjective_loss.py:evaluate;multiobjective_loss.py:tilted_loss', 'docs/multiobjective_loss.md', 'tests/multiobjective_loss_tests.py;tests/extended_registry_20261028_tests.py',
 'https://stanford.edu/~boyd/cvxbook/;https://jmlr.org/papers/v24/21-1095.html')

_add('coalescent_laplace',
 'Forward absorption-time and total-branch-length Laplace probabilities, pairwise mutation-count probabilities and scores of supplied fixed two-lineage/two-deme neutral candidates.',
 'One callable sequence block and its AA/AB/BB sampled lineage pair; shared linkage or lineage dependence can make a product score composite.',
 'A three-state transient continuous-time Markov generator represents backward migration and coalescence. Matrix resolvents give Laplace transforms and a Poisson mutation-count recurrence conditional on callable length and the supplied mutation clock.',
 'All four demographic rates, their backward direction and units, mutation clock and candidate list are supplied. No continuous-parameter fitting or MCMC occurs. Finite candidate posterior probabilities require an explicit proper prior and the declared independent-block sampling model.',
 'No confidence or credible interval for continuous history parameters; optional finite-candidate posterior probabilities condition on the explicitly supplied model family and prior. Analytic score/Jacobian and numerical local rank are separate opt-in diagnostics, not Fisher-information or global-uniqueness certificates.',
 'No selection P value, genome-wide discovery correction or unrestricted historical-model guarantee.',
 'Neutrality, negligible within-block recombination, infinite sites and block independence must be stated. complete_blocks retains invariant blocks; zero_truncated_blocks explicitly conditions on K>0 and requires its selection source. Local sensitivity rank conditions on declared sampling combinations and clock; it does not establish global identifiability. Multiplying all rates and the clock by the same factor leaves mutation-count probabilities invariant; a fixed clock is needed for an absolute scale.',
 'Analytic one-deme exponential/geometric cases, independent matrix-exponential integration, normalization, directed migration, state reachability, scale invariance and replay checks verify this fixed small-state forward calculation.',
 'A fitted domestication date, selective sweep, arbitrary changing demography, general agemo replication, large-sample ARG reconstruction, independently validated rice history or causal expression regulation.',
 'coalescent_laplace.py:analyze;coalescent_laplace.py:count_log_probabilities', 'docs/coalescent_laplace.md', 'tests/coalescent_laplace_tests.py;tests/extended_registry_20261028_tests.py',
 'https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1010532;https://doi.org/10.1016/j.tpb.2019.02.001;https://agemo.readthedocs.io/en/stable/')



_add('fixed_graph_risk',
 'Original-unit latent-mean squared-error risk of supplied fixed linear graph filters, and a separately labelled finite-grid selection score.',
 'One aligned unbiased measurement profile across supplied graph nodes; profiles are not automatically independent biological replicates.',
 'The fixed-linear identity ||(H-I)y||^2+2 tr(H Sigma)-tr(Sigma) requires zero-mean finite-second-moment measurement error and correct known sampling covariance, without a Gaussian requirement. Estimated covariance gives a plug-in diagnostic.',
 'The external graph and finite filter family are fixed independently of evaluated measurement errors. Default is exact identity. Manual tau and data-driven finite grids require sources; repeat data never choose the filter.',
 'No confidence interval for the original latent mean. Fixed-operator propagated sampling SD targets fluctuations around H mu; selected-operator propagation is only a fixed-matrix plug-in description.',
 'No gene-discovery P value or FDR claim; minimizing unbiased fixed-candidate scores does not make the selected minimum unbiased for the adaptive rule.',
 'Inputs must be unbiased measurements or unshrunk effects with sampling covariance. Posterior means and posterior SD are not substituted. Matched independent same-latent-mean repeats can evaluate a frozen selected prediction.',
 'Independent trace and matrix-exponential oracles, finite correlated-noise enumeration, unit/extreme-range/input guards, adverse graph and selection-optimism counterexamples, and public-data semisimulations verify the stated calculations.',
 'Improved gene discovery, causal effects, correctness of the graph, unbiased selected risk without independent evaluation, original-mean interval coverage or superiority in real populations.',
 'fixed_graph_risk.py:analyze;fixed_graph_risk.py:fixed_linear_risk;fixed_graph_risk.py:independent_replicate_risk',
 'docs/fixed_graph_risk.md','tests/fixed_graph_risk_tests.py',
 'https://doi.org/10.1214/aos/1176345632;https://arxiv.org/abs/0804.3010;https://doi.org/10.1109/MSP.2012.2235192;https://arxiv.org/abs/2112.14353')


_add('regional_colocalization',
 'Regional H0–H4 posterior probabilities and both conditional-on-H4 and joint shared-variant probabilities for two quantitative traits.',
 'One complete aligned regional variant panel from two declared independent summary studies; variants are not independent biological replicates.',
 'Normal unshrunk beta/sampling-SE summaries, supplied normal active-effect variances, and at most one active variant per trait. Analytic ABFs enter an explicit four-state variant prior conditioned on the regional restriction.',
 'p_only1, p_only2 and p_shared are exclusive per-variant state probabilities; p0 is retained exactly in configuration odds. Published rare-state defaults have a recorded source. Effect prior variances and all changed probabilities need sources. Every supplied prior sensitivity scenario is retained without selecting a preferred one.',
 'Finite-model probabilities, not confidence intervals or empirical coverage guarantees. Within-H4 variant support is conditional; joint support includes the regional H4 mass.',
 'No genome-wide false-discovery or hypothesis-family correction is inferred from a regional posterior probability.',
 'Same complete variant panel, assembly version, forward reference alleles and unshrunk effects are required. Overlapping-study dependence, multi-causal regions, selected panels and posterior SD substitutions are not repaired by this route.',
 'Independent normal-prior quadrature, full 4^m configuration enumeration, prior-only oracles, huge common log centers, H3 distinct-pair enumeration, allele/unit/permutation checks and failed-family preservation verify this finite calculation.',
 'SuSiE-coloc equivalence, mediation, causal direction, an identified gene mechanism, credible-set calibration, sample-overlap correction or empirical superiority in real populations.',
 'regional_colocalization.py:analyze;regional_colocalization.py:log_abf;regional_colocalization.py:_off_diagonal_logsum',
 'docs/regional_colocalization.md','tests/regional_colocalization_tests.py',
 'https://doi.org/10.1371/journal.pgen.1004383;https://doi.org/10.1002/gepi.20359;https://doi.org/10.1371/journal.pgen.1008720;https://doi.org/10.1371/journal.pgen.1009440')

_add('hypothesis_family',
 'Adjusted P values for a complete declared cross-analysis family; optional global-null Cauchy combination.',
 'Planned statistical hypothesis, retaining source analysis and null. Not an independent biological replicate.',
 'Valid upstream marginal P values. Holm uses the union bound; BY uses the harmonic factor. ACAT uses a Cauchy-reference tail approximation.',
 'Family and weights are declared independently of observed results. Alpha is an error-control decision, not biological magnitude; BH requires an independence/PRDS basis. No learned weights.',
 'No effect or interval is estimated. ACAT output is not a posterior probability.',
 'Holm targets FWER, BY targets FDR under arbitrary dependence; BH requires independence/PRDS. Failed tests remain with effective P=1; BH with failures is rejected.',
 'Corrections do not repair invalid P values, outcome-selected families, missing planned tests or upstream model misspecification. ACAT does not promise exact finite-level control under every dependence structure.',
 'Independent exact-rational Holm/BH/BY checks, Cauchy distribution oracles, failure and endpoint preservation, replay and permutation invariance.',
 'Causal direction, effect magnitude, biological function, member localization from ACAT, independent replication, or universal power improvement.',
 'hypothesis_family.py:analyze;hypothesis_family.py:adjust_pvalues;hypothesis_family.py:cauchy_combine',
 'docs/hypothesis_family.md','tests/hypothesis_family_tests.py',
 'https://doi.org/10.1214/aos/1013699998;https://doi.org/10.1016/j.ajhg.2019.01.002;https://doi.org/10.1080/01621459.2018.1554485')

_add('inference_diagnostics',
 'Residual projection geometry, orthogonal-score empirical remainder and linear control-function estimates.',
 'Individual natural-population observation; cross-fitting folds and dependence units retain original identities.',
 'OLS/known-covariance GLS projection; partially linear orthogonal moment; joint two-stage estimating equations.',
 'Design, covariance knowledge, folds, structural target and independent-unit declarations are user inputs. Oracle nuisance values are optional and must actually be known, normally only in simulation.',
 'Conditional projection uncertainty or asymptotic joint sandwich under the selected valid model; empirical remainder bounds are not confidence intervals.',
 'No multiplicity correction or independent biological discoveries are produced.',
 'Residual orthogonality follows the fitted design and does not prove absence of confounding. Cross-fitting must respect actual dependent units. Estimated covariance is not known covariance.',
 'Projection identities, analytic remainder decomposition, multi-seed comparisons and numerical influence calculations.',
 'Unmeasured confounding, valid instruments, oracle availability on real data or asymptotic nuisance rates from a small residual.',
 'inference_diagnostics.py:analyze', 'docs/observation_and_identification.md', 'tests/identification_diagnostics_tests.py',
 'https://arxiv.org/abs/1608.00060;https://nhigham.com/2020/03/25/what-is-backward-error/;https://users.nber.org/~confer/2007/si2007/WNE/lect_6_controlfuncs.pdf')

_add('causal_identification',
 'Candidate causal-effect set under supplied joint association covariance; reliability sensitivity and explicit mediator-policy contrasts.',
 'Aligned instrument summary vector, or declared policy stratum distribution. Instruments are not independent observations by default.',
 'Anderson–Rubin quadratic residual under known or explicitly plug-in covariance; finite candidate inversion; discrete mediator-policy g-formula.',
 'Joint covariance, candidate grid, confidence level, pleiotropy ranges, reliability and policy kernels are declared. A candidate grid is computational scope, not an inferred prior.',
 'Known Gaussian covariance gives pointwise AR acceptance for fixed candidate effects; general multi-instrument output is a candidate grid, not continuous confidence-set interpolation. A single instrument and exposure yields the complete scalar set, including prespecified direct-effect ranges, disjoint sets and unbounded sets. Plug-in covariance is approximate. Policy means have no interval without nuisance uncertainty.',
 'Inverting a point-null test is distinct from correcting multiple exposures or selected IV sets; no automatic genome-wide family correction.',
 'Allele/estimand harmonization and required exchangeability, exclusion, consistency and support conditions must hold. Numerical acceptance cannot establish them.',
 'Known-covariance quadratic oracles, rank-zero behavior, multi-seed coverage, reliability threshold algebra and exact policy summations.',
 'Causal direction from association alone, measured pleiotropy validity, unknown covariance exact coverage, natural effects from a different policy estimand, or generalization beyond supplied support.',
 'causal_identification.py:analyze', 'docs/observation_and_identification.md', 'tests/identification_diagnostics_tests.py',
 'https://doi.org/10.1371/journal.pgen.1007081;https://pmc.ncbi.nlm.nih.gov/articles/PMC5560424/;https://doi.org/10.1214/aoms/1177730090;https://doi.org/10.1111/j.2517-6161.1954.tb00159.x')

_add('observation_likelihood',
 'Gaussian observed-coordinate log density and independent censored/truncated observation log likelihood.',
 'Declared jointly Gaussian vector, or explicitly independent observation rows. Missing coordinates contribute no invented value.',
 'Observed covariance submatrix; Schur complement of missing-coordinate precision; interval probabilities and support-normalized truncated densities.',
 'Mean, covariance/precision, observation units, assay bounds and missingness/ascertainment rationale are supplied. No tuning parameter or hidden ridge is added.',
 'No fitted parameter interval or confidence threshold; this module evaluates a specified observation law.',
 'No hypothesis test or multiplicity adjustment.',
 'Gaussian covariance must be positive definite. Censoring rows need conditional noninformative intervals; truncation needs support and normalization. Ignorable missingness is a stated assumption, not a test outcome.',
 'Independent Gaussian density and quadrature oracles, covariance/precision equivalence, support boundaries, extreme-scale and multiple-seed checks.',
 'MNAR identification, missing-correlation estimation, causal identification, comparison across different units or conditioning observations, and estimation of unknown covariance.',
 'observation_likelihood.py:analyze', 'docs/observation_and_identification.md', 'tests/observation_likelihood_tests.py',
 'https://doi.org/10.1093/biomet/63.3.581;https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.log_ndtr.html')


def get_contract(method_id):
    """Return an independent definition; never inspect or mutate user inputs."""
    if method_id not in CONTRACTS:
        raise ValueError('No callable inference contract: ' + str(method_id))
    result = copy.deepcopy(CONTRACTS[method_id])
    encoded = json.dumps(result, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf8')
    result['definition_sha256'] = hashlib.sha256(encoded).hexdigest()
    return result


def attach_catalog_contracts(data):
    """Attach only to callable entries, preserving workflow/history boundaries."""
    copied = copy.deepcopy(data)
    callable_ids = [entry['id'] for entry in copied['methods'] if entry.get('callable')]
    if len(callable_ids) != len(set(callable_ids)) or set(callable_ids) != set(CONTRACTS):
        raise ValueError('Callable registry and inference definitions do not match exactly')
    for entry in copied['methods']:
        if entry.get('callable'):
            entry['inference_contract'] = get_contract(entry['id'])
    copied['inference_contract_schema'] = SCHEMA
    copied['inference_contract_scope'] = 'Callable source definitions only; history/workflow records retain their existing interfaces. Completeness does not mean statistical validation.'
    return copied


def audit_contracts(callable_ids, root=None):
    """Fail closed on missing/extra IDs, empty definitions or broken anchors.

    URL validation is syntactic. It does not claim every citation was retrieved
    or that the supplied model has empirically valid uncertainty.
    """
    base = (Path(root) if root is not None else ROOT).resolve()
    ids = list(callable_ids)
    if len(ids) != len(set(ids)) or set(ids) != set(CONTRACTS):
        raise ValueError('Missing, duplicate or extra callable inference definitions')
    required_text = ('estimand', 'analysis_unit', 'likelihood_or_loss',
        'conditioning_and_parameter_roles', 'interval_type', 'multiplicity',
        'correction_applicability', 'validation_can_establish', 'validation_not_established')
    for method in ids:
        item = CONTRACTS[method]
        for field in required_text:
            if not isinstance(item.get(field), str) or not item[field].strip():
                raise ValueError(method + ': empty ' + field)
        for field in ('documentation', 'validation_sources', 'source_anchors', 'reference_urls'):
            if not isinstance(item.get(field), list) or not item[field]:
                raise ValueError(method + ': empty ' + field)
        for relative in item['documentation'] + item['validation_sources']:
            path = (base / relative).resolve()
            if not path.is_relative_to(base) or not path.is_file():
                raise ValueError(method + ': missing local evidence ' + relative)
        for anchor in item['source_anchors']:
            relative, function = anchor.split(':', 1)
            path = (base / relative).resolve()
            if not path.is_relative_to(base) or not path.is_file():
                raise ValueError(method + ': missing source ' + relative)
            tree = ast.parse(path.read_text(encoding='utf-8-sig'))
            if function not in {node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}:
                raise ValueError(method + ': source function missing ' + anchor)
        for url in item['reference_urls']:
            parsed = urlparse(url)
            if parsed.scheme != 'https' or not parsed.netloc:
                raise ValueError(method + ': malformed reference URL ' + url)
    return {'schema': SCHEMA, 'definition_coverage': 'complete',
        'callable_n': len(ids), 'contract_n': len(CONTRACTS),
        'callable_ids': sorted(ids), 'checked': ['unique exact registry coverage',
            'nonempty required definitions', 'existing source functions/docs/test pointers', 'HTTPS reference syntax'],
        'scientific_validation_status': 'not_inferred_from_definition_coverage',
        'not_checked': ['all native executions', 'all cited full texts',
            'all numerical edge cases', 'empirical calibration of every method', 'study-specific identification or external validity']}
