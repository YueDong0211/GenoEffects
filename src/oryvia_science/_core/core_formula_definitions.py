"""Source-grounded definitions for the initial individual-genome effect engine.

These records describe the implemented calculation and its inferential scope.
They do not fit a model or certify calibration, identification or originality.
"""
from __future__ import annotations
import copy

ASH = 'https://doi.org/10.1093/biostatistics/kxw041'
LMM = 'https://doi.org/10.1038/ng.548'
MASH = 'https://doi.org/10.1038/s41588-018-0268-8'
MASH_DATA = 'https://stephenslab.github.io/mashr/reference/mash_set_data.html'
MASH_FIT = 'https://stephenslab.github.io/mashr/reference/mash.html'
QR = 'https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.qr.html'
BH = 'https://doi.org/10.1111/j.2517-6161.1995.tb02031.x'
BY = 'https://doi.org/10.1214/aos/1013699998'
DELETE = 'https://doi.org/10.1214/aoms/1177729893'


def _record(ident, latex, meaning, symbols, units, assumptions, references, anchors):
    return dict(id='core.'+ident, latex=latex, meaning=meaning, symbols=symbols,
                units=units, assumptions=assumptions, reference_urls=references,
                source_anchors=anchors)


OBSERVED = _record('observed_pattern',
    r'\mathcal I_{jt}=\{i:\operatorname{finite}(y_{it})\land\operatorname{finite}(g_{ij})\},\quad j\sim j^\prime\iff(g_{\cdot j},M_{\cdot j})=(g_{\cdot j^\prime},M_{\cdot j^\prime})',
    'Association is fitted to each pattern-trait observed cohort. Exact genotype columns including missingness are represented once before empirical-Bayes prior learning; aliases share that statistical signal.',
    {'i,j,t': 'Original material, unique observed genotype pattern, and quantitative trait.',
     'g_ij': 'Explicit binary 0/1 carrier, integer diploid dosage 0/1/2, or adapter-generated categorical one-versus-rest indicator. Arbitrary ATCG/0–4 labels are not numeric dosage in this engine.',
     'M_ij': 'Missingness indicator; missing values are excluded, not converted to genotype zero.',
     'I_jt': 'Intersection of observed genotype and phenotype rows. Covariates must already be complete and aligned.',
     'j~j_prime': 'Exact full input-column equivalence including missing positions; not LD similarity or biological gene equivalence.'},
    'Phenotype has declared trait unit U_t; genotype is an allele-copy count or a binary indicator; association slopes have U_t per genotype unit.',
    ['Unique aligned material/trait/feature identifiers are required.', 'Pairwise complete-case analysis does not model informative missingness.', 'Minimum observed genotype-group count is user QC; it is not a significance threshold or minor-allele count.'],
    [ASH, LMM], ['engine.py:_carrier_patterns', 'engine.py:run_analysis'])

NULL = _record('null_covariance',
    r'K_0=K/\{\operatorname{tr}(K)/N\},\quad V_h=h(K_0)_{\mathcal I,\mathcal I}+(1-h)I_n,\quad y=D\gamma+\epsilon,\quad\epsilon\sim N(0,\sigma^2V_h)',
    'The admitted full-sample kinship is normalized to mean diagonal one, then restricted to the observed cohort. A null covariance shape is estimated separately for each distinct trait/missingness cohort, without a tested genotype in the null fixed design.',
    {'K,K_0,N': 'Supplied full N-material kinship and its normalized version. The implementation validates and symmetrizes admitted K and may clip tolerated negative roundoff eigenvalues.',
     'I,n,D': 'Observed cohort, its size, and intercept plus retained standardized covariates; p=number of D columns, required full rank.',
     'h': 'Engine field h2_null: covariance-mixture parameter in [0,1−1e−6] for the fitted search. It is not asserted to be causal heritability; a cohort submatrix need not retain mean diagonal one.',
     'sigma^2': 'Positive common phenotype residual scale, profiled during null fitting and re-estimated in each full marker regression.',
     'V_h': 'Dimensionless covariance shape; sigma^2 V_h is observation covariance.'},
    'K_0, h, V_h are dimensionless. sigma^2 and observation covariance have U_t^2; gamma follows the fixed-design coefficient units.',
    ['Gaussian quantitative model with correct covariance form; residual dependence outside supplied K is not automatically corrected.', 'The main engine does not automatically construct LOCO/leave-one-OG-out covariance.', 'Same-response REML shape estimation is not integrated into subsequent exact-reference uncertainty.'],
    [LMM], ['engine.py:_kinship', 'engine.py:_covariance_context', 'engine.py:run_analysis'])

OLS = _record('ols_null', r'V=I_n,\quad y=D\gamma+g_j\beta_{jt}+\epsilon,\quad\epsilon\sim N(0,\sigma^2I_n)',
    'Without a supplied kinship, the same partial-regression implementation uses an identity covariance shape; no hidden kinship estimate or random effect is inserted.',
    {'y,g_j,D,n': 'Observed phenotype vector, genotype pattern, complete full-rank nuisance design with intercept, and observed material count.',
     'beta_jt,sigma^2': 'Conditional association slope and positive residual variance.'},
    'beta_jt has phenotype U_t per genotype unit; sigma^2 has U_t^2.',
    ['Independent homoskedastic Gaussian residuals are the exact reference.', 'Covariates alone do not establish absence of residual population structure or confounding.'],
    [LMM, QR], ['engine.py:_design', 'engine.py:_covariance_context'])

REML = _record('null_reml_loss',
    r'\ell_R^*(h)=\frac12\left[\log|V_h|+\log|D^TV_h^{-1}D|+(n-p)\log\frac{\|M_hW_hy^*\|^2}{n-p}\right],\quad W_h^TW_h=V_h^{-1},\ M_h=I-Q_hQ_h^T',
    'Profile negative REML up to constants on a dimensionless response; QR whitened nuisance projection avoids inverse normal equations. The recorded finite grid and local bracket refinements select a covariance ratio; they do not certify a global optimum.',
    {'y_star': '(y−c)/a. c is the first observed phenotype if the intercept is in col(D) and every subtraction remains finite, otherwise zero; a=max abs(y−c)>0. Zero-centering fallback for opposite-signed extreme values preserves the same projection. This numerical shift is only along an admitted nuisance direction.',
     'Q_h': 'Orthonormal QR basis of W_h D; distinct from the residual precision matrix used by deletion.',
     'M_h': 'Orthogonal residual projector in whitened observation coordinates.',
     'n,p': 'Observed rows and full-rank nuisance columns. Null REML uses n−p, not full-marker residual df n−p−1.',
     'W_h': 'Eigenvalue whitening of V_h; W_h need not be a symmetric square root.',
     'ell_R_star': 'Working-scale objective; only compare h values for the same response, cohort and nuisance design.'},
    'Working response and RSS are dimensionless; determinant constants depend on the declared design coordinates. h is dimensionless.',
    ['Positive covariance eigenvalues and nonzero nuisance-adjusted response variation.', 'The response-derived scale is held fixed during the h search.', 'Boundary/flatness and refinement status are diagnostics, not empirical calibration or full variance-component identification.'],
    [LMM, QR], ['engine.py:_response_working_values', 'engine.py:_search_null_reml', 'engine.py:_covariance_context'])

GLS = _record('partial_gls',
    r'r_j=M Wg_j,\ z=MWy^*,\ I_j=r_j^Tr_j,\ \widehat\beta_{jt}=a\frac{r_j^Tz}{I_j},\ SSE_j^*=\|z-r_j\widehat\beta_{jt}/a\|^2,\ s_{jt}=a\sqrt{\frac{SSE_j^*}{(n-p-1)I_j}}',
    'Partial regression uses exactly the same whitened nuisance residual space for genotype and phenotype. Residual sums of squares are evaluated from residual vectors rather than subtracting fitted energies.',
    {'W,Q,M': 'Frozen cohort whitening, QR basis of WD, and M=I−QQ^T.',
     'y_star,a': 'Dimensionless response and positive original-unit scale defined by the null context.',
     'r_j,z,I_j': 'Residualized whitened genotype, response, and conditional genotype information.',
     'beta_hat_jt,s_jt': 'Raw adjusted slope and its estimated sampling standard error, before favorable-direction orientation or Bayesian shrinkage.',
     'n,p,nu': 'Observed material count, nuisance-design rank, and full-model residual df nu=n−p−1. Numerical nonestimability and near-zero residual variation produce unavailable results. Nonzero effects or positive SEs outside original-unit binary64 range have a separate unavailable range status; they do not become exact zero or abort other estimable patterns.'},
    'beta_hat and s have U_t per genotype unit; I_j has squared genotype units; SSE_j* is dimensionless.',
    ['Same rows and covariance for null and full fit; complete observed genotype at tested pattern.', 'Positive conditional information, positive full-model residual variance and residual degrees of freedom.', 'Estimating h from the same response makes covariance-fixed standard errors a plug-in approximation.'],
    [LMM, QR], ['engine.py:_covariance_context', 'engine.py:_scan_context', 'engine.py:run_analysis'])

PREFERENCE = _record('reference_test',
    r'T_{jt}=\widehat\beta_{jt}/s_{jt},\quad P_{jt}=2\Pr(t_{n-p-1}\ge|T_{jt}|),\quad P_j^*=P_j\ \mathrm{if\ available},\ 1\ \mathrm{otherwise},\quad q^{(c)}_{(i)}=\min\{1,\min_{k\ge i}m c_mP^*_{(k)}/k\}',
    'Two-sided t-reference P values accompany the association. Planned per-trait BH and BY include every input unique genotype pattern, retaining failed fits with adjustment-only P=1. Legacy q_value remains the estimable-only BH reference for compatibility; none of these columns is a posterior.',
    {'T_jt,P_jt': 'Coefficient t statistic and upper-tail reference probability.',
     'm,i,k': 'All input unique genotype patterns fixed before outcome QC for one trait, and their effective-P sorted positions; genotype aliases count once.',
     'P_j_star': 'Raw P when available; otherwise one only during adjustment. Unavailable original and adjusted P fields remain null.',
     'c_m': 'One for q_value_bh_planned; harmonic sum from r=1 to m of 1/r for q_value_by.',
     'q_value': 'Legacy estimable-only BH over finite successful patterns, separate from the new full-planned-family columns and posterior local false-sign probability.',
     'log_q_value_bh_planned,log_q_value_by': 'Natural logarithms of the full-family adjusted probabilities, computed directly by sorted log-P sums and reverse minima; extreme positive probabilities are not tied as exact zeros.'},
    'Statistics, probabilities and df are dimensionless.',
    ['Exact t reference needs a correct fixed covariance shape, Gaussian residuals and prespecified design; fitted null h gives approximation.', 'BY permits arbitrary dependence given valid marginal P values; it cannot repair an invalid sampling model. BH additionally requires independence/PRDS including failure mechanisms, which is not automatically established.', 'These are separate per-trait families, not a correction for searching traits, models, prior settings or selected input panels; use the hypothesis-family module for a declared cross-analysis family.'],
    [LMM, BH, BY], ['engine.py:_bh', 'engine.py:_planned_pattern_multiplicity', 'functional_evidence.py:adjust_log_pvalues', 'engine.py:run_analysis'])

STUDENT_LOG = _record('student_log_tail',
    r'P=I_x(a,1/2),\quad a=\nu/2,\ x=\nu/(\nu+T^2),\quad\log P=a\log x-\log a-\log B(a,1/2)+\log{}_2F_1(a,1/2;a+1;x)',
    'Two-sided Student probabilities use the regularized incomplete-beta identity. When SciPy returns an underflowed probability tail, the existing log-tail helper evaluates its hypergeometric representation without first forming the tiny probability or an overflowing squared t statistic.',
    {'T,nu': 'Raw adjusted beta divided by positive SE and full-marker residual df n−p−1.',
     'x,a,B,I_x': 'Incomplete-beta argument and positive shape, beta function and regularized incomplete beta. log x is computed as −logaddexp(0,2[log|beta|−log(SE)]−log nu).',
     'log_p_value,minus_log10_p': 'Finite natural log probability and −log(P)/log(10), retained even below binary64 probability range.',
     'p_value_status,p_value_scientific': 'Numeric-zero underflow is explicitly labeled below_binary64_range and paired with a positive mantissa/exponent string derived from log P; a finite t statistic does not imply exact P=0.',
     'q_log_fields': 'The same finite log representation drives estimable-only and full planned BH/BY; unavailable tests use log(1)=0 only in the family adjustment.'},
    'All probabilities, logs, t statistics and df are dimensionless; scientific strings encode the log-derived positive probability rather than arbitrary-precision arithmetic.',
    ['This improves numerical range without changing the Student reference assumptions or correcting misspecified covariance.', 'The hypergeometric formula is the existing helper fallback; moderate tails use SciPy. Finite original beta/SE and positive finite df are required.', 'An unavailable fit keeps null raw/log probability fields and cannot become a zero-P discovery.'],
    ['https://dlmf.nist.gov/8.17.E7', 'https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.t.html'],
    ['engine.py:_student_reference_probability', 'engine.py:_log_probability_fields', 'joint_hyperprior.py:_student_log_small_tail'])

RAW_REFERENCE = _record('raw_projection_reference_interval',
    r'v_j=M_{W_0D}W_0g_j,\ q_j=v_j^Tv_j,\ \theta_j^X=v_j^TW_0\mu/q_j,\ A_j=[W_0D,W_0g_j],\ \nu=n-\operatorname{rank}(A_j),\ \widehat s_j^2=\|M_{A_j}W_0y\|^2/(\nu q_j),\quad I_j=[\widehat\beta_j-t_{\nu,1-\alpha_R/2}\widehat s_j,\widehat\beta_j+t_{\nu,1-\alpha_R/2}\widehat s_j]',
    'A raw-coefficient pointwise frequentist reference is reported beside the fitted-mixture posterior. Under fixed admitted design and iid Gaussian homoscedastic errors it covers the fixed-design projection of any conditional mean at least at the stated level; the full mean need not lie in the one-marker model.',
    {'D,g_j,v_j,q_j':'Full-rank nuisance design, tested genotype, nuisance-residualized whitened genotype and positive information.',
     'W_0':'Identity without kinship; otherwise whitening from the fitted null covariance shape. The fitted-shape weighted target is a working target and does not inherit the iid coverage proof.',
     'mu,theta_j_X':'Arbitrary fixed conditional mean vector and its one-marker projection after nuisance adjustment; not necessarily a joint-model coefficient or causal effect.',
     'nu,s_hat_j':'Full-marker residual degrees of freedom n−p−1 and the existing raw SE, retaining omitted deterministic mean in its residual.',
     'alpha_R':'One minus reference_confidence_level, default level .95 and allowed (0,1); independently configured from posterior credible_mass.',
     'I_j':'Endpoints are in original beta units, before lower/higher favorable orientation. They do not overwrite benefit_q05/q95, posterior means or risk.'},
    'Endpoints, beta and SE have phenotype units per genotype unit; confidence level, t statistic and df are dimensionless.',
    ['The admitted material set, marker and nuisance design, including missingness/sample inclusion and preprocessing, must be independent of the evaluated errors. Complete-case computation alone does not verify this.',
     'Independent Gaussian errors with common positive variance, fixed admitted design and positive rank/information/df. The guarantee is pointwise; outcome selection, related errors, heteroscedasticity and simultaneous searches need different reasoning.',
     'For estimated same-outcome null-REML covariance, the output is a covariance-plugin reference with no exact or conservative coverage guarantee asserted.',
     'Endpoint arithmetic retains nonzero values outside binary64 as unavailable with sign/log/range; it never converts them to exact zeros.'],
    ['https://doi.org/10.1017/S0305004100016595','https://doi.org/10.1002/sta4.398',
     'https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.t.html'],
    ['engine.py:_scan_context','engine.py:_raw_reference_interval','engine.py:run_analysis'])

RAW_REFERENCE_COVERAGE = _record('raw_projection_reference_coverage',
    r'Z=(\widehat\beta_j-\theta_j^X)\sqrt{q_j}/\sigma\sim N(0,1),\quad W=RSS_j/\sigma^2\sim\chi^2_\nu(\lambda),\quad\lambda=\|M_{[D,g_j]}\mu\|^2/\sigma^2,\quad Z\perp W,\quad\Pr\{|Z|\le t_{\nu,1-\alpha_R/2}\sqrt{W/\nu}\}\ge1-\alpha_R',
    'Gaussian orthogonal projections give independent coefficient noise and residual quadratic form. The noncentral chi-square is a Poisson mixture with degrees nu+2K, K~Poisson(lambda/2), hence stochastically no smaller than central chi-square nu. The interval coverage is therefore at least nominal, with equality for lambda=0.',
    {'Z,W':'Standardized coefficient noise and residual quadratic form, conditional on the admitted fixed design.',
     'lambda':'Noncentrality of omitted fixed mean; this is a theoretical quantity, not estimated or used as a tuning parameter.',
     'K':'Poisson auxiliary variable in the mathematical proof, unrelated to the user kinship matrix.',
     'coverage':'Repeated-sampling coverage of theta_j^X under the stated iid Gaussian error model, not a posterior probability that the realized interval contains truth.'},
    'Z, W, noncentrality, degrees of freedom and coverage probabilities are dimensionless.',
    ['v_j lies in col([D,g_j]), so its Gaussian error projection is independent of the residual projection onto the orthogonal complement.',
     'This result does not apply automatically after estimating a covariance shape from the same outcome, outcome-driven selection or informative missingness.',
     'It does not establish frequentist calibration of EB/mash intervals, identify causal genes, or provide simultaneous confidence bands.'],
    ['https://doi.org/10.1017/S0305004100016595','https://doi.org/10.1002/sta4.398'],
    ['engine.py:_raw_reference_interval','engine.py:run_analysis'])

SVALUE_LIST = _record('list_svalue',
    r's_k=\frac{1}{k}\sum_{i\le k}\operatorname{lfsr}_{(i)},\quad k^*=\max\{k:s_k\le\alpha\}',
    'Trait-level list summary. Estimable rows are sorted by lfsr ascending; the s-value of the first k rows is the running mean of their lfsr. The reported count is the largest list whose mean lfsr is at most the declared alpha. The count is a statement about the list, not about each row.',
    {'lfsr_(i)': 'Posterior local false-sign probability of the i-th row in ascending order, from the fitted mixture.',
     'k': 'List length, 1 to the number of estimable rows of the trait.',
     's_k': 'Estimated false-sign proportion of the first k rows (Stephens 2017 s-value of the list).',
     'alpha': 'Declared list threshold. The software default 0.05 is a convention, not a value from the paper.'},
    'lfsr and alpha are dimensionless probabilities; the count is a number of rows.',
    ['The estimand is the expected false-sign proportion of the reported list under the fitted model. It is not a per-row error rate and not a frequentist FDR estimate.', 'Inherits the ASH posterior assumptions: plug-in prior, fixed standard errors, and LD composite likelihood. Rows are estimable pattern-trait pairs; non-estimable pairs are counted separately.'],
    [ASH, 'https://doi.org/10.1093/biostatistics/kxw041'], ['engine.py:svalue_passing_count', 'engine.py:run_analysis'])

EB_GRID = _record('eb_fixed_grid',
    r'\widehat\beta_j\mid\beta_j\sim N(\beta_j,s_j^2),\quad g(\beta)=\sum_{k=0}^{K-1}\pi_kN(0,\tau_k^2),\quad\tau_0=0',
    'Single-trait zero-centered normal-mixture empirical Bayes with an exact zero atom: the normal-component version of the unimodal prior of Stephens (2017). The scale grid is fixed during weight fitting; the default grid endpoints are derived once from the supplied estimable panel, not a biological prior constant.',
    {'j,K,k': 'Unique estimable pattern in one trait, component count and component index.',
     'beta_hat_j,s_j': 'Raw adjusted association estimate and positive estimated SE, treated as fixed Gaussian summary observations; finite df/SE estimation uncertainty is not integrated.',
     'pi_k,tau_k': 'Nonnegative weights summing to one and effect-unit prior SDs. tau=0 denotes a point mass at zero.',
     'default_grid': 'K=eb_grid_size (default 30, allowed 8–100); K−1 geometric positive SDs from min(s)/10 to 2 max(max|beta_hat|, max s), plus zero. This is ORYVIA\'s rule; ashr\'s automatic grid instead runs from min(s)/10 to 2 sqrt(max(beta_hat^2 − s^2)) in factors of sqrt(2).',
     'prior_sd_grid': 'User-supplied finite nonnegative effect-unit SD vector containing zero and at least one positive value; sorted/deduplicated, replacing the default grid.'},
    'beta, beta_hat, s and tau share the trait slope unit; weights and K are dimensionless.',
    ['Effects are a priori exchangeable within one trait and follow a symmetric unimodal distribution centered at zero (Stephens 2017 unimodal assumption), approximated by the fixed grid.', 'This Python implementation does not call ashr and does not learn cross-trait covariance. With the same grid it reproduces ashr(mixcompdist = "normal", pointmass = TRUE) under the matching prior setting; default settings of the two programs use different grids and ashr defaults to uniform rather than normal components.', 'A preselected input panel changes prior learning. Pattern deduplication does not remove LD or other dependence.', 'No uncertainty is integrated over the data-derived grid, SEs or learned weights.'],
    [ASH], ['engine.py:_mixture_fit', 'engine.py:run_analysis'])

EB_LOSS = _record('eb_composite_loss',
    r'\widehat\pi=\arg\max_{\pi_k\ge0,\,\sum_k\pi_k=1}\left[\sum_{j=1}^{J}\log\sum_k\pi_k\phi(\widehat\beta_j;0,s_j^2+\tau_k^2)+(\lambda_0-1)\log\pi_0\right],\quad\lambda_0=10\ (\mathrm{nullbiased,\ default}),\ \lambda_0=1\ (\mathrm{uniform})',
    'For one trait the mixture weights maximize the marginal composite likelihood plus the null-biased penalty of Stephens (2017, section 2.2 and Supplementary equation S.2.5). The penalty equals the log density of a Dirichlet(lambda_0, 1, ..., 1) prior on pi, so the default estimate is that posterior mode. It pushes pi_0 as high as the data allow, so that pi_0, lfdr and lfsr err on the conservative side. eb_mixture_prior = "uniform" removes the penalty (maximum likelihood). EM, constrained SLSQP and pairwise vertex exchange all optimize the same objective; the penalty enters each of them as one pseudo-observation of weight lambda_0 − 1 whose likelihood is one for the zero atom and zero otherwise, as in ashr\'s mixSQP interface.',
    {'J,phi': 'Number of admitted unique patterns and univariate normal density.',
     'pi,tau,s,beta_hat': 'Mixture weights, fixed SD grid, fixed estimated sampling SE and raw association estimates.',
     'lambda_0': 'eb_null_weight; default 10 (the ashr default nullweight). Only the zero component is penalized; all other components have Dirichlet parameter 1. Values below 1 are rejected.',
     'numerical_scale': 'a_E=max(max|beta_hat|,max s); beta/s/tau divided by a_E before fitting. Per-row maximum log density is subtracted; offsets do not depend on pi. The penalty is unit-free.',
     'optimizer_controls': 'eb_max_iter limits EM. SLSQP has up to 500 iterations and vertex exchange has up to min(500, eb_max_iter) steps. eb_tol sets the EM relative stopping rule and the final numerical gap target. The 1e−300 denominator guard applies to the EM/SLSQP warm start. The result reports em_iterations, em_stopped_by (relative_tolerance or max_iter), polish_accepted, vertex_exchange_steps and final_optimality_gap separately.'},
    'Working objective is dimensionless; original density log likelihood differs by −J log(a_E), so objective values are comparable only in matching units and data. log_likelihood is always the unpenalized value; penalized_log_likelihood adds (lambda_0 − 1) log pi_0.',
    ['The fitted grid and supplied summary observations remain fixed while pi is optimized.', 'The penalized simplex objective is concave in the weights. The convergence flag alone does not establish scientific calibration or integrate prior-learning uncertainty.', 'The penalty is a deliberate conservative bias toward the null; Stephens (2017) reports that it can over-shrink and lower credible-bound coverage when true effects are concentrated very near zero ("spiky" alternatives).', 'There is no ridge, t likelihood or independent-trait replication in this Python path.'],
    [ASH, 'https://docs.scipy.org/doc/scipy/reference/optimize.minimize-slsqp.html', 'https://doi.org/10.1093/biomet/76.2.375'], ['engine.py:_mixture_fit', 'engine.py:_eb_mixture_prior', 'mixture_optimality.py:refine_weights'])

EB_OPTIMALITY = _record('fixed_grid_optimality_gap',
    r'f(\pi)=W^{-1}\Big[\sum_j\log\sum_k\pi_k L_{jk}+(\lambda_0-1)\log\pi_0\Big],\quad W=J+\lambda_0-1,\quad d_k=W^{-1}\Big[\sum_j\frac{L_{jk}}{\sum_l\pi_lL_{jl}}+\frac{(\lambda_0-1)\mathbf 1\{k=0\}}{\pi_0}\Big],\quad 0\le f^*-f(\pi)\le\max_k d_k-\pi^Td',
    'Concavity on the probability simplex bounds the remaining improvement of the fitted objective (penalized by default, unpenalized when lambda_0=1) in exact arithmetic: the tangent-plane upper bound f(pi*) <= f(pi) + grad f(pi)^T (pi* - pi) is maximized at a simplex vertex (the Frank–Wolfe gap), and it vanishes exactly at the Karush–Kuhn–Tucker point used by mixSQP (Kim et al. 2020). The identity pi^T d = 1 is checked numerically. Runtime evaluation uses all components, including zero-weight components, in log space without a positive density floor. The floating-point residual is a numerical diagnostic, not an interval-arithmetic certificate.',
    {'J,L_jk': 'Number of admitted unique patterns and fixed component likelihood at each pattern.',
     'lambda_0,W': 'Null weight of the fitted objective and the total row weight; with the default penalty the zero atom carries one pseudo-row of weight lambda_0 − 1.',
     'pi': 'Returned fitted weights; only a roundoff-sized sum discrepancy is normalized in a diagnostic copy, with the adjustment reported.',
     'd_k': 'Gradient of the fitted objective per unit row weight, including inactive mixture components.',
     'f*': 'Maximum of this finite fixed-grid objective, not the best distribution over all possible prior families.',
     'raw_gap,nonnegative_gap': 'Saved raw residual and max(raw_gap,0) display convention; final_optimality_gap repeats nonnegative_gap at the top level. There is no newly invented significance or biological threshold.',
     'vertex_exchange': 'Move mass from the occupied component with the smallest gradient to the component with the largest gradient (a vertex-exchange step in the sense of Böhning 1989). Once per grid sweep, solve jointly for a Newton direction on the occupied simplex face. Each accepted direction uses a feasible one-dimensional search on the same objective.',
     'optimizer_floor': 'The recorded count assesses the warm-start denominator guard at the final weights. The independent final measurement uses unfloored log densities.'},
    'Dimensionless log-density difference per unit row weight (per admitted pattern when lambda_0=1); invariant to positive scaling of individual likelihood rows.',
    ['Simplex weights and strictly positive fitted row densities are required; with the penalty this includes pi_0 > 0.', 'The exact bound does not certify binary64 arithmetic, prior-grid adequacy, estimated SEs, effect calibration or biological meaning.', 'Unrepresentable gradients/log-density differences produce an unavailable diagnostic with a reason, never a fabricated zero gap.', 'The current convergence flag requires a completed optimization step or warm-start stop and a log-domain numerical gap at most eb_tol. Older saved results declare their own convergence criterion.'],
    ['https://doi.org/10.1080/10618600.2019.1689985', 'https://stephenslab.github.io/mixsqp/reference/mixsqp.html', 'https://doi.org/10.1093/biomet/76.2.375'],
    ['mixture_optimality.py:fixed_grid_optimality', 'engine.py:_mixture_fit'])

EB_POST = _record('eb_conditional_posterior',
    r'w_{jk}=\frac{\pi_k\phi(\widehat\beta_j;0,s_j^2+\tau_k^2)}{\sum_l\pi_l\phi(\widehat\beta_j;0,s_j^2+\tau_l^2)},\quad b_{jk}=\frac{\tau_k^2}{s_j^2+\tau_k^2}\widehat\beta_j,\quad v_{jk}=\frac{\tau_k^2s_j^2}{s_j^2+\tau_k^2}',
    'Gaussian conjugate components yield the full fitted mixture posterior. tau=0 remains an exact atom b=v=0; no effect threshold replaces the mixture.',
    {'w_jk': 'Posterior responsibility conditional on fitted pi and the chosen grid.', 'b_jk,v_jk': 'Component raw-effect mean and variance; exported SD is sqrt(v_jk).', 'l': 'Mixture normalization index, not an LD block.', 'pi_k,tau_k,s_j,beta_hat_j': 'Learned weight, fixed prior SD, estimated sampling SE and raw effect for this trait.'},
    'b has slope units; v has squared slope units; w is dimensionless.',
    ['Gaussian fixed-SE summary likelihood and fitted empirical-Bayes prior.', 'Posterior uncertainty is conditional, not full uncertainty in prior weights, covariance, SE or input selection.', 'Positive-weight nonzero component moments outside binary64 representation are rejected explicitly; any unit rescaling must apply consistently to effects, SEs and prior SDs. An arithmetic underflow is not an additional zero-effect atom.'],
    [ASH], ['engine.py:_mixture_fit'])

MASH_POST = _record('mash_conditional_posterior',
    r'S_j=D_{s_j}R_jD_{s_j},\quad\widehat{\boldsymbol\beta}_j\mid\boldsymbol\beta_j\sim N(\boldsymbol\beta_j,S_j),\quad\boldsymbol\beta_j\sim\sum_k\pi_kN(0,\Sigma_k),\quad b_{jk}=\Sigma_k(S_j+\Sigma_k)^{-1}\widehat{\boldsymbol\beta}_j,\quad C_{jk}=\Sigma_k-\Sigma_k(S_j+\Sigma_k)^{-1}\Sigma_k',
    'Native mash uses a sampling-error covariance distinct from the fitted prior-effect covariance. Python reconstructs saved fitted-prior Gaussian components and compares recovered marginal means/SD/LFSR against native output. For incomplete effect rows, only the observed-trait marginal block is recovered; missing-trait effects are not invented.',
    {'j,k': 'Unique pattern and positive-weight fitted native mixture component.',
     'D_sj,R_j,S_j': 'Diagonal estimated sampling SEs, sampling-error correlation (native field V or supplied V_by_effect), and observation covariance. R is dimensionless and positive definite.',
     'Sigma_k': 'Saved fitted prior covariance (native field covariances); combines native scale grid squared and Ulist shape, including an optional all-zero covariance component. It is not R_j.',
     'b_jk,C_jk': 'Raw-effect posterior component mean and covariance. Code evaluates C as Sigma_k(S_j+Sigma_k)^−1 S_j and symmetrizes its marginal diagonal for numerical stability.',
     'w_jk': 'Weights proportional to pi_k times the multivariate zero-mean normal density of beta_hat_j with covariance S_j+Sigma_k, normalized by logsumexp.',
     'observed_block': 'All vectors and matrices in these formulas are restricted to traits with finite beta_hat and positive finite SE for that pattern.'},
    'Each coordinate follows its trait slope unit; covariance entry (t,u) has the product of slope units U_t U_u per genotype-unit squared. Correlations/mixture weights are dimensionless.',
    ['Native alpha=0 exchangeable-effects and df=Inf Gaussian likelihood, with fixed estimated SE/error correlation; finite-df sampling uncertainty is not integrated.', 'SIMPLE/EM use a declared common-error-correlation design condition or an explicitly declared approximation; SUPPLIED_V uses aligned effect-specific supplied correlations.', 'Native mashr prior fitting uses its own declared/default null-biased policy and covariance grid; it is not the Python single-trait fixed-grid optimizer. Fitted prior/covariance uncertainty is not integrated.', 'Exact conditional replay is an arithmetic check, not proof of optimizer convergence, true covariance, causal inference or general calibration.'],
    [MASH, MASH_DATA, MASH_FIT], ['mash_bridge.py:run_mash', 'engine.py:_native_mash_recovery', 'mash_sampling_design.py:sampling_design_audit'])
MASH_POST['native_source_files'] = ['mash_adapter.R']

SUMMARY = _record('mixture_summary',
    r'\bar b=\sum_kw_kb_k,\quad\operatorname{Var}(B\mid\mathcal D)=\sum_kw_k\{v_k+(b_k-\bar b)^2\},\quad Q(u)=\inf\{x:F_B(x)\ge u\}',
    'Each fitted mixture is summarized by total variance and generalized mixture quantiles, including its point masses. Equal-tailed limits use lower and direct upper-tail inversion rather than rounding 1−tiny_tail to one.',
    {'w_k,b_k,v_k': 'Component probabilities, favorable-oriented means and component variances for one fitted model and pattern-trait marginal.', 'B,D': 'Favorable-oriented latent effect and the admitted summary data, conditional on fitted prior/error parameters.', 'F_B,Q,u': 'Mixture CDF, its generalized inverse and a probability in (0,1). At a zero-variance component the CDF uses an indicator atom.', 'credible_mass': 'User display convention c in (0.5,1); endpoints correspond to (1−c)/2 and 1−(1−c)/2. Field names q05/q95 are historical labels; actual probabilities are exported.'},
    'Mean, SD and quantiles have slope units; variance squared slope units; c/u/weights are dimensionless.',
    ['Within one saved/fitted mixture, not across dependent settings.', 'Intervals are conditional posterior intervals, not prediction intervals, frequentist coverage certificates or simultaneous bands.', 'Total variance includes within-component and between-component terms.'],
    [ASH, MASH_DATA], ['engine.py:run_analysis', 'engine.py:mixture_quantile', 'posterior_numeric.py:gaussian_mixture_tail_quantile', 'mash_bridge.py:mixture_summary'])

ORIENTATION = _record('favorable_orientation',
    r'B_{jt}=d_t\beta_{jt},\quad d_t\in\{-1,+1\},\quad\operatorname{risk}=\Pr(B_{jt}\le\delta_t\mid\mathcal D),\quad\Pr(\mathrm{benefit})=\Pr(B_{jt}>\delta_t\mid\mathcal D),\quad\mathrm{lfsr}=\min\{\Pr(B\le0),\Pr(B\ge0)\}',
    'Favorable direction is explicitly lower (−1) or higher (+1). The nonnegative effect-unit threshold delta is a user declaration; delta=0 asks only for direction. Exact zero mass is retained in inclusive sign-error events.',
    {'d_t,delta_t': 'Declared trait orientation and nonnegative practical-effect threshold, not parameters learned by maximizing discoveries.', 'B_jt': 'Favorable-oriented effect; component means change sign while component variances do not.', 'risk,Pr(benefit)': 'Complementary threshold events evaluated with direct CDF/survival functions, not an arbitrary combined score.', 'lfsr': 'Local posterior false-sign probability conditional on the fitted mixture; at zero atoms both inclusive events contain the atom.'},
    'B and delta share slope units; signs and probabilities are dimensionless.',
    ['Favorable direction and threshold need scientific interpretation supplied by the user.', 'Posterior probability is not an experimental guarantee, causal probability or BH-adjusted P value.', 'Reorienting a trait does not produce a new independent analysis.'],
    [ASH], ['engine.py:run_analysis', 'engine.py:mixture_cdf', 'engine.py:mixture_sf', 'mash_bridge.py:mixture_summary'])

ENVELOPE = _record('mash_setting_envelope',
    r'\mu_{env}=\min_{a\in\{SIMPLE,EM\}}\mu_a,\quad L_{env}=\min_aL_a,\quad U_{env}=\max_aU_a,\quad r_{env}=\max_ar_a',
    'With native SIMPLE and EM, displayed conservative summaries are a sensitivity envelope across dependent error-correlation settings, not a third pooled posterior. SUPPLIED_V instead has one fitted posterior.',
    {'a': 'Native fitted error-correlation setting on the same input.', 'mu_a,L_a,U_a,r_a': 'Its favorable mean, lower/upper equal-tail quantiles and threshold risk.', 'env': 'Reporting envelope index only; it is unrelated to a biological G×E environment.'},
    'Mean/limits share the trait slope unit; risk is dimensionless.',
    ['Both expected native settings must be recovered for an admitted pattern-trait.', 'No independence multiplication, Bayesian model averaging or posterior SD is inferred for the envelope.', 'A supplied-V run must not be described as a SIMPLE/EM replication.'],
    [MASH, 'https://stephenslab.github.io/mashr/articles/intro_correlations.html'], ['engine.py:_native_mash_recovery'])

LOO = _record('fixed_covariance_material_deletion',
    r'A=[D,g_j],\ P=V^{-1},\ Q_A=P-PA(A^TPA)^{-1}A^TP,\ \widehat\eta_{-i}=\widehat\eta-\frac{(A^TPA)^{-1}A^TPe_i\,(P r)_i}{(Q_A)_{ii}},\quad r=y-A\widehat\eta',
    'Case deletion removes one original material and its covariance row/column while holding the full-fit covariance shape fixed. The reported marker coefficient is the last element of eta. QR coefficient maps and projected whitening-column norms evaluate this identity without an inverse Gram calculation.',
    {'A,D,g_j': 'Full admitted nuisance-plus-marker design, nuisance design and genotype pattern.', 'V,P,Q_A': 'Frozen full-fit observation covariance shape, its precision and nuisance-plus-marker residual precision.', 'eta_hat,r,e_i': 'Full GLS coefficient vector, original-unit residual vector and ith coordinate basis vector.', 'eta_hat_-i': 'GLS coefficients using A_-i, y_-i and covariance principal submatrix V_-i,-i with no covariance re-estimation.', 'i': 'Original observed material, not one whitened pseudo-observation.'},
    'Coefficient changes retain their corresponding effect units; V/P are covariance-shape coordinates and Q_A has inverse-shape units.',
    ['Full and deleted designs must remain estimable; numerical zero residual-precision diagonals yield unavailable deletions.', 'Only the configured selected top patterns or all patterns are checked; unchecked stability is not zero.', 'This deletion diagnostic does not refit the EB/mash prior, reselect candidates, re-estimate h or provide out-of-sample performance.'],
    [DELETE, QR], ['engine.py:fixed_covariance_loo', 'association_robustness.py:_qr_fit_geometry', 'association_robustness.py:_material_projection_diagonal'])


FIXED_EFFECT_ENVELOPE = _record('fixed_effect_interval_envelope',
    r'r=\max(m-L,U-m),\quad I_{sym}=[m-r,m+r],\quad I_{hull}=[\min(m,L),\max(m,U)]',
    'Both intervals contain the original pointwise sampling interval and the reported shrinkage center. The first is shortest among intervals symmetric about that center, the second is shortest among all enclosing intervals.',
    {'L,U':'Ordered finite original-coefficient Student reference endpoints.',
     'm':'Reported shrinkage estimate in original coefficient orientation. For the native SIMPLE/EM sensitivity summary this is the existing reported summary on that scale.',
     'r':'Smallest radius about m that reaches both reference endpoints.'},
    'All endpoints, radius and m have phenotype units per genotype unit. The relative width is dimensionless.',
    ['Containment holds for every fitted center, even when it uses the same data.',
     'Pointwise coverage is inherited from the underlying reference, under its assumptions. An estimated kinship covariance supplies a plug-in reference only.',
     'Selection or simultaneous guarantees require a corresponding reference. An enclosing interval does not recalibrate the posterior.',
     'Unrepresentable endpoints or an unavailable reference or center yield no interval.'],
    [ASH, 'https://doi.org/10.1093/biomet/asy009'], ['engine.py:_raw_reference_interval','engine.py:_fixed_effect_interval'])


FAMILY_REFERENCE = _record('simultaneous_projection_reference',
    r'\alpha=1-c,\;q_j=t_{\nu_j}^{-1}(1-\alpha/(2M)),\;I_j=[\hat b_j-q_j s_j,\hat b_j+q_j s_j],\quad P(\exists j:b_j\notin I_j)\le\sum_{j=1}^M\alpha/M=\alpha',
    'Simultaneous Bonferroni reference for a family fixed before inspecting outcomes. The bound permits arbitrary dependence between tested projections.',
    {'M':'Unique genotype patterns in one trait, or unique patterns times all supplied traits. Unestimable planned rows retain their error allocation. Duplicate genotype columns share a target.',
     'b_j, b_hat_j, s_j':'Fixed-design marginal projection, fitted coefficient and its ordinary full-marker residual standard error on original phenotype/genotype units.',
     'c, nu_j':'Requested family confidence level and residual degrees of freedom for row j.'},
    'Intervals have phenotype units per genotype unit. Tail probabilities and family confidence are dimensionless.',
    ['Within-trait families protect one prespecified trait at a time. Use whole_analysis for selection across traits.',
     'Use an outcome-independent design, masks and candidate family, with independent homoscedastic Gaussian errors across subjects for each trait. True means may lie outside individual marker spans; the usual projection reference is then conservative.',
     'No interval is asserted for an unestimable coefficient. With estimated kinship covariance output is a plug-in sensitivity reference without a finite-sample guarantee.',
     'The coverage event includes arbitrary reported subsets of this family, unconditionally. It does not confer conditional-on-selection coverage, change EB posterior mass or identify causal effects.'],
    ['https://doi.org/10.1080/01621459.1961.10482090'], ['engine.py:_raw_reference_interval','engine.py:run_analysis'])


# What each record estimates, and whether the calculation is an established
# method or an ORYVIA construction resting on cited results. Every record must
# have an entry; tests enforce this.
SCOPE = {
    'observed_pattern': ('None by itself: defines the analysed unit, one unique observed genotype pattern within one trait cohort.',
                         'ORYVIA data-handling convention; not a statistical estimator.'),
    'null_covariance': ('Nuisance covariance-mixture parameter h of the null phenotype model; not heritability or a causal quantity.',
                        'Established: null-model variance-component fit reused across markers, as in EMMAX/P3D (Kang et al. 2010).'),
    'ols_null': ('Covariate-adjusted linear-projection slope of the trait on the genotype pattern, per genotype unit.',
                 'Established ordinary least squares.'),
    'null_reml_loss': ('The covariance ratio h maximizing the profile restricted likelihood of the null model.',
                       'Established profile REML as used by EMMAX (Kang et al. 2010); ORYVIA adds QR-based evaluation and a recorded grid/bracket search.'),
    'partial_gls': ('Fixed-design GLS projection coefficient of the trait on one genotype pattern given the nuisance design and the frozen covariance shape, with its sampling SE.',
                    'Established partial (Frisch–Waugh–Lovell) regression in whitened coordinates with null-fixed covariance (Kang et al. 2010).'),
    'reference_test': ('Two-sided test of zero projection coefficient and its per-trait BH/BY adjusted values over the planned pattern family.',
                       'Established: Student t reference, Benjamini–Hochberg (1995) and Benjamini–Yekutieli (2001).'),
    'student_log_tail': ('The same two-sided t probability, represented on the log scale beyond binary64 range.',
                         'Established identity (DLMF 8.17.7) for the regularized incomplete beta function.'),
    'raw_projection_reference_interval': ('Fixed-design one-marker projection theta_j^X of the conditional mean (not a joint-model or causal coefficient).',
                                          'Established Student t interval; ORYVIA states the projection-target interpretation.'),
    'raw_projection_reference_coverage': ('Repeated-sampling coverage of theta_j^X by the reference interval under iid Gaussian errors.',
                                          'ORYVIA derivation (not claimed as a new result) from Gaussian projection independence and the Poisson-mixture form of the noncentral chi-square (Jones and Marchand 2021).'),
    'list_svalue': ('Trait-level list summary: the expected false-sign proportion of the reported list under the fitted model; a statement about the list, not about each row.',
                    'Established: the s-value of a list is the running mean of lfsr (Stephens 2017, https://doi.org/10.1093/biostatistics/kxw041). The 0.05 default is a software convention.'),
    'eb_fixed_grid': ('The distribution g of true marker effects within one trait, approximated by a zero atom plus normal components on a fixed SD grid.',
                      'Established model: normal-mixture adaptive shrinkage of Stephens (2017); the default grid rule is ORYVIA\'s own.'),
    'eb_composite_loss': ('Mixture weights pi: by default the posterior mode under the null-biased Dirichlet(10, 1, ..., 1) prior (Stephens 2017); optionally the unpenalized marginal MLE.',
                          'Established objective (Stephens 2017; ashr prior="nullbiased"). The optimizer (EM, SLSQP, vertex exchange after Böhning 1989) is ORYVIA\'s own implementation, cross-checked against ashr/mixSQP on the same grid.'),
    'fixed_grid_optimality_gap': ('None: a numerical upper bound on how far the returned weights are from the optimum of the fitted fixed-grid objective.',
                                  'ORYVIA numerical diagnostic built on concavity and the simplex KKT conditions used by mixSQP (Kim et al. 2020) and vertex-exchange algorithms (Böhning 1989).'),
    'eb_conditional_posterior': ('Posterior distribution of each true effect beta_j given beta_hat_j, s_j and the fitted prior (plug-in empirical Bayes).',
                                 'Established normal–normal conjugacy within each mixture component (Stephens 2017).'),
    'mash_conditional_posterior': ('Posterior distribution of the multi-trait effect vector given the native mash fitted prior and error correlation.',
                                   'Established: native mashr (Urbut et al. 2019); ORYVIA only replays the conditional arithmetic.'),
    'mixture_summary': ('Posterior mean, SD and equal-tailed quantiles of one fitted mixture posterior.',
                        'Established mixture moments and generalized inverse CDF.'),
    'favorable_orientation': ('Posterior probabilities of the declared favorable direction, of exceeding delta, and the local false sign rate lfsr.',
                              'lfsr: Stephens (2017), section 2.3. Threshold probabilities are posterior tail probabilities of the same fitted model.'),
    'mash_setting_envelope': ('None: a reporting envelope across dependent SIMPLE and EM fits; not a posterior.',
                              'ORYVIA reporting convention for sensitivity across native settings.'),
    'fixed_covariance_material_deletion': ('GLS coefficient after deleting one material, holding the covariance shape fixed (influence diagnostic).',
                                           'Established case-deletion update (Sherman–Morrison rank-one inverse update); ORYVIA evaluates it with QR maps.'),
    'fixed_effect_interval_envelope': ('An interval containing both the pointwise reference interval and the reported shrinkage center.',
                                       'ORYVIA construction by elementary interval geometry; coverage is inherited from the reference interval only.'),
    'simultaneous_projection_reference': ('Simultaneous coverage of all projection coefficients in a prespecified family.',
                                          'Established Bonferroni (Dunn 1961) allocation of the error probability.'),
}
for _record_entry in (OBSERVED, NULL, OLS, REML, GLS, PREFERENCE, STUDENT_LOG, RAW_REFERENCE, RAW_REFERENCE_COVERAGE,
                      EB_GRID, EB_LOSS, EB_OPTIMALITY, EB_POST, SVALUE_LIST, MASH_POST, SUMMARY, ORIENTATION, ENVELOPE, LOO,
                      FIXED_EFFECT_ENVELOPE, FAMILY_REFERENCE):
    _record_entry['estimand'], _record_entry['provenance'] = SCOPE[_record_entry['id'][len('core.'):]]


def definitions(backend, *, kinship=None, stability=True, native_models=None, fixed_interval_mode='off', reference_interval_scope='pointwise'):
    """Return applicable records; omitted kinship exposes both documented paths.

    Runtime callers pass the actual selected covariance path and modules.
    A definition is method metadata, never evidence that a fit succeeded.
    """
    if backend not in ('single_trait_eb', 'mashr'):
        raise ValueError('Unknown core Bayesian backend')
    records = [OBSERVED]
    if kinship is not False:
        records.extend([NULL, REML])
    if kinship is not True:
        records.append(OLS)
    records.extend([GLS, PREFERENCE, STUDENT_LOG, RAW_REFERENCE])
    if reference_interval_scope in ('within_trait', 'whole_analysis'):
        records.append(FAMILY_REFERENCE)
    if fixed_interval_mode in ('centered', 'hull'):
        records.append(FIXED_EFFECT_ENVELOPE)
    if kinship is not True:
        records.append(RAW_REFERENCE_COVERAGE)
    if backend == 'single_trait_eb':
        records.extend([EB_GRID, EB_LOSS, EB_OPTIMALITY, EB_POST, SVALUE_LIST])
    else:
        records.append(MASH_POST)
    records.extend([SUMMARY, ORIENTATION])
    if backend == 'mashr' and native_models != ['SUPPLIED_V']:
        records.append(ENVELOPE)
    if stability:
        records.append(LOO)
    return copy.deepcopy(records)
