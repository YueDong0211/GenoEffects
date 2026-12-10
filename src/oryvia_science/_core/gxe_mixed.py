"""Gaussian long-table marker-by-environment analysis with frozen null REML.

Explicit observation-to-material incidence accommodates unbalanced replicates.
The association reference conditions on one covariance shape fitted without the
tested markers. This is a plug-in approximation, not a Kenward--Roger test.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
from numbers import Real
from pathlib import Path

import numpy as np
import scipy
from scipy import linalg, optimize, stats
from numeric_result import legacy_json_value as _plain

METHOD_ID = 'gxe_mixed'
SCHEMA = 'oryvia.gxe_mixed.v1'
LIMITS = {'max_observations': 600, 'max_materials': 500, 'max_markers': 256,
          'max_environments': 12, 'max_covariates': 16}
BOOTSTRAP_LIMITS = {'max_observations': 120, 'max_markers': 4, 'max_simulations': 3000}
RANDOM_EFFECTS = ('kinship', 'material', 'material_environment', 'block', 'kinship_environment')
PAYLOAD_KEYS = {'sample_ids', 'genotype', 'marker_ids', 'environment_order', 'records',
                'kinship', 'covariate_names', 'trait', 'unit', 'provenance', 'config'}
CONFIG_KEYS = {'mode', 'random_effects', 'variance_components', 'missing_policy',
               'confidence_level', 'max_iter', 'tolerance', 'max_variance_ratio',
               'min_materials_per_environment', 'bootstrap_replicates', 'bootstrap_seed',
               'bootstrap_tests', 'bootstrap_marker_ids'}
REFERENCES = [
    {'id': 'HalekohHojsgaard2014', 'title': 'Halekoh U, Højsgaard S (2014). A Kenward-Roger Approximation and Parametric Bootstrap Methods for Tests in Linear Mixed Models. Journal of Statistical Software 59(9).',
     'url': 'https://doi.org/10.18637/jss.v059.i09', 'supports': 'Parametric simulation under a constrained mixed-model null. This implementation calibrates its own frozen-null partial-F statistic by repeating marker-free REML; it does not implement pbkrtest or Kenward–Roger.'},
    {'id': 'Morris2019', 'title': 'Morris TP, White IR, Crowther MJ (2019). Using simulation studies to evaluate statistical methods. Statistics in Medicine 38:2074–2102.',
     'url': 'https://doi.org/10.1002/sim.8086', 'supports': 'Explicit data-generating model, estimand, failures and Monte Carlo uncertainty; simulation does not by itself establish empirical calibration.'},
    {'id': 'Buzkova2011', 'title': 'Bůžková P, Lumley T, Rice K (2011). Permutation and parametric bootstrap tests for gene–gene and gene–environment interactions. Annals of Human Genetics 75:36–45.',
     'url': 'https://doi.org/10.1111/j.1469-1809.2010.00572.x', 'supports': 'An interaction-null model retains the common main effect; ordinary label permutation does not generally preserve this null.'},
    {'id': 'PattersonThompson1971', 'title': 'Patterson HD, Thompson R (1971). Recovery of inter-block information when block sizes are unequal. Biometrika 58:545–554.',
     'url': 'https://doi.org/10.1093/biomet/58.3.545', 'supports': 'Restricted maximum likelihood for variance components and unequal block sizes.'},
    {'id': 'Kang2010', 'title': 'Kang HM et al. (2010). Variance component model to account for sample structure in genome-wide association studies. Nature Genetics 42:348–354.',
     'url': 'https://pmc.ncbi.nlm.nih.gov/articles/PMC3092069/', 'supports': 'Fit a marker-free covariance once, then use it for association. This module adds declared observation-level kernels; it is not EMMAX.'},
    {'id': 'Korte2012', 'title': 'Korte A et al. (2012). A mixed-model approach for genome-wide association studies of correlated traits in structured populations. Nature Genetics 44:1066–1071.',
     'url': 'https://doi.org/10.1038/ng.2376', 'supports': 'Distinguish common marker effects, environment-dependent effects and joint association. This module uses categorical-environment incidence kernels, not the fully parameterized MTMM implementation.'},
    {'id': 'Moore2019', 'title': 'Moore R et al. (2019). A linear mixed-model approach to study multivariate gene–environment interactions. Nature Genetics 51:180–186.',
     'url': 'https://doi.org/10.1038/s41588-018-0271-0', 'supports': 'Context for mixed-model interaction analysis; this categorical fixed-interaction implementation is not StructLMM.'},
    {'id': 'DeWalsche2025', 'title': 'De Walsche A et al. (2025). metaGE: Investigating genotype x environment interactions through GWAS meta-analysis. PLOS Genetics 21:e1011553.',
     'url': 'https://doi.org/10.1371/journal.pgen.1011553', 'supports': 'Environmental effect comparisons retain cross-environment sampling covariance. ORYVIA contrasts its fitted individual-record GLS slopes; it does not implement the metaGE summary-statistic estimator.'},
    {'id': 'StatsmodelsLinearContrast', 'title': 'statsmodels: RegressionResults.t_test, linear hypotheses with parameter covariance.',
     'url': 'https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.RegressionResults.t_test.html', 'supports': 'Linear effect contrasts and their covariance-based Student t references.'},
    {'id': 'Holm1979', 'title': 'Holm S (1979). A Simple Sequentially Rejective Multiple Test Procedure. Scandinavian Journal of Statistics 6:65–70; R stats p.adjust documentation.',
     'url': 'https://stat.ethz.ch/R-manual/R-devel/library/stats/html/p.adjust.html', 'supports': 'Holm step-down adjustment across the declared contrast family; validity requires valid marginal P values and does not remove the fitted-covariance approximation.'},
    {'id': 'BenjaminiYekutieli2001', 'title': 'Benjamini Y, Yekutieli D (2001). The control of the false discovery rate in multiple testing under dependency. Annals of Statistics 29:1165–1188.',
     'url': 'https://doi.org/10.1214/aos/1013699998', 'supports': 'BH under independence or PRDS and harmonic-factor BY for valid marginal P values under arbitrary dependence.'},
    {'id': 'SciPyL-BFGS-B', 'title': 'SciPy: bound-constrained L-BFGS-B minimization.',
     'url': 'https://docs.scipy.org/doc/scipy/reference/optimize.minimize-lbfgsb.html', 'supports': 'Bound-constrained variance-ratio optimization with analytic derivatives.'},
]
FORMULAS = [
    {'id': 'gxe.parametric_bootstrap', 'latex': r'y^{*(b)}=D_0\widehat\gamma_0+L_0z_b,\quad L_0L_0^T=\widehat V_0,\quad z_b\sim N(0,I),\quad \widehat p_B=\frac{1+\sum_{b=1}^B1\{F_b^*\ge F_{obs}\}}{B+1}',
     'meaning': 'D0 is C for main/joint and [C,g] for interaction. Each simulated full observation vector refits the original marker-free C REML and then repeats the original partial F. This is an estimated-null parametric approximation, not an exact test or external validation.',
     'symbols': {
         'n': 'Number of retained phenotype/covariate-complete observation records; selected bootstrap genotypes must be complete on these records.',
         'D_0': 'Constrained generating fixed design: C (n by p) for main/joint, or [C,g_j] (n by p+1) for interaction. The common genotype slope is retained in the interaction null.',
         'widehat_gamma_0': 'GLS fixed coefficients fitted under D_0 and its own constrained-null REML covariance; length equals the number of columns of D_0.',
         'widehat_V_0': 'n by n absolute covariance from constrained-null REML, including its positive profiled residual variance; not merely the dimensionless covariance shape.',
         'L_0': 'n by n lower Cholesky factor of widehat_V_0.',
         'z_b': 'Independent n-vector of standard normal draws for simulation b; one full correlated observation vector is generated per simulation.',
         'y^{*(b)}': 'Simulated response n-vector in the original phenotype units.',
         'B': 'Requested number of simulations per selected marker and test (19 to 999 when enabled); this B is a count, distinct from the block incidence B in gxe.covariance.',
         'F_obs,F_b^*': 'Observed and simulated partial-F statistics for the same test. Each simulated response refits the original marker-free C-REML and repeats that frozen-shape scan.',
         'widehat_p_B': 'Finite Monte Carlo tail estimate (1+exceedances)/(B+1), with minimum resolution 1/(B+1); reported only when all B simulations/refits succeed.'},
     'units': 'Responses and D_0*gamma_0 have phenotype unit U; widehat_V_0 has U^2 and L_0 has U. F, z_b and the tail estimate are dimensionless. A genotype coefficient has U per effect-allele copy; standardized covariate coefficients have U per one retained-sample SD.',
     'assumptions': [
         'Gaussian correlated response vectors under a fitted constrained null, with the declared fixed design and fixed identifiable random-kernel set; manual fixed-component mode is not bootstrapped.',
         'The generating covariance is estimated under the test-specific null; main/joint use no marker, while interaction retains its common effect. Kernel selection and marker selection are not repeated.',
         'Any failed generating fit, simulated fit or unavailable simulated statistic withholds the calibrated P value; unsuccessful replicates are not silently removed from B.',
         'The reported 95% Clopper-Pearson Monte Carlo interval targets the fitted-model tail probability; it is distinct from the plus-one estimate and excludes uncertainty in generating-model estimation.',
         'This is a selected-test estimated-null approximation, without exactness, whole-study multiplicity calibration or independent external validation.'],
     'reference_urls': ['https://doi.org/10.18637/jss.v059.i09', 'https://doi.org/10.1111/j.1469-1809.2010.00572.x', 'https://doi.org/10.1002/sim.8086', 'https://doi.org/10.2202/1544-6115.1585']},
    {'id': 'gxe.model', 'latex': r'y=C\gamma+H_j\beta_j+\epsilon,\quad H_{j,re}=g_{s(r),j}1\{e(r)=e\},\quad \epsilon\sim N(0,V)',
     'meaning': 'C contains environment intercepts and declared observation covariates; H contains an allele-count slope in each environment.',
     'symbols': {
         'r,j,e': 'Observation-record index r, supplied marker index j and declared categorical environment e; s(r) and e(r) map each record to its material and environment.',
         'n,m,q,c,p': 'n retained records, m declared materials, q declared environments, c numeric covariates and p=q+c columns in the full-rank marker-free design C. For a marker scan, n refers to that marker-specific retained subset.',
         'y,epsilon': 'Response and marginal Gaussian error n-vectors on the original phenotype scale; epsilon includes the selected random effects and residual noise through V.',
         'C,gamma': 'C is n by p: q environment one-hot intercepts plus c covariates centered and divided by their population SD (ddof=0) after phenotype/covariate complete-case selection. gamma is a p-vector.',
         'g_{s(r),j}': 'User-supplied diploid effect-allele dosage in [0,2], neither centered nor standardized. All records of a material missing this marker are removed for that scan; no dosage is imputed.',
         'H_j,beta_j': 'H_j is n by q with one environment-specific dosage column per declared environment; beta_j is the q-vector of separate environment slopes.',
         'V': 'n by n marginal observation covariance in squared phenotype units; the scan freezes the corresponding marker-free covariance shape.'},
     'units': 'y, epsilon, environment intercepts and standardized-covariate coefficients have phenotype unit U. Dosage, incidence columns and standardized covariates are dimensionless; beta_j is reported as U per effect-allele copy. V has U^2.',
     'assumptions': [
         'Quantitative Gaussian outcome with the declared linear fixed mean; repeated observations retain their actual record-to-material/environment incidence.',
         'The marker-specific full design [C,H_j] must have full column rank, more than two residual degrees of freedom and genotype variation within every environment.',
         'Standardization is fitted once on phenotype/covariate-complete records, before marker-specific genotype exclusions; the exported fixed design retains that convention.',
         'Conditional association slopes do not identify a causal environmental intervention, a causal gene or a molecular mechanism.'],
     'reference_urls': ['https://doi.org/10.1038/ng.2376', 'https://doi.org/10.1038/s41588-018-0271-0']},
    {'id': 'gxe.covariance', 'latex': r'V=\sigma_e^2I+\sigma_K^2ZK_0Z^T+\sigma_m^2ZZ^T+\sigma_{me}^2Z_{me}Z_{me}^T+\sigma_b^2BB^T+\sigma_{KE}^2[(ZK_0Z^T)\circ EE^T]',
     'meaning': 'Only selected, identifiable kernels are fitted. Blocks are nested within environment; Zme identifies material–environment cells. K0 has mean diagonal one.',
     'symbols': {
         'n,m,q': 'Retained observation count, declared material count and declared environment count before marker-specific missing-genotype removal.',
         'I': 'n by n identity matrix for conditionally independent observation residuals; sigma_e^2 is the shared residual variance, not an environment-indexed variance.',
         'Z': 'n by m one-hot observation-to-material incidence; ZZ^T connects repeated records of the same material across environments.',
         'K_0': 'm by m supplied symmetric positive-semidefinite kinship, already in declared sample_ids order and normalized to mean diagonal one. Only tolerated negative roundoff eigenvalues are clipped; input labels are not automatically reordered.',
         'Z_me': 'n by number-of-observed-material/environment-cells incidence; Z_me Z_me^T connects replicates within the same cell.',
         'B': 'n by number-of-observed-nested-blocks incidence. A block is the pair (environment, block label), not a globally shared label; distinct from bootstrap simulation count B.',
         'E': 'n by q one-hot environment incidence; EE^T is one within a categorical environment and zero between environments.',
         'circ': 'Hadamard (entrywise) product; the kinship_environment kernel has relationship covariance within environments and zero between them.',
         'sigma_e^2,sigma_K^2,sigma_m^2,sigma_me^2,sigma_b^2,sigma_KE^2': 'Positive residual variance and nonnegative selected random-component variances. Unselected or automatically aliased kernels are absent, rather than all being fitted simultaneously.'},
     'units': 'All incidence and normalized-kinship kernels are dimensionless. Every sigma^2 component and V have squared original phenotype unit U^2; reported variance ratios are dimensionless.',
     'assumptions': [
         'Marginal Gaussian random effects/residuals, with positive residual variance. Manual mode supplies absolute components; fitted modes estimate ratios and restore the original phenotype scale.',
         'Selected kernels must remain distinguishable in the fixed-effect residual subspace. Automatic mode records and drops zero/aliased kernels; explicit nonidentifiable selections are rejected.',
         'kinship_environment requires supplied kinship and explicit selection; automatic mode does not add it. The categorical kernel is not a free cross-environment genetic covariance matrix.',
         'The residual component is homoscedastic conditional on the selected kernels. Arbitrary spatial/time-series residual correlation, environment-specific residual variances and fastGxE noise modelling are not implemented by this expression.'],
     'reference_urls': ['https://doi.org/10.1093/biomet/58.3.545', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC3092069/', 'https://doi.org/10.1038/ng.2376']},
    {'id': 'gxe.reml', 'latex': r'\Omega=I+\sum_k r_kA_k,\quad \widehat\sigma^2=\frac{y^TP_\Omega y}{n-p},\quad -2\ell_R=\log|\Omega|+\log|C^T\Omega^{-1}C|+(n-p)[1+\log(2\pi\widehat\sigma^2)]',
     'meaning': 'Nonnegative variance ratios are fitted using the marker-free fixed design. The residual scale is profiled; phenotype centering/scaling is reversed in exported components.',
     'symbols': {
         'n,p,C': 'n phenotype/covariate-complete observations and p full-rank marker-free fixed columns, with n-p positive residual degrees of freedom; C is n by p.',
         'A_k,r_k': 'Selected identifiable n by n dimensionless covariance kernel and its nonnegative variance ratio r_k=sigma_k^2/sigma_e^2. Numeric upper bounds and optimizer tolerances are computational settings.',
         'Omega': 'n by n positive-definite covariance shape I+sum_k r_k A_k; fitted without any tested marker.',
         'P_Omega': 'Omega^-1 - Omega^-1 C (C^T Omega^-1 C)^-1 C^T Omega^-1, an n by n residual precision operator; implementation evaluates whitened SVD residuals rather than this normal-equation inverse.',
         'y': 'Working response n-vector. The optimizer uses y_work=(y_original-mean(y_original))/SD(y_original), with ddof=0; the constant shift lies in the environment-intercept column space.',
         'widehat_sigma^2': 'Profiled residual variance RSS/(n-p) on the working response scale. Multiplication by the original response SD squared restores every exported absolute component.',
         'ell_R': 'Restricted log likelihood for fixed C, kernel selection and response scale, up to a design-dependent additive convention. The recorded optimized objective is on the standardized response scale.'},
     'units': 'Omega, A_k, r_k and standardized y_work are dimensionless. The working residual variance is dimensionless; restored variance components have U^2. Restricted objectives depend on the fixed response/design convention and are not unqualified scores for comparing different fixed-effect designs.',
     'assumptions': [
         'Full-rank marker-free C, positive residual variation and positive-definite Omega; variance ratios are optimized only for a fixed identifiable kernel set.',
         'default uses one ratio start; data_driven tries the recorded four starts and retains the smallest converged objective. This does not prove a global optimum or select a model by marker P values.',
         'A failed null optimization returns no association tests; boundary and upper-bound components remain in the receipt.',
         'The estimated covariance shape is frozen for subsequent nested scans. Estimation from the same phenotype makes downstream F/t references plug-in approximations, without Kenward-Roger or Satterthwaite degrees-of-freedom correction.'],
     'reference_urls': ['https://doi.org/10.1093/biomet/58.3.545', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC3092069/', 'https://docs.scipy.org/doc/scipy/reference/optimize.minimize-lbfgsb.html']},
    {'id': 'gxe.partial_F', 'latex': r'F=\frac{(RSS_R-RSS_F)/(r_F-r_R)}{RSS_F/(n-r_F)}',
     'meaning': 'The same frozen covariance and complete observations whiten both models. Main: C versus [C,g]. Interaction: [C,g] versus [C,H]. Joint: C versus [C,H]. Exact Gaussian F requires a known covariance shape; null REML produces a plug-in reference.',
     'symbols': {
         'n,p,q': 'n is the marker-specific observation count after genotype exclusions, p is the number of C columns and q is the declared environment count. All nested designs use the identical retained rows.',
         'R,F': 'Reduced and full nested fixed designs for the particular test, distinct from the scalar F statistic.',
         'RSS_R,RSS_F': 'Squared Euclidean norms of whitened reduced/full GLS residuals, using a Cholesky factor of the same frozen marker-free covariance-shape principal submatrix.',
         'r_R,r_F': 'Numerical ranks of the whitened reduced/full designs; a rank-deficient full interaction design is not tested.',
         'r_F-r_R,n-r_F': 'Reference degrees of freedom: main C vs [C,g] gives (1,n-p-1); interaction [C,g] vs [C,H] gives (q-1,n-p-q); joint C vs [C,H] gives (q,n-p-q).',
         'F': 'max(0,RSS_R-RSS_F)/(r_F-r_R) divided by RSS_F/(n-r_F); the nonnegative numerator guard removes negative roundoff only.',
         'p_value,q_value_bh,q_value_by': 'Upper F tail; full-planned-family BH and BY adjustments for each of main, interaction and joint. Unavailable tests contribute adjustment-only P=1 but retain unavailable raw P values. These are three separate recorded families.'},
     'units': 'The frozen covariance shape is dimensionless, so RSS values and their residual mean squares have U^2. Their ratio F and all P/BH values are dimensionless; tested slopes retain U per effect-allele copy.',
     'assumptions': [
         'Exact F_{r_F-r_R,n-r_F} requires nested fixed designs, Gaussian errors and a correct covariance shape fixed independently of the tested response, up to a common unknown scale.',
         'Marker-free REML fitted to the same response yields an estimated-shape plug-in reference; fixed manual components do not become independent of the response merely by being typed in.',
         'Missing genotype removes all records of that material for this marker. Both designs use the same covariance principal submatrix, without refitting the covariance on the marker-specific subset.',
         'No statistic is reported for unavailable ranks, within-environment genotype variation or zero/nearly-zero full residual variation. The common-effect main test is not a test of the heterogeneous equal-environment average.',
         'BH additionally needs independence or PRDS, which empirical SNP correlation and outcome-dependent failures do not establish. BY permits arbitrary dependence for valid marginal P values. Neither adjustment repairs invalid marginal P values, unrecorded searches or estimated-covariance error.'],
     'reference_urls': ['https://doi.org/10.1038/ng.2376', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC3092069/', 'https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.RegressionResults.f_test.html']},
    {'id': 'gxe.environment_contrast', 'latex': r'\widehat\Delta_{ab}=\widehat\beta_a-\widehat\beta_b,\quad SE(\widehat\Delta_{ab})=\sqrt{\widehat V_{aa}+\widehat V_{bb}-2\widehat V_{ab}},\quad t_{ab}=\widehat\Delta_{ab}/SE(\widehat\Delta_{ab})',
     'meaning': 'V is the environment-slope block of the full-model coefficient covariance. Numerically, each contrast variance is computed as the squared norm of a difference of SVD covariance factors. All declared environment pairs are evaluated for every estimable supplied marker.',
     'symbols': {
         'a,b,q': 'Distinct environment indices, with all q(q-1)/2 unordered pairs evaluated for each supplied marker whose full model is estimable.',
         'widehat_beta_a,widehat_beta_b,widehat_Delta_ab': 'Two slopes from the same marker-specific full [C,H] GLS fit and their signed difference; changing environment order changes the displayed sign, not its two-sided evidence.',
         'widehat_V': 'q by q environment-slope coefficient covariance block, distinct from the observation covariance V in gxe.covariance. It equals S S^T, where S is the slope block of the SVD coefficient factor multiplied by sqrt(RSS_F/(n-r_F)).',
         'widehat_V_aa,widehat_V_bb,widehat_V_ab': 'Two slope variances and their cross-environment sampling covariance. The implementation uses norm(S[a]-S[b]) for SE rather than subtracting nearly equal variance terms.',
         'SE,t_ab,df': 'Contrast standard error, signed Student statistic and full-model residual df=n-r_F=n-p-q; the unadjusted two-sided tail is 2*t.sf(abs(t_ab),df).',
         'confidence_level': 'Declared pointwise confidence level; contrast interval is Delta_ab plus/minus t_(1-alpha/2,df)*SE. These intervals are not simultaneous Holm intervals.',
         'M,p_holm': 'M is the full planned marker-by-environment-pair count. If p_(i) are ordered effective values, adjusted p_(k)=min(1,max_{i<=k}(M-i+1)*p_(i)). Unavailable contrasts remain unavailable but contribute adjustment-only P=1; the denominator does not shrink after failed fits.'},
     'units': 'Slopes, contrasts and standard errors have U per effect-allele copy; widehat_V has U^2 per squared effect-allele copy. Student statistics, raw/adjusted P values and df are dimensionless.',
     'assumptions': [
         'Environment slopes and their covariance come from the same full-rank GLS fit on the same marker-specific records; the cross-environment covariance term cannot be omitted.',
         'Exact pointwise Student t requires a correct Gaussian covariance shape fixed independently of the response, up to an unknown common scale; same-response REML produces a plug-in approximation.',
         'Holm controls the prespecified full contrast family when marginal P values are valid, under arbitrary dependence; retaining failures as adjustment-only P=1 does not repair estimated-covariance or prior outcome-selection error.',
         'The family is separate from the three marker-level BH families. Contrast intervals remain pointwise, and no covariance parameters, causal effects or environment extrapolation are inferred from them.'],
     'reference_urls': ['https://doi.org/10.1371/journal.pgen.1011553', 'https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.RegressionResults.t_test.html', 'https://stat.ethz.ch/R-manual/R-devel/library/stats/html/p.adjust.html']},
]

FORMULAS.append({'id': 'gxe.planned_family',
    'latex': r'p_j^*=p_j\ \mathrm{if\ available},\ p_j^*=1\ \mathrm{otherwise};\quad q_{(i)}^{BY}=\min\{1,\min_{k\ge i}m H_m p_{(k)}^*/k\},\quad H_m=\sum_{r=1}^m r^{-1}',
    'meaning': 'One full planned marker family for each of main, interaction and joint. BY is the dependence-robust adjustment; BH uses the same formula with H_m=1 and requires independence or PRDS. Neither is a posterior probability.',
    'symbols': {'m': 'Number of supplied marker IDs fixed before inspecting results, including failed fits.', 'p_j^*': 'Adjustment-only value; unavailable original tests never acquire a raw P value.', 'q_value_by,q_value_bh': 'Adjusted P values exported only for an available raw P value.'},
    'units': 'Dimensionless P values and harmonic multiplier.',
    'assumptions': ['Valid marginal P values for the prespecified family; no outcome-selected marker/trait/model search.', 'BY allows arbitrary dependence; BH is conditional exploratory output unless independence or PRDS is established, including the failure mechanism.', 'Estimated null covariance remains a plug-in approximation after correction.'],
    'reference_urls': ['https://doi.org/10.1214/aos/1013699998', 'https://stat.ethz.ch/R-manual/R-devel/library/stats/html/p.adjust.html']})


def _digest(v):
    return hashlib.sha256(json.dumps(v, ensure_ascii=False, allow_nan=False,
        sort_keys=True, separators=(',', ':')).encode('utf8')).hexdigest()


def _text(v, label):
    if not isinstance(v, str) or not v.strip() or len(v) > 200 or any(ord(c) < 32 for c in v):
        raise ValueError(label + ' requires nonempty text of at most 200 characters without control characters')
    return v


def _number(v, label, missing=False):
    if v is None and missing: return np.nan
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, Real) or not math.isfinite(float(v)) or abs(v) > 1e12:
        raise ValueError(label + ' requires a finite number' + (' or null' if missing else ''))
    return float(v)


def _ids(v, label, low, high):
    if not isinstance(v, list) or not low <= len(v) <= high: raise ValueError(label + ' length is outside the supported range')
    result = [_text(x, label) for x in v]
    if len(set(result)) != len(result): raise ValueError(label + ' must be unique')
    return result


def _matrix(v, shape, label, missing=False):
    try: obj = np.asarray(v, dtype=object)
    except (TypeError, ValueError) as exc: raise ValueError(label + ' must be a rectangular matrix') from exc
    if obj.shape != shape: raise ValueError(label + ' shape does not match declared IDs')
    return np.array([_number(x, label, missing) for x in obj.flat]).reshape(shape)


def _rank(A):
    singular = linalg.svdvals(A)
    threshold = max(A.shape) * np.finfo(float).eps * (singular[0] if len(singular) else 1.) * 10
    return int(np.sum(singular > threshold))


def _settings(config):
    allowed = CONFIG_KEYS
    if config is None: config = {}
    if not isinstance(config, dict) or set(config) - allowed: raise ValueError('Unknown gxe_mixed config fields')
    c = {'mode': 'default', 'random_effects': 'auto', 'missing_policy': 'complete_case',
         'confidence_level': .95, 'max_iter': 300, 'tolerance': 1e-7,
         'max_variance_ratio': 10000., 'min_materials_per_environment': 5,
         'bootstrap_replicates': 0, 'bootstrap_seed': 20261024,
         'bootstrap_tests': ['interaction'], 'bootstrap_marker_ids': None}
    c.update(copy.deepcopy(config))
    if c['mode'] not in ('default', 'manual', 'data_driven'): raise ValueError('mode must be default, manual or data_driven')
    if c['missing_policy'] not in ('error', 'complete_case'): raise ValueError('missing_policy must be error or complete_case')
    for name, lo, hi in [('max_iter', 1, 2000), ('min_materials_per_environment', 3, 500)]:
        value = _number(c[name], name)
        if int(value) != value or not lo <= value <= hi: raise ValueError(name + ' is outside the supported integer range')
        c[name] = int(value)
    for name, lo, hi in [('confidence_level', 0, 1), ('tolerance', 1e-11, 1e-3), ('max_variance_ratio', 1, 1e8)]:
        c[name] = _number(c[name], name)
        if not lo < c[name] < hi: raise ValueError(name + ' is outside the supported open interval')
    random = c['random_effects']
    if random != 'auto' and (not isinstance(random, list) or any(not isinstance(x, str) for x in random) or len(set(random)) != len(random) or any(x not in RANDOM_EFFECTS for x in random)):
        raise ValueError('random_effects must be auto or a unique list of supported kernel names')
    if c['mode'] == 'manual':
        raw = c.get('variance_components')
        if not isinstance(raw, dict) or 'residual' not in raw or set(raw) - {'residual', *RANDOM_EFFECTS}:
            raise ValueError('manual mode requires residual and selected variance_components')
        c['variance_components'] = {k: _number(v, k) for k, v in raw.items()}
        if any(v < 0 for v in c['variance_components'].values()) or c['variance_components']['residual'] <= 0:
            raise ValueError('variance components must be nonnegative and residual strictly positive')
    elif 'variance_components' in c: raise ValueError('variance_components are used only in manual mode')
    for key, lo, hi in [('bootstrap_replicates', 0, 999), ('bootstrap_seed', 0, 2**32 - 1)]:
        value = _number(c[key], key)
        if int(value) != value or not lo <= value <= hi: raise ValueError(key + ' is outside the supported integer range')
        c[key] = int(value)
    if 0 < c['bootstrap_replicates'] < 19: raise ValueError('bootstrap_replicates must be zero (disabled) or 19–999')
    tests = c['bootstrap_tests']
    if (not isinstance(tests, list) or not 1 <= len(tests) <= 3 or
            any(not isinstance(t, str) or t not in ('main', 'interaction', 'joint') for t in tests) or len(set(tests)) != len(tests)):
        raise ValueError('bootstrap_tests must be a unique nonempty list of main, interaction and/or joint')
    if c['bootstrap_marker_ids'] is not None:
        c['bootstrap_marker_ids'] = _ids(c['bootstrap_marker_ids'], 'bootstrap_marker_ids', 1, BOOTSTRAP_LIMITS['max_markers'])
    if c['bootstrap_replicates'] and c['mode'] == 'manual':
        raise ValueError('Parametric bootstrap requires default or data_driven REML mode; fixed manual variance components are not refitted')
    return c


def _validate(payload, config):
    allowed = {'sample_ids', 'genotype', 'marker_ids', 'environment_order', 'records',
               'kinship', 'covariate_names', 'trait', 'unit', 'provenance', 'config'}
    if not isinstance(payload, dict) or set(payload) - allowed: raise ValueError('Unknown gxe_mixed payload fields')
    if config is not None and 'config' in payload: raise ValueError('Supply config separately or inside payload, not both')
    cfg = _settings(payload.get('config') if config is None else config)
    samples = _ids(payload.get('sample_ids'), 'sample_ids', 5, LIMITS['max_materials'])
    markers = _ids(payload.get('marker_ids'), 'marker_ids', 1, LIMITS['max_markers'])
    envs = _ids(payload.get('environment_order'), 'environment_order', 2, LIMITS['max_environments'])
    G = _matrix(payload.get('genotype'), (len(samples), len(markers)), 'genotype', True)
    if np.any((G < 0) | (G > 2)): raise ValueError('genotype must count the declared effect allele on a diploid 0–2 scale')
    cov_names = payload.get('covariate_names', [])
    if cov_names: cov_names = _ids(cov_names, 'covariate_names', 1, LIMITS['max_covariates'])
    elif cov_names != []: raise ValueError('covariate_names must be a list')
    rows = payload.get('records')
    if not isinstance(rows, list) or not 12 <= len(rows) <= LIMITS['max_observations']:
        raise ValueError('records must contain 12–600 long-table observations; use an HPC mixed-model engine for larger studies')
    sample_index = {s: i for i, s in enumerate(samples)}
    env_index = {e: i for i, e in enumerate(envs)}
    ids = set(); included = []; excluded = []; mapped = []
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or set(row) - {'record_id', 'sample_id', 'environment', 'phenotype', 'block', 'replicate', 'covariates'}:
            raise ValueError('Unknown long-table record fields at row ' + str(i + 1))
        rid = _text(row.get('record_id'), 'record_id')
        if rid in ids: raise ValueError('record_id must be unique; duplicate ' + rid)
        ids.add(rid)
        sid = _text(row.get('sample_id'), 'sample_id'); env = _text(row.get('environment'), 'environment')
        if sid not in sample_index or env not in env_index: raise ValueError('Every record must map to declared sample_ids and environment_order')
        for field in ('block', 'replicate'):
            if field in row and row[field] is not None: _text(row[field], field)
        y = _number(row.get('phenotype'), 'phenotype', True)
        cov = row.get('covariates', [])
        if not isinstance(cov, list) or len(cov) != len(cov_names): raise ValueError('Each record covariates must match covariate_names')
        cov = [_number(v, 'covariates', True) for v in cov]
        missing = (['phenotype'] if np.isnan(y) else []) + [cov_names[j] for j, v in enumerate(cov) if np.isnan(v)]
        item = {'input_row': i + 1, 'record_id': rid, 'sample_id': sid, 'sample_index': sample_index[sid],
                'environment': env, 'environment_index': env_index[env], 'block': row.get('block'),
                'replicate': row.get('replicate'), 'phenotype': None if np.isnan(y) else y, 'covariates': _plain(cov)}
        if missing:
            if cfg['missing_policy'] == 'error': raise ValueError('Missing phenotype/covariates at record ' + rid)
            item.update(status='excluded', missing_fields=missing); excluded.append(item)
        else:
            item['status'] = 'included'; included.append((y, cov, item));
        mapped.append(item)
    if len(included) < 12: raise ValueError('Fewer than twelve complete observations remain')
    kept = [v[2] for v in included]; y = np.array([v[0] for v in included]); cov = np.array([v[1] for v in included]).reshape(len(kept), len(cov_names))
    si = np.array([r['sample_index'] for r in kept]); ei = np.array([r['environment_index'] for r in kept])
    counts = [len(set(si[ei == j])) for j in range(len(envs))]
    if min(counts) < cfg['min_materials_per_environment']: raise ValueError('Each environment needs the declared minimum number of observed materials')
    E = np.eye(len(envs))[ei]
    C = np.column_stack([E, cov])
    if cov.shape[1]:
        for j in range(cov.shape[1]):
            C[:, len(envs)+j], _ = _unit_standardize(cov[:, j], 'Covariate '+cov_names[j])
    if _rank(C) != C.shape[1]: raise ValueError('Environment/covariate fixed design is rank deficient')
    if len(y) - C.shape[1] <= len(envs) + 2: raise ValueError('Insufficient residual degrees of freedom for the full interaction model')
    K = None
    if 'kinship' in payload:
        K = _matrix(payload['kinship'], (len(samples), len(samples)), 'kinship')
        amplitude = float(np.max(np.abs(K)))
        if amplitude == 0: raise ValueError('kinship must have positive mean diagonal')
        # Kinship is a covariance shape. Test geometry in relative units so a
        # small scalar multiple of an indefinite/asymmetric matrix is not fixed
        # by an absolute numerical tolerance before diagonal normalization.
        K = K / amplitude
        if not np.allclose(K, K.T, rtol=1e-8, atol=1e-10): raise ValueError('kinship must be symmetric')
        K = (K + K.T) / 2; eig, Q = linalg.eigh(K)
        tol = float(np.max(np.abs(eig))) * 1e-8
        if eig.min() < -tol or np.diag(K).mean() <= 0: raise ValueError('kinship must be positive semidefinite with positive mean diagonal')
        K = (Q * np.maximum(eig, 0)) @ Q.T; K /= np.diag(K).mean()
    for key in ('trait', 'unit'):
        if key in payload: _text(payload[key], key)
    try: _digest(payload)
    except (TypeError, ValueError, RecursionError) as exc: raise ValueError('Payload must contain finite JSON values; use null for missing data') from exc
    if 'provenance' in payload and not isinstance(payload['provenance'], dict): raise ValueError('provenance must be an object')
    return cfg, samples, markers, envs, G, y, C, si, ei, E, K, kept, excluded, mapped, cov_names, counts


def _kernels(si, ei, K, records, C, cfg):
    same_material = (si[:, None] == si[None, :]).astype(float)
    same_env = (ei[:, None] == ei[None, :]).astype(float)
    repeats = int(np.sum(same_material * same_env)) > len(si)
    has_blocks = all(r.get('block') is not None for r in records)
    automatic = cfg['random_effects'] == 'auto'
    requested = ([k for k, enabled in [('kinship', K is not None), ('material', np.sum(same_material) > len(si)),
                  ('material_environment', repeats), ('block', has_blocks)] if enabled] if automatic else list(cfg['random_effects']))
    matrices = {'material': same_material, 'material_environment': same_material * same_env}
    if K is not None:
        matrices['kinship'] = K[np.ix_(si, si)]
        matrices['kinship_environment'] = matrices['kinship'] * same_env
    if has_blocks:
        group = [(r['environment'], r['block']) for r in records]
        matrices['block'] = np.array([[float(a == b) for b in group] for a in group])
    Q = linalg.null_space(C.T); residual = Q.T @ Q
    basis = [residual.ravel() / np.linalg.norm(residual)]
    selected = {}; dropped = []
    for name in requested:
        if name not in matrices: raise ValueError(name + ' requires a supplied kinship matrix or a block label on every complete record')
        matrix = matrices[name]; projected = (Q.T @ matrix @ Q).ravel(); norm = np.linalg.norm(projected)
        delta = projected.copy()
        for b in basis: delta -= (b @ delta) * b
        if norm < 1e-10 or np.linalg.norm(delta) < 1e-9 * max(1., norm):
            reason = 'kernel is zero or linearly aliased in the fixed-effect residual subspace'
            if not automatic: raise ValueError(name + ': ' + reason)
            dropped.append({'component': name, 'reason': reason}); continue
        basis.append(delta / np.linalg.norm(delta)); selected[name] = matrix
    if cfg['mode'] == 'manual' and set(cfg['variance_components']) != {'residual', *selected}:
        raise ValueError('manual variance_components must exactly match residual and retained random kernels: ' + ', '.join(selected))
    return selected, dropped


def _profile(ratios, y, C, kernels, gradient=False):
    """Profile residual scale; analytic restricted-likelihood ratio gradient."""
    n, p = C.shape; df = n - p
    W = np.eye(n)
    for value, A in zip(ratios, kernels): W += value * A
    L = linalg.cholesky(W, lower=True, check_finite=False)
    Cw = linalg.solve_triangular(L, C, lower=True, check_finite=False)
    yw = linalg.solve_triangular(L, y, lower=True, check_finite=False)
    U, singular, _ = linalg.svd(Cw, full_matrices=False, check_finite=False)
    threshold = max(Cw.shape) * np.finfo(float).eps * singular[0] * 10
    if np.any(singular <= threshold): raise ValueError('Whitened null fixed design is numerically rank deficient')
    # Project in the whitened observation space. Forming C.T @ W^-1 @ C
    # squares its condition number; y.T @ P @ y then also loses precision.
    error = yw - U @ (U.T @ yw)
    rss = float(error @ error)
    if not np.isfinite(rss) or rss <= 0: raise ValueError('Null model has zero or invalid residual variation')
    value = .5 * (2 * np.log(np.diag(L)).sum() + 2 * np.log(singular).sum() + df * (1 + np.log(2 * np.pi * rss / df)))
    if not gradient: return float(value), rss / df, W
    Py = linalg.solve_triangular(L.T, error, lower=False, check_finite=False)
    lifted = linalg.solve_triangular(L.T, U, lower=False, check_finite=False)
    P = linalg.cho_solve((L, True), np.eye(n), check_finite=False) - lifted @ lifted.T
    grad = np.array([.5 * (np.einsum('ij,ji->', P, A) - df * (Py @ A @ Py) / rss) for A in kernels])
    return float(value), grad


def _unit_standardize(values, label):
    """Center and scale without a cutoff expressed in physical measurement units."""
    amplitude = float(np.max(np.abs(values)))
    if not np.isfinite(amplitude) or amplitude == 0:
        raise ValueError(label+' has no finite numeric variation')
    relative = values / amplitude
    centered = relative - relative.mean()
    spread = float(np.sqrt(np.mean(centered * centered)))
    if not np.isfinite(spread) or spread == 0:
        raise ValueError(label+' is constant at binary64 resolution')
    return centered / spread, spread * amplitude


def _null(y, C, matrices, cfg):
    names = list(matrices); kernels = list(matrices.values()); n = len(y)
    if cfg['mode'] == 'manual':
        comp = cfg['variance_components']; V = comp['residual'] * np.eye(n)
        for name, A in matrices.items(): V += comp[name] * A
        return V / comp['residual'], {'status': 'fixed_shape', 'mode': 'manual', 'components': comp,
            'runs': [], 'covariance_origin': 'user-supplied absolute components; shape frozen', 'boundary_components': [k for k in names if comp[k] == 0]}
    ys, scale = _unit_standardize(y, 'Phenotype')
    if scale * scale == 0 or not np.isfinite(scale * scale):
        raise ValueError('Phenotype variance is outside finite binary64 range; rescale the measurement unit')
    if not names:
        objective, residual, W = _profile([], ys, C, [])
        return W, {'status': 'complete', 'mode': cfg['mode'], 'components': {'residual': residual * scale ** 2},
            'runs': [], 'negative_reml': objective, 'boundary_components': [], 'covariance_origin': 'independent residual shape'}
    starts = [np.ones(len(names))]
    if cfg['mode'] == 'data_driven': starts += [np.zeros(len(names)), np.full(len(names), .05), np.full(len(names), 10.)]
    runs = []; fits = []
    for start in starts:
        fit = optimize.minimize(_profile, start, args=(ys, C, kernels, True), jac=True, method='L-BFGS-B',
            bounds=[(0, cfg['max_variance_ratio'])] * len(names),
            options={'maxiter': cfg['max_iter'], 'ftol': cfg['tolerance'] * .01, 'gtol': cfg['tolerance']})
        runs.append({'initial_ratios': start.tolist(), 'ratios': fit.x.tolist(), 'success': bool(fit.success),
                     'iterations': int(fit.nit), 'negative_reml_standardized': float(fit.fun), 'message': str(fit.message)})
        if fit.success and np.isfinite(fit.fun): fits.append(fit)
    if not fits: return None, {'status': 'fit_failed', 'mode': cfg['mode'], 'components': {}, 'runs': runs,
        'covariance_origin': 'null REML failed; no association tests produced'}
    best = min(fits, key=lambda f: f.fun); objective, residual, W = _profile(best.x, ys, C, kernels)
    components = {'residual': residual * scale ** 2}
    components.update({k: float(v * residual * scale ** 2) for k, v in zip(names, best.x)})
    return W, {'status': 'complete', 'mode': cfg['mode'], 'components': components, 'runs': runs,
        'negative_reml_standardized': objective, 'covariance_origin': 'marker-free null REML; frozen shape for all association models',
        'boundary_components': [k for k, v in zip(names, best.x) if v <= 1e-8],
        'upper_ratio_components': [k for k, v in zip(names, best.x) if v >= cfg['max_variance_ratio'] * (1 - 1e-8)]}


def _fit_factors(A, y):
    """Fit through orthogonal factors; retain a stable covariance square root."""
    U, singular, Vt = linalg.svd(A, full_matrices=False, check_finite=False)
    threshold = max(A.shape) * np.finfo(float).eps * singular[0] * 10
    rank = int(np.sum(singular > threshold))
    U = U[:, :rank]
    factor = Vt[:rank].T / singular[:rank]
    coef = factor @ (U.T @ y)
    error = y - U @ (U.T @ y)
    return coef, float(error @ error), rank, factor


def _fit(A, y):
    return _fit_factors(A, y)[:3]


def _partial(rss0, rank0, rss1, rank1, n):
    q = rank1 - rank0; df = n - rank1
    if q <= 0 or df <= 0 or rss1 <= np.finfo(float).tiny: return {'status': 'not_estimable', 'p_value': None, 'statistic': None, 'df_num': q, 'df_den': df}
    f = max(0., rss0 - rss1) / q / (rss1 / df)
    return {'status': 'complete', 'p_value': float(stats.f.sf(f, q, df)), 'statistic': float(f), 'df_num': q, 'df_den': df}


def _environment_inference(beta, factor, variance, df, envs, confidence,
                           inference_reference='fixed_covariance_shape_t'):
    """Linear GLS contrasts; retain covariance without subtracting close variances."""
    scaled_factor = factor * math.sqrt(variance)
    covariance = scaled_factor @ scaled_factor.T
    critical = float(stats.t.isf((1 - confidence) / 2, df))
    contrasts = []
    for a in range(len(envs)):
        for b in range(a + 1, len(envs)):
            difference = float(beta[a] - beta[b])
            se = float(linalg.norm(scaled_factor[a] - scaled_factor[b]))
            item = {'environment_a': envs[a], 'environment_b': envs[b],
                    'beta': difference, 'se': se, 'df': df,
                    'ci_low': None, 'ci_high': None, 't_statistic': None,
                    'p_value': None, 'p_holm': None,
                    'inference_reference': inference_reference,
                    'status': 'not_estimable'}
            if math.isfinite(difference) and math.isfinite(se) and se > 0:
                statistic = difference / se
                item.update(status='complete', ci_low=difference-critical*se,
                            ci_high=difference+critical*se, t_statistic=statistic,
                            p_value=float(2 * stats.t.sf(abs(statistic), df)))
            contrasts.append(item)
    return {'environments': list(envs), 'covariance': covariance.tolist()}, contrasts


def _scan(g, y, C, si, ei, E, W, envs, cfg, *, include_contrasts=True, inference_reference=None):
    keep = np.isfinite(g[si]); counts = [len(set(si[keep & (ei == j)])) for j in range(len(envs))]
    receipt = {'n_observations': int(keep.sum()), 'n_materials': len(set(si[keep])),
               'excluded_missing_genotype_materials': sorted(set(int(v) for v in si[~keep])), 'environment_material_counts': counts}
    if min(counts) < cfg['min_materials_per_environment']: return {'status': 'insufficient_environment_materials', **receipt}
    dosage = g[si[keep]]; base = C[keep]; phen = y[keep]; env = E[keep]; n = len(phen)
    if any(np.ptp(dosage[ei[keep] == j]) <= 1e-12 for j in range(len(envs))): return {'status': 'no_within_environment_genotype_variation', **receipt}
    L = linalg.cholesky(W[np.ix_(keep, keep)], lower=True, check_finite=False)
    white = lambda A: linalg.solve_triangular(L, A, lower=True, check_finite=False)
    yw = white(phen); Cw = white(base); reduced = white(np.column_stack([base, dosage])); full = white(np.column_stack([base, env * dosage[:, None]]))
    if _rank(full) != full.shape[1] or n - full.shape[1] <= 2: return {'status': 'rank_deficient_or_insufficient_df', **receipt}
    _, rss0, r0 = _fit(Cw, yw)
    bm, rssm, rm, factor_m = _fit_factors(reduced, yw)
    bf, rssf, rf, factor_f = _fit_factors(full, yw)
    if rssf <= max(np.finfo(float).tiny, abs(rss0) * 1e-12):
        return {'status': 'zero_or_nearly_zero_full_residual_variance', **receipt}
    main = _partial(rss0, r0, rssm, rm, n); interaction = _partial(rssm, rm, rssf, rf, n); joint = _partial(rss0, r0, rssf, rf, n)
    variance_m = rssm / (n - rm); variance_f = rssf / (n - rf)
    p = base.shape[1]; q = len(envs); critical = float(stats.t.isf((1 - cfg['confidence_level']) / 2, n - rf))
    effects = []
    for j, name in enumerate(envs):
        se = math.sqrt(float(factor_f[p+j] @ factor_f[p+j]) * variance_f); beta = float(bf[p+j])
        effects.append({'environment': name, 'beta': beta, 'se': se, 'lower': beta-critical*se, 'upper': beta+critical*se})
    contrast = np.r_[np.zeros(p), np.ones(q) / q]; average = float(contrast @ bf)
    contrast_factor = contrast @ factor_f
    average_se = math.sqrt(float(contrast_factor @ contrast_factor) * variance_f)
    result = {'status': 'complete', **receipt, 'main': main, 'interaction': interaction, 'joint': joint,
            'common_beta': float(bm[-1]), 'common_se': float(math.sqrt(float(factor_m[-1] @ factor_m[-1]) * variance_m)),
            'environment_effects': effects, 'equal_environment_average_beta': average,
            'equal_environment_average_se': average_se, 'equal_environment_average_lower': average-critical*average_se,
            'equal_environment_average_upper': average+critical*average_se,
            'residual_df_full': n-rf, 'whitened_residual_ss_full': rssf}
    if include_contrasts:
        reference = inference_reference or ('fixed_covariance_shape_t' if cfg['mode'] == 'manual'
                                            else 'estimated_covariance_shape_t')
        covariance, contrasts = _environment_inference(bf[p:], factor_f[p:], variance_f,
            n-rf, envs, cfg['confidence_level'], reference)
        result.update(environment_covariance=covariance, environment_contrasts=contrasts)
    return result


def _bh(pairs):
    values = sorted(pairs, key=lambda x: x[1]); total = len(values); minimum = 1.; result = {}
    for rank in range(total, 0, -1):
        key, p = values[rank-1]; minimum = min(minimum, p * total / rank); result[key] = minimum
    return result


def _adjust_marker_tests(rows):
    """Keep the planned family; unavailable raw P values stay unavailable."""
    total = len(rows)
    harmonic = math.fsum(1/r for r in range(1, total+1))
    for test in ('main', 'interaction', 'joint'):
        available = {j: row[test]['p_value'] for j, row in enumerate(rows)
                     if row.get(test, {}).get('p_value') is not None}
        adjusted = _bh([(j, available.get(j, 1.)) for j in range(total)])
        for j in available:
            rows[j][test]['q_value_bh'] = adjusted[j]
            rows[j][test]['q_value_by'] = min(1., harmonic * adjusted[j])


def _adjust_contrasts(rows, planned_count):
    """One full planned Holm family, retaining unavailable tests as effective P=1."""
    contrasts = [contrast for row in rows for contrast in row.get('environment_contrasts', [])
                 if contrast['p_value'] is not None]
    total = planned_count; previous = 0.
    if total < len(contrasts): raise ValueError('Planned contrast family is smaller than available contrasts')
    for index, contrast in enumerate(sorted(contrasts, key=lambda item: item['p_value'])):
        previous = max(previous, min(1., (total-index) * contrast['p_value']))
        contrast['p_holm'] = previous
    return total


def _bootstrap_plan(cfg, markers, G, si, n):
    """Reject infeasible requests before any expensive variance estimation."""
    ids = cfg['bootstrap_marker_ids']
    if ids is not None and any(m not in markers for m in ids):
        raise ValueError('bootstrap_marker_ids contains an unknown marker ID')
    ids = list(markers) if ids is None else list(ids)
    b = cfg['bootstrap_replicates']
    plan = {'enabled': bool(b), 'status': 'pending' if b else 'disabled',
            'replicates': b, 'seed': cfg['bootstrap_seed'], 'tests': cfg['bootstrap_tests'],
            'marker_ids': ids if b else [], 'planned_simulations': b * len(ids) * len(cfg['bootstrap_tests']),
            'completed_tests': 0, 'failed_tests': 0, 'limits': BOOTSTRAP_LIMITS,
            'scope': 'Estimated-null Gaussian parametric approximation for selected markers; not exact, external calibration, genome-wide correction, or causal identification.',
            'resampling_unit': 'full correlated observation vector; material/environment/block/kinship kernels are frozen',
            'refitting': 'Fit constrained generating null; refit original marker-free C REML on every simulated phenotype; repeat the observed partial F.',
            'multiplicity': 'Calibrated P values are unadjusted and conditional on the requested markers/tests; selection of candidates is not reproduced.',
            'mc_interval_target': 'simulated_null_tail_probability',
            'mc_interval_scope': 'Clopper–Pearson binomial interval conditional on the fitted generating model; excludes nuisance-model estimation uncertainty.',
            'p_reference': '(1 + exceedances) / (B + 1); only when all B simulations and refits succeed'}
    if not b: return plan
    if n > BOOTSTRAP_LIMITS['max_observations']:
        raise ValueError('Parametric bootstrap supports at most 120 complete observations')
    if len(ids) > BOOTSTRAP_LIMITS['max_markers']:
        raise ValueError('Select at most four bootstrap_marker_ids; markers are never silently truncated')
    if plan['planned_simulations'] > BOOTSTRAP_LIMITS['max_simulations']:
        raise ValueError('bootstrap_replicates × selected markers × tests must not exceed 3000')
    for marker in ids:
        if not np.all(np.isfinite(G[si, markers.index(marker)])):
            raise ValueError('Bootstrap requires complete selected-marker genotypes for all included observations: ' + marker)
    return plan


def _check_frozen_kernels(C, kernels):
    """The generating fixed design can alias a kernel retained under C alone."""
    if _rank(C) != C.shape[1]: raise ValueError('Constrained-null fixed design is rank deficient')
    Q = linalg.null_space(C.T)
    if Q.shape[1] < 3: raise ValueError('Constrained-null residual degrees of freedom are insufficient')
    residual = Q.T @ Q
    basis = [residual.ravel() / np.linalg.norm(residual)]
    for name, A in kernels.items():
        projected = (Q.T @ A @ Q).ravel(); norm = np.linalg.norm(projected)
        delta = projected.copy()
        for b in basis: delta -= (b @ delta) * b
        if norm < 1e-10 or np.linalg.norm(delta) < 1e-9 * max(1., norm):
            raise ValueError('Constrained-null design aliases frozen kernel ' + name + '; no kernel was removed')
        basis.append(delta / np.linalg.norm(delta))


def _bootstrap_test(marker, test, row, g, y, C, si, ei, E, kernels, envs, cfg):
    B = cfg['bootstrap_replicates']; observed = row.get(test, {})
    stream_key = _digest({'seed': cfg['bootstrap_seed'], 'marker_id': marker, 'test': test})
    stream_seed = int(stream_key[:16], 16)
    result = {'status': 'pending', 'test': test, 'replicates_requested': B,
              'observed_statistic': observed.get('statistic'), 'original_p_value': observed.get('p_value'),
              'p_calibrated': None, 'exceedances': 0, 'successful_replicates': 0, 'failed_replicates': 0,
              'mc_interval': None, 'mc_confidence_level': .95,
              'mc_interval_target': 'simulated_null_tail_probability', 'p_resolution': 1 / (B + 1),
              'seed': cfg['bootstrap_seed'], 'stream_seed_hex': format(stream_seed, '016x'),
              'rng': 'numpy.PCG64; SHA256(seed,marker_id,test) stream, independent of selection order',
              'failures': [], 'replicates': [], 'generating_model': None}
    if (row.get('status') != 'complete' or observed.get('statistic') is None or
            not np.isfinite(observed['statistic'])):
        result.update(status='observed_test_unavailable', failures=[{'stage': 'observed_test',
            'reason': 'Observed partial F is unavailable or nonfinite (' + row.get('status', 'unknown') + ')'}])
        return result
    try:
        D = np.column_stack([C, g[si]]) if test == 'interaction' else C
        _check_frozen_kernels(D, kernels)
        W0, generating_fit = _null(y, D, kernels, cfg)
        if W0 is None:
            result['generating_model'] = {'fit': generating_fit}
            raise ValueError('Constrained generating-null REML did not converge')
        generating_fit['covariance_origin'] = ('REML under C + common genotype slope (interaction null)'
                                             if test == 'interaction' else 'REML under C (no-marker null)')
        Lw = linalg.cholesky(W0, lower=True, check_finite=False)
        coef, _, rank = _fit(linalg.solve_triangular(Lw, D, lower=True),
                              linalg.solve_triangular(Lw, y, lower=True))
        if rank != D.shape[1]: raise ValueError('Constrained-null GLS design is rank deficient')
        V0 = W0 * generating_fit['components']['residual']
        if (not np.all(np.isfinite(coef)) or not np.all(np.isfinite(V0)) or
                not generating_fit['components']['residual'] > 0):
            raise ValueError('Constrained-null parameters must be finite with positive residual variance')
        L0 = linalg.cholesky(V0, lower=True, check_finite=False)
        mean = D @ coef
        result['generating_model'] = {
            'fixed_design': 'C + common genotype slope' if test == 'interaction' else 'C (no marker)',
            'fixed_coefficients': coef.tolist(), 'common_beta': float(coef[-1]) if test == 'interaction' else None,
            'mean': mean.tolist(), 'covariance': V0.tolist(), 'random_kernel_names': list(kernels),
            'fit': generating_fit, 'n_observations': len(y),
            'covariance_origin': 'Absolute constrained-null REML covariance, including its profiled residual scale',
            'assumptions': 'Gaussian random effects/residuals and the supplied fixed design; covariance parameters are plug-in estimates'}
    except (ValueError, linalg.LinAlgError, FloatingPointError) as exc:
        result.update(status='generating_fit_failed', failures=[{'stage': 'generating_model', 'reason': str(exc)}])
        return result
    rng = np.random.Generator(np.random.PCG64(stream_seed))
    for b in range(B):
        item = {'replicate': b + 1, 'status': 'pending', 'statistic': None}
        # Draw even when a previous fit failed, so numerical failures never shift RNG indexing.
        simulated = mean + L0 @ rng.standard_normal(len(y))
        try:
            Wb, fit = _null(simulated, C, kernels, cfg)
            item['marker_free_fit'] = fit
            if Wb is None: raise ValueError('Simulated marker-free REML did not converge')
            if (not np.all(np.isfinite(Wb)) or not fit['components'].get('residual', 0) > 0 or
                    any(not np.isfinite(v) or v < 0 for v in fit['components'].values())):
                raise ValueError('Simulated marker-free REML returned nonfinite or invalid covariance parameters')
            scanned = _scan(g, simulated, C, si, ei, E, Wb, envs, cfg, include_contrasts=False)
            statistic = scanned.get(test, {}).get('statistic')
            if scanned.get('status') != 'complete' or statistic is None or not np.isfinite(statistic):
                raise ValueError('Simulated test unavailable: ' + scanned.get('status', 'unknown'))
            item.update(status='complete', statistic=float(statistic),
                        exceeds_observed=bool(statistic >= observed['statistic']))
            result['successful_replicates'] += 1
            result['exceedances'] += int(item['exceeds_observed'])
        except (ValueError, linalg.LinAlgError, FloatingPointError) as exc:
            item.update(status='fit_failed', reason=str(exc))
            result['failed_replicates'] += 1
            result['failures'].append({'replicate': b + 1, 'stage': 'simulation_refit', 'reason': str(exc)})
        result['replicates'].append(item)
    if result['failed_replicates']:
        result['status'] = 'simulation_failed'
    else:
        k = result['exceedances']
        lo = 0. if k == 0 else float(stats.beta.ppf(.025, k, B - k + 1))
        hi = 1. if k == B else float(stats.beta.ppf(.975, k + 1, B - k))
        result.update(status='complete', p_calibrated=(k + 1) / (B + 1), mc_interval=[lo, hi])
    return result


def _bootstrap(plan, rows, G, y, C, si, ei, E, kernels, envs, markers, cfg):
    if not plan['enabled']: return plan
    by_id = {row['marker_id']: row for row in rows}
    for marker in plan['marker_ids']:
        if marker not in by_id:
            # The original null failed, so there is no valid observed statistic to calibrate.
            plan['failed_tests'] += len(plan['tests'])
            continue
        row = by_id[marker]; row['bootstrap_tests'] = {}
        for test in plan['tests']:
            value = _bootstrap_test(marker, test, row, G[:, markers.index(marker)], y, C, si, ei, E, kernels, envs, cfg)
            row['bootstrap_tests'][test] = value
            plan['completed_tests' if value['status'] == 'complete' else 'failed_tests'] += 1
    plan['status'] = ('complete' if plan['failed_tests'] == 0 else
                      'partial_failure' if plan['completed_tests'] else 'failed')
    return plan


def _write(path, rows, columns=None):
    if columns is None:
        rows = [_plain(r) for r in rows]
        columns = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', encoding='utf8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter='\t'); writer.writeheader()
        for row in rows:
            values = {}
            for k, value in _plain(row).items():
                if isinstance(value, (list, dict)): value = json.dumps(value, ensure_ascii=False, allow_nan=False)
                if isinstance(value, str) and value.lstrip().startswith(('=', '+', '-', '@')): value = "'" + value
                values[k] = value
            writer.writerow(values)


def validate_input(payload, config=None):
    """Pure input/design preflight; does not estimate variance or scan markers."""
    cfg, samples, markers, envs, G, y, C, si, ei, E, K, records, excluded, mapping, names, counts = _validate(payload, config)
    kernels, dropped = _kernels(si, ei, K, records, C, cfg)
    bootstrap = _bootstrap_plan(cfg, markers, G, si, len(y))
    return {'status': 'READY', 'method_id': METHOD_ID, 'analysis_n': len(y),
            'sample_n': len(samples), 'marker_n': len(markers), 'environment_n': len(envs),
            'contrast_pairs_per_marker': len(envs)*(len(envs)-1)//2,
            'planned_contrast_count': len(markers)*len(envs)*(len(envs)-1)//2,
            'random_kernel_names': list(kernels), 'dropped_random_kernels': dropped, 'config': cfg, 'bootstrap': bootstrap}


def example():
    from platform_runtime import registered_example
    document = json.loads((registered_example('gxe_mixed')).read_text(encoding='utf8'))
    request = document.get('request', document)
    return {'method_id': METHOD_ID, 'synthetic': True, **request}


def analyze(payload, config=None, outdir=None):
    """Analyze original JSON payload; never modify inputs or manufacture records."""
    raw = copy.deepcopy(payload); raw_config = copy.deepcopy(config)
    cfg, samples, markers, envs, G, y, C, si, ei, E, K, records, excluded, mapping, covnames, counts = _validate(payload, config)
    kernels, dropped = _kernels(si, ei, K, records, C, cfg)
    bootstrap = _bootstrap_plan(cfg, markers, G, si, len(y))
    W, null = _null(y, C, kernels, cfg)
    contrast_reference = ('estimated_covariance_shape_t' if kernels and cfg['mode'] != 'manual'
                          else 'fixed_covariance_shape_t')
    rows = []
    if W is not None:
        for j, marker in enumerate(markers):
            row = _scan(G[:, j], y, C, si, ei, E, W, envs, cfg, inference_reference=contrast_reference); row['marker_id'] = marker
            row['excluded_missing_genotype_materials'] = [samples[i] for i in row['excluded_missing_genotype_materials']]
            rows.append(row)
        _adjust_marker_tests(rows)
    contrast_family_size = _adjust_contrasts(rows, len(markers)*len(envs)*(len(envs)-1)//2)
    status = 'fit_failed' if W is None else 'complete' if any(r['status'] == 'complete' for r in rows) else 'no_estimable_markers'
    bootstrap = _bootstrap(bootstrap, rows, G, y, C, si, ei, E, kernels, envs, markers, cfg)
    design_names = ['environment:' + e for e in envs] + ['scaled_covariate:' + name for name in covnames]
    design_rows = [{'record_id': records[i]['record_id'], **{name: float(v) for name, v in zip(design_names, C[i])}} for i in range(len(y))]
    result = {'schema': SCHEMA, 'method_id': METHOD_ID, 'status': status, 'rows': rows,
        'config': cfg, 'bootstrap': bootstrap, 'trait': payload.get('trait', ''), 'unit': payload.get('unit', ''), 'environment_order': envs,
        'summary': {'input_observations': len(mapping), 'complete_observations': len(y), 'complete_materials': len(set(si)),
                    'excluded_observations': len(excluded), 'environments': len(envs), 'markers': len(markers),
                    'contrast_pairs_per_marker': len(envs)*(len(envs)-1)//2,
                    'planned_contrast_count': len(markers)*len(envs)*(len(envs)-1)//2,
                    'contrast_family_size': contrast_family_size,
                    'available_contrast_count': sum(v['p_value'] is not None for r in rows for v in r.get('environment_contrasts', [])),
                    'marker_family_size_per_test': len(markers),
                    'contrast_confidence_level': cfg['confidence_level'],
                    'contrast_inference_reference': contrast_reference,
                    'tested_markers': sum(r['status'] == 'complete' for r in rows), 'environment_material_counts': counts},
        'null_model': null, 'random_kernel_names': list(kernels), 'dropped_random_kernels': dropped,
        'observation_map': mapping, 'excluded_records': excluded, 'design_columns': design_names, 'design_rows': design_rows,
        'scope': {'outcome': 'Gaussian quantitative phenotype in its supplied unit',
                  'estimand': 'conditional association per unit supplied 0–2 allele count; environmental effects need not be causal',
                  'main_test': 'homogeneous common slope versus no marker; not the average heterogeneous slope test',
                  'interaction_test': 'environment-specific slopes versus one common slope, conditional on environment/covariates',
                  'joint_test': 'all environment-specific marker slopes versus no marker',
                  'p_reference': 'Gaussian nested-model partial F with one frozen covariance shape; plug-in approximate when null REML estimates shape',
                  'small_sample': 'Optional estimated-null parametric bootstrap for explicitly selected markers; no Kenward–Roger/Satterthwaite correction, genome-wide bootstrap calibration, or longitudinal AR residual model',
                  'multiplicity': 'Full planned marker family separately for main, interaction and joint; failed tests use adjustment-only P=1 and keep raw P unavailable. BY requires valid marginal P values and allows arbitrary dependence. BH additionally requires independence or PRDS, including failures, and is otherwise exploratory. Neither adjustment repairs covariance-estimation or prior-selection error.',
                  'intervals': 'pointwise conditional t intervals; equal-environment average gives equal weight to declared environments',
                  'environment_contrasts': 'Every unordered pair in environment_order, oriented environment_a minus environment_b; GLS coefficient covariance retains cross-environment sampling dependence. These are fitted-model linear contrasts, not independent-environment tests.',
                  'contrast_multiplicity': 'One full planned Holm family for this supplied trait: all supplied markers times all declared environment pairs. Failed/unavailable tests contribute adjustment-only P=1, without inventing raw P values. Validity requires valid marginal P values; prior outcome selection and fitted-covariance approximation remain.',
                  'contrast_intervals': 'Pointwise conditional Student t intervals with full-model residual degrees of freedom. They are not simultaneous intervals; Holm applies to P values only. Existing main/interaction/joint bootstrap P values do not calibrate individual environment contrasts.',
                  'contrast_output_budget': 'At most 256 markers x 66 pairs = 16896 contrast rows. Covariance is stored once per marker in declared environment order; its TSV exports the upper triangle including the diagonal.'},
        'receipt': {'input_sha256': _digest(raw), 'config_sha256': _digest(cfg), 'source_modified': False,
                    'genotype_imputed': False, 'observation_unit': 'one supplied long-table record',
                    'residual_independence': 'conditional on the explicitly selected Gaussian random effects',
                    'covariance_subset_for_missing_genotype': 'principal submatrix of the single frozen null covariance; no marker-specific REML refit',
                    'sample_ids': samples, 'complete_record_ids': [r['record_id'] for r in records],
                    'unused_material_ids': [s for i, s in enumerate(samples) if i not in set(si)],
                    'numpy_version': np.__version__, 'scipy_version': scipy.__version__},
        'provenance': copy.deepcopy(payload.get('provenance', {})), 'references': REFERENCES, 'formulas': FORMULAS, 'files': []}
    if outdir is not None:
        out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
        flat = [] ; effects = []
        for row in rows:
            line = {k: v for k, v in row.items() if k not in ('environment_effects', 'environment_covariance', 'environment_contrasts', 'main', 'interaction', 'joint', 'bootstrap_tests')}
            for test in ('main', 'interaction', 'joint'):
                line.update({test + '_' + k: v for k, v in row.get(test, {}).items()})
            flat.append(line)
            effects.extend({'marker_id': row['marker_id'], **effect} for effect in row.get('environment_effects', []))
        tables = {'gxe_markers.tsv': flat, 'gxe_environment_effects.tsv': effects, 'observation_map.tsv': mapping,
                  'excluded_records.tsv': excluded, 'fixed_design.tsv': design_rows,
                  'variance_components.tsv': [{'component': k, 'variance': v} for k, v in null['components'].items()]}
        if bootstrap['enabled']:
            summaries = []; simulations = []
            for row in rows:
                for test, detail in row.get('bootstrap_tests', {}).items():
                    summaries.append({'marker_id': row['marker_id'], 'test': test,
                        **{k: v for k, v in detail.items() if k not in ('replicates', 'generating_model')}})
                    simulations.extend({'marker_id': row['marker_id'], 'test': test, **rep} for rep in detail['replicates'])
            tables['gxe_bootstrap.tsv'] = summaries
            tables['gxe_bootstrap_replicates.tsv'] = simulations
        for name, table in tables.items(): _write(out / name, table)
        contrast_file = 'gxe_environment_contrasts.tsv'
        covariance_file = 'gxe_environment_covariance.tsv'
        _write(out / contrast_file,
               ({'marker_id': row['marker_id'], **item} for row in rows for item in row.get('environment_contrasts', [])),
               ['marker_id', 'environment_a', 'environment_b', 'beta', 'se', 'df', 'ci_low', 'ci_high',
                't_statistic', 'p_value', 'p_holm', 'inference_reference', 'status'])
        _write(out / covariance_file,
               ({'marker_id': row['marker_id'], 'environment_a': envs[a], 'environment_b': envs[b],
                 'covariance': row['environment_covariance']['covariance'][a][b],
                 'matrix_triangle': 'upper_including_diagonal'}
                for row in rows if 'environment_covariance' in row
                for a in range(len(envs)) for b in range(a, len(envs))),
               ['marker_id', 'environment_a', 'environment_b', 'covariance', 'matrix_triangle'])
        replay = {'payload': raw, 'config': raw_config}
        (out / 'gxe_replay.json').write_text(json.dumps(replay, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
        result['files'] = [*tables, contrast_file, covariance_file, 'gxe_replay.json', 'gxe_mixed.json']
        (out / 'gxe_mixed.json').write_text(json.dumps(_plain(result), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    return _plain(result)


def _native_entry():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True); parser.add_argument('--outdir', required=True)
    from numeric_json import loads as load_scientific_json
    args = parser.parse_args(); request = load_scientific_json(Path(args.input).read_text(encoding='utf8')); request = request.get('request', request)
    result = analyze(request.get('payload', request), request.get('config') if 'payload' in request else None, args.outdir)
    print(json.dumps({'status': result['status'], 'summary': result['summary']}, ensure_ascii=False))
