"""Individual-level conditional and joint association of an explicit design.

This is an observed-design extension inspired by COJO. It is not Manc-COJO,
multiancestry summary-statistics meta-analysis, Bayesian inference, or causal
fine mapping. Genotypes/carrier contrasts are used as supplied; no 2pq/HWE
variance approximation, re-haplotyping, imputation, or automatic ID matching.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from scipy import linalg, optimize, stats
from numeric_result import legacy_json_value as _plain

SCHEMA = 'oryvia.conditional_joint.v1'
MAX_SAMPLES = 800
MAX_MARKERS = 10000
PAYLOAD_KEYS = {'sample_ids', 'genotype', 'marker_ids', 'phenotype', 'covariates',
                'covariate_names', 'kinship', 'trait', 'provenance'}
CONFIG_KEYS = {'mode', 'max_signals', 'alpha', 'kinship_h2', 'projection_reference'}
REFERENCES = [
    {'id': 'Wang2026', 'title': 'Wang et al. (2026). Multiancestry conditional and joint analysis applied to GWAS summary statistics',
     'url': 'https://doi.org/10.1038/s41588-026-02799-1',
     'supports': 'Conditional analysis, joint refitting, forward/backward selection, and distinction from fine mapping; the present individual-level implementation is an adaptation.'},
    {'id': 'Wang2026Supplement', 'title': 'Wang et al. supplementary methods and notes',
     'url': 'https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs41588-026-02799-1/MediaObjects/41588_2026_2799_MOESM1_ESM.pdf',
     'supports': 'Methods 1, Notes 4, 6 and 8: explicit model assumptions, numerical safeguards, observed genotype variance, and conditional association versus credible sets.'},
    {'id': 'MancCOJOOfficial', 'title': 'Official Manc-COJO software and input documentation',
     'url': 'https://light156.github.io/multi-ancestry-COJO-docs/',
     'supports': 'Separate cohort-specific GWAS summary statistics and matched LD inputs are required by the official multiancestry workflow.'},
    {'id': 'Schwarz1978', 'title': 'Schwarz (1978). Estimating the Dimension of a Model',
     'url': 'https://doi.org/10.1214/aos/1176344136',
     'supports': 'BIC model dimension penalty; the optional BIC path is exploratory selection, with no selective-inference guarantee.'},
    {'id': 'Kang2010', 'title': 'Kang et al. (2010). Variance component model to account for sample structure in genome-wide association studies',
     'url': 'https://doi.org/10.1038/ng.548',
     'supports': 'Optional kinship covariance adjustment; the fixed or null-REML covariance is held constant throughout the selection path.'},
]
FORMULAS = [{'id': 'observed_model',
  'latex': 'y=C\\gamma+X_S\\beta_S+e,\\quad e\\sim N(0,\\sigma^2\\Omega),\\quad \\Omega=(1-h)I+hK_0',
  'meaning': 'C includes an intercept. K0 is the supplied PSD kinship divided by its mean diagonal. h is fixed '
             'or fitted under the null and then held fixed.',
  'symbols': ['n: aligned admitted observations; C∈Rⁿˣᵠ: independent nuisance columns including an intercept; '
              'γ∈Rᵠ: nuisance coefficients.',
              'S: currently selected unique genotype-column representatives; X_S∈Rⁿˣ|S|: their supplied binary '
              'carrier or 0…2 dosage columns; β_S: original-unit joint coefficients.',
              'K₀: supplied symmetric PSD relationship matrix normalized to mean diagonal one; Ω=(1−h)I+hK₀ is '
              'its dimensionless positive-definite background covariance shape.',
              'σ²>0: noise variance scale; e∈Rⁿ: zero-mean Gaussian error. h is an explicit fixed fraction or '
              'a null-REML estimate frozen throughout forward/backward selection.',
              'Exact duplicate genotype columns use one deterministic representative ID and retain all '
              'members; the model identifies an aggregate coefficient for their common column, not separate '
              'member effects.'],
  'units': 'y and e carry phenotype units; σ² has squared phenotype units; Ω and K₀ are dimensionless. β_S is '
           'phenotype per supplied genotype unit; no HWE 2pq variance conversion is inserted.',
  'assumptions': ['The supplied rows and genotype columns are aligned, finite and interpreted as the declared '
                  'observed design; no automatic imputation, re-haplotyping or ID matching is performed.',
                  'Ω is fixed within the selection path. A null-REML estimate is a plug-in covariance choice '
                  'and does not yield an exact known-covariance sampling guarantee.',
                  'Selected-model association concerns the supplied candidate universe and nuisance design, '
                  'without a causal or multiancestry-summary-statistics interpretation.'],
  'reference_urls': ['https://doi.org/10.1038/s41588-026-02799-1', 'https://doi.org/10.1038/ng.548']},
 {'id': 'conditional_test',
  'latex': 'z_j=M_A\\Omega^{-1/2}x_j,\\ r=M_A\\Omega^{-1/2}y,\\ \\hat\\beta_j=z_j^Tr/(z_j^Tz_j)',
  'meaning': 'Both genotype and phenotype are residualized against the current whitened joint design A; the '
             'coefficient remains in original phenotype/genotype units.',
  'symbols': ['W=Ω⁻¹/² in this expression denotes a whitening factor satisfying WΩWᵀ=I; the implementation '
              'uses the symmetric spectral inverse square root of the supplied covariance shape.',
              'A=W[C,X_S]∈Rⁿˣʳ: current full-rank whitened nuisance-plus-selected design; r=rank(A). '
              'M_A=I−A(AᵀA)⁻¹Aᵀ is its orthogonal residual projector.',
              'x_j∈Rⁿ: supplied candidate genotype column outside S; z_j=M_AWx_j∈Rⁿ and r_y=M_AWy∈Rⁿ (the '
              'formula labels r_y as r).',
              'β̂_j=(z_jᵀr_y)/(z_jᵀz_j): partial regression coefficient after conditioning on the current '
              'selected design. The denominator is squared residualized observed genotype information.'],
  'units': 'z_j retains the supplied genotype unit under dimensionless Ω; r_y retains phenotype units; β̂_j is '
           'phenotype per original genotype unit. The projector, correlation tests and numerical rank '
           'tolerances are dimensionless.',
  'assumptions': ['z_jᵀz_j is numerically resolved and positive; a covariate-absorbed or dependent candidate '
                  'is excluded by the recorded rank guard.',
                  'The conditional mean is correctly specified for the tested fixed augmented model. QR '
                  'residualization implements the projector without explicit normal-equation inversion.',
                  'A coefficient computed along an outcome-selected path is conditional on that selected '
                  'model; this identity supplies no adjustment for the search that chose it.'],
  'reference_urls': ['https://doi.org/10.1038/s41588-026-02799-1', 'https://doi.org/10.1038/ng.548']},
 {'id': 'conditional_se',
  'latex': '\\mathrm{SE}(\\hat\\beta_j)=\\sqrt{\\frac{\\mathrm{RSS}_{S+j}}{n-\\mathrm{rank}(A)-1}\\frac{1}{z_j^Tz_j}}',
  'meaning': 'The two-sided conditional t test uses the augmented model residual degrees of freedom. Inference '
             'is conditional on the covariance and selected model.',
  'symbols': ['RSS_{S+j}=‖W(y−[C,X_S,x_j]θ̂)‖²: residual sum of squares from the augmented whitened joint fit, '
              'not the pre-addition residual sum of squares.',
              'A=W[C,X_S], r_A=rank(A), ν=n−r_A−1>0: augmented residual degrees of freedom after one resolved '
              'added candidate.',
              'z_j=M_AWx_j; σ̂²=RSS_{S+j}/ν; SE_j=√(σ̂²/(z_jᵀz_j)). The t statistic β̂_j/SE_j uses Student t_ν '
              'for the fixed correct Gaussian covariance model.',
              'The implementation tests eligible unique representatives, applies the declared per-step '
              'threshold or exploratory BIC path, and jointly refits retained signals.'],
  'units': 'RSS and σ̂² have squared phenotype units; z_jᵀz_j has squared genotype units; SE_j has phenotype '
           'per genotype units. The t statistic, its reference degrees of freedom and the resulting '
           'conditional p-value are dimensionless.',
  'assumptions': ['Positive resolved augmented RSS, full augmented rank and ν>0 are needed; numerically exact '
                  'fits do not manufacture an arbitrarily precise finite standard error.',
                  'Exact fixed-model t calibration requires Gaussian errors, a correct fixed Ω and a '
                  'model/candidate chosen independently of these evaluated outcomes.',
                  'Outcome-estimated Ω and adaptive forward/backward selection produce conditional plug-in '
                  'results; the per-step Bonferroni denominator is not a guarantee of global pathwise family '
                  'error control.'],
  'reference_urls': ['https://doi.org/10.1038/s41588-026-02799-1', 'https://doi.org/10.1038/ng.548']},
 {'id': 'bic',
  'latex': '\\mathrm{BIC}=n\\log(\\mathrm{RSS}/n)+\\log|\\Omega|+k\\log n',
  'meaning': 'A model-independent Gaussian constant is omitted. k counts full design rank and noise variance, '
             'plus one fitted null covariance fraction when applicable.',
  'symbols': ['n: the same observations for every candidate model; RSS: augmented or current GLS residual sum '
              'of squares at the Gaussian maximum-likelihood noise scale RSS/n.',
              'Ω: covariance shape fixed through the path; log|Ω| is the corresponding determinant term, '
              'retained when comparing declared covariance specifications.',
              'k=rank([C,X_S])+1+I(h estimated under the null): counted mean coefficients, noise variance and, '
              'when applicable, the estimated null covariance fraction.',
              'The data_driven path accepts a numerically resolved strict decrease in BIC; its 10⁻¹⁰ '
              'comparison tolerance is a numerical decision tolerance, not a biological effect threshold.'],
  'units': 'BIC differences are dimensionless when cohort, phenotype unit and covariance normalization are '
           'shared. Absolute BIC omits a common Gaussian constant; a common phenotype-unit rescaling adds a '
           'model-independent constant.',
  'assumptions': ['Models use the same observed outcomes and an admissible Gaussian likelihood with positive '
                  'residual variance; rank, not raw column count, defines mean-model dimension.',
                  'The null-fitted covariance fraction is counted once and held fixed, rather than '
                  're-estimated independently in every selected model.',
                  'This exploratory model-comparison path is not a posterior model probability, calibrated '
                  'Bayes factor, selective p-value or simultaneous uncertainty statement.',
                  'Classical large-sample BIC interpretation requires its regular likelihood assumptions; the '
                  'implemented finite adaptive search does not itself prove consistent variable selection.'],
  'reference_urls': ['https://doi.org/10.1214/aos/1176344136',
                     'https://doi.org/10.1038/s41588-026-02799-1',
                     'https://doi.org/10.1038/ng.548']},
 {'id': 'conditional_joint.numeric_coordinates',
  'latex': r'y_i^*=((y_i-o)-d)/a,\quad r_{S+j}^*=r_S^*-z_j\widehat\beta_j^*,\quad \log\mathrm{RSS}_S=2\log a+2\log\|r_S^*\|_2',
  'meaning': 'Response centering/scaling and direct augmented residual evaluation preserve the same observed-design model while avoiding dimensional zero thresholds and subtraction of nearly equal residual energies.',
  'symbols': ['o is the first supplied response, d=mean_i(y_i-o), and a=max_i|(y_i-o)-d|>0. These are stored numerical coordinates, not biological parameters.',
              'W is the fixed symmetric whitening factor; r_S^*=M_A W y^* and z_j=M_A W x_j refer to the current whitened design.',
              'beta_j^* is the conditional coefficient in standardized response units. Original coefficients and SE multiply by a and undo the recorded genotype column norm.',
              'A numerically unresolved residual satisfies ||r_S^*|| <= tau_num ||W y^*||, with tau_num=64 epsilon_binary64 max(n,rank(A)). This norm-relative bound contains no dimensional floor of one.',
              'Original-unit BIC equals standardized-response BIC + 2n log(a); comparisons use the standardized form to avoid subtracting a common unit constant.'],
  'units': 'y* and numerical residual norms are dimensionless; restored RSS has squared phenotype units. log RSS records the numerical magnitude in the declared unit, not a unit-free scientific quantity.',
  'assumptions': ['An automatic intercept makes centering an affine reparameterization of the same model. The covariance shape and candidate universe remain unchanged.',
                  'The tolerance is a numerical resolution setting, not a residual-variance prior or a significance threshold. A boundary model is displayed diagnostically with SE, t and P withheld.',
                  'Augmented residuals are evaluated in blocks of at most 256 candidate columns; no marker is omitted. Nonzero unrepresentable original-unit RSS keeps its log magnitude and status rather than a false zero.',
                  'Input quantization cannot be reversed. Original-unit fitted values round separately; residuals are computed before restoring a large response origin.'],
  'reference_urls': ['https://doi.org/10.1038/s41588-026-02799-1','https://doi.org/10.1214/aos/1176344136']}]


PROJECTION_FORMULAS = [
    {'id':'conditional_joint.full_panel_projection',
     'latex':r'A=[C,X],\quad v_j=(I-CC^+)x_j,\quad q_j=v_j^\top v_j,\quad c_j=A^\top v_j/q_j,\quad\theta_j^*=v_j^\top\mu/q_j=c_j^\top\beta_A',
     'meaning':'For the complete prespecified input panel and mean mu in col(A), the target is a covariate-adjusted fixed-design mean projection, not a selected joint coefficient or causal effect. The full-model contrast estimate equals the original marginal FWL estimate.'},
    {'id':'conditional_joint.full_panel_projection_t',
     'latex':r'\widehat\theta_j=c_j^\top A^+y= v_j^\top y/q_j,\quad s_A^2=\|y-AA^+y\|^2/\nu,\quad\nu=n-\operatorname{rank}(A)>0,\quad\widehat\theta_j\pm t_{\nu,1-\alpha_R/2}\,s_A/\sqrt{q_j}',
     'meaning':'The full-panel residual variance estimates independent noise variance. Since v_j lies in col(A), the Gaussian projection error is independent of the full-model residual sum of squares; this gives a pointwise Student t reference under the stated full-mean assumptions.'},
]
for _formula in PROJECTION_FORMULAS:
    _formula.update(
        symbols=['C: full-rank supplied nuisance design with automatic intercept; X: every supplied marker column in its original order, without forward/backward selection.',
                 'A=[C,X], beta_A: full-panel mean coefficients; mu=E[y|A]=A beta_A. v_j=M_C x_j and q_j=||v_j||^2>0.',
                 'theta_j*: fixed-design marginal projection of the complete mean; theta_hat_j is not the jth full-model coefficient.',
                 'nu=n-rank(A); s_A^2: full-model residual noise variance; confidence_level=1-alpha_R is separate from the selection alpha.',
                 'Numerical X-column L2 balancing preserves col(A). Contrasts are computed in that basis with nuisance coordinates exactly zero, then restored to each original genotype unit.'],
        units='Effect, standard error and interval endpoints use original phenotype units per supplied genotype unit. RSS and s_A^2 use squared phenotype units. t and alpha_R are dimensionless.',
        assumptions=['The complete admitted design, including sample inclusion, panel choice and covariate preprocessing, was chosen independently of the evaluated outcome; the software records a user declaration, not independent verification.',
                     'Independent homoscedastic Gaussian errors with strictly positive variance; the full conditional mean lies in the supplied complete panel plus covariates. Omitted mean terms or heteroscedasticity invalidate this exact reference.',
                     'First implementation requires no supplied kinship matrix, h=0, finite aligned inputs, full column rank, n greater than the full column count and numerically resolved positive full-panel RSS.',
                     'Pointwise confidence intervals only; no simultaneous, selective, Bayesian-posterior or causal guarantee. Do not insert this variance into an EB refit automatically.'],
        reference_urls=['https://journal.r-project.org/articles/RJ-2015-016/','https://doi.org/10.1111/j.2517-6161.1965.tb00608.x'],
        source_anchors=['conditional_joint.py:_projection_reference','estimable_gls.py:intervals'])


def _ids(values, length, name):
    if not isinstance(values, list) or len(values) != length:
        raise ValueError(name + ' must match its matrix dimension')
    if any(not isinstance(s, str) or not s.strip() or len(s) > 500 for s in values):
        raise ValueError(name + ' must contain non-empty string identifiers')
    if len(set(values)) != length: raise ValueError(name + ' must be unique')
    return list(values)


def _numeric(value, name, ndim):
    try:
        obj = np.asarray(value, dtype=object)
        if obj.ndim != ndim: raise ValueError(name + ' has the wrong number of dimensions')
        if any(isinstance(x, (str, bool, dict, list)) or x is None for x in obj.flat):
            raise ValueError(name + ' requires finite numeric values; no text, booleans or missing values')
        array = np.asarray(value, dtype=float)
    except (TypeError, OverflowError) as exc:
        raise ValueError(name + ' must be a rectangular numeric array') from exc
    if not np.isfinite(array).all(): raise ValueError(name + ' requires finite numeric values; missing values are not imputed')
    if np.any(np.abs(array) > 1e100): raise ValueError(name + ' magnitude exceeds stable numeric arithmetic')
    return array


def _column_norms(matrix):
    """Euclidean column norms without squaring the dimensional inputs first."""
    maximum = np.max(np.abs(matrix), axis=0)
    normalized = matrix/np.where(maximum > 0, maximum, 1.)
    return maximum*np.sqrt(np.sum(normalized*normalized, axis=0))


def _validated(payload):
    if not isinstance(payload, dict): raise ValueError('Input must be an object')
    if set(payload)-PAYLOAD_KEYS-{'config'}: raise ValueError('Unknown conditional/joint input fields')
    X = _numeric(payload.get('genotype'), 'genotype', 2)
    n, p = X.shape
    if not 5 <= n <= MAX_SAMPLES or not 1 <= p <= MAX_MARKERS:
        raise ValueError('genotype requires 5 to 800 samples and 1 to 10000 markers')
    if np.any((X < 0) | (X > 2)):
        raise ValueError('genotype requires declared binary carriers or dosage values between 0 and 2; no thresholding is performed')
    sample_ids = _ids(payload.get('sample_ids'), n, 'sample_ids')
    marker_ids = _ids(payload.get('marker_ids'), p, 'marker_ids')
    y = _numeric(payload.get('phenotype'), 'phenotype', 1)
    if y.shape != (n,): raise ValueError('phenotype must contain one value per supplied sample, in the same order')
    raw_C = payload.get('covariates')
    if raw_C is None or (isinstance(raw_C, list) and len(raw_C) == 0):
        C = np.empty((n, 0)); names = payload.get('covariate_names', [])
        _ids(names, 0, 'covariate_names')
    else:
        C = _numeric(raw_C, 'covariates', 2)
        if C.shape[0] != n: raise ValueError('covariates must have the same ordered samples as genotype')
        names = _ids(payload.get('covariate_names'), C.shape[1], 'covariate_names')
    if 'intercept' in [s.lower() for s in names]:
        raise ValueError('An intercept is added automatically; do not supply an intercept covariate')
    C = np.column_stack((np.ones(n), C)); names = ['intercept'] + list(names)
    if C.shape[1] > n - 3: raise ValueError('Covariates leave fewer than three null residual degrees of freedom')
    scales = _column_norms(C)
    if np.any(scales == 0) or np.linalg.matrix_rank(C / np.where(scales, scales, 1)) != C.shape[1]:
        raise ValueError('Covariates including the automatic intercept must have full column rank; remove constant or dependent columns explicitly')
    K = None; kinship_info = {'provided': False}
    if payload.get('kinship') is not None:
        K = _numeric(payload['kinship'], 'kinship', 2)
        if K.shape != (n, n): raise ValueError('kinship must be n by n in the exact supplied sample_ids order')
        input_scale=float(np.max(np.abs(K)))
        if input_scale<=0:raise ValueError('kinship must have a positive mean diagonal')
        scaled=K/input_scale
        if np.max(np.abs(scaled-scaled.T)) > 1e-10: raise ValueError('kinship must be symmetric')
        K = (scaled+scaled.T)/2
        ev, U = np.linalg.eigh(K)
        eigen_tol = np.finfo(float).eps*n*float(np.max(np.abs(ev)))*64
        if ev[0] < -eigen_tol: raise ValueError('kinship must be positive semidefinite')
        trace_mean = float(np.trace(K)/n)
        if trace_mean <= 0: raise ValueError('kinship must have a positive mean diagonal')
        clipped = bool(np.any(ev < 0))
        K = (U * np.maximum(ev, 0)) @ U.T
        K /= np.trace(K)/n
        original_mean=trace_mean*input_scale;original_minimum=float(ev[0])*input_scale
        kinship_info = {'provided': True, 'normalization': 'K / mean(diag(K))',
                        'input_mean_diagonal': original_mean if original_mean>0 else None,
                        'input_mean_diagonal_log':math.log(trace_mean)+math.log(input_scale),
                        'minimum_input_eigenvalue':original_minimum if original_minimum!=0 or ev[0]==0 else None,
                        'input_max_absolute_scale':input_scale,
                        'minimum_scaled_eigenvalue':float(ev[0]),'scaled_psd_roundoff_tolerance':eigen_tol,
                        'validation_coordinates':'Input divided by its positive maximum absolute entry before symmetry and relative PSD checks; no unit floor of one.',
                        'numerical_negative_eigenvalues_clipped': clipped,
                        'alignment': 'Caller-declared sample_ids order; no automatic matching.'}
    trait = payload.get('trait', 'phenotype')
    if not isinstance(trait, str) or not trait.strip(): raise ValueError('trait must be a non-empty string')
    provenance = payload.get('provenance', {})
    if not isinstance(provenance, (dict, str)): raise ValueError('provenance must be an object or a source description')
    try: json.dumps(provenance, allow_nan=False)
    except (TypeError, ValueError) as exc: raise ValueError('provenance must contain finite JSON data') from exc
    return X, y, C, sample_ids, marker_ids, names, K, kinship_info, trait, copy.deepcopy(provenance)


def validate_input(payload, config=None):
    X, y, C, samples, markers, names, K, kinship, trait, provenance = _validated(payload)
    cfg = _settings(config if config is not None else payload.get('config'), len(y), C.shape[1], K is not None)
    return {'valid': True, 'schema': SCHEMA, 'sample_n': len(samples), 'marker_n': len(markers),
            'covariate_rank_including_intercept': C.shape[1], 'null_residual_df': len(y)-C.shape[1],
            'trait': trait, 'kinship': kinship, 'config': cfg,
            'alignment': 'All arrays are accepted only in the caller-declared sample order; identifiers are never inferred or joined.'}


def _settings(config, n, q, has_K):
    if config is None: config = {}
    if not isinstance(config, dict): raise ValueError('config must be an object')
    if set(config) - CONFIG_KEYS:
        raise ValueError('Unknown conditional/joint config key')
    mode = config.get('mode', 'default')
    if mode not in ('default', 'manual', 'data_driven'): raise ValueError('mode must be default, manual or data_driven')
    maximum = config.get('max_signals', 10)
    if isinstance(maximum, bool) or not isinstance(maximum, (int, float)) or not math.isfinite(maximum) or int(maximum) != maximum or not 1 <= maximum <= 50:
        raise ValueError('max_signals must be an integer from 1 to 50')
    alpha = config.get('alpha', .05)
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError('alpha must lie strictly between zero and one')
    h = config.get('kinship_h2', 0.)
    if h != 'null_reml':
        if isinstance(h, bool) or not isinstance(h, (int, float)) or not math.isfinite(h) or not 0 <= h < 1:
            raise ValueError('kinship_h2 must be a number in [0,1) or null_reml')
        h = float(h)
    if not has_K and h != 0:
        raise ValueError('A positive or null-REML kinship_h2 requires a supplied aligned kinship matrix')
    settings = {'mode': mode, 'max_signals': int(maximum),
            'effective_max_signals': min(int(maximum), n-q-2), 'alpha': float(alpha),
            'kinship_h2': h, 'selection': 'bic_forward_backward' if mode == 'data_driven' else 'conditional_t_forward_backward'}
    if 'projection_reference' in config:
        ref=config['projection_reference']
        if not isinstance(ref,dict) or set(ref)-{'enabled','panel_source','selection_independent_of_outcome','confidence_level'}:
            raise ValueError('projection_reference requires only enabled, panel_source, selection_independent_of_outcome and confidence_level')
        enabled=ref.get('enabled',False);independent=ref.get('selection_independent_of_outcome',False)
        if type(enabled) is not bool or type(independent) is not bool:
            raise ValueError('Projection reference enabled and selection_independent_of_outcome must be Boolean')
        mass=ref.get('confidence_level',.95)
        if isinstance(mass,bool) or not isinstance(mass,(int,float)) or not math.isfinite(mass) or not 0<mass<1:
            raise ValueError('Projection confidence_level must be a finite number strictly between zero and one')
        source=ref.get('panel_source','')
        if not isinstance(source,str) or len(source)>2000 or (enabled and not source.strip()):
            raise ValueError('Enabled projection reference requires a nonempty panel_source description of at most 2000 characters')
        if enabled:
            settings['projection_reference']={'enabled':True,'panel_source':source,
                'selection_independent_of_outcome':independent,'confidence_level':float(mass)}
    return settings


def _projection_reference(X,response,C,sample_ids,marker_ids,names,K,cfg,response_scale,trait):
    """Complete-panel t reference with direct FWL mean and full-model noise.

    The estimable-contrast identity defines the target. Its equivalent FWL
    expression avoids subtracting poorly resolved full-panel coefficients when
    the admitted panel is nearly collinear. No selected marker list is used.
    """
    from estimable_gls import factor_design,intervals
    ref=cfg['projection_reference'];n,p=X.shape;q=C.shape[1]
    def array_digest(a):
        a=np.asarray(a,dtype='<f8')
        return hashlib.sha256(str(a.shape).encode()+a.tobytes(order='C')).hexdigest()
    axes={'sample_ids':sample_ids,'marker_ids':marker_ids,'covariate_names':names,'trait':trait}
    out={'schema':'oryvia.fixed_design_projection_reference.v1','status':'not_available','reason':None,'rows':[],
         'estimand':'fixed_design_conditional_mean_projection','interval_type':'pointwise_frequentist_t',
         'confidence_level':ref['confidence_level'],'panel_source':ref['panel_source'],
         'selection_independent_of_outcome':ref['selection_independent_of_outcome'],
         'source_verification':'user_declared_not_independently_verified',
         'panel_scope':'Every column of this supplied genotype panel, before forward/backward selection; not every unsubmitted workstation variant.',
         'sample_n':n,'input_marker_n':p,'covariate_n_including_intercept':q,
         'sample_ids':list(sample_ids),'marker_ids':list(marker_ids),'design_column_n':q+p,
         'design_rank':None,'residual_df':None,'full_panel_rss':None,'log_full_panel_rss':None,
         'identity':{'axes_sha256':hashlib.sha256(json.dumps(axes,ensure_ascii=False,sort_keys=True).encode()).hexdigest(),
                     'genotype_sha256':array_digest(X),'covariates_sha256':array_digest(C),
                     'observed_sample_mask_sha256':hashlib.sha256(np.ones(n,dtype=np.uint8).tobytes()).hexdigest(),
                     'observed_sample_mask':'All supplied rows admitted; inputs must be finite. Any upstream exclusions remain part of the caller-declared design.',
                     'module_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
         'units':'Original phenotype units per supplied genotype unit; no favorable-direction flip is applied here.',
         'assumptions':PROJECTION_FORMULAS[0]['assumptions'],
         'formulas':copy.deepcopy(PROJECTION_FORMULAS),
         'posterior_or_primary_estimates_modified':False}
    if not ref['selection_independent_of_outcome']:
        out['reason']='outcome_independent_complete_design_not_declared';return out
    if K is not None or cfg['kinship_h2']!=0:
        out['reason']='independent_errors_without_supplied_kinship_required';return out
    if q+p>=n:
        out['reason']='sample_n_must_exceed_full_panel_column_n';return out
    scales=_column_norms(X);scales=np.where(scales>0,scales,1.)
    Z=X/scales;A=np.column_stack((C,Z));V=np.eye(n)
    geometry=factor_design(A,V)['public']
    out.update(geometry=geometry,design_rank=geometry['design_rank'],residual_df=geometry['residual_df'],
               panel_numerical_column_scales=scales.tolist())
    if not geometry['full_design_rank']:
        out['reason']='complete_panel_is_not_full_column_rank';return out
    Q=linalg.qr(C/_column_norms(C),mode='economic')[0]
    v=Z-Q@(Q.T@Z);norms=np.array([linalg.norm(v[:,j]) for j in range(p)])
    if np.any(norms<=0):
        out['reason']='projection_genotype_information_not_resolved';return out
    contrasts=[]
    for j in range(p):
        # Nuisance coordinates are theoretically zero; set them exactly so a
        # response-origin shift cannot amplify a QR roundoff residual.
        c=np.r_[np.zeros(q),(Z.T@(v[:,j]/norms[j]))/norms[j]]
        contrasts.append({'coefficients':c})
    # Keep both response and marker coordinates normalized until the final
    # combined restoration. Restoring a subnormal phenotype first would round
    # away information that is representable after division by a tiny dosage.
    fit=intervals(A,response,V,contrasts,mass=ref['confidence_level'],response_scale=1.)
    out['full_model_reference']={k:v for k,v in fit.items() if k not in ('rows','formulas','references')}
    out['full_model_reference']['contrast_coordinate_system']='Normalized response and numerically balanced marker units; noise and variance diagnostics in this object are normalized response units. Output rows and full_panel_rss below restore original units in one combined operation.'
    out['full_model_reference']['original_response_unit_scale']=response_scale
    if 'log_residual_variance' in fit:
        log_rss=fit['log_residual_variance']+math.log(fit['residual_df'])+2*math.log(response_scale);out['log_full_panel_rss']=log_rss
        try:rss=math.exp(log_rss)
        except OverflowError:rss=math.inf
        if math.isfinite(rss) and rss>0:out['full_panel_rss']=rss
        out['full_panel_rss_status']='finite' if out['full_panel_rss'] is not None else 'outside_binary64_range_log_retained'
    if fit['status']!='available':
        out['reason']=fit['reason'];return out
    unresolved=[]
    critical=float(stats.t.isf((1-ref['confidence_level'])/2,fit['residual_df']))
    full_noise=fit['residual_standard_deviation']
    for row in fit['rows']:
        j=row['contrast_index'];values={}
        mean=float((v[:,j]/norms[j])@response)/norms[j]
        se=full_noise/norms[j]
        normalized={'mean':mean,'standard_error':se,'lower':mean-critical*se,'upper':mean+critical*se}
        try:
            for key in ('mean','standard_error','lower','upper'):
                val=normalized[key]
                # Exponent-separated multiplication/division avoids a tiny or
                # huge intermediate response unit before marker-unit recovery.
                vm,ve=math.frexp(val);ym,ye=math.frexp(response_scale);xm,xe=math.frexp(scales[j])
                restored=math.ldexp(vm*ym/xm,ve+ye-xe)
                if not math.isfinite(restored) or (val!=0 and restored==0):raise ValueError('Original-unit range')
                values[key]=restored
            if values['standard_error']<=0 or not values['lower']<values['upper']:raise ValueError('Original-unit interval width')
        except (ValueError,OverflowError):
            unresolved.append(marker_ids[j]);continue
        log_information=2*(math.log(norms[j])+math.log(scales[j]))
        try:information=math.exp(log_information)
        except OverflowError:information=math.inf
        out['rows'].append({'marker_id':marker_ids[j],**values,'df':fit['residual_df'],
            'confidence_level':ref['confidence_level'],'log_residual_genotype_information':log_information,
            'residual_genotype_information':information if math.isfinite(information) and information>0 else None,
            'contrast_balanced_coordinates_sha256':array_digest(contrasts[j]['coefficients'])})
    out['available_target_n']=len(out['rows']);out['requested_target_n']=p
    out['original_unit_unresolved_marker_ids']=unresolved
    out['status']='available' if len(out['rows'])==p else 'not_available'
    out['reason']='full_panel_projection_t_intervals_computed' if len(out['rows'])==p else 'not_all_original_unit_projection_intervals_resolved'
    return out


def _whiten(y, C, X, K, h):
    if h == 0: return y.copy(), C.copy(), X.copy(), 0.
    ev, U = np.linalg.eigh(K)
    variance = (1-h)+h*ev
    if variance.min() <= 0: raise ValueError('Requested kinship covariance is not positive definite')
    H = (U * (1/np.sqrt(variance))) @ U.T
    return H@y, H@C, H@X, float(np.log(variance).sum())


def _null_h(y, C, K):
    scales = _column_norms(C)
    ev, U = np.linalg.eigh(K); Uy = U.T@y; UC = U.T@(C/scales)
    n, q = C.shape; df = n-q
    def objective(h):
        d = (1-h)+h*ev
        c = UC/np.sqrt(d[:, None]); yy = Uy/np.sqrt(d)
        Q, R = linalg.qr(c, mode='economic')
        diagonal = np.abs(np.diag(R))
        if np.any(diagonal <= np.finfo(float).eps*max(c.shape)*64):return math.inf
        residual = yy-Q@(Q.T@yy)
        rss = float(residual@residual)
        log_c = 2*math.fsum(math.log(float(v)) for v in diagonal)+2*math.fsum(math.log(float(v)) for v in scales)
        if rss <= 0: return math.inf
        return .5*(float(np.log(d).sum())+float(log_c)+df*math.log(rss/df))
    grid = np.linspace(0, 1-1e-6, 21)
    vals = [objective(float(h)) for h in grid]
    best = min(range(len(grid)), key=lambda i: vals[i])
    low, high = grid[max(0, best-1)], grid[min(20, best+1)]
    candidates = [(float(grid[best]), vals[best])]
    if high > low:
        fit = optimize.minimize_scalar(objective, bounds=(float(low), float(high)), method='bounded', options={'xatol': 1e-7})
        if fit.success and math.isfinite(float(fit.fun)): candidates.append((float(fit.x), float(fit.fun)))
    h, value = min(candidates, key=lambda pair: pair[1])
    if not math.isfinite(value): raise ValueError('Null REML could not estimate a finite covariance')
    return h, {'method': 'null_profile_REML_grid_and_bounded_refinement', 'objective': value,
               'grid_points': 21, 'numerical_upper_bound': 1-1e-6,
               'at_boundary': bool(h == 0 or h >= (1-1e-6)-1e-7),
               'scope': 'Covariance fraction fitted from y and C only, then fixed for all marker comparisons; parameter uncertainty is not propagated.'}


def _fit(y, C, Z, selected, logdet, extra_k):
    A = np.column_stack((C, Z[:, selected])) if selected else C.copy()
    scale = _column_norms(A)
    As = A / scale
    Q, R = linalg.qr(As, mode='economic')
    if np.min(np.abs(np.diag(R))) <= np.finfo(float).eps*max(As.shape)*64:
        raise ValueError('Joint design is rank deficient at numerical precision')
    response_scale = float(np.max(np.abs(y))) or 1.
    response = y/response_scale
    with np.errstate(over='ignore',invalid='ignore'):
        coef = (linalg.solve_triangular(R, Q.T@response)/scale)*response_scale
    if not np.isfinite(coef).all():raise ValueError('Joint coefficient coordinates exceed numeric range; rescale covariate units')
    centered_residual = response-Q@(Q.T@response)
    residual = centered_residual*response_scale
    root = math.hypot(*(float(v) for v in centered_residual))
    log_rss = 2*(math.log(root)+math.log(response_scale)) if root else None
    rss = (root*response_scale)**2; n = len(y); rank = A.shape[1]; df = n-rank
    invR = linalg.solve_triangular(R, np.eye(rank))
    inverse_sd = np.asarray([math.hypot(*(float(v) for v in row)) for row in invR])/scale
    se = (root/math.sqrt(df)*inverse_sd)*response_scale
    if not np.isfinite(se).all():raise ValueError('Joint uncertainty coordinates exceed numeric range; rescale covariate units')
    relative_floor = np.finfo(float).eps*max(As.shape)*64
    exact = root <= relative_floor*math.hypot(*(float(v) for v in response))
    t = np.divide(coef, se, out=np.zeros_like(coef), where=se > 0)
    p = stats.t.sf(np.abs(t), df)*2
    bic = -math.inf if exact else n*(log_rss-math.log(n))+logdet+(rank+1+extra_k)*math.log(n)
    return {'Q': Q, 'coef': coef, 'se': se, 'p': p, 't': t, 'rss': rss, 'df': df,
            'bic': bic, 'rank': rank, 'residual': residual, 'exact': exact,
            'log_rss': log_rss, 'residual_norm_relative_tolerance': relative_floor}


def _scan(y, C, Z, selected, fit, eligible, logdet, extra_k):
    Q = fit['Q']; residual = fit['residual']
    zx = Z-Q@(Q.T@Z)
    norms = np.sum(zx*zx, axis=0)
    rank_tol = (np.finfo(float).eps*max(Z.shape[0], C.shape[1]+len(selected)+1)*64)**2
    ok = eligible.copy(); ok[selected] = False; ok &= norms > rank_tol
    g = zx.T@residual
    df = fit['df']-1
    beta = np.divide(g, norms, out=np.zeros_like(g), where=norms > rank_tol)
    # RSS - explained gain cancels for a strong but noisy marker. Directly
    # form augmented residuals in bounded column blocks instead; both describe
    # the same Frisch-Waugh-Lovell fit in exact arithmetic.
    rss = np.full(Z.shape[1], np.nan)
    for start in range(0, Z.shape[1], 256):
        stop = min(start+256, Z.shape[1])
        augmented = residual[:, None]-zx[:, start:stop]*beta[None, start:stop]
        rss[start:stop] = np.sum(augmented*augmented, axis=0)
    relative_floor = np.finfo(float).eps*max(len(y),fit['rank']+1)*64
    exact = np.sqrt(rss) <= relative_floor*math.hypot(*(float(v) for v in y))
    se = np.sqrt(np.divide(rss/df, norms, out=np.zeros_like(g), where=norms > rank_tol))
    stat = np.divide(np.abs(beta), se, out=np.full_like(beta, np.inf), where=se > 0)
    p = 2*stats.t.sf(stat, df); p[~ok] = np.nan
    with np.errstate(divide='ignore'):
        bic = len(y)*np.log(rss/len(y))+logdet+(fit['rank']+2+extra_k)*math.log(len(y))
    bic[exact] = -math.inf
    return {'ok': ok, 'beta': beta, 'se': se, 'p': p, 'rss': rss, 'bic': bic, 'df': df,
            'exact': exact,
            'rank_excluded': [int(j) for j in np.flatnonzero(eligible & ~ok) if j not in selected]}


def analyze_conditional(payload, config=None):
    X, y, C, sample_ids, marker_ids, names, K, kinship_info, trait, provenance = _validated(payload)
    cfg = _settings(config if config is not None else payload.get('config'), len(y), C.shape[1], K is not None)
    # The automatic intercept makes a common response shift an exact affine
    # reparameterization. Normalize before whitening, REML, products or squares.
    response_origin = float(y[0]); offset = y-response_origin
    response_mean_offset = float(np.mean(offset)); centered = offset-response_mean_offset
    response_scale = float(np.max(np.abs(centered)))
    if not response_scale:raise ValueError('Phenotype has numerically zero residual variance after the supplied covariates')
    response = centered/response_scale
    log_response_scale = math.log(response_scale)
    bic_shift = 2*len(y)*log_response_scale

    def original_coefficient(value, divisor=1.):
        if value == 0:return 0.
        restored = float(value)*response_scale/divisor
        if not math.isfinite(restored) or restored == 0:
            try:restored = math.copysign(math.exp(math.log(abs(float(value)))+log_response_scale-math.log(divisor)),value)
            except OverflowError:restored = math.inf
        if not math.isfinite(restored) or restored == 0:
            raise ValueError('Original-unit coefficient or standard error is outside numeric range; rescale input units')
        return restored

    def original_rss(fit):
        if fit['log_rss'] is None:return {'value':0.,'log_value':None,'status':'exact_zero'}
        log_value = fit['log_rss']+2*log_response_scale
        try:value = math.exp(log_value)
        except OverflowError:value = math.inf
        status = 'finite' if math.isfinite(value) and value>0 else 'underflow_log_retained' if value==0 else 'overflow_log_retained'
        return {'value':value if status=='finite' else None,'log_value':log_value,'status':status}

    def original_bic(value):return value+bic_shift if math.isfinite(value) else None

    h = cfg['kinship_h2']; covariance_fit = {'method': 'fixed', 'scope': 'Supplied covariance fraction, held constant for every model.'}
    if h == 'null_reml':
        h, covariance_fit = _null_h(response, C, K)
        covariance_fit['objective'] += (len(y)-C.shape[1])*log_response_scale
    yw, Cw, Xw, logdet = _whiten(response, C, X, K, h)
    extra_k = int(cfg['kinship_h2'] == 'null_reml')
    # Exact observational aliases are retained as a report on the input IDs.
    # Choosing one representative does not create a genomic haplotype identity.
    groups = {}
    for j in range(X.shape[1]):
        values = X[:, j].astype('<f8').copy(); values[values == 0] = 0.
        groups.setdefault(values.tobytes(), []).append(j)
    representatives = []; aliases = []
    for members in groups.values():
        rep = min(members, key=lambda j: marker_ids[j]); representatives.append(rep)
        if len(members) > 1:
            aliases.append({'representative': marker_ids[rep], 'members': sorted(marker_ids[j] for j in members),
                            'relation': 'identical supplied observed design columns',
                            'interpretation': 'Individual member effects cannot be distinguished; the representative is an ID for this observed design only.'})
    representatives.sort(key=lambda j: marker_ids[j])
    # Unit norms improve QR/conditional rank checks; all coefficients are divided
    # by these numerical scales when exported to the supplied original units.
    xscale = _column_norms(Xw); xscale[xscale == 0] = 1.
    Z = Xw/xscale
    eligible = np.zeros(X.shape[1], dtype=bool); eligible[representatives] = True
    null_fit = _fit(yw, Cw, Z, [], logdet, extra_k)
    if null_fit['exact']: raise ValueError('Phenotype has numerically zero residual variance after the supplied covariates')
    first_scan = _scan(yw, Cw, Z, [], null_fit, eligible, logdet, extra_k)
    exclusions = [{'marker_id': marker_ids[j], 'reason': 'CONSTANT_OR_IN_COVARIATE_SPAN'} for j in representatives if not first_scan['ok'][j]]
    eligible &= first_scan['ok']; test_n = int(eligible.sum())
    threshold = cfg['alpha']/test_n if test_n else None
    selection_policy = ('BIC must decrease at every accepted forward/backward move; BIC is an exploratory model criterion, not multiplicity or selection correction.'
                        if cfg['mode'] == 'data_driven' else
                        'Each conditional test is gated at alpha / the number of unique estimable supplied columns. This per-step Bonferroni gate does not establish global error control for the adaptive path.')

    def rows(fit, selected):
        ans = []
        for k, j in enumerate(selected, start=C.shape[1]):
            ans.append({'marker_id': marker_ids[j], 'beta': original_coefficient(fit['coef'][k],xscale[j]),
                        'se': None if fit['exact'] else original_coefficient(fit['se'][k],xscale[j]), 't_statistic': None if fit['exact'] else float(fit['t'][k]),
                        'p_value': None if fit['exact'] else float(fit['p'][k]), 'df': fit['df'],
                        'uncertainty_status': 'NUMERICAL_ZERO_RESIDUAL_BOUNDARY' if fit['exact'] else 'CONDITIONAL_FIXED_MODEL',
                        'inference': 'conditional_on_selected_model_and_covariance; not selection-corrected'})
        return ans

    def snapshot(fit, selected, action, candidate=None):
        rss = original_rss(fit)
        return {'step': len(path), 'action': action, 'candidate': candidate,
                'selected_marker_ids': [marker_ids[j] for j in selected], 'joint_effects': rows(fit, selected),
                'rss_whitened': rss['value'], 'rss_whitened_log': rss['log_value'], 'rss_whitened_status': rss['status'],
                'bic': original_bic(fit['bic']),
                'bic_status': 'NOISE_VARIANCE_ZERO_BOUNDARY' if fit['exact'] else 'FINITE',
                'residual_df': fit['df'], 'design_rank': fit['rank']}

    selected = []; fit = null_fit; path = []; seen = {()}; rejected = set(); termination = 'no_estimable_markers'
    iterations = 0
    while test_n and len(selected) < cfg['effective_max_signals']:
        iterations += 1
        if iterations > 4*cfg['effective_max_signals']+10:
            termination = 'iteration_guard'; break
        active = eligible.copy()
        if rejected: active[list(rejected)] = False
        scan = _scan(yw, Cw, Z, selected, fit, active, logdet, extra_k)
        candidates = np.flatnonzero(scan['ok'])
        if not len(candidates): termination = 'no_further_full_rank_candidates'; break
        j = min(candidates, key=lambda jj: (float(scan['rss'][jj]), marker_ids[jj]))
        conditional = {'marker_id': marker_ids[j], 'beta': original_coefficient(scan['beta'][j],xscale[j]),
                       'se': None if scan['exact'][j] else original_coefficient(scan['se'][j],xscale[j]),
                       'p_value': None if scan['exact'][j] else float(scan['p'][j]),
                       'uncertainty_status': 'NUMERICAL_ZERO_RESIDUAL_BOUNDARY' if scan['exact'][j] else 'CONDITIONAL_FIXED_MODEL',
                       'df': scan['df'], 'candidate_bic': original_bic(float(scan['bic'][j])),
                       'tested_candidates': int(len(candidates)), 'rank_guard_excluded_n': len(scan['rank_excluded'])}
        passed = bool(scan['exact'][j]) or (float(scan['bic'][j]) < fit['bic']-1e-10 if cfg['mode'] == 'data_driven' else float(scan['p'][j]) <= threshold)
        if not passed:
            path.append(snapshot(fit, selected, 'STOP_FORWARD_CRITERION', conditional))
            termination = 'no_bic_improvement' if cfg['mode'] == 'data_driven' else 'no_conditional_test_passes_gate'; break
        selected.append(int(j)); fit = _fit(yw, Cw, Z, selected, logdet, extra_k)
        path.append(snapshot(fit, selected, 'ADD', conditional))
        if fit['exact']: termination = 'numerically_zero_residual_variance'; break
        while selected:
            drop = None; next_fit = None
            if cfg['mode'] == 'data_driven':
                alternatives = [(k, _fit(yw, Cw, Z, selected[:k]+selected[k+1:], logdet, extra_k)) for k in range(len(selected))]
                k, candidate_fit = min(alternatives, key=lambda pair: (pair[1]['bic'], marker_ids[selected[pair[0]]]))
                if candidate_fit['bic'] < fit['bic']-1e-10: drop, next_fit = k, candidate_fit
            else:
                k = max(range(len(selected)), key=lambda kk: (float(fit['p'][C.shape[1]+kk]), marker_ids[selected[kk]]))
                if fit['p'][C.shape[1]+k] > threshold:
                    drop = k; next_fit = _fit(yw, Cw, Z, selected[:k]+selected[k+1:], logdet, extra_k)
            if drop is None: break
            removed = selected.pop(drop)
            if removed == j: rejected.add(removed)
            fit = next_fit; path.append(snapshot(fit, selected, 'DROP', {'marker_id': marker_ids[removed]}))
        state = tuple(sorted(selected))
        if state in seen: termination = 'repeated_model_guard'; break
        seen.add(state)
        termination = 'max_signals_reached' if len(selected) >= cfg['effective_max_signals'] else 'selection_complete'
    if not test_n: termination = 'no_estimable_markers'
    final_scan = None if fit['exact'] else _scan(yw, Cw, Z, selected, fit, eligible, logdet, extra_k)
    def scan_rows(scan):
        if scan is None: return []
        return [{'marker_id': marker_ids[j], 'beta': original_coefficient(scan['beta'][j],xscale[j]),
                 'se': None if scan['exact'][j] else original_coefficient(scan['se'][j],xscale[j]),
                 'p_value': None if scan['exact'][j] else float(scan['p'][j]),
                 'uncertainty_status': 'NUMERICAL_ZERO_RESIDUAL_BOUNDARY' if scan['exact'][j] else 'CONDITIONAL_FIXED_MODEL',
                 'df': scan['df'], 'candidate_bic': original_bic(float(scan['bic'][j]))}
                for j in representatives if scan['ok'][j]]
    # QR coefficients use the original C and numerically scaled marker columns.
    gamma_standardized = fit['coef'][:C.shape[1]]
    fitted_standardized = C@gamma_standardized + ((X[:, selected]/xscale[selected])@fit['coef'][C.shape[1]:] if selected else 0.)
    fitted_original = response_origin+(response_mean_offset+response_scale*fitted_standardized)
    residual_original = (response-fitted_standardized)*response_scale
    gamma = np.asarray([original_coefficient(v) for v in gamma_standardized])
    gamma[0] = response_origin+(response_mean_offset+gamma[0])
    final_rss = original_rss(fit)
    hasher = hashlib.sha256(json.dumps({'samples': sample_ids, 'markers': marker_ids,
                                      'covariate_names': names, 'trait': trait}, ensure_ascii=False).encode())
    for array in (X, y, C): hasher.update(array.astype('<f8').tobytes())
    hasher.update(b'NO_KINSHIP' if K is None else K.astype('<f8').tobytes())
    digest = hasher.hexdigest()
    limitations = [
        'Selected joint effects and conditional P values describe association in this supplied design; they do not identify causal variants or provide posterior inclusion probabilities.',
        'All reported P values and standard errors are conditional on a selected model and covariance. Forward/backward selection is not accounted for in their reference distribution.',
        'Rare carriers and correlated columns can have unstable selected representatives; identical columns are reported as observational aliases and other linear dependencies are excluded by rank guards.',
        'BIC is an asymptotic exploratory criterion. With thousands of candidate patterns and small n it is not a family-wise error or false-discovery-rate procedure.',
        'Covariate choice and kinship validity remain the caller\'s responsibility. Null-REML covariance uncertainty is not propagated.',
        'No group-specific multiancestry meta-analysis is performed. The 36 phenotype columns, if present upstream, must be analyzed as distinct traits rather than ancestry groups.',
        'Independent or kinship-blocked held-out validation is needed before making predictive claims; the in-sample fitted values are diagnostic only.',
    ]
    if fit['exact']: limitations.append('Residual variance reached a numerical zero boundary. The boundary model is displayed diagnostically; SE, t statistics and P values are undefined and withheld. Boundary entry is not counted as a calibrated test rejection.')
    result = {'schema': SCHEMA, 'status': 'complete', 'method': 'individual_level_conditional_joint_GLS',
              'implementation': 'ORYVIA observed-design forward/backward extension; not the official Manc-COJO implementation',
              'trait': trait, 'sample_n': len(y), 'input_marker_n': X.shape[1], 'estimable_unique_marker_n': test_n,
              'sample_ids': sample_ids, 'marker_ids': marker_ids, 'config': cfg,
              'parameter_policy': {'selection': selection_policy, 'conditional_p_gate': threshold if cfg['mode'] != 'data_driven' else None,
                                   'alpha_used_for_selection': cfg['mode'] != 'data_driven',
                                   'bonferroni_denominator': test_n, 'family_scope': 'one supplied trait and candidate panel; no across-trait correction',
                                   'bic': 'Gaussian ML BIC with supplied/full-rank C; covariance fixed throughout path; model-independent constants omitted',
                                   'signal_cap_role': 'Computational/model-size upper bound, not an estimated biological number of independent signals'},
              'covariates': {'names': names, 'rank': C.shape[1], 'automatic_intercept': True},
              'kinship': {**kinship_info, 'covariance_fraction': h, 'fit': covariance_fit,
                          'covariance_logdet': logdet, 'input_provided_but_inactive': bool(K is not None and h == 0)},
              'observational_aliases': aliases, 'excluded_markers': exclusions,
              'design_support': [{'marker_id': marker_ids[j], 'zero_n': int(np.count_nonzero(X[:, j] == 0)),
                                  'nonzero_n': int(np.count_nonzero(X[:, j])),
                                  'distinct_values_n': int(len(np.unique(X[:, j]))),
                                  'single_nonzero_sample': bool(np.count_nonzero(X[:, j]) == 1),
                                  'interpretation': 'Observed design support only; no minimum-carrier cutoff is imposed.'}
                                 for j in representatives],
              'marginal': scan_rows(first_scan), 'path': path, 'termination': termination,
              'final': {'selected_marker_ids': [marker_ids[j] for j in selected], 'joint_effects': rows(fit, selected),
                        'covariate_effects': [{'name': name, 'beta': float(gamma[k]), 'se': None if fit['exact'] else original_coefficient(fit['se'][k])} for k, name in enumerate(names)],
                        'conditional_remaining': scan_rows(final_scan),
                        'rank_guard_excluded_remaining': [] if final_scan is None else [marker_ids[j] for j in final_scan['rank_excluded']],
                        'rss_whitened': final_rss['value'], 'rss_whitened_log': final_rss['log_value'], 'rss_whitened_status': final_rss['status'],
                        'bic': original_bic(fit['bic']), 'residual_df': fit['df'], 'design_rank': fit['rank'],
                        'generalized_r2_relative_to_covariate_null': 1-fit['rss']/null_fit['rss'],
                        'fitted_original_units': fitted_original, 'residuals_original_units': residual_original},
              'numerical_coordinates': {'response_origin':response_origin,'response_mean_offset':response_mean_offset,
                  'response_scale':response_scale,'response_transform':'((y - origin) - mean_offset) / scale',
                  'original_unit_bic_shift':bic_shift,'residual_norm_relative_tolerance':fit['residual_norm_relative_tolerance'],
                  'scan_residual_arithmetic':'direct augmented residual in blocks of at most 256 candidate columns; no RSS-minus-gain subtraction',
                  'interpretation':'Affine numerical coordinates only. Model coefficients, uncertainty and residual units are restored; selection uses the same fixed covariance and candidate universe.'},
              'units': 'Original phenotype units per one supplied genotype/carrier contrast unit; original marker IDs are preserved.',
              'alignment': 'Caller-declared order, without inference, imputation or automatic joining.',
              'provenance': provenance, 'input_sha256': digest, 'limitations': limitations,
              'formulas': FORMULAS, 'references': REFERENCES,
              'official_multiancestry_input': {'implemented_here': False,
                  'url': 'https://light156.github.io/multi-ancestry-COJO-docs/tutorial/',
                  'requires': ['same trait per cohort', 'cohort-specific SNP/allele/beta/SE/P/N summaries', 'matched and aligned LD or individual genotypes for every cohort'],
                  'note': 'Official --var-from-LD uses observed reference genotype variance; it still requires appropriate same-sample/upstream structure handling. No HWE 2pq approximation is used in this individual-level extension.'}}
    if 'projection_reference' in cfg:
        reference=_projection_reference(X,response,C,sample_ids,marker_ids,names,K,cfg,response_scale,trait)
        reference['identity']['input_sha256']=digest
        result['projection_reference']=reference
        result['formulas']=FORMULAS+copy.deepcopy(PROJECTION_FORMULAS)
    return _plain(result)


def example():
    """A reproducible synthetic demonstration, explicitly separate from study data."""
    rng = np.random.default_rng(78103)
    n = 48
    x = rng.binomial(1, .35, size=(n, 4)).astype(float)
    x[:, 3] = x[:, 0]
    cov = rng.normal(size=n)
    y = 2.5*x[:, 0]-1.7*x[:, 1]+.4*cov+rng.normal(0, .6, n)
    return {'sample_ids': ['synthetic_%03d' % i for i in range(n)], 'genotype': x.tolist(),
            'marker_ids': ['design_A', 'design_B', 'design_C', 'design_A_observational_alias'],
            'phenotype': y.tolist(), 'covariates': cov[:, None].tolist(), 'covariate_names': ['synthetic_covariate'],
            'trait': 'synthetic_quantitative_trait',
            'provenance': {'synthetic': True, 'seed': 78103, 'purpose': 'Software demonstration; not rice study data or fitted study coefficients.'},
            'config': {'mode': 'default', 'max_signals': 10, 'alpha': .05, 'kinship_h2': 0.}}
