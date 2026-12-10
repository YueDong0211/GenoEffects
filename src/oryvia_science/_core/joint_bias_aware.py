"""Fixed-design ridge confidence intervals over an externally bounded class.

Both interval rules use the same fixed ridge estimator and external bounds on
coefficient magnitude and noise covariance. The default adds the bias bound
to a Gaussian noise margin. The bounded-normal option instead solves for a
radius using the two Gaussian tails at the worst admissible bias and variance.
"""
from __future__ import annotations

import copy
import hashlib
import math
from numbers import Real

import numpy as np
from scipy import linalg, special, stats

SCHEMA = 'oryvia.joint_bias_aware_ci.v1'
MAX_CI_WORK = 800_000_000
MAX_CI_CELL_PROXY = 12_000_000
COORDINATE = 'training_standardized_alias_group_coefficients'
FLAGS = ('external_bounds_confirmed', 'outcome_independent_design_and_tuning_confirmed',
         'gaussian_covariance_bound_confirmed')
SOURCES = ('coefficient_bound_source', 'noise_bound_source', 'fixed_parameter_source',
           'covariance_shape_source', 'trait_unit')
KEYS = set(FLAGS + SOURCES + ('coefficient_l2_bound', 'noise_variance_upper_bound',
                            'confidence_level', 'bound_coordinate'))
CRITICAL_RULES = ('additive_gaussian', 'bounded_normal')
REFERENCES = [
    {'id': 'ArmstrongKolesar2018', 'title': 'Optimal Inference in a Class of Regression Models',
     'doi': '10.3982/ECTA14434', 'url': 'https://www.princeton.edu/~mkolesar/papers/optimal.pdf',
     'supports': 'Worst-case bias and Gaussian variance over a prespecified convex parameter class. The present additive interval is conservative, not their optimized shortest interval.'},
    {'id': 'ArmstrongKolesar2020', 'title': 'Simple and honest confidence intervals in nonparametric regression',
     'doi': '10.3982/QE1199', 'url': 'https://doi.org/10.3982/QE1199',
     'supports': 'Folded-normal critical values for Gaussian errors with bounded bias. Here the bounds come from a fixed ridge design and an external covariance upper bound.'},
    {'id': 'Buhlmann2013', 'title': 'Statistical significance in high-dimensional linear models',
     'doi': '10.3150/12-BEJSP11', 'url': 'https://stat.ethz.ch/Manuscripts/buhlmann/significance-ridge.pdf',
     'supports': 'Distinguishes ridge shrinkage bias, projection bias and nonidentification. The present method does not implement that paper\'s lasso-based correction.'},
    {'id': 'ArmstrongKolesarKwonWorkingPaper', 'title': 'Bias-Aware Inference in Regularized Regression Models',
     'doi': '10.48550/arXiv.2012.14823', 'url': 'https://arxiv.org/abs/2012.14823',
     'publication_status': 'working paper',
     'supports': 'Explicit a priori norm restrictions and bias-aware inference in high-dimensional regression; no efficiency theorem for the present ridge estimator is imported.'}]
FORMULAS = [{'id': 'joint.bias_aware_class',
  'latex': 'y=C\\gamma+Zb+\\varepsilon,\\quad\\|b\\|_2\\le B,\\quad\\varepsilon\\sim '
           'N(0,\\Sigma),\\quad\\Sigma\\preceq\\bar\\sigma^2 V',
  'meaning': 'Externally declared coefficient ball and Gaussian covariance upper bound, with fixed candidate '
             'design, nuisance columns and covariance shape.',
  'symbols': ['n: training observations; p: retained standardized alias-group coefficients; C∈Rⁿˣᵠ: fixed '
              'full-rank nuisance design; Z∈Rⁿˣᵖ: fixed training-standardized group design.',
              'b∈Rᵖ: fixed coefficient vector, b_j=d_j β_group,j; B≥0: externally justified upper bound on '
              '‖b‖₂ in this exact standardized coordinate system.',
              'Σ∈Rⁿˣⁿ: actual Gaussian error covariance; V∈Rⁿˣⁿ: externally declared fixed positive-definite '
              'dimensionless bound shape; σ̄²≥0: external variance upper bound.',
              'Σ≼σ̄²V means that σ̄²V−Σ is positive semidefinite (Loewner order), not merely that individual '
              'diagonal entries are bounded. γ is unrestricted and removed as nuisance.'],
  'units': 'y, b, B and ε use phenotype units; Σ and σ̄²V use squared phenotype units; V and Z are '
           'dimensionless. B is not a bound on the unstandardized β vector. Zero B or zero σ̄² is an exact '
           'externally asserted constraint.',
  'assumptions': ['Design, nuisance span, covariance-bound shape and ridge tuning are fixed independently of '
                  'the evaluated outcomes.',
                  'The true coefficient vector lies in the declared ball and the Gaussian covariance obeys the '
                  'full matrix upper bound; these are user declarations with recorded sources, not '
                  'data-estimated guarantees.',
                  'Both rules use the fixed design and external bounds. The default additive_gaussian '
                  'adds a Gaussian noise margin to the bias bound. The optional bounded_normal uses '
                  'both Gaussian tails to determine the radius for each coordinate.'],
  'reference_urls': ['https://www.princeton.edu/~mkolesar/papers/optimal.pdf',
                     'https://arxiv.org/abs/2012.14823',
                     'https://doi.org/10.3150/12-BEJSP11']},
 {'id': 'joint.bias_aware_linear',
  'latex': 'X_*=Q^TL^{-1}Z,\\ y_*=Q^TL^{-1}y,\\ LL^T=V,\\ Q^TL^{-1}C=0,\\ A=(X_*^TX_*+\\lambda I)^{-1}X_*^T',
  'meaning': 'Unpenalized nuisance removal followed by an outcome-independent fixed ridge map.',
  'symbols': ['LLᵀ=V: lower Cholesky factor; Q∈Rⁿˣᵐ, m=n−q: orthonormal columns spanning the complement of '
              'L⁻¹C, so QᵀQ=I_m.',
              'X*=QᵀL⁻¹Z∈Rᵐˣᵖ and y*=QᵀL⁻¹y∈Rᵐ: nuisance-free whitened design and phenotype; λ>0 is the '
              'externally fixed ridge penalty.',
              'A=(X*ᵀX*+λI_p)⁻¹X*ᵀ∈Rᵖˣᵐ: linear ridge map; b̂=Ay*. A_j is its j-th row.',
              'The implementation uses a thin SVD, retains all singular directions in the bias calculation and '
              'includes the residualized design nullspace; it does not allocate the p×p inverse shown '
              'algebraically.'],
  'units': 'L, Q, X*, λ and A are dimensionless in standardized coordinates. y* and b̂ have phenotype units; A '
           'is a linear noise-amplification map, not a sampling covariance.',
  'assumptions': ['V is positive definite, C has full retained column rank, q<n and λ>0. The nuisance '
                  'coefficients are unbounded, so QᵀL⁻¹C must be zero rather than penalized.',
                  'All inputs determining A, including candidate design and tuning, are fixed independently of '
                  'the evaluated y.',
                  'Regularization makes the map defined in rank-deficient designs; it does not turn a '
                  'nullspace coefficient into a point-identified effect.'],
  'reference_urls': ['https://www.princeton.edu/~mkolesar/papers/optimal.pdf',
                     'https://doi.org/10.3150/12-BEJSP11']},
 {'id': 'joint.bias_aware_interval',
  'latex': '\\bar b_j=B\\|A_jX_*-e_j^T\\|_2,\\quad\\bar s_j=\\bar\\sigma\\|A_j\\|_2,\\quad I_j=\\widehat '
           'b_j\\pm[\\bar b_j+z_{1-\\alpha/(2p)}\\bar s_j]',
  'meaning': 'All p retained alias-group coordinates share the simultaneous Gaussian union-bound event. No '
             'independence among coefficients is needed.',
  'symbols': ['b̂_j=A_jy*: ridge center; e_j∈Rᵖ: j-th coordinate basis vector; b̄_j=B‖A_jX*−e_jᵀ‖₂: exact '
              'worst absolute bias over the declared coefficient ball.',
              's̄_j=√σ̄²‖A_j‖₂: upper bound on the Gaussian sampling SD because the whitened covariance is '
              'bounded by σ̄²I_m.',
              'α=1−confidence_level∈(0,1); z_{1−α/(2p)}: standard-normal upper quantile; p counts all retained '
              'unique alias-group coordinates, not an outcome-selected top list.',
              'I_j is the simultaneous standardized coefficient interval. Original-unit center, bias bound, SD '
              'bound and endpoints divide by the positive training genotype SD d_j; a separate pointwise '
              'interval uses z_{1−α/2}.'],
  'units': 'Center, worst-bias bound, noise-SD bound and interval endpoints have phenotype units before '
           'division by d_j, and phenotype per original genotype unit afterward. σ̄² is variance; σ̄ is its '
           'square root. Quantiles and family size are dimensionless.',
  'assumptions': ['The fixed-design coefficient-ball and Gaussian matrix-covariance bounds hold for every '
                  'member of the declared family; a union bound gives coverage at least 1−α without '
                  'independence between coordinates.',
                  'The additive half-width is conservative. Estimated noise variance, outcome-learned norm '
                  'bounds or outcome-chosen λ do not satisfy the stated construction.',
                  'Nonidentified coordinates retain their worst-bias contribution. The method reports '
                  'uncertainty conditional on the external restrictions; it does not prove their empirical '
                  'validity or causal meaning.',
                  'This option cannot be combined with outcome-weighted hyperparameter-mixture tuning, which '
                  'would change the fixed linear estimator used in the coverage argument.'],
  'reference_urls': ['https://www.princeton.edu/~mkolesar/papers/optimal.pdf',
                     'https://arxiv.org/abs/2012.14823',
                     'https://doi.org/10.3150/12-BEJSP11']},
 {'id':'joint.bounded_normal_radius',
  'latex':r'r_j=\inf\{r\ge B_j:\bar\Phi((r-B_j)/S_j)+\bar\Phi((r+B_j)/S_j)\le\alpha_j\}',
  'meaning':'Optional bounded-normal confidence radius around the fixed ridge estimate; evaluate the worst allowed absolute bias and marginal noise scale.',
  'symbols':['B_j: worst absolute shrinkage bias bound; S_j: Gaussian noise standard deviation upper bound.',
             'alpha_j: 1-confidence_level for pointwise intervals or (1-confidence_level)/p for the full declared family.',
             'p: number of all retained alias groups; Phi-bar: standard normal survival function. For S_j=0 take r_j=B_j.'],
  'units':'B_j, S_j and r_j use the original coefficient unit after division by the training genotype standard deviation.',
  'assumptions':['Centered Gaussian errors, a fixed design and penalty, and valid external coefficient and noise bounds.',
                 'The allowed covariance includes zero. Restricting the radius to r >= B_j covers deterministic errors and makes the worst-tail probability nondecreasing in the noise scale.',
                 'The familywise guarantee uses a union bound; no independence of coordinates is required.'],
  'reference_urls':['https://doi.org/10.3982/QE1199','https://arxiv.org/abs/2012.14823']}]


def _number(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(name + ' must be a finite numeric value')
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(name + ' must be a finite numeric value') from None
    if not math.isfinite(result):
        raise ValueError(name + ' must be a finite numeric value')
    return result


def parse_config(value):
    if value is None:
        return None
    if not isinstance(value, dict) or not KEYS.issubset(value) or set(value)-(KEYS|{'critical_rule'}):
        raise ValueError('bias_aware_ci requires exactly the documented external bounds, sources, coordinate and confirmations')
    cfg = copy.deepcopy(value)
    cfg.setdefault('critical_rule', 'additive_gaussian')
    if cfg['critical_rule'] not in CRITICAL_RULES:
        raise ValueError('critical_rule must be additive_gaussian or bounded_normal')
    for name in FLAGS:
        if cfg[name] is not True:
            raise ValueError('Confirm ' + name + ' for bias-aware intervals')
    for name in SOURCES:
        if not isinstance(cfg[name], str) or not cfg[name].strip():
            raise ValueError(name + ' requires an explicit nonempty declaration')
    if cfg['bound_coordinate'] != COORDINATE:
        raise ValueError('The coefficient bound must use ' + COORDINATE)
    for name in ('coefficient_l2_bound', 'noise_variance_upper_bound'):
        cfg[name] = _number(cfg[name], name)
        if cfg[name] < 0:
            raise ValueError(name + ' must be nonnegative; zero is an exact external constraint')
    cfg['confidence_level'] = _number(cfg['confidence_level'], 'confidence_level')
    if not 0 < cfg['confidence_level'] < 1:
        raise ValueError('confidence_level must be in (0,1)')
    return cfg


def check_budget(n, p):
    work = n**3 + 3*n*n*p
    cells = 6*n*p + 4*n*n + 16*p
    if work > MAX_CI_WORK or cells > MAX_CI_CELL_PROXY:
        raise ValueError('Bias-aware joint CI exceeds its extra SVD work/allocation budget; no coordinates were truncated')
    return {'extra_work_proxy': work, 'extra_cell_proxy': cells,
            'max_extra_work': MAX_CI_WORK, 'max_extra_cell_proxy': MAX_CI_CELL_PROXY,
            'proxy_scope': 'Conservative dense-operation/allocation proxy, not measured peak memory or elapsed time.'}


def _row_null_norm(vt, p):
    """Coordinate norms of the projector onto the unrepresented directions."""
    if len(vt) == p:
        return np.zeros(p)
    energy = np.sum(vt*vt, axis=0)
    missing = np.maximum(0., 1-energy)
    norm = np.sqrt(missing)
    # For leverage close to one, form the residual directly. Batching keeps
    # the workspace linear in p and hypot preserves small representable norms.
    near = np.flatnonzero(missing <= 128*np.finfo(float).eps*max(vt.shape))
    for start in range(0, len(near), 8):
        idx = near[start:start+8]
        residual = -(vt.T@vt[:, idx])
        residual[idx, np.arange(len(idx))] += 1.
        norm[idx] = np.hypot.reduce(residual, axis=0)
    return norm


def fixed_ridge_geometry(Z, C, V, ridge_lambda):
    """Design-only map and exact worst-bias row norms, without a p-by-p H.

    Arrays use the standardized alias-group coordinates. A complete QR gives
    nuisance-free error contrasts before the thin SVD. Null directions remain
    in the bias norm even when there are more coefficients than contrasts.
    """
    Z, C, V = (np.asarray(a, dtype=float) for a in (Z, C, V))
    if Z.ndim != 2 or C.ndim != 2 or V.shape != (len(Z), len(Z)) or len(C) != len(Z) or not all(np.isfinite(a).all() for a in (Z, C, V)):
        raise ValueError('Fixed finite design, nuisance and covariance arrays must align')
    n, p = Z.shape; q = C.shape[1]
    if p < 1 or q >= n:
        raise ValueError('At least one coefficient and one residual design dimension are required')
    budget = check_budget(n, p); lam = _number(ridge_lambda, 'ridge_lambda')
    if lam <= 0:
        raise ValueError('The externally fixed ridge penalty must be positive')
    normV = float(np.max(np.abs(V)))
    if normV == 0 or not np.allclose(V, V.T, rtol=64*np.finfo(float).eps*n, atol=0.):
        raise ValueError('The covariance upper-bound shape must be symmetric positive definite')
    L = linalg.cholesky(V+(V.T-V)*.5, lower=True, check_finite=False)
    WZ = linalg.solve_triangular(L, Z, lower=True, check_finite=False)
    if not np.isfinite(WZ).all():
        raise ValueError('Whitened genotype design exceeds the representable range')
    if q:
        WC = linalg.solve_triangular(L, C, lower=True, check_finite=False)
        if not np.isfinite(WC).all():
            raise ValueError('Whitened nuisance design exceeds the representable range')
        column_scale = np.max(np.abs(WC), axis=0)
        if np.any(column_scale == 0):
            raise ValueError('A fixed nuisance column has no resolved information')
        Q, R, _ = linalg.qr(WC/column_scale, mode='full', pivoting=True, check_finite=False)
        diagonal = np.abs(np.diag(R[:q]))
        tolerance = 32*np.finfo(float).eps*max(WC.shape)*float(diagonal.max())
        if np.any(diagonal <= tolerance):
            raise ValueError('The fixed nuisance span is numerically rank deficient')
        contrasts = Q[:, q:]
    else:
        contrasts = np.eye(n)
    design = contrasts.T@WZ
    if not np.isfinite(design).all():
        raise ValueError('Whitened residual design exceeds the representable range')
    U, singular, vt = linalg.svd(design, full_matrices=False, check_finite=False)
    # Evaluate d/(d²+λ) and λ/(d²+λ) without forming d² in input units.
    root_lambda = math.sqrt(lam)
    scale = np.maximum(singular, root_lambda)
    d = singular/scale
    ell = root_lambda/scale
    denominator = d*d + ell*ell
    deficit = ell*ell/denominator
    gain = (d/denominator)/scale
    if not np.isfinite(gain).all() or np.any((singular>0) & (gain==0)) or np.any(deficit==0):
        raise ValueError('Ridge spectral factors exceed the representable range')
    Astar = (vt.T*gain)@U.T
    # Original-material linear weights; nuisance coefficients are unbounded
    # and therefore removed rather than included in the penalized ball.
    coefficient_map = linalg.solve_triangular(L.T, contrasts@Astar.T,
                                             lower=False, check_finite=False).T
    if not np.isfinite(coefficient_map).all():
        raise ValueError('Fixed ridge coefficient map exceeds the representable range')
    bias_row_norm = np.hypot(_row_null_norm(vt, p),np.hypot.reduce(vt*deficit[:,None],axis=0))
    noise_row_norm = np.hypot.reduce(vt*gain[:,None],axis=0)
    # Positive ridge leaves strictly positive bias sensitivity in each
    # coordinate. A zero noise norm is legitimate only for a zero loading
    # across all nonzero singular directions.
    if np.any(bias_row_norm == 0) or np.any((noise_row_norm==0) & np.any(vt[singular>0]!=0,axis=0)):
        raise ValueError('Ridge row norms exceed the representable range')
    rank_tolerance = 32*np.finfo(float).eps*max(design.shape)*float(singular.max(initial=0.))
    rank = int(np.sum(singular > rank_tolerance))
    # For identification diagnostics only, exclude numerically unresolved
    # singular directions. The ridge/bias calculation above never truncates.
    resolved = vt[singular > rank_tolerance]
    null_identification = _row_null_norm(resolved, p)
    return {'coefficient_map': coefficient_map, 'bias_row_norm': bias_row_norm,
            'noise_row_norm': noise_row_norm, 'design_rank': rank,
            'residual_dimension': n-q, 'rank_tolerance': rank_tolerance,
            'null_coordinate_norm': null_identification, 'budget': budget,
            'geometry_scope': 'thin_SVD_no_p_by_p_resolution_or_covariance_matrix'}


def _restore_unit(values, multiplier, divisors):
    """Scale a vector without forming an overflowing intermediate product."""
    values = np.asarray(values, dtype=float)
    numerator, exponent = np.frexp(values)
    factor, factor_exponent = np.frexp(multiplier)
    denominator, denominator_exponent = np.frexp(divisors)
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        result = np.ldexp(numerator * factor / denominator,
                          exponent + factor_exponent - denominator_exponent)
    nonzero = (values != 0) & (multiplier != 0)
    if not np.isfinite(result).all() or np.any(nonzero & (result == 0)):
        raise ValueError('Bias-aware component is outside the representable original-unit range')
    return result


def _bounded_noise_multiplier(bias, noise, mass, family_size, additive_critical):
    """Return the conservative upper root for r = bias + noise*x, x >= 0."""
    with np.errstate(over='ignore',under='ignore',divide='ignore',invalid='ignore'):
        offset = 2*np.divide(bias, noise, out=np.full_like(bias,np.inf),where=noise>0)
    low = np.zeros_like(bias)
    high = np.full_like(bias,additive_critical)
    log_alpha = math.log1p(-mass)-math.log(family_size)
    def sufficient(x):
        if family_size==1 and mass<.5:
            # Avoid subtracting a tiny requested coverage from one.
            coverage = .5*(special.erf(x/math.sqrt(2))+special.erf((x+offset)/math.sqrt(2)))
            return coverage>=mass
        log_tail=np.logaddexp(special.log_ndtr(-x),special.log_ndtr(-(x+offset)))
        return log_tail<=log_alpha
    at_bound=sufficient(low)
    for _ in range(80):
        mid=low+(high-low)*.5
        if np.all((mid==low)|(mid==high)):
            break
        ok=sufficient(mid)
        high=np.where(ok,mid,high)
        low=np.where(ok,low,mid)
    return np.where(noise==0,0.,np.where(bias==0,additive_critical,np.where(at_bound,0.,high)))


def intervals(Z, y, C, V, ridge_lambda, marker_scales, groups, marker_ids, config):
    """Compute original-unit pointwise and whole-family bias-aware intervals."""
    cfg = parse_config(config)
    if cfg is None:
        raise ValueError('Explicit external bias-aware interval assumptions are required')
    y = np.asarray(y, dtype=float); scales = np.asarray(marker_scales, dtype=float)
    p = np.asarray(Z).shape[1]
    if y.shape != (len(Z),) or not np.isfinite(y).all() or scales.shape != (p,) or not np.isfinite(scales).all() or np.any(scales <= 0) or len(groups) != p:
        raise ValueError('Outcomes, positive genotype scales and alias groups must align')
    geometry = fixed_ridge_geometry(Z, C, V, ridge_lambda)
    # An outcome offset is removed only when an explicit constant nuisance
    # column guarantees that it is annihilated by the fixed coefficient map.
    C = np.asarray(C, dtype=float)
    constant = any(np.all(C[:, k] == C[0, k]) and C[0, k] != 0 for k in range(C.shape[1]))
    with np.errstate(over='ignore'):centered = y-y[0] if constant else y.copy()
    if not np.isfinite(centered).all():
        centered = y
    # The center depends on observations and design only. External bounds
    # govern interval widths and must not set the arithmetic scale of y.
    scale = float(np.max(np.abs(centered)))
    scaled_y = centered/scale if scale else centered
    center = _restore_unit(geometry['coefficient_map'] @ scaled_y, scale, scales)
    bias = _restore_unit(geometry['bias_row_norm'], cfg['coefficient_l2_bound'], scales)
    noise = _restore_unit(geometry['noise_row_norm'], math.sqrt(cfg['noise_variance_upper_bound']), scales)
    mass = cfg['confidence_level']; alpha = 1-mass
    point_critical = float(math.sqrt(2)*special.erfinv(mass))
    family_critical = float(stats.norm.isf(alpha/(2*p))) if p > 1 else point_critical
    folded = cfg['critical_rule']=='bounded_normal'
    if folded:
        point_k=_bounded_noise_multiplier(bias,noise,mass,1,point_critical)
        family_k=_bounded_noise_multiplier(bias,noise,mass,p,family_critical)
    else:
        point_k=np.full(p,point_critical)
        family_k=np.full(p,family_critical)
    unit = np.ones_like(scales)
    point_noise = _restore_unit(noise, point_k, unit)
    family_noise = _restore_unit(noise, family_k, unit)
    point_half = bias+point_noise; family_half = bias+family_noise
    for extra,half in ((point_noise,point_half),(family_noise,family_half)):
        tiny=(extra>0)&(half==bias)
        with np.errstate(over='ignore'):
            half[tiny]=np.nextafter(half[tiny],np.inf)
    def endpoints(half):
        with np.errstate(over='ignore',under='ignore'):
            lower, upper = center-half, center+half
            lo_round = (half>0) & (lower==center)
            hi_round = (half>0) & (upper==center)
            lower[lo_round]=np.nextafter(center[lo_round],-np.inf)
            upper[hi_round]=np.nextafter(center[hi_round],np.inf)
        return lower, upper, lo_round|hi_round
    point_lower, point_upper, point_round = endpoints(point_half)
    family_lower, family_upper, family_round = endpoints(family_half)
    if not all(np.isfinite(a).all() for a in (point_half,family_half,point_lower,point_upper,family_lower,family_upper)):
        raise ValueError('Bias-aware interval exceeds numeric range; rescale declared units')
    rows = []
    for j, group in enumerate(groups):
        members = [marker_ids[k] for k in group]
        rows.append({'marker_id': members[0], 'members': members,
            'coefficient_target': 'original_unit_alias_group_aggregate_joint_coefficient',
            'estimate_unit': cfg['trait_unit']+' per original genotype unit',
            'training_genotype_sd': float(scales[j]),
            'center': float(center[j]), 'worst_case_bias_bound': float(bias[j]),
            'noise_standard_error_upper_bound': float(noise[j]),
            'pointwise_noise_half_width': float(point_noise[j]),
            'simultaneous_noise_half_width': float(family_noise[j]),
            'pointwise_noise_multiplier': float(point_k[j]),
            'simultaneous_noise_multiplier': float(family_k[j]),
            'pointwise_lower': float(point_lower[j]), 'pointwise_upper': float(point_upper[j]),
            'simultaneous_lower': float(family_lower[j]), 'simultaneous_upper': float(family_upper[j]),
            'endpoint_resolution_limited': bool(point_round[j] or family_round[j]),
            'bias_row_l2_norm_standardized': float(geometry['bias_row_norm'][j]),
            'null_coordinate_l2_norm': float(geometry['null_coordinate_norm'][j]),
            'point_identification': 'not_identified_in_residualized_design' if geometry['null_coordinate_norm'][j] > math.sqrt(128*np.finfo(float).eps*max(np.asarray(Z).shape)) else 'no_null_component_resolved_at_numerical_tolerance'})
    design_hash = hashlib.sha256(np.asarray(Z, dtype='>f8').tobytes()+np.asarray(C, dtype='>f8').tobytes()+np.asarray(V, dtype='>f8').tobytes()).hexdigest()
    return {'schema': SCHEMA, 'status': 'computed', 'rows': rows, 'assumptions': cfg,
        'confidence_level': mass, 'alpha': alpha, 'family_size': p,
        'critical_rule':cfg['critical_rule'],
        'pointwise_critical_value':None if folded else point_critical,
        'simultaneous_critical_value':None if folded else family_critical,
        'family': 'all retained unique training alias-group joint coefficients; no outcome-selected top-k denominator',
        'interval_type': ('frequentist_bounded_normal_bias_and_scale' if folded else
                          'frequentist_bias_bound_plus_Gaussian_noise_bound'),
        'coverage_statement': 'At least the declared pointwise / simultaneous coverage uniformly over the externally declared coefficient ball and Gaussian covariance upper-bound class, for the fixed design and hyperparameters. This is a conditional mathematical statement, not verified empirical calibration.',
        'design_rank': geometry['design_rank'], 'residual_design_dimension': geometry['residual_dimension'],
        'design_shape': [len(Z), p], 'nuisance_column_n': int(C.shape[1]),
        'rank_tolerance': geometry['rank_tolerance'], 'ridge_lambda': float(ridge_lambda),
        'design_covariance_sha256': design_hash, 'budget': geometry['budget'],
        'geometry_scope': geometry['geometry_scope'],
        'numerical_scope': 'Double-precision QR/SVD calculation with explicit rank/resource checks. The coverage proof is a real-arithmetic statement; roundoff is not certified by interval arithmetic.',
        'original_posterior_replaced': False, 'noise_estimated_from_outcomes': False,
        'coefficient_bound_estimated_from_outcomes': False, 'outcome_tuned_hyperparameters_allowed': False,
        'declaration_verification': 'external sources and assumptions are user declarations, not independently verified truths',
        'identification_scope': 'Finite bounds use the external coefficient class; rank deficiency is not repaired or relabelled as point identification. Exact aliases receive an aggregate group coefficient, never separate member effects.',
        'bound_scope': 'B is in standardized retained alias-group coefficient coordinates; it is not a bound on individual pre-collapse marker effects. Missing-genotype imputation is part of the declared fixed analysis design.',
        'not_established': ['truth of external coefficient/noise bounds', 'same-outcome hyperparameter or candidate selection correction',
                            'estimated-bound failure probability accounting', 'causal identification', 'shortest or minimax interval length'],
        'formulas': copy.deepcopy(FORMULAS), 'references': copy.deepcopy(REFERENCES)}
