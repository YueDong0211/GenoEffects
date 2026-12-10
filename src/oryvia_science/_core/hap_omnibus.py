"""One-locus categorical haplotype tests using a frozen Gaussian covariance.

Each sample has exactly one declared category. The nested-model partial F test
concerns the estimable category subspace after covariate adjustment. Category
contrasts retain pointwise confidence intervals and their estimability checks.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
from numbers import Real
from pathlib import Path

import numpy as np
from scipy import linalg, stats
from numeric_result import legacy_json_value as _plain

METHOD_ID = 'hap_omnibus'
SCHEMA = 'oryvia.hap_omnibus.v1'
PAYLOAD_KEYS = {'sample_ids', 'outcome', 'categories', 'category_order', 'reference',
                'covariates', 'covariate_names', 'kinship', 'trait', 'locus_id',
                'unit', 'provenance'}
CONFIG_KEYS = {'mode', 'confidence_level', 'min_category_n', 'kinship_h2', 'grid_points'}
LIMITS = {'max_samples': 6000, 'max_categories': 64, 'max_covariates': 64,
          'max_kinship_samples': 1000, 'max_design_cells': 1000000}
REFERENCES = [
    {'id': 'nested_F', 'title': 'statsmodels: nested linear-model partial F test',
     'url': 'https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.RegressionResults.compare_f_test.html',
     'supports': 'Nested residual sums of squares and rank differences. The present calculation uses the same fixed covariance for both whitened models; it does not call statsmodels.'},
    {'id': 'Kang2010', 'title': 'Kang et al. (2010). Variance component model to account for sample structure in genome-wide association studies.',
     'url': 'https://doi.org/10.1038/ng.548',
     'supports': 'Null-model variance-component adjustment. ORYVIA reuses its null_REML covariance implementation rather than calling EMMAX.'},
    {'id': 'SciPySVD', 'title': 'SciPy: singular value decomposition',
     'url': 'https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.svd.html',
     'supports': 'Stable subspace projections and explicit estimability under deficient design rank.'},
]
FORMULAS = [{'id': 'hap.model',
  'latex': 'y=C\\gamma+H\\beta+\\epsilon,\\quad\\epsilon\\sim N(0,\\sigma^2\\Omega),\\quad\\Omega=(1-h)I+hK_0',
  'meaning': 'C contains an intercept; H has one indicator for each non-reference category. K0 is the supplied '
             'kinship normalized to mean diagonal one.',
  'symbols': ['n: retained complete observations at one declared locus; each sample has exactly one supplied '
              'mutually exclusive category; category construction or phase inference is upstream.',
              'C∈Rⁿˣᵈ: full-rank nuisance matrix including the automatically added intercept; H∈{0,1}ⁿˣ⁽ᴷ⁻¹⁾: '
              'indicators for the retained non-reference categories.',
              'γ: nuisance coefficients; β: category-versus-reference coefficients when estimable; y∈Rⁿ: '
              'quantitative outcome; ε: Gaussian error.',
              'Ω=(1−h)I+hK₀: fixed covariance shape, with K₀ the supplied PSD relationship matrix normalized '
              'to mean diagonal one; σ²>0: common variance scale.',
              'h is explicitly fixed or estimated under the covariate-only null and then frozen for both '
              'nested fits. Without kinship the route is ordinary independent-error least squares.'],
  'units': 'H and Ω are dimensionless. y, category effects β and category-reference interval endpoints use the '
           'declared quantitative phenotype unit; σ² is squared phenotype units. Categories are nominal groups '
           'rather than dosage scores.',
  'assumptions': ['The declared category labels, reference, covariates and support filter determine the same '
                  'analysis cohort and target population in both nested models.',
                  'min_category_n is an explicit support rule; excluding categories narrows the tested '
                  'population and is reported. It is not a shrinkage parameter or proof of adequate asymptotic '
                  'power.',
                  'Gaussian covariance and mean assumptions apply to the supplied categories. This is '
                  'one-locus association, not a gene-set, fine-mapping or causal model.'],
  'reference_urls': ['https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.RegressionResults.compare_f_test.html',
                     'https://doi.org/10.1038/ng.548']},
 {'id': 'hap.global',
  'latex': 'q=\\mathrm{rank}(\\Omega^{-1/2}[C,H])-\\mathrm{rank}(\\Omega^{-1/2}C),\\quad '
           'F=\\frac{(\\mathrm{RSS}_0-\\mathrm{RSS}_1)/q}{\\mathrm{RSS}_1/(n-\\mathrm{rank}[C,H])}',
  'meaning': 'Use the same frozen covariance and sample set in both nested models. The F reference is exact '
             'under the Gaussian model with known covariance shape; null-estimated covariance gives a plug-in '
             'reference.',
  'symbols': ['W=Ω⁻¹/²: any valid whitening factor with WΩWᵀ=I; A₀=WC and A₁=W[C,H]: nested whitened nuisance '
              'and category designs.',
              'r₀=rank(A₀), r₁=rank(A₁), q=r₁−r₀>0: estimable added category-subspace dimension; ν=n−r₁>0: '
              'full-model residual degrees of freedom.',
              'RSS₀=‖Wy−Proj_col(A₀)Wy‖² and RSS₁=‖Wy−Proj_col(A₁)Wy‖²; F compares explained added variation '
              'per q with residual variation per ν.',
              'Under the fixed correct Gaussian covariance null, F follows F_{q,ν}. Full declared category '
              'testing additionally requires all declared categories retained and q=K_declared−1.',
              'The same Ω and cohort are used for both fits; if q is smaller, the output identifies an '
              'estimable subspace test and retains full_category_test=false.'],
  'units': 'RSS values have squared phenotype units; their ratio F and p-value are dimensionless. Both degrees '
           'of freedom count resolved design rank, not the raw number of indicator columns.',
  'assumptions': ['The models are nested under a single outcome-independent correct covariance shape with '
                  'Gaussian errors, positive full-model RSS, positive added rank and positive residual degrees '
                  'of freedom.',
                  'A null-estimated h gives a conditional plug-in F reference; its data-dependent covariance '
                  'selection is not integrated in the finite-sample exact F law.',
                  'This request yields one global locus/subspace test. Multiple loci, category searches or '
                  'phenotype-driven selection require their own explicitly declared testing family.',
                  'Numerically zero residual variation, no estimable added subspace or exhausted residual '
                  'degrees of freedom yields an explicit unavailable test rather than an infinite evidence '
                  'claim.'],
  'reference_urls': ['https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.RegressionResults.compare_f_test.html',
                     'https://doi.org/10.1038/ng.548',
                     'https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.svd.html']},
 {'id': 'hap.contrast',
  'latex': '\\widehat\\beta_j\\pm '
           't_{1-\\alpha/2,n-r}\\sqrt{\\widehat\\sigma^2[(A^T\\Omega^{-1}A)^+]_{jj}},\\quad\\widehat\\sigma^2=\\mathrm{RSS}_1/(n-r)',
  'meaning': 'A=[C,H]. Report a coefficient only when its contrast lies in the design row space. These '
             'confidence intervals are pointwise, not simultaneous.',
  'symbols': ['A=[C,H]∈Rⁿˣᵈ_full: original full nuisance-plus-indicator design; r=rank(WA); ν=n−r>0; '
              'α=1−confidence_level.',
              'β̂_j: coefficient for one retained non-reference category versus the declared reference; its '
              'contrast row e_jᵀ must lie in row(WA) for estimability.',
              '(AᵀΩ⁻¹A)^+: generalized inverse of the whitened information matrix. For an estimable contrast '
              'its resulting estimate and variance are unique despite possible rank deficiency.',
              'σ̂²=RSS₁/ν: full-model residual variance estimate; t_{1−α/2,ν}: upper Student quantile. The '
              'implementation obtains coefficient and variance through scaled SVD and records '
              'rank/estimability tolerances.'],
  'units': 'β̂_j, SE and endpoints carry the declared phenotype unit because H consists of unit indicators; '
           'σ̂² and its covariance product carry squared phenotype units. t and confidence mass are '
           'dimensionless.',
  'assumptions': ['The requested category-reference coordinate is estimable in the supplied full design, the '
                  'covariance shape is fixed and correct, and errors are Gaussian with positive resolved '
                  'residual variation.',
                  'Nonestimable coefficients are left unavailable; a minimum-norm solution is not interpreted '
                  'as an identified biological effect.',
                  'Intervals and two-sided tests are pointwise for the displayed category-versus-reference '
                  'contrasts. They are not simultaneous intervals, all-pairs contrasts or a familywise '
                  'guarantee from the global test.',
                  'Null-estimated covariance, outcome-chosen reference/categories or across-locus selection '
                  'require additional calibration; the frozen-fit conditional result retains these limits.'],
  'reference_urls': ['https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.RegressionResults.compare_f_test.html',
                     'https://doi.org/10.1038/ng.548',
                     'https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.svd.html']}]


def _digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':'), allow_nan=False).encode('utf8')).hexdigest()


def _integer(value, label, lo, hi):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not lo <= value <= hi or not math.isfinite(value) or int(value) != value:
        raise ValueError(f'{label} must be an integer from {lo} to {hi}')
    return int(value)


def _number(value, label, lo, hi, strict=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(label + ' must be a finite number')
    if not (lo < value < hi if strict else lo <= value <= hi):
        raise ValueError(label + ' is outside the allowed range')
    return float(value)


def _ids(value, n, label):
    if not isinstance(value, list) or len(value) != n or any(not isinstance(x, str) or not x.strip() or len(x) > 500 for x in value) or len(set(value)) != n:
        raise ValueError(label + ' must contain unique nonempty text IDs matching its dimension')
    return list(value)


def _numeric(value, label, shape, missing=True):
    try:
        obj = np.asarray(value, dtype=object)
        if obj.shape != shape: raise ValueError(label + ' dimensions differ from sample IDs')
        for x in obj.flat:
            if x is None and missing: continue
            if isinstance(x, (bool, np.bool_)) or not isinstance(x, Real):
                raise ValueError(label + ' requires numbers or null, not text or booleans')
            if abs(x) > 1e100: raise ValueError(label + ' exceeds stable numeric magnitude')
            if not math.isfinite(x): raise ValueError(label + ' requires finite numbers or null')
        return np.asarray(value, dtype=float)
    except (TypeError, OverflowError) as exc:
        raise ValueError(label + ' must be a rectangular numeric array') from exc


def _settings(config, has_K):
    if config is None: config = {}
    if not isinstance(config, dict) or set(config) - CONFIG_KEYS:
        raise ValueError('Unknown or invalid hap_omnibus config fields')
    mode = config.get('mode', 'default')
    if mode not in ('default', 'manual', 'data_driven'): raise ValueError('mode must be default, manual or data_driven')
    level = _number(config.get('confidence_level', .95), 'confidence_level', 0., 1., True)
    minimum = _integer(config.get('min_category_n', 1), 'min_category_n', 1, LIMITS['max_samples'])
    points = _integer(config.get('grid_points', 21), 'grid_points', 11, 101)
    h = config.get('kinship_h2', 'null_reml' if has_K else 0.)
    if h != 'null_reml': h = _number(h, 'kinship_h2', 0., 1-1e-6)
    if not has_K and h != 0.: raise ValueError('kinship_h2 requires an explicitly supplied kinship matrix')
    if has_K and mode == 'data_driven' and h != 'null_reml':
        raise ValueError('data_driven variance mode requires kinship_h2=null_reml')
    return {'mode': mode, 'confidence_level': level, 'min_category_n': minimum,
            'kinship_h2': h, 'grid_points': points}


def _validated(payload, config):
    if not isinstance(payload, dict) or set(payload) - PAYLOAD_KEYS:
        raise ValueError('Unknown or invalid hap_omnibus payload fields')
    raw_ids = payload.get('sample_ids')
    if not isinstance(raw_ids, list) or not 5 <= len(raw_ids) <= LIMITS['max_samples']:
        raise ValueError('Provide 5 to 6000 original samples')
    n = len(raw_ids); ids = _ids(raw_ids, n, 'sample_ids')
    y = _numeric(payload.get('outcome'), 'outcome', (n,))
    cats = payload.get('categories')
    if not isinstance(cats, list) or len(cats) != n or any(c is not None and (not isinstance(c, str) or not c.strip() or len(c) > 500) for c in cats):
        raise ValueError('categories requires one nonempty text category or null per sample')
    observed = list(dict.fromkeys(c for c in cats if c is not None))
    if not 2 <= len(observed) <= LIMITS['max_categories']:
        raise ValueError('A single declared locus requires 2 to 64 observed mutually exclusive categories')
    order = payload.get('category_order', observed)
    order = _ids(order, len(observed), 'category_order')
    if set(order) != set(observed): raise ValueError('category_order must list every observed category exactly once, with no unobserved labels')
    reference = payload.get('reference')
    if reference is not None and (not isinstance(reference, str) or reference not in order):
        raise ValueError('reference must name an observed declared category')
    names = payload.get('covariate_names', [])
    if not isinstance(names, list) or len(names) > LIMITS['max_covariates']:
        raise ValueError('At most 64 named covariates are supported')
    names = _ids(names, len(names), 'covariate_names')
    if any(s.lower() == 'intercept' for s in names): raise ValueError('The intercept is added automatically')
    C = _numeric(payload.get('covariates', [[] for _ in ids]), 'covariates', (n, len(names)))
    if n*(len(names)+len(order)+1) > LIMITS['max_design_cells']:
        raise ValueError('Requested category design exceeds its work budget')
    K = None; k_info = {'provided': False}
    if payload.get('kinship') is not None:
        if n > LIMITS['max_kinship_samples']:
            raise ValueError('The full-kinship PSD and REML calculation supports at most 1000 original samples')
        K = _numeric(payload['kinship'], 'kinship', (n, n), missing=False)
        scale = max(1e-100, float(np.max(np.abs(K))))
        if np.max(np.abs(K-K.T)) > 1e-10*scale: raise ValueError('kinship must be symmetric in supplied sample order')
        K = (K+K.T)/2
        eigen, U = linalg.eigh(K)
        tol = np.finfo(float).eps*n*max(abs(eigen[0]), abs(eigen[-1]), 1e-100)*64
        if eigen[0] < -tol: raise ValueError('kinship must be positive semidefinite, including excluded sample rows')
        diag = float(np.trace(K)/n)
        if not math.isfinite(diag) or diag <= 0: raise ValueError('kinship must have a positive mean diagonal')
        clipped = bool(np.any(eigen < 0))
        if clipped: K = (U*np.maximum(eigen, 0))@U.T
        k_info = {'provided': True, 'input_mean_diagonal': diag, 'minimum_input_eigenvalue': float(eigen[0]),
                  'numerical_negative_eigenvalues_clipped': clipped,
                  'alignment': 'Explicit original sample order; no inferred matching.'}
    cfg = _settings(config, K is not None)
    metadata = {}
    for key, default in [('trait', 'phenotype'), ('locus_id', 'declared_locus'), ('unit', 'original phenotype unit')]:
        value = payload.get(key, default)
        if not isinstance(value, str) or not value.strip() or len(value) > 500: raise ValueError(key+' must be nonempty text')
        metadata[key] = value
    provenance = payload.get('provenance', {})
    if not isinstance(provenance, (dict, str)): raise ValueError('provenance must be an object or source description')
    try: _digest(provenance)
    except (TypeError, ValueError) as exc: raise ValueError('provenance must be finite JSON data') from exc
    keep = np.isfinite(y) & np.isfinite(C).all(axis=1) & np.array([c is not None for c in cats])
    counts = {c: sum(bool(k) and label == c for label, k in zip(cats, keep)) for c in order}
    small = {c for c in order if counts[c] < cfg['min_category_n']}
    excluded = []
    for i in range(n):
        reasons = []
        if not np.isfinite(y[i]): reasons.append('outcome_missing')
        if not np.isfinite(C[i]).all(): reasons.append('covariate_missing')
        if cats[i] is None: reasons.append('category_missing')
        if keep[i] and cats[i] in small: reasons.append('category_below_declared_minimum')
        if reasons: excluded.append({'sample_id': ids[i], 'source_index': i, 'reasons': reasons})
    keep &= np.array([c not in small for c in cats])
    used = [c for c in order if c not in small]
    if len(used) < 2: raise ValueError('Fewer than two categories remain after complete-case and support filtering')
    if reference is None: reference = used[0]
    if reference not in used: raise ValueError('The declared reference has no usable observations at the chosen minimum support')
    k = int(keep.sum())
    if k < 5 or k <= len(names)+3: raise ValueError('Too few complete observations for the nuisance model')
    yy = y[keep]; CC = C[keep]; used_ids = [s for s, flag in zip(ids, keep) if flag]
    used_cats = [c for c, flag in zip(cats, keep) if flag]
    # Center/scale continuous nuisance variables and the response for stable
    # arithmetic. Category effects are restored to the original outcome unit.
    c_mean = CC.mean(axis=0); c_scale = np.max(np.abs(CC-c_mean), axis=0) if len(names) else np.empty(0)
    if np.any(c_scale == 0): raise ValueError('Constant covariates duplicate the automatically added intercept')
    D = np.column_stack((np.ones(k), (CC-c_mean)/c_scale))
    Ds = D / np.linalg.norm(D, axis=0)
    if np.linalg.matrix_rank(Ds, tol=np.finfo(float).eps*max(Ds.shape)*64) != D.shape[1]:
        raise ValueError('Nuisance covariates including intercept must have full rank; remove dependent columns explicitly')
    y_mean = float(yy.mean()); y_scale = float(np.max(np.abs(yy-y_mean)))
    if y_scale == 0: raise ValueError('A constant phenotype has no residual effect scale')
    if K is not None:
        K = K[np.ix_(keep, keep)]
        diag = float(np.trace(K)/k)
        if diag <= 0: raise ValueError('The included-sample kinship has zero mean diagonal')
        K = K/diag
        k_info.update(analysis_mean_diagonal_before_normalization=diag, normalization='Included K / mean(diag(included K))')
    return {'y': (yy-y_mean)/y_scale, 'D': D, 'K': K, 'cats': used_cats, 'ids': used_ids,
            'raw_ids': ids, 'order': order, 'used': used, 'reference': reference, 'config': cfg,
            'excluded': excluded, 'counts': counts, 'kinship': k_info, 'metadata': metadata,
            'provenance': copy.deepcopy(provenance), 'covariate_names': names,
            'y_mean': y_mean, 'y_scale': y_scale, 'c_mean': c_mean, 'c_scale': c_scale}


def validate_input(payload, config=None):
    data = _validated(payload, config)
    return {'valid': True, 'method_id': METHOD_ID, 'sample_n': len(data['ids']),
            'source_sample_n': len(data['raw_ids']), 'category_n': len(data['used']),
            'reference': data['reference'], 'config': data['config'], 'kinship': data['kinship']}


def _fit(A, y):
    scale = np.linalg.norm(A, axis=0)
    if np.any(scale == 0): raise ValueError('The encoded design contains an empty column')
    U, singular, Vt = linalg.svd(A/scale, full_matrices=False)
    tolerance = np.finfo(float).eps*max(A.shape)*64*singular[0]
    rank = int(np.sum(singular > tolerance)); row = Vt[:rank]
    coef_scaled = row.T@((U[:, :rank].T@y)/singular[:rank])
    residual = y-U[:, :rank]@(U[:, :rank].T@y)
    inverse = (row.T/singular[:rank]**2)@row
    # e_j is estimable exactly when its projection into the coefficient row
    # space equals e_j. This also catches missing null-space directions when
    # p>n; a thin SVD need not explicitly store a complete null-space basis.
    projection = row.T@row
    estimable = np.linalg.norm(np.eye(A.shape[1])-projection, axis=0) <= np.finfo(float).eps*max(A.shape)*256
    return {'rank': rank, 'rss': float(residual@residual), 'coef': coef_scaled/scale,
            'cov_base': inverse/scale[:, None]/scale[None, :], 'estimable': estimable,
            'residual': residual, 'fitted': y-residual, 'singular_values': singular,
            'rank_tolerance': tolerance, 'scale': scale}


def analyze(payload, config=None, outdir=None):
    # Reject non-finite input before hashing; JSON output never sanitizes bad
    # numeric data into silently missing observations.
    d = _validated(payload, config); before = _digest(payload)
    y, D, K, cfg = d['y'], d['D'], d['K'], d['config']
    n = len(y); nonref = [c for c in d['used'] if c != d['reference']]
    H = np.array([[float(c == level) for level in nonref] for c in d['cats']])
    if K is None:
        # OLS has no covariance parameter. Avoid constructing dense n-by-n
        # identity/projection matrices for the 6,000-sample category route.
        ctx = {'h2': None}
        covariance = {'method': 'OLS', 'mode': 'not_applicable', 'h2': None,
                      'sample_n': n, 'fixed_design_rank': D.shape[1],
                      'curve': [], 'selection_target': 'No covariance fraction is fitted without kinship.'}
        wy, wD, wH = y, D, H
    else:
        from gwas_models import null_model_context
        setting = {'mode': 'auto', 'grid_points': cfg['grid_points']} if cfg['kinship_h2'] == 'null_reml' else {'mode': 'manual', 'grid_points': cfg['grid_points'], 'h2': cfg['kinship_h2']}
        # The shared implementation records the bounded null REML path.
        ctx, covariance = null_model_context(y, D, K, setting)
        ev, U = linalg.eigh(K); h = float(ctx['h2']); v = (1-h)+h*np.maximum(ev, 0)
        wy = (U.T@y)/np.sqrt(v)
        wD = (U.T@D)/np.sqrt(v[:, None]); wH = (U.T@H)/np.sqrt(v[:, None])
    A = np.column_stack((wD, wH))
    restricted = _fit(wD, wy); full = _fit(A, wy)
    q = full['rank']-restricted['rank']; df = n-full['rank']
    rss0, rss1 = restricted['rss'], full['rss']
    gain = rss0-rss1; tolerance = np.finfo(float).eps*max(1., rss0)*max(A.shape)*64
    if gain < -tolerance: raise ArithmeticError('Nested category model increased residual sum of squares')
    gain = max(0., gain)
    exact = rss1 <= tolerance
    if q <= 0: test_status = 'no_estimable_category_subspace'
    elif df <= 0: test_status = 'no_residual_degrees_of_freedom'
    elif exact: test_status = 'zero_residual_variation'
    else: test_status = 'ok'
    F = gain/q/(rss1/df) if test_status == 'ok' else None
    pvalue = float(stats.f.sf(F, q, df)) if F is not None else None
    requested_df = len(d['order'])-1
    full_test = len(d['used']) == len(d['order']) and q == requested_df
    global_test = {'status': test_status, 'statistic': F, 'pvalue': pvalue,
                   'requested_df': requested_df, 'estimable_df': q, 'residual_df': df,
                   'full_category_test': full_test, 'null_rank': restricted['rank'], 'full_rank': full['rank'],
                   'rss_null': rss0*d['y_scale']**2, 'rss_full': rss1*d['y_scale']**2,
                   'interpretation': 'Full declared category contrast' if full_test else 'Estimable category subspace only; not all declared category effects are identifiable',
                   'reference': 'Gaussian partial F, conditional on the frozen covariance shape; plug-in approximation when h is null-estimated'}
    rows = []; sigma2 = rss1/df if df > 0 and not exact else None
    quantile = float(stats.t.isf((1-cfg['confidence_level'])/2, df)) if df > 0 else None
    for j, category in enumerate(nonref, start=D.shape[1]):
        estimable = bool(full['estimable'][j])
        estimate = float(full['coef'][j]*d['y_scale']) if estimable else None
        se = float(math.sqrt(max(0., sigma2*full['cov_base'][j, j]))*d['y_scale']) if estimable and sigma2 is not None else None
        low = estimate-quantile*se if se is not None else None
        high = estimate+quantile*se if se is not None else None
        tstat = estimate/se if se is not None and se > 0 else None
        rows.append({'category': category, 'reference': d['reference'], 'sample_n': d['cats'].count(category),
                     'reference_n': d['cats'].count(d['reference']), 'estimable': estimable,
                     'effect': estimate, 'standard_error': se, 'confidence_lower': low, 'confidence_upper': high,
                     'confidence_level': cfg['confidence_level'], 't_statistic': tstat,
                     'pvalue': float(2*stats.t.sf(abs(tstat), df)) if tstat is not None else None,
                     'interval_scope': 'pointwise; no familywise adjustment', 'unit': d['metadata']['unit'],
                     'status': 'not_estimable' if not estimable else 'ok' if se is not None else test_status})
    support = [{'category': c, 'complete_case_n_before_support_filter': d['counts'][c],
                'analysis_n': d['cats'].count(c), 'included': c in d['used'], 'reference': c == d['reference'],
                'reason': None if c in d['used'] else 'below_declared_minimum_or_no_complete_observations'} for c in d['order']]
    fitted_raw = np.column_stack((D, H))@full['coef']
    residuals = [{'sample_id': s, 'category': c, 'observed': float(v*d['y_scale']+d['y_mean']),
                  'fitted': float(f*d['y_scale']+d['y_mean']), 'residual': float((v-f)*d['y_scale'])}
                 for s, c, v, f in zip(d['ids'], d['cats'], y, fitted_raw)]
    covariance['response_scale'] = 'Centered and numerically scaled outcome; covariance h is unchanged by this affine transformation.'
    state = 'complete' if test_status == 'ok' and full_test and all(row['estimable'] for row in rows) else 'partial'
    if covariance.get('all_refinements_converged') is False: state = 'partial'
    summary = {**d['metadata'], 'sample_n': n, 'source_sample_n': len(d['raw_ids']), 'excluded_n': len(d['excluded']),
               'category_n': len(d['used']), 'declared_category_n': len(d['order']), 'reference': d['reference'],
               'global_test': global_test, 'kinship_h2': ctx.get('h2'),
               'confidence_level': cfg['confidence_level'], 'estimable_contrast_n': sum(r['estimable'] for r in rows)}
    result = {'schema': SCHEMA, 'method_id': METHOD_ID, 'status': state, 'rows': rows,
              'summary': summary, 'config': cfg, 'formulas': FORMULAS, 'references': REFERENCES,
              'tables': {'global_test': [global_test], 'category_effects': rows, 'category_support': support,
                         'excluded_samples': d['excluded'], 'observations': residuals},
              'diagnostics': {'covariance': covariance, 'kinship': d['kinship'],
                              'source_sample_ids': d['raw_ids'], 'analysis_sample_ids': d['ids'],
                              'category_order': d['order'], 'included_category_order': d['used'],
                              'rank_tolerance': float(full['rank_tolerance']), 'singular_values': full['singular_values'],
                              'response_center': d['y_mean'], 'response_scale': d['y_scale'],
                              'covariate_center': d['c_mean'], 'covariate_scale': d['c_scale'],
                              'zero_residual_tolerance_scaled': tolerance},
              'scope': 'Association of one explicitly declared mutually exclusive locus category with a quantitative outcome. No category construction, phase inference, causal effect or gene-set test is performed.',
              'parameter_origin': {'mode': 'Interface preference; default and data_driven both estimate null covariance by REML when K is supplied. Manual h is explicitly fixed.',
                                   'confidence_level': 'Requested pointwise confidence coverage; not fitted to P values.',
                                   'min_category_n': 'Declared sample-support inclusion rule, applied before the model; excluded categories narrow the tested population.',
                                   'kinship_h2': 'Null-model REML or declared fixed fraction, frozen across nested models.',
                                   'grid_points': 'Numerical resolution for the bounded null REML path, not a significance threshold.'},
              'provenance': {'input_sha256': before, 'input_unchanged': True, 'source': d['provenance'],
                             'analysis_sample_ids_sha256': _digest(d['ids']),
                             'category_definition': 'One supplied, mutually exclusive category per sample at one declared locus.',
                             'multiple_testing': 'One global test for this request; category contrasts are pointwise. Across loci and post-selection categories require a separately declared testing family.'}}
    if _digest(payload) != before: raise AssertionError('Source input was modified')
    result = _plain(result)
    json.dumps(result, allow_nan=False)
    if outdir is not None:
        out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
        (out/'hap_omnibus.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
        for name, records in result['tables'].items():
            columns = list(dict.fromkeys(k for row in records for k in row))
            with (out/(name+'.tsv')).open('w', encoding='utf8', newline='') as handle:
                writer = csv.writer(handle, delimiter='\t', lineterminator='\n'); writer.writerow(columns)
                def cell(x):
                    if isinstance(x, (list, dict)): return json.dumps(x, ensure_ascii=False)
                    if isinstance(x, str) and x.lstrip().startswith(('=', '+', '-', '@')): return "'"+x
                    return x
                writer.writerows([cell(row.get(k)) for k in columns] for row in records)
    return result


def example():
    rng = np.random.default_rng(20261022); n = 60
    categories = ['Hap_A', 'Hap_B', 'Hap_C']*(n//3)
    c = rng.normal(size=n); effect = {'Hap_A': 0., 'Hap_B': .7, 'Hap_C': -.4}
    y = 2+.3*c+np.array([effect[x] for x in categories])+rng.normal(0, .6, n)
    return {'method_id': METHOD_ID, 'payload': {'sample_ids': [f'synthetic_{i+1:03d}' for i in range(n)],
            'outcome': y.tolist(), 'categories': categories, 'category_order': ['Hap_A', 'Hap_B', 'Hap_C'],
            'reference': 'Hap_A', 'covariates': c[:, None].tolist(), 'covariate_names': ['baseline'],
            'trait': 'synthetic quantitative phenotype', 'locus_id': 'synthetic_single_locus', 'unit': 'synthetic unit',
            'provenance': {'source': 'Declared synthetic example; no study samples'}},
            'config': {'mode': 'default', 'confidence_level': .95, 'min_category_n': 1,
                       'kinship_h2': 0., 'grid_points': 21}, 'synthetic': True}
