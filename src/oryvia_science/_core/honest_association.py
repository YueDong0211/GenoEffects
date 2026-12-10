"""Train-only discovery followed by independent marginal association confirmation.

The quantile aggregator follows Meinshausen, Meier and Buehlmann (2009).
The tested target here is a fixed raw-covariate-adjusted marginal Gaussian
model, rather than that paper's screened joint-regression coefficient.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from pathlib import Path

import numpy as np
from scipy import linalg, special, stats

import pipeline_validation as pipeline
from phenotype_validation import _clean, _digest, _integer
from gxe_mixed import _write
from prediction_design_contract import (training_variant_contract,
                                        selected_variant_contract,
                                        implementation_fingerprint)

SCHEMA = 'oryvia.honest_association.v1'
METHOD_ID = 'honest_association'
METHOD_NAME = 'Honest effect re-estimation by sample splitting'
PAYLOAD_KEYS = set(pipeline.PAYLOAD_KEYS)
CONFIG_KEYS = {'mode', 'association_model', 'repetitions', 'seed', 'n_pcs',
               'selection_rule', 'top_k', 'lfsr_threshold', 'aggregation',
               'gamma', 'gamma_min', 'alpha', 'confidence_level',
               'eb_grid_size', 'eb_max_iter', 'eb_tolerance',
               'panel_unselected_confirmed', 'independent_units_confirmed',
               'gaussian_marginal_model_confirmed'}
LIMITS = {'min_complete_samples': 48, 'max_samples': 500, 'max_markers': 2048,
          'max_cells': 500000, 'max_covariates': 12, 'max_repetitions': 64,
          'max_selected': 128, 'max_decomposition_work': 6000000000}
REFERENCES = [
    {'id': 'WassermanRoeder2009',
     'title': 'Wasserman L, Roeder K (2009). High-dimensional variable selection. Annals of Statistics 37:2178–2201.',
     'url': 'https://pmc.ncbi.nlm.nih.gov/articles/PMC2752029/',
     'supports': 'Separate outcome-driven discovery from independent confirmation.'},
    {'id': 'MeinshausenMeierBuhlmann2009',
     'title': 'Meinshausen N, Meier L, Bühlmann P (2009). P-values for high-dimensional regression. JASA 104:1671–1681.',
     'url': 'https://people.math.ethz.ch/~peterbu/Files/Manuscripts/pvaluesJASA2009.pdf',
     'supports': 'Multiplicity-adjusted split P values, fixed quantile aggregation and logarithmically corrected adaptive quantile aggregation. The original joint-null theorem additionally assumes sure screening and sparse selected models.'},
    {'id': 'Stephens2017',
     'title': 'Stephens M (2017). False discovery rates: a new deal. Biostatistics 18:275–294.',
     'url': 'https://pmc.ncbi.nlm.nih.gov/articles/PMC5379932/',
     'supports': 'Training-only normal-mixture empirical Bayes ranking and declared local false-sign selection.'},
]
FORMULAS = [{'id': 'honest.marginal',
  'latex': 'Y_i=C_i^T\\gamma_j+X_{ij}\\beta_j+\\varepsilon_{ij},\\quad \\varepsilon_{ij}\\mid C_i,X_{ij}\\sim '
           'N(0,\\sigma_j^2)',
  'meaning': 'For each tested marker, independent-material marginal Gaussian regression with the same raw adjustment '
             'columns in every validation split. Discovery PCs and kinship do not change this validation estimand.',
  'symbols': {'i,j,C_i,X_ij': 'Independent original material i, original marker j, fixed raw adjustment vector '
                              'including intercept and its original dosage/carrier value.',
              'gamma_j,beta_j': 'Marker-specific nuisance coefficient vector and covariate-adjusted single-marker '
                                'marginal slope; other markers are not in this validation model.',
              'epsilon_ij,sigma_j^2': 'Independent homoscedastic Gaussian marginal errors and positive variance for '
                                      'this marker-specific model.',
              'n_j,q,df': 'Marker-specific complete validation count, number of raw nuisance covariates and '
                          'df=n_j-q-2 (intercept, q covariates and one marker).',
              'working_scaling': 'Validation covariates are internally centered/scaled with validation ddof=0; the '
                                 'intercept keeps the same raw covariate column space. Discovery PCs/K never enter '
                                 'this validation estimand.'},
  'units': 'Y has phenotype unit U; beta_j has U per original dosage unit or carrier contrast. SE/intervals share '
           'beta units; t and P are dimensionless.',
  'assumptions': ['Original material units, unselected input panel and each marginal Gaussian model must be '
                  'explicitly confirmed.',
                  'Discovery and validation halves are disjoint per split; repeated/family-correlated observations '
                  'are unsupported on this validation route.',
                  'Full-rank stable validation design and positive residual variance are required; an unestimable '
                  'test contributes P=1 rather than a fabricated coefficient.'],
  'reference_urls': ['https://pmc.ncbi.nlm.nih.gov/articles/PMC2752029/',
                     'https://people.math.ethz.ch/~peterbu/Files/Manuscripts/pvaluesJASA2009.pdf']},
 {'id': 'honest.split',
  'latex': 'P_j^{(b)}=\\begin{cases}\\min\\{1,|S_b|p_j^{(b)}\\},&j\\in S_b\\text{ and '
           'estimable},\\\\1,&\\text{otherwise},\\end{cases}',
  'meaning': 'The discovered family S_b uses training outcomes only. All original markers remain in the family; '
             'failed or unselected tests contribute one.',
  'symbols': {'b,B,j': 'Split b in 1..B and original input marker j; B equals the requested repetition count even if '
                       'a discovery or validation fit fails.',
              'S_b': 'Training-outcome-only selected marker-ID family, via predeclared top_k or training EB '
                     'local-false-sign cutoff.',
              '|S_b|': 'Number of selected original marker IDs, retaining exact aliases as distinct original '
                       'hypotheses and quota slots.',
              'p_j^(b)': 'Two-sided raw OLS t-test P from independent validation data for the fixed raw-covariate '
                         'marginal null.',
              'P_j^(b)': 'Bonferroni-adjusted selected-family P; unselected, discovery-failed or unestimable '
                         'marker/split entries remain one in the full B by original-marker matrix.'},
  'units': 'Selection counts and all P values are dimensionless. Split beta estimates stay in original units and are '
           'not pooled as independent estimates.',
  'assumptions': ['S_b is chosen without validation outcomes; the raw marginal test must be conditionally valid '
                  'under its stated model.',
                  'Selection-family Bonferroni accounts for all selected original IDs, not a collapsed alias-group '
                  'count.',
                  'This is an extension to separately valid marginal-null tests, not a proof of EB sure screening or '
                  'the source paper screened joint-coefficient theorem.'],
  'reference_urls': ['https://people.math.ethz.ch/~peterbu/Files/Manuscripts/pvaluesJASA2009.pdf',
                     'https://pmc.ncbi.nlm.nih.gov/articles/PMC2752029/']},
 {'id': 'honest.quantile',
  'latex': 'Q_j(\\gamma)=\\min\\{1,P_{j,(\\lceil B\\gamma\\rceil)}/\\gamma\\}',
  'meaning': 'A prespecified quantile of the B adjusted split P values, using an exact order statistic rather than '
             'interpolation.',
  'symbols': {'j,B': 'Original marker and requested number of splits, including failed/unselected entries fixed at '
                     'one.',
              'gamma': 'One prespecified aggregation quantile strictly between zero and one, not selected to '
                       'minimize a reported P.',
              'P_j,(k)': 'kth smallest adjusted split P among all B entries for marker j.',
              'ceil(B*gamma)': 'Exact order-statistic index; Decimal arithmetic avoids binary floating-point '
                               'rounding of the quantile index.',
              'Q_j(gamma)': 'Capped quantile-aggregated P, with arbitrary dependence across split statistics allowed '
                            'by the source argument.'},
  'units': 'Quantile indices, gamma and aggregated probabilities are dimensionless; B is not independent '
           'replication.',
  'assumptions': ['Each split contribution is a valid selected-family adjusted marginal-null test or one on failure.',
                  'The quantile is fixed in advance; arbitrary overlapping-split dependence is not replaced by '
                  'independence.',
                  'Repeated split estimates/t intervals remain descriptive and are not merged into a single '
                  'posterior or confidence interval.'],
  'reference_urls': ['https://people.math.ethz.ch/~peterbu/Files/Manuscripts/pvaluesJASA2009.pdf']},
 {'id': 'honest.adaptive',
  'latex': 'P_j=\\min\\{1,(1-\\log\\gamma_{\\min})\\inf_{\\gamma\\in(\\gamma_{\\min},1)}Q_j(\\gamma)\\}',
  'meaning': 'Explicit adaptive quantile aggregation pays the logarithmic correction; the infimum is evaluated at '
             'finite order-statistic endpoints, including the limit at one.',
  'symbols': {'gamma_min': 'Prespecified lower quantile bound in (0,1). The logarithm is natural.',
              'Q_j(gamma),P_j': 'Quantile-aggregated split P and capped adaptive aggregate with multiplicative '
                                '1-log(gamma_min) penalty.',
              'infimum': 'Computed at order-statistic endpoints k/B with k> B*gamma_min, including the limit at '
                         'gamma=1; no interpolation or uncorrected minimum is used.',
              'B,j': 'Requested split count and original marker; every failed/unselected entry remains in this '
                     'aggregation.',
              'alpha': 'Separate declared rejection threshold applied only after the corrected aggregate, not a '
                       'choice of gamma_min.'},
  'units': 'All quantities are dimensionless. The logarithmic correction pays for searching quantiles, not for '
           'arbitrary earlier phenotype or model searches.',
  'assumptions': ['Requires valid split contributions for the same marginal-null target; overlap between splits is '
                  'allowed.',
                  'The original joint-null/sure-screening theorem is not claimed for this marginal-validation '
                  'adaptation.',
                  'Adaptive aggregation is not the posterior probability of a causal effect, and confirmed '
                  'association still needs study-specific interpretation.'],
  'reference_urls': ['https://people.math.ethz.ch/~peterbu/Files/Manuscripts/pvaluesJASA2009.pdf']}]

SCREENING_ABLATION_SCORES = ('eb_posterior_mean', 'unshrunk_effect', 'marginal_z')


def rank_training_scan(scan, score):
    """Rank one shared eligible training scan without any validation inputs.

    The raw-effect and z comparators do not access posterior or prior fields.
    Original marker indices break ties and preserve aliases as budget slots.
    """
    if score not in SCREENING_ABLATION_SCORES:
        raise ValueError('Unknown training screening score')
    eligible = [r for r in scan if r.get('status') == 'complete'
                and isinstance(r.get('beta_per_training_sd'), (int, float))
                and math.isfinite(r['beta_per_training_sd'])
                and isinstance(r.get('se'), (int, float))
                and math.isfinite(r['se']) and r['se'] > 0]
    def value(row):
        if score == 'eb_posterior_mean':
            mean = row.get('posterior_mean')
            if not isinstance(mean, (int, float)) or not math.isfinite(mean):
                raise ValueError('Nonfinite EB score in the shared eligible scan')
            return abs(mean)
        beta = abs(row['beta_per_training_sd'])
        return beta if score == 'unshrunk_effect' else beta / row['se']
    return [r['marker_id'] for r in sorted(eligible,
            key=lambda r: (-value(r), r['original_marker_index']))]


def _fraction(value, name, low=0., high=1., closed=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(name + ' must be finite numeric')
    if not ((low <= value <= high) if closed else (low < value < high)):
        raise ValueError(name + ' is outside the supported range')
    return float(value)


def _settings(config=None):
    if config is not None and (not isinstance(config, dict) or set(config)-CONFIG_KEYS):
        raise ValueError('Unknown honest_association settings')
    raw = copy.deepcopy(config or {})
    c = {'mode': 'default', 'association_model': 'GLM', 'repetitions': 20,
         'seed': 20261024, 'n_pcs': 0, 'top_k': 20, 'lfsr_threshold': .1,
         'aggregation': 'fixed_gamma', 'gamma': .5, 'gamma_min': .05,
         'alpha': .05, 'confidence_level': .95, 'eb_grid_size': 20,
         'eb_max_iter': 1000, 'eb_tolerance': 1e-8,
         'panel_unselected_confirmed': False, 'independent_units_confirmed': False,
         'gaussian_marginal_model_confirmed': False}
    c.update(raw)
    for key in ('panel_unselected_confirmed', 'independent_units_confirmed', 'gaussian_marginal_model_confirmed'):
        if c[key] is not True:
            raise ValueError('Confirm ' + key + ' before independent marginal confirmation')
    if c['mode'] not in ('default', 'manual', 'data_driven'):
        raise ValueError('mode must be default, manual or data_driven')
    if c['association_model'] not in ('GLM', 'MLM'):
        raise ValueError('Discovery association_model must be GLM or MLM')
    expected = 'lfsr' if c['mode'] == 'data_driven' else 'top_k'
    c.setdefault('selection_rule', expected)
    if c['selection_rule'] != expected:
        raise ValueError('default/manual use top_k; data_driven uses training-only lfsr')
    if c['mode'] == 'manual' and 'top_k' not in raw:
        raise ValueError('manual mode requires an explicit top_k')
    for key, lo, hi in [('repetitions', 1, 64), ('seed', 0, 2147483647), ('n_pcs', 0, 10),
                        ('top_k', 1, 128), ('eb_grid_size', 8, 50), ('eb_max_iter', 20, 3000)]:
        c[key] = _integer(c[key], key, lo, hi)
    c['lfsr_threshold'] = _fraction(c['lfsr_threshold'], 'lfsr_threshold', 0., .5, True)
    for key in ('gamma', 'gamma_min', 'alpha', 'confidence_level'):
        c[key] = _fraction(c[key], key)
    c['eb_tolerance'] = _fraction(c['eb_tolerance'], 'eb_tolerance', 1e-11, 1e-4, True)
    if c['aggregation'] not in ('fixed_gamma', 'adaptive'):
        raise ValueError('aggregation must be fixed_gamma or adaptive')
    return c


def aggregate_pvalues(values, *, aggregation='fixed_gamma', gamma=.5, gamma_min=.05):
    """Exact quantile aggregation; arbitrary dependence across splits is allowed."""
    if not isinstance(values, (list, tuple, np.ndarray)) or len(values) == 0:
        raise ValueError('At least one split P value is required')
    a = []
    for p in values:
        if isinstance(p, (bool, np.bool_)) or not isinstance(p, (int, float, np.number)) or not math.isfinite(float(p)) or not 0 <= p <= 1:
            raise ValueError('Split P values must lie in [0,1]')
        a.append(float(p))
    a.sort(); B = len(a)
    if aggregation == 'fixed_gamma':
        gamma = _fraction(gamma, 'gamma')
        k = max(1, int((Decimal(str(gamma))*B).to_integral_value(rounding=ROUND_CEILING)))
        return min(1., a[k-1]/gamma)
    if aggregation != 'adaptive': raise ValueError('Unknown aggregation')
    gamma_min = _fraction(gamma_min, 'gamma_min')
    # gamma lies strictly above gamma_min; k=B evaluates its limit at one.
    first = int((Decimal(str(gamma_min))*B).to_integral_value(rounding=ROUND_FLOOR))+1
    best = min(a[k-1]/(k/B) for k in range(first, B+1))
    return min(1., (1-math.log(gamma_min))*best)


def _prepare(payload, config=None):
    if not isinstance(payload, dict) or set(payload)-PAYLOAD_KEYS:
        raise ValueError('Use original genotype/outcome and raw covariates; unknown or precomputed fields are rejected')
    if config is not None and 'config' in payload:
        raise ValueError('Supply config inside payload or separately, not both')
    if payload.get('groups') is not None:
        raise ValueError('honest_association supports independent materials only; grouped/related observations require a different confirmation model')
    cfg = _settings(payload.get('config') if config is None else config)
    discovery_cfg = {'mode': 'manual', 'top_k': cfg['top_k'], 'ridge_lambda': 1.,
        'association_model': cfg['association_model'], 'n_pcs': cfg['n_pcs'],
        'panel_unselected_confirmed': True, 'eb_grid_size': cfg['eb_grid_size'],
        'eb_max_iter': cfg['eb_max_iter'], 'eb_tolerance': cfg['eb_tolerance']}
    checked = copy.deepcopy(payload); checked.pop('config', None)
    _, ids, markers, X, y, C, groups, excluded = pipeline._validate(checked, discovery_cfg)
    n = len(ids)
    if n < 48: raise ValueError('At least 48 complete independent materials are required; each half needs 24')
    order = np.argsort(np.asarray(ids), kind='stable')
    ids = [ids[i] for i in order]; X, y, C = X[order], y[order], C[order]
    nt = n//2
    if nt <= C.shape[1]+cfg['n_pcs']+3 or n-nt <= C.shape[1]+3:
        raise ValueError('Insufficient residual information after the declared adjustment dimension')
    work = cfg['repetitions']*(nt*nt*len(markers)+nt**3)
    if work > LIMITS['max_decomposition_work']:
        raise ValueError('Declared repetitions exceed the dense decomposition work budget; use an explicit smaller panel or repetition count')
    rng = np.random.default_rng(cfg['seed']); plans = []
    for b in range(cfg['repetitions']):
        perm = rng.permutation(n)
        plans.append((np.sort(perm[:nt]), np.sort(perm[nt:])))
    return {'config': cfg, 'discovery_config': discovery_cfg, 'ids': ids, 'markers': markers,
            'X': X, 'y': y, 'C': C, 'excluded': excluded, 'plans': plans,
            'estimated_decomposition_work': work}


def validate_input(payload, config=None):
    d = _prepare(payload, config); cfg = d['config']
    return {'status': 'READY', 'method_id': METHOD_ID, 'analysis_n': len(d['ids']),
            'sample_n': len(d['ids']), 'marker_n': len(d['markers']),
            'repetition_n': cfg['repetitions'], 'training_fit_count': cfg['repetitions'],
            'discovery_n': len(d['plans'][0][0]), 'validation_n': len(d['plans'][0][1]),
            'estimated_decomposition_work': d['estimated_decomposition_work'], 'config': cfg}


def _lfsr(beta, se, prior):
    tau = np.asarray(prior['tau'], float); pi = np.asarray(prior['pi'], float)
    variance = se*se+tau*tau
    logpi = np.full(len(pi), -np.inf); logpi[pi > 0] = np.log(pi[pi > 0])
    logw = logpi-.5*(np.log(2*np.pi*variance)+beta*beta/variance)
    w = np.exp(logw-special.logsumexp(logw))
    mu = tau*tau/variance*beta; sd = np.sqrt(tau*tau*se*se/variance)
    pos = np.ones(len(tau)); neg = np.ones(len(tau)); continuous = sd > 0
    neg[continuous] = special.ndtr(-mu[continuous]/sd[continuous])
    pos[continuous] = special.ndtr(mu[continuous]/sd[continuous])
    return float(min(w@pos, w@neg))


def validation_effect(x, y, C, confidence_level=.95):
    """Classical OLS t inference for raw-dose coefficient and fixed raw C."""
    x, y, C = np.asarray(x, float), np.asarray(y, float), np.asarray(C, float)
    mask = np.isfinite(x)&np.isfinite(y)&np.isfinite(C).all(axis=1)
    x, y, C = x[mask], y[mask], C[mask]
    n, q = len(y), C.shape[1]
    if n <= q+2: raise ValueError('insufficient_validation_degrees_of_freedom')
    if q:
        means = C.mean(axis=0); scales = C.std(axis=0)
        if np.any(scales <= 0): raise ValueError('validation_adjustment_constant')
        C = (C-means)/scales
    D = np.column_stack([np.ones(n), C, x])
    singular = linalg.svdvals(D)
    if singular[-1] <= max(D.shape)*np.finfo(float).eps*singular[0]*10 or singular[0]/singular[-1] > 1e10:
        raise ValueError('validation_marker_not_estimable_after_adjustment')
    # QR-based covariance avoids the squared conditioning of inverse(D.T@D).
    Q, R = linalg.qr(D, mode='economic'); yc = y-y.mean()
    coef = linalg.solve_triangular(R, Q.T@yc)
    residual = yc-D@coef; df = n-D.shape[1]; rss = float(residual@residual)
    if rss <= np.finfo(float).eps*max(float(np.sum((y-y.mean())**2)), np.finfo(float).tiny):
        raise ValueError('validation_residual_variance_not_estimable')
    invR = linalg.solve_triangular(R, np.eye(len(coef)))
    se = math.sqrt(rss/df*float(invR[-1]@invR[-1])); beta = float(coef[-1])
    if not math.isfinite(se) or se <= 0: raise ValueError('validation_standard_error_not_estimable')
    t = beta/se; p = float(2*stats.t.sf(abs(t), df))
    half = float(stats.t.isf((1-confidence_level)/2, df))*se
    return {'beta': beta, 'se': se, 't': t, 'df': df, 'p_raw': p,
            'ci_low': beta-half, 'ci_high': beta+half, 'n_complete': n,
            'raw_dose_effect': True}


def example():
    from platform_runtime import registered_example
    doc = json.loads((registered_example('honest_association')).read_text(encoding='utf8'))
    request = doc.get('request', doc)
    payload = copy.deepcopy(request.get('payload', request))
    if 'config' in request and 'payload' in request: payload['config'] = request['config']
    return payload


def _analyze(payload, config=None, outdir=None, *, prepared=None,
             screening_score='eb_posterior_mean', training_cache=None):
    original = copy.deepcopy(payload); d = _prepare(payload, config) if prepared is None else prepared; cfg = d['config']
    ids, markers, X, y, C = (d[k] for k in ('ids', 'markers', 'X', 'y', 'C'))
    positions = {v: i for i, v in enumerate(markers)}
    split_effects, memberships, scans, receipts = [], [], [], []
    P = np.ones((cfg['repetitions'], len(markers))); complete_splits = 0
    for b, (train, test) in enumerate(d['plans']):
        split_id = b+1; train_ids = [ids[i] for i in train]; test_ids = [ids[i] for i in test]
        memberships.extend({'split_id': split_id, 'sample_id': ids[i], 'role': role}
                           for role, rows in (('discovery', train), ('validation', test)) for i in rows)
        base = {'split_id': split_id, 'training_sample_ids': train_ids,
                'validation_sample_ids': test_ids, 'validation_adjustment': 'intercept + original raw covariates only',
                'validation_covariate_names': copy.deepcopy(payload.get('covariate_names', [])),
                'variant_feature_contract': training_variant_contract(X[train], markers, train_ids)}
        try:
            cached = training_cache.get(b) if training_cache is not None else None
            if cached is not None:
                if cached['status'] != 'complete':
                    raise ValueError(cached['reason'])
                receipt = copy.deepcopy(cached['receipt'])
            else:
                fitted = pipeline.fit_training_pipeline(X[train], y[train], C[train], markers, train_ids, d['discovery_config'])
                receipt = copy.deepcopy(fitted['receipt'])
                if training_cache is not None:
                    # Check the same eligibility and EB availability once. A
                    # prior failure is shared, never a different arm's subset.
                    rank_training_scan(receipt['all_candidate_scan'], 'eb_posterior_mean')
                    training_cache[b] = {'status': 'complete', 'receipt': copy.deepcopy(receipt)}
        except (ValueError, linalg.LinAlgError) as exc:
            if training_cache is not None and b not in training_cache:
                training_cache[b] = {'status': 'discovery_failed', 'reason': str(exc)}
            receipts.append({**base, 'status': 'discovery_failed', 'reason': str(exc),
                             'training_input_sha256': _digest({'ids': train_ids, 'X': X[train], 'y': y[train], 'C': C[train]}),
                             'selected_marker_ids': [], 'all_original_markers_assigned_p_one': True})
            continue
        common_scan_sha = _digest(receipt['all_candidate_scan'])
        ranked = (receipt['candidate_ranking'] if training_cache is None else
                  rank_training_scan(receipt['all_candidate_scan'], screening_score))
        scanmap = {r['marker_id']: r for r in receipt['all_candidate_scan']}
        if screening_score == 'eb_posterior_mean':
            prior = receipt['empirical_prior']
            for marker in ranked:
                row = scanmap[marker]
                row['training_lfsr'] = _lfsr(row['beta_per_training_sd'], row['se'], prior)
        if cfg['selection_rule'] == 'top_k': selected = ranked[:cfg['top_k']]
        else:
            selected = [m for m in ranked if scanmap[m]['training_lfsr'] <= cfg['lfsr_threshold']]
            if len(selected) > LIMITS['max_selected']:
                raise ValueError('Training lfsr selected more than 128 markers; choose a stricter declared threshold or smaller original panel')
        scan_rows = [{**r, 'split_id': split_id, 'selected': r['marker_id'] in selected} for r in receipt['all_candidate_scan']]
        receipt['variant_feature_contract'] = copy.deepcopy(base['variant_feature_contract'])
        scans.extend(scan_rows)
        receipts.append({**base, 'status': 'complete', 'selected_marker_ids': selected,
                         'selected_family_size': len(selected), 'training': copy.deepcopy(receipt),
                         'variant_feature_diagnostics': selected_variant_contract(base['variant_feature_contract'], selected)})
        if training_cache is not None:
            receipts[-1]['screening_ablation'] = {
                'score': screening_score, 'candidate_ranking': ranked,
                'eligible_marker_ids': [r['marker_id'] for r in receipt['all_candidate_scan'] if r['marker_id'] in ranked],
                'common_training_scan_sha256': common_scan_sha,
                'requested_top_k': cfg['top_k'], 'actual_selected_n': len(selected),
                'prior_or_posterior_used_by_selector': screening_score == 'eb_posterior_mean'}
        complete_splits += 1
        for marker in selected:
            j = positions[marker]; good = np.isfinite(X[test, j])
            row = {'split_id': split_id, 'marker_id': marker, 'status': 'complete',
                   'selected_family_size': len(selected), 'n_validation': len(test),
                   'validation_sample_ids': [ids[i] for i in test[good]],
                   'excluded_genotype_sample_ids': [ids[i] for i in test[~good]],
                   'beta': None, 'se': None, 't': None, 'df': None, 'p_raw': None,
                   'ci_low': None, 'ci_high': None, 'n_complete': int(good.sum()), 'p_adjusted': 1.}
            try:
                row.update(validation_effect(X[test, j], y[test], C[test], cfg['confidence_level']))
                row['p_adjusted'] = min(1., len(selected)*row['p_raw'])
                P[b, j] = row['p_adjusted']
            except (ValueError, linalg.LinAlgError) as exc:
                row.update(status='not_estimable', reason=str(exc))
            split_effects.append(row)
    rows = []
    for j, marker in enumerate(markers):
        selected = [r for r in split_effects if r['marker_id'] == marker]
        valid = [r for r in selected if r['status'] == 'complete']
        positive = sum(r['beta'] > 0 for r in valid); negative = sum(r['beta'] < 0 for r in valid)
        p = aggregate_pvalues(P[:, j], aggregation=cfg['aggregation'], gamma=cfg['gamma'], gamma_min=cfg['gamma_min'])
        rows.append({'marker_id': marker, 'p_aggregated': p, 'rejected': p <= cfg['alpha'],
            'selected_n': len(selected), 'selection_frequency': len(selected)/cfg['repetitions'],
            'validation_n': len(valid), 'positive_n': positive, 'negative_n': negative,
            'descriptive_sign_agreement': max(positive, negative)/len(valid) if valid else None,
            'status': 'complete' if valid else ('not_estimable' if selected else 'not_selected'),
            'split_adjusted_p_values': P[:, j].tolist()})
    tables = {'marker_summary': rows, 'split_effects': split_effects, 'split_membership': memberships,
              'training_scan': scans, 'training_receipts': receipts, 'excluded_samples': d['excluded']}
    result = {'schema': SCHEMA, 'method_id': METHOD_ID, 'name': METHOD_NAME,
        'status': 'complete' if complete_splits == cfg['repetitions'] and all(r['status'] == 'complete' for r in split_effects) else 'partial',
        'config': cfg, 'rows': rows, 'tables': tables,
        'summary': {'family_size': len(markers), 'repetition_n': cfg['repetitions'],
                    'complete_split_n': complete_splits, 'selected_union_n': sum(r['selected_n'] > 0 for r in rows),
                    'confirmed_n': sum(r['rejected'] for r in rows)},
        'scope': {'estimand': 'raw-covariate-adjusted single-marker marginal slope in original phenotype units per one unit of the original 0–2 dosage or 0/1 carrier code; carrier differences are not relabelled as allele-count effects',
                  'null_model': 'For every tested marker j, Y|C,X_j has a linear conditional mean and independent homoskedastic Gaussian errors across original material units.',
                  'discovery': 'Training-only GLM/MLM -> EB ranking or declared training lfsr; n_pcs and fitted kinship affect discovery only.',
                  'variant_features': 'Original marker IDs remain the hypothesis family and selection quota, including exact aliases. Training-only pattern diagnostics never collapse that family or change Bonferroni/aggregation denominators.',
                  'multiplicity': 'Training-selected family Bonferroni followed by fixed or corrected adaptive quantile aggregation; unselected and failed tests have P=1 in the full original family.',
                  'extension_from_source': 'The MMB2009 quantile/union-bound argument is applied to separately valid marginal-null tests; this is not its screened joint-coefficient theorem or a sure-screening guarantee for EB.',
                  'intervals': 'Each split has its own validation t interval. Repeated split estimates and intervals share observations and are not combined as independent evidence.',
                  'sign_frequency': 'Descriptive sign agreement among estimable validation splits; not posterior probability or an additional calibrated test.',
                  'causality': 'Confirmed marginal association is not a causal effect.',
                  'groups': 'Only explicitly confirmed independent material units; repeated measurements and correlated family/group observations are not supported.'},
        'receipt': {'input_sha256': _digest(original), 'config_sha256': _digest(cfg), 'source_modified': False,
                    'sample_ids': ids, 'original_marker_ids': markers, 'validation_pcs_used': False,
                    'validation_outcomes_used_for_selection': False, 'selection_fraction': .5,
                    'estimated_decomposition_work': d['estimated_decomposition_work'],
                    'implementation_sha256': __import__('hashlib').sha256(Path(__file__).read_bytes()).hexdigest(),
                    'implementation_sha256_scope': 'honest_association.py wrapper file only; full source and lock identity is implementation_fingerprint',
                    'implementation_fingerprint': implementation_fingerprint(['honest_association.py']),
                    'covariate_provenance': copy.deepcopy(payload.get('covariate_provenance', []))},
        'provenance': copy.deepcopy(payload.get('provenance', {})),
        'formulas': FORMULAS, 'references': REFERENCES, 'files': []}
    if training_cache is not None:
        result['scope']['discovery'] = (
            'Shared training-only preprocessing and GLM/MLM scan; top-k score = ' + screening_score +
            '. The common fitted receipt retains EB diagnostics, but only the EB selector reads them.')
        result['receipt']['screening_ablation_score'] = screening_score
    if outdir is not None:
        out = Path(outdir)
        files = [f'honest_{name}.tsv' for name in tables]+['honest_association.json', 'honest_replay.json']
        if out.exists() and any((out/f).exists() for f in files):
            raise ValueError('Use a new output directory; existing honest-association files are not overwritten')
        out.mkdir(parents=True, exist_ok=True)
        for name, records in tables.items(): _write(out/f'honest_{name}.tsv', _clean(records))
        replay = {'payload': original}
        if config is not None: replay['config'] = config
        (out/'honest_replay.json').write_text(json.dumps(replay, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
        result['files'] = files
        (out/'honest_association.json').write_text(json.dumps(_clean(result), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    return _clean(result)


def analyze(payload, config=None, outdir=None):
    """Product analysis; its original EB/lfsr selection behavior is unchanged."""
    return _analyze(payload, config, outdir)


def analyze_selection_ablation(payload, config=None):
    """Research validation API: paired screening scores at the same top-k budget.

    One shared training fit (including its EB fit) supplies each split's scan.
    Only the selector changes; this is not an equal-compute or no-EB-runtime
    comparison. It neither selects a preferred arm nor changes product defaults.
    """
    d = _prepare(payload, config)
    if d['config']['selection_rule'] != 'top_k':
        raise ValueError('Selection ablation requires a prespecified top_k; lfsr thresholds are not converted into raw-score thresholds')
    cache = {}; arms = {}
    for score in SCREENING_ABLATION_SCORES:
        arms[score] = _analyze(payload, config, prepared=d,
                             screening_score=score, training_cache=cache)
    paired = []
    for b, (train, validation) in enumerate(d['plans'], 1):
        receipts = {name: arm['tables']['training_receipts'][b-1] for name, arm in arms.items()}
        sizes = {name: len(row['selected_marker_ids']) for name, row in receipts.items()}
        hashes = [row.get('screening_ablation', {}).get('common_training_scan_sha256') for row in receipts.values()]
        if len(set(sizes.values())) != 1 or len(set(hashes)) != 1:
            raise RuntimeError('Paired ablation lost its common candidate budget or training scan')
        paired.append({'split_id': b, 'training_sample_ids': [d['ids'][i] for i in train],
            'validation_sample_ids': [d['ids'][i] for i in validation],
            'requested_top_k': d['config']['top_k'], 'selected_counts': sizes,
            'common_training_scan_sha256': hashes[0],
            'selected_marker_ids': {name: row['selected_marker_ids'] for name, row in receipts.items()},
            'training_status': receipts['eb_posterior_mean']['status']})
    return _clean({'schema': 'oryvia.honest_selection_ablation.v1', 'method_id': METHOD_ID,
        'status': 'complete' if all(v['status'] == 'complete' for v in arms.values()) else 'partial',
        'arms': arms, 'paired_splits': paired, 'config': d['config'],
        'receipt': {'training_fit_count': len(cache), 'training_fits_shared': True,
            'eligibility_shared': True, 'validation_fit': 'identical validation_effect raw-dose marginal OLS/t',
            'candidate_budget': 'same prespecified top_k, or same shared eligible count if smaller',
            'validation_budget': 'same selected-family count, same raw covariates, Bonferroni and aggregation',
            'validation_outcomes_used_for_selection': False,
            'input_sha256': _digest(payload),
            'implementation_fingerprint': implementation_fingerprint(['honest_association.py'])},
        'scope': {'purpose': 'Research validation API only; product analyze and UI defaults are unchanged.',
            'primary_contrast': 'absolute training EB posterior mean versus absolute unshrunk effect per training genotype SD',
            'precision_control': 'absolute training beta/se is a separate no-EB precision-prioritizing comparator',
            'computation': 'The shared upstream pipeline still learns EB for the EB arm. This isolates the ranking ingredient, not EB runtime cost or removal of upstream fitting dependencies.',
            'interpretation': 'No arm is chosen using confirmation outcomes; fewer discoveries alone are not an advantage. No universal power or sure-screening guarantee is asserted.'}})


def _native_entry():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True); parser.add_argument('--outdir', required=True)
    from numeric_json import loads as load_scientific_json
    args = parser.parse_args(); doc = load_scientific_json(Path(args.input).read_text(encoding='utf8'))
    request = doc.get('request', doc)
    result = analyze(request.get('payload', request), request.get('config') if 'payload' in request else None, args.outdir)
    print(json.dumps({'status': result['status'], 'summary': result['summary']}, ensure_ascii=False))
