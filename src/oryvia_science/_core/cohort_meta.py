"""Independent-cohort additive association synthesis with REML and mKH inference.

This module combines unshrunk sampling estimates, not posterior summaries or
multiple fits of the same cohort. Leave-one-cohort scores are conditional
plug-in diagnostics; they are not normal-reference tests or causal evidence.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import math
import re
from pathlib import Path
import numpy as np
from scipy import optimize, stats

METHOD_ID = 'cohort_meta'
SCHEMA = 'oryvia.cohort_meta.v1'
PAYLOAD_KEYS = {'trait', 'effect_unit', 'assembly', 'estimand', 'features', 'cohorts',
                'estimates', 'independence', 'provenance', 'config'}
CONFIG_KEYS = {'mode', 'confidence_level', 'missing_policy', 'leave_one_cohort'}
LIMITS = {'max_features': 128, 'max_cohorts': 16, 'max_sample_ids': 200000}
REFERENCES = [
 {'id': 'Roever2015', 'title': 'Röver C, Knapp G, Friede T (2015). Hartung–Knapp–Sidik–Jonkman approach and its modification for random-effects meta-analysis with few studies. BMC Medical Research Methodology 15:99.', 'url': 'https://doi.org/10.1186/s12874-015-0091-1', 'supports': 'Normal-normal random-effects model, REML heterogeneity estimation and modified Knapp–Hartung inference with q*=max(1,q).'},
 {'id': 'Friede2017', 'title': 'Friede T et al. (2017). Meta-analysis of two studies in the presence of heterogeneity with applications in rare diseases. Biometrical Journal 59:658–671.', 'url': 'https://doi.org/10.1002/bimj.201500236', 'supports': 'Interpretation and uncertainty when few independent studies estimate heterogeneous effects.'},
 {'id': 'Metafor', 'title': 'metafor: Meta-analysis via linear (mixed-effects) models, rma.uni.', 'url': 'https://wviechtb.github.io/metafor/reference/rma.uni.html', 'supports': 'Independent reference implementation: method=REML and test=adhoc; no R dependency is used by this module.'},
 {'id': 'GneitingRaftery2007', 'title': 'Gneiting T, Raftery AE (2007). Strictly proper scoring rules, prediction, and estimation. JASA 102:359–378.', 'url': 'https://doi.org/10.1198/016214506000001437', 'supports': 'Logarithmic scoring of a declared predictive density. Our leave-one-cohort normal plug-in density is an operational diagnostic, not a calibrated posterior predictive distribution.'},
]
FORMULAS = [{'id': 'meta.model',
  'latex': 'b_i\\sim N(\\mu,s_i^2+\\tau^2),\\quad w_i=(s_i^2+\\tau^2)^{-1},\\quad \\widehat\\mu=\\sum_i w_i '
           'b_i/\\sum_i w_i',
  'meaning': 'Independent, approximately normal unshrunk estimates of the same additive estimand. The mean '
             'describes the declared cohort distribution.',
  'symbols': {'i': 'independent cohort index for one harmonized feature',
              'b_i,s_i': 'unshrunk additive sampling estimate and positive standard error',
              'mu': 'mean effect in the declared cohort distribution',
              'tau^2': 'nonnegative between-cohort variance',
              'w_i': 'inverse total variance; normalized relative weights are w_i/sum(w)'},
  'units': 'b, mu, s and tau use the common effect unit; w uses its inverse square.',
  'assumptions': ['Same estimand, allele orientation, assembly and effect scale across independent cohorts.',
                  'Repeated fits of one cohort and posterior-shrunk summaries are not independent unshrunk '
                  'inputs.'],
  'reference_urls': ['https://doi.org/10.1186/s12874-015-0091-1', 'https://doi.org/10.1002/bimj.201500236']},
 {'id': 'meta.reml',
  'latex': '\\ell_R(\\tau^2)=\\tfrac12[\\sum_i\\log(s_i^2+\\tau^2)+\\log\\sum_i '
           'w_i+\\sum_iw_i(b_i-\\widehat\\mu)^2],\\quad\\tau^2\\ge0',
  'meaning': 'Minimize the restricted negative log likelihood up to constants. Between-cohort variance is '
             'learned from the supplied estimates, not selected by significance.',
  'symbols': {'ell_R': 'restricted negative log likelihood, up to constants fixed within the effect-unit '
                       'convention',
              'tau^2': 'between-cohort variance optimized on the nonnegative half-line',
              'w_i,mu_hat': 'inverse total variance and its fitted weighted mean, both recomputed for each '
                            'tau^2'},
  'units': 'Log likelihood is numerical/dimensionless relative to the declared effect-unit convention; tau^2 '
           'has squared effect units.',
  'assumptions': ['Independent normal-normal working model and supplied within-cohort sampling variances.',
                  'Boundary tau^2=0 remains eligible; minimizing this function does not establish no '
                  'biological heterogeneity.'],
  'reference_urls': ['https://doi.org/10.1186/s12874-015-0091-1',
                     'https://wviechtb.github.io/metafor/reference/rma.uni.html']},
 {'id': 'meta.mkh',
  'latex': 'q^*=\\max\\{1,\\sum_iw_i(b_i-\\widehat\\mu)^2/(k-1)\\},\\quad V_\\mu=q^*/\\sum_iw_i,\\quad '
           'CI=\\widehat\\mu\\pm t_{k-1,1-\\alpha/2}\\sqrt{V_\\mu}',
  'meaning': 'Modified Knapp–Hartung mean-effect inference. Sampling variances are treated as supplied; '
             'small-k intervals may be wide. The reference is approximate.',
  'symbols': {'k': 'number of available independent cohorts for this feature, k>=2',
              'q*': 'modified residual dispersion, bounded below by one',
              'V_mu': 'estimated variance of the pooled mean',
              'alpha': 'prespecified two-sided noncoverage probability',
              't_{k-1,1-alpha/2}': 'Student quantile with k-1 degrees of freedom'},
  'units': 'Interval endpoints have effect units; V_mu squared effect units; q* dimensionless.',
  'assumptions': ['Modified Knapp-Hartung approximation with supplied sampling SEs and fitted REML '
                  'heterogeneity.',
                  'Pointwise feature interval; no multiplicity or selective inference guarantee.'],
  'reference_urls': ['https://doi.org/10.1186/s12874-015-0091-1', 'https://doi.org/10.1002/bimj.201500236']},
 {'id': 'meta.heldout',
  'latex': 'v_{i,-i}=s_i^2+\\widehat\\tau^2_{-i}+V_{\\mu,-i},\\quad '
           'z_{i,-i}=(b_i-\\widehat\\mu_{-i})/\\sqrt{v_{i,-i}}',
  'meaning': 'Refit without cohort i, then standardize its discrepancy using the declared normal-normal '
             'model and the training mKH variance. At least three cohorts are required. z is a conditional '
             'plug-in discrepancy, not a standard-normal test.',
  'symbols': {'-i': 'fit using all admitted cohorts except cohort i',
              'v_{i,-i}': 'sum of held-out sampling variance, training heterogeneity and training '
                          'pooled-mean variance',
              'z_{i,-i}': 'held-out discrepancy divided by that predictive standard deviation',
              'mu_hat_{-i},V_mu,-i': 'training-only pooled mean and modified Knapp-Hartung mean variance'},
  'units': 'v has squared effect units; z is dimensionless.',
  'assumptions': ['At least three cohorts so the held-out training fit retains two.',
                  'Plug-in normal-normal diagnostic, without accounting for every variance-component '
                  'uncertainty.'],
  'reference_urls': ['https://doi.org/10.1186/s12874-015-0091-1',
                     'https://doi.org/10.1198/016214506000001437']},
 {'id': 'meta.logscore',
  'latex': 'L_{i,-i}=-\\tfrac12[\\log(2\\pi v_{i,-i})+z_{i,-i}^2]',
  'meaning': 'Log density assigned to the held-out estimate. Scores share an interpretable scale only for '
             'the same effect unit. No P value, calibrated coverage claim or automatic exclusion follows '
             'from this diagnostic.',
  'symbols': {'L_{i,-i}': 'normal plug-in log density assigned to b_i by the fit excluding i',
              'v_{i,-i},z_{i,-i}': 'variance and standardized discrepancy defined in meta.heldout',
              'pi': 'circle constant, not a mixture weight'},
  'units': 'Log density is relative to the declared effect-unit measure; rescaling every effect by c adds '
           '-log|c|.',
  'assumptions': ['Score comparisons must use the same effect unit and held-out targets.',
                  'A high score does not supply a model-check P value or justify discarding a cohort.'],
  'reference_urls': ['https://doi.org/10.1198/016214506000001437']}]


def _text(value, name, maximum=240):
    if not isinstance(value, str) or not value.strip() or value != value.strip() or len(value) > maximum:
        raise ValueError(name + ' requires nonempty trimmed text')
    return value


def _number(value, name, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or abs(value) > 1e100 or (positive and value <= 0):
        raise ValueError(name + ' requires a finite ' + ('positive ' if positive else '') + 'number with magnitude at most 10^100')
    return float(value)


def _settings(config):
    if config is None: config = {}
    if not isinstance(config, dict) or set(config) - CONFIG_KEYS: raise ValueError('Unknown cohort meta-analysis settings')
    cfg = {'mode': 'default', 'confidence_level': .95, 'missing_policy': 'error', 'leave_one_cohort': True}
    cfg.update(copy.deepcopy(config))
    if cfg['mode'] not in ('default', 'data_driven'): raise ValueError('cohort_meta supports default/data_driven aliases for REML; manual heterogeneity is not implemented. Edit confidence_level, missing_policy and leave_one_cohort directly.')
    cfg['confidence_level'] = _number(cfg['confidence_level'], 'confidence_level')
    if not .5 < cfg['confidence_level'] < 1: raise ValueError('confidence_level must be between 0.5 and 1')
    if cfg['missing_policy'] not in ('error', 'available_cohorts'): raise ValueError('Choose error or available_cohorts explicitly')
    if type(cfg['leave_one_cohort']) is not bool: raise ValueError('leave_one_cohort must be Boolean')
    return cfg


def _validate(payload, config=None):
    if not isinstance(payload, dict) or set(payload) - PAYLOAD_KEYS: raise ValueError('Unknown cohort meta-analysis payload fields')
    if config is not None and 'config' in payload: raise ValueError('Supply config inside payload or separately, not both')
    cfg = _settings(payload.get('config') if config is None else config)
    try: json.dumps(payload, allow_nan=False)
    except (ValueError, TypeError, OverflowError): raise ValueError('Inputs must be finite JSON values') from None
    for key in ('trait', 'effect_unit', 'assembly', 'estimand'): _text(payload.get(key), key, 1000)
    if 'provenance' in payload and not isinstance(payload['provenance'], dict): raise ValueError('provenance must be an object')
    independent = payload.get('independence')
    if not isinstance(independent, dict) or set(independent) != {'confirmed', 'basis', 'comparable_estimand_confirmed', 'unselected_panel_confirmed'}:
        raise ValueError('Declare independence confirmed/basis, comparable_estimand_confirmed and unselected_panel_confirmed')
    for key in ('confirmed', 'comparable_estimand_confirmed', 'unselected_panel_confirmed'):
        if independent[key] is not True: raise ValueError('Explicitly confirm ' + key + '; multiple models of the same cohort are not independent replication')
    _text(independent['basis'], 'independence.basis', 4000)
    cohorts = payload.get('cohorts'); features = payload.get('features'); estimates = payload.get('estimates')
    if not isinstance(cohorts, list) or not 2 <= len(cohorts) <= LIMITS['max_cohorts']: raise ValueError('Use 2–16 declared independent cohorts')
    if not isinstance(features, list) or not 1 <= len(features) <= LIMITS['max_features']: raise ValueError('Declare 1–128 features before examining significance')
    if not isinstance(estimates, list) or len(estimates) > len(cohorts) * len(features): raise ValueError('Estimates must be a bounded cohort-by-feature table')
    cmap = {}; declared_samples = {}; total_samples = 0; checks = []
    required = {'cohort_id', 'source', 'trait', 'effect_unit', 'assembly', 'estimand', 'model', 'effect_type', 'allele_reference', 'adjustment'}
    for cohort in cohorts:
        if not isinstance(cohort, dict) or set(cohort) - (required | {'sample_ids', 'sample_id_namespace'} ) or not required <= set(cohort): raise ValueError('Each cohort requires complete effect, source and model metadata')
        cid = _text(cohort['cohort_id'], 'cohort_id')
        if cid in cmap: raise ValueError('cohort_id must be unique')
        for key in ('source', 'adjustment'): _text(cohort[key], key, 4000)
        for key in ('trait', 'effect_unit', 'assembly', 'estimand'):
            if cohort[key] != payload[key]: raise ValueError('Cohort ' + key + ' must match the declared estimand; no automatic conversion is performed')
        if cohort['model'] not in ('GLM', 'MLM', 'external_single_variant'): raise ValueError('Use a single-variant additive GLM/MLM or declared external single-variant model, not a selected multi-model fit')
        if cohort['effect_type'] != 'unshrunk_additive': raise ValueError('Raw unshrunk additive beta and sampling SE are required; posterior means/SDs are not sampling estimates')
        if cohort['allele_reference'] != 'forward_reference': raise ValueError('Declare alleles on the forward reference strand; no complement or lift-over is inferred')
        if ('sample_ids' in cohort) != ('sample_id_namespace' in cohort): raise ValueError('sample_ids and their shared namespace must be supplied together')
        if 'sample_ids' in cohort:
            ids = cohort['sample_ids']; namespace = _text(cohort['sample_id_namespace'], 'sample_id_namespace')
            if not isinstance(ids, list) or not ids: raise ValueError('sample_ids must be a nonempty list')
            total_samples += len(ids)
            if total_samples > LIMITS['max_sample_ids']: raise ValueError('Sample identity check exceeds 200000 declared identifiers')
            ids = [_text(v, 'sample_id') for v in ids]
            if len(set(ids)) != len(ids): raise ValueError('Duplicate within-cohort sample IDs')
            for other, (ns, otherids) in declared_samples.items():
                if namespace == ns and set(ids) & otherids: raise ValueError('Known sample overlap between ' + cid + ' and ' + other + '; independent-cohort analysis is not applicable')
            declared_samples[cid] = (namespace, set(ids))
        cmap[cid] = cohort
    for i, left in enumerate(cohorts):
        for right in cohorts[i+1:]:
            a, b = left['cohort_id'], right['cohort_id']; same_namespace = a in declared_samples and b in declared_samples and declared_samples[a][0] == declared_samples[b][0]
            checks.append({'cohort_a': a, 'cohort_b': b, 'sample_overlap_check': 'no_shared_declared_ids' if same_namespace else 'not_verifiable_from_supplied_ids', 'independence_basis': independent['basis'], 'biological_independence_proven': False})
    fmap = {}
    def allele(value):
        if not isinstance(value, str) or not re.fullmatch('[ACGT]{1,1000}', value): raise ValueError('Alleles must be uppercase forward-reference DNA strings')
        return value
    fkeys = {'feature_id', 'chromosome', 'position', 'effect_allele', 'other_allele'}
    for feature in features:
        if not isinstance(feature, dict) or set(feature) != fkeys: raise ValueError('Each feature requires ID, chromosome, position and the target effect/other alleles')
        fid = _text(feature['feature_id'], 'feature_id'); _text(feature['chromosome'], 'chromosome')
        if fid in fmap: raise ValueError('feature_id must be unique')
        pos = feature['position']
        if isinstance(pos, bool) or not isinstance(pos, int) or not 1 <= pos <= 10**12: raise ValueError('position must be a positive integer reference coordinate')
        if allele(feature['effect_allele']) == allele(feature['other_allele']): raise ValueError('Effect and other alleles must differ')
        fmap[fid] = feature
    rows = {}; harmonization = []
    for row in estimates:
        if not isinstance(row, dict) or set(row) != (fkeys | {'cohort_id', 'beta', 'se'}): raise ValueError('Each estimate requires exact feature coordinates, alleles, cohort_id, beta and se')
        fid, cid = row['feature_id'], row['cohort_id']
        if not isinstance(fid, str) or not isinstance(cid, str) or fid not in fmap or cid not in cmap: raise ValueError('Unknown feature or cohort in estimates')
        if (fid, cid) in rows: raise ValueError('Duplicate cohort-feature estimate; multiple model outputs cannot be treated as replication')
        feature = fmap[fid]
        if type(row['position']) is not int or row['position'] != feature['position'] or row['chromosome'] != feature['chromosome']: raise ValueError('Feature coordinates disagree; no implicit coordinate conversion')
        pair = (allele(row['effect_allele']), allele(row['other_allele'])); target = (feature['effect_allele'], feature['other_allele'])
        if pair == target: sign = 1
        elif pair == target[::-1]: sign = -1
        else: raise ValueError('Alleles do not match the declared feature on the reference strand')
        beta, se = _number(row['beta'], 'beta'), _number(row['se'], 'se', True)
        rows[fid, cid] = {'cohort_id': cid, 'beta': sign * beta, 'se': se}
        harmonization.append({'feature_id': fid, 'cohort_id': cid, 'status': 'unchanged' if sign == 1 else 'effect_alleles_swapped', 'input_beta': beta, 'aligned_beta': sign * beta, 'se': se, 'target_effect_allele': target[0], 'target_other_allele': target[1]})
    missing = [{'feature_id': fid, 'cohort_id': cid, 'reason': 'estimate_not_supplied'} for fid in fmap for cid in cmap if (fid, cid) not in rows]
    if missing and cfg['missing_policy'] == 'error': raise ValueError('Missing cohort-feature estimates; supply the complete panel or explicitly choose available_cohorts')
    return cfg, cmap, fmap, rows, harmonization, missing, checks


def validate_input(payload, config=None):
    cfg, cohorts, features, rows, _, missing, checks = _validate(payload, config)
    return {'status': 'READY', 'method_id': METHOD_ID, 'cohort_n': len(cohorts), 'feature_n': len(features), 'estimate_n': len(rows), 'missing_estimate_n': len(missing), 'config': cfg, 'independence_checks': checks}


def _fit(beta, se, confidence=.95):
    """Scale/center before REML; search boundary and all resolved local minima.

    The finite numerical search bound is not a prior or a fitted-variance cap:
    above max(s²)+8*k*range(b)²/(k-1), the REML derivative is positive:
    for t>=max(s²), tr(P)>=(k-1)/(4t), whereas the squared residual term
    is <=k*range(b)²/t². Eight is a numerical bound, not a biological
    parameter. The 129-point search resolves sampled local minima and the
    zero boundary; it does not certify a global optimum for every input.
    """
    b = np.asarray(beta, dtype=float); s = np.asarray(se, dtype=float); k = len(b)
    if k < 2 or b.shape != s.shape or not np.isfinite(b).all() or not np.isfinite(s).all() or np.any(s <= 0): raise ValueError('Fit requires at least two finite effects and positive sampling standard errors')
    offset = float(b[0]); centered = b - offset; scale = max(float(np.ptp(b)), float(s.max()))
    y = centered / scale; v = (s / scale)**2
    if not np.isfinite(y).all() or v.min() < 1e-24: raise ValueError('Effect/SE dynamic range exceeds reliable double-precision fitting; rescale or inspect the source estimates')
    def objective(t):
        w = 1 / (v + t); mu = float(np.dot(w, y) / w.sum()); residual = y - mu
        return .5 * (float(np.log(v + t).sum()) + math.log(float(w.sum())) + float(np.dot(w, residual * residual)))
    def score(t):
        w = 1 / (v + t); mu = float(np.dot(w, y) / w.sum())
        return .5 * (float(w.sum())-float(w@w)/float(w.sum())-float(np.dot(w*(y-mu),w*(y-mu))))
    evaluations = 0
    if np.all(v == v[0]):
        t = max(0., float(np.var(y, ddof=1)) - float(v[0])); search = 'equal_variance_REML_closed_form'
    else:
        upper = float(v.max()) + 8 * k * float(np.ptp(y))**2 / (k - 1)
        vmin = float(v.min()); xmax = math.log1p(upper / vmin)
        def fn(x): return objective(vmin * math.expm1(float(x)))
        grid = np.linspace(0., xmax, 129); values = np.asarray([fn(x) for x in grid]); evaluations = len(grid)
        candidates = [(float(values[0]), 0.)]
        # A very small positive variance can have its optimum before the first
        # interior grid point. Locate score crossings as well as value minima.
        scores = [score(vmin * math.expm1(float(x))) for x in grid]
        for j in range(len(grid)-1):
            if scores[j] < 0 < scores[j+1]:
                root = optimize.brentq(lambda x:score(vmin*math.expm1(float(x))),float(grid[j]),float(grid[j+1]),xtol=1e-13)
                variance = vmin * math.expm1(root)
                candidates.append((objective(variance),variance))
        for j in range(1, len(grid)-1):
            if values[j] <= values[j-1] and values[j] <= values[j+1]:
                fit = optimize.minimize_scalar(fn, bounds=(grid[j-1], grid[j+1]), method='bounded', options={'xatol': 1e-11, 'maxiter': 200})
                evaluations += fit.nfev
                if not fit.success or not math.isfinite(fit.fun): raise RuntimeError('REML numerical minimization did not converge')
                left, right = float(grid[j-1]), float(grid[j+1])
                def root_score(x): return score(vmin * math.expm1(float(x)))
                # A score-root refinement avoids objective-rounding plateaus and
                # preserves unit equivariance more accurately than value-only fit.
                optimum = optimize.brentq(root_score,left,right,xtol=1e-13) if root_score(left)<0<root_score(right) else float(fit.x)
                variance = vmin * math.expm1(optimum)
                candidates.append((objective(variance), variance))
        if not np.isfinite(values).all() or values[-1] <= min(x[0] for x in candidates): raise RuntimeError('REML search boundary unresolved')
        _, t = min(candidates, key=lambda x: (x[0], x[1])); search = 'bounded_log_variance_grid_and_local_REML'
    w = 1 / (v + t); sw = float(w.sum()); mu = float(np.dot(w, y) / sw); residual = y - mu
    relative_score = 2*score(t)/sw
    kkt_satisfied = relative_score >= -1e-7 if t == 0 else abs(relative_score) <= 1e-7
    if not kkt_satisfied: raise RuntimeError('REML score stationarity is unresolved; no inferential P value is reported')
    q = float(np.dot(w, residual * residual) / (k - 1)); qstar = max(1., q)
    variance_scaled = qstar / sw; semu = math.sqrt(variance_scaled) * scale
    mean = offset + mu * scale; tau2 = t * scale * scale; variance = variance_scaled * scale * scale
    if variance <= 0 or semu <= 0: raise RuntimeError('Sampling variance underflows double precision; change the declared physical unit')
    critical = float(stats.t.isf((1-confidence) / 2, k - 1)); statistic = mean / semu
    result = {'cohort_n': k, 'beta': mean, 'se': semu, 'variance_mean': variance, 'tau_squared': tau2, 'q': q, 'q_modified': qstar, 'df': k-1,
              'ci_low': mean-critical*semu, 'ci_high': mean+critical*semu, 'p_value': float(2 * stats.t.sf(abs(statistic), k-1)),
              'relative_weights': (w/sw).tolist(), 'variance_boundary': t == 0., 'optimizer': search, 'objective_evaluations': evaluations,
              'reml_objective_scaled': objective(t), 'reml_score_scaled': score(t), 'reml_score_relative': relative_score, 'reml_kkt_satisfied': kkt_satisfied,
              'reml_numerical_score_tolerance': 1e-7, 'global_optimum_certified': False,
              'inference_reference': 'modified_Knapp_Hartung_t_approximation'}
    if not all(math.isfinite(x) for x in result.values() if isinstance(x, (int, float))): raise RuntimeError('Nonfinite meta-analysis inference')
    return result


def analyze(payload, config=None, outdir=None):
    cfg, cohorts, features, source, harmonization, missing, checks = _validate(payload, config)
    rows = []; weights = []; deleted = []; failures = []
    for fid, feature in features.items():
        used = [source[fid, cid] for cid in cohorts if (fid, cid) in source]
        identity = {**feature, 'trait': payload['trait'], 'effect_unit': payload['effect_unit'], 'assembly': payload['assembly'], 'planned_cohort_n': len(cohorts)}
        if len(used) < 2:
            rows.append({**identity, 'status': 'not_estimable', 'reason': 'fewer_than_two_supplied_cohorts', 'cohort_n': len(used), 'p_value': None, 'p_holm': None}); continue
        b = np.asarray([r['beta'] for r in used]); s = np.asarray([r['se'] for r in used])
        try: fit = _fit(b, s, cfg['confidence_level'])
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            rows.append({**identity, 'status': 'fit_unresolved', 'reason': str(exc), 'cohort_n': len(used), 'p_value': None, 'p_holm': None}); failures.append({'feature_id': fid, 'stage': 'full_fit', 'reason': str(exc)}); continue
        weights.extend({'feature_id': fid, 'cohort_id': r['cohort_id'], 'beta': r['beta'], 'se': r['se'], 'relative_weight': w} for r, w in zip(used, fit.pop('relative_weights')))
        rows.append({**identity, 'status': 'complete', **fit, 'confidence_level': cfg['confidence_level'], 'p_holm': None})
        if not cfg['leave_one_cohort']: continue
        for i, r in enumerate(used):
            keep = np.arange(len(used)) != i
            base = {'feature_id': fid, 'heldout_cohort': r['cohort_id'], 'heldout_beta': r['beta'], 'heldout_se': r['se'], 'training_cohort_n': len(used)-1,
                    'predictive_z': None, 'predictive_variance': None, 'log_score': None, 'p_value': None,
                    'diagnostic_reference': 'conditional_normal_plugin_not_standard_normal_test'}
            if len(used) == 2:
                deleted.append({**base, 'status': 'single_cohort_remaining', 'training_beta': float(b[keep][0]), 'remaining_sampling_se': float(s[keep][0]), 'training_tau_squared': None, 'training_variance_mean': None, 'reason': 'One remaining cohort cannot estimate between-cohort variance or leave-one-cohort inference'}); continue
            try:
                train = _fit(b[keep], s[keep], cfg['confidence_level'])
                variance = r['se']**2 + train['tau_squared'] + train['variance_mean']
                z = (r['beta']-train['beta']) / math.sqrt(variance)
                score = -.5 * (math.log(2*math.pi) + math.log(variance) + z*z)
                if not all(math.isfinite(v) for v in (variance, z, score)) or variance <= 0: raise RuntimeError('Held-out plug-in score is not finite')
                deleted.append({**base, 'status': 'complete', 'training_beta': train['beta'], 'training_se': train['se'], 'training_tau_squared': train['tau_squared'], 'training_variance_mean': train['variance_mean'],
                                'training_df': train['df'], 'training_ci_low': train['ci_low'], 'training_ci_high': train['ci_high'], 'predictive_variance': variance, 'predictive_z': z, 'log_score': score})
            except (ValueError, RuntimeError, FloatingPointError) as exc:
                deleted.append({**base, 'status': 'fit_unresolved', 'reason': str(exc)}); failures.append({'feature_id': fid, 'heldout_cohort': r['cohort_id'], 'stage': 'leave_one_cohort', 'reason': str(exc)})
    # Failed/unavailable prespecified hypotheses retain P=1 placeholders in the
    # adjustment family; no conditional-success or selected-hit family shrinkage.
    order = sorted(range(len(rows)), key=lambda i: rows[i]['p_value'] if rows[i]['p_value'] is not None else 1.)
    previous = 0.
    for rank, i in enumerate(order):
        value = rows[i]['p_value']; adjusted = min(1., (len(rows)-rank)*(1. if value is None else value)); previous = max(previous, adjusted)
        if value is not None: rows[i]['p_holm'] = previous
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    result = {'schema': SCHEMA, 'method_id': METHOD_ID, 'status': 'complete' if all(r['status']=='complete' for r in rows) and not failures else 'partial',
      'scope': 'Mean additive association across declared independent comparable cohorts; no universal-effect, replication-in-every-cohort or causal claim.',
      'rows': rows, 'tables': {'cohort_meta': rows, 'cohort_weights': weights, 'leave_one_cohort': deleted, 'cohort_harmonization': harmonization, 'cohort_missing': missing, 'cohort_independence': checks, 'cohort_failures': failures},
      'summary': {'planned_feature_n': len(features), 'complete_feature_n': sum(r['status']=='complete' for r in rows), 'planned_cohort_n': len(cohorts), 'contrast_family_size': len(features),
                  'multiplicity': 'Holm across all prespecified features; failed/unavailable fits occupy P=1 placeholders and have no reported inferential P',
                  'leave_one_cohort': 'At least 3 available cohorts: full refit then conditional normal plug-in discrepancy and log score. With 2 cohorts: single-cohort deletion summary only.',
                  'prediction_score_unit': payload['effect_unit'], 'score_interpretation': 'Higher log score means more held-out density in the same unit; scores are not calibrated tests and are not pooled independent observations.'},
      'config': cfg, 'parameter_strategy': {'requested_mode': cfg['mode'], 'resolved': 'REML_data_driven', 'heterogeneity': 'REML', 'data_driven_parameters': ['tau_squared'], 'editable_parameters': sorted(CONFIG_KEYS-{'mode'}),
        'equivalent_estimation_modes': ['default', 'data_driven'], 'selection': 'No significance-based model switch, weight tuning or outlier deletion'},
      'provenance': {'input_sha256': digest, 'input_unchanged': True, 'independence': copy.deepcopy(payload['independence']), 'cohorts': copy.deepcopy(payload['cohorts']), 'source': copy.deepcopy(payload.get('provenance', {}))},
      'limits': LIMITS, 'formulas': FORMULAS, 'references': REFERENCES}
    if outdir is not None:
        from gxe_mixed import _write
        dest = Path(outdir); dest.mkdir(parents=True, exist_ok=True)
        for name, table in result['tables'].items(): _write(dest/(name+'.tsv'), table)
        (dest/'cohort_meta.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    return result


def example():
    common = {'trait': 'synthetic_trait', 'effect_unit': 'trait_units_per_allele', 'assembly': 'synthetic_build', 'estimand': 'Per effect-allele additive marginal association adjusted for the declared pre-exposure covariates'}
    features = [{'feature_id': 'variant_1', 'chromosome': '1', 'position': 100, 'effect_allele': 'A', 'other_allele': 'G'}, {'feature_id': 'variant_2', 'chromosome': '1', 'position': 200, 'effect_allele': 'C', 'other_allele': 'T'}]
    cohorts = [{**common, 'cohort_id': 'cohort_'+str(i+1), 'source': 'Independent synthetic cohort '+str(i+1), 'model': 'GLM', 'effect_type': 'unshrunk_additive', 'allele_reference': 'forward_reference', 'adjustment': 'The same synthetic covariate protocol', 'sample_ids': ['c'+str(i+1)+'_s'+str(j) for j in range(5)], 'sample_id_namespace': 'synthetic_global_ids'} for i in range(4)]
    effects = [[.12, .2, .15, .18], [.05, -.12, .08, -.02]]; ses = [.06, .09, .07, .08]
    estimates = [{**f, 'cohort_id': c['cohort_id'], 'beta': effects[j][i], 'se': ses[i]} for j, f in enumerate(features) for i, c in enumerate(cohorts)]
    return {**common, 'features': features, 'cohorts': cohorts, 'estimates': estimates,
            'independence': {'confirmed': True, 'basis': 'Synthetic disjoint independent cohorts; no shared individuals or related experimental units.', 'comparable_estimand_confirmed': True, 'unselected_panel_confirmed': True}, 'provenance': {'synthetic': True}}


def _native_entry():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--input', required=True); parser.add_argument('--outdir', '--out', required=True)
    from numeric_json import loads as load_scientific_json
    args = parser.parse_args(); document = load_scientific_json(Path(args.input).read_text(encoding='utf8')); request = document.get('request', document)
    result = analyze(request.get('payload', request), request.get('config') if 'payload' in request else None, args.outdir)
    print(json.dumps({'status': result['status'], 'features': result['summary']['complete_feature_n']}, ensure_ascii=False))
