"""Haplotype / phenotype workstation: transparent numerical analysis engine.

This general matrix workflow supports single-trait empirical Bayes and optional
native multivariate mashr common SIMPLE/EM or explicit per-effect V fits. Prior learning uses unique carrier patterns.
All posterior probabilities are conditional on the fitted empirical-Bayes prior.
"""
from __future__ import annotations

import math
import os
import time
import hashlib
import tempfile
from collections import defaultdict
from functools import lru_cache
import numpy as np
from scipy import linalg, optimize, special, stats
if __package__:
    from .posterior_numeric import (
        gaussian_mixture_log_tail, gaussian_mixture_tail_quantile, gaussian_scale_log_ratios,
        gaussian_scale_posterior_moments, mixture_log_weights, normal_standardized_difference, t_tail_matched_se,
    )
    from .workflow_capabilities import annotation_labels
    from .ordered_pool import ordered_results
else:
    from posterior_numeric import (
        gaussian_mixture_log_tail, gaussian_mixture_tail_quantile, gaussian_scale_log_ratios,
        gaussian_scale_posterior_moments, mixture_log_weights, normal_standardized_difference, t_tail_matched_se,
    )
    from workflow_capabilities import annotation_labels
    from ordered_pool import ordered_results

DENSE_COHORT_WORK_BYTES = 512 * 1024 ** 2
DENSE_COHORT_WORK_ARRAYS = 8


def dense_cohort_work_bytes():
    """Resolve an explicit process-level resource allowance, independent of inference."""
    value = os.environ.get('ORYVIA_DENSE_WORK_MIB')
    if value is None:
        return DENSE_COHORT_WORK_BYTES
    if not value.isascii() or not value.isdecimal() or len(value) > 9 or int(value) < 1:
        raise ValueError('ORYVIA_DENSE_WORK_MIB must be a positive integer in MiB.')
    return int(value) * 1024 ** 2


def dense_cohort_budget(n, additional_square_arrays=0):
    """Reserve eight float64 square work arrays before dense cohort operations.

    This is an execution budget, not a sample-size or statistical threshold.
    It covers the planned covariance/projection workspace, not total process RSS.
    """
    array_count = DENSE_COHORT_WORK_ARRAYS + int(additional_square_arrays)
    estimate = array_count * np.dtype('float64').itemsize * int(n) ** 2
    budget = dense_cohort_work_bytes()
    if estimate > budget:
        raise ValueError(f'Dense cohort workspace for {n:,} samples requires a planned '
                         f'{estimate / 1024 ** 2:,.1f} MiB, exceeding the '
                         f'{budget / 1024 ** 2:,.0f} MiB configured budget. '
                         'Use blockwise GLM with uploaded covariates, or explicitly set '
                         'ORYVIA_DENSE_WORK_MIB for an adequately provisioned process. '
                         'no samples or markers were automatically removed.')
    return {'samples': int(n), 'square_work_arrays': array_count,
            'planned_bytes': estimate, 'budget_bytes': budget}


REFERENCES = [
    {"method": "Null-fixed variance-ratio mixed-model scan", "citation": "Kang et al. 2010. Variance component model to account for sample structure in genome-wide association studies.", "url": "https://doi.org/10.1038/ng.548"},
    {"method": "Normal-mixture adaptive shrinkage", "citation": "Stephens 2017. False discovery rates: a new deal.", "url": "https://doi.org/10.1093/biostatistics/kxw041"},
    {"method": "Multiple-testing reference", "citation": "Benjamini and Hochberg 1995. Controlling the false discovery rate.", "url": "https://doi.org/10.1111/j.2517-6161.1995.tb02031.x"},
    {"method": "Planned per-trait family under arbitrary dependence", "citation": "Benjamini and Yekutieli 2001. The control of the false discovery rate in multiple testing under dependency.", "url": "https://doi.org/10.1214/aos/1013699998"},
    {"method": "SVD descriptive response structure", "citation": "Eckart and Young 1936. The approximation of one matrix by another of lower rank.", "url": "https://doi.org/10.1007/BF02288367"},
    {"method": "Rank-one matrix inverse update underlying fixed-covariance case deletion", "citation": "Sherman and Morrison 1950. Adjustment of an Inverse Matrix Corresponding to a Change in One Element of a Given Matrix.", "url": "https://doi.org/10.1214/aoms/1177729893"},
]


def _plain(x):
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return _plain(x.tolist())
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    return x


def _matrix(value, name, n=None):
    a = np.asarray(value, dtype=float)
    if a.ndim != 2 or (n is not None and len(a) != n):
        raise ValueError(f"{name} must be a two-dimensional matrix with the expected sample count.")
    if np.isinf(a).any():
        raise ValueError(f"{name} contains infinity. Use a blank cell for a missing observation.")
    return a


def _bh(p):
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    good = np.flatnonzero(np.isfinite(p))
    order = good[np.argsort(p[good], kind="stable")]
    if len(order):
        v = p[order] * len(order) / np.arange(1, len(order) + 1)
        out[order] = np.minimum(1, np.minimum.accumulate(v[::-1])[::-1])
    return out


def _log_probability_fields(log_probability, field, score_field):
    """Export a positive tail without implying that float underflow is exact zero."""
    if not math.isfinite(log_probability) or log_probability > 0:
        raise ArithmeticError('A finite nonpositive log probability is required')
    value = math.exp(log_probability)
    log10 = log_probability / math.log(10.)
    exponent = math.floor(log10)
    mantissa = format(10. ** (log10-exponent), '.16g')
    if float(mantissa) >= 10.:
        mantissa, exponent = '1', exponent+1
    return {field: value, 'log_'+field: log_probability, score_field: -log10,
            field+'_status': 'below_binary64_range' if value == 0. else 'finite',
            field+'_scientific': f'{mantissa}e{exponent:+d}'}


def _student_reference_probability(beta, se, df):
    """Two-sided fixed-df Student reference, with finite log-tail recovery."""
    from joint_hyperprior import _student_log_small_tail
    if not math.isfinite(beta) or not math.isfinite(se) or se <= 0 or not math.isfinite(df) or df <= 0:
        raise ValueError('Student reference needs finite effect, positive SE and degrees of freedom')
    log_p = min(0., math.log(2.)+float(_student_log_small_tail(beta, se, df)))
    result = _log_probability_fields(log_p, 'p_value', 'minus_log10_p')
    # Keep the historical representable numeric tail; the log path also retains
    # tails for which SciPy's probability-valued survival function returns zero.
    with np.errstate(over='ignore'):
        ratio = float(np.float64(abs(beta)) / se)
    legacy = float(2*stats.t.sf(ratio, df))
    if legacy > 0.:
        result['p_value'] = legacy
        result['p_value_status'] = 'finite'
    return result


def _planned_pattern_multiplicity(rows, traits, patterns):
    """Add planned-family references without altering raw P or posterior values.

    Exact genotype-pattern aliases were collapsed before phenotype inspection.
    Every resulting pattern remains in each trait family even when QC or fitting
    makes its original test unavailable; only adjustment uses effective P=1.
    """
    from functional_evidence import adjust_log_pvalues
    pattern_ids = [p['pattern'] for p in patterns]
    grouped = defaultdict(dict)
    for row in rows:
        trait, pattern = row['trait'], row['pattern']
        if trait not in traits or pattern in grouped[trait]:
            raise ValueError('Planned pattern family has unexpected trait or duplicate pattern')
        grouped[trait][pattern] = row
    families = []
    for trait in traits:
        if set(grouped[trait]) != set(pattern_ids):
            raise ValueError('Planned pattern family does not match the full input pattern axis')
        family = [grouped[trait][pattern] for pattern in pattern_ids]
        available = [r['status'] == 'OK' and r.get('p_value') is not None for r in family]
        effective = []
        for row, ok in zip(family, available):
            if not ok:
                effective.append(0.)  # log(1), for adjustment only.
            elif row.get('log_p_value') is not None:
                effective.append(row['log_p_value'])
            elif 0 < row['p_value'] <= 1:
                effective.append(math.log(row['p_value']))
            else:
                raise ValueError('An underflowed raw P value requires its finite log probability')
        bh = adjust_log_pvalues(effective, 'BH')
        by = adjust_log_pvalues(effective, 'BY')
        successful = [j for j, ok in enumerate(available) if ok]
        legacy_logs = adjust_log_pvalues([effective[j] for j in successful], 'BH')
        for j, log_q in zip(successful, legacy_logs):
            row = family[j]
            old_q = row.get('q_value')
            row.update(_log_probability_fields(log_q, 'q_value', 'minus_log10_q'))
            if old_q is not None and old_q > 0.:
                row['q_value'] = old_q  # Preserve representable legacy values.
                row['q_value_status'] = 'finite'
        for row, ok, qbh, qby in zip(family, available, bh, by):
            if not ok:
                for field, score in [('p_value', 'minus_log10_p'), ('q_value', 'minus_log10_q')]:
                    row.update({'log_'+field: None, score: None,
                                field+'_status': 'raw_test_unavailable', field+'_scientific': None})
            for field, score, log_q in [('q_value_bh_planned', 'minus_log10_q_bh_planned', qbh),
                                         ('q_value_by', 'minus_log10_q_by', qby)]:
                if ok:
                    row.update(_log_probability_fields(log_q, field, score))
                else:
                    row.update({field: None, 'log_'+field: None, score: None,
                                field+'_status': 'raw_test_unavailable', field+'_scientific': None})
            row['multiplicity_status'] = ('planned_family_adjusted' if ok else
                'raw_test_unavailable_effective_one_for_adjustment_only')
            row['planned_pattern_family_size'] = len(family)
        families.append({'trait': trait, 'planned_pattern_count': len(family),
                         'available_raw_test_count': sum(available),
                         'unavailable_raw_test_count': len(family)-sum(available)})
    return {'family_axis': 'each_trait_all_input_unique_genotype_patterns_before_outcome_QC',
            'families': families,
            'unavailable_policy': 'effective_P_one_for_adjustment_only; raw_and_adjusted_fields_remain_null',
            'q_value': 'legacy_BH_over_estimable_patterns_only; reference_not_full_planned_family',
            'q_value_bh_planned': 'full_planned_family_BH; valid_marginal_P_and_independence_or_PRDS_required_including_failure_mechanism',
            'q_value_by': 'full_planned_family_BY; arbitrary_dependence_allowed_given_valid_marginal_P',
            'numeric_representation': 'finite_log_probabilities_drive_sorting_and_correction; numeric_zero_only_with_explicit_below_binary64_range_and_scientific_string; log_fields_are_natural_logarithms',
            'scope': 'separate_trait_families; not_cross_trait_or_model_search_control; not_posterior_probabilities'}


def _carrier_patterns(X,haps):
    """Exact genotype columns including missingness, in first appearance order."""
    bucket={};patterns=[]
    for hi in range(X.shape[1]):
        values=np.where(np.isfinite(X[:,hi]),X[:,hi],-999.).astype('<f8')
        values[values==0]=0.  # Numeric aliases include +0/-0; source hashes stay unchanged.
        key=values.tobytes()
        if key not in bucket:
            bucket[key]=len(patterns)
            patterns.append({'pattern':f'P{len(patterns)+1:05d}','representative_index':hi,'members':[]})
        patterns[bucket[key]]['members'].append(haps[hi])
    return patterns


def mash_effect_axes(dataset):
    """Read-only full axes for a supplied-V template; no outcome fitting."""
    import json
    X=_matrix(dataset['X'],'X');n,p=X.shape
    ids=list(dataset.get('sample_ids',dataset.get('ids',[])));haps=list(dataset['hap_names']);traits=list(dataset['trait_names'])
    if len(ids)!=n or len(set(ids))!=n or len(haps)!=p or len(set(haps))!=p or len(set(traits))!=len(traits) or not traits:
        raise ValueError('Effect axes require complete unique sample/haplotype/trait identifiers')
    if not np.isin(X[np.isfinite(X)],[0,1,2]).all():raise ValueError('Effect axes require the same 0/1/2 genotype design as the analysis')
    patterns=_carrier_patterns(X,haps)
    axes={'pattern_ids':[p['pattern'] for p in patterns],'trait_ids':traits,'patterns':patterns}
    source={key:dataset.get(key) for key in ('X','Y','C','covariates','K','kinship','sample_ids','ids','hap_names','trait_names','encoding') if key in dataset}
    digest=lambda value:hashlib.sha256(json.dumps(_plain(value),sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf8')).hexdigest()
    return {'schema':'oryvia.mash_effect_axes.v1',**axes,'axes_sha256':digest(axes),'source_data_sha256':digest(source),
            'scope':'All raw-design patterns and trait columns before outcomes/QC filtering; phenotype values do not select axes. Hashes bind the current input, not scientific truth.',
            'correlations_supplied':False,'default_correlation_invented':False}


def _design(C, n):
    if C is None or len(C) == 0:
        return np.ones((n, 1)), []
    c = _matrix(C, "C", n)
    if not np.isfinite(c).all():
        raise ValueError("Covariates contain missing values. Supply the missing values or explicitly exclude those samples.")
    # An explicit constant is handled by the intercept, never duplicate it.
    keep = np.any(c != c[0], axis=0)
    c = c[:, keep]
    if c.shape[1]:
        # Differences of nearby measurements retain small recorded increments
        # even on a very large baseline. Opposite-sign extrema may instead
        # require division before subtraction to keep the difference finite.
        with np.errstate(over='ignore'):
            shifted = c - c[0]
        extreme = ~np.isfinite(shifted).all(axis=0)
        if extreme.any():
            scaled = c[:, extreme] / np.max(np.abs(c[:, extreme]), axis=0)
            shifted[:, extreme] = scaled - scaled[0]
        c = shifted / np.max(np.abs(shifted), axis=0)
        c = c - c.mean(0)
        scales = np.sqrt(np.mean(c * c, axis=0))
        if np.any(scales == 0):
            raise ValueError("Covariate variation exceeds the available floating-point range. Rescale the covariate.")
        c = c / scales
    d = np.column_stack([np.ones(n), c])
    if np.linalg.matrix_rank(d) != d.shape[1]:
        raise ValueError("The covariate design is rank deficient. Remove duplicate or linearly dependent columns.")
    return d, np.flatnonzero(~keep).tolist()


def _kinship(K, n):
    if K is None or len(K) == 0:
        return None, {}
    dense_cohort_budget(n)
    a = _matrix(K, "K", n)
    if a.shape != (n, n) or not np.isfinite(a).all():
        raise ValueError("The kinship matrix must be a complete numeric n-by-n matrix.")
    scale = float(np.max(np.abs(a)))
    if scale == 0:
        raise ValueError("The mean kinship diagonal must be positive.")
    # K describes a covariance shape: units must not determine whether it is
    # symmetric/PSD. Normalize before subtraction, averaging and eigendecomposition
    # so neither tiny units nor overflow can hide an invalid covariance matrix.
    a = a / scale
    err = float(np.max(np.abs(a - a.T)))
    if err > 1e-7:
        raise ValueError("The kinship matrix is asymmetric. Check sample order and values.")
    original_diagonal_mean = float(np.mean(np.diag(a))) * scale
    a = (a + a.T) / 2
    e, u = linalg.eigh(a)
    spectral_scale = float(np.max(np.abs(e)))
    if e.min() < -1e-7 * spectral_scale:
        raise ValueError("The kinship matrix is not positive semidefinite. Check how it was constructed.")
    clipped = int(np.sum(e < 0))
    if clipped:
        a = (u * np.maximum(e, 0)) @ u.T
    diagonal_mean = float(np.trace(a) / n)
    if diagonal_mean <= 0:
        raise ValueError("The mean kinship diagonal must be positive.")
    return a / diagonal_mean, {"symmetry_max_error": err * scale, "symmetry_relative_error": err,
                               "input_max_abs": scale, "relative_symmetry_tolerance": 1e-7,
                               "relative_psd_tolerance": 1e-7, "tiny_negative_eigenvalues_clipped": clipped,
                               "original_mean_diagonal": original_diagonal_mean,
                               "normalization": "unit_mean_diagonal_after_relative_roundoff_projection"}


def _response_working_values(y, design_q):
    """Use a dimensionless response without changing its nuisance-adjusted target."""
    ones = np.ones(len(y))
    relative_roundoff = 8 * np.finfo(float).eps * max(design_q.shape)
    has_intercept = linalg.norm(ones - design_q @ (design_q.T @ ones)) <= relative_roundoff * linalg.norm(ones)
    # Subtract only a direction known to be in the nuisance space. This also
    # protects small variation around a large intercept from projection loss.
    center = float(y[0]) if has_intercept else 0.
    with np.errstate(over='ignore'):
        shifted = y - center
    if not np.isfinite(shifted).all():
        # Opposite-signed finite observations can have an unrepresentable
        # difference. Zero is also an admissible nuisance-space shift; use
        # it before scaling instead of contaminating the fit with inf/NaN.
        center = 0.
        shifted = y
    scale = float(np.max(np.abs(shifted)))
    if scale == 0:
        raise ValueError("constant_phenotype")
    return shifted / scale, scale, center


def _search_null_reml(objective):
    """Compare a recorded, endpoint-aware finite path and its local refinements.

    The linear path follows the population workflow's 21-point convention.
    Logarithmic h and 1-h points additionally resolve boundary neighborhoods.
    Finite bracketing is a numerical check, not a global-optimum certificate.
    """
    upper = 1 - 1e-6
    edge = np.geomspace(1e-6, .5, 21)
    grid = np.unique(np.r_[np.linspace(0., upper, 21), edge, 1 - edge])
    grid = grid[(grid >= 0.) & (grid <= upper)]
    values = np.array([objective(float(h)) for h in grid])
    candidates = [{"h2": float(h), "objective": float(v), "source": "grid"}
                  for h, v in zip(grid, values) if np.isfinite(v)]
    if not candidates:
        raise ValueError("No finite null REML objective on the declared variance path")
    finite = values[np.isfinite(values)]
    span = float(np.ptp(finite))
    flat = span <= 1e-9 * max(1., span)
    # Refine every grid valley and both boundary intervals. A narrow interior
    # optimum can exist even if its nearest endpoint is worse than a grid point.
    brackets = set() if flat else {(0, 1), (len(grid) - 2, len(grid) - 1)}
    if not flat:
        for j in range(1, len(grid) - 1):
            if values[j] <= values[j - 1] and values[j] <= values[j + 1]:
                brackets.add((j - 1, j + 1))
    refinements = []
    for left, right in sorted(brackets):
        lo, hi = float(grid[left]), float(grid[right])
        fit = optimize.minimize_scalar(objective, bounds=(lo, hi), method="bounded",
                                       options={"xatol": 1e-7, "maxiter": 200})
        refinements.append({"lower": lo, "upper": hi, "success": bool(fit.success),
                            "evaluations": int(fit.nfev), "message": str(fit.message),
                            "h2": float(fit.x),
                            "objective": float(fit.fun) if np.isfinite(fit.fun) else None})
        if fit.success and np.isfinite(fit.fun):
            candidates.append({"h2": float(fit.x), "objective": float(fit.fun),
                               "source": "bounded_Brent"})
    selected = candidates[0] if flat else min(candidates, key=lambda item: (item["objective"], item["h2"]))
    return selected["h2"], {"method": "null_REML_endpoint_aware_grid_and_bracket_refinement",
        "lower": 0., "upper": upper, "linear_grid_points": 21,
        "edge_grid": "21 geometric points in h and 1-h from 1e-6 to 0.5",
        "xatol": 1e-7, "maxiter": 200, "selected": dict(selected),
        "curve": [{"h2": float(h), "objective": float(v) if np.isfinite(v) else None}
                  for h, v in zip(grid, values)],
        "candidates": candidates, "refinements": refinements,
        "identifiability": "flat_objective_representative_h2_zero" if flat else "profile_varies",
        "objective_span": span,
        "all_refinements_converged": all(row["success"] for row in refinements),
        "objective_scope": "profiled negative REML on a dimensionless response, up to constants; compare only within the same response/cohort/nuisance design",
        "global_optimum_certified": False}


def _covariance_context(y, D, K=None, fixed_h2=None):
    """REML covariance and QR-based GLS projection on one observed cohort.

    The response is normalized internally. P, Q and qy retain their historical
    original-unit meanings. rss0 is the original-unit RSS when representable;
    otherwise its normalized value, logarithm and range status are retained.
    """
    y, D = np.asarray(y, float), np.asarray(D, float)
    n, p = D.shape
    dense_cohort_budget(n)
    if y.shape != (n,) or not np.isfinite(y).all() or not np.isfinite(D).all():
        raise ValueError("finite_aligned_response_and_design_required")
    if n <= p + 2 or np.linalg.matrix_rank(D) != p:
        raise ValueError("insufficient_samples_or_covariate_rank")
    design_q = linalg.qr(D, mode="economic", check_finite=False)[0]
    work_y, response_scale, response_center = _response_working_values(y, design_q)
    if np.all(y == y[0]):
        raise ValueError("constant_phenotype")
    null_residual = work_y - design_q @ (design_q.T @ work_y)
    null_roundoff = 8 * np.finfo(float).eps * max(D.shape) * linalg.norm(work_y)
    if linalg.norm(null_residual) <= null_roundoff:
        raise ValueError("zero_residual_variance_after_covariate_adjustment")
    if K is None:
        whitening = np.eye(n)
        h2, boundary = None, False
        variance_fit = {"method": "OLS", "h2": None, "global_optimum_certified": False}
    else:
        e, u = linalg.eigh(K)
        e = np.maximum(e, 0)
        uy, ud = u.T @ work_y, u.T @ D
        def objective(h):
            v = h * e + (1 - h)
            if v.min() <= 0:
                return np.inf
            inv_sd = 1 / np.sqrt(v)
            wd = inv_sd[:, None] * ud
            q, r = linalg.qr(wd, mode="economic", check_finite=False)
            diag = np.abs(np.diag(r))
            if np.min(diag) <= 8 * np.finfo(float).eps * max(wd.shape) * linalg.norm(wd):
                return np.inf
            wy = inv_sd * uy
            residual = wy - q @ (q.T @ wy)
            rss = float(residual @ residual)
            roundoff = 8 * np.finfo(float).eps * max(wd.shape) * linalg.norm(wy)
            if rss <= roundoff * roundoff:
                return np.inf
            return float(.5 * (np.log(v).sum() + 2 * np.log(diag).sum()
                                + (n - p) * np.log(rss / (n - p))))
        if fixed_h2 is None:
            h2, variance_fit = _search_null_reml(objective)
        else:
            h2 = float(fixed_h2)
            if not np.isfinite(h2) or not 0 <= h2 < 1:
                raise ValueError("fixed_h2_must_be_finite_in_[0,1)")
            score = objective(h2)
            if not np.isfinite(score):
                raise ValueError("nonfinite_fixed_covariance_null_likelihood")
            variance_fit = {"method": "fixed_covariance_shape", "h2": h2,
                            "objective": score, "global_optimum_certified": False}
        boundary = h2 <= 1e-6 or h2 >= 1 - 2e-6
        whitening = (u * (1 / np.sqrt(h2 * e + (1 - h2)))).T
    wd = whitening @ D
    nuisance_q = linalg.qr(wd, mode="economic", check_finite=False)[0]
    wy = whitening @ work_y
    residual_y = wy - nuisance_q @ (nuisance_q.T @ wy)
    residual_whitening = whitening - nuisance_q @ (nuisance_q.T @ whitening)
    P = whitening.T @ whitening
    Q = residual_whitening.T @ residual_whitening
    with np.errstate(over='ignore', under='ignore'):
        qy = residual_whitening.T @ residual_y * response_scale
    rss_work = float(residual_y @ residual_y)
    # Restore the squared unit once, without first squaring response_scale.
    # The original-unit RSS need not fit binary64 even when beta and SE do.
    # Never turn a positive residual energy into an exact zero diagnostic.
    rss_mantissa, rss_exponent = math.frexp(rss_work)
    scale_mantissa, scale_exponent = math.frexp(response_scale)
    try:
        rss_original = math.ldexp(rss_mantissa * scale_mantissa * scale_mantissa,
                                 rss_exponent + 2 * scale_exponent)
    except OverflowError:
        rss_original = math.inf
    rss_status = ("above_binary64_range" if not math.isfinite(rss_original)
                  else "below_binary64_range" if rss_work > 0 and rss_original == 0
                  else "representable")
    return {"P": P, "Q": Q, "qy": qy,
            "rss0": rss_original if rss_status == "representable" else None,
            "rss0_work": rss_work,
            "log_rss0": math.log(rss_work) + 2 * math.log(response_scale),
            "rss0_numeric_status": rss_status,
            "D": D, "y": y, "h2": h2, "boundary": boundary, "df": n - p - 1,
            "whitening": whitening, "nuisance_q": nuisance_q,
            "residual_y_work": residual_y, "response_scale": response_scale,
            "response_center": response_center, "variance_fit": variance_fit}


def _unadjusted_dosage_ols(ctx):
    design = ctx["D"]
    return (ctx.get("variance_fit", {}).get("method") == "OLS" and design.shape[1] == 1
            and design[0, 0] != 0 and np.all(design[:, 0] == design[0, 0]))


def _exact_dosage_slopes(y, x, deletions=()):
    """Intercept-only OLS from the exact binary inputs, including requested deletions."""
    n = len(y)
    parts = [float(v).as_integer_ratio() for v in y]
    denominator = max(b for _, b in parts)
    units = [a * (denominator // b) for a, b in parts]
    dosage = [int(v) for v in x]
    sx, sxx = sum(dosage), sum(v*v for v in dosage)
    sy, sxy = sum(units), sum(v*u for v, u in zip(dosage, units))

    def slope(n, sx, sxx, sy, sxy):
        numerator = n * sxy - sx * sy
        divisor = (n * sxx - sx * sx) * denominator
        if divisor == 0:
            return math.nan
        try:
            value = numerator / divisor
        except OverflowError:
            return math.nan
        return value if value != 0. or numerator == 0 else math.nan

    deleted = []
    for i in deletions:
        v, u = dosage[i], units[i]
        deleted.append(slope(n-1, sx-v, sxx-v*v, sy-u, sxy-v*u))
    return slope(n, sx, sxx, sy, sxy), deleted


def _scan_context(ctx, X, *, return_numeric_status=False):
    """Scan by partial regression in whitened coordinates, preserving y units."""
    X = np.asarray(X, float)
    wx = ctx["whitening"] @ X
    nuisance_q = ctx["nuisance_q"]
    residual_x = wx - nuisance_q @ (nuisance_q.T @ wx)
    info = np.sum(residual_x * residual_x, axis=0)
    numer = residual_x.T @ ctx["residual_y_work"]
    relative_roundoff = 8 * np.finfo(float).eps * max(len(X), ctx["D"].shape[1] + 1)
    # Rank loss is measured against the same whitened predictor's scale.
    good = info > relative_roundoff ** 2 * np.sum(wx * wx, axis=0)
    slope_work = np.divide(numer, info, out=np.zeros_like(info), where=good)
    residual = ctx["residual_y_work"][:, None] - residual_x * slope_work
    rss_work = np.sum(residual * residual, axis=0)
    null_energy = float(ctx["residual_y_work"] @ ctx["residual_y_work"])
    good &= rss_work > relative_roundoff ** 2 * null_energy
    good &= null_energy > 0
    beta = np.full(X.shape[1], np.nan)
    se = beta.copy()
    status = np.full(X.shape[1], 'unidentifiable_or_zero_residual_variance', dtype=object)
    with np.errstate(over='ignore', under='ignore'):
        beta[good] = slope_work[good] * ctx["response_scale"]
        se[good] = np.sqrt(rss_work[good] / ctx["df"] / info[good]) * ctx["response_scale"]
    lost_slope = (slope_work != 0) & (beta == 0)
    if _unadjusted_dosage_ols(ctx):
        # An error bound selects sums to recompute, never an effect to set to zero.
        uncertain = good & (np.abs(numer) <= relative_roundoff * np.sqrt(info) * math.sqrt(len(X)))
        for j in np.flatnonzero(uncertain):
            if np.isin(X[:, j], [0, 1, 2]).all():
                beta[j], _ = _exact_dosage_slopes(ctx["y"], X[:, j])
                lost_slope[j] = False  # The exact path reports out-of-range as NaN.
    status[good] = 'OK'
    numeric_failure = good & (~np.isfinite(beta) | ~np.isfinite(se) | (se <= 0) | lost_slope)
    status[numeric_failure] = 'original_unit_effect_or_se_outside_numeric_range'
    good &= ~numeric_failure
    beta[~good], se[~good] = np.nan, np.nan
    result = (beta, se, info, good)
    return (*result, status) if return_numeric_status else result


EB_MIXTURE_PRIORS = ("nullbiased", "uniform")
EB_DEFAULT_NULL_WEIGHT = 10.
EB_SE_ADJUSTMENTS = ("none", "t_tail_match")
# The t-tail rule is verified for residual df of 10 and above. Below it lfsr is optimistic; such rows carry small_df.
EB_SE_CALIBRATED_MIN_DF = 10
# Measured with t_tail_match: ratio of false signs to summed lfsr among calls (lfsr < 0.05), independent design.
# Among calls, the ratio of false signs to summed lfsr when each standard error is treated as known (rule none):
# 11.0, 4.8, 3.1, 1.9 and 1.22 at residual df 10, 20, 30, 60 and 200 (criterion 1.2). Quoted in the output.

# Plain-language statements of the conditions under which the fitted prior,
# posterior, lfsr and repeat probabilities are exact. Stored with every fit.
EB_ASSUMPTIONS = {
    "prior_weights_plug_in": "The mixture weights pi are estimated from these data and then used as if known. Their estimation uncertainty is not carried into posterior intervals, lfsr or repeat-direction probabilities, so these are somewhat too confident when few markers inform the prior.",
    "standard_errors_fixed": "Each standard error is treated as the exact, known sampling SD of its effect estimate (normal likelihood). Finite residual degrees of freedom and error in the SE itself are ignored.",
    "ld_composite_likelihood": "Markers are combined as if their estimates were independent (marginal composite likelihood). Identical genotype patterns are counted once, but linkage disequilibrium between different patterns is not modelled; correlated markers contribute overlapping information, so uncertainty about the prior is understated.",
    "prior_family": "True effects are assumed to follow a zero-centred, symmetric scale mixture of normals with an exact zero component (Stephens 2017 unimodal assumption) on a fixed SD grid.",
}


def _eb_mixture_prior(cfg):
    """Validated weight objective: ashr-style null-biased Dirichlet penalty or none."""
    kind = cfg.get("eb_mixture_prior", "nullbiased")
    if kind not in EB_MIXTURE_PRIORS:
        raise ValueError("eb_mixture_prior must be nullbiased (default; Stephens 2017 null-biased penalty) or uniform (unpenalized maximum likelihood)")
    raw = cfg.get("eb_null_weight", EB_DEFAULT_NULL_WEIGHT if kind == "nullbiased" else 1.)
    if (isinstance(raw, (bool, np.bool_)) or not isinstance(raw, (int, float, np.integer, np.floating))
            or not math.isfinite(raw) or raw < 1):
        raise ValueError("eb_null_weight must be a finite number of at least 1")
    weight = float(raw)
    if kind == "uniform" and weight != 1.:
        raise ValueError("eb_null_weight applies only to eb_mixture_prior=nullbiased; the uniform prior has no penalty")
    return kind, weight


def _eb_se_adjustment(cfg):
    """Requested standard-error rule of the EB fit: auto (the default when the option is omitted), none or t_tail_match.

    auto: t_tail_match for every row whose residual df is known and finite; none for a row without one.
    none: each first-stage standard error is treated as known for every row (an explicit choice).
    t_tail_match: required for every row; a row without a known finite residual df is an error.
    """
    if "eb_se_adjustment" not in cfg:
        return "auto"
    rule = cfg["eb_se_adjustment"]
    if rule not in EB_SE_ADJUSTMENTS:
        raise ValueError("eb_se_adjustment must be none (each first-stage standard error is treated as known), "
                         "t_tail_match (normal likelihood matched to the t tail of the first-stage statistic; see "
                         "posterior_numeric.t_tail_matched_se), or be omitted for the default rule (t_tail_match "
                         "wherever the residual df is known and finite)")
    return rule


def _known_df(value):
    """Residual degrees of freedom as a positive finite float, or None when unknown."""
    try:
        df = float(value)
    except (TypeError, ValueError):
        return None
    return df if math.isfinite(df) and df > 0 else None


def _eb_standard_errors(valid, cfg):
    """One standard error per valid row for the EB fit and its posterior.

    The rule is resolved row by row (see _eb_se_adjustment). A row adjusted to s-tilde carries se_adjusted and
    se_adjustment "t_tail_match". Under the auto rule a row whose residual df is unknown keeps its first-stage s and
    carries se_adjustment "none_residual_df_unknown"; under none no adjustment fields are added. Every valid row
    carries small_df: true when its residual df is known and below EB_SE_CALIBRATED_MIN_DF, whatever the rule.
    """
    rule = _eb_se_adjustment(cfg)
    dfs = [_known_df(r.get("residual_df")) for r in valid]
    for r, d in zip(valid, dfs):
        r["small_df"] = d is not None and d < EB_SE_CALIBRATED_MIN_DF
    if rule == "none":
        return [r["se"] for r in valid]
    if rule == "t_tail_match" and any(d is None for d in dfs):
        raise ValueError("eb_se_adjustment=t_tail_match needs a known, finite residual df for every row; "
                         "omit the option (auto) or set none for these data")
    beta = np.array([r["beta"] for r in valid], dtype=float)
    se = np.array([r["se"] for r in valid], dtype=float)
    known = np.array([d is not None for d in dfs], dtype=bool)
    df = np.array([d if d is not None else np.nan for d in dfs], dtype=float)
    used = se.copy()
    for value in np.unique(df[known]):
        index = np.flatnonzero(df == value)
        used[index] = t_tail_matched_se(beta[index], se[index], value)
    for i, r in enumerate(valid):
        if known[i]:
            r["se_adjusted"] = float(used[i])
            r["se_adjustment"] = "t_tail_match"
            r["summary_likelihood"] = "normal_fixed_t_tail_matched_se; finite_residual_df_not_integrated"
        else:
            r["se_adjustment"] = "none_residual_df_unknown"
            r["summary_likelihood"] = "normal_fixed_estimated_se; residual_df_unknown"
    return used.tolist()


def _eb_se_summary(rows, cfg):
    """What the standard-error rule did on the OK rows: value, residual df used, flagged rows and the output statement."""
    requested = _eb_se_adjustment(cfg)
    matched = [r for r in rows if r.get("se_adjustment") == "t_tail_match"]
    unknown = [r for r in rows if r.get("se_adjustment") == "none_residual_df_unknown"]
    small = [r for r in rows if r.get("small_df")]
    dfs = [_known_df(r.get("residual_df")) for r in matched]
    summary = {"requested": requested, "rows": len(rows), "rows_t_tail_match": len(matched),
               "rows_standard_error_known": len(rows) - len(matched), "rows_small_df": len(small),
               "residual_df_min": min(dfs) if dfs else None, "residual_df_max": max(dfs) if dfs else None}
    if not matched:
        summary["value"] = "none"
    elif len(matched) == len(rows):
        summary["value"] = "t_tail_match"
    else:
        summary["value"] = "t_tail_match_where_residual_df_known"
    parts = []
    if matched:
        parts.append("Each EB standard error with a known residual df is the t-tail matched s-tilde: the normal likelihood "
                     "reproduces the two-sided Student tail of the first-stage statistic at its observed |beta|/s, and "
                     "s-tilde is then treated as known. Residual df used: from %g to %g."
                     % (summary["residual_df_min"], summary["residual_df_max"]))
    elif not rows:
        parts.append("No estimable rows contributed to an EB likelihood.")
    elif not unknown:
        parts.append(EB_ASSUMPTIONS["standard_errors_fixed"])
    if small and matched:
        parts.append("Residual degrees of freedom are low for %d rows; interpret their sign probabilities with caution." % len(small))
    elif small:
        parts.append("The unadjusted normal likelihood uses the first-stage SE as fixed for %d rows with residual "
                     "df below %d. Their posterior uncertainty is sensitive to error in that SE."
                     % (len(small), EB_SE_CALIBRATED_MIN_DF))
    if unknown:
        parts.append("Rows without a known finite residual df use the original sampling SE as fixed. For these rows, uncertainty in the SE is not integrated.")
    summary["statement"] = " ".join(parts)
    return summary


def _mixture_fit(beta, se, cfg, *, return_log_weights=False):
    """Fixed-grid normal-mixture empirical Bayes (EM + simplex polish + vertex exchange).

    The default objective is Stephens (2017)'s null-biased penalized likelihood,
    sum_j log(sum_k pi_k L_jk) + (lambda0 - 1) log pi_0 with lambda0 = 10, i.e. the
    posterior mode of pi under a Dirichlet(lambda0, 1, ..., 1) prior, as in ashr's
    default prior="nullbiased", nullweight=10. cfg eb_mixture_prior="uniform"
    gives the unpenalized marginal MLE. This normal-mixture EB implementation is
    inspired by ash; it is not a call to ashr and has no cross-trait mash
    covariance learning.
    """
    beta, se = np.asarray(beta, float), np.asarray(se, float)
    if beta.ndim != 1 or beta.shape != se.shape or not len(beta) or not np.isfinite(beta).all() or not np.isfinite(se).all() or np.any(se <= 0):
        raise ValueError("Empirical Bayes requires aligned finite effects and positive standard errors")
    def positive_integer(value, name, minimum=1, maximum=None):
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating))
                or not np.isfinite(value) or int(value) != value or value < minimum
                or maximum is not None and value > maximum):
            interval = f"[{minimum}, {maximum}]" if maximum is not None else f">= {minimum}"
            raise ValueError(f"{name} must be an integer {interval}")
        return int(value)
    maxiter = positive_integer(cfg.get("eb_max_iter", 1000), "eb_max_iter")
    raw_tol = cfg.get("eb_tol", 1e-8)
    if (isinstance(raw_tol, (bool, np.bool_)) or not isinstance(raw_tol, (int, float, np.integer, np.floating))
            or not np.isfinite(raw_tol) or raw_tol <= 0):
        raise ValueError("eb_tol must be a finite positive numerical convergence tolerance")
    tol = float(raw_tol)
    prior_kind, null_weight = _eb_mixture_prior(cfg)
    effect_scale = max(float(np.max(np.abs(beta))), float(np.max(se)))
    if "prior_sd_grid" in cfg:
        raw_grid = np.asarray(cfg["prior_sd_grid"], dtype=object)
        if (raw_grid.ndim != 1 or any(isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)) for x in raw_grid)):
            raise ValueError("prior_sd_grid must be a one-dimensional array of numerical effect-unit scales")
        tau = np.unique(np.asarray(raw_grid, float))
        if len(tau) < 2 or not np.isfinite(tau).all() or tau.min() < 0 or tau[0] != 0:
            raise ValueError("prior_sd_grid must contain zero and at least one positive value; every value must be finite and nonnegative.")
        source = "user_supplied_fixed_grid"
    else:
        lower, upper = float(np.min(se)) / 10., 2. * effect_scale
        if lower == 0.:
            raise ValueError("Prior standard-deviation grid has nonzero scales below numeric range in the declared effect unit; rescale effects and standard errors consistently")
        if not math.isfinite(upper):
            raise ValueError("Prior standard-deviation grid exceeds numeric range in the declared effect unit; rescale effects and standard errors consistently")
        steps = positive_integer(cfg.get("eb_grid_size", 30), "eb_grid_size", 8, 100)
        relative_lower = (float(np.min(se)) / effect_scale) / 10.
        if relative_lower >= np.finfo(float).tiny:
            positive_scales = np.geomspace(relative_lower, 2., steps-1) * effect_scale
        else:
            # The endpoints may both fit binary64 even when their ratio does not.
            positive_scales = np.geomspace(lower, upper, steps-1)
        tau = np.unique(np.r_[0., positive_scales])
        source = "log_grid_minSE/10_to_2max(abs_beta,SE); numerical_approximation_not_selection_threshold"
    if not np.isfinite(tau).all():
        raise ValueError("Prior standard-deviation grid exceeds numeric range in the declared effect unit; rescale effects and standard errors consistently")
    # Weight optimization and KKT checks need likelihood ratios. Compute these
    # directly on the original scales before large common log densities round.
    logL = gaussian_scale_log_ratios(beta, se, tau)
    offset = logL.max(axis=1)
    L = np.exp(logL - offset[:, None])
    # The null-biased penalty (lambda0-1) log pi_0 is the weighted log density of
    # one pseudo-row with likelihood 1 for the zero atom and 0 elsewhere, exactly
    # as ashr's mixSQP adds prior-1 pseudo-data. The data rows are unchanged.
    penalty_weight = null_weight - 1.
    if penalty_weight > 0.:
        L_fit = np.vstack([L, np.eye(1, len(tau))])
        logL_fit = np.vstack([logL, np.where(np.arange(len(tau)) == 0, 0., -np.inf)])
        row_weights = np.r_[np.ones(len(beta)), penalty_weight]
    else:
        L_fit, logL_fit, row_weights = L, logL, None
    fit_rows = np.ones(len(L_fit)) if row_weights is None else row_weights
    fit_total = float(np.sum(fit_rows))
    row_scale = fit_rows / fit_total
    pi = np.full(len(tau), 1 / len(tau))
    previous = -np.inf
    em_stopped_by = "max_iter"
    for iteration in range(maxiter):
        den = np.maximum(L_fit @ pi, 1e-300)
        # Rowwise likelihood offsets do not depend on mixture weights. Omitting
        # them makes the stopping objective dimensionless and invariant to units.
        ll = float(np.sum(fit_rows * np.log(den)))
        # The averaged score contracts rows without an n-by-components responsibility
        # array. With the pseudo-row this is the Dirichlet-MAP EM update
        # pi_k <- (sum_j r_jk + (alpha_k - 1)) / (J + lambda0 - 1).
        newpi = pi * (L_fit.T @ (row_scale / den))
        if iteration > 5 and abs(ll - previous) <= tol * (1 + abs(ll)):
            pi = newpi
            em_stopped_by = "relative_tolerance"
            break
        pi, previous = newpi, ll
    em_iterations = iteration + 1
    converged = em_stopped_by == "relative_tolerance"
    # The (penalized) log likelihood is concave in mixture weights; constrained
    # polish accelerates slow EM near the zero-mass boundary.
    def fun(w):
        return -float(np.sum(fit_rows * np.log(np.maximum(L_fit @ w, 1e-300)))) / fit_total
    def jac(w):
        den = np.maximum(L_fit @ w, 1e-300)
        return -(L_fit.T @ (row_scale / den))
    polished = optimize.minimize(fun, pi, jac=jac, method="SLSQP", bounds=[(0, 1)] * len(pi), constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones_like(w)}], options={"ftol": min(tol, 1e-10), "maxiter": 500})
    polish_accepted = bool(polished.success and fun(polished.x) <= fun(pi) + 1e-10)
    if polish_accepted:
        pi = np.maximum(polished.x, 0)
        pi /= pi.sum()
        converged = True
    if __package__:
        from .mixture_optimality import fixed_grid_optimality, refine_weights
    else:
        from mixture_optimality import fixed_grid_optimality, refine_weights
    pi, exchange = refine_weights(L_fit, pi, tol, min(500, maxiter), row_weights)
    optimality = fixed_grid_optimality(logL_fit, pi, row_weights)
    optimality['vertex_exchange'] = exchange
    optimality['requested_gap_met'] = (optimality['status'] == 'evaluated'
                                      and optimality['nonnegative_gap'] <= tol)
    optimality['penalty_pseudo_row_n'] = int(row_weights is not None)
    optimality['data_row_n'] = int(len(beta))
    solver_stopped = converged
    converged = bool(optimality['requested_gap_met']
                     and (solver_stopped or exchange['steps'] > 0))
    row_density = L @ pi
    low_density = row_density < 1.e-300
    optimality['optimizer_density_floor_row_n'] = int(np.count_nonzero(low_density))
    optimality['optimizer_density_floor_used_at_final_weights'] = bool(optimality['optimizer_density_floor_row_n'])
    optimality['optimizer_likelihood_underflow_cell_n'] = int(np.count_nonzero(np.isfinite(logL) & (L == 0)))
    optimality['optimizer_objective_comparison'] = 'The EM/SLSQP warm start uses a 1e-300 denominator guard. Vertex exchange and the final log-domain diagnostic do not floor the likelihood. The floor count describes the final weights evaluated against the warm-start guard.'
    posterior_w = None
    if not low_density.any():
        log_den = np.log(row_density)
        joint = L * pi
        posterior_w = joint / row_density[:, None]
        recover_small = (joint < np.finfo(float).tiny) & (pi > 0.) & np.isfinite(logL)
        del joint
    if return_log_weights or low_density.any() or recover_small.any():
        logpi = np.full_like(pi, -np.inf)
        np.log(pi, out=logpi, where=pi > 0.)
        logjoint = logL - offset[:, None] + logpi
        log_denom = special.logsumexp(logjoint, axis=1)
        if not np.isfinite(log_denom).all():
            raise ValueError("No representable component log likelihood at the fitted weights")
        logjoint -= log_denom[:, None]
        if posterior_w is None:
            log_den = log_denom
            posterior_w = np.exp(logjoint)
        elif recover_small.any():
            posterior_w[recover_small] = np.exp(logjoint[recover_small])
    mu, sd = gaussian_scale_posterior_moments(beta, se, tau, posterior_w)
    # Restore the broadest component density only for reporting the absolute
    # likelihood. Its rowwise constant does not enter weight/effect estimation.
    large = np.maximum(se, tau[-1])
    small = np.minimum(se, tau[-1])
    norm_sd = np.hypot(1., small/large)
    mantissa, exponent = np.frexp(large)
    scale_mantissa, scale_exponent = math.frexp(effect_scale)
    log_scale_ratio = np.log(mantissa/scale_mantissa) + (exponent-scale_exponent)*math.log(2.)
    with np.errstate(over="ignore"):
        z = (beta / large) / norm_sd
        reference_log_density = (-.5*math.log(2*np.pi) - log_scale_ratio
                                 - np.log(norm_sd) - (.5*z)*z)
    normalized_ll = float(np.sum(log_den + offset + reference_log_density))
    if not math.isfinite(normalized_ll):
        raise ValueError("Fitted absolute log likelihood exceeds floating-point range")
    # The penalty is unit-free, so it shifts both likelihood scales equally.
    log_penalty = penalty_weight * math.log(pi[0]) if penalty_weight > 0. else 0.
    log_likelihood = normalized_ll - len(beta) * math.log(effect_scale)
    penalized = penalty_weight > 0.
    result = posterior_w, mu, sd, {
        "tau": tau, "pi": pi, "grid_source": source,
        "mixture_prior": {
            "prior": prior_kind, "null_weight": null_weight,
            "objective": ("penalized_log_likelihood = sum_j log(sum_k pi_k L_jk) + (null_weight - 1) * log(pi_0)"
                          if penalized else "log_likelihood = sum_j log(sum_k pi_k L_jk) (unpenalized)"),
            "estimator": ("posterior mode of pi under Dirichlet(null_weight, 1, ..., 1); null-biased penalty"
                          if penalized else "maximum likelihood (no penalty; uniform Dirichlet(1, ..., 1))"),
            "reference": "Stephens 2017 Biostatistics 18:275-294, section 2.2 and Supplementary equation S.2.5 (https://doi.org/10.1093/biostatistics/kxw041); null_weight 10 is the ashr default nullweight with prior='nullbiased'",
            "purpose": ("Prefers attributing data to the zero component unless the data argue otherwise, so pi_0 and lfsr err on the conservative side." if penalized else
                        "Unpenalized fit; pi_0 can be estimated as exactly 0, which makes lfsr optimistic. Use only for comparison with ashr(prior='uniform')."),
            "log_penalty": log_penalty,
        },
        "em_iterations": em_iterations, "em_stopped_by": em_stopped_by,
        "polish_success": bool(polished.success), "polish_accepted": polish_accepted,
        "vertex_exchange_steps": int(exchange["steps"]),
        "final_optimality_gap": optimality.get("nonnegative_gap"),
        "final_optimality_gap_status": optimality["status"],
        "converged": converged,
        "log_likelihood": log_likelihood,
        "normalized_log_likelihood": normalized_ll, "likelihood_response_scale": effect_scale,
        "penalized_log_likelihood": log_likelihood + log_penalty,
        "normalized_penalized_log_likelihood": normalized_ll + log_penalty,
        "convergence_objective": ("dimensionless_row_offset_removed_penalized_log_mixture_likelihood" if penalized
                                  else "dimensionless_row_offset_removed_log_mixture_likelihood"),
        "converged_flag_criterion": "EM_or_SLSQP_stop_or_vertex_exchange_step_and_final_fixed_grid_gap_at_most_eb_tol",
        "fixed_grid_optimality": optimality,
        "numerical_settings": {"grid_size": len(tau), "em_max_iter": maxiter,
            "em_relative_tolerance": tol, "polish_max_iter": 500,
            "polish_absolute_tolerance": min(tol, 1e-10),
            "vertex_exchange_max_steps": min(500, maxiter)},
        "unique_patterns": len(beta), "prior_uncertainty": "plug_in_not_integrated",
        "observation_likelihood": "normal_with_supplied_or_estimated_standard_errors_treated_as_fixed",
        "dependence": "pattern_deduplicated_marginal_composite_likelihood; correlated_patterns_remain",
        "assumptions": dict(EB_ASSUMPTIONS),
    }
    return (*result, logjoint) if return_log_weights else result


def mixture_cdf(value, weights, means, sds, strict=False):
    weights, means, sds = map(np.asarray, (weights, means, sds))
    continuous = sds > 0
    total = float(np.sum(weights[continuous] * special.ndtr(normal_standardized_difference(value,means[continuous],sds[continuous]))))
    if strict:
        total += float(weights[~continuous & (means < value)].sum())
    else:
        total += float(weights[~continuous & (means <= value)].sum())
    if total < np.finfo(float).tiny:
        return math.exp(gaussian_mixture_log_tail(value, weights, means, sds, inclusive=not strict))
    return float(np.clip(total, 0, 1))


def mixture_sf(value, weights, means, sds, inclusive=False):
    """Direct upper-tail probability, retaining atoms at the declared boundary."""
    weights, means, sds = map(np.asarray, (weights, means, sds))
    continuous = sds > 0
    total = float(np.sum(weights[continuous] * special.ndtr(-normal_standardized_difference(value,means[continuous],sds[continuous]))))
    total += float(weights[~continuous & ((means >= value) if inclusive else (means > value))].sum())
    if total < np.finfo(float).tiny:
        return math.exp(gaussian_mixture_log_tail(value, weights, means, sds, upper=True, inclusive=inclusive))
    return float(np.clip(total, 0, 1))


def normal_repeat_positive_probability(weights, means, sds, repeat_se, *, return_complement=False,
                                       return_log=False, log_weights=None):
    """P(new signed estimate > 0) under an independent normal repeat.

    The last axis indexes posterior components. Rows can have different
    planned standard errors. Means must already use the desired orientation.
    """
    weights, means, sds = (np.asarray(x, dtype=float) for x in (weights, means, sds))
    if (weights.ndim == 0 or weights.shape != means.shape or weights.shape != sds.shape
            or not weights.shape[-1] or not np.isfinite(weights).all()
            or not np.isfinite(means).all() or not np.isfinite(sds).all()
            or np.any(weights < 0) or np.any(sds < 0)):
        raise ValueError("Expected aligned finite posterior components and nonnegative weights and scales")
    mass = np.sum(weights, axis=-1)
    if not np.allclose(mass, 1.0, rtol=0, atol=64*np.finfo(float).eps*weights.shape[-1]):
        raise ValueError("Each posterior mixture must have unit mass")
    repeat_se = np.broadcast_to(np.asarray(repeat_se, dtype=float), mass.shape)
    if not np.isfinite(repeat_se).all() or np.any(repeat_se <= 0):
        raise ValueError("The independent repeat requires a finite positive planned standard error")
    # Form the standardized mean without squaring or adding two large variances.
    largest = np.maximum(sds, repeat_se[..., None])
    relative_sd = np.hypot(sds / largest, repeat_se[..., None] / largest)
    with np.errstate(over="ignore"):
        z = (means / largest) / relative_sd
    def weighted_tail(argument):
        if not return_log:
            probability = np.clip(np.sum(weights * special.ndtr(argument), axis=-1) / mass, 0., 1.)
            if np.all(probability >= np.finfo(float).tiny):
                return probability
        logw = mixture_log_weights(weights, log_weights)
        if log_weights is None:
            logw = logw - np.log(mass)[..., None]
        logp = np.minimum(0., special.logsumexp(logw + special.log_ndtr(argument), axis=-1))
        return logp if return_log else np.where(probability < np.finfo(float).tiny, np.exp(logp), probability)

    positive = weighted_tail(z)
    if return_complement:
        return positive, weighted_tail(-z)
    return positive


def _posterior_probability_fields(name, log_probability, positive_support):
    """Preserve exact-zero events separately from finite or range-limited tails."""
    if math.isnan(log_probability) or log_probability > 0.:
        raise ValueError("Invalid posterior log probability")
    if math.isfinite(log_probability):
        value = math.exp(log_probability)
        status = "finite" if value else "below_binary64_range"
        return {name: value, 'log_' + name: float(log_probability), name + '_status': status}
    status = "below_log_binary64_range" if positive_support else "exact_zero"
    return {name: 0., 'log_' + name: None, name + '_status': status}


def mixture_quantile(prob, weights, means, sds, *, upper_tail=False):
    """Generalized mixture quantile, retaining zero atoms and positive weights.

    upper_tail=True interprets prob as a survival probability; callers forming
    equal-tail intervals should use it rather than round 1-prob to one.
    """
    if isinstance(prob, (bool, np.bool_)) or not 0 < float(prob) < 1:
        raise ValueError("Quantile probability must be in (0, 1)")
    prob = float(prob)
    if upper_tail:
        return gaussian_mixture_tail_quantile(weights, means, sds, prob, upper=True)
    return gaussian_mixture_tail_quantile(weights, means, sds,
        prob if prob <= .5 else 1-prob, upper=prob > .5)


def fixed_covariance_loo(ctx, x, *, return_numeric_status=False):
    """Exact GLS coefficient deletion for V[-i,-i], with V held fixed.

    b[-i] = b - (D'P D)^-1 D'P[:,i] (P e)[i] / Q[i,i].
    This deletes a biological observation, not a whitened pseudo-observation.
    QR coefficient maps evaluate this identity without an inverse Gram matrix;
    residualized whitening-column norms supply Q[i,i] without diagonal subtraction.
    """
    from association_robustness import _context_whitening, _qr_fit_geometry, _material_projection_diagonal
    D = np.column_stack([ctx["D"], x]); y = np.asarray(ctx["y"],float)
    geometry = _qr_fit_geometry(D,y,_context_whitening(ctx,len(y)))
    W = geometry['whitening']; residual = geometry['residual_work']
    pe = residual if W is None else W.T@residual
    qdiag, precision_diagonal = _material_projection_diagonal(geometry)
    good = qdiag > geometry['relative_roundoff']**2*precision_diagonal
    delta_work = np.full(len(y), np.nan)
    delta_work[good] = -geometry['influence'][good]*pe[good]/qdiag[good]
    full = float(geometry['coefficients'][-1])
    deleted_work = full/geometry['response_scale'] + delta_work
    with np.errstate(over='ignore',under='ignore',invalid='ignore'):
        delta = delta_work*geometry['response_scale']
        deleted = deleted_work*geometry['response_scale']
    lost_deleted = (deleted_work != 0) & (deleted == 0)
    if _unadjusted_dosage_ols(ctx) and np.isin(x, [0, 1, 2]).all():
        # For an estimable integer dosage the centered sum of squares is >= 1/2.
        bound = geometry['relative_roundoff'] * math.sqrt(2 * len(y))
        indices = np.flatnonzero(good & (np.abs(deleted_work) <= bound))
        if indices.size or abs(full/geometry['response_scale']) <= bound:
            exact_full, exact_deleted = _exact_dosage_slopes(y, x, indices)
            full = exact_full
            deleted[indices] = exact_deleted
            lost_deleted[indices] = False
    status=np.full(len(y),'deletion_design_not_estimable',dtype=object)
    status[good]='OK'
    range_failure=good & (~np.isfinite(deleted) | ~np.isfinite(delta)
                          | lost_deleted | ((delta_work!=0)&(delta==0)))
    status[range_failure]='deletion_effect_or_change_outside_numeric_range'
    good=good & ~range_failure
    deleted[~good]=np.nan
    result=(full,deleted,good)
    return (*result,status) if return_numeric_status else result



def _native_robustness(dataset, rows, internal, traits, cfg, modules, priors, settings, input_arrays):
    """Read-only checks on the exact fitted association cohorts, after ranking."""
    from association_robustness import analyze_candidate, summarize, resource_limited_candidate, MAX_SAMPLES, MAX_COLUMNS
    legacy_off = "robustness" not in cfg and "modules" in cfg and "stability" not in modules
    if legacy_off:
        settings["material_deletion"] = False
    eligible = [row for row in rows if row["status"] == "OK"]
    selected = []
    if settings["enabled"]:
        for trait in traits:
            ordered = sorted((row for row in eligible if row["trait"] == trait), key=lambda row: (-row["benefit_mean"], row["pattern"]))
            selected.extend(ordered if settings["top_n"] == 0 else ordered[:settings["top_n"]])
    digest = hashlib.sha256()
    for key,value in input_arrays:
        if value is not None:
            array = np.ascontiguousarray(value, dtype="<f8")
            digest.update(key.encode()); digest.update(str(array.shape).encode()); digest.update(memoryview(array).cast('B'))
    digest.update(__import__("json").dumps([dataset.get("sample_ids", dataset.get("ids")), traits, dataset["hap_names"]], ensure_ascii=False).encode())
    records, completed_work = [], 0
    candidate_checks = any(settings[key] for key in ('material_deletion', 'hc3', 'ovb')) or settings['bootstrap']['enabled']
    for row in selected:
        identity = {key: row.get(key) for key in ("id", "trait", "pattern", "hap", "members", "rank", "beta", "se", "p_value")}
        identity.update(hypothesis_unit="unique_carrier_pattern")
        if not candidate_checks:
            records.append(analyze_candidate({}, None, (), identity, settings))
            continue
        ref = internal[row["id"]]
        identity.update(model="null_fixed_GLS" if ref["ctx"].get("h2") is not None else "OLS", hypothesis_unit="unique_carrier_pattern")
        if len(ref['sample_ids'])>MAX_SAMPLES or ref['ctx']['D'].shape[1]>MAX_COLUMNS:
            record=resource_limited_candidate(identity,'fitted_context_exceeds_additional_check_dimension_limits',settings)
            record['source']={'sample_ids':ref['sample_ids'],'sample_n':len(ref['sample_ids'])}
        else:
            record = analyze_candidate(ref["ctx"], ref["x"], ref["sample_ids"], identity, settings,
                                       min_group_count=int(cfg.get("min_carriers", 3)), loo=ref.get("loo"),
                                       remaining_work=max(0, settings["max_total_work"] - completed_work))
        completed_work += record.get("work", {}).get("completed", 0)
        records.append(record)
    scope = {"selection": "within_trait_existing_posterior_favorable_mean_rank; exact_patterns_once", "top_n_per_trait": settings["top_n"],
             "eligible_candidate_n": len(eligible), "selected_candidate_n": len(selected), "not_selected_candidate_n": len(eligible) - len(selected),
             "legacy_stability_requested": "stability" in modules, "legacy_material_deletion_cancelled": legacy_off,
             "legacy_stability_top_n": cfg.get("stability_top_n", 100),
             "main_association_refitted": False, "posterior_refitted": False, "main_ranks_changed": False,
             "legacy_pareto_scope_changed_by_report": False}
    report = summarize(records, settings, scope=scope, source={"kind": "native_individual_association", "input_sha256": digest.hexdigest(),
                       "source_hashes": dataset.get("source_hashes", {}), "sample_ids": dataset.get("sample_ids", dataset.get("ids", []))})
    report["budget"] = {"max_total_work": settings["max_total_work"], "completed_work": completed_work,
                         "scope": "additional_checks_only; existing_legacy_material_deletions_are_retained"}
    from eb_power_sensitivity import build_report as likelihood_power_report
    report["likelihood_power"] = likelihood_power_report(rows, priors, settings, native=True,
        remaining_work=max(0,settings['max_total_work']-report['summary']['work_completed']))
    report['summary']['combined_work_estimate']=report['summary']['work_completed']+report['likelihood_power']['work_budget']['used_estimate']
    report['budget']['combined_work_estimate']=report['summary']['combined_work_estimate']
    return report


PARETO_TIE_TOLERANCE = 1e-9  # numerical: equality up to rounding, not a statistical equivalence margin


def _tie_replaced(points, tolerance=PARETO_TIE_TOLERANCE):
    """Each coordinate's values equal up to rounding replaced by the smallest value of their tie run.

    Consecutive sorted finite values a <= b are tied when b - a <= tolerance * max(|a|, |b|, m), with m the
    median absolute value of that coordinate; tied values chain into runs. The replaced values make the
    dominance order exact again, so the layers do not depend on rounding in the last digits.
    """
    points = np.array(points, dtype=float)
    for k in range(points.shape[1]):
        column = points[:, k]
        index = np.flatnonzero(np.isfinite(column))
        if index.size < 2:
            continue
        order = index[np.argsort(column[index], kind="stable")]
        values = column[order]
        scale = float(np.median(np.abs(values)))
        replaced = values.copy()
        start = 0
        for j in range(1, len(values)):
            if values[j] - values[j - 1] > tolerance * max(abs(values[j - 1]), abs(values[j]), scale):
                replaced[start:j] = values[start]
                start = j
        replaced[start:] = values[start]
        points[order, k] = replaced
    return points


def _pareto(rows):
    """Exact nondomination layers of the tie-replaced risk / minus conservative effect (/ LOO).

    Called separately for checked and unchecked groups, never equates NA with 0. Ties follow
    PARETO_TIE_TOLERANCE, recorded in methods.parameters.pareto_tie_tolerance.
    """
    if not rows:
        return
    checked = all(r.get("loo_max_abs_change") is not None and r.get("loo_failed_n", 0) == 0 for r in rows)
    points = _tie_replaced(np.array([[r["risk"], -r["benefit_q05"]] + ([r["loo_max_abs_change"]] if checked else []) for r in rows]))
    order = np.lexsort(tuple(points[:, j] for j in range(points.shape[1]-1, -1, -1)))
    sorted_points = points[order]
    layers = np.ones(len(rows), int)
    # A topological order of the dominance partial order permits O(m^2)
    # dynamic programming, also when there are thousands of Pareto layers.
    for j in range(len(order)):
        before = sorted_points[:j]
        dominates = np.all(before <= sorted_points[j], axis=1) & np.any(before < sorted_points[j], axis=1)
        if dominates.any():
            layers[j] = int(layers[:j][dominates].max()) + 1
        r = rows[int(order[j])]
        r["pareto_layer"] = int(layers[j])
        r["pareto_scope"] = "risk_Q05_LOO_checked" if checked else "risk_Q05_stability_not_available"


def _subgroup_outputs(Y, X, groups, traits, haps, patterns, cfg):
    labels = sorted({str(g) for g in groups if g is not None and str(g).strip()})
    labels_array = np.array([str(g) if g is not None else "" for g in groups])
    summary, pairs, matrices, associations = [], [], {}, []
    M = np.full((len(labels), len(traits)), np.nan)
    for gi, g in enumerate(labels):
        mask = labels_array == g
        for ti, t in enumerate(traits):
            values = Y[mask, ti]
            values = values[np.isfinite(values)]
            avg = float(np.mean(values)) if len(values) else np.nan
            M[gi, ti] = avg
            summary.append({"group": g, "trait": t, "n": len(values), "mean": avg, "sample_sd": float(np.std(values, ddof=1)) if len(values) > 1 else None, "scope": "descriptive_raw_scale_not_Hap_effect"})
        # A within-group branch is a covariate-free description and is clearly
        # separate from the primary adjusted association.
    for ti, t in enumerate(traits):
        for a in range(len(labels)):
            for b in range(a + 1, len(labels)):
                pairs.append({"trait": t, "group_a": labels[a], "group_b": labels[b], "mean_a_minus_b": M[a, ti] - M[b, ti], "scope": "descriptive_group_difference_not_Hap_effect"})
    complete = bool(np.isfinite(M).all())
    centered = M - M.mean(1, keepdims=True) - M.mean(0, keepdims=True) + M.mean() if complete else None
    matrices = {"groups": labels, "traits": traits, "raw_means": M, "double_centered": centered, "double_centering_status": "complete_equal_group_weight" if complete else "not_computed_missing_group_trait_mean", "scope": "relative_response_not_absolute_resistance; meaningful_only_for_commensurate_traits", "row_sum_max": float(np.abs(centered.sum(1)).max()) if complete else None, "column_sum_max": float(np.abs(centered.sum(0)).max()) if complete else None}
    return {"summary": summary, "pairwise": pairs, "matrices": matrices}


def _native_mash_recovery(rows, internal, patterns, traits, cfg, directions, modules, report):
    """Run the installed original mashr implementation; never silently fall back."""
    import pandas as pd
    from mash_bridge import run_mash
    from mash_sampling_design import sampling_design_audit, MashSamplingDesignError
    if len(traits) < 2:
        raise ValueError("Native mashr requires at least two traits. Use single_trait_eb for one trait.")
    pattern_ids = [p["pattern"] for p in patterns]
    beta = pd.DataFrame(np.nan, index=pattern_ids, columns=traits)
    se = beta.copy()
    for r in rows:
        if r["status"] == "OK":
            beta.loc[r["pattern"], r["trait"]] = r["beta"]
            se.loc[r["pattern"], r["trait"]] = r["se"]
    output = cfg.get("native_output_dir") or tempfile.mkdtemp(prefix="hap_native_mash_")
    native_config = dict(cfg.get("mash", {}))
    from mash_effect_covariance import validate_effect_error_correlation
    provided = validate_effect_error_correlation(native_config.get("effect_error_correlation"), pattern_ids, traits)
    from pathlib import Path
    import json
    try:
        sampling_design = sampling_design_audit(rows, internal, traits, native_config)
    except MashSamplingDesignError as error:
        Path(output).mkdir(parents=True, exist_ok=True)
        Path(output, "sampling_design.json").write_text(json.dumps(error.audit, ensure_ascii=False, indent=2), encoding="utf-8")
        raise
    delta = cfg.get("delta", 0)
    native_config.update(deltas={t: float(delta.get(t, 0) if isinstance(delta, dict) else delta) for t in traits}, credible_mass=float(cfg.get("credible_mass", .9)))
    report(79, "Fitting native mashr with supplied effect-specific error correlations" if provided is not None
           else "Fitting native mashr with SIMPLE and EM error-correlation settings")
    fitted = run_mash(beta, se, output, trait_direction=directions, config=native_config)
    fitted["receipt"]["sampling_design"] = sampling_design
    Path(output, "sampling_design.json").write_text(json.dumps(sampling_design, ensure_ascii=False, indent=2), encoding="utf-8")
    em_diagnostics = fitted["receipt"].get("em_diagnostics", {})
    em_converged = em_diagnostics.get("converged")
    byid = defaultdict(list)
    components = []
    rowlookup = {r["id"]: r for r in rows}
    for mr in fitted["rows"]:
        pid = f"{mr['Pattern']}::{mr['Trait']}"
        if pid not in rowlookup or rowlookup[pid]["status"] != "OK":
            continue
        byid[pid].append(mr)
        rr = rowlookup[pid]
        components.append({"id": f"{pid}::{mr['Model']}", "posterior_id": pid, "pattern": mr["Pattern"], "trait": mr["Trait"], "hap": rr["hap"], "members": rr["members"], "model": mr["Model"], "direction": rr["favorable_direction"], "delta": rr["delta"], "point_mass_at_zero": mr["pointmass"], **({"practical_effect": mr["practical_effect"]} if "practical_effect" in mr else {}), **mr["components"]})
    credible_mass = float(cfg.get("credible_mass", .9))
    expected_models=set(fitted["models"])
    for r in rows:
        if r["status"] != "OK":
            continue
        post = byid.get(r["id"], [])
        if {x["Model"] for x in post} != expected_models:
            raise ArithmeticError(f"Native mashr posterior recovery is incomplete for {r['id']}; no ranking was generated.")
        r.update(benefit_mean=min(p["benefit_mean"] for p in post), benefit_q05=min(p["benefit_q05"] for p in post), benefit_q95=max(p["benefit_q95"] for p in post), risk=max(p["risk"] for p in post), prob_benefit_gt_delta=min(p["prob_benefit_gt_delta"] if "prob_benefit_gt_delta" in p else 1-p["risk"] for p in post), lfsr=max(p["lfsr"] for p in post), posterior_sd=None, point_mass_at_zero=None, posterior_status="NATIVE_MASH_SIMPLE_EM_REPLAY_VERIFIED", credible_mass=credible_mass, credible_lower_probability=(1-credible_mass)/2, credible_upper_probability=(1+credible_mass)/2, model_posteriors=[{"model": p["Model"], **{k:v for k,v in p.items() if k not in ("components", "Pattern", "Trait", "Model")}} for p in post], posterior_summary_scope="min_mean_min_lower_max_upper_max_risk_across_dependent_settings; not_a_third_posterior", loo_max_abs_change=None, loo_direction_stable=None, stability_status="not_checked" if "stability" in modules else "not_requested")
        if provided is not None:
            single=post[0]
            r.update(posterior_sd=single["posterior_sd"],point_mass_at_zero=single["pointmass"],
                     posterior_status="NATIVE_MASH_SUPPLIED_V_REPLAY_VERIFIED",
                     posterior_summary_scope="one_fitted_SUPPLIED_V_posterior; no_SIMPLE_EM_sensitivity_envelope")
        means = [p["benefit_mean"] for p in post]
        r["estimated_direction"] = "favorable" if min(means)>0 else "unfavorable" if max(means)<0 else "settings_disagree_or_zero"
        r["native_em_converged"] = em_converged
        r["sampling_design_status"] = sampling_design["status"]
        r["common_error_correlation_is_approximation"] = provided is None and not sampling_design["compatible_for_common_v"]
        r["measurement_error_model"] = "supplied_effect_specific_correlation" if provided is not None else "estimated_common_correlation"
        r["native_em_termination"] = em_diagnostics.get("termination", "not_recorded")
        if provided is None and em_converged is False:
            r["posterior_status"] = "NATIVE_MASH_REPLAY_VERIFIED_EM_NOT_CONVERGED"
        elif provided is None and em_converged is None:
            r["posterior_status"] = "NATIVE_MASH_REPLAY_VERIFIED_EM_CONVERGENCE_UNRESOLVED"
    for ti, t in enumerate(traits):
        valid = [r for r in rows if r["trait"] == t and r["status"] == "OK"]
        for r, q in zip(valid, _bh([r["p_value"] for r in valid])):
            r["q_value"] = q
        ordered = sorted(valid, key=lambda r: (-r["benefit_mean"], r["pattern"]))
        last, rank = None, 0
        for i, r in enumerate(ordered, 1):
            if last is None or not math.isclose(r["benefit_mean"], last, rel_tol=1e-12, abs_tol=0.0):
                rank = i
            r["rank"], last = rank, r["benefit_mean"]
            r["rank_scope"] = "within_trait_unique_patterns_by_SUPPLIED_V_favorable_mean" if provided is not None else "within_trait_unique_patterns_by_min_SIMPLE_EM_favorable_mean"
        if "stability" in modules:
            top = int(cfg.get("stability_top_n", 100))
            for r in ordered if top <= 0 else ordered[:top]:
                ref = internal[r["id"]]
                full, deleted, good, deletion_status = fixed_covariance_loo(ref["ctx"], ref["x"], return_numeric_status=True)
                ref["loo"] = (full, deleted, good, deletion_status)
                r['loo_numeric_unavailable_n']=int(np.count_nonzero(deletion_status=='deletion_effect_or_change_outside_numeric_range'))
                diff = deleted-full
                r.update(loo_max_abs_change=float(np.nanmax(np.abs(diff))) if good.any() else None, loo_direction_stable=bool(np.all(np.sign(deleted[good]) == np.sign(full))) if good.all() else None, loo_tested_n=int(good.sum()), loo_failed_n=int((~good).sum()), stability_status="checked_all_material_deletions" if good.all() else "deletion_nonestimable", loo_scope="original_adjusted_beta_fixed_covariance_shape; mash_prior_not_refitted")
                if good.any():
                    r["loo_most_influential_sample"] = ref["sample_ids"][int(np.nanargmax(np.abs(diff))) ]
            _pareto([r for r in valid if r["loo_max_abs_change"] is not None and r["loo_failed_n"] == 0])
            _pareto([r for r in valid if r["loo_max_abs_change"] is None or r.get("loo_failed_n", 0) > 0])
        else:
            _pareto(valid)
        report(84 + 7*(ti+1)/len(traits), f"Summarized native mashr ranks and stability for {t}")
    return components, {"native_mash": {"converged": None, "convergence_scope": "mashr_mixture_optimizer_flag_not_exposed; exact_posterior_replay_does_not_certify_all_optimization", "error_covariance_em_converged": em_converged, "receipt": fitted["receipt"], "output_dir": output, "fit_backend": "mashr", "models": fitted["models"]}}


CORE_MODULES = frozenset({'association', 'stability', 'subgroup', 'og', 'response', 'coverage',
                          'carriers', 'tradeoff', 'annotation', 'subgroup_signal'})


CORE_CONFIGURATION_KEYS = frozenset({'bayes_backend', 'credible_mass', 'reference_confidence_level', 'reference_interval_scope', 'fixed_effect_interval_mode', 'delta', 'direction', 'directions',
               'eb_grid_size', 'eb_max_iter', 'eb_tol', 'eb_mixture_prior', 'eb_null_weight', 'eb_se_adjustment', 'summary_alpha',
               'prior_sd_grid', 'mash',
               'min_carriers', 'modules', 'native_output_dir', 'response_scale',
               'robustness', 'stability_top_n', 'effect_pipeline', 'direction_review',
               'min_group_n', 'subgroup_shrinkage_fractions', 'subgroup_signal_scale',
               'support_probability', 'traits_commensurate', 'name',
               'capabilities', 'mandatory_steps', 'trait_domain'})


def validate_config(config=None, dataset=None):
    """Validate shared core settings without fitting, I/O, or implicit rounding.

    Returns a separate effective configuration. The CLI/web replay still stores
    the original request; nested methods retain their own configuration checks.
    Absence preserves each documented default. A non-positive integer stability
    limit retains the existing explicit request to check all candidates.
    """
    import copy
    from numeric_json import finite_scalar
    if config is None:
        config = {}
    if not isinstance(config, dict):
        raise ValueError('Analysis config must be an object')
    cfg = copy.deepcopy(config)
    allowed = CORE_CONFIGURATION_KEYS
    if set(cfg) - allowed:
        raise ValueError('Unknown core analysis config keys: ' + ', '.join(sorted(str(k) for k in set(cfg)-allowed)))
    def scalar(key):
        return finite_scalar(cfg[key], key)
    def integer(key, minimum=None, maximum=None):
        raw = cfg[key]
        if isinstance(raw, (int, np.integer)) and not isinstance(raw, (bool, np.bool_)):
            value = int(raw)
        elif isinstance(raw, str):
            from fractions import Fraction
            scalar(key)  # bounded grammar, exponent and representability checks
            value = Fraction(raw.strip())
        else:
            value = scalar(key)
        if value != math.trunc(value) or (minimum is not None and value < minimum) or (maximum is not None and value > maximum):
            raise ValueError(f'{key} must be an integer' + (f' >= {minimum}' if minimum is not None else '') + (f' <= {maximum}' if maximum is not None else ''))
        cfg[key] = int(value)
    for key, low, high in [('min_carriers', 1, None), ('stability_top_n', None, None),
                           ('eb_grid_size', 8, 100), ('eb_max_iter', 1, None)]:
        if key in cfg:
            integer(key, low, high)
    if 'eb_tol' in cfg:
        cfg['eb_tol'] = scalar('eb_tol')
        if cfg['eb_tol'] <= 0:
            raise ValueError('eb_tol must be a finite positive numerical convergence tolerance')
    if 'summary_alpha' in cfg:
        cfg['summary_alpha'] = scalar('summary_alpha')
        if not 0 < cfg['summary_alpha'] < 1:
            raise ValueError('summary_alpha must lie strictly between 0 and 1')
    if 'eb_null_weight' in cfg:
        cfg['eb_null_weight'] = scalar('eb_null_weight')
    if 'eb_mixture_prior' in cfg or 'eb_null_weight' in cfg:
        _eb_mixture_prior(cfg)
    if 'eb_se_adjustment' in cfg:
        _eb_se_adjustment(cfg)
    if 'credible_mass' in cfg:
        cfg['credible_mass'] = scalar('credible_mass')
        if not .5 < cfg['credible_mass'] < 1:
            raise ValueError('credible_mass must lie strictly between 0.5 and 1')
    if 'reference_confidence_level' in cfg:
        cfg['reference_confidence_level'] = scalar('reference_confidence_level')
        if not 0 < cfg['reference_confidence_level'] < 1:
            raise ValueError('reference_confidence_level must lie strictly between 0 and 1')
    if cfg.get('reference_interval_scope', 'pointwise') not in ('pointwise', 'within_trait', 'whole_analysis'):
        raise ValueError('reference_interval_scope must be pointwise, within_trait or whole_analysis')
    if cfg.get('fixed_effect_interval_mode', 'off') not in ('off', 'centered', 'hull'):
        raise ValueError('fixed_effect_interval_mode must be off, centered or hull')
    if 'bayes_backend' in cfg and cfg['bayes_backend'] not in ('single_trait_eb', 'mashr'):
        raise ValueError('bayes_backend must be single_trait_eb or mashr')
    if 'modules' in cfg:
        modules = cfg['modules']
        if not isinstance(modules, (list, tuple)) or any(not isinstance(m, str) or m not in CORE_MODULES for m in modules):
            raise ValueError('modules must be an array of registered core/supplement module names')
        if len(set(modules)) != len(modules):
            raise ValueError('modules must not contain duplicate names')
        cfg['modules'] = list(modules)
    traits = None
    if dataset is not None and not isinstance(dataset, dict):
        raise ValueError('dataset must be an object when supplied')
    if isinstance(dataset, dict) and 'trait_names' in dataset:
        names = dataset['trait_names']
        if not isinstance(names, (list, tuple)) or not names or any(not isinstance(t, str) or not t.strip() for t in names) or len(set(names)) != len(names):
            raise ValueError('trait_names must be a nonempty array of unique, nonblank string identifiers')
        traits = set(names)
    for key in ('response_scale', 'subgroup_signal_scale'):
        if key in cfg and cfg[key] not in ('standardized', 'raw'):
            raise ValueError(key + ' must be standardized or raw')
    if 'traits_commensurate' in cfg and type(cfg['traits_commensurate']) is not bool:
        raise ValueError('traits_commensurate must be Boolean')
    if 'support_probability' in cfg:
        cfg['support_probability'] = scalar('support_probability')
        if not .5 < cfg['support_probability'] < 1:
            raise ValueError('support_probability must lie strictly between 0.5 and 1')
    if 'subgroup_shrinkage_fractions' in cfg:
        fractions = cfg['subgroup_shrinkage_fractions']
        if not isinstance(fractions, (list, tuple, np.ndarray)) or np.ndim(fractions) != 1 or not len(fractions):
            raise ValueError('subgroup_shrinkage_fractions must be a nonempty array of fractions in [0,1]')
        cfg['subgroup_shrinkage_fractions'] = [finite_scalar(v, 'subgroup_shrinkage_fractions') for v in fractions]
        if any(v < 0 or v > 1 for v in cfg['subgroup_shrinkage_fractions']):
            raise ValueError('subgroup_shrinkage_fractions must contain fractions in [0,1]')
    if 'subgroup_signal' in cfg.get('modules', []) and cfg.get('subgroup_signal_scale') == 'raw' and not cfg.get('traits_commensurate', False):
        raise ValueError('Raw subgroup double centering requires traits_commensurate=true')
    if 'trait_domain' in cfg and cfg['trait_domain'] not in ('general', 'disease'):
        raise ValueError('trait_domain must be general or disease')
    if 'direction' in cfg and cfg['direction'] not in ('lower', 'higher'):
        raise ValueError('direction must be lower or higher')
    if 'directions' in cfg:
        directions = cfg['directions']
        if not isinstance(directions, dict) or any(not isinstance(t, str) or d not in ('lower', 'higher') for t, d in directions.items()):
            raise ValueError('directions must map trait names to lower or higher')
        if traits is not None and set(directions) - traits:
            raise ValueError('directions contains unknown trait names: ' + ', '.join(sorted(set(directions)-traits)))
    if 'delta' in cfg:
        if isinstance(cfg['delta'], dict):
            if any(not isinstance(t, str) for t in cfg['delta']):
                raise ValueError('delta keys must be trait names')
            if traits is not None and set(cfg['delta']) - traits:
                raise ValueError('delta contains unknown trait names: ' + ', '.join(sorted(set(cfg['delta'])-traits)))
            cfg['delta'] = {t: finite_scalar(v, 'delta['+t+']') for t,v in cfg['delta'].items()}
            values = cfg['delta'].values()
        else:
            cfg['delta'] = scalar('delta')
            values = [cfg['delta']]
        if any(v < 0 for v in values):
            raise ValueError('delta must be finite and nonnegative in effect units')
    if 'mash' in cfg:
        if not isinstance(cfg['mash'], dict):
            raise ValueError('mash must be a configuration object')
        shadowed = set(cfg['mash']) & {'delta', 'deltas', 'credible_mass'}
        if shadowed:
            raise ValueError('Core effect analysis uses top-level delta and credible_mass; remove shadowed mash settings: ' + ', '.join(sorted(shadowed)))
        from mash_configuration import validate_config as validate_mash_config
        cfg['mash'] = validate_mash_config(cfg['mash'])
    return cfg


@lru_cache(maxsize=512)
def _raw_reference_critical(df, confidence_level, family_size=1):
    """Use central mass for a single target and allocated tails for a larger family."""
    if family_size > 1:
        tail = ((1. - confidence_level) / 2.) / family_size
        # Construct the upper-tail inverse directly: 1 - tail can round to 1.
        return float(stats.t.isf(tail, df)) if tail > 0 else None
    if df == 1:
        return (math.tan(confidence_level*(math.pi/2)) if confidence_level <= .5
                else 1./math.tan((1.-confidence_level)*(math.pi/2)))
    if df == 2:
        return math.sqrt(2.)*confidence_level/math.sqrt((1.-confidence_level)*(1.+confidence_level))
    # For wider central probabilities the direct upper-tail input causes less
    # than about 1e-12 relative rounding error in the central probability.
    if confidence_level >= math.ulp(1.)**.25:
        return float(stats.t.isf((1.-confidence_level)/2., df))
    # Near the origin q = c/(2 f(0)) + O((1 + 1/df) q^3).
    # Multiplying c by the inverse slope also preserves subnormal c.
    density = float(stats.t.pdf(0., df))
    if density > 0 and math.isfinite(density):
        linear = confidence_level * (.5 / density)
        if max(linear, linear / math.sqrt(df)) < math.sqrt(math.ulp(1.))/2:
            return linear
    # For positive q the central mass is I_z(1/2,df/2), z=q^2/(df+q^2).
    from scipy.special import betaincinv
    z = float(betaincinv(.5, .5*df, confidence_level))
    if 0 < z < 1:
        return math.sqrt(df)*math.sqrt(z)/math.sqrt(1.-z)
    tail = (1.-confidence_level)/2.
    return float(stats.t.isf(tail, df)) if tail < .5 else None


def _raw_reference_interval(beta, se, df, confidence_level, covariance_estimated=False, *, family_size=1):
    """Raw-coefficient pointwise t reference; separate from the EB posterior.

    For fixed admitted design and iid homoscedastic Gaussian errors, the
    coefficient noise is independent of the possibly noncentral full-marker
    residual sum of squares. Its interval is conservative for the projection
    of an arbitrary fixed conditional mean, exact when that mean is in the
    marker-model span. Estimated covariance shapes do not carry this result.
    """
    from fractions import Fraction
    if (not all(math.isfinite(float(v)) for v in (beta,se,df,confidence_level))
            or se <= 0 or df <= 0 or not 0 < confidence_level < 1):
        raise ValueError('Raw reference interval requires finite beta, positive SE/df and confidence level in (0,1)')
    critical = _raw_reference_critical(float(df), float(confidence_level), family_size)
    def endpoint(value, outward):
        if not value:
            return {'value':0., 'numeric_status':'exact_zero', 'sign':0, 'log_abs':None}
        try:
            result = float(value)
        except OverflowError:
            result = math.inf if value > 0 else -math.inf
        if family_size > 1 and math.isfinite(result) and result != 0.:
            if (outward < 0 and result > value) or (outward > 0 and result < value):
                result = math.nextafter(result, outward)
        state = ('above_binary64_range' if not math.isfinite(result)
                 else 'below_binary64_range' if result == 0 else 'representable')
        return {'value':result if state == 'representable' else None,
                'numeric_status':state, 'sign':1 if value > 0 else -1,
                'log_abs':math.log(abs(result)) if state == 'representable' else math.log(abs(value.numerator))-math.log(value.denominator)}
    reason = None
    if critical is None or not math.isfinite(critical) or critical <= 0:
        reason = 'critical_quantile_not_resolved_in_binary64'
        lower = {'value':None,'numeric_status':reason,'sign':None,'log_abs':None}
        upper = dict(lower)
        critical = None
    else:
        center = Fraction.from_float(float(beta))
        radius = Fraction.from_float(float(critical))*Fraction.from_float(float(se))
        lower, upper = endpoint(center-radius, -math.inf), endpoint(center+radius, math.inf)
        if lower['value'] is not None and lower['value'] == upper['value']:
            reason = 'nonzero_interval_width_below_endpoint_resolution'
            for item in (lower,upper):
                item.update(value=None,numeric_status=reason)
    resolved = all(item['numeric_status'] in {'representable','exact_zero'} for item in (lower,upper))
    status = ('numeric_range_unresolved' if not resolved else
              'computed_plugin_covariance_reference' if covariance_estimated else
              'computed_iid_reference_assumptions_required')
    detail = {'interval_type':'pointwise_frequentist_t_reference',
        'target_definition':'fitted_covariance_weighted_working_mean_projection' if covariance_estimated else 'fixed_admitted_design_covariate_adjusted_mean_projection',
        'coefficient_scale':'original_beta_per_genotype_unit; not_favorable_oriented',
        'covariance_scope':'same_outcome_null_REML_shape_plugin' if covariance_estimated else 'identity_shape_iid_homoscedastic_errors',
        'coverage_scope':'no_exact_coverage_claim_for_estimated_covariance' if covariance_estimated else 'at_least_nominal_under_fixed_design_iid_gaussian; exact_if_mean_in_marker_model_span',
        'assumptions':['Fixed admitted design and outcome-independent sample/missingness selection.',
                       'Gaussian homoscedastic independent errors for the identity-covariance guarantee.',
                       'Pointwise target only; no selection-adjusted or simultaneous coverage.',
                       'Assumptions are required, not empirically verified by the software.'],
        'residual_df':float(df),'critical_value':critical,'confidence_level':float(confidence_level),
        'lower':lower,'upper':upper,
        'posterior_relationship':'raw_sampling_reference_does_not_modify_EB_or_mash_posterior'}
    if reason:
        detail['reason'] = reason
    return {'raw_reference_lower':lower['value'], 'raw_reference_upper':upper['value'],
            'raw_reference_confidence_level':float(confidence_level),
            'raw_reference_status':status,'raw_reference':detail}


def _fixed_effect_interval(row, mode):
    """Smallest enclosing interval in original effect units for the selected geometry."""
    from fractions import Fraction

    prefix = "fixed_effect_interval_"
    fields = {"mode": mode, "confidence_level": row["raw_reference_confidence_level"],
              "lower": None, "upper": None, "center": None, "width_ratio": None,
              "status": "reference_unavailable"}
    status = row.get("raw_reference_status")
    if status in ("computed_iid_reference_assumptions_required", "computed_plugin_covariance_reference"):
        l, u = row.get("raw_reference_lower"), row.get("raw_reference_upper")
        if l is not None and u is not None and math.isfinite(l) and math.isfinite(u) and l < u:
            fields["status"] = "shrinkage_center_unavailable"
            m = row.get("benefit_mean")
            ready = row.get("posterior_status") in ("OK", "NATIVE_MASH_SIMPLE_EM_REPLAY_VERIFIED",
                                                     "NATIVE_MASH_SUPPLIED_V_REPLAY_VERIFIED")
            if ready and m is not None and math.isfinite(m) and row.get("favorable_direction") in ("lower", "higher"):
                if row["favorable_direction"] == "lower":
                    m = -m
                fields["center"] = m
                lower, upper, center = map(Fraction.from_float, map(float, (l, u, m)))
                if mode == "hull":
                    lo, hi = min(lower, center), max(upper, center)
                else:
                    radius = max(center - lower, upper - center)
                    lo, hi = center - radius, center + radius
                # Binary64 endpoints are rounded outwards from the real-valued
                # formula to preserve inclusion even at extreme common offsets.
                try:
                    left, right = float(lo), float(hi)
                    if left > lo:
                        left = math.nextafter(left, -math.inf)
                    if right < hi:
                        right = math.nextafter(right, math.inf)
                except OverflowError:
                    left, right = -math.inf, math.inf
                if math.isfinite(left) and math.isfinite(right):
                    fields.update(lower=left, upper=right, status=status)
                    actual_width = Fraction.from_float(right) - Fraction.from_float(left)
                    try:
                        fields["width_ratio"] = float(actual_width / (upper - lower))
                    except OverflowError:
                        pass  # Both endpoints remain available when the dimensionless ratio overflows.
                else:
                    fields["status"] = "interval_endpoints_outside_binary64"
    return {prefix + key: value for key, value in fields.items()}


def _og_haplotype_effects(expanded):
    """Summarize observed Hap associations under an attached orthogroup assignment."""
    blocks = defaultdict(lambda: defaultdict(list))
    for row in expanded:
        groups = {label.strip() for label in row["og"].split(";") if label.strip()}
        for group in groups:
            blocks[(group, row["trait"])][row["pattern"]].append(row)

    summaries, effects = [], []
    certified = {"OK", "NATIVE_MASH_SIMPLE_EM_REPLAY_VERIFIED", "NATIVE_MASH_SUPPLIED_V_REPLAY_VERIFIED"}
    for (group, trait), patterns in sorted(blocks.items()):
        rows = []
        for pattern, members in sorted(patterns.items()):
            first = members[0]
            available = (first["status"] == "OK" and first.get("posterior_status") in certified
                         and first.get("benefit_mean") is not None and math.isfinite(first["benefit_mean"]))
            entry = {"og": group, "trait": trait, "pattern": pattern,
                     "haplotypes": sorted({m["hap"] for m in members}),
                     "carrier_pattern_member_count": first["member_count"],
                     "effect_unit": first["effect_unit"], "coding": first["coding"],
                     "favorable_direction": first["favorable_direction"], "n": first["n"],
                     "status": first["status"], "posterior_status": first.get("posterior_status"),
                     "used_in_mean_ordering": available,
                     "raw_beta": first.get("beta"), "raw_se": first.get("se"),
                     "raw_reference_lower": first.get("raw_reference_lower"),
                     "raw_reference_upper": first.get("raw_reference_upper"),
                     "raw_reference_confidence_level": first.get("raw_reference_confidence_level"),
                     "favorable_mean": first.get("benefit_mean") if available else None,
                     "favorable_lower": first.get("benefit_q05") if available else None,
                     "favorable_upper": first.get("benefit_q95") if available else None,
                     "posterior_sd": first.get("posterior_sd") if available else None,
                     "credible_mass": first.get("credible_mass") if available else None,
                     "posterior_summary_scope": first.get("posterior_summary_scope", "single_trait_empirical_bayes")}
            rows.append(entry)
        ranked = [r for r in rows if r["used_in_mean_ordering"]]
        high = max((r["favorable_mean"] for r in ranked), default=None)
        top = [r for r in ranked if math.isclose(r["favorable_mean"], high, rel_tol=1e-12, abs_tol=0.0)]
        top_members = sorted({h for r in top for h in r["haplotypes"]})
        unique_top = (len(top) == 1 and top[0]["carrier_pattern_member_count"] == 1)
        effects.extend(rows)
        summaries.append({"og": group, "trait": trait, "hap_count": sum(len(r["haplotypes"]) for r in rows),
                          "pattern_count": len(rows), "rankable_pattern_count": len(ranked),
                          "lowest_favorable_mean": min((r["favorable_mean"] for r in ranked), default=None),
                          "best_benefit_mean": high, "highest_mean_patterns": [r["pattern"] for r in top],
                          "highest_mean_haplotypes": top_members,
                          "best_hap_by_mean": top_members[0] if unique_top else None,
                          "contains_shared_patterns": any(r["carrier_pattern_member_count"] > 1 for r in rows),
                          "scope": "haplotype_effect_summary_by_supplied_orthogroup"})
    return {"schema": "oryvia.orthogroup_haplotype_effects.v2", "summary": summaries,
            "pattern_effects": effects, "group_source": "orthogroup_ids_attached_to_input_haplotypes",
            "comparison_unit": "haplotype_carrier_pattern_by_trait",
            "interval_scope": "individual_pattern_effects_only",
            "pairwise_difference_intervals": "not_estimated_without_joint_contrast_covariance",
            "status": "complete" if any(s["rankable_pattern_count"] for s in summaries) else
                      "no_rankable_effects" if summaries else "annotation_not_available"}


SUMMARY_ALPHA_DEFAULT = 0.05  # software default (convention), not a value from the s-value paper


def svalue_passing_count(lfsr_values, alpha):
    """Largest k with (lfsr_(1) + ... + lfsr_(k)) / k <= alpha, lfsr sorted ascending; exact arithmetic.

    The running mean of ascending values never decreases, so the rows whose s-value is at most
    alpha form a prefix and the prefix length is the count. Inputs are binary64 values; the
    comparison uses their exact rational values.
    """
    from fractions import Fraction
    threshold = Fraction(alpha)
    total = Fraction(0)
    passing = 0
    for k, value in enumerate(sorted(Fraction(float(v)) for v in lfsr_values), 1):
        total += value - threshold
        if total <= 0:
            passing = k
        else:
            break
    return passing


def _adjusted_trait(shared, ti):
    """One trait: adjusted association, single-trait EB prior and posterior rows.

    Reads only `shared` and returns plain data. run_analysis merges the traits in trait order, so the
    result does not depend on how many worker processes computed them.
    """
    Y, UX, D, K, patterns, ids = shared["Y"], shared["UX"], shared["D"], shared["K"], shared["patterns"], shared["ids"]
    traits, directions, default_direction = shared["traits"], shared["directions"], shared["default_direction"]
    coding, min_carriers, modules, backend = shared["coding"], shared["min_carriers"], shared["modules"], shared["backend"]
    cfg, qlow, qhigh, credible_mass = shared["cfg"], shared["qlow"], shared["qhigh"], shared["credible_mass"]
    retain_diagnostic_context, annotation_map = shared["retain_diagnostic_context"], shared["annotation_map"]
    trait = traits[ti]
    null_models, internal, components, prior_out = [], {}, [], None
    sign = -1 if (directions.get(trait, default_direction) if isinstance(directions, dict) else default_direction) == "lower" else 1
    delta = _delta_value(shared["delta_cfg"], trait)
    masks = defaultdict(list)
    for pi in range(len(patterns)):
        mask = np.isfinite(Y[:, ti]) & np.isfinite(UX[:, pi])
        masks[mask.tobytes()].append(pi)
    trait_rows = []
    for maskkey, indexes in masks.items():
        mask = np.frombuffer(maskkey, dtype=np.bool_).copy()
        sy, sd, sx = Y[mask, ti], D[mask], UX[mask][:, indexes]
        try:
            ctx = _covariance_context(sy, sd, K[np.ix_(mask, mask)] if K is not None else None)
            beta, se, info, estimable, scan_status = _scan_context(ctx, sx, return_numeric_status=True)
            model_status = "OK"
            null_models.append({"trait": trait, "n": int(mask.sum()), "mask_sha256": hashlib.sha256(maskkey).hexdigest(), "h2_null": ctx["h2"], "boundary": ctx["boundary"], "pattern_count": len(indexes), "variance_fit": ctx["variance_fit"], "response_scale": ctx["response_scale"], "response_center": ctx["response_center"], "rss0": ctx["rss0"], "rss0_work": ctx["rss0_work"], "log_rss0": ctx["log_rss0"], "rss0_numeric_status": ctx["rss0_numeric_status"]})
        except (ValueError, np.linalg.LinAlgError) as exc:
            ctx, model_status = None, str(exc)
        for j, pi in enumerate(indexes):
            pat = patterns[pi]
            x = sx[:, j]
            levels, count = np.unique(x, return_counts=True)
            minor = int(count.min()) if len(count) > 1 else 0
            status = model_status
            if len(sy) == 0:
                status = "no_observed_samples"
            elif len(levels) < 2:
                status = "constant_haplotype_in_observed_samples"
            elif minor < min_carriers:
                status = "below_minimum_genotype_group_count"
            elif ctx is not None and not estimable[j]:
                status = scan_status[j]
            pid = f"{pat['pattern']}::{trait}"
            row = {"id": pid, "trait": trait, "pattern": pat["pattern"], "hap": pat["members"][0], "members": pat["members"], "member_count": len(pat["members"]), "identity": "single_member" if len(pat["members"]) == 1 else "shared_carrier_pattern", "status": status, "n": int(len(sy)), "carriers": int(np.sum(x > 0)), "noncarriers": int(np.sum(x == 0)), "minimum_observed_genotype_count": minor, "coding": coding, "effect_unit": "per additional dosage unit" if coding == "dosage" else "carrier (1) versus non-carrier (0)", "favorable_direction": "lower" if sign == -1 else "higher", "delta": delta, "beta": None, "se": None, "p_value": None, "q_value": None, "benefit_mean": None, "benefit_q05": None, "benefit_q95": None, "risk": None, "lfsr": None, "rank": None, "pareto_layer": None, "loo_max_abs_change": None, "loo_direction_stable": None, "stability_status": "not_requested" if "stability" not in modules else "not_checked"}
            row["og"] = ";".join(sorted({g for h in pat["members"] for g in _annotation_og(annotation_map, h).split(";") if g}))
            if coding == "categorical":
                row["effect_unit"] = "observed category versus all other observed categories at this locus (one-vs-rest)"
            if status == "OK":
                row.update(beta=float(beta[j]), se=float(se[j]), residual_df=ctx["df"], information=float(info[j]))
                row.update(_student_reference_probability(row['beta'], row['se'], ctx['df']))
                row["summary_likelihood"] = "normal_fixed_estimated_se; finite_residual_df_not_integrated"
                if "stability" in modules or retain_diagnostic_context or backend == "mashr":
                    internal[pid] = {"ctx": ctx, "x": x, "sample_ids": np.array(ids)[mask].tolist(), "sign": sign}
            trait_rows.append(row)
    valid = [r for r in trait_rows if r["status"] == "OK"]
    if valid and backend == "single_trait_eb":
        se_eb = _eb_standard_errors(valid, cfg)
        postw, postmu, postsd, prior, log_weights = _mixture_fit(
            [r["beta"] for r in valid], se_eb, cfg, return_log_weights=True)
        trait_se = _eb_se_summary(valid, cfg)
        prior.setdefault("assumptions", {})["standard_errors_fixed"] = trait_se["statement"]
        prior_out = prior
        qvals = _bh([r["p_value"] for r in valid])
        for j, r in enumerate(valid):
            w, m, s = postw[j], sign * postmu[j], postsd[j]
            logw = log_weights[j]
            continuous_prior = np.any((prior["pi"] > 0) & (s > 0))
            if prior["converged"]:
                positive, negative = normal_repeat_positive_probability(
                    w, m, s, se_eb[j], return_complement=True, return_log=True, log_weights=logw)
                r.update(_posterior_probability_fields("prob_repeat_favorable_same_se", positive, True))
                r.update(_posterior_probability_fields("prob_repeat_unfavorable_same_se", negative, True))
            else:
                r["prob_repeat_favorable_same_se"] = r["prob_repeat_unfavorable_same_se"] = None
            offsets = m-m[0]
            offset_mean = float(w @ offsets)
            mean = float(m[0]+offset_mean)
            root_weights = np.sqrt(w)
            posterior_sd = float(linalg.norm(np.r_[root_weights*s, root_weights*(offsets-offset_mean)]))
            log_risk = gaussian_mixture_log_tail(delta, w, m, s, log_weights=logw)
            log_benefit = gaussian_mixture_log_tail(delta, w, m, s, upper=True, inclusive=False, log_weights=logw)
            log_le0 = log_risk if delta == 0 else gaussian_mixture_log_tail(0., w, m, s, log_weights=logw)
            log_ge0 = gaussian_mixture_log_tail(0., w, m, s, upper=True, log_weights=logw)
            # The only discrete prior component is located at zero, and delta >= 0.
            r.update(_posterior_probability_fields("risk", log_risk, True))
            r.update(_posterior_probability_fields("prob_benefit_gt_delta", log_benefit, continuous_prior))
            r.update(_posterior_probability_fields("lfsr", min(log_le0, log_ge0), True))
            r.update(q_value=qvals[j], benefit_mean=mean, benefit_q05=mixture_quantile(qlow, w, m, s), benefit_q95=mixture_quantile(qlow, w, m, s, upper_tail=True), credible_mass=credible_mass, credible_lower_probability=qlow, credible_upper_probability=qhigh, credible_upper_tail_probability=qlow, posterior_sd=posterior_sd, point_mass_at_zero=float(w[s == 0].sum()), estimated_direction="favorable" if mean > 0 else "unfavorable" if mean < 0 else "zero", posterior_status="OK" if prior["converged"] else "OPTIMIZER_NOT_CONVERGED")
            atom = (s == 0) & (m == 0)
            log_point_mass = float(special.logsumexp(logw[atom])) if atom.any() else -math.inf
            r.update(_posterior_probability_fields("point_mass_at_zero", log_point_mass,
                                                   np.any((prior["pi"] > 0) & atom)))
            components.append({"id": r["id"], "trait": trait, "pattern": r["pattern"], "hap": r["hap"], "members": r["members"], "weights": w, "means": m, "sds": s, "point_mass_at_zero": r["point_mass_at_zero"], "direction": r["favorable_direction"], "delta": delta})
            if np.any((w < np.finfo(float).tiny) & np.isfinite(logw)):
                components[-1]["log_weights"] = [float(v) if math.isfinite(v) else None for v in logw]
        order = sorted(valid, key=lambda r: (-r["benefit_mean"], r["pattern"]))
        previous, dense_rank = None, 0
        for ordinal, r in enumerate(order, 1):
            if previous is None or not math.isclose(r["benefit_mean"], previous, rel_tol=1e-12, abs_tol=0.0):
                dense_rank = ordinal
            r["rank"] = dense_rank
            r["rank_scope"] = "within_trait_unique_carrier_patterns_by_posterior_favorable_mean"
            previous = r["benefit_mean"]
        if "stability" in modules:
            top = int(cfg.get("stability_top_n", 100))
            selected = order if top <= 0 else order[:top]
            for r in selected:
                ref = internal[r["id"]]
                full, deleted, good, deletion_status = fixed_covariance_loo(ref["ctx"], ref["x"], return_numeric_status=True)
                ref["loo"] = (full, deleted, good, deletion_status)
                r['loo_numeric_unavailable_n']=int(np.count_nonzero(deletion_status=='deletion_effect_or_change_outside_numeric_range'))
                diff = deleted - full
                r.update(loo_max_abs_change=float(np.nanmax(np.abs(diff))) if good.any() else None, loo_direction_stable=bool(np.all(np.sign(deleted[good]) == np.sign(full))) if good.all() else None, loo_tested_n=int(good.sum()), loo_failed_n=int((~good).sum()), stability_status="checked_all_material_deletions" if good.all() else "deletion_nonestimable", loo_scope="original_adjusted_beta_fixed_covariance_shape; EB_prior_not_refitted")
                if good.any():
                    worst = int(np.nanargmax(np.abs(diff)))
                    r["loo_most_influential_sample"] = ref["sample_ids"][worst]
            _pareto([r for r in valid if r["loo_max_abs_change"] is not None and r["loo_failed_n"] == 0])
            _pareto([r for r in valid if r["loo_max_abs_change"] is None or r.get("loo_failed_n", 0) > 0])
        else:
            _pareto(valid)
    return {"trait_rows": trait_rows, "null_models": null_models, "internal": internal,
            "components": components, "prior": prior_out}


_SHARED = None


def _adjusted_trait_start(shared):
    """Process initializer: keeps the read-only inputs for the jobs of this process."""
    global _SHARED
    _SHARED = shared


def _adjusted_trait_task(ti):
    return _adjusted_trait(_SHARED, ti)


def _delta_value(delta_cfg, trait):
    v = float(delta_cfg.get(trait, 0) if isinstance(delta_cfg, dict) else delta_cfg)
    if not np.isfinite(v) or v < 0:
        raise ValueError("The favourable-effect threshold delta must be finite and non-negative; it can be set per trait.")
    return v


def _annotation_og(annotation_map, hap):
    a = annotation_map.get(hap, {})
    return ";".join(annotation_labels(a))


def run_analysis(dataset: dict, config: dict | None = None, progress=None, workers: int = 1) -> dict:
    cfg = validate_config(config, dataset)
    from association_robustness import resolve_config
    robustness_config=resolve_config(cfg.get('robustness'))
    backend = cfg.get("bayes_backend", "single_trait_eb")
    if backend not in ("single_trait_eb", "mashr"):
        raise ValueError("bayes_backend must be single_trait_eb or mashr.")
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a whole number of at least 1.")
    start = time.time()
    def report(percent, message):
        if progress:
            try:
                progress(percent, message)
            except TypeError:
                progress({"percent": percent, "message": message})
    report(1, "Checking matrix dimensions and sample counts")
    Y = _matrix(dataset["Y"], "Y")
    n, nt = Y.shape
    cohort_budget = dense_cohort_budget(n)
    X = _matrix(dataset["X"], "X", n)
    nh = X.shape[1]
    if n < 5 or not nt or not nh:
        raise ValueError("At least five samples, one trait and one haplotype column are required.")
    ids = list(dataset.get("sample_ids", dataset.get("ids", [])))
    traits, haps = list(dataset["trait_names"]), list(dataset["hap_names"])
    if len(ids) != n or len(set(ids)) != n or len(traits) != nt or len(haps) != nh or len(set(haps)) != nh or len(set(traits)) != nt:
        raise ValueError("Sample, trait and haplotype identifiers must be unique and match the matrix dimensions.")
    finiteX = X[np.isfinite(X)]
    if not np.isin(finiteX, [0, 1, 2]).all():
        raise ValueError("The genotype matrix accepts 0/1 carrier indicators or 0/1/2 dosages. Use covariates for continuous predictors.")
    coding = dataset.get("encoding", {}).get("mode") or ("dosage" if np.any(finiteX == 2) else "binary")
    if coding not in ("binary", "dosage", "categorical"):
        raise ValueError("Unknown genotype encoding.")
    if coding == "binary" and np.any(finiteX == 2):
        raise ValueError("Binary encoding does not accept 2. Select dosage explicitly for allele counts.")
    if coding == "categorical" and np.any(finiteX == 2):
        raise ValueError("categorical core input requires one-vs-rest 0/1 indicator columns; "
                         "for original category labels, set input_options.hap_encoding=categorical "
                         "on the input request so the adapter encodes them. A/C/G/T and integer category labels "
                         "are supported. Do not regress on unexpanded 0/1/2 category labels as dosages.")
    D, dropped_constant = _design(dataset.get("C", dataset.get("covariates")), n)
    K, kinship_receipt = _kinship(dataset.get("K", dataset.get("kinship")), n)
    modules = set(cfg.get("modules", ["association", "stability", "subgroup", "og", "response", "coverage"]))
    retain_diagnostic_context = robustness_config['enabled'] and (any(robustness_config[key] for key in ('material_deletion', 'hc3', 'ovb')) or robustness_config['bootstrap']['enabled'])
    directions = cfg.get("directions", {})
    default_direction = cfg.get("direction", "lower")
    for t in traits:
        direction = directions.get(t, default_direction) if isinstance(directions, dict) else default_direction
        if direction not in ("lower", "higher"):
            raise ValueError(f"The favorable direction for {t} must be lower or higher.")
    delta_cfg = cfg.get("delta", 0)
    def delta_for(t):
        v = float(delta_cfg.get(t, 0) if isinstance(delta_cfg, dict) else delta_cfg)
        if not np.isfinite(v) or v < 0:
            raise ValueError("The practical-effect threshold delta must be finite and nonnegative. It can be specified per trait.")
        return v
    min_carriers = int(cfg.get("min_carriers", 3))
    if min_carriers < 1:
        raise ValueError("min_carriers must be at least 1.")
    credible_mass = float(cfg.get("credible_mass", .9))
    if not .5 < credible_mass < 1:
        raise ValueError("credible_mass must be strictly between 0.5 and 1.")
    qlow, qhigh = (1 - credible_mass) / 2, (1 + credible_mass) / 2
    # Deduplicate exact columns including identical missingness before EB.
    patterns = _carrier_patterns(X,haps)
    UX = X[:, [p["representative_index"] for p in patterns]]
    annotations = dataset.get("annotations", []) or []
    if isinstance(annotations, dict):
        annotations = [{"hap": k, **(v if isinstance(v, dict) else {"og": v})} for k, v in annotations.items()]
    annotation_map = {str(a.get("hap", a.get("Hap", a.get("hap_id", "")))): a for a in annotations}
    def annotation_og(hap):
        a = annotation_map.get(hap, {})
        return ";".join(annotation_labels(a))
    unique_rows, internal, components, priors, null_models = [], {}, [], {}, []
    report(5, f"Fitting associations: {nh} genotype columns form {len(patterns)} distinct patterns")
    shared = {"Y": Y, "UX": UX, "D": D, "K": K, "patterns": patterns, "ids": ids, "traits": traits,
              "directions": directions, "default_direction": default_direction, "delta_cfg": delta_cfg,
              "min_carriers": min_carriers, "coding": coding, "modules": modules, "backend": backend,
              "cfg": cfg, "qlow": qlow, "qhigh": qhigh, "credible_mass": credible_mass,
              "retain_diagnostic_context": retain_diagnostic_context, "annotation_map": annotation_map}
    for ti, part in enumerate(ordered_results(_adjusted_trait_task, range(nt), workers,
                                              _adjusted_trait_start, (shared,))):
        trait = traits[ti]
        unique_rows.extend(part["trait_rows"])
        null_models.extend(part["null_models"])
        internal.update(part["internal"])
        components.extend(part["components"])
        if part["prior"] is not None:
            priors[trait] = part["prior"]
        stage = ("and fitted the single-trait posterior" if backend == "single_trait_eb"
                 else "for the joint multi-trait posterior")
        report(10 + 68 * (ti + 1) / nt, f"Estimated adjusted effects for {trait} {stage}")
    if backend == "mashr":
        direction_map = {t: (directions.get(t, default_direction) if isinstance(directions, dict) else default_direction) for t in traits}
        components, priors = _native_mash_recovery(unique_rows, internal, patterns, traits, cfg, direction_map, modules, report)
    reference_level = float(cfg.get('reference_confidence_level', .95))
    fixed_interval_mode = cfg.get('fixed_effect_interval_mode', 'off')
    interval_scope = cfg.get('reference_interval_scope', 'pointwise')
    family_size = len(patterns) * (len(traits) if interval_scope == 'whole_analysis' else 1)
    for row in unique_rows:
        if row['status'] == 'OK':
            row.update(_raw_reference_interval(row['beta'],row['se'],row['residual_df'],reference_level,K is not None))
        else:
            row.update(raw_reference_lower=None,raw_reference_upper=None,
                       raw_reference_confidence_level=reference_level,raw_reference_status='not_estimated',
                       raw_reference={'reason':row['status'],'posterior_relationship':'no_fabricated_interval_for_unestimable_raw_effect'})
        if fixed_interval_mode != 'off':
            row.update(_fixed_effect_interval(row, fixed_interval_mode))
        if interval_scope != 'pointwise':
            reference = (_raw_reference_interval(row['beta'], row['se'], row['residual_df'],
                         reference_level, K is not None, family_size=family_size)
                         if row['status'] == 'OK' and family_size > 1 else row)
            row['simultaneous_reference_lower'] = reference['raw_reference_lower']
            row['simultaneous_reference_upper'] = reference['raw_reference_upper']
            row['simultaneous_reference_status'] = reference['raw_reference_status']
            row['simultaneous_reference_scope'] = interval_scope
            row['simultaneous_reference_family_size'] = family_size
            row['simultaneous_reference_confidence_level'] = reference_level
            if fixed_interval_mode != 'off':
                family_interval = _fixed_effect_interval({**row, **reference}, fixed_interval_mode)
                row.update({'simultaneous_' + key: value for key, value in family_interval.items()})
    multiplicity = _planned_pattern_multiplicity(unique_rows, traits, patterns)
    # First-screen summary per trait (list-level statement, Stephens 2017): the s-value of
    # a list is the running mean of its lfsr values, sorted ascending. The count is the
    # largest list whose mean lfsr is at most summary_alpha. Family = estimable rows.
    alpha = cfg.get('summary_alpha', SUMMARY_ALPHA_DEFAULT)
    trait_summary = []
    for family in multiplicity.get('families', []):
        trait_rows = [r for r in unique_rows if r.get('trait') == family['trait']]
        lfsr_values = [r['lfsr'] for r in trait_rows if r.get('lfsr') is not None]
        trait_summary.append({'trait': family['trait'], 'criterion': 'svalue', 'alpha': alpha,
                              'family_n': len(lfsr_values), 'passing_n': svalue_passing_count(lfsr_values, alpha),
                              'non_estimable_n': len(trait_rows) - len(lfsr_values),
                              'planned_pattern_count': family['planned_pattern_count'],
                              'raw_test_available': family['available_raw_test_count']})
    if isinstance(multiplicity, dict):
        multiplicity['trait_summary'] = trait_summary
    robustness = _native_robustness(dataset, unique_rows, internal, traits, cfg, modules, priors, robustness_config,
                                  [('Y',Y),('X',X),('design',D),('kinship',K)])
    # Pattern rows are the inference unit; expanded Hap rows retain same ranks.
    expanded = []
    for r in unique_rows:
        for hap in r["members"]:
            rr = dict(r)
            rr["hap"] = hap
            rr["id"] = f"{hap}::{r['trait']}"
            rr["posterior_id"] = r["id"]
            rr["og"] = annotation_og(hap)
            expanded.append(rr)
    module_outputs = {}
    if "subgroup" in modules:
        groups = dataset.get("groups")
        if groups is not None and len(groups) == n:
            module_outputs["subgroup"] = _subgroup_outputs(Y, UX, groups, traits, haps, patterns, cfg)
        else:
            module_outputs["subgroup"] = {"status": "not_available", "reason": "Complete subgroup labels were not supplied."}
    if "og" in modules:
        module_outputs["og"] = _og_haplotype_effects(expanded)
    if "response" in modules:
        effect = np.full((len(patterns), nt), np.nan)
        lookup = {p["pattern"]: i for i, p in enumerate(patterns)}
        tlookup = {t: i for i, t in enumerate(traits)}
        for r in unique_rows:
            if r["status"] == "OK":
                effect[lookup[r["pattern"]], tlookup[r["trait"]]] = r["benefit_mean"]
        complete = np.isfinite(effect).all(1)
        result = {"patterns": [p["pattern"] for p in patterns], "traits": traits, "posterior_benefit_matrix": effect, "complete_pattern_n": int(complete.sum()), "excluded_missing_pattern_n": int((~complete).sum()), "scope": "descriptive_response_geometry_not_pathways_or_independent_validation"}
        if complete.sum() >= 2 and nt >= 2:
            raw = effect[complete]
            mode = cfg.get("response_scale", "standardized")
            # Standard deviation squares original values, so a harmless unit
            # conversion can overflow or erase nonzero variation. Form the
            # geometry first in bounded coordinates; restore units only for
            # reporting. Raw geometry uses one common scale to preserve the
            # relative trait units, whereas standardized geometry uses one
            # scale per trait as its definition requires.
            coordinate_scale = (np.max(np.abs(raw), axis=0) if mode == "standardized"
                                else np.full(nt, np.max(np.abs(raw))))
            coordinate_scale[coordinate_scale == 0] = 1.
            work = raw / coordinate_scale
            lost_coordinates = int(np.count_nonzero((raw != 0) & (work == 0)))
            center_work = work.mean(0)
            centered_work = work - center_work
            center = center_work * coordinate_scale
            sd_work = np.array([linalg.norm(centered_work[:, j]) / math.sqrt(len(raw) - 1)
                                for j in range(nt)])
            constant = sd_work == 0
            divisor = np.where(constant, 1., sd_work)
            z = centered_work / divisor if mode == "standardized" else centered_work
            u, singular_work, vt = linalg.svd(z, full_matrices=False)
            energy_basis = singular_work / singular_work[0] if singular_work[0] > 0 else singular_work
            energy_denominator = float(energy_basis @ energy_basis)
            energy = energy_basis * energy_basis / energy_denominator if energy_denominator > 0 else np.zeros_like(energy_basis)
            with np.errstate(over="ignore", under="ignore"):
                scale = np.where(constant, 1., sd_work * coordinate_scale) if mode == "standardized" else np.ones(nt)
                s = singular_work if mode == "standardized" else singular_work * coordinate_scale[0]
                scores = u * singular_work if mode == "standardized" else (u * singular_work) * coordinate_scale[0]
            scale_status = ["constant_column_unit_divisor" if constant[j] and mode == "standardized"
                            else "above_binary64_range" if not np.isfinite(scale[j])
                            else "below_binary64_range" if scale[j] == 0
                            else "representable" for j in range(nt)]
            log_scale = [0. if constant[j] or mode == "raw" else math.log(sd_work[j]) + math.log(coordinate_scale[j]) for j in range(nt)]
            original_svd_representable = (lost_coordinates == 0 and np.isfinite(s).all() and np.isfinite(scores).all()
                and not np.any((singular_work != 0) & (s == 0))
                and not np.any(((u * singular_work) != 0) & (scores == 0)))
            result.update(status="complete" if original_svd_representable else "not_available_numeric_range",
                centering=center if lost_coordinates == 0 else None, scaling=[float(scale[j]) if scale_status[j] in {"representable", "constant_column_unit_divisor"} else None for j in range(nt)] if lost_coordinates == 0 or mode == "raw" else None,
                scaling_numeric_status=scale_status, log_scaling=log_scale, scale_mode=mode,
                numerical_coordinates="per_trait_max_abs" if mode == "standardized" else "common_max_abs",
                nonzero_coordinates_outside_binary64_range=lost_coordinates,
                svd_pattern_ids=[patterns[i]["pattern"] for i in np.flatnonzero(complete)],
                singular_values=s if original_svd_representable else None, energy_fraction=energy if lost_coordinates == 0 else None,
                scores=scores if original_svd_representable else None, loadings=vt.T if original_svd_representable else None)
            if not original_svd_representable:
                result["reason"] = ("nonzero_response_coordinates_outside_binary64_range; raw_geometry_requires_commensurate_units_or_choose_standardized_explicitly"
                                    if lost_coordinates else "original_unit_response_singular_values_or_scores_outside_binary64_range; rescale_commensurate_traits_together")
        else:
            result.update(status="insufficient_complete_patterns_or_traits")
        module_outputs["response"] = result
    if "coverage" in modules:
        summaries = []
        for pat in patterns:
            rs = [r for r in unique_rows if r["pattern"] == pat["pattern"] and r["status"] == "OK"]
            summaries.append({"pattern": pat["pattern"], "members": pat["members"], "estimated_trait_n": len(rs), "favorable_posterior_mean_n": sum(r["benefit_mean"] > 0 for r in rs), "positive_credible_lower_n": sum(r["benefit_q05"] > 0 for r in rs), "expected_trait_count_exceeding_delta": sum(r["prob_benefit_gt_delta"] for r in rs), "scope": "marginal_expected_count; no_joint_broad_spectrum_probability; use_only_related_traits"})
        module_outputs["coverage"] = {"summary": summaries, "status": "complete", "requires_related_traits_for_biological_coverage": True}
    report(94, "Recording ranks, support, methods and provenance")
    quality = {"samples": n, "traits": nt, "hap_columns": nh, "unique_patterns": len(patterns), "duplicate_hap_columns": nh - len(patterns), "tested_unique_pairs": len(unique_rows), "estimable_unique_pairs": sum(r["status"] == "OK" for r in unique_rows), "expanded_hap_rows": len(expanded), "missing_phenotype_cells": int(np.isnan(Y).sum()), "missing_haplotype_cells": int(np.isnan(X).sum()), "imputation": "none_pairwise_complete_cases", "constant_covariate_columns_removed": dropped_constant, "kinship": kinship_receipt, "coding": coding, "eb_nonconverged_traits": [t for t, p in priors.items() if not p["converged"]]}
    methods = {
        "association": "null_REML_fixed_covariance_ratio_GLS" if K is not None else "covariate_adjusted_OLS",
        "bayesian": "single_trait_zero_centered_normal_mixture_empirical_Bayes_fixed_grid_marginal_MLE",
        "not_original_mash": True,
        "multiple_testing": "BH_per_trait_over_estimable_unique_patterns_reference_only",
        "posterior": "full_fitted_mixture_including_zero_point_mass; equal_tailed_quantiles; plug_in_prior",
        "ranking": "posterior_favorable_mean_descending_within_trait_unique_pattern; equal_means_tied",
        "composite_evidence": "Pareto_nondomination_risk_lower_bound_stability; no_arbitrary_weighted_sum; checked_and_unchecked_separate",
        "stability": "exact_leave_one_observed_material_GLS_coefficient_with_covariance_shape_fixed; no_EB_refit",
        "reference_p": "t_reference_test_with_residual_df; null_fixed_LMM_variance_uncertainty_not_integrated",
        "parameters": {
            "pareto_tie_tolerance": {"value": PARETO_TIE_TOLERANCE,
                "rule": "per coordinate, sorted finite values equal up to the tolerance relative to max(|a|, |b|, median |value|) form tie runs, replaced by the run minimum; layers are the exact non-dominated sorting of the replaced values",
                "interpretation": "The tolerance is numerical: equality up to rounding, not a statistical equivalence margin. Layers order point estimates only."},
            "min_carriers": {"value": min_carriers, "role": "user_adjustable_workflow_QC_not_theoretical_significance_cutoff"},
            "delta": {"value": delta_cfg, "role": "user_defined_biological_effect_threshold; zero_only_direction"},
            "credible_mass": {"value": credible_mass, "role": "display_uncertainty_convention_not_selection_rule"},
            "stability_top_n": {"value": cfg.get("stability_top_n", 100), "role": "computational_scope_per_trait; <=0_all"},
            "prior_grid": {"value": cfg.get("eb_grid_size", 30), "role": "numerical_approximation; prior_sd_grid_can_override; inspect_boundary_and_sensitivity"},
        },
        "references": REFERENCES,
        "limitations": [
            "Posterior effects are model-adjusted associations. They do not establish causality or guarantee an experiment's outcome.",
            "Single-trait empirical Bayes fits each trait separately. The multivariate mashr option models shared effects across traits.",
            "Members with the same observed genotype pattern share one statistical signal. Effects cannot be attributed separately to their genes.",
            "Dosage effects are per additional dosage unit. Without kinship data, unobserved relatedness has not been controlled.",
            "The prior is fitted over all estimable patterns supplied to this run. Preselecting candidates changes the fitted prior and posterior.",
            "The phenotype model is Gaussian. Ordinal or binary responses need a separate assessment of model adequacy.",
        ],
    }
    if backend == "single_trait_eb":
        eb_prior_kind, eb_null_weight = _eb_mixture_prior(cfg)
        penalized_eb = eb_null_weight > 1.
        methods["bayesian"] = ("single_trait_zero_centered_normal_mixture_empirical_Bayes_fixed_grid_null_biased_penalized_likelihood"
                               if penalized_eb else "single_trait_zero_centered_normal_mixture_empirical_Bayes_fixed_grid_marginal_MLE")
        methods["parameters"]["eb_mixture_prior"] = {"value": eb_prior_kind, "null_weight": eb_null_weight,
            "role": ("default_Stephens_2017_null_biased_Dirichlet_penalty_on_pi0; ashr_default_nullweight_10; conservative_pi0_and_lfsr"
                     if penalized_eb else "unpenalized_marginal_MLE_for_comparison_with_ashr_prior_uniform; pi0_can_be_zero_and_lfsr_optimistic")}
        methods["eb_assumptions"] = dict(EB_ASSUMPTIONS)
        se_summary = _eb_se_summary([r for r in unique_rows if r.get("status") == "OK"], cfg)
        methods["parameters"]["eb_se_adjustment"] = {"value": se_summary["value"], "requested": se_summary["requested"],
            "rows": se_summary["rows"], "rows_t_tail_match": se_summary["rows_t_tail_match"],
            "rows_standard_error_known": se_summary["rows_standard_error_known"],
            "rows_small_df": se_summary["rows_small_df"],
            "residual_df_min": se_summary["residual_df_min"], "residual_df_max": se_summary["residual_df_max"],
            "default_rule": "t_tail_match wherever the residual df is known and finite; none otherwise",
            "reference": "mashr 0.2.79 mash_set_data, df argument: Shat = |Bhat| / z with z the normal quantile of the two-sided t tail",
            "scope": "EB fit and EB posterior; first-stage table, Student reference intervals and residual df unchanged"}
        quality["small_df_rows"] = se_summary["rows_small_df"]
        methods["eb_assumptions"]["standard_errors_fixed"] = se_summary["statement"]
        methods["eb_ashr_correspondence"] = ("Same model and estimator as ashr::ash(betahat, sebetahat, mixcompdist='normal', pointmass=TRUE, "
            "prior='nullbiased', nullweight=10, mixsd=<the saved positive tau grid>) up to optimizer tolerance; with eb_mixture_prior='uniform' it "
            "matches prior='uniform'. The default ORYVIA grid differs from ashr's automatic mixsd grid, and ashr's default mixcompdist is 'uniform', "
            "so default settings of the two programs are not expected to agree numerically.")
    result = {"schema": "HAP_WORKSTATION_ANALYSIS_V1", "rows": expanded, "pattern_rows": unique_rows, "components": components, "patterns": patterns, "priors": priors, "null_models": null_models, "moduleOutputs": module_outputs, "quality": quality, "methods": methods, "receipt": {"seconds": time.time()-start, "sample_ids": ids, "trait_names": traits, "hap_names": haps, "config": cfg, "source_metadata": dataset.get("metadata", {}), "execution_resources": {"dense_cohort_workspace": cohort_budget}}}
    result["robustness"] = robustness
    quality["eb_nonconverged_traits"] = [t for t, p in priors.items() if p.get("converged") is False]
    quality["eb_convergence_not_certified"] = [t for t, p in priors.items() if p.get("converged") is None]
    if backend == "mashr":
        methods.update(bayesian="native_mashr_multivariate_adaptive_shrinkage_SIMPLE_EM", not_original_mash=False, ranking="min_of_SIMPLE_EM_favorable_posterior_means_descending_within_trait_unique_pattern", posterior="two_exact_fitted_mixture_marginals; summary_is_sensitivity_envelope_not_third_posterior", native_output_dir=priors["native_mash"]["output_dir"], native_receipt=priors["native_mash"]["receipt"])
        methods["limitations"][1] = (
            "Native mashr models shared effects across traits. SIMPLE and EM use the same data with different error-correlation settings; "
            "they are sensitivity checks. Replaying historical GEMMA results requires the original inputs and frozen selection."
        )
        methods["parameters"].pop("prior_grid", None)
        methods["parameters"]["mash_covariance_learning"] = {"value": cfg.get("mash", {}), "role": "native_mashr_defaults_and_actual_values_retained_in_native_receipt; learning_threshold_is_not_final_selection_threshold"}
        quality["native_em_diagnostics"] = priors["native_mash"]["receipt"].get("em_diagnostics", {})
        quality["native_mixture_optimizer_convergence"] = "not_exposed_by_native_fit; posterior_replay_is_separate_check"
        methods["references"] = REFERENCES + [{"method":"Multivariate adaptive shrinkage", "citation":"Urbut et al. 2019. Flexible statistical methods for estimating and testing effects in genomic studies with multiple conditions.", "url":"https://doi.org/10.1038/s41588-018-0268-8"}]
        if priors["native_mash"]["models"]==["SUPPLIED_V"]:
            methods.update(bayesian="native_mashr_multivariate_adaptive_shrinkage_SUPPLIED_V",
                ranking="SUPPLIED_V_favorable_posterior_mean_descending_within_trait_unique_pattern",
                posterior="one_exact_fitted_Gaussian_mixture_marginal; supplied_effect_specific_measurement_error_correlation")
            quality["native_em_diagnostics"]={"termination":"not_run_supplied_effect_error_correlation","converged":None}
            methods['limitations'][1] = (
                "SUPPLIED_V uses supplied effect-specific error correlations and native canonical prior shapes. "
                "Uncertainty in the supplied error model and standard errors is not integrated. "
                "This is one fit under the supplied error model, without the SIMPLE/EM sensitivity comparison."
            )
    methods['multiple_testing'] = 'planned_per_trait_pattern_family_BY_and_conditional_BH; legacy_estimable_only_q_value_retained'
    methods['raw_reference_interval'] = {'confidence_level':reference_level,
        'fields':['raw_reference_lower','raw_reference_upper'],
        'effect_scale':'original_beta_not_favorable_benefit',
        'scope':'pointwise_frequentist_reference_separate_from_conditional_posterior',
        'covariance_scope':'estimated_null_REML_plugin_no_exact_guarantee' if K is not None else 'iid_Gaussian_fixed_design_projection_conservative_or_exact_under_required_assumptions'}
    methods['parameters']['reference_confidence_level'] = {'value':reference_level,
        'role':'pointwise_sampling_reference_level; separate_from_credible_mass; not_a_data_learned_tuning_parameter'}
    if fixed_interval_mode != 'off':
        methods['parameters']['fixed_effect_interval_mode'] = {'value':fixed_interval_mode,
            'fields_prefix':'fixed_effect_interval_', 'orientation':'original_raw_coefficient',
            'center':'sign_adjusted_reported_benefit_mean; native_SIMPLE_EM_uses_the_existing_sensitivity_summary',
            'scope':'contains_raw_reference_and_center; inherits_only_pointwise_reference_assumptions; estimated_covariance_is_plugin',
            'width_ratio':'reported_interval_width_divided_by_raw_reference_width'}
    if interval_scope != 'pointwise':
        methods['simultaneous_reference_interval'] = {
            'scope':interval_scope, 'family_size':family_size, 'family_confidence_level':reference_level,
            'per_tail_probability':(1.-reference_level)/(2.*family_size) if family_size else None,
            'allocation':'Bonferroni over all planned patterns, including unestimable rows',
            'target':'original_scale_fixed_design_marker_projection',
            'status':'estimated_covariance_approximation' if K is not None else 'fixed_design_iid_Gaussian_assumptions_required',
            'enclosure_mode':fixed_interval_mode}
    methods['multiplicity'] = multiplicity
    from core_formula_definitions import definitions as core_formula_definitions
    methods['formulas'] = core_formula_definitions(backend, kinship=K is not None,
        stability='stability' in modules,
        native_models=priors['native_mash']['models'] if backend == 'mashr' else None,
        fixed_interval_mode=fixed_interval_mode, reference_interval_scope=interval_scope)
    report(100, "Core analysis complete")
    from numeric_result import result_document
    return result_document(result, inplace=True)
