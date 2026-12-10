"""Exact Bayesian g-computation for one continuous outcome and binary exposure.

The Gaussian reference prior p(beta, sigma^2) proportional to 1/sigma^2 has
an exact, proper multivariate Student posterior for the admitted full-rank
designs. Standardization averages conditional outcome means over the recorded
empirical covariates. Identification assumptions are recorded separately from
the numerical fit; this module does not identify a genetic causal variant.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math

import numpy as np
from scipy import linalg, optimize, special, stats

SCHEMA = "oryvia.bayesian_gformula.v1"
MAX_SAMPLES = 20_000
MAX_COVARIATES = 64
MAX_DESIGN_COLUMNS = 130
MAX_MATRIX_CELLS = 2_000_000
MAX_WORK = 100_000_000
PAYLOAD_KEYS = {"sample_ids", "outcome", "exposure", "covariates", "covariate_names",
                "outcome_name", "exposure_name", "subject_ids", "provenance"}
CONFIG_KEYS = {"method", "estimand", "interactions", "credible_mass", "effect_delta",
               "outcome_unit", "direction", "design", "preexposure_rationale",
               "exposure_definition", "population_label"}
REFERENCES = [
    {"id": "Keil2018", "title": "A Bayesian approach to the g-formula",
     "doi": "10.1177/0962280217694665", "url": "https://doi.org/10.1177/0962280217694665",
     "supports": "Bayesian outcome-model standardization under causal identification assumptions; this implementation uses the analytic Gaussian special case."},
    {"id": "BDA3", "title": "Bayesian Data Analysis, third edition, Chapter 14, section 14.2",
     "doi": "10.1201/b16018",
     "url": "https://sites.stat.columbia.edu/gelman/book/",
     "supports": "Gaussian linear regression under the reference prior and its exact Student posterior."},
    {"id": "HernanRobins2020", "title": "Causal Inference: What If, Chapters 3 and 13",
     "url": "https://miguelhernan.org/whatifbook",
     "supports": "Consistency, exchangeability, positivity and empirical standardization; a total effect differs from a controlled direct effect."},
    {"id": "DetectSeparation", "title": "detectseparation: Separation and infinite maximum likelihood estimates",
     "url": "https://cran.r-project.org/web/packages/detectseparation/vignettes/separation.html",
     "supports": "A separating direction invalidates a finite unpenalized logistic maximum likelihood fit, even when an optimizer reports convergence. This module checks the fitted direction; it does not implement the package's full linear-programming test."},
    {"id": "MacKinnonWhite1985", "title": "Some heteroskedasticity-consistent covariance matrix estimators with improved finite sample properties",
     "doi": "10.1016/0304-4076(85)90158-7", "url": "https://doi.org/10.1016/0304-4076(85)90158-7",
     "supports": "HC3 sampling-covariance sensitivity for the fixed standardized contrast; it does not replace the Gaussian Bayesian posterior."},
    {"id": "Cook1977", "title": "Detection of Influential Observation in Linear Regression",
     "doi": "10.1080/00401706.1977.10489493", "url": "https://doi.org/10.1080/00401706.1977.10489493",
     "supports": "Case-deletion influence and Cook distance. The finite target contrast is held fixed during each deletion."},
    {"id": "StatsmodelsHC3", "title": "statsmodels OLSResults.HC3_se",
     "url": "https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.OLSResults.HC3_se.html",
     "supports": "Explicit HC3 sandwich formula used as an independent implementation reference."},
]

INFLUENCE_FORMULAS = [
    {"id": "causal.fixed_target_deletion",
     "latex": r"\widehat\tau_{(-i)}-\widehat\tau=-w_i e_i/(1-h_i),\quad w=D(D^TD)^{-1}\ell_{\mathcal T}",
     "meaning": "Remove subject i from fitting while holding the original ATE/ATT standardization contrast fixed; the resulting change isolates fit influence from a changing target population.",
     "symbols": {"D": "Admitted full-rank outcome design, including requested interactions", "ell_T": "Original empirical-target average of d(1,C)-d(0,C)", "e_i": "Raw outcome-model residual", "h_i": "Diagonal i of D(D^TD)^-1D^T", "tau_(-i)": "Deleted-fit mean contrast for the unchanged target"},
     "units": "tau and e have the declared outcome unit; leverage and w are dimensionless for the binary-exposure contrast.",
     "assumptions": ["Independent subjects and full-rank linear outcome design.", "The original empirical ATE/ATT standardization target is held fixed.", "The deleted design must retain rank; unresolved leverage denominators remain unavailable."],
     "scope": "Independent-subject OLS; deleted design must retain rank. A numerical unresolved denominator is retained as unavailable. No automatic subject deletion or causal identification.",
     "reference_urls": ["https://doi.org/10.1080/00401706.1977.10489493"]},
    {"id": "causal.fixed_target_hc3",
     "latex": r"\widehat{\mathrm{SE}}_{HC3}(\widehat\tau)=\sqrt{\sum_i [w_i e_i/(1-h_i)]^2}",
     "meaning": "HC3 sampling standard error for the same fixed empirical-target linear contrast, evaluated without constructing the full sandwich matrix.",
     "symbols": {"w_i": "Row i of D(D^TD)^-1 ell_T", "e_i": "Raw outcome residual", "h_i": "Full-design leverage", "SE_HC3": "Sampling standard error, distinct from the Gaussian posterior SD and Student scale"},
     "units": "Outcome unit; the ratio to the Gaussian Student scale is dimensionless.",
     "assumptions": ["Independent subjects with a correctly specified conditional mean; heteroskedastic errors allowed.", "The target contrast is fixed; all rows enter the sandwich variance.", "HC3 is sampling sensitivity, not a Bayesian posterior or exact finite-sample interval."],
     "scope": "Independent possibly heteroskedastic residuals and adequate conditional mean; no exact finite-sample interval, posterior interpretation, kinship correction, or unmeasured-confounding adjustment. Any unresolved row makes the whole HC3 sum unavailable.",
     "reference_urls": ["https://doi.org/10.1016/0304-4076(85)90158-7", "https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.OLSResults.HC3_se.html"]},
]


def _number(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(name + " must be a finite number")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(name + " must be a finite number") from None
    if not math.isfinite(result):
        raise ValueError(name + " must be a finite number")
    return result


def _text(value, name, required=False):
    if value is None:
        value = ""
    if not isinstance(value, str) or len(value) > 20_000:
        raise ValueError(name + " must be text of at most 20,000 characters")
    value = value.strip()
    if required and not value:
        raise ValueError(name + " is required")
    return value


def parameters(config=None):
    if config is not None and not isinstance(config, dict):
        raise ValueError("Bayesian g-formula config must be an object")
    cfg = dict(config or {})
    unknown = set(cfg) - CONFIG_KEYS
    if unknown:
        raise ValueError("Unknown Bayesian g-formula settings: " + ", ".join(sorted(unknown)))
    if cfg.get("method", "bayesian_gformula") != "bayesian_gformula":
        raise ValueError("method must be bayesian_gformula")
    estimand = cfg.get("estimand", "ATE")
    if estimand not in ("ATE", "ATT"):
        raise ValueError("estimand must be ATE or ATT")
    interactions = cfg.get("interactions", False)
    if not isinstance(interactions, bool):
        raise ValueError("interactions must be true or false")
    mass = _number(cfg.get("credible_mass", .95), "credible_mass")
    if not 0 < mass < 1:
        raise ValueError("credible_mass must be between zero and one")
    delta = _number(cfg.get("effect_delta", 0), "effect_delta")
    if delta < 0:
        raise ValueError("effect_delta must be nonnegative")
    direction = cfg.get("direction", "higher")
    if direction not in ("higher", "lower"):
        raise ValueError("direction must be higher or lower")
    design = cfg.get("design", "unspecified")
    if design not in ("unspecified", "randomized", "observational"):
        raise ValueError("design must be unspecified, randomized or observational")
    unit = _text(cfg.get("outcome_unit"), "outcome_unit")
    if delta > 0 and not unit:
        raise ValueError("A positive effect_delta requires an explicit outcome_unit")
    return {"method": "bayesian_gformula", "estimand": estimand,
            "interactions": interactions, "credible_mass": mass,
            "effect_delta": delta, "direction": direction, "design": design,
            "outcome_unit": unit,
            "preexposure_rationale": _text(cfg.get("preexposure_rationale"), "preexposure_rationale"),
            "exposure_definition": _text(cfg.get("exposure_definition"), "exposure_definition"),
            "population_label": _text(cfg.get("population_label"), "population_label")}


def _ids(value, n, name):
    if not isinstance(value, (list, tuple)) or len(value) != n:
        raise ValueError(name + " must contain one identifier per input row")
    result = []
    for item in value:
        if not isinstance(item, str) or not item.strip() or len(item) > 256:
            raise ValueError(name + " must contain nonempty text identifiers of at most 256 characters")
        result.append(item.strip())
    if len(set(result)) != n:
        raise ValueError(name + " must be unique; repeated observations are not independent subjects")
    return result


def _values(value, n, name):
    if not isinstance(value, (list, tuple, np.ndarray)) or len(value) != n:
        raise ValueError(name + " must contain one value per input row")
    result = []
    for item in value:
        if item is None:
            result.append(np.nan)
            continue
        if isinstance(item, (bool, np.bool_)):
            raise ValueError(name + " values must be numeric or null, not Boolean")
        try:
            number = float(item)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(name + " values must be numeric or null") from None
        if math.isinf(number):
            raise ValueError(name + " cannot contain infinite values")
        result.append(number)
    return np.asarray(result, dtype=float)


def _standardize(values, name):
    # Anchor before scaling so a large shared origin cannot quantize the
    # represented differences. Opposite extremes may overflow subtraction;
    # only that case uses bounded raw coordinates, which have no common origin.
    anchor = float(values[0])
    with np.errstate(over="ignore", invalid="ignore"):
        offsets = values - anchor
    anchored = bool(np.isfinite(offsets).all())
    work = offsets if anchored else values
    maximum = float(np.max(np.abs(work)))
    if maximum == 0:
        raise ValueError(name + " is constant")
    bounded = work / maximum
    centre = float(np.mean(bounded))
    centred = bounded - centre
    scale = float(np.linalg.norm(centred) / math.sqrt(len(values)))
    raw_scale = scale * maximum
    if not math.isfinite(raw_scale) or raw_scale <= 0:
        raise ValueError(name + " is constant or cannot be represented at its supplied scale")
    result = centred / scale
    if not np.isfinite(result).all():
        raise ValueError(name + " cannot be standardized at its supplied scale")
    physical_centre = math.fsum((anchor, centre * maximum)) if anchored else centre * maximum
    return result, physical_centre, raw_scale


def _digest(value):
    def canonical(item):
        if isinstance(item, np.ndarray):
            return canonical(item.tolist())
        if isinstance(item, np.generic):
            return canonical(item.item())
        if isinstance(item, dict):
            return {str(k): canonical(v) for k, v in item.items()}
        if isinstance(item, (list, tuple)):
            return [canonical(v) for v in item]
        if isinstance(item, float) and math.isnan(item):
            return {"missing": "NaN"}
        return item
    try:
        encoded = json.dumps(canonical(value), ensure_ascii=False, allow_nan=False,
                             sort_keys=True, separators=(",", ":")).encode("utf8")
    except (TypeError, ValueError, OverflowError, RecursionError):
        raise ValueError("Input provenance must contain finite JSON-serializable values") from None
    return hashlib.sha256(encoded).hexdigest()


def _prepare(panel, config=None):
    if not isinstance(panel, dict):
        raise ValueError("Bayesian g-formula payload must be an object")
    unknown = set(panel) - PAYLOAD_KEYS
    if unknown:
        raise ValueError("Unknown Bayesian g-formula payload fields: " + ", ".join(sorted(unknown)))
    cfg = parameters(config)
    raw_y = panel.get("outcome")
    if not isinstance(raw_y, (list, tuple, np.ndarray)) or not 1 <= len(raw_y) <= MAX_SAMPLES:
        raise ValueError("outcome must contain 1 to 20,000 observations")
    n = len(raw_y)
    ids = _ids(panel.get("sample_ids"), n, "sample_ids")
    subjects = _ids(panel.get("subject_ids", ids), n, "subject_ids")
    y = _values(raw_y, n, "outcome")
    a = _values(panel.get("exposure"), n, "exposure")
    if not np.isin(a[np.isfinite(a)], [0., 1.]).all():
        raise ValueError("exposure must be an observed binary 0/1 indicator; dosage is not rounded")
    raw_c = panel.get("covariates", [[] for _ in range(n)])
    if not isinstance(raw_c, (list, tuple, np.ndarray)) or len(raw_c) != n:
        raise ValueError("covariates must contain one array per input row")
    if any(not isinstance(row, (list, tuple, np.ndarray)) for row in raw_c):
        raise ValueError("covariates must be a rectangular matrix")
    q = len(raw_c[0])
    if q > MAX_COVARIATES or any(len(row) != q for row in raw_c):
        raise ValueError("covariates must be rectangular with at most 64 columns")
    p = 2 + q * (2 if cfg["interactions"] else 1)
    if p > MAX_DESIGN_COLUMNS or n * max(1, p) > MAX_MATRIX_CELLS or n * p * p > MAX_WORK:
        raise ValueError("Bayesian g-formula exceeds its 2,000,000-cell or 100,000,000-work budget; select fewer subjects or covariates")
    C = np.column_stack([_values([row[j] for row in raw_c], n, "covariate " + str(j + 1)) for j in range(q)]) if q else np.empty((n, 0))
    names = panel.get("covariate_names", ["C" + str(j + 1) for j in range(q)])
    if not isinstance(names, (list, tuple)) or len(names) != q:
        raise ValueError("covariate_names must match covariate columns")
    names = [_text(name, "covariate_names", True) for name in names]
    if len(set(names)) != q:
        raise ValueError("covariate_names must be unique")
    provenance = panel.get("provenance", {})
    if not isinstance(provenance, dict):
        raise ValueError("provenance must be an object")
    source_digest = _digest({"payload": panel, "config": cfg})
    complete = np.isfinite(y) & np.isfinite(a) & np.isfinite(C).all(axis=1)
    retained = np.flatnonzero(complete)
    if len(retained) < p + 3:
        raise ValueError("Bayesian g-formula requires residual degrees of freedom n - rank >= 3 after complete-case alignment")
    excluded = []
    for i in np.flatnonzero(~complete):
        reasons = (["missing_outcome"] if not np.isfinite(y[i]) else []) + (["missing_exposure"] if not np.isfinite(a[i]) else [])
        reasons += ["missing_covariate:" + names[j] for j in range(q) if not np.isfinite(C[i, j])]
        excluded.append({"sample_id": ids[i], "reasons": reasons})
    y, a, C = y[complete], a[complete], C[complete]
    ids = [ids[i] for i in retained]
    subjects = [subjects[i] for i in retained]
    if not np.any(a == 0) or not np.any(a == 1):
        raise ValueError("Both exposure groups must be observed after complete-case alignment")
    if np.isin(np.unique(y), [0., 1.]).all():
        raise ValueError("Binary 0/1 outcomes require a Bernoulli outcome model; this module supports a continuous Gaussian outcome")
    ys, ycentre, yscale = _standardize(y, "outcome")
    Cs = np.empty(C.shape)
    transforms = []
    for j, name in enumerate(names):
        Cs[:, j], centre, scale = _standardize(C[:, j], "covariate " + name)
        transforms.append({"name": name, "centre": centre, "scale": scale})
    D = np.column_stack([np.ones(len(y)), a, Cs, a[:, None] * Cs]) if cfg["interactions"] else np.column_stack([np.ones(len(y)), a, Cs])
    return {"config": cfg, "input_n": n, "ids": ids, "subjects": subjects, "y": y,
            "ys": ys, "a": a, "C": C, "Cs": Cs, "names": names, "design": D,
            "excluded": excluded, "transforms": transforms, "ycentre": ycentre,
            "yscale": yscale, "provenance": copy.deepcopy(provenance), "input_digest": source_digest,
            "outcome_name": _text(panel.get("outcome_name", "outcome"), "outcome_name", True),
            "exposure_name": _text(panel.get("exposure_name", "exposure"), "exposure_name", True)}


def validate_causal(panel, config=None):
    """Bounded alignment, types and resource validation before a job is queued."""
    data = _prepare(panel, config)
    return {"input_n": data["input_n"], "analysis_n": len(data["y"]),
            "covariate_n": len(data["names"]), "design_columns": data["design"].shape[1],
            "input_sha256": data["input_digest"]}


def _linear_summary(mean, scale, df, cfg, *, unit=None):
    mean, scale = float(mean), float(scale)
    if not math.isfinite(mean) or not math.isfinite(scale) or scale < 0:
        raise ValueError("Posterior contrast cannot be represented at the supplied outcome scale")
    tail = (1 - cfg["credible_mass"]) / 2
    radius = -float(special.stdtrit(df, tail)) * scale
    if not math.isfinite(radius) or not math.isfinite(mean - radius) or not math.isfinite(mean + radius):
        raise ValueError("Posterior interval cannot be represented at the supplied outcome scale")
    oriented = mean if cfg["direction"] == "higher" else -mean
    delta = cfg["effect_delta"]
    if scale == 0:
        benefit, harm = float(oriented > delta), float(oriented < -delta)
        equiv = 1 - benefit - harm
    else:
        benefit = float(special.stdtr(df, (oriented - delta) / scale))
        harm = float(special.stdtr(df, (-delta - oriented) / scale))
        lower_z, upper_z = (-delta - oriented) / scale, (delta - oriented) / scale
        # Use upper tails when both bounds are positive; avoid subtracting two
        # near-one CDF values for a small practical-equivalence probability.
        equiv = float(special.stdtr(df, -lower_z) - special.stdtr(df, -upper_z)) if lower_z >= 0 else float(special.stdtr(df, upper_z) - special.stdtr(df, lower_z))
    return {"mean": mean, "median": mean, "sd": scale * math.sqrt(df / (df - 2)),
            "lower": mean - radius, "upper": mean + radius, "credible_mass": cfg["credible_mass"],
            "student_scale": scale, "df": int(df), "unit": cfg["outcome_unit"] if unit is None else unit,
            "direction": cfg["direction"], "effect_delta": delta,
            "favourable_mean": oriented, "prob_benefit": benefit,
            "prob_equivalent": max(0., min(1., equiv)), "prob_harm": harm}


def _overlap(a, Cs, C, names):
    """Descriptive exposure propensity; it neither weights nor trims the target."""
    n = len(a)
    Z = np.column_stack([np.ones(n), Cs])
    prevalence = float(np.mean(a))
    start = np.zeros(Z.shape[1]); start[0] = special.logit(prevalence)
    def objective(beta):
        eta = Z @ beta
        return float(np.logaddexp(0., eta).sum() - a @ eta)
    def gradient(beta):
        return Z.T @ (special.expit(Z @ beta) - a)
    reasons = []; separation = "not_detected_in_fitted_direction"
    if Z.shape[1] == 1:
        score = np.repeat(prevalence, n); converged = True; message = "intercept-only empirical prevalence"; iterations = 0; max_coefficient = abs(float(start[0]))
    else:
        score = None; max_coefficient = None; iterations = 0
        try:
            fit = optimize.minimize(objective, start, jac=gradient, method="BFGS", options={"maxiter": 200, "gtol": 1e-8})
            converged = bool(fit.success); message = str(fit.message); iterations = int(fit.nit)
            coefficient = np.asarray(fit.x, float)
            if not converged: reasons.append("optimizer_not_converged")
            with np.errstate(over="ignore", invalid="ignore"):
                eta = Z @ coefficient
                finite_fit = np.isfinite(coefficient).all() and np.isfinite(eta).all() and math.isfinite(objective(coefficient))
            if not finite_fit:
                reasons.append("nonfinite_fit")
            else:
                score = special.expit(eta); max_coefficient = float(np.max(np.abs(coefficient)))
                # This is a verified separating direction, not a claim that
                # separation is absent when no certificate is found.
                direction = coefficient / max(1., max_coefficient)
                margin = (2 * a - 1) * (Z @ direction)
                tolerance = 64 * np.finfo(float).eps * max(1., float(np.max(np.abs(Z) @ np.abs(direction))))
                if np.all(margin > tolerance): separation = "complete_separation_certificate"
                elif np.all(margin >= 0) and np.any(margin > tolerance): separation = "quasi_separation_certificate"
                if separation != "not_detected_in_fitted_direction": reasons.append(separation)
        except (ValueError, FloatingPointError, OverflowError, np.linalg.LinAlgError) as exc:
            converged = False; message = str(exc); reasons.append("optimizer_error")
    ranges = None if score is None else {str(group): {"min": float(np.min(score[a == group])), "max": float(np.max(score[a == group]))} for group in (0, 1)}
    lower = upper = None; shared = False
    if ranges is not None:
        lower, upper = max(ranges["0"]["min"], ranges["1"]["min"]), min(ranges["0"]["max"], ranges["1"]["max"])
        shared = lower <= upper
    table = []
    for j, name in enumerate(names):
        zero, one = C[a == 0, j], C[a == 1, j]
        z0, z1 = Cs[a == 0, j], Cs[a == 1, j]
        pooled = math.sqrt((float(np.var(z0, ddof=1)) if len(z0) > 1 else 0.) / 2 + (float(np.var(z1, ddof=1)) if len(z1) > 1 else 0.) / 2)
        difference = float(np.mean(z1) - np.mean(z0))
        item = {"covariate": name, "mean_exposed": float(np.mean(one)), "mean_unexposed": float(np.mean(zero)),
                "standardized_mean_difference": difference / pooled if pooled > 0 else (0. if difference == 0 else None),
                "unexposed_outside_exposed_range_n": int(np.sum((zero < np.min(one)) | (zero > np.max(one)))),
                "exposed_outside_unexposed_range_n": int(np.sum((one < np.min(zero)) | (one > np.max(zero))))}
        levels = np.unique(C[:, j])
        if len(levels) <= 20:
            item["observed_level_counts"] = [{"value": float(value), "unexposed_n": int(np.sum((C[:, j] == value) & (a == 0))), "exposed_n": int(np.sum((C[:, j] == value) & (a == 1)))} for value in levels]
        table.append(item)
    return {"method": "unpenalized logistic exposure model; descriptive only", "score_ranges": ranges,
            "common_score_range": [lower, upper] if shared and not reasons else None,
            "outside_common_score_range_n": None if reasons else int(np.sum((score < lower) | (score > upper))) if shared else n,
            "status": "fit_unresolved" if reasons else "observed_score_overlap" if shared else "no_empirical_score_overlap",
            "fit_unresolved_reasons": reasons, "separation_check": separation,
            "optimizer_converged": converged, "optimizer_message": message,
            "optimizer_iterations": iterations, "max_absolute_coefficient": max_coefficient,
            "numerical_settings": {"method": "BFGS", "maxiter": 200, "gradient_tolerance": 1e-8},
            "scope": "Overlap of fitted scores is a diagnostic; it cannot establish conditional exchangeability or population positivity. For fit_unresolved, any retained score ranges are exploratory optimizer output and no common support is asserted. Separation is checked only along the fitted coefficient direction; absence of a certificate is not a complete separation test. No target trimming or outcome-based tuning is applied.",
            "covariate_balance": table}


def _target_influence(data, U, inverse_basis, residual, residual_scale,
                      target_contrast, target_mean_scaled, target_student_scale):
    """Fixed-target delete-one sensitivity, reusing the admitted full-rank fit.

    For B=V/s from D=U diag(s) V^T, w=U B^T ell equals
    D(D^T D)^-1 ell. Hence delta_i=-w_i e_i/(1-h_i), and
    se_HC3=||delta||_2. Work is O(np); no n-by-n hat matrix or n refits.
    """
    n, p = U.shape
    scale = data["yscale"]
    leverage = np.sum(U * U, axis=1)
    weights = U @ (target_contrast @ inverse_basis)
    # A numerical denominator guard, not a biological or influence cutoff.
    tolerance = 64 * np.finfo(float).eps * max(n, p)
    valid = np.isfinite(leverage) & (leverage >= -tolerance) & (leverage <= 1 + tolerance) & ((1 - leverage) > tolerance)
    rows, scaled_changes, failed = [], [], []

    def finite(value):
        value = float(value)
        return value if math.isfinite(value) else None

    for i, ident in enumerate(data["ids"]):
        row = {"sample_id": ident, "observed_exposure": int(data["a"][i]),
               "leverage": finite(leverage[i]),
               "residual": finite(float(residual[i]) * scale),
               "internally_studentized_residual": None, "cook_distance": None,
               "target_change": None, "deleted_target_mean": None,
               "status": "deletion_not_estimable", "reason": "leverage_denominator_unresolved"}
        if valid[i]:
            h = max(0., min(1., float(leverage[i])))
            gap = 1 - h
            change = -float(weights[i]) * float(residual[i]) / gap
            studentized = float(residual[i]) / residual_scale / math.sqrt(gap)
            row.update(internally_studentized_residual=finite(studentized),
                       cook_distance=finite(studentized * studentized * h / (p * gap)),
                       target_change=finite(change * scale),
                       deleted_target_mean=finite((target_mean_scaled + change) * scale))
            if all(row[key] is not None for key in ("internally_studentized_residual", "cook_distance", "target_change", "deleted_target_mean", "residual")):
                row.update(status="complete", reason=None)
                scaled_changes.append(change)
            else:
                row["reason"] = "diagnostic_not_representable_at_supplied_scale"
        if row["status"] != "complete":
            failed.append(ident)
        rows.append(row)
    # Partial rows cannot define a full-family HC3 sum; do not silently omit them.
    hc3 = finite(float(linalg.norm(scaled_changes)) * scale) if not failed else None
    comparison = finite(hc3 / target_student_scale) if hc3 is not None and target_student_scale > 0 else None
    complete = not failed and hc3 is not None
    return {"status": "complete" if complete else "partial",
            "method": "fixed-target case deletion and HC3 sampling-covariance sensitivity",
            "target_held_fixed": True, "estimand": data["config"]["estimand"],
            "outcome_unit": data["config"]["outcome_unit"],
            "sample_n": n, "unresolved_n": len(failed), "unresolved_sample_ids": failed,
            "hc3_sampling_se": hc3, "hc3_to_gaussian_student_scale": comparison,
            "max_absolute_target_change": max(abs(row["target_change"]) for row in rows) if not failed else None,
            "target_mean_after_deletion_range": [min(row["deleted_target_mean"] for row in rows), max(row["deleted_target_mean"] for row in rows)] if not failed else None,
            "rows": rows,
            "numerical_settings": {"leverage_denominator_tolerance": tolerance,
                                   "rule": "64 * binary64 epsilon * max(n, p); no statistical cutoff"},
            "formula": {"deletion": "tau_(-i) - tau = -[D(D^T D)^-1 ell]_i * e_i / (1-h_i)",
                        "hc3": "SE_HC3(ell^T beta) = sqrt(sum_i { [D(D^T D)^-1 ell]_i * e_i / (1-h_i) }^2)",
                        "studentized": "r_i = e_i / [s * sqrt(1-h_i)]",
                        "cook": "Cook_i = r_i^2 * h_i / [p * (1-h_i)]"},
            "scope": "Delete each fit row but hold the original complete-case target covariate distribution and design basis fixed, including ATT subjects and exposure interactions. These are independent-subject OLS sensitivity diagnostics, not a new causal estimate, posterior SD, simultaneous interval or exact finite-sample guarantee. HC3 is a sampling SE under a correctly specified conditional mean with independent possibly heteroskedastic errors. No sample is removed and the exact Gaussian posterior remains unchanged. Kinship, repeated subjects, unmeasured confounding, target-distribution sampling uncertainty and model selection are not corrected."}


def analyze_causal(panel, config=None):
    """Compute finite-target ATE/ATT and pointwise conditional mean contrasts."""
    data = _prepare(panel, config)
    cfg, D, y = data["config"], data["design"], data["ys"]
    n, p = D.shape
    U, singular, Vt = linalg.svd(D, full_matrices=False, check_finite=False)
    tolerance = np.finfo(float).eps * max(D.shape) * singular[0]
    rank = int(np.sum(singular > tolerance))
    if rank != p:
        raise ValueError("Design is not full rank: exposure, duplicate/collinear covariates or exposure interactions cannot be distinguished")
    df = n - rank
    if df < 3:
        raise ValueError("Bayesian g-formula requires residual degrees of freedom n - rank >= 3")
    beta = (Vt.T / singular) @ (U.T @ y)
    residual = y - D @ beta
    sse = float(residual @ residual)
    # The reference posterior is improper when SSE is zero. A roundoff-only
    # residual is not evidence of an estimated residual variance.
    roundoff_floor = np.finfo(float).eps ** 2 * max(n, p) ** 2 * max(1., float(y @ y))
    if not math.isfinite(sse) or sse <= roundoff_floor:
        raise ValueError("Degenerate residual sum of squares: the reference-prior posterior requires positive residual variation")
    inverse_basis = Vt.T / singular
    residual_scale = math.sqrt(sse / df)
    Cs, a, scale, centre = data["Cs"], data["a"], data["yscale"], data["ycentre"]
    if cfg["interactions"]:
        D0 = np.column_stack([np.ones(n), np.zeros(n), Cs, np.zeros_like(Cs)])
        D1 = np.column_stack([np.ones(n), np.ones(n), Cs, Cs])
    else:
        D0 = np.column_stack([np.ones(n), np.zeros(n), Cs])
        D1 = np.column_stack([np.ones(n), np.ones(n), Cs])
    contrasts = D1 - D0
    target_mask = np.ones(n, dtype=bool) if cfg["estimand"] == "ATE" else a == 1
    target_contrast = np.mean(contrasts[target_mask], axis=0)
    contrast_mean = float(target_contrast @ beta) * scale
    contrast_scale = float(np.linalg.norm(target_contrast @ inverse_basis)) * residual_scale * scale
    summary = _linear_summary(contrast_mean, contrast_scale, df, cfg)
    summary["estimand"] = cfg["estimand"]
    pointwise, potential = [], []
    means0, means1 = D0 @ beta, D1 @ beta
    # Evaluate quadratic forms as squared norms in the SVD basis; this avoids
    # negative roundoff variances from cancellation in an ill-conditioned Gram.
    scale0 = np.linalg.norm(D0 @ inverse_basis, axis=1) * residual_scale
    scale1 = np.linalg.norm(D1 @ inverse_basis, axis=1) * residual_scale
    scale_diff = np.linalg.norm(contrasts @ inverse_basis, axis=1) * residual_scale
    for i, ident in enumerate(data["ids"]):
        one = _linear_summary(float(contrasts[i] @ beta) * scale, float(scale_diff[i]) * scale, df, cfg)
        pointwise.append({"sample_id": ident, "observed_exposure": int(a[i]), "in_target": bool(target_mask[i]), **one})
        s0 = _linear_summary(centre + float(means0[i]) * scale, float(scale0[i]) * scale, df, cfg)
        s1 = _linear_summary(centre + float(means1[i]) * scale, float(scale1[i]) * scale, df, cfg)
        potential.append({"sample_id": ident, "mean_if_unexposed": s0["mean"], "mean_if_exposed": s1["mean"],
                          "unexposed_lower": s0["lower"], "unexposed_upper": s0["upper"],
                          "exposed_lower": s1["lower"], "exposed_upper": s1["upper"],
                          "contrast": one["mean"]})
    overlap = _overlap(a, Cs, data["C"], data["names"])
    exposure_defined = bool(cfg["exposure_definition"])
    rationale_defined = bool(cfg["preexposure_rationale"])
    # Randomization permits an empty adjustment set, but any supplied adjustment
    # variables still need to be declared pre-exposure to retain a total effect.
    randomized_supported = cfg["design"] == "randomized" and (not data["names"] or rationale_defined)
    design_supported = exposure_defined and (randomized_supported or (cfg["design"] == "observational" and rationale_defined))
    if not design_supported or overlap["status"] == "fit_unresolved":
        scope = "standardized_conditional_contrast"
    elif overlap["status"] == "no_empirical_score_overlap":
        scope = "standardized_contrast_with_extrapolation"
    else:
        scope = "total_effect_under_declared_identification_assumptions"
    assumptions = ["Well-defined exposure intervention and consistency", "No interference between subjects",
                   "Conditional exchangeability given the supplied pre-exposure covariates (or valid randomization)",
                   "Positivity for the target covariate distribution", "Correct Gaussian conditional mean and independent residual model",
                   "Complete-case target is scientifically appropriate; missingness has not induced unmeasured selection bias"]
    parameter_names = ["intercept", "exposure"] + [name + " (standardized)" for name in data["names"]]
    if cfg["interactions"]:
        parameter_names += ["exposure x " + name + " (standardized)" for name in data["names"]]
    coefficient_rows = []
    for j, name in enumerate(parameter_names):
        item = _linear_summary(float(beta[j]) * scale + (centre if j == 0 else 0.), float(np.linalg.norm(inverse_basis[j])) * residual_scale * scale, df, cfg)
        coefficient_rows.append({"name": name, "mean": item["mean"], "lower": item["lower"], "upper": item["upper"], "sd": item["sd"]})
    result = {"schema": SCHEMA, "method_id": "bayesian_gformula", "summary": summary,
              "pointwise_cate": pointwise, "potential_outcomes": potential,
              "model": {"likelihood": "Y_i ~ Normal(d(A_i,C_i)^T beta, sigma^2), conditionally independent subjects",
                        "prior": "p(beta, sigma^2) proportional to 1/sigma^2 (Gaussian reference prior; improper prior with proper posterior on admitted data)",
                        "posterior": "multivariate Student t; df=n-rank; location=OLS; scale_matrix=SSE/(n-rank)*(D^T D)^-1",
                        "computation": "analytic linear contrasts; no MCMC or Monte Carlo seed",
                        "interactions": cfg["interactions"], "coefficients": coefficient_rows,
                        "covariate_transforms": data["transforms"], "outcome_transform": {"centre": centre, "scale": scale},
                        "residual_sigma_scale": residual_scale * scale,
                        "credible_interval_scope": "Pointwise equal-tail credible intervals for conditional means/contrasts; no residual prediction noise and no simultaneous family guarantee."},
              "target": {"estimand": cfg["estimand"], "type": "fixed_empirical_complete_case_covariate_distribution",
                         "sample_n": int(np.sum(target_mask)), "sample_ids": [ident for i, ident in enumerate(data["ids"]) if target_mask[i]],
                         "population_label": cfg["population_label"],
                         "formula": "mean_target { m(1,C_i) - m(0,C_i) }",
                         "scope": "Average conditional-mean contrast over recorded subjects; no estimated superpopulation covariate-distribution uncertainty."},
              "diagnostics": {"input_n": data["input_n"], "analysis_n": n, "excluded_n": len(data["excluded"]),
                              "excluded_rows": data["excluded"], "exposure_counts": {"unexposed": int(np.sum(a == 0)), "exposed": int(np.sum(a == 1))},
                              "design_rank": rank, "design_columns": p, "residual_df": df,
                              "design_condition_number": float(singular[0] / singular[-1]),
                              "max_leverage": float(np.max(np.sum(U * U, axis=1))),
                              "residual_rms": float(np.linalg.norm(residual) / math.sqrt(n)) * scale,
                              "residual_rms_by_exposure": {str(group): float(np.linalg.norm(residual[a == group]) / math.sqrt(np.sum(a == group))) * scale for group in (0, 1)},
                              "target_influence": _target_influence(data, U, inverse_basis, residual, residual_scale,
                                                                     target_contrast, float(target_contrast @ beta), contrast_scale),
                              "overlap": overlap, "covariate_balance": overlap["covariate_balance"],
                              "missingness_policy": "Explicit complete-case analysis across outcome, exposure and all supplied covariates; no outcome imputation.",
                              "independence": "One row per unique subject; kinship, clusters and repeated measures are not fitted by this module."},
              "interpretation": {"scope": scope, "design": cfg["design"], "exposure_definition": cfg["exposure_definition"],
                                 "preexposure_rationale": cfg["preexposure_rationale"], "required_assumptions": assumptions,
                                 "design_and_assumptions_are_user_supplied": True,
                                 "causal_identification_verified": False,
                                 "effect_type": "total average exposure contrast; not a controlled direct effect or a causal-variant attribution",
                                 "pointwise_scope": "Conditional mean contrasts (CATE under identification assumptions), not identified subject-specific realized treatment effects.",
                                 "genetic_scope": "LD tags, exact carrier-pattern aliases and population structure can produce associations; posterior concentration alone does not isolate a causal variant or gene."},
              "parameters": cfg, "provenance": {"input_sha256": data["input_digest"], "source": data["provenance"],
                                                  "sample_ids": data["ids"], "subject_ids": data["subjects"],
                                                  "outcome_name": data["outcome_name"], "exposure_name": data["exposure_name"]},
              "references": copy.deepcopy(REFERENCES)}
    # All numerical summaries must remain portable through the immutable JSON API.
    _digest(result)
    return result


def example():
    """Registered synthetic example; no study-specific results are embedded."""
    rng = np.random.default_rng(261018)
    n = 160
    covariate = rng.normal(size=n)
    exposure = rng.binomial(1, special.expit(.6 * covariate))
    outcome = 3 + 1.2 * exposure + .8 * covariate + .4 * exposure * covariate + rng.normal(0, .8, n)
    return {"method_id": "bayesian_gformula", "synthetic": True,
            "payload": {"sample_ids": ["SIM_" + str(i + 1).zfill(3) for i in range(n)],
                        "outcome": outcome.tolist(), "exposure": exposure.tolist(),
                        "covariates": [[float(c)] for c in covariate], "covariate_names": ["baseline_C"],
                        "outcome_name": "synthetic_continuous_outcome", "exposure_name": "synthetic_binary_exposure",
                        "provenance": {"source_kind": "registered_synthetic_example", "seed": 261018,
                                       "generating_model": "Y=3+1.2*A+0.8*C+0.4*A*C+Normal(0,0.8^2); A~Bernoulli(expit(0.6*C))"}},
            "config": {"estimand": "ATE", "interactions": True, "credible_mass": .95,
                       "effect_delta": .2, "outcome_unit": "synthetic outcome units", "direction": "higher",
                       "design": "observational", "exposure_definition": "Synthetic binary exposure, 1 versus 0",
                       "preexposure_rationale": "The synthetic data-generating model contains baseline C as the only common cause of exposure and outcome.",
                       "population_label": "Synthetic complete-case cohort"}}
