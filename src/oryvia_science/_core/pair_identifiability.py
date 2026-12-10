"""Pairwise carrier-design identifiability and prospective missing measurements.

Frisch-Waugh-Lovell residualization removes the span of the uploaded covariates
and an intercept.  The residual Gram matrix describes OLS design information
at unit residual variance; it is not a fitted genetic effect or a power result.
Candidate measurements append an actual available design row, never an imputed
phenotype.  Public outputs contain ordinary finite JSON values.
"""
from __future__ import annotations

import copy
import hashlib
import math
from numbers import Real

import numpy as np


REFERENCES = [
    {"title": "Partial Time Regressions as Compared with Individual Trends",
     "authors": "Frisch, R. and Waugh, F. V.", "year": 1933,
     "url": "https://doi.org/10.2307/1907330",
     "role": "Partial regression and removal of a covariate span."},
    {"title": "The Frisch-Waugh-Lovell Theorem for Standard Errors",
     "authors": "Ding, P.", "year": 2020,
     "url": "https://arxiv.org/abs/2009.06621",
     "role": "Equivalence of full and residualized regression."},
    {"title": "NumPy matrix_rank documentation",
     "url": "https://numpy.org/doc/stable/reference/generated/numpy.linalg.matrix_rank.html",
     "role": "Dimension- and machine-precision-based SVD rank tolerance."},
]


def _numeric(value, name, ndim):
    try:
        obj = np.asarray(value, dtype=object)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a rectangular numeric array") from exc
    if obj.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimensions")
    if obj.size > 10_000_000:
        raise ValueError(f"{name} exceeds the 10,000,000-value input budget")
    for x in obj.flat:
        if x is not None and (isinstance(x, (bool, np.bool_)) or not isinstance(x, Real)):
            raise ValueError(f"{name} requires numeric values; use null for missing values")
    try:
        arr = np.array(obj, dtype=float, copy=True)
    except (OverflowError, ValueError, TypeError) as exc:
        raise ValueError(f"{name} contains a value outside the supported numeric range") from exc
    if np.isinf(arr).any():
        raise ValueError(f"{name} contains infinity")
    return arr


def _ids(value, name, length):
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError(f"{name} must contain {length} identifiers")
    if any(not isinstance(v, str) or not v.strip() or v != v.strip() for v in value):
        raise ValueError(f"{name} requires nonempty, unpadded string identifiers")
    if len(set(value)) != length:
        raise ValueError(f"{name} contains duplicate identifiers")
    return list(value)


def _positive_int(value, name, maximum):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be an integer")
    try:
        number = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} must be in [1, {maximum}]") from exc
    if not math.isfinite(number) or number != int(number) or not 1 <= int(number) <= maximum:
        raise ValueError(f"{name} must be in [1, {maximum}]")
    return int(number)


def _covariate_design(covariates):
    """Equilibrate only this complete-row design without changing its span.

    Subtract a finite midrange before scaling.  This preserves representable
    variation around a large offset and avoids overflow for opposite extremes.
    Neither unobserved candidate rows nor other pairs enter this transformation.
    """
    n, q = covariates.shape
    out = np.ones((n, q + 1), dtype=float)
    for j in range(q):
        col = covariates[:, j]
        pivot = float(np.min(col)) / 2. + float(np.max(col)) / 2.
        shifted = col - pivot
        magnitude = float(np.max(np.abs(shifted)))
        scaled = shifted / magnitude if magnitude else np.zeros(n, dtype=float)
        centred = scaled - float(np.mean(scaled))
        norm = float(np.linalg.norm(centred))
        out[:, j + 1] = centred / norm if norm else centred
    return out


def _geometry(C, X):
    """Build and equilibrate this raw-covariate subset, then project genotypes."""
    n = len(X)
    if not n:
        return {"observed_n": 0, "covariate_rank": 0, "joint_design_rank": 0,
                "residual_pair_rank": 0, "gram": [[0., 0.], [0., 0.]],
                "information_a": 0., "information_b": 0.,
                "conditional_information_a_given_b": 0.,
                "conditional_information_b_given_a": 0.,
                "condition_number": None, "positive_spectrum_condition_number": None,
                "residual_singular_values": [], "rank_tolerance": 0.,
                "residual_degrees_of_freedom": 0, "both_effects_design_identifiable": False}
    D = _covariate_design(C)
    A = np.column_stack((D, X))
    full_s = np.linalg.svd(A, compute_uv=False)
    tol = float(full_s[0] * max(A.shape) * np.finfo(float).eps)
    U, sd, _ = np.linalg.svd(D, full_matrices=False)
    rd = int(np.count_nonzero(sd > tol))
    Q = U[:, :rd]
    R = X - Q @ (Q.T @ X)
    # A covariate-explained column has no residual information.  Remove its
    # projection roundoff before the pair SVD can rotate it into a retained axis.
    R[:, np.linalg.norm(R, axis=0) <= tol] = 0.
    ur, sr, vh = np.linalg.svd(R, full_matrices=False)
    keep = sr > tol
    rank = int(np.count_nonzero(keep))
    # Projection roundoff must not become apparent residual information.
    R = (ur[:, keep] * sr[keep]) @ vh[keep] if rank else np.zeros_like(X)
    gram = R.T @ R
    information = np.diag(gram)
    conditional = []
    for a, b in ((0, 1), (1, 0)):
        residual = R[:, a].copy()
        if math.sqrt(max(0., float(information[b]))) > tol:
            residual -= R[:, b] * (float(gram[a, b]) / float(information[b]))
        norm = float(np.linalg.norm(residual))
        conditional.append(norm * norm if norm > tol else 0.)
    positive = sr[keep]
    positive_cond = float(positive[0] / positive[-1]) if len(positive) else None
    return {"observed_n": n, "covariate_rank": rd, "joint_design_rank": rd + rank,
            "residual_pair_rank": rank, "gram": gram.tolist(),
            "information_a": float(information[0]), "information_b": float(information[1]),
            "conditional_information_a_given_b": conditional[0],
            "conditional_information_b_given_a": conditional[1],
            "condition_number": positive_cond if rank == 2 else None,
            "positive_spectrum_condition_number": positive_cond,
            "residual_singular_values": sr.tolist(), "rank_tolerance": tol,
            "residual_degrees_of_freedom": n - rd - rank,
            "both_effects_design_identifiable": rank == 2}


def _states(X):
    count = {state: 0 for state in ("00", "01", "10", "11")}
    for a, b in X:
        count[f"{int(a)}{int(b)}"] += 1
    n = len(X)
    same = bool(n and count["01"] + count["10"] == 0)
    complementary = bool(n and count["00"] + count["11"] == 0)
    a_nested = bool(n and count["10"] == 0)
    b_nested = bool(n and count["01"] == 0)
    a_constant = bool(n and (count["00"] + count["01"] in (0, n)))
    b_constant = bool(n and (count["00"] + count["10"] in (0, n)))
    relation = ("no_complete_genotype" if not n else "same" if same else
                "complementary" if complementary else
                "a_nested_in_b" if a_nested else "b_nested_in_a" if b_nested else "distinct")
    return {"n": n, "state_counts": count, "relation": relation,
            "identical": same, "complementary": complementary,
            "a_carriers_subset_of_b": a_nested, "b_carriers_subset_of_a": b_nested,
            "a_constant": a_constant, "b_constant": b_constant}


def _gain(after, before, dimension):
    value = after - before
    tolerance = np.finfo(float).eps * max(1, dimension) * max(1., abs(after), abs(before))
    if abs(value) <= tolerance:
        return 0.
    return float(value)


def analyze_pair_identifiability(payload, config=None):
    """Assess selected binary Hap pairs, keeping original effects unchanged.

    Required payload: genotype[n,p], sample_ids[n], hap_ids[p], phenotype[n],
    pairs=[[hap_a,hap_b], ...]. Optional covariates[n,q], trait, provenance.
    A pair may also be {"hap_a": ..., "hap_b": ..., "pair_id": ...}.
    Only samples missing the phenotype are considered as future measurements.
    """
    if not isinstance(payload, dict):
        raise ValueError("payload must be an object")
    cfg = dict(config or {})
    max_pairs = _positive_int(cfg.get("max_pairs", 128), "max_pairs", 512)
    max_work = _positive_int(cfg.get("max_work_units", 50_000_000), "max_work_units", 500_000_000)
    X = _numeric(payload.get("genotype"), "genotype", 2)
    n, p = X.shape
    if not n or p < 2:
        raise ValueError("genotype requires at least one sample and two Hap columns")
    if np.any(np.isfinite(X) & (X != 0) & (X != 1)):
        raise ValueError("genotype must be binary 0/1; dosage and categorical inputs need an explicit carrier encoding")
    ids = _ids(payload.get("sample_ids"), "sample_ids", n)
    haps = _ids(payload.get("hap_ids"), "hap_ids", p)
    Y = _numeric(payload.get("phenotype"), "phenotype", 1)
    if len(Y) != n:
        raise ValueError("phenotype and genotype sample counts differ")
    if payload.get("covariates") is None:
        C = np.empty((n, 0), dtype=float)
    else:
        C = _numeric(payload["covariates"], "covariates", 2)
        if len(C) != n:
            raise ValueError("covariates and genotype sample counts differ")
    if C.shape[1] > 128:
        raise ValueError("At most 128 covariates are supported in this interactive design diagnostic")
    supplied_pairs = payload.get("pairs")
    if not isinstance(supplied_pairs, (list, tuple)) or not 1 <= len(supplied_pairs) <= max_pairs:
        raise ValueError(f"Select between 1 and {max_pairs} explicit Hap pairs")
    lookup = {h: i for i, h in enumerate(haps)}
    pairs, seen, pair_ids = [], set(), set()
    for i, pair in enumerate(supplied_pairs):
        if isinstance(pair, dict):
            a, b = pair.get("hap_a"), pair.get("hap_b")
            pair_id = pair.get("pair_id", f"pair_{i + 1}")
        elif isinstance(pair, (list, tuple)) and len(pair) == 2:
            a, b = pair
            pair_id = f"pair_{i + 1}"
        else:
            raise ValueError("Each pair must contain hap_a and hap_b")
        if not isinstance(a, str) or not isinstance(b, str) or a not in lookup or b not in lookup or a == b:
            raise ValueError("Each pair must name two different uploaded Hap identifiers")
        if not isinstance(pair_id, str) or not pair_id.strip() or pair_id in pair_ids:
            raise ValueError("pair_id values must be unique nonempty strings")
        key = tuple(sorted((a, b)))
        if key in seen:
            raise ValueError("Duplicate Hap pair, including a reversed duplicate")
        seen.add(key); pair_ids.add(pair_id)
        pairs.append((pair_id, a, b, lookup[a], lookup[b]))
    cov_complete = np.isfinite(C).all(axis=1)
    observed_y = np.isfinite(Y)
    work_units = 0
    masks = []
    for _, _, _, ia, ib in pairs:
        geno_complete = np.isfinite(X[:, [ia, ib]]).all(axis=1)
        observed = geno_complete & cov_complete & observed_y
        candidates = geno_complete & cov_complete & ~observed_y
        rows = int(observed.sum()) + 1
        cols = C.shape[1] + 3
        work_units += (1 + int(candidates.sum())) * rows * cols * min(rows, cols)
        masks.append((geno_complete, observed, candidates))
    if work_units > max_work:
        raise ValueError(f"Estimated work {work_units} exceeds max_work_units={max_work}; select fewer pairs or use a smaller panel")
    output = []
    for (pair_id, a, b, ia, ib), (geno_complete, observed, candidates) in zip(pairs, masks):
        pair_x = X[:, [ia, ib]]
        base = _geometry(C[observed], pair_x[observed])
        candidate_rows = []
        for index in sorted(np.flatnonzero(candidates), key=lambda i: ids[i]):
            after = _geometry(np.vstack((C[observed], C[index])),
                              np.vstack((pair_x[observed], pair_x[index])))
            rank_gain = after["residual_pair_rank"] - base["residual_pair_rank"]
            gain_dimension = max(after["observed_n"], C.shape[1] + 3)
            candidate_rows.append({
                "sample_id": ids[index], "state": f"{int(pair_x[index, 0])}{int(pair_x[index, 1])}",
                "phenotype_status": "missing", "before_residual_rank": base["residual_pair_rank"],
                "after_residual_rank": after["residual_pair_rank"], "rank_gain": rank_gain,
                "adds_identifiable_dimension": rank_gain > 0,
                "breaks_alias": base["residual_pair_rank"] < 2 and after["residual_pair_rank"] == 2,
                "information_gain_a": _gain(after["information_a"], base["information_a"], gain_dimension),
                "information_gain_b": _gain(after["information_b"], base["information_b"], gain_dimension),
                "conditional_information_gain_a": _gain(after["conditional_information_a_given_b"], base["conditional_information_a_given_b"], gain_dimension),
                "conditional_information_gain_b": _gain(after["conditional_information_b_given_a"], base["conditional_information_b_given_a"], gain_dimension),
                "after_geometry": after})
        excluded = {
            "genotype_incomplete_n": int((~geno_complete).sum()),
            "covariates_incomplete_n": int((~cov_complete).sum()),
            "phenotype_missing_n": int((~observed_y).sum()),
            "observed_phenotype_excluded_from_design_n": int((observed_y & ~(geno_complete & cov_complete)).sum()),
            "missing_phenotype_unavailable_design_n": int((~observed_y & ~(geno_complete & cov_complete)).sum()),
            "reason_counts_overlap": True}
        output.append({
            "pair_id": pair_id, "hap_a": a, "hap_b": b,
            "all_genotyped": _states(pair_x[geno_complete]),
            "trait_observed": _states(pair_x[geno_complete & observed_y]),
            "model_observed": _states(pair_x[observed]),
            "geometry": base, "candidate_materials": candidate_rows,
            "candidate_n": len(candidate_rows),
            "single_measurement_alias_breaker_n": sum(r["breaks_alias"] for r in candidate_rows),
            "excluded_counts": excluded,
            "observed_sample_ids": [ids[i] for i in np.flatnonzero(observed)],
            "sample_mask_sha256": hashlib.sha256(observed.tobytes()).hexdigest()})
    return {
        "status": "complete", "analysis_scope": "OLS_DESIGN_IDENTIFIABILITY_NO_EFFECT_FIT",
        "trait": str(payload.get("trait", "")), "pairs": output,
        "input_summary": {"sample_n": n, "hap_n": p, "pair_n": len(pairs),
                          "covariate_n": C.shape[1], "intercept_included": True,
                          "phenotype_observed_n": int(observed_y.sum()),
                          "estimated_svd_work_units": work_units},
        "parameter_origin": {
            "rank_tolerance": "largest full-design singular value × max(n_rows,n_columns) × float64 machine epsilon; applied to covariate and residual singular values and residual-column norms",
            "covariate_scaling": "Each observed or one-row-augmented design is centred and normalized independently from its own complete raw covariate rows; a finite-midrange shift preserves representable small variation at large offsets. Unmeasured candidate rows do not affect the observed design; phenotype values are not used",
            "information": "Residual genotype sum of squares at unit residual variance; no kinship covariance or fitted effect uncertainty is assumed",
            "condition_number": "Largest/smallest residual-design singular value when both columns are identifiable; null for rank deficiency",
            "information_gain_roundoff": "float64 epsilon × max(augmented rows,design columns) × max(1,absolute before/after information); unrelated candidate rows do not enter the tolerance",
            "candidate_selection": "Every missing-phenotype sample with both genotypes and covariates observed; sorted by sample identifier, no score or optimization",
            "max_pairs": max_pairs, "max_work_units": max_work,
            "budget_role": "Interactive computation budgets, not statistical cutoffs"},
        "interpretation": "Carrier-state support and covariate-adjusted design information identify which additional observed design rows can separate the two Hap columns.",
        "measurement_scope": "A predicted rank gain describes design estimability after measuring that sample. It does not predict the phenotype, effect precision, statistical power, or a causal mechanism.",
        "original_effects_changed": False, "provenance": copy.deepcopy(payload.get("provenance", {})),
        "references": copy.deepcopy(REFERENCES)}
