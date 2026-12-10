"""Matched-sample first-stage sensitivity to the units of log1p and library scaling."""
from itertools import permutations, product
import math

import numpy as np
from scipy import linalg, optimize


def _real_array(value, name, ndim):
    a = np.asarray(value, dtype=float)
    if a.ndim != ndim or not np.isfinite(a).all():
        raise ValueError(f"{name} must be a finite {ndim}-dimensional array")
    return a


def _model_basis(score, covariates, kinship):
    n = len(score)
    cov = np.zeros((n, 0)) if covariates is None else _real_array(covariates, "covariates", 2)
    if cov.shape[0] != n:
        raise ValueError("unaligned covariates")
    design = np.column_stack([np.ones(n), cov])
    if n <= design.shape[1] + 1 or np.linalg.matrix_rank(design) != design.shape[1]:
        raise ValueError("covariates need full rank and residual degrees of freedom")
    q = linalg.null_space(design.T)
    if kinship is None:
        rotation, eigenvalues = q.T, np.ones(q.shape[1])
    else:
        k = _real_array(kinship, "kinship", 2)
        if k.shape != (n, n) or not np.allclose(k, k.T, atol=1.e-10, rtol=1.e-10):
            raise ValueError("kinship must be a symmetric n-by-n matrix")
        if linalg.eigvalsh(k, subset_by_index=[0, 0])[0] < -1.e-8 * max(1., np.linalg.norm(k, ord=np.inf)):
            raise ValueError("kinship must be positive semidefinite")
        eigenvalues, v = linalg.eigh(q.T @ k @ q)
        rotation = v.T @ q.T
        eigenvalues = np.maximum(eigenvalues, 0.)
    s = rotation @ score
    if np.linalg.norm(s) <= np.finfo(float).eps * n * max(1., np.linalg.norm(score)):
        raise ValueError("score is constant after adjustment")
    return rotation, s, eigenvalues


def _profile(y, w):
    if np.ptp(w) < 1.e-12:
        return 0.
    def objective(h):
        variance = 1. + h*(w-1.)
        return len(y)*np.log(np.mean(y*y / variance)) + np.log(variance).sum()
    optimum = optimize.minimize_scalar(objective, bounds=(0., .999), method="bounded")
    return float(min([0., optimum.x, .999], key=objective))


def _association(y, s, w, h):
    invvar = 1. / (1. + h*(w-1.))
    information = (s*invvar) @ s
    slope = float((s*invvar) @ y / information)
    rss = float(((y - s*slope)**2) @ invvar)
    df = len(s)-1
    if rss <= np.finfo(float).eps**2 * len(s)**2 * max(np.finfo(float).tiny, np.dot(y, y)):
        raise ValueError("response has no estimable residual variance")
    se = float(np.sqrt(rss / df / information))
    f = (slope/se)**2
    return dict(beta=slope, se=se, F=f, partial_R2=f/(f+df), residual_df=df,
                residual_sd=math.sqrt(rss/df), score_information=float(information), h=h)


def audit_first_stage_scale(expression, reference, score, covariates=None, kinship=None):
    """Two-by-two scale experiment with crossed null-model covariance weights.

    All rows are paired, in identical accession order. expression is the reported
    nonnegative feature, reference is a positive same-unit library scale, score
    is frozen externally, covariates excludes the intercept. kinship, if given,
    is normalized to the usual GRM scale (diagonal about one). Returns numeric
    sensitivity evidence; no scale is selected. Only the two endpoint covariance
    weights are used in the eight counterfactual cells. Confidence intervals for
    downstream causal effects must retain the exposure scale.
    """
    x = _real_array(expression, "expression", 1)
    q = _real_array(reference, "reference", 1)
    g = _real_array(score, "score", 1)
    if not (len(x) == len(q) == len(g)) or np.any(x < 0.) or np.any(q <= 0.):
        raise ValueError("aligned score, nonnegative expression and positive reference required")
    r, s, w = _model_basis(g, covariates, kinship)
    lq = np.log(q)
    log_anchor = float(np.median(lq))
    anchor = math.exp(log_anchor)
    lx = np.full(len(x), -np.inf)
    np.log(x, out=lx, where=x>0.)
    # Evaluate log2(1 + x / [anchor^a * (q/anchor)^b]) without ratio overflow.
    yp = {(a,b): np.logaddexp(0., lx - a*log_anchor - b*(lq-log_anchor))/math.log(2.)
          for a,b in product(range(2), repeat=2)}
    names = {(0,0):"reported_log1p", (1,0):"common_pseudocount",
             (0,1):"library_scaling_only", (1,1):"relative_log1p"}
    projected = {k:r @ (y - np.mean(y)) for k,y in yp.items()}
    for k,y in projected.items():
        if np.linalg.norm(y) <= np.finfo(float).eps * len(x) * max(np.finfo(float).tiny, np.linalg.norm(yp[k]-np.mean(yp[k]))):
            raise ValueError("response has no variation after covariate adjustment")
    weights = [_profile(projected[k],w) for k in [(0,0),(1,1)]]
    cells = {bits:_association(projected[bits[:2]],s,w,weights[bits[2]]) for bits in product(range(2),repeat=3)}
    names_h = ["reported_h","relative_h"]
    fits = {name:{hname:cells[a,b,i] for i,hname in enumerate(names_h)} for (a,b),name in names.items()}
    # Average the change in log(F) when toggling each factor across the six possible orders.
    parts = None
    if all(fit["F"] > 0 and np.isfinite(fit["F"]) for fit in cells.values()):
        contrib = np.zeros(3)
        for order in permutations(range(3)):
            state = [0,0,0]
            for index in order:
                previous = cells[tuple(state)]["F"]
                state[index] = 1
                contrib[index] += (math.log(cells[tuple(state)]["F"]) - math.log(previous))/6.
        parts = dict(zip(["common_pseudocount","sample_specific_scaling","covariance_reweighting"],
                         map(float,contrib),strict=True))
    return dict(n=len(x), n_zero=int(np.sum(x==0)), reference_anchor=anchor,
                reference_range=[float(q.min()),float(q.max())], method="matched_scale_factorial_v1",
                fits=fits, log_F_change_attribution=parts)

