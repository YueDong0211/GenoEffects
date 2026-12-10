"""Closed-form likelihood-power sensitivity conditional on a learnt EB prior."""
from __future__ import annotations

import hashlib
import json
import math
import numpy as np
from scipy.special import logsumexp

REFERENCES = [{
    "title": "Kallioinen et al. (2024). Detecting and diagnosing prior and likelihood sensitivity with power-scaling",
    "url": "https://doi.org/10.1007/s11222-023-10366-5",
    "scope": "Likelihood power only, evaluated analytically for a fixed normal-mixture EB prior; no importance sampling or prior-power diagnostic is claimed.",
}]
FORMULAS = [
    {"id": "robustness.eb_power", "latex": r"p_\alpha(\theta\mid\widehat\beta,s)\propto p_0(\theta)N(\widehat\beta;\theta,s^2)^\alpha,\quad s_\alpha^2=s^2/\alpha",
     "scope": "s is the standard error used in the original EB likelihood, including its fitted tail-matching adjustment. The prior and s are held fixed before applying each likelihood power."},
    {"id": "robustness.eb_power_components", "latex": r"\widetilde\pi_{k,\alpha}\propto\pi_kN(\widehat\beta;0,\tau_k^2+s_\alpha^2),\quad\mu_{k,\alpha}=\frac{\tau_k^2\widehat\beta}{\tau_k^2+s_\alpha^2},\quad\sigma_{k,\alpha}^2=\frac{\tau_k^2s_\alpha^2}{\tau_k^2+s_\alpha^2}",
     "scope": "Exact conditional posterior including zero-point mass; alpha=1 must replay the stored result."},
]


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _hash(value):
    return hashlib.sha256(json.dumps(_plain(value), sort_keys=True, ensure_ascii=False,
                                     allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def power_posterior(beta, se, tau, pi, alpha, *, sign=1, delta=0., credible_mass=.9):
    """p(theta | b)^alpha likelihood: equivalent to se/sqrt(alpha), fixed pi/tau."""
    from engine import mixture_cdf, mixture_sf, mixture_quantile
    from posterior_numeric import gaussian_mixture_mean_sd
    values = [beta, se, alpha, delta, credible_mass]
    if any(isinstance(v, (bool, np.bool_)) or not math.isfinite(float(v)) for v in values):
        raise ValueError("Likelihood-power inputs must be finite numbers")
    beta, se, alpha, delta, credible_mass = map(float, values)
    if se <= 0 or alpha <= 0 or delta < 0 or not .5 < credible_mass < 1 or isinstance(sign, (bool, np.bool_)) or sign not in (-1, 1):
        raise ValueError("Invalid likelihood-power effect, interval or direction")
    tau, pi = np.asarray(tau, float), np.asarray(pi, float)
    if (tau.ndim != 1 or pi.shape != tau.shape or not len(tau)
            or not np.isfinite(tau).all() or not np.isfinite(pi).all()
            or np.any(tau < 0) or np.any(pi < 0) or not np.isclose(pi.sum(), 1., rtol=1e-8, atol=1e-12)):
        raise ValueError("Invalid fixed normal-mixture prior")
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        # Work in a common effect unit. No squared original-unit quantity is
        # formed, so a representable posterior SD survives unit conversions.
        effect_scale=max(abs(beta),se,float(np.max(tau)))
        beta_work=beta/effect_scale; tau_work=tau/effect_scale
        noise_sd=(se/effect_scale)/math.sqrt(alpha)
        marginal_sd=np.hypot(noise_sd,tau_work)
        logs=np.where(pi>0,np.log(pi),-np.inf)-np.log(marginal_sd)-.5*(beta_work/marginal_sd)**2
        normalization = logsumexp(logs)
        if noise_sd <= 0 or not np.isfinite(marginal_sd).all() or not np.isfinite(normalization):
            raise ValueError("Likelihood-power numerical range exceeded")
        weights = np.exp(logs - normalization)
        weights /= weights.sum()
        shrinkage = (tau_work/marginal_sd)**2
        means = sign * shrinkage * beta
        sds = tau*(noise_sd/marginal_sd)
    mean,posterior_sd=gaussian_mixture_mean_sd(weights,means,sds)
    tail = (1 - credible_mass) / 2
    risk = mixture_cdf(delta, weights, means, sds)
    return {
        "alpha": alpha, "benefit_mean": mean,
        "benefit_q05": mixture_quantile(tail, weights, means, sds),
        "benefit_q95": mixture_quantile(tail, weights, means, sds, upper_tail=True),
        "credible_mass": credible_mass, "delta": delta, "posterior_sd": posterior_sd,
        "risk": risk, "prob_benefit_gt_delta": mixture_sf(delta, weights, means, sds),
        "lfsr": min(mixture_cdf(0, weights, means, sds),
                    mixture_sf(0, weights, means, sds, inclusive=True)),
        "point_mass_at_zero": float(weights[sds == 0].sum()),
        "weights": weights.tolist(), "means": means.tolist(), "sds": sds.tolist(),
    }


def build_report(rows, priors, config, *, native=False, remaining_work=None):
    """Select per-trait/model effect-ranked targets without relearning any prior."""
    cfg = config.get("likelihood_power", {})
    enabled = bool(config.get("enabled", True) and cfg.get("enabled", True))
    powers = cfg.get("powers", [.8, 1., 1.25])
    if (not isinstance(powers, list) or not 2 <= len(powers) <= 9
            or any(isinstance(a, bool) or not isinstance(a, (float, int))
                   or not math.isfinite(a) or not .25 <= a <= 4 for a in powers)
            or len(set(powers)) != len(powers) or 1. not in powers):
        raise ValueError("likelihood_power.powers needs 2–9 unique values in [0.25,4], including 1")
    powers = sorted(float(a) for a in powers)
    top = config.get("top_n", 100)
    if isinstance(top, bool) or not isinstance(top, int) or top < 0:
        raise ValueError("Likelihood-power top_n must be a nonnegative integer")
    max_work = config.get("max_total_work", 200000000)
    if isinstance(max_work, bool) or not isinstance(max_work, int) or max_work < 1:
        raise ValueError("Likelihood-power max_total_work must be a positive integer")
    if remaining_work is not None:
        if isinstance(remaining_work, bool) or not isinstance(remaining_work, int) or remaining_work < 0:
            raise ValueError("Likelihood-power remaining_work must be a nonnegative integer")
        max_work = min(max_work, remaining_work)
    report = {
        "schema": "oryvia.eb_likelihood_power.v1", "status": "disabled" if not enabled else "not_available_for_model",
        "config": {"enabled": enabled, "powers": powers, "top_n": top},
        "rows": [], "summary": [], "candidate_n": 0, "performed_n": 0,
        "outside_scope_n": 0, "unavailable_n": 0, "failed_n": 0,
        "resource_limit_n": 0, "work_budget": {"limit": max_work, "used_estimate": 0,
            "definition": "mixture components × powers × 200, accounting for two 80-step mixture-quantile searches and CDF evaluation; remaining additional-diagnostic budget, not a statistical cutoff"},
        "scope": "Conditional normal-mixture EB posterior with the complete-panel learnt prior fixed. Covariance, PCA, K and prior hyperparameters are not refitted. Perturbed settings are diagnostics, not a newly selected model or a joint credible interval.",
        "parameter_provenance": "User-adjustable likelihood-weight stress grid; not estimated biological parameters and not selected by P value or discovery count.",
        "references": REFERENCES,
        "formulas": FORMULAS,
    }
    if not enabled:
        return report
    if native:
        prior_map = {(trait, "native"): prior for trait, prior in priors.items() if isinstance(prior, dict)}
    else:
        prior_map = {(p.get("trait"), p.get("source_model")): p for p in priors}
    groups = {}
    for row in rows:
        if native and row.get("status") != "OK":
            continue
        if not native and row.get("posterior_model") != "single_trait_eb":
            continue
        key = (row.get("trait"), "native" if native else row.get("model"))
        groups.setdefault(key, []).append(row)
    report["candidate_n"] = sum(map(len, groups.values()))
    for key, family in groups.items():
        family = sorted(family, key=lambda r: (-float(r["benefit_mean"]), str(r.get("id", r.get("marker_id", "")))))
        chosen = family[:top] if top else family
        report["outside_scope_n"] += len(family) - len(chosen)
        prior = prior_map.get(key, {})
        if "tau" not in prior or "pi" not in prior or prior.get("converged") is not True:
            report["unavailable_n"] += len(chosen)
            reason = "optimizer_not_converged" if "tau" in prior and "pi" in prior else "normal_mixture_prior_not_available"
            report["summary"].extend({"target_id": str(row.get("id", row.get("marker_id", row.get("pattern", "")))),
                "trait": key[0], "model": key[1], "status": "not_available_for_model", "reason": reason} for row in chosen)
            continue
        frozen_prior = {"tau": prior["tau"], "pi": prior["pi"]}
        prior_sha = _hash(frozen_prior)
        for row in chosen:
            direction = row.get("favorable_direction") if native else row.get("effect_direction")
            mass, delta = row.get("credible_mass", .9), row.get("delta", 0.)
            adjustment = row.get("se_adjustment", "none")
            fit_se = row.get("se_adjusted", None if adjustment == "t_tail_match" else row["se"])
            identity = {"target_id": str(row.get("id", row.get("marker_id", row.get("pattern", "")))),
                        "trait": key[0], "model": key[1], "prior_sha256": prior_sha,
                        "effect_unit": row.get("effect_unit"), "effect_scale": row.get("effect_scale"),
                        "reported_se": row["se"], "se_adjustment": adjustment}
            if (isinstance(fit_se, (bool, np.bool_)) or not isinstance(fit_se, (int, float, np.integer, np.floating))
                    or not math.isfinite(fit_se) or fit_se <= 0):
                report["failed_n"] += 1
                report["summary"].append({**identity, "status": "failed", "reason": "missing_or_invalid_fitted_likelihood_se"})
                continue
            identity["likelihood_se"] = fit_se
            identity["source_effect_sha256"] = _hash({"beta": row["beta"], "reported_se": row["se"], "likelihood_se": fit_se,
                "se_adjustment": adjustment, "prior": frozen_prior, "delta": delta, "credible_mass": mass,
                "effect_direction": direction, "effect_unit": row.get("effect_unit"), "effect_scale": row.get("effect_scale")})
            sign = -1 if direction == "lower" else 1
            identity["effect_direction"] = direction
            identity["effect_space"] = "original_coefficient" if direction not in ("lower", "higher") else "declared_favorable_direction"
            work = len(prior["tau"]) * len(powers) * 200
            if report["work_budget"]["used_estimate"] + work > max_work:
                report["resource_limit_n"] += 1
                report["summary"].append({**identity, "status": "resource_limit", "reason": "likelihood_power_work_budget"})
                continue
            report["work_budget"]["used_estimate"] += work
            try:
                scenario = [dict(identity, **power_posterior(row["beta"], fit_se, prior["tau"], prior["pi"], a,
                            sign=sign, delta=delta, credible_mass=mass)) for a in powers]
                baseline = next(r for r in scenario if r["alpha"] == 1.)
                fields = {field: field for field in ("benefit_mean", "benefit_q05", "benefit_q95", "risk", "lfsr", "posterior_sd", "prob_benefit_gt_delta") if field in row}
                if "point_mass_at_zero" in row:
                    fields["point_mass_at_zero"] = "point_mass_at_zero"
                elif "pointmass" in row:
                    fields["point_mass_at_zero"] = "pointmass"
                errors = {field: abs(baseline[field] - float(row[stored])) for field, stored in fields.items()}
                # The replay tolerance has the effect unit: a fixed floor of
                # one would accept materially wrong results in small units.
                scale = max(abs(float(row["beta"])), float(fit_se))
                probabilities = {"risk", "lfsr", "point_mass_at_zero", "prob_benefit_gt_delta"}
                if any(not math.isfinite(error) or error > (1e-9 if field in probabilities else 1e-8 * scale) for field, error in errors.items()):
                    raise ValueError("alpha=1 does not replay the stored EB posterior")
            except (ValueError, ArithmeticError, FloatingPointError) as exc:
                report["failed_n"] += 1
                report["summary"].append({**identity, "status": "failed", "reason": str(exc)})
                continue
            report["rows"].extend(scenario)
            report["performed_n"] += 1
            report["summary"].append({**identity, "status": "complete", "alpha1_replay_max_error": max(errors.values()), "alpha1_replay_errors": errors,
                "mean_min": min(r["benefit_mean"] for r in scenario), "mean_max": max(r["benefit_mean"] for r in scenario),
                "risk_min": min(r["risk"] for r in scenario), "risk_max": max(r["risk"] for r in scenario),
                "mean_sign_consistent": len({np.sign(r["benefit_mean"]) for r in scenario}) == 1})
    if report["performed_n"]:
        report["status"] = "partial" if any(report[k] for k in ("failed_n", "unavailable_n", "outside_scope_n", "resource_limit_n")) else "complete"
    elif report["failed_n"]:
        report["status"] = "failed"
    elif report["resource_limit_n"]:
        report["status"] = "resource_limit"
    return _plain(report)
