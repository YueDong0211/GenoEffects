"""Combine marker-specific effects from training environments before adaptive shrinkage."""
from itertools import combinations
import math

import numpy as np

if __package__:
    from .engine import _mixture_fit
else:
    from engine import _mixture_fit


def overlap_structure(sites, declarations):
    """Return known independent pairs and conservative sampling-error groups."""
    original = sites[0]
    supplied = declarations.get("calibration_material_ids")
    parent = list(range(len(sites)))

    def group(i):
        while parent[i] != i:
            i = parent[i]
        return i

    independent = []
    material = {k: {str(item).strip() for item in values} for k, values in supplied.items()} if supplied else {}
    for i, j in combinations(range(len(sites)), 2):
        if sites[i] == original or (supplied and material[sites[i]].isdisjoint(material[sites[j]])):
            independent.append((i, j))
        else:
            parent[group(j)] = group(i)
    return independent, [group(i) for i in range(len(sites))]


def fit_donors(source, calibration, declarations, gaussian_fit, check_range):
    sites = [declarations["source_environment"].strip(), *sorted({row["environment"] for row in calibration})]
    columns = {site: i for i, site in enumerate(sites)}
    markers = {row["marker"]: i for i, row in enumerate(source)}
    b = np.full((len(sites), len(markers)), np.nan)
    se = np.full_like(b, np.nan)
    for row in source:
        idx = markers[row["marker"]]
        b[0, idx], se[0, idx] = row["beta"], row["se"]
    for row in calibration:
        site, idx = columns[row["environment"]], markers[row["marker"]]
        b[site, idx], se[site, idx] = row["beta"], row["se"]
    present = np.isfinite(b)
    scale = float(max(np.max(np.abs(b[present])), np.max(se[present])))
    b = b / scale
    se = se / scale
    check_range(b[present], se[present])
    pairs, groups = overlap_structure(sites, declarations)
    pair_summaries = []
    for left, right in pairs:
        mask = present[left] & present[right]
        if not mask.any():
            continue
        diff = b[left, mask] - b[right, mask]
        moment = .5 * (diff**2 - se[left, mask]**2 - se[right, mask]**2)
        pair_summaries.append(dict(environments=[sites[left], sites[right]], shared_markers=int(mask.sum()),
                                   moment_scaled=float(moment.mean())))
    if not pair_summaries:
        raise ValueError("No independent training-environment pair with comparable markers")
    tau2 = max(0., math.fsum(x["moment_scaled"] for x in pair_summaries) / len(pair_summaries))
    count = present.sum(axis=0)
    b = np.where(present, b, 0.)
    se = np.where(present, se, 0.)
    def summarize(weights):
        mean = (weights*b).sum(axis=0)
        sampler = np.zeros_like(mean)
        for block in sorted(set(groups)):
            subset = np.asarray(groups) == block
            sampler += ((weights[subset]*se[subset]).sum(axis=0))**2
        environ = tau2*(weights*weights).sum(axis=0)
        return mean, np.sqrt(sampler+environ), sampler, environ

    avg, pooled_se, sampler, environ = summarize(present/count)
    variance = np.where(present, se**2 + tau2, np.inf)
    # Column scaling keeps the smallest denominator at 1 before normalisation.
    raw_weight = np.min(variance, axis=0) / variance
    iv, iv_se, _, _ = summarize(raw_weight/raw_weight.sum(axis=0))
    check_range(avg, pooled_se)
    _, _, _, meta = _mixture_fit(avg, pooled_se, {})
    if not meta["converged"]:
        raise ValueError("ASH prior did not converge on pooled training effects")
    pi, tau = np.asarray(meta["pi"]), np.asarray(meta["tau"])
    active = pi > 0
    data = {}
    for idx, row in enumerate(source):
        item = {k:v for k,v in row.items() if k not in ("marker","trait","environment","beta","se")}
        item.update(beta=float(avg[idx]*scale), se=float(pooled_se[idx]*scale),
                    iv_beta=float(iv[idx]*scale), iv_se=float(iv_se[idx]*scale),
                    donor_count=int(count[idx]), sampling_variance_upper_scaled=float(sampler[idx]),
                    environment_mean_variance_scaled=float(environ[idx]))
        data[row["marker"]] = item
    pars = dict(a=1., h2=tau2, t=0., status="donor_pool")
    return dict(source_scale=scale, markers=data, pi=pi[active].tolist(), tau_scaled=tau[active].tolist(),
                gaussian_variance_scaled=gaussian_fit(avg, pooled_se), tau2_scaled=tau2,
                independent_pairs=pair_summaries, sampling_blocks=[[sites[i] for i,v in enumerate(groups) if v==g] for g in sorted(set(groups))],
                fits={name:dict(pars) for name in ("identity","gaussian","raw","ivw")})
