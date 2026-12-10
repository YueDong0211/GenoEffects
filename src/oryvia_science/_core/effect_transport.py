"""Predict independent cross-environment remeasurements from frozen per-marker source effects.

The slopes, drift variances, and source-amplitude variances below describe replication
of marginal effects. They do not change the source posterior or infer causal effects.
"""
from __future__ import annotations

import csv
import math
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from decimal import Decimal
from fractions import Fraction
from collections.abc import Mapping

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp, ndtr, ndtri

if __package__:
    from .engine import _mixture_fit, normal_repeat_positive_probability, _posterior_probability_fields
    from .numeric_json import finite_scalar
    from .posterior_numeric import gaussian_mixture_tail_quantile
    from .posterior_numeric import gaussian_scale_log_ratios, gaussian_scale_posterior_moments
else:
    from engine import _mixture_fit, normal_repeat_positive_probability, _posterior_probability_fields
    from numeric_json import finite_scalar
    from posterior_numeric import gaussian_mixture_tail_quantile
    from posterior_numeric import gaussian_scale_log_ratios, gaussian_scale_posterior_moments


SCHEMA = "oryvia.effect_transport.v1"
MODELS = ("identity", "h", "h_t", "a_h", "a_h_t", "gaussian", "zero", "raw", "raw_a_h_t", "gaussian_a_h_t", "zero_h")
SIGNED_MODELS = ("signed_a_h_t", "raw_signed_a_h_t", "gaussian_signed_a_h_t")
DECLARATIONS = ("same_effect_allele", "same_effect_scale", "independent_source_calibration",
                "calibration_precedes_target")
ALIGNMENT = ("effect_allele", "other_allele", "unit", "genome_build", "ploidy")
LOG2PI = math.log(2 * math.pi)
POOLED_NAMES = {"identity": "pooled_ash", "gaussian": "pooled_gaussian", "raw": "pooled_mean", "ivw": "pooled_ivw"}
# Plain-language conditions under which predictive intervals and direction
# probabilities are calibrated. Saved in every frozen model.
ASSUMPTIONS = {
    "source_prior_plug_in": "The source-trait mixture prior (weights pi on a fixed SD grid) is estimated once and then used as if known; its estimation uncertainty is not added to predictive intervals or direction probabilities.",
    "standard_errors_fixed": "Source, calibration and target standard errors are treated as exact sampling SDs (normal likelihood).",
    "markers_independent": "Markers are combined as if independent in the source prior fit and in the calibration likelihood (composite likelihood); linkage disequilibrium between markers is not modelled, so parameter uncertainty is understated when markers are correlated.",
    "environment_exchangeable": "The new environment is assumed to behave like the calibration environments: one common slope a, drift variance h2 and amplitude term t per trait. A reversal that occurs only in the new environment cannot be anticipated.",
    "primary_method": "Scores of all candidate models on the same independent replicate are a comparison, not a validation of whichever looks best. Only the prespecified primary_method, if declared before scoring, is a confirmatory result.",
}


def _material_key(value):
    """Comparison key for material IDs: Unicode NFKC, case-folded, internal whitespace collapsed."""
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _name(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty identifier")
    return value.strip()


def _number(value, field, positive=False):
    if isinstance(value, (bool, np.bool_)) or value is None:
        raise ValueError(f"{field} must be a finite number")
    x = finite_scalar(str(value) if isinstance(value, Decimal) else value, field)
    if not isinstance(value, str) and x == 0. and value != 0:
        raise ValueError(f"{field} underflows binary64 to zero")
    if not math.isfinite(x) or (positive and x <= 0):
        raise ValueError(f"{field} must be finite" + (" and positive" if positive else ""))
    return x


def _rows(table, kind):
    if isinstance(table, (str, Path)):
        with Path(table).open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, delimiter="\t", strict=True)
            if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
                raise ValueError(f"{kind} TSV needs unique column names")
            records = list(reader)
            if any(None in record or None in record.values() for record in records):
                raise ValueError(f"{kind} TSV row has a different field count than its header")
            return _rows(records, kind)
    if isinstance(table, Mapping) or table is None:
        raise ValueError(f"{kind} expects an array of rows or a TSV path")
    out, seen = [], set()
    for i, row in enumerate(table, 1):
        if not isinstance(row, Mapping) or None in row:
            raise ValueError(f"{kind} row {i} has invalid columns")
        trait, marker = (_name(row.get(k), k) for k in ("trait", "marker"))
        env = _name(row.get("environment"), "environment") if kind == "calibration" else ""
        if kind != "calibration" and "environment" in row:
            env = _name(row["environment"], "environment")
        key = (trait, marker, env if kind != "source" else "")
        if key in seen:
            raise ValueError(f"{kind}: duplicate trait/marker/environment {key!r}")
        seen.add(key)
        result = dict(trait=trait, marker=marker, environment=env,
                      se=_number(row.get("se"), "se", positive=True))
        if kind != "target":
            result["beta"] = _number(row.get("beta"), "beta")
        elif row.get("beta") not in (None, ""):
            raise ValueError("target rows accept measurement precision; remove target beta before prediction")
        for field in ALIGNMENT:
            if field in row:
                value = row[field]
                if field == "ploidy":
                    _number(value, field, positive=True)
                    # Ploidy is an exact alignment identifier. A float would alias
                    # distinct large integers or turn a nearby decimal into an integer.
                    token = str(value).strip()
                    magnitude = Fraction(token)
                    if magnitude.denominator != 1:
                        raise ValueError("ploidy must be an integer")
                    result[field] = str(magnitude.numerator)
                else:
                    result[field] = _name(value, field)
        if result.get("effect_allele") is not None and result.get("effect_allele")==result.get("other_allele"):
            raise ValueError("effect_allele and other_allele must be distinct")
        out.append(result)
    if not out:
        raise ValueError(f"{kind} table has no rows")
    return out


def _match(source, row):
    for field in ALIGNMENT:
        if source.get(field) != row.get(field):
            raise ValueError(f"{field} missing or inconsistent for {row['trait']}/{row['marker']}")


def _check_design(declarations, source, calibration):
    if not isinstance(declarations, Mapping):
        raise ValueError("declarations must be a mapping")
    for k in DECLARATIONS:
        if declarations.get(k) is not True:
            raise ValueError("explicit study design confirmation required: " + k)
    env = _name(declarations.get("source_environment"), "source_environment")
    sites = sorted({r["environment"] for r in calibration})
    if env in sites or any(r["environment"] not in ("",env) for r in source):
        raise ValueError("source and calibration environments must be distinct and explicitly named")
    source_ids = declarations.get("source_material_ids")
    calibration_ids = declarations.get("calibration_material_ids")
    has_ids = source_ids is not None or calibration_ids is not None
    unavailable = declarations.get("material_ids_unavailable", False)
    if not isinstance(unavailable, bool):
        raise ValueError("material_ids_unavailable must be a boolean")
    if has_ids and unavailable:
        raise ValueError("material_ids_unavailable contradicts supplied material IDs")
    material_ids = None
    if has_ids:
        if not isinstance(calibration_ids,Mapping) or set(calibration_ids) != set(sites):
            raise ValueError("calibration_material_ids must cover every calibration environment")
        original = _material_names(source_ids)
        by_site = {site:_material_names(calibration_ids[site]) for site in sites}
        if any(set(original) & set(ids) for ids in by_site.values()):
            raise ValueError("source and calibration materials overlap (IDs compared after case folding and whitespace normalization)")
        shared = {s:sum(bool(set(ids) & set(by_site[t])) for t in sites if s != t) for s,ids in by_site.items()}
        material_ids = {"source": sorted(original.values()),
                        "calibration": {site: sorted(by_site[site].values()) for site in sites}}
    else:
        shared = None
    audit = ("checked_supplied_ids" if has_ids else "declared_unavailable_not_checked" if unavailable
             else "not_checked_no_ids_supplied")
    study = {"source_environment":env, "calibration_environments":sites,
            "material_audit":audit,
            "material_id_comparison":"NFKC_casefold_whitespace_collapsed" if has_ids else None,
            "other_calibration_environments_sharing_ids":shared,
            **{k:True for k in DECLARATIONS}}
    if material_ids is not None:
        study["material_ids"] = material_ids
    if not has_ids:
        study["warnings"] = ["Independence of source, calibration and replicate materials rests only on the investigator's declaration; no material IDs were compared."]
    return study


def _material_names(vals):
    """Map normalized comparison keys to the IDs as supplied; reject near-duplicates."""
    if not isinstance(vals,(tuple,list)) or not vals:
        raise ValueError("material IDs must be a nonempty list")
    ids = {}
    for x in vals:
        name = _name(x,"material ID")
        key = _material_key(name)
        if key in ids:
            raise ValueError("duplicate material ID within an environment (after case folding and whitespace normalization): "+name)
        ids[key] = name
    return ids


def _primary_method(declarations, signed, pool):
    """Validate the optional prespecified primary model against the frozen candidate names."""
    available = list(MODELS) + (list(SIGNED_MODELS) if signed else []) + (list(POOLED_NAMES.values()) if pool else [])
    primary = declarations.get("primary_method")
    if primary is None:
        return None, available
    if not isinstance(primary, str) or primary not in available:
        raise ValueError("primary_method must be one of: " + ", ".join(available))
    return primary, available


def _single_gaussian(b, s):
    """One-normal marginal-likelihood fit on the same source markers and normalized units."""
    hi = float(np.max(np.square(b)))
    if hi == 0:
        return 0.
    ss = s*s
    def objective(v):
        with np.errstate(over="ignore"):
            return float(.5*np.mean(np.log(ss+v) + b*b/(ss+v)))
    low = min(float(np.min(ss))*1e-10, hi)
    grid = np.r_[0.,np.geomspace(low, hi, 240)] if low<hi else np.array([0.,hi])
    scores = np.array([objective(v) for v in grid])
    options = [(scores[0],0.),(scores[-1],hi)]
    # Bounds include every local grid minimum; zero is a separate admissible variance.
    for i in range(1,len(grid)-1):
        if scores[i]<=scores[i-1] and scores[i]<=scores[i+1]:
            result=minimize_scalar(objective,bounds=(grid[i-1],grid[i+1]),method="bounded",
                                   options={"xatol":max(np.spacing(grid[i]),1e-15*(grid[i+1]-grid[i-1]))})
            if result.success:
                options.append((result.fun,result.x))
    return float(min(options)[1])


def _posterior(b, s, tau, pi, *, return_log=False):
    tau,pi=np.asarray(tau,float),np.asarray(pi,float)
    if (tau.ndim!=1 or tau.shape!=pi.shape or not len(tau) or not np.isfinite(tau).all()
        or np.any(np.diff(tau)<=0) or tau[0]<0 or not np.isfinite(pi).all() or np.any(pi<=0)
        or not np.isclose(pi.sum(),1.,rtol=0,atol=1e-10)):
        raise ValueError("invalid frozen mixture grid or weights")
    lw = gaussian_scale_log_ratios(b,s,tau) + np.log(pi)[None,:]
    lw -= logsumexp(lw,axis=1,keepdims=True)
    w = np.exp(lw)
    mu, sd = gaussian_scale_posterior_moments(b,s,tau,w)
    return (w,mu,sd,lw) if return_log else (w,mu,sd)


def _in_source_units(values, unit):
    values = np.asarray(values, dtype=float)
    with np.errstate(under="ignore", over="ignore"):
        scaled = values / unit
    if not np.isfinite(scaled).all() or np.any((values != 0.) & (scaled == 0.)):
        raise ValueError("Effect or SE is not representable on the common source scale")
    return scaled


def _eligible_numeric(b,s):
    # Nondimensionalization protects ordinary arbitrary unit conversions. Reject
    # unsupported *relative* scales explicitly before quadratic losses underflow.
    if not (np.isfinite(b).all() and np.isfinite(s).all() and np.all(s>1e-140)
            and np.max(np.abs(b))<1e140 and np.max(s)<1e140):
        raise ValueError("effect/SE dynamic range exceeds the supported floating-point domain")


def _fit_models(p, y, r, environment, only_width=False, *, allow_sign_reversal=False, log_weights=None):
    w,mu,sd = p
    centers = np.sum(w*mu,axis=1)
    counts = Counter(environment)
    obs_weight=np.array([1/(len(counts)*counts[e]) for e in environment])
    u = max(np.sqrt(float(obs_weight @ (y*y))), np.sqrt(float(obs_weight @ (r*r))),
            np.sqrt(float(obs_weight @ np.sum(w*(mu*mu+sd*sd),axis=1))))
    # q is h2 / u2. t is rescaled separately so its optimizer coordinate
    # has the scale of the predicted error it adds.
    mu,sd,y,r,m = mu/u,sd/u,y/u,r/u,centers/u
    amp=m*m
    amp_mean=float(obs_weight@amp)
    informative_a=amp_mean>64*np.finfo(float).eps
    candidate_amp=amp/amp_mean if informative_a else np.zeros_like(amp)
    informative_t=informative_a and float(obs_weight@((candidate_amp-1)**2))>1e-12
    with np.errstate(divide="ignore"):
        logw = np.log(w) if log_weights is None else log_weights
    compvar=sd*sd
    def loss(x):
        a,q,k=x
        var=(a*a)*compvar+(r*r+q+k*candidate_amp)[:,None]
        d=y[:,None]-a*mu
        with np.errstate(over="ignore",divide="ignore",invalid="ignore"):
            z=d/np.sqrt(var)
            logcomp=logw-.5*(LOG2PI+np.log(var)+z*z)
            logp=logsumexp(logcomp,axis=1)
            if not np.isfinite(logp).all():
                return np.inf,np.zeros(3)
            resp=np.exp(logcomp-logp[:,None])
            # Derivatives are zero for components with numerically zero responsibility.
            dc=np.where(resp>0,resp*(z*z-1)/var,0.)
            dl_da=np.where(resp>0,resp*d*mu/var,0.)+a*dc*compvar
            sums=dc.sum(1)
            grad=-np.array([obs_weight@dl_da.sum(1),.5*(obs_weight@sums),
                            .5*(obs_weight@(sums*candidate_amp))])
        return -float(obs_weight@logp),grad
    identity=np.array([1.,0.,0.])
    fits={}
    fitted={}
    candidates_by_model = [("identity", ()), ("h", ("identity",)), ("h_t", ("h",)),
                           ("a_h", ("h",)), ("a_h_t", ("h_t", "a_h"))]
    if allow_sign_reversal:
        candidates_by_model.append(("signed_a_h_t", ("a_h_t",)))
    for name, parents in candidates_by_model:
        if only_width and name not in ("identity","h"):
            continue
        signed = name == "signed_a_h_t"
        slope = (signed or name.startswith("a_")) and informative_a
        amp_fit=name.endswith("_t") and informative_t
        free=[i for i,q in enumerate((slope, name!="identity", amp_fit)) if q]
        constrained=[]
        if (signed or name.startswith("a_")) and not informative_a:constrained.append("a_fixed_insufficient_source_mean")
        if name.endswith("_t") and not informative_t:constrained.append("t_fixed_constant_source_amplitude")
        initial=[fitted[parent] for parent in parents] or [identity]
        candidates=[(loss(x)[0],x.copy()) for x in initial]
        successes=0
        if free:
            starts=initial+[np.array([.5 if slope else 1.,.1,.1 if amp_fit else 0.]),
                            np.array([0. if slope else 1.,1.,1. if amp_fit else 0.])]
            if signed and slope:
                # Opposite-side starts matter for the non-concave mixture objective.
                # Reflect the nested fit as well as exploring a boundary and the interior.
                starts += [x * np.array([-1., 1., 1.]) for x in starts if x[0] > 0]
                starts.append(np.array([-1., 0., 0.]))
            def expand(z):
                x=identity.copy();x[free]=z;return x
            def target(z):
                value,jac=loss(expand(z))
                return value,jac[free]
            bounds=[((-1., 1.) if signed else (0., 1.)) if i==0 else (0.,None) for i in free]
            for x in starts:
                result=minimize(target,x[free],jac=True,method="L-BFGS-B",bounds=bounds,
                                options={"ftol":1e-12,"gtol":1e-8,"maxiter":200})
                if result.success and np.isfinite(result.fun):
                    successes+=1; candidates.append((float(result.fun),expand(result.x)))
            if not successes:
                raise ValueError("transport optimization did not converge for "+name)
        value,x=min(candidates,key=lambda item:item[0])
        if not np.isfinite(value):
            raise ValueError("transport likelihood cannot be evaluated for "+name)
        fitted[name]=x
        fits[name]=dict(a=float(x[0]),h2=float(x[1]*(u*u)),t=float(x[2]/amp_mean) if amp_fit else 0.,
                        status=";".join(constrained) if constrained else "ok",
                        training_log_density_scaled=-value-math.log(u),successful_starts=successes)
    return fits


def train(source, calibration, declarations):
    """Fit independent per-trait source priors and nested transfer candidates. No target observations."""
    source, calibration = _rows(source,"source"), _rows(calibration,"calibration")
    study = _check_design(declarations,source,calibration)
    signed = declarations.get("allow_sign_reversal", False)
    if not isinstance(signed, bool):
        raise ValueError("allow_sign_reversal must be a boolean")
    if signed:
        study["allow_sign_reversal"] = True
    pool = declarations.get("pool_environments", False)
    if not isinstance(pool, bool):
        raise ValueError("pool_environments must be a boolean")
    primary, available = _primary_method(declarations, signed, pool)
    study["primary_method"] = primary
    study["primary_method_status"] = "prespecified_before_scoring" if primary else "not_prespecified_all_methods_are_comparisons"
    study["candidate_methods"] = available
    by_trait=defaultdict(list); reps=defaultdict(list)
    for row in source: by_trait[row["trait"]].append(row)
    for row in calibration: reps[row["trait"]].append(row)
    if set(reps)!=set(by_trait):
        raise ValueError("source and calibration must cover the same trait names")
    result={}
    for trait in sorted(by_trait):
        data=sorted(by_trait[trait],key=lambda row:row["marker"])
        held=sorted(reps[trait],key=lambda row:(row["environment"],row["marker"]))
        for field in ("unit","ploidy","genome_build"):
            if len({row.get(field) for row in data})>1:
                raise ValueError(f"all source markers for trait {trait} require consistent {field}")
        marker_idx={row["marker"]:i for i,row in enumerate(data)}
        subset=[]
        for row in held:
            if row["marker"] not in marker_idx: raise ValueError("unmatched calibration marker "+row["marker"])
            i=marker_idx[row["marker"]]; _match(data[i],row); subset.append(i)
        b,s=(np.array([row[key] for row in data]) for key in ("beta","se"))
        unit=max(float(np.max(np.abs(b))),float(np.max(s)))
        b,s=_in_source_units(b,unit),_in_source_units(s,unit)
        _eligible_numeric(b,s)
        y,r=(_in_source_units([row[key] for row in held],unit) for key in ("beta","se"))
        _eligible_numeric(y,r)
        # Default objective: Stephens (2017) null-biased penalty, as in the core engine.
        w,mu,sd,meta,logw=_mixture_fit(b,s,{},return_log_weights=True)
        if not meta["converged"]: raise ValueError("source ASH did not converge for trait "+trait)
        source_prior=dict(prior=meta["mixture_prior"]["prior"],null_weight=meta["mixture_prior"]["null_weight"],
                          objective=meta["mixture_prior"]["objective"],reference=meta["mixture_prior"]["reference"],
                          final_optimality_gap=meta["final_optimality_gap"],grid_source=meta["grid_source"])
        pi,tau=np.asarray(meta["pi"]),np.asarray(meta["tau"])
        active=pi>0
        p=tuple(z[np.asarray(subset)][:,active] for z in (w,mu,sd))
        env=[row["environment"] for row in held]
        fits=_fit_models(p,y,r,env,allow_sign_reversal=signed,log_weights=logw[np.asarray(subset)][:,active])
        ix=np.asarray(subset)
        var_g=_single_gaussian(b,s)
        kk=var_g/(var_g+s*s)
        ww=np.ones((len(ix),1))
        raw_fit=_fit_models((ww,b[ix,None],s[ix,None]),y,r,env,allow_sign_reversal=signed)
        gau_fit=_fit_models((ww,(kk*b)[ix,None],(np.sqrt(kk)*s)[ix,None]),y,r,env,allow_sign_reversal=signed)
        zeros=np.zeros_like(ww)
        null_fit=_fit_models((ww,zeros,zeros),y,r,env,only_width=True)
        fits.update(raw=raw_fit["identity"],raw_a_h_t=raw_fit["a_h_t"],
                    gaussian=gau_fit["identity"],gaussian_a_h_t=gau_fit["a_h_t"],
                    zero=dict(null_fit["identity"],a=0.),zero_h=dict(null_fit["h"],a=0.))
        if signed:
            fits.update(raw_signed_a_h_t=raw_fit["signed_a_h_t"],
                        gaussian_signed_a_h_t=gau_fit["signed_a_h_t"])
        src={row["marker"]:{key:row[key] for key in ["beta","se",*ALIGNMENT] if key in row} for row in data}
        result[trait]=dict(source_scale=unit,pi=pi[active].tolist(),tau_scaled=tau[active].tolist(),
                           gaussian_variance_scaled=var_g,markers=src,source_prior=source_prior,
                           fits=fits,calibration_environments=dict(sorted(Counter(env).items())),
                           site_support="single_environment" if len(set(env))==1 else "multiple_environments",
                           source_marker_count=len(data),matched_calibration_marker_count=len(set(subset)))
        if pool:
            if __package__:
                from .donor_pool import fit_donors
                from .point_decisions import fit_point_policies
            else:
                from donor_pool import fit_donors
                from point_decisions import fit_point_policies
            result[trait]["donor_pool"] = fit_donors(data, held, declarations, _single_gaussian, _eligible_numeric)
            source_means = (w*mu).sum(axis=1)[ix]
            result[trait]["source_point_policies"] = {
                "identity": fit_point_policies(source_means,y,env),
                "raw": fit_point_policies(b[ix],y,env)}

    return dict(schema="oryvia.effect_transport.v2" if pool else SCHEMA, study=study, traits=result, variance_units="h2 is in squared source_scale units; t and a are dimensionless",
                score_units="training_log_density_scaled is per source_scale; subtract log(source_scale) for native units",
                assumptions=dict(ASSUMPTIONS))



def _quantiles(w, mu, sd, requests):
    """Batch central intervals. Refine poorly conditioned rows in log tails."""
    result = []
    active = w > 0
    eps = np.finfo(float).eps
    for tail, upper in requests:
        z = -ndtri(tail) if upper else ndtri(tail)
        q = mu + z * sd
        lo = np.min(np.where(active, q, np.inf), axis=1)
        hi = np.max(np.where(active, q, -np.inf), axis=1)
        if np.array_equal(lo, hi):
            result.append(lo)
            continue
        for _ in range(64):
            if np.all(np.nextafter(lo, hi) >= hi):
                break
            mid = lo * .5 + hi * .5
            zmid = (mid[:, None] - mu) / sd
            cumulative = np.sum(w * ndtr(-zmid if upper else zmid), axis=1)
            below = cumulative > tail if upper else cumulative < tail
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        center = lo * .5 + hi * .5
        # A nearly flat CDF (e.g. a gap between two separated modes) can
        # round to the requested probability on a whole interval.
        standardized = (center[:, None] - mu) / sd
        with np.errstate(over="ignore", under="ignore"):
            slope_indicator = np.sum(w * np.exp(-.5 * standardized**2), axis=1)
        unresolved = (np.nextafter(lo, hi) < hi) | (slope_indicator <= 64 * eps)
        for row in np.flatnonzero(unresolved):
            center[row] = gaussian_mixture_tail_quantile(w[row], mu[row], sd[row], tail, upper=upper)
        result.append(center)
    return result


def _fraction_sd(variance):
    """Square root without first rounding the physical variance to binary64."""
    if not variance:
        return 0.
    exponent = (variance.numerator.bit_length() - variance.denominator.bit_length()) // 2
    power = Fraction(2) ** exponent
    return math.ldexp(math.sqrt(float(variance / (power * power))), exponent)


def _narrow_geometry(fit, reference, row, base, weights, log_weights, params, unit, observed):
    """Resolve the native origin before subtracting nearby observations or centers."""
    F = Fraction.from_float
    unit = F(unit)
    a, h2, t = map(F, params)
    beta_key, se_key = ("iv_beta", "iv_se") if base == "ivw" else ("beta", "se")
    beta = F(_number(reference[beta_key], beta_key))
    source_var = F(_number(reference[se_key], se_key, positive=True)) ** 2
    if base in ("raw", "ivw"):
        gains = [Fraction(1)]
    elif base == "zero":
        gains = [Fraction(0)]
    else:
        prior_vars = ([F(float(fit["gaussian_variance_scaled"])) * unit**2] if base == "gaussian" else
                      [(F(float(tau)) * unit)**2 for tau in fit["tau_scaled"]])
        gains = [v / (v + source_var) for v in prior_vars]

    mass = [F(float(w)) for w in weights]
    total = sum(mass)
    source_mean = beta * sum(w * gain for w, gain in zip(mass, gains)) / total
    centers = [a * beta * gain for gain in gains]
    mean = a * source_mean
    drift = h2 * unit**2 + t * source_mean**2
    variances = [a*a * source_var * gain + drift for gain in gains]
    target_var = F(float(row["se"])) ** 2
    pred_sds = np.array([_fraction_sd(v + target_var) for v in variances])
    variance = sum(w * (v + (center-mean)**2) for w,v,center in zip(mass,variances,centers)) / total
    # Component counts are small; keep a well-supported origin for both tails.
    cumulative = Fraction(0)
    for k in sorted(range(len(centers)), key=centers.__getitem__):
        cumulative += mass[k]
        if 2*cumulative >= total:
            anchor = centers[k]
            break
    deltas = np.array([[float(center - anchor) for center in centers]])
    relative = _quantiles(weights[None,:], deltas, pred_sds[None,:],
                          ((.05, False), (.05, True), (.025, False), (.025, True)))
    offsets = [float(q[0]) for q in relative]
    endpoints = [float(anchor + F(v)) for v in offsets]
    density = None
    if observed:
        y = F(float(row["beta"]))
        with np.errstate(over="ignore"):
            z = np.array([float(y-c) for c in centers]) / pred_sds
            density = float(logsumexp(log_weights - np.log(pred_sds) - .5*(LOG2PI + z*z)))
    return anchor, offsets, endpoints, float(mean), _fraction_sd(variance), _fraction_sd(variance+target_var), density


def _row_block(fit, rows, observed, methods=MODELS):
    unit=_number(fit["source_scale"],"frozen source_scale",True)
    src=[fit["markers"][row["marker"]] for row in rows]
    for reference,row in zip(src,rows):_match(reference,row)
    b=_in_source_units([_number(q["beta"],"frozen beta") for q in src],unit)
    s=_in_source_units([_number(q["se"],"frozen se",positive=True) for q in src],unit)
    r=_in_source_units([row["se"] for row in rows],unit)
    _eligible_numeric(b,s);_eligible_numeric(b,r)
    if observed:
        y=_in_source_units([row["beta"] for row in rows],unit)
        _eligible_numeric(y,r)
    w,mu,sd,source_logw=_posterior(b,s,fit["tau_scaled"],fit["pi"],return_log=True)
    single_w=np.ones((len(b),1))
    zero=np.zeros_like(single_w)
    g=_number(fit["gaussian_variance_scaled"],"frozen Gaussian variance")
    if g<0:raise ValueError("invalid Gaussian variance")
    k=g/(g+s*s)
    priors={"native":(w,mu,sd),"raw":(single_w,b[:,None],s[:,None]),
            "gaussian":(single_w,(k*b)[:,None],(np.sqrt(k)*s)[:,None]),
            "zero":(single_w,zero,zero)}
    out=[[] for row in rows]
    if "ivw" in methods:
        iv_b = _in_source_units([_number(q["iv_beta"], "pooled IV effect") for q in src],unit)
        iv_s = _in_source_units([_number(q["iv_se"], "pooled IV uncertainty", True) for q in src],unit)
        _eligible_numeric(iv_b, iv_s)
        priors["ivw"] = (single_w, iv_b[:,None], iv_s[:,None])
    for name in methods:
        base=name.split("_",1)[0]
        ww,cm,cs=priors.get(base,priors["native"])
        params=fit["fits"].get(name)
        if not isinstance(params,Mapping):raise ValueError("missing frozen candidate "+name)
        a,h2,t=(_number(params[key],key) for key in ("a","h2","t"))
        min_slope = -1. if name in SIGNED_MODELS else 0.
        if not (min_slope<=a<=1 and h2>=0 and t>=0):raise ValueError("invalid transfer parameters")
        m=np.sum(ww*cm,axis=1)
        centers=a*cm
        scales=np.hypot(a*cs,np.hypot(math.sqrt(h2),math.sqrt(t)*np.abs(m))[:,None])
        avg=a*m
        latent_sd=np.hypot(np.linalg.norm(np.sqrt(ww)*scales,axis=1),
                           np.linalg.norm(np.sqrt(ww)*(centers-avg[:,None]),axis=1))
        preds=np.hypot(scales,r[:,None])
        logw = np.zeros_like(ww) if base in priors and base != "native" else source_logw
        log_positive, log_negative = normal_repeat_positive_probability(
            ww, centers, scales, r, return_complement=True, return_log=True, log_weights=logw)
        # A weighted median of component centers has at least 1/4 of the
        # continuous mixture on each side. It is inside both central intervals,
        # even when a distant low-weight component pulls the mixture mean away.
        order = np.argsort(centers, axis=1)
        sorted_mass = np.take_along_axis(ww, order, axis=1).cumsum(axis=1)
        middle = np.argmax(sorted_mass >= .5 * sorted_mass[:, -1:], axis=1)
        anchor = centers[np.arange(len(centers)), order[np.arange(len(centers)), middle]]
        relative = _quantiles(ww, centers-anchor[:,None], preds,
                              ((.05, False), (.05, True), (.025, False), (.025, True)))
        origin = anchor * unit
        off_lo, off_hi, off_lo95, off_hi95 = (z * unit for z in relative)
        lo, hi, lo95, hi95 = (origin + z for z in (off_lo, off_hi, off_lo95, off_hi95))
        latent_native=latent_sd*unit
        pred_sd=np.hypot(latent_sd,r)*unit
        variance=latent_native*latent_native
        means=avg*unit
        if observed:
            with np.errstate(divide="ignore",over="ignore"):
                z=(y[:,None]-centers)/preds
                logp=logsumexp(logw-np.log(preds)-.5*(LOG2PI+z*z),axis=1)-math.log(unit)
        # When location rounding is large relative to a component SD, scaling a
        # represented native observation down and back can move it by many SDs.
        # Normal-sized rows keep the batched operations above.
        narrow = np.any(np.isfinite(logw) & (preds <= math.sqrt(np.finfo(float).eps)*np.abs(centers)),axis=1)
        exact_anchors = {}
        for j in np.flatnonzero(narrow):
            try:
                exact_anchor, offsets, endpoints, means[j], latent_native[j], pred_sd[j], density = _narrow_geometry(
                    fit, src[j], rows[j], base, ww[j], logw[j], (a,h2,t), unit, observed)
            except OverflowError as exc:
                raise ValueError("Narrow predictive geometry exceeds binary64; consistently rescale effects and SEs") from exc
            exact_anchors[j] = exact_anchor
            origin[j] = float(exact_anchor)
            off_lo[j], off_hi[j], off_lo95[j], off_hi95[j] = offsets
            lo[j], hi[j], lo95[j], hi95[j] = endpoints
            variance[j] = latent_native[j] * latent_native[j]
            if observed:
                logp[j] = density
        if (not np.isfinite([variance,pred_sd,means,lo,hi,lo95,hi95]).all()
            or np.any(((latent_native>0) | ((~narrow)&(latent_sd>0))) & (variance==0))):
            raise ValueError("predictive result exceeds floating-point range; consistently rescale effects and SEs")
        if observed and not np.isfinite(logp).all():
            raise ValueError("replication log density outside supported numeric range")
        for j,row in enumerate(rows):
            item=dict(trait=row["trait"],marker=row["marker"],environment=row["environment"],
                      method=name,status=params["status"],se=row["se"],mean=float(means[j]),
                      latent_variance=float(variance[j]),predictive_sd=float(pred_sd[j]),
                      lower90=float(lo[j]),upper90=float(hi[j]),lower95=float(lo95[j]),upper95=float(hi95[j]))
            item["interval_origin"] = float(origin[j])
            exact_anchor = exact_anchors.get(j)
            correction = (exact_anchor - Fraction.from_float(item["interval_origin"])
                          if exact_anchor is not None else 0.)
            item["interval_origin_correction"] = float(correction)
            item["interval_origin_correction_exact"] = str(correction) if correction else None
            for level, left, right in ((90, off_lo[j], off_hi[j]), (95, off_lo95[j], off_hi95[j])):
                left, right = float(left), float(right)
                width = right - left
                if not math.isfinite(left) or not math.isfinite(right):
                    raise ValueError("Predictive offsets exceed binary64; rescale the effect and SE")
                item[f"lower{level}_offset"] = left
                item[f"upper{level}_offset"] = right
                item[f"interval{level}_width"] = width if math.isfinite(width) else None
                lost_resolution = any(offset != 0 and item[name] == origin[j]
                                      for offset,name in ((left,f"lower{level}"), (right,f"upper{level}")))
                item[f"interval{level}_status"] = ("width_above_binary64_range" if not math.isfinite(width)
                                                  else "use_offsets" if lost_resolution else "finite")
            item.update(_posterior_probability_fields("prob_repeat_positive", log_positive[j], True))
            item.update(_posterior_probability_fields("prob_repeat_negative", log_negative[j], True))
            if observed:
                value=row["beta"]
                item["observed_beta"]=value
                # Score the probability assigned to the wrong sign directly,
                # retaining the small complementary tail when the other rounds to 1.
                wrong_tail = log_negative[j] if value > 0 else log_positive[j]
                item["brier_direction"] = math.exp(2. * wrong_tail) if value != 0 else None
                item["log_density"]=float(logp[j])
                residual = (Fraction.from_float(float(value)) - exact_anchor if exact_anchor is not None
                            else value - item["interval_origin"])
                left, right = item["lower90_offset"], item["upper90_offset"]
                item["coverage90"] = left <= residual <= right
                if exact_anchor is None:
                    score = (right-left) + 20 * max(0., left-residual, residual-right)
                else:
                    left_exact, right_exact = Fraction.from_float(left), Fraction.from_float(right)
                    penalty = max(0, left_exact-residual, residual-right_exact)
                    try:
                        score = float(right_exact - left_exact + 20*penalty)
                    except OverflowError:
                        score = math.inf
                item["interval_score90"] = score if math.isfinite(score) else None
                item["interval_score90_status"] = "finite" if math.isfinite(score) else "above_binary64_range"
            out[j].append(item)
    return out


def _replicate_material_audit(study, material_ids):
    """Compare replicate materials with frozen source/calibration IDs, when both exist."""
    if material_ids is None:
        return "not_checked_no_replicate_ids"
    if not isinstance(material_ids, Mapping) or not material_ids:
        raise ValueError("replicate material_ids must map each replicate environment to a nonempty list")
    frozen = study.get("material_ids")
    if frozen is None:
        return "not_checked_model_has_no_material_ids"
    earlier = {_material_key(x) for x in frozen["source"]}
    for ids in frozen["calibration"].values():
        earlier |= {_material_key(x) for x in ids}
    for env, ids in material_ids.items():
        overlap = sorted(set(_material_names(ids)) & earlier)
        if overlap:
            raise ValueError(f"replicate materials in {env} overlap source or calibration materials: " + ", ".join(overlap[:5]))
    return "checked_supplied_ids_no_overlap"


def _evaluate(model, table, observed, material_ids=None):
    if not isinstance(model,Mapping) or model.get("schema") not in (SCHEMA, "oryvia.effect_transport.v2"):
        raise ValueError("unrecognized frozen effect-transport model")
    rows=_rows(table,"replicate" if observed else "target")
    groups=defaultdict(list)
    study=model["study"]
    material_audit=_replicate_material_audit(study, material_ids) if observed else None
    primary=study.get("primary_method")
    for index,row in enumerate(rows):
        trait,marker,env=(row[k] for k in ("trait","marker","environment"))
        if trait not in model["traits"] or marker not in model["traits"][trait]["markers"]:
            raise ValueError(f"unmatched target trait/marker {trait}/{marker}")
        if env and env in [study["source_environment"],*study["calibration_environments"]]:
            raise ValueError("replication environment overlaps source or calibration environments: "+env)
        groups[trait].append((index,row))
    result=[None]*len(rows)
    for trait,g in groups.items():
        for start in range(0,len(g),512):
            selection=g[start:start+512]
            methods = MODELS + SIGNED_MODELS if study.get("allow_sign_reversal") is True else MODELS
            part=_row_block(model["traits"][trait],[v for _,v in selection],observed,methods)
            donor = model["traits"][trait].get("donor_pool")
            if (donor is not None) != (model["schema"] == "oryvia.effect_transport.v2"):
                raise ValueError("frozen donor pool does not match the model schema")
            if donor is not None:
                pooled_names = POOLED_NAMES
                extra = _row_block(donor,[v for _,v in selection],observed,tuple(pooled_names))
                for row, additional in zip(part,extra):
                    for item in row:
                        policy = model["traits"][trait]["source_point_policies"].get(item["method"])
                        if policy is not None:
                            slopes = [_number(policy[key], "point-policy slope") for key in ("mean","worst")]
                            if any(v<0 or v>1 for v in slopes):
                                raise ValueError("invalid frozen point-policy slope")
                            item["point_policies"] = dict(average_environment=slopes[0]*item["mean"],
                                                          worst_environment=slopes[1]*item["mean"])

                    for item in additional:
                        item["method"] = pooled_names[item["method"]]
                        item["donor_count"] = donor["markers"][item["marker"]]["donor_count"]
                    row.extend(additional)
            for (index,_),prediction in zip(selection,part):result[index]=prediction
    out=[v for row in result for v in row]
    for item in out:
        item["comparison_role"]=("no_prespecified_primary" if primary is None else
                                 "primary" if item["method"]==primary else "sensitivity_comparison")
        if observed:
            item["replicate_material_audit"]=material_audit
    return out


def predict(model, targets):
    """Return model-complete replication predictions; target beta values are rejected."""
    return _evaluate(model, targets, False)


def score_replicates(model, observations, material_ids=None):
    """Score independent observed replications after freezing, without changing model parameters.

    material_ids optionally maps each replicate environment to its material IDs;
    they must not overlap the frozen source or calibration materials.
    """
    return _evaluate(model, observations, True, material_ids)
