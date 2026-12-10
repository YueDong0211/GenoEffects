"""Gaussian-mixture probabilities and quantiles; no fitted priors or thresholds."""
from __future__ import annotations

import math
import numpy as np
from scipy.optimize import brentq
from scipy.linalg import norm
from scipy.special import erf, log_ndtr, logsumexp, ndtri, ndtri_exp
from scipy.stats import norm as _normal_dist, t as _student_t

_NODES,_WEIGHTS=np.polynomial.legendre.leggauss(16)


def gaussian_scale_log_ratios(beta, se, tau):
    """Log f_k(beta)/f_K(beta), where f_k is N(0, se**2 + tau_k**2).

    K is the largest scale on a nonnegative ascending grid. Remove the shared
    quadratic *before* rounding: the squared-distance difference equals
    (beta / s_k)**2 (tau_K**2 - tau_k**2) / s_K**2. Anchor K stays exactly
    zero even when every absolute Gaussian density would underflow.
    """
    beta, se, tau = (np.asarray(a, dtype=float) for a in (beta, se, tau))
    result = np.zeros((len(beta), len(tau)))
    if len(tau) == 1:
        return result
    widest = tau[-1]
    # Keep scales logarithmic: neither squares nor differences of squares
    # need be representable. Nonanchor grid values are strictly below K.
    gap_log_sd = .5 * (np.log(widest-tau[:-1]) + np.log(widest)
                       + np.log1p(tau[:-1]/widest))
    # Bound temporary storage for a many-marker fit.
    block_rows = max(1, 262144 // len(tau))
    with np.errstate(divide="ignore", over="ignore", under="ignore"):
        for start in range(0, len(beta), block_rows):
            stop = start + block_rows
            errors = se[start:stop, None]
            large = np.maximum(errors, tau)
            small = np.minimum(errors, tau)
            log_sd = np.log(large) + .5*np.log1p((small/large)**2)
            gap_over_k = gap_log_sd - log_sd[:, :-1]
            log_width_ratio = .5*np.logaddexp(0., 2*gap_over_k)
            log_distance = (np.log(np.abs(beta[start:stop, None])) - log_sd[:, -1:]
                            + gap_over_k)
            penalty = np.exp(2*log_distance - math.log(2.))
            result[start:stop, :-1] = log_width_ratio - penalty
    return result


def gaussian_scale_posterior_moments(beta, se, tau, weights):
    """Original-scale component means and SDs for a zero-centered normal prior."""
    small = np.minimum(se[:, None], tau[None, :])
    large = np.maximum(se[:, None], tau[None, :])
    ratio = small / large
    sd = small / np.hypot(1., ratio)
    mb, eb = np.frexp(beta)
    mt, et = np.frexp(tau)
    ml, el = np.frexp(large)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        mu = np.ldexp(mb[:, None] * (mt[None, :] / ml) ** 2 / (1. + ratio * ratio),
                      eb[:, None] + 2 * et[None, :] - 2 * el)
    active_nonzero_mean = (weights > 0) & (beta[:, None] != 0) & (tau[None, :] > 0)
    if (not np.isfinite(mu).all() or not np.isfinite(sd).all()
            or np.any(active_nonzero_mean & (mu == 0))
            or np.any((tau[None, :] > 0) & (sd == 0))):
        raise ValueError("Nonzero posterior component moments exceed floating-point range in the declared effect unit; rescale effects, standard errors and the supplied prior SD grid together")
    return mu, sd


def normal_standardized_difference(value, mean, sd):
    """(value-mean)/sd, preserving finite ratios across subtraction overflow."""
    value,mean,sd=np.broadcast_arrays(np.asarray(value,dtype=float),np.asarray(mean,dtype=float),np.asarray(sd,dtype=float))
    with np.errstate(over="ignore",divide="ignore",invalid="ignore"):
        difference=value-mean
        result=difference/sd
        recover=np.isinf(difference)&np.isfinite(value)&np.isfinite(mean)
        if np.any(recover):
            scale=np.maximum(np.abs(value[recover]),np.maximum(np.abs(mean[recover]),sd[recover]))
            result=np.array(result,copy=True)
            result[recover]=(value[recover]/scale-mean[recover]/scale)/(sd[recover]/scale)
    return result


def mixture_log_weights(weights, supplied=None):
    """Log weights of a normalized mixture; JSON null represents a log weight of -infinity."""
    w = np.asarray(weights, dtype=float)
    if supplied is None:
        logw = np.full_like(w, -np.inf)
        np.log(w, where=w > 0., out=logw)
    else:
        raw = np.asarray(supplied)
        if raw.dtype == object:
            raw = np.where(np.equal(raw, None), -np.inf, raw)
        logw = np.asarray(raw, dtype=float)
        if logw.shape != w.shape or np.isnan(logw).any() or np.any(logw > 0.):
            raise ValueError("Invalid posterior log weights")
    return logw


def gaussian_mixture_log_tail(value, weights, means, sds, *, upper=False, inclusive=True, log_weights=None):
    """Log probability on the specified side, with exact boundary handling for atoms.

    For a fitted posterior, optional normalized log weights also retain components
    whose positive responsibilities are too small for probability-valued storage.
    """
    w, mu, sd = (np.asarray(v, dtype=float) for v in (weights, means, sds))
    logw = mixture_log_weights(w, log_weights)
    continuous = sd > 0
    z = normal_standardized_difference(value, mu[continuous], sd[continuous])
    atom_event = ((mu >= value if inclusive else mu > value) if upper
                  else (mu <= value if inclusive else mu < value))
    terms = np.concatenate((logw[continuous] + log_ndtr(-z if upper else z),
                            logw[~continuous & atom_event]))
    return min(0., float(logsumexp(terms))) if len(terms) else -math.inf


def _mixture_tail_balance(x, weights, means, sds, tail, *, upper=False, strict=False):
    """Signed tail-minus-target comparison without a rounded near-one CDF.

    Write each Gaussian tail as either a small tail or 1 minus a small tail.
    After accurately summing the constant terms, tail-target = P-N, with P,N
    sums of nonnegative terms. log(P)-log(N) preserves its sign even when both
    Gaussian tails are too small to survive subtraction from a mixture weight.
    """
    continuous = sds > 0
    z = normal_standardized_difference(float(x), means[continuous], sds[continuous])
    if upper:
        z = -z
    near_one = z > 0
    points = means[~continuous]
    included = ((points >= x if strict else points > x) if upper
                else (points < x if strict else points <= x))
    constant = math.fsum([*map(float, weights[continuous][near_one]),
                          *map(float, weights[~continuous][included]), -tail])
    small = np.log(weights[continuous]) + log_ndtr(-np.abs(z))
    positive = list(small[~near_one])
    negative = list(small[near_one])
    if constant > 0.:
        positive.append(math.log(constant))
    elif constant < 0.:
        negative.append(math.log(-constant))
    log_positive = float(logsumexp(positive)) if positive else -math.inf
    log_negative = float(logsumexp(negative)) if negative else -math.inf
    if log_positive == log_negative == -math.inf:
        if continuous.any():
            raise ValueError("mixture_tail_balance_outside_log_range")
        return 0.
    return log_positive - log_negative


def _bisect_float_quantile(residual, lo, hi, *, upper=False):
    """Finish a finite monotone bracket down to the representable float grid.

    A finite width is below 2**maxexp; the smallest grid spacing is
    2**(minexp-nmant). Thus maxexp-minexp+nmant+1 bisections cover the entire
    IEEE binary64 range, including subnormals. At adjacent floats return the
    upper endpoint, the first representable point crossing the target tail.
    """
    limits = np.finfo(float)
    budget = limits.maxexp-limits.minexp+limits.nmant+1
    for _ in range(budget):
        if float(np.nextafter(lo, hi)) >= hi:
            return hi
        middle = lo+(hi-lo)/2.
        if middle == lo or middle == hi:
            return hi
        value = residual(middle)
        if value == 0.:
            return middle
        if (value < 0. if upper else value > 0.):
            hi = middle
        else:
            lo = middle
    raise ValueError("quantile_solver_not_converged")


def _mixture_tail_root(tail, weights, means, sds, atoms, *, upper=False):
    """Generalized quantile on a continuous segment or an exact atom.

    Component quantiles bracket the mixture quantile. Atom jumps are resolved
    before Brent's continuous-root solver, whose absolute tolerance is the
    smallest positive float so that the effect unit cannot change accuracy.
    """
    if isinstance(tail, (bool, np.bool_)):
        raise ValueError("tail must be in (0, 0.5]")
    tail = float(tail)
    if not 0 < tail <= .5:
        raise ValueError("tail must be in (0, 0.5]")
    def residual(x, *, strict=False):
        return _mixture_tail_balance(x, weights, means, sds, tail,
                                     upper=upper, strict=strict)

    def crossed(x):
        value = residual(x)
        return value <= 0. if upper else value >= 0.

    start, end = 0, len(atoms)
    while start < end:
        mid = (start + end) // 2
        if crossed(float(atoms[mid])):
            end = mid
        else:
            start = mid + 1
    if start < len(atoms):
        atom = float(atoms[start])
        before = residual(atom, strict=True)
        if (before >= 0. if upper else before <= 0.):
            return atom

    z = float(-ndtri(tail) if upper else ndtri(tail))
    component_scale = np.maximum(np.abs(means), sds)
    component_scale = np.where(component_scale > 0, component_scale, 1.)
    with np.errstate(over="ignore", invalid="ignore"):
        component_q = (means/component_scale + (sds/component_scale)*z)*component_scale
    # An extreme component can have an unrepresentable component quantile even
    # when its small weight leaves the mixture quantile near the other modes.
    # Finite endpoints are valid only after checking the mixture tail itself.
    lower_clipped = bool(np.isneginf(component_q).any())
    upper_clipped = bool(np.isposinf(component_q).any())
    component_q = np.clip(component_q, -np.finfo(float).max, np.finfo(float).max)
    lo, hi = float(component_q.min()), float(component_q.max())
    if (len(means) == 1 or lo == hi) and not (lower_clipped or upper_clipped):
        return lo
    if start:
        lo = max(lo, float(atoms[start - 1]))
    if start < len(atoms):
        hi = min(hi, float(atoms[start]))

    left, right = residual(lo), residual(hi)
    if lower_clipped and (left < 0 if upper else left > 0):
        raise ValueError("quantile_outside_float_range")
    if upper_clipped and (right > 0 if upper else right < 0):
        raise ValueError("quantile_outside_float_range")
    if (left <= 0 if upper else left >= 0):
        return lo
    if (right >= 0 if upper else right <= 0):
        return hi
    # Finite, opposite-signed endpoints can still have an infinite width in
    # Brent's internal subtraction. Split this bracket at zero using the real
    # mixture tail. The retained half has finite width, and keeping effect
    # coordinates (rather than dividing by the largest endpoint) preserves a
    # tiny central component even when distant components are near floatmax.
    if lo < 0. < hi and -lo > np.finfo(float).max - hi:
        middle = residual(0.)
        if middle == 0.:
            return 0.
        if (middle < 0 if upper else middle > 0):
            hi = 0.
        else:
            lo = 0.
    root, info = brentq(residual, lo, hi, xtol=float(np.nextafter(0., 1.)),
                       rtol=4*np.finfo(float).eps, maxiter=2048,
                       full_output=True, disp=False)
    if not info.converged or not math.isfinite(root):
        return _bisect_float_quantile(residual, lo, hi, upper=upper)
    return float(root)


def gaussian_mixture_tail_quantile(weights, means, sds, tail, *, upper=False):
    """Return Q(tail) or Q(1-tail) without subtracting a small tail from one.

    Positive weights are retained regardless of size; zero SD is an exact
    atom. The inputs describe a probability distribution, not arbitrary scores.
    There is no rank-tool row/component limit in this numerical primitive.
    """
    w, mu, sd = (np.asarray(x, dtype=float) for x in (weights, means, sds))
    if not (w.ndim == mu.ndim == sd.ndim == 1 and len(w) == len(mu) == len(sd) and len(w)):
        raise ValueError("mixture_dimensions_invalid")
    if not all(np.isfinite(x).all() for x in (w, mu, sd)) or np.any(w < 0) or np.any(sd < 0):
        raise ValueError("mixture_values_invalid")
    total = math.fsum(map(float, w))
    if not math.isclose(total, 1., rel_tol=1e-8, abs_tol=1e-10):
        raise ValueError("mixture_weights_not_normalized")
    positive = w > 0
    w, mu, sd = w[positive]/total, mu[positive], sd[positive]
    continuous = sd > 0
    atoms = np.unique(mu[~continuous])
    return _mixture_tail_root(tail, w, mu, sd, atoms, upper=upper)


def gaussian_mixture_mean_sd(weights, means, sds):
    """Mean and SD of validated normalized components, without squaring units.

    Centering around a component preserves variance under a large shared
    location shift. Scaled Euclidean norms avoid intermediate variance overflow
    or underflow when the posterior SD itself is representable.
    """
    w, mu, sd = (np.asarray(x, dtype=float) for x in (weights, means, sds))
    positive = w > 0.
    w, mu, sd = w[positive], mu[positive], sd[positive]
    total = math.fsum(w)
    w = w / total
    root_w = np.sqrt(w)
    within = float(norm(root_w * sd))
    anchor = float(mu[np.argmax(w)])
    if np.all(mu == anchor):
        return anchor, within
    with np.errstate(over="ignore"):
        offset = mu-anchor
    anchored = np.isfinite(offset).all()
    if anchored:
        mean_offset = math.fsum(w * offset)
        with np.errstate(over="ignore"):
            centered = offset-mean_offset
        anchored = np.isfinite(centered).all()
    if anchored:
        mean = anchor + mean_offset
        between = float(norm(root_w * centered))
    else:
        # Only the between-component term needs rescaling. Scaling all SDs
        # together with the means could erase a small within-component SD.
        scale = float(np.max(np.abs(mu)))
        scaled = mu / scale
        scaled_mean = math.fsum(w * scaled)
        mean = scaled_mean * scale
        between = float(norm(root_w * (scaled - scaled_mean)) * scale)
    if np.min(mu) < 0. < np.max(mu):
        # Opposite signs can cancel after rounding products or subtracting the
        # anchor. The rare ill-conditioned sum uses the exact binary inputs.
        products = w * mu
        mean = math.fsum(products)
        magnitude = float(np.max(np.abs(products)))
        if abs(mean) <= 8 * np.finfo(float).eps * magnitude:
            from fractions import Fraction
            mass = [Fraction.from_float(float(v)) for v in weights if v > 0.]
            mean = float(sum(v * Fraction.from_float(float(m)) for v, m in zip(mass, mu)) / sum(mass))
    return float(mean), math.hypot(within, between)


def normal_central_band(mean,sd,delta):
    """P(-delta <= Normal(mean, sd**2) <= delta), with sd strictly positive.

    Parameters share one effect unit. The center/halfwidth calculation preserves
    positive interval widths even when both standardized endpoints round equal.
    Numerical integration switches are dimensionless, not statistical choices.
    """
    mean,sd=np.broadcast_arrays(np.asarray(mean,dtype=float),np.asarray(sd,dtype=float))
    if not np.isfinite(mean).all() or not np.isfinite(sd).all() or np.any(sd<=0) or not np.isfinite(delta) or delta<0:
        raise ValueError('Finite Gaussian means, positive SDs and a nonnegative finite band width are required')
    with np.errstate(over='ignore',divide='ignore',invalid='ignore'):
        center=-mean/sd;halfwidth=delta/sd
        variation=np.abs(center*halfwidth)+.5*halfwidth*halfwidth
        lower=normal_standardized_difference(-delta,mean,sd);upper=normal_standardized_difference(delta,mean,sd)
    # For q=|center*h|+h^2/2 <= .5, use the scaled integral
    # h*phi(center)*int_-1^1 exp(-center*h*t-h^2*t^2/2)dt.
    # GL16 integrates the degree-30 Taylor_15(exp(f(t))) exactly. Its positive
    # weights bound relative integration truncation error by
    # 2*exp(2*q)*q^16/16! <= 3.965e-18. Floating-point error is separate.
    narrow=np.isfinite(center)&(halfwidth>0)&(variation<=.5)
    band=np.empty_like(center)
    if np.any(narrow):
        z=center[narrow];h=halfwidth[narrow]
        integral=np.exp(-(z*h)[:,None]*_NODES-.5*(h[:,None]*_NODES)**2)@_WEIGHTS
        # Combine in logs to avoid an intermediate underflow in h*phi(z).
        with np.errstate(over='ignore'):
            band[narrow]=np.exp(np.log(h)-.5*z*z-.5*np.log(2*np.pi)+np.log(integral))
    positive=(lower>0)&~narrow;negative=(upper<0)&~narrow;cross=~(positive|negative|narrow)
    def difference(log_large,log_small):
        value=np.zeros_like(log_large);finite=np.isfinite(log_large)
        value[finite]=np.exp(log_large[finite])*(-np.expm1(np.minimum(0.,log_small[finite]-log_large[finite])))
        return value
    if np.any(positive):band[positive]=difference(log_ndtr(-lower[positive]),log_ndtr(-upper[positive]))
    if np.any(negative):band[negative]=difference(log_ndtr(upper[negative]),log_ndtr(lower[negative]))
    band[cross]=.5*(erf(upper[cross]/np.sqrt(2))-erf(lower[cross]/np.sqrt(2)))
    return np.maximum(band,0.)


def t_tail_matched_se(beta, se, df):
    """Standard error for a normal likelihood that matches the t tail of the first-stage statistic.

    With t = beta/se on df degrees of freedom, z is the normal quantile whose two-sided tail equals the
    two-sided Student tail at |t|, computed in the log domain so that tiny tails survive. The adjusted
    error is s_tilde = |beta| / z. This is the rule of mashr::mash_set_data for its df argument (there
    Shat <- |Bhat| / z, through p2z(2 * pt(-abs(t), df))), restated for arrays and extended to t -> 0:
    there s_tilde tends to se * phi(0) / f_df(0), which is finite; that limit is used for |t| < 1e-6.
    For df infinite or unknown the first-stage se is returned unchanged.
    Properties: s_tilde >= se; s_tilde is non-decreasing in |t|; s_tilde -> se as df -> infinity.
    """
    beta, se = np.broadcast_arrays(np.asarray(beta, dtype=float), np.asarray(se, dtype=float))
    if df is None or not np.isfinite(float(df)):
        return se.copy()
    df = float(df)
    if not df > 0:
        raise ValueError("df must be positive")
    if not (np.all(np.isfinite(se)) and np.all(se > 0)):
        raise ValueError("se must be finite and positive")
    if not np.all(np.isfinite(beta)):
        raise ValueError("beta must be finite")
    with np.errstate(over="ignore"):
        a = np.abs(beta) / se
    out = np.empty_like(se)
    big = a >= 1e-6
    out[~big] = se[~big] * (_normal_dist.pdf(0.0) / _student_t.pdf(0.0, df))
    if np.any(big):
        # A probability-valued Student tail may round to zero even with finite inputs.
        # The incomplete-beta calculation takes the effect and SE separately when their ratio overflows.
        if __package__:
            from .joint_hyperprior import _student_log_small_tail
        else:
            from joint_hyperprior import _student_log_small_tail
        z = -ndtri_exp(_student_log_small_tail(beta[big], se[big], df))
        out[big] = np.abs(beta[big]) / z
    return out
