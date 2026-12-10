"""Stable Gaussian stop-loss and mixture lower-tail summaries.

Negative standardized means use a positive scaled integral, never the
cancellation phi(a)-a*Phi(-a). Log values are retained until normalization.
"""
from __future__ import annotations
import math
import numpy as np
from scipy.integrate import quad
from scipy.special import log_ndtr, logsumexp, roots_laguerre
from posterior_numeric import normal_standardized_difference

LOG_SQRT_2PI=.5*math.log(2*math.pi)
_QUADRATURE={n:roots_laguerre(n) for n in (32,64,128)}
QUADRATURE_RELATIVE_CHECK=2e-13


def _scaled_integral(a):
    """Integral u exp(-u-u^2/(2a^2)) du, a>=4, on [0,infinity).

    Positive Gauss-Laguerre sums avoid tail cancellation. Order differences
    are a numerical convergence check, not a rigorous error bound. If they
    disagree, adaptive integration of the bounded scaled integrand is used.
    """
    previous=None
    for order in (32,64,128):
        nodes,weights=_QUADRATURE[order]
        value=float(weights@(nodes*np.exp(-.5*(nodes/a)**2)))
        if previous is not None and abs(value-previous)<=QUADRATURE_RELATIVE_CHECK*value:
            return value
        previous=value
    value,error=quad(lambda u:u*math.exp(-u-.5*(u/a)**2),0.,math.inf,
                     epsabs=2e-14,epsrel=2e-13,limit=160)
    if not math.isfinite(value) or value<=0 or error>2e-12*value:
        raise ValueError('Scaled Gaussian tail integral did not resolve; rescale or inspect posterior components')
    return float(value)


def log_normal_positive_part(mean,sd):
    """log E[max(N(mean,sd^2),0)], including exact point masses."""
    mean,sd=float(mean),float(sd)
    if not math.isfinite(mean) or not math.isfinite(sd) or sd<0:
        raise ValueError('Gaussian stop-loss inputs must be finite with nonnegative scale')
    if sd==0:return math.log(mean) if mean>0 else -math.inf
    z=mean/sd
    if math.isinf(z):return math.log(mean) if z>0 else -math.inf
    log_phi=-.5*z*z-LOG_SQRT_2PI
    log_sd=math.log(sd)
    if z>=0:
        mean_term=math.log(mean)+float(log_ndtr(z)) if mean>0 else -math.inf
        return float(np.logaddexp(mean_term,log_sd+log_phi))
    a=-z
    if a>=4:
        return log_sd+log_phi-2*math.log(a)+math.log(_scaled_integral(a))
    # In this bounded central range 1-a*Phi(-a)/phi(a) is well separated
    # from zero; log1p retains the small a correction.
    return log_sd+log_phi+math.log1p(-a*math.exp(float(log_ndtr(-a))-log_phi))


def mixture_log_positive_part(w,m,s,target,below=False):
    """Log expected excess or shortfall, with weights combined in log space."""
    target=float(target)
    if not math.isfinite(target):raise ValueError('Stop-loss target must be finite')
    terms=[]
    for weight,mean,sd in zip(w,m,s):
        if weight<=0:continue
        difference=target-float(mean) if below else float(mean)-target
        if not math.isfinite(difference):
            raise ValueError('Posterior effect difference exceeds numerical range; rescale effect units')
        logvalue=log_normal_positive_part(difference,sd)
        if logvalue!=-math.inf:terms.append(math.log(float(weight))+logvalue)
    return float(logsumexp(terms)) if terms else -math.inf


def finite_exp(logvalue):
    try:value=math.exp(float(logvalue))
    except OverflowError:
        raise ValueError('Posterior tail summary exceeds numerical range; rescale effect units') from None
    if not math.isfinite(value):raise ValueError('Posterior tail summary is nonfinite; rescale effect units')
    return value


def mixture_positive_part(w,m,s,target,below=False):
    # Exact atoms need only ordinary positive products; retain their arithmetic
    # rather than introducing log/exp roundoff into, for example, .1 * 10.
    atoms=[];continuous=[]
    for weight,mean,sd in zip(w,m,s):
        if weight<=0:continue
        difference=float(target)-float(mean) if below else float(mean)-float(target)
        if not math.isfinite(difference):
            raise ValueError('Posterior effect difference exceeds numerical range; rescale effect units')
        if sd==0:atoms.append(float(weight)*max(0.,difference))
        else:continuous.append(math.log(float(weight))+log_normal_positive_part(difference,sd))
    continuous_value=finite_exp(float(logsumexp(continuous))) if continuous else 0.
    value=math.fsum(atoms+[continuous_value])
    if not math.isfinite(value):raise ValueError('Posterior stop-loss exceeds numerical range; rescale effect units')
    return value


def mixture_lower_tail_mean(q,alpha,w,m,s):
    """Mean of the lowest alpha mass, allowing partial mass at an atom q.

    At a generalized quantile, q-E[(q-X)+]/alpha includes only the required
    fraction of any boundary atom. Normalization occurs before exponentiation
    so subnormal alpha does not destroy continuous tail mass.
    """
    if not math.isfinite(q) or not 0<alpha<1:
        raise ValueError('A finite quantile and alpha in (0,1) are required')
    logdeficit=mixture_log_positive_part(w,m,s,q,below=True)
    deficit=finite_exp(logdeficit-math.log(alpha)) if logdeficit!=-math.inf else 0.
    value=q-deficit
    if not math.isfinite(value):raise ValueError('Posterior lower-tail mean exceeds numerical range; rescale effect units')
    return float(value)


def mixture_strict_sf(x,w,m,s):
    """Strict upper probability, retaining representable subnormal tails."""
    terms=[]
    for weight,mean,sd in zip(w,m,s):
        if weight<=0:continue
        if sd>0:
            z=-float(normal_standardized_difference(x,mean,sd))
            terms.append(math.log(float(weight))+float(log_ndtr(z)))
        elif mean>x:terms.append(math.log(float(weight)))
    return min(1.,finite_exp(float(logsumexp(terms)))) if terms else 0.
