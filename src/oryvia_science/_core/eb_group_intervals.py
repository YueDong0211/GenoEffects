"""Frozen empirical-Bayes effect intervals with independent-block calibration.

The randomized PIT set and the fixed-effect FAB confidence interval answer
different coverage questions. Input rows are never re-estimated or selected.
"""
import hashlib
import json
import math
from decimal import Decimal, localcontext, ROUND_FLOOR, ROUND_CEILING, MIN_EMIN, MAX_EMAX
from fractions import Fraction
from numbers import Real
from pathlib import Path

import numpy as np
from scipy import special

from engine import mixture_quantile
from posterior_numeric import gaussian_scale_log_ratios, gaussian_scale_posterior_moments, normal_standardized_difference
from gxe_mixed import _write

REFERENCES = [
    {'id': 'Dunn2023', 'title': 'Dunn, Wasserman & Ramdas. Distribution-free prediction sets for two-layer hierarchical models.',
     'url': 'https://doi.org/10.1080/01621459.2022.2060112', 'supports': 'The exchangeable group is the rank unit.'},
    {'id': 'YuHoff2018', 'title': 'Yu & Hoff. Adaptive multigroup confidence intervals with constant coverage.',
     'url': 'https://doi.org/10.1093/biomet/asy009', 'supports': 'Prior-assisted spending and inversion using independently fitted prior information.'},
    {'id': 'Brockwell2007', 'title': 'Brockwell. Universal residuals: a multivariate transformation.',
     'url': 'https://doi.org/10.1016/j.spl.2007.02.008', 'supports': 'Randomized probability integral transform for atoms.'}]
FORMULAS = [
    dict(id='calibration.eb_block_pit', title='Frozen posterior rank across independent groups',
         latex=r'T_j=\min\{U_j,1-U_j\},\quad U_j=F_j(\theta_j^-)+u_j\{F_j(\theta_j)-F_j(\theta_j^-)\},\quad T_g=\min_{j\in g}T_j',
         meaning='Select the lower group order statistic at rank floor((m+1)(1-c)). Accept candidate effects whose score reaches that threshold. Rank zero gives the full real line.',
         symbols=['F: frozen posterior CDF; theta: latent original-scale coefficient; u: independent uniform rank within an atom.',
                  'm: number of independent reference groups; c: requested coverage. Group membership is frozen before outcomes.'],
         units='U, scores, rank probabilities and mass are dimensionless. Bounds have original effect units.',
         assumptions=['Training independent of calibration and future groups. Reference and target groups exchangeable. Exact reference effects available.',
                      'One prespecified effect per group or simultaneous coverage for all members of one complete future group.'],
         reference_urls=[REFERENCES[0]['url'], REFERENCES[2]['url']]),
    dict(id='calibration.fab_spending', title='Prior-assisted fixed-effect confidence interval',
         latex=r'\Phi^{-1}(\alpha w)-\Phi^{-1}(\alpha(1-w))=2\sigma\theta/\tau_*^2,\quad \theta+\sigma z_{\alpha w(\theta)}\leq x\leq\theta+\sigma z_{1-\alpha(1-w(\theta))}',
         meaning='Moment-match the frozen centered working prior and invert a two-sided normal acceptance region. Clip each spending fraction at a declared floor. At every fixed theta the two excluded tails still sum to alpha.',
         symbols=['x: marginal effect estimate; sigma: known sampling standard deviation; theta: fixed marginal effect.',
                  'tau_*^2: frozen prior second moment; w: lower-tail spending fraction; alpha: total error.'],
         units='x, theta and sigma share effect units. tau_*^2 has squared effect units.',
         assumptions=['Gaussian marginal estimation error with known sampling standard deviation. Working prior fitted independently of the full target block.',
                      'Coverage is pointwise. A joint confidence region over many targets requires a different error allocation.'],
         reference_urls=[REFERENCES[1]['url']])]

FORMULAS.append(dict(id='calibration.fab_student',title='Prior-assisted Student interval',latex=r'\theta+\widehat s t_{\nu,\alpha w(\theta)} \leq x \leq \theta+\widehat s t_{\nu,1-\alpha(1-w(\theta))}',
    meaning='Invert the t acceptance region with a fixed spending function learned independently. The observed estimated SE appears only in the pivot; the normal working spending rule uses the independent design SE.',
    symbols=['x: effect estimate; theta: fixed coefficient; s-hat: estimated standard error; nu: residual degrees of freedom.',
             'w: prespecified increasing lower-tail allocation; alpha: total error.'],
    units='Estimate, confidence bounds and both standard errors use the input effect unit.',
    assumptions=['At the true effect the pivot is central Student conditional on fixed design and independent prior/spending information.',
                 'A Wald SE alone need not give an exact t pivot. Dependence between members does not grant simultaneous coverage.'],
    reference_urls=[REFERENCES[1]['url']]))

REFERENCES.append(dict(id='Vovk2012', title='Vovk. Conditional validity of inductive conformal predictors.',
                       url='https://proceedings.mlr.press/v25/vovk12.html',
                       supports='Rank calibration within prespecified exchangeable categories.'))
FORMULAS.append(dict(
    id='calibration.truth_strata_pit', title='Effect-magnitude strata with a common conservative cutoff',
    latex=r'q=\min_{h\in\{0,1\}} S^h_{(k_h)},\quad k_h=\lfloor(m_h+1)(1-c)\rfloor,\quad h=\mathbf{1}\{\max_{j\in g}|\theta_j|\geq\delta\}',
    meaning='Calibrate separately within each prespecified truth stratum; use the smaller conformity cutoff for all targets. Set a zero-order statistic to zero.',
    symbols=['S: minimum two-sided randomized posterior rank within a reference group; m_h: number of reference groups in its stratum.',
             'c: desired future-group coverage; delta: positive threshold chosen independently of calibration and target observations.'],
    units='delta has the input effect unit. Scores and the coverage target are dimensionless.',
    assumptions=['Frozen independent training and exact reference effects. Groups and randomized atom scores are exchangeable within each stratum.',
                 'For one prespecified member use its own magnitude. For a complete group use the largest absolute true effect in the group.'],
    reference_urls=[REFERENCES[0]['url'], REFERENCES[2]['url'], REFERENCES[-1]['url']]))

REFERENCES.append(dict(id='Wilks1941', title='Wilks. Determination of Sample Sizes for Setting Tolerance Limits.',
                       url='https://doi.org/10.1214/aoms/1177731788', supports='One-sided nonparametric tolerance limits.'))
FORMULAS.append(dict(
    id='calibration.reference_panel_tolerance', title='Conditional coverage in both strata of a fixed reference panel',
    latex=r'k_h=\max\{k\in\{0,\ldots,m_h\}:P(\mathrm{Bin}(m_h,1-c)<k)\le (1-\gamma)/2\},\quad q=\min_h S^h_{(k_h)}',
    meaning='Choose a rank per stratum. With probability at least gamma over independent reference panels, coverage of a new group reaches c in both strata.',
    symbols=['m_h: independent reference groups in stratum h. k_h: rank, zero denotes the full real line.',
             'c: required coverage. gamma: reference-panel confidence.'],
    units='Scores and probabilities are dimensionless. Effect and threshold share the original unit.',
    assumptions=['Within each prespecified stratum the groups are IID. The future group follows the same distribution independently.',
                 'Exact reference effects, independent frozen prior, prespecified group membership and independent uniforms.'],
    reference_urls=[REFERENCES[2]['url'], REFERENCES[-1]['url']]))

def _number(x, key):
    if isinstance(x, bool) or not isinstance(x, Real) or not math.isfinite(x):
        raise ValueError(key+' must be a finite number')
    return float(x)

def _id(x, key):
    if not isinstance(x, str) or not x.strip() or x.strip()!=x:
        raise ValueError(key+' must be nonempty text without outside whitespace')
    return x

def prepare(payload, config=None):
    if set(payload) != {'effect_calibration'} or config not in (None, {}):
        raise ValueError('Use an explicit effect_calibration payload; its settings and rows belong together.')
    d = payload['effect_calibration']
    base = {'procedure','coverage','prior','targets','effect_unit','independent_training_confirmed'}
    if not isinstance(d,dict) or not base <= set(d):
        raise ValueError('Missing effect calibration settings')
    mode = d['procedure']
    extra = {'reference','rank_unit','exchangeable_groups_and_exact_reference_confirmed','truth_magnitude_threshold','panel_confidence','independent_within_strata_confirmed'} if mode=='block_pit' else ({'student_pivot_confirmed','design_se','tail_floor'} if mode=='fab_student' else {'known_gaussian_se_confirmed','tail_floor'})
    if mode not in ('block_pit','fab_normal','fab_student') or set(d)-base-extra:
        raise ValueError('Unknown effect calibration procedure or setting')
    c = _number(d['coverage'],'coverage')
    if not 0 < c < 1 or d['independent_training_confirmed'] is not True:
        raise ValueError('Require mass in (0,1) and a prior independent of all evaluation groups')
    _id(d['effect_unit'],'effect_unit')
    p = d['prior']
    if not isinstance(p,dict) or set(p)!={'tau','pi','training_group_ids'}:
        raise ValueError('Frozen prior requires tau, pi, and the training group identifiers')
    if not isinstance(p['training_group_ids'],list):
        raise ValueError('training_group_ids must be a list')
    ids = [_id(x,'training_group_id') for x in p['training_group_ids']]
    if not ids or len(set(ids))!=len(ids): raise ValueError('Training group IDs must be unique and nonempty')
    train = set(ids)
    if not isinstance(p['tau'],list) or not isinstance(p['pi'],list): raise ValueError('tau and pi must be numeric lists')
    tau=np.asarray([_number(x,'tau') for x in p['tau']]); pi=np.asarray([_number(x,'pi') for x in p['pi']])
    if tau.shape!=pi.shape or len(tau)==0 or len(tau)>512 or np.any(tau<0) or np.any(np.diff(tau)<=0) or np.any(pi<0) or not math.isclose(math.fsum(pi),1.,rel_tol=1e-10):
        raise ValueError('Require increasing distinct nonnegative prior SDs with matching probabilities summing to one')
    positive = pi>0
    tau,pi = tau[positive],pi[positive]/pi.sum()
    if mode in ('fab_normal','fab_student'):
        if mode=='fab_student' and (d.get('student_pivot_confirmed') is not True or _number(d.get('design_se'),'design_se')<=0):
            raise ValueError('Declare the exact Student pivot and an independent prespecified working SE')
        if mode=='fab_normal' and d.get('known_gaussian_se_confirmed') is not True:
            raise ValueError('FAB requires a known Gaussian sampling SD for each estimate')
        floor = _number(d.get('tail_floor',.05),'tail_floor')
        if not 0<floor<=.5: raise ValueError('tail_floor must lie in (0, 0.5]')
    elif d.get('rank_unit') not in ('one_prespecified_member','complete_group') or d.get('exchangeable_groups_and_exact_reference_confirmed') is not True:
        raise ValueError('Confirm exchangeable groups, exact reference effects and the prespecified rank unit')
    if 'truth_magnitude_threshold' in d and _number(d['truth_magnitude_threshold'], 'truth_magnitude_threshold') <= 0:
        raise ValueError('Prespecify a positive magnitude threshold in the original effect unit')
    if 'panel_confidence' in d or 'independent_within_strata_confirmed' in d:
        if (d.get('rank_unit') != 'complete_group' or 'truth_magnitude_threshold' not in d or
                d.get('independent_within_strata_confirmed') is not True):
            raise ValueError('Panel confidence requires complete groups, a prespecified truth threshold and IID groups within each stratum')
        if not 0 < _number(d.get('panel_confidence'), 'panel_confidence') < 1:
            raise ValueError('Panel confidence must be strictly between zero and one')
    groups={}; members=set()
    for role in (('reference','targets') if mode=='block_pit' else ('targets',)):
        rows = d.get(role)
        if not isinstance(rows,list) or not rows: raise ValueError('Supply nonempty '+role+' effects')
        by_group={}
        required={'id','group','estimate','se'}
        if mode=='block_pit': required.add('uniform')
        if mode=='fab_student': required.add('df')
        if role=='reference': required.add('truth')
        for row in rows:
            if not isinstance(row,dict) or set(row)!=required: raise ValueError('Unexpected or missing '+role+' row fields')
            name, g = _id(row['id'],'effect id'), _id(row['group'],'group')
            if name in members or g in train: raise ValueError('Duplicate effects or train/evaluation group overlap')
            members.add(name); by_group[g]=by_group.get(g,0)+1
            _number(row['estimate'],'estimate')
            if _number(row['se'],'se')<=0: raise ValueError('SE must be positive')
            if role=='reference': _number(row['truth'],'truth')
            if mode=='fab_student' and (not isinstance(row['df'],int) or isinstance(row['df'],bool) or row['df']<1):
                raise ValueError('Positive integer residual df required for each Student effect')
            if mode=='block_pit' and not 0<_number(row['uniform'],'uniform')<1:
                raise ValueError('Preassign one independent uniform in (0,1) per row, independent of values and group selection')
        if mode=='block_pit' and d['rank_unit']=='one_prespecified_member' and max(by_group.values())!=1:
            raise ValueError('Choose exactly one prespecified member per supplied group')
        groups[role]=by_group
    if set(groups.get('reference',{})) & set(groups['targets']): raise ValueError('Reference/target groups overlap')
    return d,tau,pi,groups

def _posterior(rows,tau,pi,*,logarithmic=False):
    x = np.asarray([r['estimate'] for r in rows], dtype=float)
    se = np.asarray([r['se'] for r in rows], dtype=float)
    lw = gaussian_scale_log_ratios(x, se, tau) + np.log(pi)
    weights = np.exp(lw - np.max(lw, axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    means, sds = gaussian_scale_posterior_moments(x, se, tau, weights)
    return (lw-special.logsumexp(lw,axis=1,keepdims=True) if logarithmic else weights), means, sds

def _tail_scores(theta, uniforms, components):
    w,mu,sd=components; theta=np.asarray(theta)[:,None]; u=np.asarray(uniforms)[:,None]; continuous=sd>0
    z=normal_standardized_difference(theta,mu,np.where(continuous,sd,1.))
    lower=np.where(continuous,special.ndtr(z),(theta>mu)+u*(theta==mu))
    upper=np.where(continuous,special.ndtr(-z),(theta<mu)+(1-u)*(theta==mu))
    return np.minimum(np.sum(w*lower,axis=1),np.sum(w*upper,axis=1))


def _log_tail_scores(theta, uniforms, components):
    """Evaluate both randomized tails without dropping tiny posterior components."""
    logw,mu,sd=components
    theta=np.asarray(theta)[:,None];u=np.asarray(uniforms)[:,None]
    continuous=sd>0
    z=normal_standardized_difference(theta,mu,np.where(continuous,sd,1.))
    lower=np.where(continuous,special.log_ndtr(z),np.where(theta>mu,0.,np.where(theta==mu,np.log(u),-np.inf)))
    upper=np.where(continuous,special.log_ndtr(-z),np.where(theta<mu,0.,np.where(theta==mu,np.log1p(-u),-np.inf)))
    score=np.minimum(special.logsumexp(logw+lower,axis=1),special.logsumexp(logw+upper,axis=1))
    if np.any(np.isneginf(score) & np.any(continuous & np.isfinite(logw),axis=1)):
        raise ValueError('A nonzero Gaussian conformity tail is outside even the log-probability range.')
    return score


def _deep_quantile(logp,logw,mean,sd,*,upper=False):
    """Invert a log mixture tail on the finite float grid, including exact atoms."""
    # Reflect the upper tail. For a spike/normal mixture the CDF is strictly
    # increasing away from its only possible jump, at zero.
    mu=-mean if upper else mean
    active=np.isfinite(logw)
    mu,sd,logw=mu[active],sd[active],logw[active]
    continuous=sd>0
    z=float(special.ndtri_exp(logp))
    scaled=np.maximum(np.abs(mu),sd);scaled=np.where(scaled==0.,1.,scaled)
    with np.errstate(over='ignore'):
        component_q=scaled*(mu/scaled+z*(sd/scaled))
    if len(mu)==1:
        q=float(component_q[0])
        if not math.isfinite(q):
            raise ValueError('The finite effect interval exceeds the representable range of its unit.')
        return -q if upper else q
    def crosses(x,strict=False):
        zz=normal_standardized_difference(x,mu[continuous],sd[continuous])
        logcdf=np.empty_like(mu)
        logcdf[continuous]=special.log_ndtr(zz)
        logcdf[~continuous]=np.where((mu[~continuous]<x) if strict else (mu[~continuous]<=x),0.,-np.inf)
        return special.logsumexp(logw+logcdf)>=logp
    if np.any(~continuous) and crosses(0.) and not crosses(0.,strict=True):
        return 0.
    largest=np.finfo(float).max
    lo,hi=map(float,np.clip([component_q.min(),component_q.max()],-largest,largest))
    if np.any(np.isneginf(component_q)) and crosses(lo):
        raise ValueError('The finite effect interval exceeds the representable range of its unit.')
    if np.any(np.isposinf(component_q)) and not crosses(hi):
        raise ValueError('The finite effect interval exceeds the representable range of its unit.')
    # Ordered binary64 keys avoid a thousands-of-halvings search when components
    # span many orders of magnitude. Signed zero maps to adjacent keys.
    sign=1<<63;mask=(1<<64)-1
    def key(v):
        bits=int(np.float64(v).view(np.uint64))
        return bits^mask if bits&sign else bits^sign
    left,right=key(lo),key(hi)
    while right-left>1:
        mid=(left+right)//2
        bits=mid^sign if mid&sign else mid^mask
        x=float(np.uint64(bits).view(np.float64))
        if crosses(x):
            right=mid
        else:
            left=mid
    bits=right^sign if right&sign else right^mask
    q=float(np.uint64(bits).view(np.float64))
    return -q if upper else q

def _fab_distances(x,se,tau,pi,alpha,floor):
    # For the lower endpoint let q=(x-lower)/se. Solving the normal-spending
    # identity at observed x avoids a nested root inversion per effect.
    qmin=-special.ndtri(alpha*(1-floor)); qmax=-special.ndtri(alpha*floor)
    if not math.isfinite(qmax): raise ValueError('Error allocation exceeds floating-point tail resolution')
    if tau[-1]==0 or floor==.5:
        return np.full(x.shape,-special.ndtri(alpha/2))
    rms=tau[-1]*math.sqrt(float(np.dot(pi,(tau/tau[-1])**2)))
    if rms==0:raise ValueError('Working prior scale is outside numeric resolution')
    # Rescale z_L = (2 se (x-se*q) - rms²*q)/rms² in measurement
    # units. Compute the sign without dividing by a vanished prior variance.
    scale=np.maximum.reduce([np.abs(x),se,np.full(x.shape,rms)])
    xx,ss,rr=x/scale,se/scale,rms/scale
    lo=np.full(x.shape,qmin); hi=np.full(x.shape,qmax)
    for _ in range(52):
        q=(lo+hi)*.5
        # Root condition Phi(z_L) > alpha-Phi(-q). Comparing standardized
        # numerators avoids tail cancellation when the prior scale is tiny.
        spare=np.clip(alpha-special.ndtr(-q),alpha*floor,alpha*(1-floor))
        positive=(2*ss*(xx-ss*q)-rr**2*(q+special.ndtri(spare)))>0
        lo=np.where(positive,q,lo); hi=np.where(positive,hi,q)
    return (lo+hi)*.5

def _student_distances(x,se,df,design_se,tau,pi,alpha,floor):
    # The observed standard error enters the t pivot only. Spending must use
    # an independent, prespecified scale, including when it is misspecified.
    lo=-special.stdtrit(df,alpha*(1-floor)); hi=-special.stdtrit(df,alpha*floor)
    if not np.isfinite(hi).all(): raise ValueError('Student tail outside numeric range')
    if tau[-1]==0 or floor==.5: return -special.stdtrit(df,alpha/2)
    rms=tau[-1]*math.sqrt(float(np.dot(pi,(tau/tau[-1])**2)))
    scale=np.maximum.reduce([np.abs(x),se,np.full(x.shape,rms),np.full(x.shape,design_se)])
    xx,ss,gg,rr=x/scale,se/scale,design_se/scale,rms/scale
    for _ in range(54):
        q=(lo+hi)*.5
        high_tail=np.clip(special.stdtr(df,-q),alpha*floor,alpha*(1-floor))
        g=special.ndtri(alpha-high_tail)-special.ndtri(high_tail)
        positive=2*gg*(xx-ss*q)>rr**2*g
        lo=np.where(positive,q,lo); hi=np.where(positive,hi,q)
    return (lo+hi)*.5

def _order_cutoff(values, coverage, zero=0.):
    rank = (len(values) + 1) * (1 - Fraction(str(coverage)))
    k = rank.numerator // rank.denominator
    return (float(np.partition(values, k - 1)[k - 1]) if k else zero), k


def _binomial_lower(n, k, alpha, rounding):
    """Directed decimal bound on P(Binomial(n, alpha) < k) using positive terms."""
    if k == 0:
        return Decimal(0)
    a, b = alpha.numerator, alpha.denominator - alpha.numerator
    with localcontext() as ctx:
        ctx.prec = 52
        ctx.Emin, ctx.Emax = MIN_EMIN, MAX_EMAX
        ctx.rounding = rounding
        # Integer powers by repeated squaring preserve the directed enclosure.
        base = Decimal(b) / Decimal(a+b)
        term = Decimal(1)
        exponent = n
        while exponent:
            if exponent & 1:
                term *= base
            exponent //= 2
            if exponent:
                base *= base
        total = term
        for j in range(1, k):
            term = term * ((n-j+1)*a) / (j*b)
            total += term
        return total


def _failure_bounds(n, k, alpha):
    if k <= n - k + 1:
        return (_binomial_lower(n, k, alpha, ROUND_FLOOR),
                _binomial_lower(n, k, alpha, ROUND_CEILING))
    # Reflection uses the shorter tail. Subtract the upper bound for a lower bound.
    reverse = 1-alpha
    above = _binomial_lower(n, n-k+1, reverse, ROUND_CEILING)
    below = _binomial_lower(n, n-k+1, reverse, ROUND_FLOOR)
    with localcontext() as ctx:
        ctx.prec = 52
        ctx.rounding = ROUND_FLOOR
        low = max(Decimal(0), 1-above)
        ctx.rounding = ROUND_CEILING
        return low, min(Decimal(1), 1-below)


def _upper_float(bound):
    approximate = float(bound)
    if Decimal.from_float(approximate) < bound:
        return math.nextafter(approximate, math.inf)
    return approximate


def _panel_rank(n, coverage, confidence):
    """Choose a certified order statistic independently within this stratum."""
    alpha = 1-Fraction(str(coverage))
    budget = (1-Fraction(str(confidence)))/2
    ambiguous = False

    def allowed(k):
        nonlocal ambiguous
        low, high = _failure_bounds(n, k, alpha)
        if high <= budget:
            return True, high
        if low > budget:
            return False, high
        if n <= 2048:
            # Includes exact equality at small panels and at dyadic boundaries.
            a, b = alpha.numerator, alpha.denominator-alpha.numerator
            term = b**n
            total = term
            for j in range(1, k):
                term = term * ((n-j+1)*a) // (j*b)
                total += term
            exact = Fraction(total, alpha.denominator**n)
            with localcontext() as ctx:
                ctx.prec = 52
                ctx.rounding = ROUND_CEILING
                return exact <= budget, Decimal(exact.numerator)/Decimal(exact.denominator)
        # A larger unresolved boundary is rejected conservatively and identified on export.
        ambiguous = True
        return False, high

    if not n:
        return 0, Decimal(0), False
    from scipy.stats import binom
    initial = binom.ppf(float(budget), n, float(alpha))
    guess = int(initial) if math.isfinite(initial) else n//2
    good, _ = allowed(guess)
    left, right = (guess, n+1) if good else (0, guess)
    if good and (guess == n or not allowed(guess+1)[0]):
        right = guess+1
    elif not good and guess and allowed(guess-1)[0]:
        left = guess-1
    while right-left>1:
        mid = (left+right)//2
        if allowed(mid)[0]:
            left = mid
        else:
            right = mid
    return left, allowed(left)[1], ambiguous


def _rank_threshold(ref, d, tau, pi, *, logarithmic=False):
    scores_by_group = {}
    strong_groups = set()
    threshold = d.get('truth_magnitude_threshold')
    score_function=_log_tail_scores if logarithmic else _tail_scores
    zero=-math.inf if logarithmic else 0.
    for offset in range(0, len(ref), 512):
        chunk = ref[offset:offset + 512]
        scores = score_function([r['truth'] for r in chunk], [r['uniform'] for r in chunk],
                                _posterior(chunk, tau, pi, logarithmic=logarithmic))
        for row, score in zip(chunk, scores):
            group = row['group']
            scores_by_group[group] = min(scores_by_group.get(group, 1.), float(score))
            if threshold is not None and abs(row['truth']) >= threshold:
                strong_groups.add(group)
    if threshold is None:
        cutoff, k = _order_cutoff(list(scores_by_group.values()), d['coverage'],zero)
        return cutoff, {'lower_tail_rank': k}
    strata = []
    for strong, label in ((False, 'max_abs_truth_below_threshold'), (True, 'max_abs_truth_at_or_above_threshold')):
        values = [score for group, score in scores_by_group.items() if (group in strong_groups) == strong]
        row = dict(stratum=label, reference_groups=len(values))
        if 'panel_confidence' in d:
            k, upper, ambiguous = _panel_rank(len(values), d['coverage'], d['panel_confidence'])
            cutoff = float(np.partition(values, k-1)[k-1]) if k else zero
            row.update(failure_upper_bound=_upper_float(upper), failure_upper_bound_decimal=str(upper),
                       conservative_numeric_boundary=ambiguous)
        else:
            cutoff, k = _order_cutoff(values, d['coverage'],zero)
        row.update(lower_tail_rank=k, lower_tail_cutoff=cutoff)
        strata.append(row)
    details = dict(truth_magnitude_threshold=threshold, reference_strata=strata,
                   coverage_target='exchangeable_future_group_conditional_on_prespecified_truth_magnitude_stratum',
                   combination='minimum_conformity_cutoff_from_both_strata')
    if 'panel_confidence' in d:
        with localcontext() as ctx:
            ctx.prec = 54
            ctx.rounding = ROUND_CEILING
            bound = min(Decimal(1), sum(Decimal(row['failure_upper_bound_decimal']) for row in strata))
        details.update(coverage_target='two_stratum_complete_group_reference_panel_tolerance',
                       panel_confidence=d['panel_confidence'], future_group_coverage=d['coverage'],
                       confidence_allocation='equal_bonferroni_two_strata',
                       joint_failure_upper_bound=_upper_float(bound), joint_failure_upper_bound_decimal=str(bound))
    return min(row['lower_tail_cutoff'] for row in strata), details


def _interpretation(d):
    """Describe the actual confidence procedure used by this run and its export."""
    mode = d['procedure']
    if mode.startswith('fab_'):
        student = mode == 'fab_student'
        label = 'Student t' if student else 'Gaussian'
        label_zh = 'Student t' if student else '正态'
        target = ('One prespecified fixed effect in its original units.', '一个预先指定的固定效应，保留原始单位。')
        unit = ('One unshrunk estimate per target.', '每个目标对应一个未经收缩的效应估计。')
        law = (('At the true effect, (estimate − effect)/estimated SE has a central Student t distribution with the specified residual df.',
                '在真实效应处，（估计值 − 效应）/估计标准误服从给定残差自由度的中心 t 分布。')
               if student else ('Gaussian estimate centered on the fixed effect with a known sampling SD.',
                                '估计值服从以固定效应为均值、抽样标准差已知的正态分布。'))
        role = (('The working prior, tail floor and working design SE used to allocate tails are specified independently of the evaluation block.',
                 '工作先验、尾部概率下限及分配尾部概率的设计标准误须独立于待评估组预先确定。')
                if student else ('The working prior and tail floor are specified independently of the evaluation block.',
                                 '工作先验与尾部概率下限须独立于待评估组预先确定。'))
        interval = ('Pointwise frequentist confidence interval obtained by inverting a ' + label + ' acceptance region. Target truth is not an input.',
                    '通过反演' + label_zh + '接受域得到逐效应频率学置信区间。计算无需目标真值。')
        multiplicity = ('Pointwise coverage for prespecified effects. Simultaneous or post-selection coverage requires additional design.',
                        '覆盖率针对预先指定的单个效应。多个效应同时覆盖或筛选后覆盖需要相应设计。')
        validity = ('A frozen prior may guide tail allocation. The sampling pivot and independence govern frequentist coverage.',
                    '冻结的先验用于分配两侧尾部概率。频率学覆盖取决于枢轴量分布和独立性条件。')
        checks = ('Compare the returned endpoints with direct pivot inversion and equal-tailed limits.',
                  '可用直接反演枢轴量及等尾特例核对端点。')
        limits = ('Accuracy of a reported SE or pivot in the supplied study, interval shortening, and post-selection coverage.',
                  '实际研究中标准误或枢轴量的准确性、区间缩短及筛选后覆盖仍需单独验证。')
        title = ('Prior-assisted ' + label + ' confidence intervals', '先验辅助的' + label_zh + '置信区间')
        question = ('Which values are compatible with this fixed effect at the requested confidence level?',
                    '在指定置信水平下，这个固定效应有哪些可能取值？')
        formula_id = 'calibration.fab_student' if student else 'calibration.fab_spending'
    else:
        joint = d['rank_unit'] == 'complete_group'
        target = (('All effects in one complete future exchangeable group.', '一个未来可交换完整组中的全部效应。')
                  if joint else ('One prespecified effect per future exchangeable group.', '每个未来可交换组中一个预先指定的效应。'))
        unit = ('One exchangeable group contributes one rank.', '每个可交换组只贡献一个秩。')
        law = ('Use a frozen mixture posterior CDF as a scoring rule and rank the reference group scores.',
               '用冻结的混合后验分布函数计算分数，再按参考组排序。')
        role = ('Independent prior training, exact reference effects, exchangeable reference and target groups, and independent uniform randomization at atoms.',
                '先验训练须独立。参考效应真值须准确，参考组和目标组须可交换，在离散概率点使用独立均匀随机数。')
        interval = ('Finite-sample marginal conformal coverage for a future group. A zero rank gives the whole real line. At the spike use includes_zero with the reported interval hull.',
                    '共形集合对一个未来组提供有限样本边际覆盖。秩为零时取整个实数轴。零点是否属于集合由 includes_zero 判定。')
        multiplicity = (('Simultaneous within one complete future group using its least conforming member. No joint guarantee across all future groups.',
                          '用组内最低一致性分数校准，同一个未来完整组内同时覆盖。多个未来组之间无联合覆盖保证。')
                        if joint else ('Marginal for one independently prespecified member per group. Selection using the observed effects changes this guarantee.',
                                       '覆盖针对每组事先选定的一个成员。依据效应观测值挑选成员会改变覆盖保证。'))
        validity = ('Reference and target groups follow the same sampling and member-selection rule; train, reference and target groups are disjoint.',
                    '参考组和目标组须采用同一抽样与成员选择规则，训练组、参考组和目标组互不重叠。')
        checks = ('Check the rank over groups, the zero-rank limit and randomized membership at the point mass.',
                  '可核对分组秩、零秩极限和点质量处的随机化归属。')
        limits = ('Conditional coverage for every phenotype or population, transport to nonexchangeable groups, and recovery from noisy reference labels.',
                  '逐表型或逐群体条件覆盖、向不可交换群体迁移及使用含误差真值标签均需额外依据。')
        title = (('Group-conformal effect sets for a complete group', '完整组的共形效应集合') if joint else
                 ('Group-conformal effect sets for a prespecified member', '预先指定成员的分组共形效应集合'))
        question = (('Which effect sets jointly cover the members of one future group?', '哪些效应集合可同时覆盖一个未来组中的所有成员？') if joint else
                    ('Which effect set covers a prespecified member of a future group?', '哪个效应集合覆盖未来组中预先指定的成员？'))
        formula_id = 'calibration.eb_block_pit'
        if 'truth_magnitude_threshold' in d:
            title = ('Effect intervals calibrated in two magnitude strata', '按真实效应强度分层校准的区间')
            law = ('Take one minimum conformity score per reference group and calibrate separately above and below the prespecified maximum absolute true effect cutoff. Apply the more permissive cutoff to all targets.',
                   '每个参考组贡献一个最小一致性分数。按事先指定的组内最大绝对真效应阈值分层校准，用两层中较宽的界限构造所有目标集合。')
            interval = ('Marginal future-group coverage within each of the two prespecified magnitude strata. If either stratum has rank zero, the result is the entire real line. Use includes_zero at the atom.',
                        '在两个预先指定的效应强度层内分别覆盖未来组。任一层的秩为零时，结果为全实数轴。依据 includes_zero 判定零点。')
            validity = ('The threshold and member selection are fixed independently. Within each stratum, the target and reference groups are exchangeable. Reference effects are exact.',
                        '强度阈值和成员选择规则独立预定。每层内目标组与参考组可交换，参考效应真值准确。')
            formula_id = 'calibration.truth_strata_pit'
        if 'panel_confidence' in d:
            title = ('Complete-group intervals with reference-panel confidence', '具有参考库置信度的整组效应区间')
            interval = ('With the declared reference-panel confidence, conditional coverage of one future complete group reaches the target in both strata. A zero rank in either stratum gives the full real line.',
                        '按照指定的参考库置信度，两层中各自一个未来完整组的条件覆盖率均达到目标。任一层秩为零时取全实数轴。')
            role = ('IID reference groups within each predefined stratum, known reference effects and independent frozen prior.',
                    '预定的各强度层内完整参考组独立同分布。参考效应真值已知，先验由独立训练组冻结。')
            validity = ('In each stratum the new group follows the same law independently of the reference panel. Within-group dependence is allowed.',
                        '各层未来组须独立于参考库且服从该层同一分布，允许组内成员相关。')
            law = ('Invert a lower binomial tail per stratum using equal allocation of panel failure probability. Use the smaller conformity cutoff.',
                   '两层等分参考库失败概率，分别反演二项分布下尾，再取两层一致性截止值的较小者。')
            formula_id = 'calibration.reference_panel_tolerance'
    fields = dict(estimand=target, analysis_unit=unit, likelihood_or_loss=law, conditioning_and_parameter_roles=role,
                  interval_type=interval, multiplicity=multiplicity, correction_applicability=validity,
                  validation_can_establish=checks, validation_not_established=limits)
    formula = next(f for f in FORMULAS if f['id'] == formula_id)
    refs = [r for r in REFERENCES if r['url'] in formula['reference_urls']]
    contract = dict(schema='oryvia.inference_contract.v1', method_id='sparse_calibration', procedure=mode,
                    rank_unit=d.get('rank_unit'), source_anchors=['eb_group_intervals.py:compute'],
                    documentation=['docs/sparse_calibration.md'], validation_sources=['tests/eb_group_intervals_tests.py'],
                    reference_urls=formula['reference_urls'], audit_scope='Procedure-specific definition; study assumptions are declared by the user.',
                    **{k:v[0] for k,v in fields.items()})
    if 'truth_magnitude_threshold' in d:
        contract['truth_magnitude_threshold'] = d['truth_magnitude_threshold']
        contract['effect_unit'] = d['effect_unit']
    if 'panel_confidence' in d:
        contract['future_group_coverage'] = d['coverage']
        contract['panel_confidence'] = d['panel_confidence']
    contract['localized'] = {'zh-CN':{k:v[1] for k,v in fields.items()}}
    encoded = json.dumps(contract,ensure_ascii=False,sort_keys=True,separators=(',', ':')).encode('utf8')
    contract['definition_sha256'] = hashlib.sha256(encoded).hexdigest()
    summary = dict(title_en=title[0], title_zh=title[1], question_en=question[0], question=question[1],
                   scope_en=' '.join((target[0], interval[0], multiplicity[0])),
                   scope=''.join((target[1], interval[1], multiplicity[1])))
    return summary, contract, [formula], refs

def compute(payload,config=None,outdir=None,*,check=False):
    d,tau,pi,groups=prepare(payload,config)
    if check:return {'method_id':'sparse_calibration','status':'READY','target_n':len(d['targets']),'procedure':d['procedure']}
    rows=d['targets']; mode=d['procedure']; mass=float(d['coverage'])
    audit={'prior_sha256':hashlib.sha256(json.dumps(d['prior'],sort_keys=True,separators=(',',':')).encode()).hexdigest(),
           'target_groups':len(groups['targets']),'coverage':mass,'effect_unit':d['effect_unit'],'procedure':mode}
    x=np.array([r['estimate'] for r in rows],dtype=float); se=np.array([r['se'] for r in rows],dtype=float)
    out=[dict(id=r['id'],group=r['group']) for r in rows]
    if mode in ('fab_normal','fab_student'):
        floor=float(d.get('tail_floor',.05)); alpha=float(1-Fraction(str(d['coverage'])))
        if mode=='fab_student':
            df=np.array([r['df'] for r in rows],dtype=float)
            args=(se,df,d['design_se'],tau,pi,alpha,floor)
            lower=x-se*_student_distances(x,*args); upper=x+se*_student_distances(-x,*args)
        else:
            lower=x-se*_fab_distances(x,se,tau,pi,alpha,floor)
            upper=x+se*_fab_distances(-x,se,tau,pi,alpha,floor)
        if not np.isfinite(lower).all() or not np.isfinite(upper).all(): raise ValueError('FAB endpoint outside numeric range')
        for row,l,h in zip(out,lower,upper):row.update(lower=float(l),upper=float(h))
        audit.update(tail_floor=floor,coverage_target=('pointwise_fixed_effect_known_gaussian_sampling_sd' if mode=='fab_normal' else 'pointwise_fixed_effect_exact_student_pivot'))
        if mode=='fab_student':audit['independent_design_se']=d['design_se']
    else:
        cutoff,rank_details=_rank_threshold(d['reference'],d,tau,pi)
        strata=rank_details.get('reference_strata',[])
        nonzero_ranks=(all(r['lower_tail_rank']>0 for r in strata) if strata else rank_details['lower_tail_rank']>0)
        log_cutoff=None
        if nonzero_ranks and cutoff<np.finfo(float).tiny:
            value,rank_details=_rank_threshold(d['reference'],d,tau,pi,logarithmic=True)
            for r in rank_details.get('reference_strata',[]):
                log_value=r['lower_tail_cutoff']
                r['lower_tail_log_cutoff']=log_value if math.isfinite(log_value) else None
                r['lower_tail_cutoff']=(math.exp(log_value) or None) if math.isfinite(log_value) else 0.
            if math.isfinite(value):
                log_cutoff=value
                cutoff=math.exp(value) or None
        cutoff_state=('finite_log_tail' if log_cutoff is not None else 'zero_rank' if not nonzero_ranks
                      else 'zero_conformity' if cutoff==0 else 'finite')
        audit.update(reference_groups=len(groups['reference']),lower_tail_cutoff=cutoff,
                     lower_tail_log_cutoff=(log_cutoff if log_cutoff is not None else math.log(cutoff) if cutoff else None),
                     cutoff_status=cutoff_state,
                     rank_unit=d['rank_unit'],coverage_target='exchangeable_future_group_randomized_confidence_set',
                     zero_membership='Use includes_zero with the closed hull; randomized atom membership is part of the set.')
        audit.update(rank_details)
        for offset in range(0,len(rows),512):
            chunk=rows[offset:offset+512]
            deep=log_cutoff is not None
            comp=_posterior(chunk,tau,pi,logarithmic=deep)
            score_function=_log_tail_scores if deep else _tail_scores
            scores0=score_function(np.zeros(len(chunk)),[r['uniform'] for r in chunk],comp)
            for row,z,w,m,s in zip(out[offset:offset+512],scores0,*comp):
                if deep:
                    row.update(lower=_deep_quantile(log_cutoff,w,m,s),upper=_deep_quantile(log_cutoff,w,m,s,upper=True),
                               whole_real_line=False,includes_zero=bool(z>=log_cutoff))
                elif cutoff==0:
                    row.update(lower=None,upper=None,whole_real_line=True,includes_zero=True)
                else:
                    row.update(lower=mixture_quantile(cutoff,w,m,s),upper=mixture_quantile(cutoff,w,m,s,upper_tail=True),
                               whole_real_line=False,includes_zero=bool(z>=cutoff))
    summary, contract, formulas, references = _interpretation(d)
    result=dict(schema='oryvia.effect_interval_calibration.v1',method_id='sparse_calibration',status='complete',
                summary=summary,inference_contract=contract,summary_rows=[audit],rows=out,receipt=audit,
                references=references,formulas=formulas,files=[])
    if outdir is not None:
        dest=Path(outdir);dest.mkdir(exist_ok=True,parents=True)
        _write(dest/'calibrated_effect_intervals.tsv',out)
        result['files']=['calibrated_effect_intervals.tsv','calibrated_effect_intervals.json']
        (dest/result['files'][1]).write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    return result


def example(name):
    """Small deterministic teaching cases; real studies supply their own independent data."""
    stratified = name in ('magnitude_stratified_member', 'magnitude_stratified_group')
    if stratified:
        name = 'one_prespecified_member' if name == 'magnitude_stratified_member' else 'complete_group'
    if name not in {'complete_group','one_prespecified_member','fab_normal','fab_student'}:
        raise ValueError('Unknown effect-interval example')
    rng=np.random.default_rng(185018)
    rank=name in ('complete_group','one_prespecified_member')
    settings={'procedure':'block_pit' if rank else name,'coverage':.9,'effect_unit':'cm per allele',
              'prior':{'tau':[0,.4,1.2],'pi':[.55,.35,.1],'training_group_ids':['TRAINING']},
              'independent_training_confirmed':True}
    def generate(prefix,n,reference=False):
        obs=[]
        for k in range(n):
            center=rng.normal() if rng.uniform()>.5 else 0.
            for j in range(1 if name=='one_prespecified_member' else 2):
                se=.3; truth=center*(1+.15*j)
                val={'id':f'{prefix}{k}.{j}','group':f'{prefix}{k}','estimate':float(truth+se*rng.normal()),'se':se}
                if rank:val['uniform']=float(rng.uniform())
                if reference:val['truth']=float(truth)
                if name=='fab_student':val.update(df=14,se=float(se*math.sqrt(rng.chisquare(14)/14)))
                obs.append(val)
        return obs
    if rank:
        settings.update(rank_unit=name,reference=generate('C',99 if stratified else 19,True),exchangeable_groups_and_exact_reference_confirmed=True)
        if stratified:
            settings['truth_magnitude_threshold'] = .5
    elif name=='fab_student':
        settings.update(design_se=.35,student_pivot_confirmed=True)
    else:
        settings['known_gaussian_se_confirmed']=True
    settings['targets']=generate('T',3)
    return {'method_id':'sparse_calibration','payload':{'effect_calibration':settings},'config':{},'synthetic':True}
