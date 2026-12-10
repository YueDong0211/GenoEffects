"""Explicit identification diagnostics for individual-population genomic analyses.

This module evaluates assumptions' mathematical consequences; it cannot verify
instrument validity, direction, or mediator exchangeability from associations.
Joint covariance is ordered [all X1 instruments, ..., all XK, all Y].
"""
from __future__ import annotations

from decimal import Decimal, localcontext
from fractions import Fraction

import argparse
import copy
import json
from pathlib import Path

import numpy as np
from scipy import linalg, optimize, stats

from inference_diagnostics import array, covariance, export_result, column_norms
from numeric_json import loads as scientific_json_loads

METHOD_ID = 'causal_identification'
SCHEMA = 'oryvia.causal_identification.v1'
PAYLOAD_KEYS = {'instrument_ids', 'exposure_names', 'exposure_associations',
    'outcome_associations', 'joint_covariance', 'candidate_effects', 'direct_effect_bounds',
    'exposure_r2', 'outcome_r2', 'reliability_grid', 'stratum_probability',
    'intermediate_probability', 'mediator_probability', 'outcome_mean',
    'outcome_support', 'unit', 'provenance', 'exposure_scale_panel', 'first_stage_df', 'outcome_df'}
CONFIG_KEYS = {'kind', 'confidence_level', 'covariance_status', 'policy_type'}
LIMITS = {'max_joint_dimension': 256, 'max_candidates': 2001, 'max_work': 100000000,
          'max_policy_cells': 100000}
REFERENCES = [
    {'title': 'Estimation of the Parameters of a Single Equation in a Complete System of Stochastic Equations',
     'url': 'https://doi.org/10.1214/aoms/1177730090', 'supports': 'Anderson--Rubin test inversion; the known-summary-covariance quadratic used here is derived explicitly.'},
    {'title': 'Some Problems in Interval Estimation', 'url': 'https://doi.org/10.1111/j.2517-6161.1954.tb00159.x',
     'supports': 'Fieller ratio sets can be bounded, disconnected, unbounded, or empty.'},
    {'title': 'Mendelian randomization with invalid instruments: effect estimation and bias detection through Egger regression',
     'url': 'https://doi.org/10.1093/ije/dyv080', 'supports': 'Invalid instruments require explicit assumptions; the bounded direct-effect calculation here is sensitivity analysis, not MR-Egger.'},
    {'title': 'Orienting the causal relationship between imprecisely measured traits using GWAS summary data',
     'url': 'https://doi.org/10.1371/journal.pgen.1007081', 'supports': 'Reliability-dependent direction diagnostics; measurement error can reverse orientation.'},
    {'title': 'Interventional effects for mediation analysis with multiple mediators',
     'url': 'https://doi.org/10.1097/EDE.0000000000000596', 'supports': 'Specify stochastic interventions and their estimands; do not conflate them with natural effects.'},
]
REFERENCES.append({'title': 'Plausibly Exogenous', 'url': 'https://doi.org/10.1162/REST_a_00139',
                   'supports': 'Sensitivity analysis by taking a union over prespecified direct effects.'})
FORMULAS = [
    {'id': 'CI.02', 'latex': r'q_b=\widehat\Gamma-b\widehat\gamma,\quad\Omega_b=\Sigma_{YY}+b^2\Sigma_{XX}-b(\Sigma_{XY}+\Sigma_{YX})',
     'meaning': 'Known joint Gaussian association errors include LD and sample-overlap covariance.'},
    {'id': 'CI.03', 'latex': r'Q_b=q_b^T\Omega_b^+q_b\sim\chi^2_{\operatorname{rank}(\Omega_b)}',
     'meaning': 'Only when the null is correct and q lies in covariance support. Rank zero is a deterministic constraint.'},
    {'id': 'CI.04', 'latex': r'Q_b^{\mathcal A}=\min_{\alpha\in\mathcal A}(q_b-\alpha)^T\Omega_b^{-1}(q_b-\alpha)',
     'meaning': 'A prespecified direct-effect box gives a conservative composite-null sensitivity test, not a test that pleiotropy is absent.'},
    {'id': 'CI.07', 'latex': r'B_\theta=[-(\theta^T\otimes I_J),I_J],\quad\Omega_\theta=B_\theta\Sigma B_\theta^T',
     'meaning': 'Multiexposure joint null with column-major stacking, preserving all covariance blocks.'},
    {'id': 'CI.10', 'latex': r'D(k_X,k_Y)=r_{GX}^2/k_X-r_{GY}^2/k_Y',
     'meaning': 'Classical measurement-error sensitivity only; corrected values greater than one are inconsistent scenarios.'},
    {'id': 'CI.13', 'latex': r'\Psi(a,K)=\sum_{c,l,m} f_C(c)p(l\mid a,c)K(m\mid l,c)\mu(a,l,m,c)',
     'meaning': 'Finite stochastic-policy g-formula; positive policy mass must have an identified outcome mean.'},
]
FORMULAS[0].update(symbols={'gammahat':'J-vector of aligned instrument-to-exposure associations',
    'Gammahat':'J-vector of instrument-to-outcome associations','b':'candidate exposure effect on outcome',
    'Sigma_XX,Sigma_YY':'association sampling covariance blocks','Sigma_XY':'cross-study/trait sampling covariance, including overlap',
    'q_b':'candidate null residual','Omega_b':'covariance of that residual'},
    units='q_b in outcome association units; Omega_b in squared outcome association units.',
    assumptions=['Joint Gaussian summary errors and mean Gamma=b*gamma with zero direct effects.',
        'Allele, instrument, population, effect-scale and LD mean-model alignment must precede this calculation.'],reference_urls=[REFERENCES[0]['url']])
FORMULAS[1].update(symbols={'Omega_b+':'Moore--Penrose inverse on positive covariance eigenspace',
    'rank':'numerically resolved rank under the exported binary64 rule','Q_b':'quadratic candidate-null statistic',
    'chi2_r':'chi-square reference with r degrees of freedom; r=0 is a deterministic constraint'},
    units='Q_b and chi-square threshold are dimensionless.',
    assumptions=['Known covariance gives conditional Gaussian finite-sample calibration; estimated covariance gives only a plug-in procedure.',
        'q_b must be in covariance support; pseudoinverse alone cannot discard null-space violations.',
        'General finite candidate grids do not delimit the complete continuous confidence set.'],reference_urls=[REFERENCES[0]['url'],REFERENCES[1]['url']])
FORMULAS[2].update(symbols={'alpha':'instrument-specific direct outcome effects','A':'prespecified Cartesian box from direct_effect_bounds',
    'Q_b^A':'minimum quadratic residual over allowed direct effects'},
    units='alpha in outcome association units; quadratic statistic dimensionless.',
    assumptions=['For multiple instruments the bounded test requires positive definite residual covariance. For one instrument, zero variance enforces exact membership in the direct-effect range.',
        'The true direct-effect vector must belong to the declared box for the conservative reference-test interpretation.',
        'Choosing bounds after seeing the same residuals invalidates a prespecified-coverage claim.'],reference_urls=[REFERENCES[0]['url'],REFERENCES[1]['url'],REFERENCES[2]['url'],REFERENCES[5]['url']])
FORMULAS[3].update(symbols={'theta':'K-vector of candidate exposure effects','J,K':'instrument count and exposure count',
    'I_J':'J-by-J identity','Sigma':'joint covariance ordered [X1 instruments,...,XK instruments,Y instruments]',
    'B_theta':'linear residual map from joint summaries to Y-X*theta'},
    units='Each theta_k has outcome units per exposure-k unit; transformed covariance is in squared outcome association units.',
    assumptions=['All cross-exposure, cross-instrument, and outcome cross-covariances must be supplied consistently.',
        'Observed design rank does not establish population conditional instrument strength or validity.'],reference_urls=[REFERENCES[0]['url']])
FORMULAS[4].update(symbols={'r_GX^2,r_GY^2':'observed explained-variance proportions under comparable correlation definitions',
    'k_X,k_Y':'user-supplied classical measurement reliabilities in (0,1]','D':'difference of corrected explained proportions'},
    units='Dimensionless proportions; corrected proportions greater than one are incompatible scenarios.',
    assumptions=['Classical nondifferential measurement-error correction and comparable genotype associations.',
        'Orientation is a sensitivity diagnostic; exclusion, confounding and reverse causality remain unresolved.'],reference_urls=[REFERENCES[3]['url']])
FORMULAS[5].update(symbols={'a':'0 reference exposure or 1 target exposure','c,l,m':'finite stratum, intermediate and mediator categories',
    'f_C(c)':'target stratum probability','p(l|a,c)':'intermediate distribution under exposure a',
    'K(m|l,c)':'explicit marginal or conditional stochastic mediator policy',
    'mu(a,l,m,c)':'identified outcome mean for the specified intervention cell','Psi':'expected outcome under that policy'},
    units='Psi and direct/indirect policy contrasts use outcome units; probabilities are dimensionless.',
    assumptions=['Consistency, intervention-specific positivity, and sequential exchangeability for the intended causal interpretation.',
        'Every cell with positive policy mass must have a justified outcome mean. Unsupported means are not set to zero.',
        'The implementation computes finite supplied-nuisance g-formula values; no confidence interval is fabricated without joint estimation uncertainty.'],reference_urls=[REFERENCES[4]['url']])


REFERENCES.append({'title':'Bonferroni simultaneous confidence intervals', 'url':'https://www.itl.nist.gov/div898/handbook/prc/section4/prc473.htm',
    'supports':'The union bound controls joint error using two marginal t intervals without assuming their independence.'})
FORMULAS.append({'id':'CI.14','latex':r'I_j=\hat b_j\pm t_{1-\alpha/4,\nu_j}\,s_j,\quad C=\{\theta:\theta I_X\cap (I_Y-A)\ne\varnothing\}',
    'meaning':'For one instrument project both simultaneous marginal intervals through the linear restriction. Direct effects span the prespecified interval A.',
    'symbols':{'nu_j':'positive residual degrees of freedom for the corresponding marginal fit','s_j':'marginal sampling standard error','alpha':'one minus the requested confidence level'},
    'units':'effect in units of outcome/exposure','assumptions':['Coverage uses both marginal t pivots. Estimated kinship and variance components can make those pivots approximate.'],
    'reference_urls':[REFERENCES[-1]['url']]})


def _config(config):
    cfg = dict(config or {})
    if set(cfg)-CONFIG_KEYS: raise ValueError('Unknown causal-identification setting')
    cfg.setdefault('kind', 'weak_iv'); cfg.setdefault('confidence_level', .95)
    cfg.setdefault('covariance_status', 'estimated'); cfg.setdefault('policy_type', 'marginal')
    if cfg['kind'] not in ('weak_iv','multivariable_iv','direction_sensitivity','mediation_policy'):
        raise ValueError('Unknown causal-identification kind')
    level = float(array(cfg['confidence_level'],'confidence_level',0))
    if not 0 < level < 1: raise ValueError('confidence_level must be strictly between zero and one')
    cfg['confidence_level'] = level
    if cfg['covariance_status'] not in ('known','estimated'): raise ValueError('covariance_status must be known or estimated')
    if cfg['policy_type'] not in ('marginal','conditional'): raise ValueError('policy_type must be marginal or conditional')
    return cfg


def _scalar_joint_covariance(value):
    from fractions import Fraction
    a = array(value,'joint_covariance',2)
    if a.shape != (2,2) or a[0,1] != a[1,0] or a[0,0] < 0 or a[1,1] < 0:
        raise ValueError('Scalar joint covariance needs symmetric cross-covariance and nonnegative variances')
    first, cross, second = (Fraction.from_float(float(z)) for z in (a[0,0],a[0,1],a[1,1]))
    if cross*cross > first*second:
        raise ValueError('Cross-covariance exceeds the two marginal standard errors multiplied together')
    return a


def _iv_input(payload, cfg):
    x = array(payload.get('exposure_associations'),'exposure_associations')
    if cfg['kind']=='weak_iv':
        if x.ndim != 1: raise ValueError('weak_iv requires a vector of one exposure association per instrument')
        x=x[:,None]
    elif x.ndim!=2: raise ValueError('multivariable_iv requires instruments-by-exposures associations')
    j,k=x.shape
    if j<1 or k<1 or j*(k+1)>LIMITS['max_joint_dimension']:
        raise ValueError('Joint covariance dimension is outside the declared supported budget')
    ids=payload.get('instrument_ids')
    if not isinstance(ids,list) or len(ids)!=j or any(not isinstance(i,str) or not i for i in ids) or len(set(ids))!=j:
        raise ValueError('Unique ordered instrument_ids are required')
    if 'exposure_names' in payload:
        names=payload['exposure_names']
        if not isinstance(names,list) or len(names)!=k or any(not isinstance(n,str) or not n for n in names) or len(set(names))!=k:
            raise ValueError('exposure_names must be unique and match the association columns')
    y=array(payload.get('outcome_associations'),'outcome_associations',1)
    if y.size!=j: raise ValueError('Outcome associations must have the same instrument order')
    sigma=(_scalar_joint_covariance(payload.get('joint_covariance')) if j==k==1 else covariance(payload.get('joint_covariance'),j*(k+1),allow_singular=True))
    candidates=array(payload.get('candidate_effects'),'candidate_effects')
    if cfg['kind']=='weak_iv' and candidates.ndim==1:candidates=candidates[:,None]
    if candidates.ndim!=2 or candidates.shape[1]!=k or not 1<=len(candidates)<=LIMITS['max_candidates']:
        raise ValueError('candidate_effects must be a nonempty candidate-by-exposure array')
    if len(candidates)*j**3>LIMITS['max_work']:
        raise ValueError('Candidate covariance factorization exceeds the declared work budget')
    bounds=None
    if 'direct_effect_bounds' in payload:
        bounds=array(payload['direct_effect_bounds'],'direct_effect_bounds',2)
        if bounds.shape!=(j,2) or np.any(bounds[:,0]>bounds[:,1]):raise ValueError('Direct-effect bounds must be ordered lower/upper pairs per instrument')
    return x,y,sigma,candidates,bounds


def _direction_input(payload):
    rx=float(array(payload.get('exposure_r2'),'exposure_r2',0));ry=float(array(payload.get('outcome_r2'),'outcome_r2',0))
    if not 0<=rx<=1 or not 0<=ry<=1:raise ValueError('Squared correlations must lie between zero and one')
    grid=array(payload.get('reliability_grid'),'reliability_grid',2)
    if grid.shape[1]!=2 or not 1<=len(grid)<=LIMITS['max_candidates'] or np.any(grid<=0) or np.any(grid>1):
        raise ValueError('Reliability scenarios must be nonempty [kX,kY] pairs in (0,1]')
    return rx,ry,grid


def _simplex(values, name, axis=-1):
    if np.any(values<0) or np.any(values>1):raise ValueError(name+' probabilities must lie in [0,1]')
    tolerance=64*np.finfo(float).eps*values.shape[axis]
    if not np.all(np.abs(np.sum(values,axis=axis)-1)<=tolerance):
        raise ValueError(name+' must sum to one; probabilities are not silently renormalized')


def _policy_input(payload):
    fc=array(payload.get('stratum_probability'),'stratum_probability',1)
    pl=array(payload.get('intermediate_probability'),'intermediate_probability',3)
    pm=array(payload.get('mediator_probability'),'mediator_probability',4)
    # Ordering C,A,L,M is deliberately fixed and exported with the result.
    if not len(fc) or pl.shape[0]!=len(fc) or pl.shape[1]!=2 or pl.shape[2]<1 or pm.shape[:3]!=pl.shape or pm.shape[3]<1:
        raise ValueError('Policy shapes must be fC[C], pL[C,2,L], pM[C,2,L,M]')
    if pm.size>LIMITS['max_policy_cells']:raise ValueError('Finite policy calculation exceeds its declared cell budget')
    _simplex(fc,'stratum_probability');_simplex(pl,'intermediate_probability');_simplex(pm,'mediator_probability')
    raw=np.asarray(payload.get('outcome_mean'),dtype=object)
    if raw.shape!=pm.shape:raise ValueError('outcome_mean must have shape [C,2,L,M]')
    mu=np.zeros(raw.shape,dtype=float);observed=np.ones(raw.shape,dtype=bool)
    for index in np.ndindex(raw.shape):
        value=raw[index]
        if value is None:observed[index]=False
        else:mu[index]=float(array(value,'outcome_mean entry',0))
    support=payload.get('outcome_support')
    if support is not None:
        raw_support=np.asarray(support,dtype=object)
        if raw_support.shape!=pm.shape or any(not isinstance(v,(bool,np.bool_)) for v in raw_support.flat):
            raise ValueError('outcome_support must be an explicit boolean array with the same cell order')
        observed &= np.asarray(support,dtype=bool)
    return fc,pl,pm,mu,observed


def _scale_panel(payload, cfg, calculate=False):
    panel = payload['exposure_scale_panel']
    allowed = {'exposure_scale_panel','exposure_associations','outcome_associations','joint_covariance','candidate_effects','direct_effect_bounds','exposure_names','instrument_ids','provenance','unit'}
    if set(payload)-allowed: raise ValueError('Scale comparison accepts only single-instrument association summaries')
    if cfg['kind'] != 'weak_iv' or len(payload.get('instrument_ids', [])) != 1:
        raise ValueError('Scale comparison requires one frozen instrument and one exposure')
    if not isinstance(panel, dict) or set(panel) != {'cohort_id','primary','scales'}:
        raise ValueError('Declare a common material-set ID, primary scale and scale summaries')
    scales = panel['scales']
    if not isinstance(panel['cohort_id'], str) or not panel['cohort_id'].strip() or not isinstance(scales,list) or not 2 <= len(scales) <= 32:
        raise ValueError('A common cohort identifier and 2 to 32 prespecified scales are required')
    _,y,sigma,_,bounds = _iv_input(payload,cfg)
    seen, rows = set(), []
    for scale in scales:
        if not isinstance(scale,dict) or set(scale) != {'name','association','variance','exposure_outcome_covariance','unit'}:
            raise ValueError('Every scale needs a name, association, sampling variance, cross-covariance and ratio unit')
        name,unit = scale['name'],scale['unit']
        if not isinstance(name,str) or not name.strip() or name in seen or not isinstance(unit,str) or not unit.strip():
            raise ValueError('Use distinct scale names and explicit ratio units')
        seen.add(name)
        x = float(array(scale['association'],'scale association',0))
        var = float(array(scale['variance'],'scale variance',0))
        cov = float(array(scale['exposure_outcome_covariance'],'scale cross covariance',0))
        if var <= 0: raise ValueError('Scale comparison requires positive estimated exposure variance')
        matrix = _scalar_joint_covariance([[var,cov],[cov,float(sigma[1,1])]])
        if name == panel['primary'] and (x != payload['exposure_associations'][0] or not np.array_equal(matrix,sigma) or unit != payload.get('unit')):
            raise ValueError('Primary scale must reproduce the supplied main association, joint covariance and ratio unit')
        if calculate:
            wald = (x/np.sqrt(var))**2
            if not np.isfinite(wald): raise ValueError('First-stage Wald statistic exceeds the finite range')
            confidence_set = _fieller(x,y[0],matrix,cfg['confidence_level'],None if bounds is None else bounds[0])
            rows.append(dict(scale=name, primary=name==panel['primary'], association=x, standard_error=float(np.sqrt(var)), first_stage_wald_sq=float(wald), effect_unit=unit, confidence_set=confidence_set))
    if not isinstance(panel['primary'],str) or panel['primary'] not in seen: raise ValueError('Choose a primary scale listed in the panel')
    return {'cohort_id':panel['cohort_id'],'primary':panel['primary'],'rows':rows,
            'interpretation':'Per-scale Wald strength and marginal Fieller sets on their own units. Same material membership and preprocessing are supplied by the analyst. No scale is selected; no joint or multiplicity-adjusted coverage is asserted.'}

def validate_input(payload,config=None):
    cfg=_config(config)
    if not isinstance(payload,dict) or set(payload)-PAYLOAD_KEYS:raise ValueError('Unknown causal-identification input field')
    _projection_dfs(payload, cfg)
    if 'exposure_scale_panel' in payload: _scale_panel(payload,cfg)
    if cfg['kind'] in ('weak_iv','multivariable_iv'):
        x,_,_,grid,_=_iv_input(payload,cfg)
        return {'kind':cfg['kind'],'instruments':len(x),'exposures':x.shape[1],'candidates':len(grid),'missing_policy':'reject_no_zero_fill'}
    if cfg['kind']=='direction_sensitivity':
        _,_,grid=_direction_input(payload);return {'kind':cfg['kind'],'scenarios':len(grid)}
    fc,_,pm,_,_=_policy_input(payload)
    return {'kind':cfg['kind'],'strata':len(fc),'policy_cells':pm.size,'missing_policy':'unsupported_positive_policy_mass_not_identified'}


def _test(q, omega, level, bounds=None):
    if not np.isfinite(q).all() or not np.isfinite(omega).all():
        raise ValueError('Candidate residual or covariance exceeds numerical range; rescale units')
    eig,vec=linalg.eigh(omega)
    scale=float(np.max(np.abs(eig),initial=0.))
    tol=128*np.finfo(float).eps*max(len(q),1)*scale
    if np.min(eig,initial=0.) < -tol:raise ValueError('Candidate covariance is not numerically PSD; inspect the supplied covariance and scale')
    positive=eig>tol;rank=int(np.sum(positive));alpha=np.zeros_like(q)
    if bounds is not None and len(q) == 1:
        direct = np.clip(q, bounds[:, 0], bounds[:, 1])
        residual = q - direct
        row = _test(residual, omega, level)
        if rank == 0:
            compatible = bool(residual[0] == 0)
            row.update(accepted=compatible, support_compatible=compatible,
                       statistic=0. if compatible else None, p_value=float(compatible),
                       p_value_status='deterministic_scalar_support', support_distance=abs(float(residual[0])))
        row.update(minimizing_direct_effect=direct, optimization_gap_bound=0.,
                   quadratic_lower_bound=row['statistic'], optimization_decision_resolved=True,
                   decision_basis='exact_scalar_distance_to_box',
                   p_value_scope='conservative_upper_bound_for_composite_null')
        return row
    if bounds is not None:
        if rank!=len(q):raise ValueError('Box pleiotropy sensitivity currently requires positive definite candidate covariance; singular support cannot be ignored')
        root=(vec/np.sqrt(eig))@vec.T
        fixed=bounds[:,0]==bounds[:,1];alpha[fixed]=bounds[fixed,0]
        free=~fixed
        if np.any(free):
            fit=optimize.lsq_linear(root[:,free],root@(q-alpha),bounds=(bounds[free,0],bounds[free,1]),
                                   tol=1e-12,max_iter=1000,lsq_solver='exact')
            if not fit.success:raise ValueError('Direct-effect sensitivity optimization did not converge')
            alpha[free]=fit.x
        delta=q-alpha
    else:delta=q
    outside=vec[:,~positive].T@delta
    support_tol=128*np.finfo(float).eps*max(len(q),1)*max(float(np.max(np.abs(delta),initial=0.)),np.sqrt(scale),np.finfo(float).tiny)
    support_ok=bool(linalg.norm(outside)<=support_tol)
    if not support_ok:
        return {'accepted':False,'rank':rank,'support_compatible':False,'statistic':None,'p_value':0.,
                'p_value_status':'deterministic_violation_of_declared_covariance_support','support_distance':float(linalg.norm(outside))}
    standardized=(vec[:,positive].T@delta)/np.sqrt(eig[positive]) if rank else np.asarray([])
    stat=float(standardized@standardized)
    if stat==0 and np.any(standardized!=0):
        raise ValueError('Nonzero statistic underflows binary64; rescale associations and covariance together')
    if not np.isfinite(stat):raise ValueError('Test statistic exceeds floating-point range; rescale associations and covariance together')
    critical=float(stats.chi2.ppf(level,rank)) if rank else 0.
    test_stat=stat;gap=0.
    if bounds is not None:
        # Convex box first-order certificate: f(a*) >= f(a)+min g^T(z-a).
        # A merely converged upper objective must not cause a false rejection.
        gradient=-2*(vec@((vec.T@delta)/eig))
        extreme=np.where(gradient>=0,bounds[:,0],bounds[:,1])
        gap=max(0.,float(gradient@(alpha-extreme)))
        test_stat=max(0.,stat-gap)
    p=float(stats.chi2.sf(test_stat,rank)) if rank else 1.
    result={'accepted':test_stat<=critical,'rank':rank,'support_compatible':True,'statistic':stat,'critical_value':critical,
            'p_value':p if p>0 else None,'p_value_status':'representable' if p>0 else 'underflow_use_statistic_and_critical_value',
            'support_distance':float(linalg.norm(outside))}
    if bounds is not None:
        result.update(minimizing_direct_effect=alpha,optimization_gap_bound=gap,quadratic_lower_bound=test_stat,
            decision_basis='conservative_box_lower_bound',p_value_scope='conservative_upper_bound_for_composite_null',
            optimization_decision_resolved=bool(stat<=critical or test_stat>critical))
    return result


def _fieller(x, y, sigma, level, bounds=None):
    """Invert the scalar Gaussian residual test over every real effect."""
    def exact(value):
        return Fraction.from_float(float(value))

    def decimal(value):
        return Decimal(value.numerator) / Decimal(value.denominator)

    criterion = exact(stats.chi2.ppf(level, 1))
    g, outcome = exact(x), exact(y)
    vx, cov, vy = exact(sigma[0, 0]), exact(sigma[0, 1]), exact(sigma[1, 1])
    infinity = Decimal('Infinity')
    whole = [(-infinity, infinity)]

    def intervals_at(direct):
        # Coefficient and discriminant signs are exact for the supplied binary inputs.
        residual = outcome - direct
        a = g*g - criterion*vx
        b = 2*(criterion*cov - g*residual)
        c = residual*residual - criterion*vy
        if a == 0:
            if b == 0:
                return whole if c <= 0 else []
            root = decimal(-c/b)
            return [(-infinity, root)] if b > 0 else [(root, infinity)]
        disc = b*b - 4*a*c
        if disc < 0:
            return whole if a < 0 else []
        if disc == 0:
            root = decimal(-b/(2*a))
            return whole if a < 0 else [(root, root)]
        sqrt_disc = decimal(disc).sqrt()
        q = -(decimal(b) + (sqrt_disc if b >= 0 else -sqrt_disc))/2
        lo, hi = sorted((q/decimal(a), decimal(c)/q))
        return [(lo, hi)] if a > 0 else [(-infinity, lo), (hi, infinity)]

    def endpoint(value):
        if value.is_infinite():
            return None
        numeric = float(value)
        if not np.isfinite(numeric) or (numeric == 0 and value != 0):
            raise ValueError('Finite confidence-set endpoint exceeds binary64 range; change association units')
        return numeric

    with localcontext() as ctx:
        ctx.prec = 80
        lower, upper = (Fraction(0), Fraction(0)) if bounds is None else tuple(map(exact, bounds))
        pieces = intervals_at(lower)
        if upper != lower:
            pieces = pieces + intervals_at(upper)
            # For residuals inside the box the distance is zero, including zero variance.
            if g != 0:
                pieces.append(tuple(sorted((decimal((outcome-upper)/g), decimal((outcome-lower)/g)))))
            elif lower <= outcome <= upper:
                pieces = whole
        merged = []
        for lo, hi in sorted(pieces):
            if merged and lo <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(hi, merged[-1][1]))
            else:
                merged.append((lo, hi))
        intervals = [dict(lower=endpoint(lo), upper=endpoint(hi),
                          lower_inclusive=lo.is_finite(), upper_inclusive=hi.is_finite())
                     for lo, hi in merged]
    return {'kind': 'complete_scalar_fieller_set' if bounds is None else 'complete_scalar_bounded_direct_effect_set',
            'intervals': intervals, 'complete_continuous_set': True,
            'scope': ('Inversion under joint Gaussian errors. Known covariance gives nominal coverage for a fixed direct effect '
                      'and at least nominal coverage for a prespecified range containing the true direct effect. '
                      'Estimated covariance gives a plug-in sensitivity analysis.'),
            'endpoint_arithmetic': 'exact_rational_classification_80_digit_roots_binary64_export'}


def _projection_dfs(payload, cfg):
    names = ('first_stage_df', 'outcome_df')
    if not any(key in payload for key in names):
        return None
    if not all(key in payload for key in names):
        raise ValueError('Specify both first_stage_df and outcome_df for the marginal t projection')
    ids = payload.get('instrument_ids')
    if cfg['kind'] != 'weak_iv' or not isinstance(ids,list) or len(ids)!=1:
        raise ValueError('Marginal t projection requires a single instrument and a single exposure')
    if cfg['covariance_status'] != 'estimated':
        raise ValueError('Residual degrees of freedom require estimated marginal sampling variances')
    if 'exposure_scale_panel' in payload:
        raise ValueError('Supply a separate request with scale-specific residual degrees of freedom for each exposure scale')
    dfs = tuple(float(array(payload[key], key, 0)) for key in names)
    if min(dfs) <= 0:
        raise ValueError('Marginal residual degrees of freedom must be positive')
    return dfs


def _marginal_t_projection(x, y, sigma, grid, bounds, dfs, level, unit):
    from fractions import Fraction

    def exact(value):
        return Fraction.from_float(float(value))

    def numeric(value):
        if value is None:
            return None
        try:
            out = float(value)
        except OverflowError:
            raise ValueError('Finite interval endpoint exceeds binary64 range; rescale the association units') from None
        if out == 0 and value != 0:
            raise ValueError('Finite interval endpoint underflows binary64; rescale the association units')
        return out

    tail = (1.0-level)/4.0
    crit = [float(stats.t.isf(tail, df)) for df in dfs]
    for c, df in zip(crit, dfs):
        if not np.isfinite(c) or not np.isclose(stats.t.sf(c, df), tail, rtol=1e-7, atol=0):
            raise ValueError('Marginal t quantile is numerically unresolved for these degrees of freedom')
    margins = []
    for estimate, variance, c in zip([x, y], np.diag(sigma), crit):
        if variance == 0:
            width = Fraction(0)
        else:
            width = exact(c) * exact(np.sqrt(variance))
        margins.append((exact(estimate)-width, exact(estimate)+width))
    (dlo, dhi), (ylo, yhi) = margins
    alo, ahi = (Fraction(0), Fraction(0)) if bounds is None else map(exact, bounds)
    nlo, nhi = ylo-ahi, yhi-alo
    if dlo > 0 or dhi < 0:
        endpoints = [n/d for n in (nlo,nhi) for d in (dlo,dhi)]
        segments = [(min(endpoints),max(endpoints))]
    elif nlo <= 0 <= nhi:
        # At zero first stage and zero adjusted outcome every finite effect satisfies the null.
        segments = [(None,None)]
    else:
        segments = []
        if dlo < 0:
            segments.append((None,nlo/dlo) if nlo > 0 else (nhi/dlo,None))
        if dhi > 0:
            segments.append((nlo/dhi,None) if nlo > 0 else (None,nhi/dhi))
        segments.sort(key=lambda pair: pair[0] is not None)
    intervals = [dict(lower=numeric(lo),upper=numeric(hi),lower_inclusive=lo is not None,
                      upper_inclusive=hi is not None) for lo,hi in segments]
    topology = ('empty' if not segments else 'two_rays' if len(segments)==2 else
                'all_real' if segments[0]==(None,None) else 'one_ray' if None in segments[0] else 'bounded')
    result_set = dict(kind='marginal_t_rectangle_projection',intervals=intervals,
                      topology=topology,complete_continuous_set=True,
                      first_stage_df=dfs[0],outcome_df=dfs[1],critical_values=crit,
                      confidence_level=level,tail_probability_per_side=tail,
                      first_stage_interval=list(map(numeric,(dlo,dhi))),
                      outcome_interval=list(map(numeric,(ylo,yhi))),
                      adjusted_outcome_interval=list(map(numeric,(nlo,nhi))),
                      scope='Bonferroni projection has at least nominal coverage if both marginal Student t pivots are valid. Estimated kinship, variance components or effective degrees of freedom give an approximate sensitivity analysis. Cross-correlation need not vanish.')
    if unit is not None:
        result_set['effect_unit'] = unit
    if bounds is not None:
        result_set['direct_effect_range'] = list(map(float, bounds))
    rows = []
    for index, theta in enumerate(grid):
        t = exact(theta[0])
        vmin, vmax = sorted((t*dlo, t*dhi))
        rows.append(dict(candidate_index=index,effects=theta,accepted=bool(vmin<=nhi and nlo<=vmax),
                         p_value=None,statistic=None,decision_basis='projected_simultaneous_marginal_intervals'))
    return dict(rows=rows,confidence_set=result_set,
                summary=dict(instruments=1,exposures=1,candidates_evaluated=len(rows),
                             candidates_accepted=sum(r['accepted'] for r in rows),column_scaled_association_rank=int(x!=0)),
                inference_status='conditional_on_valid_marginal_t_pivots',
                covariance_order='exposure and outcome; the rectangle uses their marginal variances',
                pleiotropy_status='prespecified_bounded_direct_effect_sensitivity' if bounds is not None else 'zero_direct_effect_assumption_not_tested',
                causal_identification='conditional_on_valid_instruments_and_declared_summary_error_model_not_verified',
                interpretation=result_set['scope'])


def _iv(payload,cfg):
    x,y,sigma,grid,bounds=_iv_input(payload,cfg);j,k=x.shape;rows=[]
    dfs = _projection_dfs(payload,cfg)
    if dfs is not None:
        return _marginal_t_projection(x[0,0],y[0],sigma,grid,None if bounds is None else bounds[0],dfs,cfg['confidence_level'],payload.get('unit'))
    identity=np.eye(j)
    for idx,theta in enumerate(grid):
        bmat=np.column_stack([-np.kron(theta.reshape(1,-1),identity),identity])
        omega=bmat@sigma@bmat.T;omega=omega*.5+omega.T*.5
        answer=_test(y-x@theta,omega,cfg['confidence_level'],bounds)
        rows.append({'candidate_index':idx,'effects':theta,**answer})
    norms=column_norms(x);scaled=x/np.where(norms>0,norms,1.)
    singular=linalg.svdvals(scaled);tol=max(x.shape)*np.finfo(float).eps*(singular[0] if len(singular) else 0.)
    rank=int(np.sum(singular>tol))
    out={'rows':rows,'summary':{'instruments':j,'exposures':k,'candidates_evaluated':len(rows),
         'candidates_accepted':sum(r['accepted'] for r in rows),'column_scaled_association_rank':rank},
         'covariance_order':'column-major exposure blocks followed by the outcome block; each block uses instrument_ids order',
         'inference_status':'known_gaussian_conditional_exact' if cfg['covariance_status']=='known' else 'estimated_covariance_plugin_not_finite_sample_exact',
         'confidence_set':{'kind':'evaluated_candidates_only','complete_continuous_set':False,
                           'warning':'A searched grid boundary is not a confidence limit. No accepted candidate does not establish an empty continuous set.'},
         'causal_identification':'conditional_on_valid_instruments_and_declared_summary_error_model_not_verified',
         'pleiotropy_status':'prespecified_bounded_direct_effect_sensitivity' if bounds is not None else 'zero_direct_effect_assumption_not_tested',
         'interpretation':'Joint weak-instrument test inversion preserves LD/overlap covariance. Numerical rank of observed associations does not certify population instrument strength or validity.'}
    if j==k==1:
        out['confidence_set']=_fieller(x[0,0],y[0],sigma,cfg['confidence_level'],None if bounds is None else bounds[0])
        if isinstance(payload.get('unit'),str):
            out['confidence_set']['effect_unit']=payload['unit']
        if bounds is not None:
            out['confidence_set']['direct_effect_range']=bounds[0].tolist()
    if bounds is not None:
        out['inference_status']='conservative_composite_null_known_gaussian' if cfg['covariance_status']=='known' else 'bounded_sensitivity_with_estimated_covariance_plugin'
    return out


def _direction(payload,cfg):
    rx,ry,grid=_direction_input(payload);rows=[]
    for i,(kx,ky) in enumerate(grid):
        cx=rx/kx;cy=ry/ky;valid=cx<=1 and cy<=1
        rows.append({'scenario':i,'exposure_reliability':float(kx),'outcome_reliability':float(ky),
            'compatible_with_classical_error_model':bool(valid),'corrected_exposure_r2':float(cx),
            'corrected_outcome_r2':float(cy),'difference':float(cx-cy) if valid else None,
            'orientation':'X_more_explained' if valid and cx>cy else 'Y_more_explained' if valid and cy>cx else 'tie' if valid else 'incompatible_reliability'})
    signs={r['orientation'] for r in rows if r['compatible_with_classical_error_model']}
    return {'rows':rows,'summary':{'scenarios':len(rows),'compatible_scenarios':sum(r['compatible_with_classical_error_model'] for r in rows),
            'direction_changes_over_supplied_scenarios':len(signs)>1},'causal_identification':'not_established_by_orientation',
            'interpretation':'Reliability scenarios are supplied sensitivity parameters. Classical measurement error and comparable correlation definitions are required; neither orientation proves causal direction.'}


def _policy(payload,cfg):
    fc,pl,pm,mu,support=_policy_input(payload)
    if cfg['policy_type']=='marginal':
        products=pm*pl[:,:,:,None]
        if np.any((pm>0)&(pl[:,:,:,None]>0)&(products==0)):
            raise ValueError('Nonzero policy probability product underflows; use a suitably scaled/log-probability model')
        marginal=np.sum(products,axis=2)
        kernels=np.broadcast_to(marginal[:,:,None,:],pm.shape)
    else:kernels=pm
    values={};rows=[];bad=[]
    for a,star in ((0,0),(1,0),(1,1)):
        weights=fc[:,None,None]*pl[:,a,:,None]*kernels[:,star,:,:]
        positive=(fc[:,None,None]>0)&(pl[:,a,:,None]>0)&(kernels[:,star,:,:]>0)
        if np.any(positive&(weights==0)):raise ValueError('Nonzero intervention mass underflows; unsupported cells cannot be treated as zero mass')
        absent=(weights>0)&~support[:,a,:,:]
        if np.any(absent):bad.extend({'exposure':a,'policy_source':star,'stratum':int(c),'intermediate':int(l),'mediator':int(m)} for c,l,m in np.argwhere(absent))
        value=float(np.sum(weights*mu[:,a,:,:])) if not np.any(absent) else None
        values[(a,star)]=value;rows.append({'exposure':a,'policy_source':star,'policy_mean':value,
            'unsupported_mass':float(np.sum(weights[absent]))})
    if bad:
        return {'status':'not_identified','rows':rows,'summary':{'reason':'positive_policy_mass_outside_identified_outcome_support','unsupported_cells':len(bad)},
                'unsupported_cells':bad,'interpretation':'An unsupported mean is not imputed to zero. Supply justified outcome support or revise the intervention target.'}
    direct=values[(1,0)]-values[(0,0)];indirect=values[(1,1)]-values[(1,0)]
    natural_means=[]
    for a in (0,1):
        w=fc[:,None,None]*pl[:,a,:,None]*pm[:,a,:,:]
        positive=(fc[:,None,None]>0)&(pl[:,a,:,None]>0)&(pm[:,a,:,:]>0)
        if np.any(positive&(w==0)):raise ValueError('Nonzero natural-distribution mass underflows')
        natural_means.append(float(np.sum(w*mu[:,a,:,:])) if not np.any((w>0)&~support[:,a,:,:]) else None)
    natural_contrast=natural_means[1]-natural_means[0] if all(v is not None for v in natural_means) else None
    return {'rows':rows,'summary':{'policy_direct_contrast':direct,'policy_indirect_contrast':indirect,
         'policy_total_contrast':values[(1,1)]-values[(0,0)],'natural_distribution_g_formula_contrast':natural_contrast,
         'telescoping_discrepancy':float(direct+indirect-(values[(1,1)]-values[(0,0)]))},
         'array_order':'stratum C, exposure A (0=reference;1=target), intermediate L, mediator M',
         'policy_definition':'K_a*(m|c)=sum_l p(m|a*,l,c)p(l|a*,c)' if cfg['policy_type']=='marginal' else 'K_a*(m|l,c)=p(m|a*,l,c)',
         'uncertainty_status':'plugin_no_intervals_without_joint_nuisance_uncertainty',
         'causal_identification':'conditional_on_consistency_positivity_and_required_sequential_exchangeability_not_verified',
         'interpretation':'Policy contrasts telescope within their specified intervention. Marginal randomized-mediator policy total need not equal the natural total effect; an arithmetic identity does not verify exchangeability.'}


def analyze(payload,config=None,outdir=None):
    validate_input(payload,config);cfg=_config(config)
    handler=_iv if cfg['kind'] in ('weak_iv','multivariable_iv') else _direction if cfg['kind']=='direction_sensitivity' else _policy
    result={'schema':SCHEMA,'method_id':METHOD_ID,'status':'complete','config':cfg,
        'scope':{'population':'natural_population_individual_associations','pooled_DNA_or_BSA_default':False,'identification_assumptions_verified':False},
        'references':REFERENCES,'formulas':FORMULAS,'provenance':copy.deepcopy(payload.get('provenance',{})),**handler(payload,cfg)}
    if 'exposure_scale_panel' in payload: result['scale_sensitivity'] = _scale_panel(payload,cfg,calculate=True)
    return export_result(result,payload,cfg,outdir)


def example():
    return {'method_id':METHOD_ID,'synthetic':True,'payload':{'instrument_ids':['demo_IV_1','demo_IV_2'],
        'exposure_associations':[.2,.3],'outcome_associations':[.1,.15],
        'joint_covariance':np.diag([.0025,.0025,.0025,.0025]).tolist(),'candidate_effects':[-1.,0.,.5,1.,2.],
        'unit':'synthetic_units'},'config':{'kind':'weak_iv','covariance_status':'known'}}


def describe():
    return {'method_id':METHOD_ID,'schema':SCHEMA,'kinds':['weak_iv','multivariable_iv','direction_sensitivity','mediation_policy'],
        'config_keys':sorted(CONFIG_KEYS),'payload_keys':sorted(PAYLOAD_KEYS),'limits':LIMITS,
        'default_scope':'Natural-population genomic associations. Individual and pooled-DNA inputs are not interchangeable.',
        'formulas':FORMULAS,'references':REFERENCES,'example':example()}


def _native_entry():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',required=True);parser.add_argument('--outdir',required=True)
    args=parser.parse_args();request=scientific_json_loads(Path(args.input).read_text(encoding='utf8'));request=request.get('request',request)
    result=analyze(request['payload'],request.get('config'),args.outdir)
    print(json.dumps({'status':result['status'],'summary':result['summary']},ensure_ascii=False,allow_nan=False))
