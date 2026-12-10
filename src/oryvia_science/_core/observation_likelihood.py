"""Marginal observed-data Gaussian likelihood and independent censoring.

Covariance is supplied, not estimated here. Missingness is never zero-imputed.
The observed precision is a Schur complement, not a sliced full precision.
"""
from __future__ import annotations
import copy
import hashlib
import json
import math
from decimal import Decimal, localcontext
from pathlib import Path
import numpy as np
from scipy import linalg, special
from posterior_numeric import normal_standardized_difference
from numeric_json import finite_scalar

METHOD_ID = 'observation_likelihood'
SCHEMA = 'oryvia.observation_likelihood.v1'
PAYLOAD_KEYS = {'values', 'mean', 'covariance', 'precision', 'rows', 'unit', 'provenance'}
CONFIG_KEYS = {'kind', 'independence_confirmed', 'missingness_rationale', 'observation_mechanism_rationale'}
LIMITS = {'max_dimension': 512, 'max_rows': 20000}
REFERENCES = [
    {'title': 'The Matrix Cookbook, Gaussian distributions and block matrices', 'url': 'https://www.math.uwaterloo.ca/~hwolkowi/matrixcookbook.pdf', 'supports': 'Gaussian marginal covariance and block precision Schur complement.'},
    {'title': 'SciPy log_ndtr', 'url': 'https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.log_ndtr.html', 'supports': 'Stable log Gaussian cumulative probabilities, avoiding subtraction from one.'},
    {'title': 'Rubin (1976). Inference and missing data', 'url': 'https://doi.org/10.1093/biomet/63.3.581', 'supports': 'Ignorability needs a specified missingness mechanism and distinct parameters; MCAR/MAR is not inferred from the supplied matrix.'}]
FORMULAS = [
    {'id':'observation.marginal', 'latex':r'\ell_O=-\tfrac12\{|O|\log(2\pi)+\log|\Sigma_{OO}|+(y_O-\mu_O)^T\Sigma_{OO}^{-1}(y_O-\mu_O)\}',
     'meaning':'Likelihood on observed coordinates only, conditional on supplied mean and covariance.',
     'symbols':{'O':'indices with observed finite values','mu':'mean vector in declared units','Sigma':'positive definite observation covariance'},
     'units':'Log density depends on the measurement units.', 'assumptions':['Known/supplied Gaussian covariance; no missingness-mechanism likelihood is fitted.'], 'reference_urls':[REFERENCES[0]['url'],REFERENCES[2]['url']]},
    {'id':'observation.schur','latex':r'Q_O=\Sigma_{OO}^{-1}=\Lambda_{OO}-\Lambda_{OM}\Lambda_{MM}^{-1}\Lambda_{MO}',
     'meaning':'Marginalization of missing coordinates differs from conditioning on them.', 'symbols':{'Lambda':'full precision inverse of Sigma','M':'missing coordinate set','Q_O':'observed marginal precision'},
     'units':'Inverse squared observation units.', 'assumptions':['Positive definite supplied precision; no ridge or missing-correlation replacement.'], 'reference_urls':[REFERENCES[0]['url']]},
    {'id':'observation.interval','latex':r'\ell_{[a,b]}=\log[\Phi((b-\mu)/s)-\Phi((a-\mu)/s)],\quad\ell_{trunc}=\log f(y)-\ell_{[a,b]},\ a\le y\le b',
     'meaning':'Censored intervals contribute a probability; an observed truncated value requires the selection normalizer and support.', 'symbols':{'a,b':'declared ascertainment/censoring bounds','s':'strictly positive observation standard deviation','y':'observed value, supplied only for observed/truncated rows'},
     'units':'Censoring probability dimensionless; exact/truncated density in inverse measurement units.', 'assumptions':['Rows independent, explicitly confirmed; intervals fixed or noninformative conditional on supplied mean and SD.'], 'reference_urls':[REFERENCES[1]['url']]}]
_NODES,_WEIGHTS=np.polynomial.legendre.leggauss(16)


def _number(x, name):
    return finite_scalar(x, name)


def _matrix(x, n, name):
    if not isinstance(x,list) or len(x)!=n or any(not isinstance(r,list) or len(r)!=n for r in x): raise ValueError(name+' must have matching square dimensions')
    a=np.array([[_number(v,name) for v in r] for r in x])
    # Strict symmetry is a data contract; do not average contradictory inputs.
    if not np.array_equal(a,a.T): raise ValueError(name+' must be symmetric; repair must be explicit upstream')
    try:linalg.cholesky(a,lower=True)
    except linalg.LinAlgError as exc:raise ValueError(name+' must be positive definite; no automatic ridge is applied') from exc
    return a


def validate_input(payload, config=None):
    if not isinstance(payload,dict) or set(payload)-PAYLOAD_KEYS:raise ValueError('Unknown observation input fields')
    if config is not None and not isinstance(config,dict):raise ValueError('Settings must be an object')
    cfg=dict(config or {})
    if set(cfg)-CONFIG_KEYS:raise ValueError('Unknown observation settings')
    kind=cfg.get('kind','gaussian_observed')
    if kind not in ('gaussian_observed','independent_observations'):raise ValueError('Unknown observation kind')
    if not isinstance(payload.get('unit'),str) or not payload['unit'].strip():raise ValueError('Declare the observation unit')
    if kind=='gaussian_observed':
        if 'rows' in payload:raise ValueError('Rows are reserved for the independent observation model')
        y=payload.get('values');mu=payload.get('mean')
        if not isinstance(y,list) or not 1<=len(y)<=LIMITS['max_dimension'] or not isinstance(mu,list) or len(mu)!=len(y):raise ValueError('Supply matching nonempty values/mean vectors up to 512 coordinates')
        for v in y:
            if v is not None:_number(v,'value')
        for v in mu:_number(v,'mean')
        if ('covariance' in payload)==('precision' in payload):raise ValueError('Supply exactly one covariance or precision')
        key='covariance' if 'covariance' in payload else 'precision';_matrix(payload[key],len(y),key)
        if any(v is None for v in y) and (not isinstance(cfg.get('missingness_rationale'),str) or not cfg['missingness_rationale'].strip()):raise ValueError('Record why the missingness mechanism can be ignored or state that this is only a conditional sensitivity calculation')
    else:
        if any(k in payload for k in ('values','mean','covariance','precision')):raise ValueError('Independent observation rows cannot be combined with correlated matrix inputs')
        if cfg.get('independence_confirmed') is not True:raise ValueError('Independent rows must be explicitly confirmed')
        rows=payload.get('rows')
        if not isinstance(rows,list) or not 1<=len(rows)<=LIMITS['max_rows']:raise ValueError('Supply 1–20,000 observation rows')
        if any(isinstance(r,dict) and r.get('state')!='observed' for r in rows) and not (isinstance(cfg.get('observation_mechanism_rationale'),str) and cfg['observation_mechanism_rationale'].strip()):raise ValueError('Declare the missingness/censoring/truncation mechanism and why the conditional likelihood is appropriate')
        for r in rows:
            if not isinstance(r,dict) or set(r)-{'state','value','lower','upper','mean','sd'}:raise ValueError('Unknown observation row field')
            state=r.get('state')
            if state not in ('observed','missing','censored','truncated'):raise ValueError('Declare observed, missing, censored or truncated')
            if state=='missing':
                if set(r)-{'state','value'} or r.get('value') is not None:raise ValueError('Missing rows cannot carry values, censoring bounds or ignored model fields')
                continue
            _number(r.get('mean'),'mean');sd=_number(r.get('sd'),'sd')
            if sd<=0:raise ValueError('SD must be strictly positive')
            if state in ('observed','truncated'):_number(r.get('value'),'value')
            if state in ('censored','truncated'):
                if state=='censored' and r.get('value') is not None:raise ValueError('Censoring interval is not an exact observation')
                a=-math.inf if r.get('lower') is None else _number(r['lower'],'lower')
                b=math.inf if r.get('upper') is None else _number(r['upper'],'upper')
                if a>=b:raise ValueError('Continuous interval requires lower < upper')
            elif 'lower' in r or 'upper' in r:raise ValueError('Bounds require an explicitly censored or truncated state')
    return cfg,kind


def _log_interval(a,b,original):
    # Switch to the upper tail for positive intervals. expm1 prevents loss for
    # close log-CDF values; an unrepresentable interval is explicit, not clipped.
    if a>=0:a,b=-b,-a
    lb=float(special.log_ndtr(b));la=float(special.log_ndtr(a))
    if la==-math.inf:return lb
    if not la<lb:
        # For a very narrow interval the two CDF logs can round to the same
        # value. Integrate its positive density on the original finite bounds,
        # retaining log(width/sd) even when width/sd underflows. This fallback
        # is restricted to numerically unresolved CDF differences.
        lower,upper,mu,sd=original;width=upper-lower
        if not (math.isfinite(width) and width>0):raise ValueError('Interval probability is not numerically resolved')
        values=lower+width*((_NODES+1)/2)
        z=normal_standardized_difference(values,mu,sd)
        edge=normal_standardized_difference(np.array([lower,upper]),mu,sd)
        magnitude=float(np.max(np.abs(edge)))
        log_width=math.log(width)-math.log(sd)
        # Mean-value bound on the Gaussian log-density oscillation. Restrict
        # quadrature to intervals effectively constant at the attainable log
        # precision; this is not an uncontrolled far-tail approximation.
        log_oscillation=math.log(magnitude)+log_width if magnitude else -math.inf
        log_tolerance=math.log(64*np.finfo(float).eps)+math.log(max(1.,.5*magnitude*magnitude))
        if not math.isfinite(magnitude) or log_oscillation>log_tolerance:
            raise ValueError('Unresolved interval exceeds the bounded log-density variation for quadrature')
        with np.errstate(over='ignore',invalid='ignore'):
            log_density=-.5*z*z-.5*math.log(2*math.pi)
        integral=math.log(width)-math.log(sd)-math.log(2)+float(special.logsumexp(np.log(_WEIGHTS)+log_density))
        if not math.isfinite(integral):raise ValueError('Interval log probability exceeds binary64 range')
        return integral
    return lb+math.log(-math.expm1(la-lb))


def _half_square_difference(value, reference, mean, sd):
    # Factor before subtracting squares; bounded Decimal arithmetic here only
    # prevents cancellation/overflow of the admitted binary64 operands.
    with localcontext() as ctx:
        ctx.prec=80
        v,r,m,s=map(Decimal.from_float,map(float,(value,reference,mean,sd)))
        return float((v-r)*(v+r-2*m)/(2*s*s))


def _truncated_logpdf(value, lower, upper, mean, sd, normalizer):
    a=float(normal_standardized_difference(lower,mean,sd))
    b=float(normal_standardized_difference(upper,mean,sd))
    z=float(normal_standardized_difference(value,mean,sd))
    if b < -5:
        return _truncated_logpdf(-value,-upper,-lower,-mean,sd,normalizer)
    if a > 5:
        erfcx_a=float(special.erfcx(a/math.sqrt(2)))
        if not erfcx_a>0:raise ValueError('Truncation tail is outside the scaled Gaussian range')
        mills=.5*math.log(2/math.pi)-math.log(erfcx_a)
        ratio_log=-math.inf if upper==math.inf else (-_half_square_difference(upper,lower,mean,sd)+math.log(float(special.erfcx(b/math.sqrt(2))))-math.log(erfcx_a))
        if not ratio_log<0:raise ValueError('Finite truncation interval cannot be resolved in the scaled tail')
        correction=0. if ratio_log==-math.inf else math.log(-math.expm1(ratio_log))
        return mills-_half_square_difference(value,lower,mean,sd)-math.log(sd)-correction
    return -.5*z*z-math.log(sd)-.5*math.log(2*math.pi)-normalizer


def analyze(payload, config=None, outdir=None):
    cfg,kind=validate_input(payload,config);details={}
    original_payload=payload
    payload=copy.deepcopy(payload)
    if kind=='gaussian_observed':
        payload['values']=[None if v is None else _number(v,'value') for v in payload['values']]
        payload['mean']=[_number(v,'mean') for v in payload['mean']]
    else:
        for row in payload['rows']:
            for key in ('value','lower','upper','mean','sd'):
                if row.get(key) is not None:row[key]=_number(row[key],key)
    if kind=='gaussian_observed':
        raw=payload['values'];o=np.array([i for i,v in enumerate(raw) if v is not None],dtype=int);m=np.array([i for i,v in enumerate(raw) if v is None],dtype=int)
        key='covariance' if 'covariance' in payload else 'precision';a=_matrix(payload[key],len(raw),key)
        if len(o):
            if key=='precision':
                q=a[np.ix_(o,o)]
                if len(m):q=q-a[np.ix_(o,m)]@linalg.cho_solve(linalg.cho_factor(a[np.ix_(m,m)],lower=True),a[np.ix_(m,o)])
                c=linalg.cho_solve(linalg.cho_factor(q,lower=True),np.eye(len(o)))
                asymmetry=float(np.max(np.abs(c-c.T)))
                c=c*.5+c.T*.5
            else:c=a[np.ix_(o,o)]
            chol=linalg.cholesky(c,lower=True);y=np.array([raw[i] for i in o]);mu=np.asarray(payload['mean'])[o]
            with np.errstate(over='ignore'):r=y-mu
            if np.isfinite(r).all():w=linalg.solve_triangular(chol,r,lower=True)
            else:
                scale=max(float(np.max(np.abs(y))),float(np.max(np.abs(mu))))
                w=linalg.solve_triangular(chol,y/scale-mu/scale,lower=True)*scale
            norm=float(linalg.norm(w));half_quadratic=(norm*.5)*norm
            logdet=float(2*np.log(np.diag(chol)).sum());ll=-.5*(len(o)*math.log(2*math.pi)+logdet)-half_quadratic
            details={'observed_covariance':c.tolist(),'quadratic':2*half_quadratic,'half_quadratic':half_quadratic,'log_determinant':logdet}
            if key=='precision':details['reconstructed_covariance_symmetrization_max']=asymmetry
        else:ll=0.
        details.update(observed_indices=o.tolist(),missing_indices=m.tolist(),matrix_source=key)
        n=len(o);rows=[];counts={'exact_observed_n':n,'censored_n':0,'truncated_n':0,'missing_n':len(m),'uninformative_n':0}
    else:
        rows=[];terms=[];n=0;counts={'exact_observed_n':0,'censored_n':0,'truncated_n':0,'missing_n':0,'uninformative_n':0}
        for i,r in enumerate(payload['rows']):
            state=r['state']
            if state=='missing':counts['missing_n']+=1;rows.append({'index':i,'state':state,'log_contribution':None});continue
            counts[{'observed':'exact_observed_n','censored':'censored_n','truncated':'truncated_n'}[state]]+=1
            mu=r['mean'];sd=r['sd'];normalizer=None;outside=False
            if state in ('censored','truncated'):
                a=-math.inf if r.get('lower') is None else r['lower'];b=math.inf if r.get('upper') is None else r['upper']
                normalizer=_log_interval(float(normal_standardized_difference(a,mu,sd)),float(normal_standardized_difference(b,mu,sd)),(a,b,mu,sd))
            if state=='censored':term=normalizer
            else:
                z=float(normal_standardized_difference(r['value'],mu,sd));term=-.5*z*z-math.log(sd)-.5*math.log(2*math.pi)
                if state=='truncated':
                    outside=not a<=r['value']<=b
                    term=-math.inf if outside else _truncated_logpdf(r['value'],a,b,mu,sd,normalizer)
            uninformative=state=='censored' and a==-math.inf and b==math.inf
            counts['uninformative_n']+=int(uninformative)
            terms.append(term);n+=int(not uninformative);rows.append({'index':i,'state':state,'log_contribution':term,'log_interval_probability':normalizer if normalizer is None or math.isfinite(normalizer) else None,'log_interval_state':'not_applicable' if normalizer is None else ('finite' if math.isfinite(normalizer) else 'below_binary64_log_range'),'outside_support':outside,'uninformative':uninformative})
        ll=math.fsum(terms)
    if math.isnan(ll) or ll==math.inf:raise ValueError('Likelihood is numerically unresolved')
    if ll==-math.inf and not any(r.get('outside_support') for r in rows):raise ValueError('Log likelihood exceeds binary64 range; do not interpret this as exact zero probability')
    result={'schema':SCHEMA,'method_id':METHOD_ID,'status':'complete' if n else 'not_estimable','summary':{'observed_n':n,'log_likelihood':ll,'likelihood_state':'outside_support' if ll==-math.inf else ('finite' if n else 'no_observations')},'rows':rows,'tables':{'observations':rows},'details':details,'config':cfg,'formulas':FORMULAS,'references':REFERENCES,'scope':'Conditional likelihood diagnostic; not imputation, causal identification, a fitted phenotype model or a score comparable across different units/observations.','provenance':{'input_sha256':hashlib.sha256(json.dumps(original_payload,sort_keys=True,allow_nan=False).encode()).hexdigest(),'source':copy.deepcopy(payload.get('provenance',{}))}}
    from numeric_result import result_document
    result['summary'].update(counts)
    result['summary']['observed_n']=counts['exact_observed_n']+counts['truncated_n']
    result['summary']['informative_contribution_n']=n
    result['observation_unit'] = payload['unit']
    if kind == 'gaussian_observed':
        # A correlated vector contributes one joint density, even when some
        # coordinates are missing. Per-coordinate log densities do not add to it.
        result['tables'] = {}
    result['tables']['likelihood_summary'] = [
        {'kind': kind, 'observation_unit': payload['unit'], **result['summary']}
    ]
    result=result_document(result)
    result['receipt']={'numeric_input_tokens_retained_in_replay':True,'input_modified':False}
    if outdir is not None:
        path=Path(outdir);path.mkdir(parents=True,exist_ok=True)
        if any((path/name).exists() for name in (METHOD_ID+'.json',METHOD_ID+'_replay.json')):raise ValueError('Refusing to overwrite observation exports')
        (path/(METHOD_ID+'.json')).write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8')
        (path/(METHOD_ID+'_replay.json')).write_text(json.dumps({'payload':original_payload,'config':config or {}},ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8')
    return result


def example():
    return {'values':[1.,None,2.],'mean':[0.,0.,0.],'covariance':[[1.,.5,0.],[.5,1.,.3],[0.,.3,2.]],'unit':'synthetic phenotype units','provenance':{'synthetic':True}}
