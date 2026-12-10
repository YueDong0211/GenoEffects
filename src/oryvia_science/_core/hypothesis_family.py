"""Declared cross-analysis hypothesis families and optional Cauchy combination.

The family is the supplied manifest, never a list filtered by significance.
Failures stay in the denominator. ACAT is a global-null tail approximation,
not an effect estimate, posterior probability or arbitrary-dependence theorem.
"""
from __future__ import annotations
import copy
import hashlib
import json
import math
from decimal import Decimal, localcontext
from pathlib import Path

METHOD_ID = 'hypothesis_family'
SCHEMA = 'oryvia.hypothesis_family.v1'
PAYLOAD_KEYS = {'family_id', 'family_source', 'tests', 'assumptions', 'provenance'}
CONFIG_KEYS = {'adjustment', 'alpha', 'combine_acat', 'weight_source', 'bh_dependence_source', 'acat_approximation_source'}
LIMITS = {'max_tests': 20000, 'max_input_bytes': 8*1024*1024, 'max_export_bytes': 32*1024*1024}
REFERENCES = [
 {'title': 'Holm (1979). A simple sequentially rejective multiple test procedure.', 'url': 'https://www.jstor.org/stable/4615733', 'supports': 'Step-down familywise error control for valid marginal P values under arbitrary dependence.'},
 {'title': 'Benjamini and Yekutieli (2001). The control of the false discovery rate in multiple testing under dependency.', 'url': 'https://doi.org/10.1214/aos/1013699998', 'supports': 'BH under independence or PRDS; harmonic-factor BY under arbitrary dependence.'},
 {'title': 'Liu et al. (2019). ACAT: A Fast and Powerful p Value Combination Method for Rare-Variant Analysis in Sequencing Studies.', 'url': 'https://doi.org/10.1016/j.ajhg.2019.01.002', 'supports': 'Prespecified weighted Cauchy combination of association tests.'},
 {'title': 'Liu and Xie (2020). Cauchy Combination Test: A Powerful Test With Analytic p-Value Calculation Under Arbitrary Dependency Structures.', 'url': 'https://doi.org/10.1080/01621459.2018.1554485', 'supports': 'Small-tail approximation under stated dependence/distribution regularity; not a universal exact finite-level P value.'},
]

def _formula(i, latex, meaning, symbols, assumptions, refs):
    return dict(id='family.'+i, latex=latex, meaning=meaning, symbols=symbols,
                units='All P values, weights and error probabilities are dimensionless.', assumptions=assumptions, reference_urls=refs)

FORMULAS = [
 _formula('holm', r'\widetilde p_{(i)}=\min\{1,\max_{k\le i}(m-k+1)p_{(k)}\}',
          'Holm adjusted P values for every planned hypothesis; failed tests are retained with effective P=1.',
          {'m':'full declared family size','p_(k)':'kth ordered effective raw P value','i':'rank, with output restored to original test IDs'},
          ['Each original marginal P value is valid for its declared null.','The supplied manifest includes all planned tests; correction does not repair selected or invalid upstream P values.'], [REFERENCES[0]['url']]),
 _formula('fdr', r'\widetilde p_{(i)}=\min\{1,\min_{k\ge i}m c_m p_{(k)}/k\},\quad c_m=1\ (BH),\quad c_m=\sum_{j=1}^m1/j\ (BY)',
          'BY is the default for a family spanning correlated models or traits; BH needs an explicit independence/PRDS rationale.',
          {'c_m':'prespecified dependence correction','m':'full family denominator, including failed rows'},
          ['Valid marginal P values; BY allows arbitrary dependence.','BH assumes independence or PRDS on the true nulls; positive empirical correlation alone does not establish PRDS.'], [REFERENCES[1]['url']]),
 _formula('log_adjustment', r'\ell^{Holm}_{(i)}=\min(0,\max_{k\le i}[\ell_{(k)}+\log(m-k+1)]),\quad \ell^{FDR}_{(i)}=\min(0,\min_{k\ge i}[\ell_{(k)}+\log(m c_m/k)])',
          'Logarithmic form of the same ordered family adjustment, retaining underflowed positive probabilities.',
          {'ell':'natural logarithm of a valid raw P, or zero for a failed member during adjustment','m':'number of declared family members','c_m':'one for BH, harmonic sum for BY','i,k':'ranks in increasing raw P order'},
          ['The natural-log representation must identify the original probability; a rounded zero alone has no rank among unresolved smaller values.'], [REFERENCES[0]['url'],REFERENCES[1]['url']]),
 _formula('acat', r'T=\sum_{j=1}^m w_j\cot(\pi p_j),\quad w_j\ge0,\quad\sum_jw_j=1,\quad p_C=\operatorname{atan2}(1,T)/\pi',
          'Optional prespecified global-null Cauchy combination. No member localization, magnitude, direction or causal interpretation follows.',
          {'w_j':'normalized nonnegative weights chosen independently of the evaluated P values','p_j':'raw continuous-test P value, strictly between zero and one for positively weighted rows','T':'Cauchy combination statistic','p_C':'Cauchy-reference tail approximation'},
          ['Family and weights are declared before inspecting the results.','Dependent-test calibration is approximate and requires stated regularity; no exact arbitrary-dependence guarantee.','A failed positively weighted test or endpoint P makes the combination unavailable; no clipping or silent deletion.'], [REFERENCES[2]['url'],REFERENCES[3]['url']]),
]

def _text(x, label):
    if not isinstance(x, str) or not x.strip() or len(x)>2000: raise ValueError(label+' needs a nonempty bounded text value')
    return x

def _number(x, label):
    try:
        if isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x): raise ValueError(label+' must be a finite number')
        return float(x)
    except OverflowError as exc:raise ValueError(label+' exceeds finite arithmetic') from exc

def adjust_pvalues(pvalues, method='by'):
    """Full-family O(m log m) correction; input never changed."""
    if method not in ('holm','bh','by'): raise ValueError('Unknown adjustment')
    m=len(pvalues)
    if not m: raise ValueError('Empty family')
    for p in pvalues:
        if not 0 <= _number(p,'P value') <= 1: raise ValueError('P values must lie in [0,1]')
    order=sorted(range(m),key=lambda j:pvalues[j]);out=[1.]*m
    if method=='holm':
        prev=0.
        for k,j in enumerate(order):
            prev=max(prev,min(1.,(m-k)*pvalues[j]));out[j]=prev
    else:
        c=math.fsum(1./k for k in range(1,m+1)) if method=='by' else 1.
        prev=1.
        for k in range(m-1,-1,-1):
            j=order[k];prev=min(prev,pvalues[j]*(m/(k+1))*c);out[j]=prev
    return out

def _decimal_cauchy_statistic(pvalues, weights, log_pvalues=None):
    """Bounded high-precision fallback for cancellation of binary64 inputs."""
    with localcontext() as ctx:
        ctx.prec=100
        pi=Decimal('3.1415926535897932384626433832795028841971693993751058209749445923078164062862089986280348253421170679')
        total=sum((Decimal.from_float(float(w)) for w in weights),Decimal(0));answer=Decimal(0)
        for i,(p,w) in enumerate(zip(pvalues,weights)):
            if w==0:continue
            if p is not None and 0<p<1 and (log_pvalues is None or 1e-300<=p<=.5):
                dp=Decimal.from_float(float(p));tail=min(dp,1-dp);sign=1 if dp<Decimal('.5') else -1 if dp>Decimal('.5') else 0
            else:
                lp=Decimal.from_float(log_pvalues[i]);sign=1 if lp < -Decimal(2).ln() else -1
                tail=lp.exp() if sign==1 else (-lp if abs(lp)<Decimal('1e-100') else 1-lp.exp())
            x=pi*tail
            sine=x;cosine=Decimal(1);st=x;ct=Decimal(1)
            for k in range(1,257):
                st*=-x*x/Decimal((2*k)*(2*k+1));ct*=-x*x/Decimal((2*k-1)*(2*k))
                sine+=st;cosine+=ct
                if abs(st)<Decimal('1e-100') and abs(ct)<Decimal('1e-100'):break
            else:raise ArithmeticError('Decimal cotangent series did not converge')
            term=Decimal.from_float(float(w))/total*cosine/sine
            answer+=sign*term
        return float(answer) if log_pvalues is None else answer

def _cauchy_from_log_inputs(pvalues, log_pvalues, weights):
    """Evaluate signed, weighted cotangents on a common log scale."""
    terms = []
    largest_weight = max(weights)
    log_weight_sum = math.log(math.fsum(w / largest_weight for w in weights))
    log_max_weight = math.log(largest_weight)
    for p, log_p, w in zip(pvalues, log_pvalues, weights):
        if w == 0:
            continue
        if log_p is None or log_p == 0:
            return {'status':'unavailable', 'reason':'Every positively weighted test needs an interior P value.'}
        if p is not None and 1e-300 <= p <= .5:
            tail = min(p, 1-p)
            sign = 1 if p < .5 else -1
            half_distance = abs(p-.5)
            log_tail = math.log(tail)
        elif log_p < -math.log(2.):
            sign, log_tail = 1, log_p
            tail = math.exp(log_p)
            half_distance = .5-tail
        else:
            sign = -1
            tail = -math.expm1(log_p)
            log_tail = math.log(tail)
            half_distance = .5-tail
        if half_distance == 0:
            continue
        if tail < 1e-8:
            log_cot = -Decimal.from_float(log_tail) - Decimal.from_float(math.log(math.pi))
        elif tail > .25:
            log_cot = Decimal.from_float(math.log(math.tan(math.pi*half_distance)))
        else:
            log_cot = -Decimal.from_float(math.log(math.tan(math.pi*tail)))
        # Separate logarithms preserve the influence of a positive weight even when
        # w / sum(w) itself would round to zero. Decimal also avoids cancellation
        # when the common exponent and a subsequently subtracted exponent are large.
        lw = math.log(w) - log_max_weight - log_weight_sum
        terms.append((sign, log_cot + Decimal.from_float(lw)))
    normalized = [w/largest_weight for w in weights]
    total = math.fsum(normalized)
    result = {'status':'complete', 'weights':[v/total for v in normalized],
              'weight_representation':'input weights retained in the member table; normalized binary64 weights may underflow',
              'log_domain':True, 'interpretation':'Global-null Cauchy-reference tail approximation.'}
    if not terms:
        return dict(result, statistic=0., p_value=.5, log_p_value=-math.log(2.), log_one_minus_p_value=-math.log(2.))
    peak = max(v for _,v in terms)
    scaled = [sign*math.exp(float(v-peak)) for sign,v in terms]
    signed = math.fsum(scaled)
    if abs(signed) <= 1e-8*math.fsum(abs(v) for v in scaled):
        # Opposing large terms can erase a real small residual. Re-evaluate the
        # original probabilities and weights, including tails that rounded to 0 or 1.
        refined = _decimal_cauchy_statistic(pvalues, weights, log_pvalues=log_pvalues)
        if refined == 0:
            return dict(result, statistic=0., p_value=.5, log_p_value=-math.log(2.), log_one_minus_p_value=-math.log(2.), high_precision_cancellation=True)
        sign = 1 if refined>0 else -1
        log_magnitude = float(abs(refined).ln())
        result['high_precision_cancellation'] = True
    else:
        sign = 1 if signed>0 else -1
        log_magnitude = float(peak+Decimal.from_float(math.log(abs(signed))))
    if log_magnitude < 350.:
        magnitude = math.exp(log_magnitude)
        small = math.atan2(1., magnitude)/math.pi
        log_small = math.log(small)
    else:
        log_small = -log_magnitude-math.log(math.pi)
        small = math.exp(log_small)
    try: statistic = sign*math.exp(log_magnitude)
    except OverflowError: statistic = None
    log_large = math.log1p(-small)
    return dict(result, statistic=statistic, statistic_sign=sign, log_abs_statistic=log_magnitude,
                statistic_status='outside_binary64_range' if statistic is None else 'below_binary64_range' if statistic==0 else 'finite',
                p_value=small if sign>0 else 1.-small,
                log_p_value=log_small if sign>0 else log_large,
                log_one_minus_p_value=log_large if sign>0 else log_small)


def _input_probability(test):
    """Accept a natural-log tail from an upstream fit, with explicit underflow."""
    raw = test.get('p_value')
    lp = test.get('log_p_value')
    if raw is None and lp is None:
        raise ValueError('A completed test requires p_value or log_p_value')
    if raw is not None:
        raw = _number(raw, 'p_value')
        if not 0 <= raw <= 1:
            raise ValueError('p_value must lie in [0, 1]')
    if lp is None:
        if raw == 0:
            raise ValueError('A reported zero needs the original finite log_p_value')
        return raw, math.log(raw)
    lp = _number(lp, 'log_p_value')
    if lp > 0:
        raise ValueError('log_p_value must be a finite natural logarithm at most zero')
    from_log = math.exp(lp)
    if raw is not None:
        agrees = raw == from_log if raw in (0,1) or from_log == 0 else abs(raw-from_log) <= max(4*math.ulp(raw), 2e-12*raw)
        if not agrees:
            raise ValueError('p_value and log_p_value disagree on the probability scale')
    return raw if raw is not None else from_log, lp


def _adjust_family_logs(logs, method):
    if method != 'holm':
        from functional_evidence import adjust_log_pvalues
        return adjust_log_pvalues(logs, method.upper())
    result = [0.]*len(logs)
    previous = -math.inf
    for rank, idx in enumerate(sorted(range(len(logs)), key=logs.__getitem__)):
        previous = max(previous, min(0., logs[idx]+math.log(len(logs)-rank)))
        result[idx] = previous
    return result



def cauchy_combine(pvalues, weights, log_pvalues=None):
    """Stable cotangent and upper-tail formula without subtracting from 0.5."""
    if len(pvalues)!=len(weights) or not weights: raise ValueError('P/weight length mismatch')
    w=[_number(v,'weight') for v in weights]
    if any(v<0 for v in w) or max(w)==0: raise ValueError('Nonnegative weights with a positive sum required')
    scale=max(w);scaled=[v/scale for v in w];total=math.fsum(scaled);w=[v/total for v in scaled]
    if log_pvalues is None:
        log_pvalues=[math.log(p) if isinstance(p,(int,float)) and not isinstance(p,bool) and 0<p<=1 else None for p in pvalues]
    if len(log_pvalues)!=len(pvalues):
        raise ValueError('P and log-P lengths differ')
    extended=any(weight and (log_p is not None and ((p is not None and 0 < p < 1e-300 and not math.isclose(math.log(p),log_p,rel_tol=0.,abs_tol=4*math.ulp(log_p))) or p in (0,1) and log_p < 0 or p is not None and p>.5 and log_p<0 and not math.isclose(1.-p,-math.expm1(log_p),rel_tol=2e-13))
                              or ratio==0) for weight,ratio,p,log_p in zip(weights,w,pvalues,log_pvalues))
    if extended:
        return _cauchy_from_log_inputs(pvalues,log_pvalues,weights)
    terms=[]
    for p,weight in zip(pvalues,w):
        if weight==0: continue
        if p is None: return {'status':'unavailable','reason':'A positively weighted test failed; weights are not renormalized over successes.'}
        p=_number(p,'P value')
        if not 0<p<1: return {'status':'unavailable','reason':'ACAT requires 0<P<1 for every positively weighted test; endpoint values are not clipped.'}
        if p==.5:term=0.
        else:
            tail=p if p<.5 else 1.-p
            # Weight before division avoids overflow when a tiny P has a tiny weight.
            if tail<1e-8:
                # cot(pi*p)=1/(pi*p)*(1+O(p^2)); at this switch the
                # relative correction is <3.3e-16. Exponent arithmetic avoids
                # forming a subnormal pi*p or overflowing weight/p first.
                mw,ew=math.frexp(weight);mp,ep=math.frexp(tail)
                try:term=math.ldexp((mw/mp)/math.pi,ew-ep)
                except OverflowError:term=math.inf
            elif tail>.25:term=weight*math.tan(math.pi*abs(.5-p))
            else:term=weight/math.tan(math.pi*tail)
            if p>.5:term=-term
        if not math.isfinite(term):return _cauchy_from_log_inputs(pvalues,log_pvalues,weights)
        terms.append(term)
    try:
        t=math.fsum(terms)
        magnitude=math.fsum(abs(x) for x in terms)
    except OverflowError:return _cauchy_from_log_inputs(pvalues,log_pvalues,weights)
    fallback=magnitude>1 and abs(t)<=1e-8*magnitude
    if fallback:
        if sum(v>0 for v in w)>2048:return {'status':'unavailable','reason':'Strong cancellation exceeds the 2,048-term high-precision budget; no clipped approximation is substituted.'}
        try:t=_decimal_cauchy_statistic(pvalues,weights)
        except (ArithmeticError,OverflowError):return {'status':'unavailable','reason':'High-precision Cauchy sum unavailable.'}
        if not math.isfinite(t):return {'status':'unavailable','reason':'Cauchy sum outside finite output range.'}
    small=math.atan2(1.,abs(t))/math.pi
    log_small=math.log(small)
    log_large=math.log1p(-small)
    p=small if t>=0 else 1.-small
    largest=max(weights)
    if sum(weight>0 for weight in weights)==1:
        p=pvalues[weights.index(largest)]  # Exact identity for a single interior marginal.
    return {'status':'complete','statistic':t,'p_value':p,'log_p_value':log_small if t>=0 else log_large,'log_one_minus_p_value':log_large if t>=0 else log_small,'weights':w,'high_precision_cancellation':fallback,
            'interpretation':'Global-null Cauchy-reference tail approximation; not an adjusted per-member P value or a posterior.'}

def validate_input(payload, config=None):
    if not isinstance(payload,dict) or set(payload)-PAYLOAD_KEYS: raise ValueError('Unknown family input fields')
    if config is not None and not isinstance(config,dict):raise ValueError('Family settings must be an object')
    cfg=dict(config or {})
    if set(cfg)-CONFIG_KEYS: raise ValueError('Unknown family settings')
    family=_text(payload.get('family_id'),'family_id');_text(payload.get('family_source'),'family_source')
    assumptions=payload.get('assumptions',{})
    if not isinstance(assumptions,dict):raise ValueError('Family assumptions must be an object')
    for key in ('complete_planned_family','valid_marginal_pvalues','family_defined_without_results'):
        if assumptions.get(key) is not True: raise ValueError('Explicit confirmation required: '+key)
    tests=payload.get('tests')
    if not isinstance(tests,list) or not 1<=len(tests)<=LIMITS['max_tests']: raise ValueError('Supply 1–20,000 declared tests; do not submit only the significant subset')
    raw=json.dumps(payload,ensure_ascii=False,allow_nan=False,sort_keys=True)
    if len(raw.encode())>LIMITS['max_input_bytes']: raise ValueError('Family input byte limit exceeded')
    method=cfg.get('adjustment','by');alpha=_number(cfg.get('alpha',.05),'alpha')
    if not 0<alpha<1:raise ValueError('alpha must lie strictly between zero and one')
    if method=='bh':_text(cfg.get('bh_dependence_source'),'BH independence/PRDS rationale')
    combine=cfg.get('combine_acat',False)
    if type(combine) is not bool:raise ValueError('combine_acat must be Boolean')
    if combine:
        _text(cfg.get('weight_source'),'weight_source');_text(cfg.get('acat_approximation_source'),'acat_approximation_source')
        if assumptions.get('weights_independent_of_results') is not True:raise ValueError('Confirm weights_independent_of_results for ACAT')
    ids=set();rows=[];ps=[];weights=[]
    for r in tests:
        if not isinstance(r,dict) or set(r)-{'test_id','source_analysis','null_hypothesis','p_value','log_p_value','status','reason','weight'}:raise ValueError('Unknown test row fields')
        ident=_text(r.get('test_id'),'test_id')
        if ident in ids:raise ValueError('Duplicate test_id: '+ident)
        ids.add(ident);_text(r.get('source_analysis'),'source_analysis');_text(r.get('null_hypothesis'),'null_hypothesis')
        state=r.get('status','complete')
        if state not in ('complete','failed','not_estimable'):raise ValueError('Unknown test status')
        p=r.get('p_value')
        if state=='complete':
            p,lp=_input_probability(r)
        else:
            lp=None
            if p is not None or r.get('log_p_value') is not None:raise ValueError('A failed test cannot carry a P value')
            _text(r.get('reason'),'failure reason')
        weight=_number(r.get('weight',1.),'weight')
        if weight<0:raise ValueError('Weights must be nonnegative')
        ps.append(1. if p is None else p);weights.append(weight)
        rows.append({**copy.deepcopy(r),'status':state,'p_value':p,'effective_p_value':ps[-1],'log_p_value':lp,
                     'p_value_status':('unavailable' if lp is None else 'below_binary64_range' if p==0 else 'finite')})
    if method not in ('holm','bh','by'):raise ValueError('Unknown adjustment')
    if method=='bh' and any(r['status']!='complete' for r in rows):raise ValueError('Use BY or Holm for families with failed tests; BH dependence is not automatically preserved by outcome-dependent failures')
    if combine:
        if any(_number(w,'weight')<0 for w in weights) or not any(w>0 for w in weights):raise ValueError('Nonnegative weights with positive sum required')
    return family,cfg,method,alpha,combine,rows,ps,weights,raw,assumptions

def analyze(payload, config=None, outdir=None):
    family,cfg,method,alpha,combine,rows,ps,weights,raw,assumptions=validate_input(payload,config)
    logs=[r['log_p_value'] if r['status']=='complete' else 0. for r in rows]
    adjusted_logs=_adjust_family_logs(logs,method)
    # Keep ordinary inputs on the historical probability-valued path. A log-only
    # member remains in the original family and retains its rank below float range.
    use_logs=any('log_p_value' in r and r['log_p_value'] is not None for r in payload['tests'])
    adjusted=[math.exp(lp) for lp in adjusted_logs] if use_logs else adjust_pvalues(ps,method)
    for row,p,lp in zip(rows,adjusted,adjusted_logs):
        row.update(adjusted_p_value=p,log_adjusted_p_value=lp,
                   adjusted_p_value_status='below_binary64_range' if p==0 else 'finite',
                   reject=(lp<=math.log(alpha) if use_logs else p<=alpha) and row['status']=='complete')
    combined=cauchy_combine([r['p_value'] for r in rows],weights,[r['log_p_value'] for r in rows]) if combine else {'status':'not_requested'}
    result={'schema':SCHEMA,'method_id':METHOD_ID,'status':'partial' if combine and combined['status']!='complete' else 'complete',
       'summary':{'family_id':family,'planned_test_n':len(rows),'failed_test_n':sum(r['status']!='complete' for r in rows),'rejection_n':sum(r['reject'] for r in rows),'adjustment':method,'alpha':alpha,'error_target':'FWER' if method=='holm' else 'FDR'},
       'rows':rows,'tables':{'family_tests':rows,'global_combination':[combined]},'combination':combined,
       'config':{'adjustment':method,'alpha':alpha,'combine_acat':combine,**cfg},'scope':'Declared cross-analysis test family; member multiplicity and optional global-null combination are separate outputs.',
       'provenance':{'input_sha256':hashlib.sha256(raw.encode()).hexdigest(),'family_source':payload['family_source'],'assumptions':copy.deepcopy(assumptions),'source':copy.deepcopy(payload.get('provenance',{}))},
       'formulas':FORMULAS,'references':REFERENCES,'limits':LIMITS}
    body=json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)
    if len(body.encode())>LIMITS['max_export_bytes']:raise ValueError('Family export byte limit exceeded')
    if outdir is not None:
        dest=Path(outdir);dest.mkdir(parents=True,exist_ok=True)
        (dest/'hypothesis_family.json').write_text(body,encoding='utf8')
        (dest/'hypothesis_family_replay.json').write_text(json.dumps({'payload':payload,'config':config or {}},ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8')
    return result

def example():
    return {'family_id':'synthetic_prespecified_family','family_source':'Artificial complete two-model, two-trait plan',
       'tests':[{'test_id':'synthetic_test_'+str(i),'source_analysis':'synthetic_GLM' if i<2 else 'synthetic_Hap','null_hypothesis':'Declared synthetic contrast '+str(i)+' equals zero','p_value':p,'weight':1.} for i,p in enumerate([.001,.03,.2,.8])],
       'assumptions':dict.fromkeys(('complete_planned_family','valid_marginal_pvalues','family_defined_without_results','weights_independent_of_results'),True),'provenance':{'synthetic':True}}
