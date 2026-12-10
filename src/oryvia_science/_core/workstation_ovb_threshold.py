"""Practical-threshold sensitivity to one omitted variable in a fixed OLS contrast."""
import math
from decimal import Decimal, InvalidOperation, localcontext

import numpy as np
from scipy.stats import t as student_t

FIELDS = {'trait', 'candidate', 'effect_unit', 'direction', 'threshold', 'r2_exposure',
          'r2_outcome', 'reference_interval', 'benchmark_column'}
REFERENCE = 'https://doi.org/10.1111/rssb.12348'


def decimal_input(value, name):
    if type(value) not in (str, int, float) or len(str(value)) > 160:
        raise ValueError(name + ' requires a finite decimal or scientific value')
    try:
        x = Decimal(value) if type(value) != float else Decimal.from_float(value)
    except (ValueError, InvalidOperation) as exc:
        raise ValueError(name + ' requires a finite decimal or scientific value') from exc
    if not x.is_finite() or abs(x.adjusted()) > 1200:
        raise ValueError(name + ' is outside the supported decimal exponent range')
    return x


def validate(design):
    if not isinstance(design, dict) or set(design) != FIELDS:
        raise ValueError('Declare the OLS trait, candidate, units, benefit direction, threshold and both partial R² values.')
    for k in ('trait', 'candidate', 'effect_unit'):
        s = design[k]
        if not isinstance(s, str) or not s or s != s.strip() or len(s)>320 or any(ord(c)<32 for c in s):
            raise ValueError('Supply an exact ' + k + ' label.')
    if design['direction'] not in ('higher','lower') or type(design['reference_interval']) is not bool:
        raise ValueError('Choose a benefit direction and state whether classical interval assumptions apply.')
    ix = design['benchmark_column']
    if ix is not None and (type(ix) is not int or not 1 <= ix <= 128):
        raise ValueError('The optional observed benchmark uses a 1-based nuisance column.')
    decimal_input(design['threshold'], 'threshold')
    for k in ('r2_exposure','r2_outcome'):
        if not 0 <= decimal_input(design[k], k) <= 1:
            raise ValueError(k+' must be between zero and one.')
    return design


def matches(design, identity):
    identifiers = (identity.get(k) for k in ('marker_id','pattern','hap','pattern_id','id','independent_test_id'))
    members = identity.get('members')
    alias = isinstance(members, list) and design['candidate'] in members
    return design['trait'] == identity.get('trait') and (design['candidate'] in identifiers or alias)


def decimal_text(value):
    if value == 0:
        return '0'
    return format(value.normalize(), '.23g')


def threshold_r2(f):
    if f <= 0:
        return {'equal_partial_r2':'0','distance_from_one':'1','baseline_reaches_or_crosses_threshold':True}
    denominator = (f*f + 4).sqrt()+f
    return {'equal_partial_r2':decimal_text(2*f/denominator),
            'distance_from_one':decimal_text(4/(denominator*denominator)),
            'baseline_reaches_or_crosses_threshold':False}


def practical(beta, se, df, mass, design):
    """Signed support and tipping boundaries in the outcome/exposure units of the fit."""
    validate(design)
    if not math.isfinite(beta) or not math.isfinite(se) or se<=0 or df<=1:
        raise ValueError('A positive classical OLS SE and more than one residual degree of freedom are required.')
    with localcontext() as context:
        context.prec = 110
        be, s = Decimal.from_float(float(beta)), Decimal.from_float(float(se))
        nu = Decimal(int(df))
        orient = 1 if design['direction']=='higher' else -1
        target = decimal_input(design['threshold'],'threshold')
        rd = decimal_input(design['r2_exposure'],'r2_exposure')
        ry = decimal_input(design['r2_outcome'],'r2_outcome')
        gap = orient*be-target
        f = gap/(s*nu.sqrt())
        result = {'criterion':'favorable_coefficient_at_or_below_declared_threshold',
                  'trait':design['trait'],'candidate':design['candidate'],'effect_unit':design['effect_unit'],
                  'benefit_direction':design['direction'],'threshold':str(target),'r2_exposure':str(rd),
                  'r2_outcome':str(ry),'observed_favorable_coefficient':decimal_text(orient*be),
                  'residual_df':df,'full_residual_df':df-1,
                  'point_threshold':threshold_r2(f),'reference_interval_requested':design['reference_interval'],
                  'estimand':'Sensitivity of a fitted OLS projection coefficient to one scalar omitted variable.',
                  'unit_source':'Declared for this candidate; verify against the actual dosage and phenotype scales.',
                  'reference':REFERENCE}
        critical = None
        if design['reference_interval']:
            critical=Decimal.from_float(float(student_t.isf((1.-mass)/2.,df-1)))
            result['reference_interval_mass']=mass
            result['favorable_lower_interval_threshold']=threshold_r2(f-critical/(nu-1).sqrt())
        if rd==1:
            result['scenario_status']='exposure_not_identifiable_at_r2_one'
            return result
        bias = s*(nu*ry*rd/(1-rd)).sqrt()
        adjusted_se = s*((1-ry)/(1-rd)*nu/(nu-1)).sqrt()
        worst = orient*be-bias
        result.update(scenario_status='perfect_full_fit' if ry==1 else 'estimable',
                      absolute_coefficient_shift=decimal_text(bias),adjusted_classical_se=decimal_text(adjusted_se),
                      adverse_beta=decimal_text(be-orient*bias),favorable_beta=decimal_text(be+orient*bias),
                      adverse_favorable_coefficient=decimal_text(worst),
                      crosses_point_threshold=bool(gap<=0 or gap*gap*(1-rd)<=s*s*nu*ry*rd))
        if gap<=0:
            required=Decimal(0)
        elif rd==0:
            required=None
        else:
            required=(gap/s)**2*(1-rd)/(nu*rd)
        result['minimum_r2_outcome_at_given_r2_exposure']=None if required is None or required>1 else decimal_text(required)
        result['crossing_possible_at_given_r2_exposure']=required is not None and required<=1
        if critical is not None and ry!=1:
            result['adverse_favorable_reference_interval']=[decimal_text(worst-critical*adjusted_se),decimal_text(worst+critical*adjusted_se)]
            result['reference_interval_lower_reaches_threshold']=bool(worst-critical*adjusted_se<=target)
        return result


def residual(q, v):
    v=np.asarray(v,dtype=float)
    scale=np.max(np.abs(v))
    if scale==0:return np.zeros_like(v)
    u=v/scale
    return u-q@(q.T@u)


def partial(x,z):
    nx, nz = np.linalg.norm(x), np.linalg.norm(z)
    tol = np.finfo(float).eps*max(1,len(x))*16
    if nx<=tol or nz<=tol:return None
    r=float(np.dot(x/nx,z/nz))
    return min(1.,r*r)


def observed_benchmark(covariates, x, y, index):
    if index is None:return None
    if index>covariates.shape[1]:
        return {'status':'column_absent','column':index}
    i=index-1
    z=covariates[:,i]
    if np.ptp(z)==0:return {'status':'constant_column','column':index}
    keep=np.delete(covariates,i,axis=1)
    def basis(a):
        if not a.shape[1]:return np.zeros((len(y),0))
        scales=np.max(np.abs(a),axis=0)
        return np.linalg.qr(a/scales,mode='reduced')[0]
    q=basis(keep)
    qx=basis(np.column_stack((keep,x)))
    rd=partial(residual(q,x),residual(q,z))
    ry=partial(residual(qx,y),residual(qx,z))
    return {'status':'estimated' if rd is not None and ry is not None else 'degenerate_benchmark_residual',
            'column':index,'r2_exposure':rd,'r2_outcome':ry,
            'scope':'Measured after leaving this column out of the restricted nuisance design; descriptive benchmark, not a bound on an unmeasured factor.'}


def includes_intercept(d):
    if any(np.all(col==col[0]) and col[0]!=0 for col in d.T):
        return True
    scales=np.max(np.abs(d),axis=0)
    if np.any(scales==0):return False
    q=np.linalg.qr(d/scales,mode='reduced')[0]
    one=np.ones(d.shape[0])
    return np.linalg.norm(one-q@(q.T@one)) <= 16*np.finfo(float).eps*max(d.shape)*np.linalg.norm(one)
