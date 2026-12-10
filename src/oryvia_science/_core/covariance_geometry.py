"""Diagonally standardized sampling covariance validation and reusable factor."""
from __future__ import annotations
import math
from numbers import Real
from fractions import Fraction
import numpy as np
from scipy import linalg
MAX_NODES=128


def _matrix(value,name,expected=None):
    if isinstance(value,np.ndarray):shape=value.shape
    elif isinstance(value,(list,tuple)):
        n=len(value)
        if not 1<=n<=MAX_NODES:raise ValueError(name+' row allocation budget exceeded')
        shape=(n,len(value[0])) if isinstance(value[0],(list,tuple,np.ndarray)) else ()
        if len(shape)!=2 or not 1<=shape[1]<=MAX_NODES:raise ValueError(name+' column allocation budget exceeded')
        for row in value:
            if not isinstance(row,(list,tuple,np.ndarray)) or len(row)!=shape[1]:raise ValueError(name+' must be rectangular')
            for item in row:
                if isinstance(item,(bool,np.bool_)) or not isinstance(item,Real):raise ValueError(name+' requires scalar finite numbers')
                try:finite=math.isfinite(float(item))
                except (OverflowError,ValueError,TypeError):finite=False
                if not finite:raise ValueError(name+' requires scalar finite numbers')
    else:raise ValueError(name+' requires a bounded matrix')
    if len(shape)!=2 or any(d<1 or d>MAX_NODES for d in shape) or shape[0]!=shape[1] or expected is not None and shape!=expected:raise ValueError(name+' square shape budget mismatch')
    if isinstance(value,np.ndarray) and value.dtype.kind not in 'fiu':
        for item in value.flat:
            if isinstance(item,(bool,np.bool_)) or not isinstance(item,Real):raise ValueError(name+' requires scalar finite numbers')
    try:array=np.asarray(value,dtype=float)
    except (OverflowError,TypeError,ValueError):raise ValueError(name+' numeric conversion failed') from None
    if array.shape!=shape or not np.isfinite(array).all():raise ValueError(name+' requires finite matrix values')
    return array


def _common_dyadic(values):
    """Store exact binary64 values as integers on a common power-of-two grid."""
    pairs = [float(x).as_integer_ratio() for x in values]
    bits = max(d.bit_length() for _, d in pairs) - 1
    return [m << (bits + 1 - d.bit_length()) for m, d in pairs], bits


def _certified_psd(S):
    # Exact Schur pivots distinguish true rank deficiency from a negative
    # eigenvalue. Bound integer work on dense, mixed-exponent matrices.
    n = len(S)
    if not np.array_equal(S, S.T):
        return False
    numbers, _ = _common_dyadic(S.flat)
    wide = max(x.bit_length() for x in numbers)
    a = [numbers[i*n:(i+1)*n] for i in range(n)]
    previous = 1
    for k in range(n):
        pivot = a[k][k]
        if pivot < 0:
            return False
        if pivot == 0:
            if any(a[k][k+1:]):
                return False
            continue
        if k and (k+1)*wide > 8192:
            return False
        for i in range(k+1,n):
            for j in range(i,n):
                a[i][j] = (pivot*a[i][j] - a[k][i]*a[k][j]) // previous
        previous = pivot
    return True


def _exact_quadratic(row, covariance, precision):
    indices = np.flatnonzero(row)
    coefficients, bits = _common_dyadic(row[indices])
    total = 0
    for k, i in enumerate(indices):
        term = coefficients[k]*covariance[i][i]
        term += 2*sum(coefficients[t]*covariance[i][indices[t]] for t in range(k))
        total += coefficients[k]*term
    return Fraction(total, 1 << (2*bits + precision))


def covariance_geometry(covariance):
    """Validate in dimensionless correlation coordinates, retain raw valid S.

    A zero diagonal requires an exactly zero corresponding covariance row.
    Only correlation-coordinate PSD/symmetry roundoff is allowed; its scale is
    recorded rather than compared with the largest dimensional variance.
    """
    S=_matrix(covariance,'sampling_covariance');p=len(S);diagonal=np.diag(S)
    if np.any(diagonal<0):raise ValueError('sampling_covariance must be PSD: diagonal must be nonnegative')
    sd=np.sqrt(diagonal);positive=sd>0
    if np.any(S[~positive,:]!=0) or np.any(S[:,~positive]!=0):raise ValueError('Zero-variance coordinate has nonzero covariance')
    C=np.zeros_like(S);underflow=0
    for i in range(p):
        for j in range(p):
            if not positive[i] or not positive[j] or S[i,j]==0:continue
            if i==j:C[i,j]=1.;continue
            m, exponent = math.frexp(S[i,j])
            left, e_left = math.frexp(sd[i])
            right, e_right = math.frexp(sd[j])
            try:
                ratio = math.ldexp(m / (left * right), exponent - e_left - e_right)
            except OverflowError:
                raise ValueError('sampling_covariance is not PSD: correlation exceeds one') from None
            if not math.isfinite(ratio):raise ValueError('sampling_covariance is not PSD: nonfinite correlation')
            if ratio==0:underflow+=1
            C[i,j]=ratio
    symmetry=float(np.max(np.abs(C-C.T)));symmetry_tolerance=64*np.finfo(float).eps*p
    if symmetry>symmetry_tolerance:raise ValueError('sampling_covariance must be symmetric in correlation coordinates')
    C=C*.5+C.T*.5
    eig,U=linalg.eigh(C);tol=128*np.finfo(float).eps*p*max(1.,float(np.max(np.abs(eig))))
    if eig[0]<-tol:raise ValueError('sampling_covariance must be PSD in correlation coordinates')
    certified = bool(eig[0]<0 and _certified_psd(S))
    projected=bool(eig[0]<0 and not certified);factor=U*np.sqrt(np.maximum(eig,0.))
    if projected:
        row_sd=np.sqrt(np.sum(factor*factor,axis=1))
        if np.any(row_sd[positive]<=0):raise ValueError('Covariance PSD projection lost a positive variance coordinate')
        factor[positive,:]/=row_sd[positive,None]
        factor[~positive,:]=0.
        corrected=factor@factor.T
        np.fill_diagonal(corrected,positive.astype(float))
    else:corrected=C
    validated=S.copy();projection_underflow=0
    if projected or symmetry:
        for i in range(p):
            for j in range(i+1,p):
                high=max(float(sd[i]),float(sd[j]));low=min(float(sd[i]),float(sd[j]))
                value=(float(corrected[i,j])*high)*low
                if not math.isfinite(value):raise ValueError('Covariance roundoff reconstruction exceeds numeric range')
                if value==0 and corrected[i,j]!=0 and high>0 and low>0:projection_underflow+=2
                validated[i,j]=value;validated[j,i]=value
    diagnostics={'coordinate_system':'diagonal_sampling_sd_standardization',
      'minimum_correlation_eigenvalue':float(eig[0]),'psd_tolerance_correlation':tol,
      'roundoff_projection':projected,'singular_psd_confirmed_exactly':certified,'symmetry_roundoff_correlation':symmetry,
      'symmetry_tolerance_correlation':symmetry_tolerance,'correlation_entry_underflow_count':underflow,
      'reconstruction_entry_underflow_count':projection_underflow,'original_variance_diagonal_preserved':True,
      'covariance_changed_by_roundoff':bool(projected or symmetry),'positive_variance_nodes':int(np.count_nonzero(positive))}
    return {'covariance':validated,'sampling_sd':sd,'correlation_factor':factor,'diagnostics':diagnostics}


def _range(sign,log_abs):
    if sign is None:return {'value':None,'sign':None,'log_abs':None,'status':'unresolved_cancellation'}
    if sign==0:return {'value':0.,'sign':0,'log_abs':None,'status':'exact_zero'}
    try:value=math.exp(log_abs)
    except OverflowError:value=math.inf
    return {'value':value if math.isfinite(value) and value>0 else None,'sign':1,'log_abs':log_abs,
      'status':'finite' if math.isfinite(value) and value>0 else 'overflow_log_retained' if math.isinf(value) else 'underflow_log_retained'}


def propagated_from_geometry(H,geometry):
    """No new eigenfactorization. Covariance target H*mu for fixed H only."""
    sd=geometry['sampling_sd'];factor=geometry['correlation_factor'];p=len(sd)
    A=_matrix(H,'operator',(p,p));positive=sd>0;reports=[];variance=[]
    integer_covariance = None
    exact_rows = 0
    for row in A:
        active=(row!=0)&positive
        if not np.any(active):report=_range(0,None)
        else:
            logs=np.full(p,-math.inf)
            for j in np.flatnonzero(active):logs[j]=math.log(abs(float(row[j])))+math.log(float(sd[j]))
            scale=float(np.max(logs));z=np.zeros(p)
            for j in np.flatnonzero(active):z[j]=math.copysign(math.exp(float(logs[j])-scale),float(row[j]))
            norm=math.hypot(*(float(v) for v in factor.T@z))
            # Eigenvalues near zero have absolute backward error of order
            # eps*||C||. A tiny projected norm can be dominated by this error.
            if norm <= math.sqrt(128*np.finfo(float).eps*p) * math.fsum(abs(z)):
                if integer_covariance is None:
                    integers, precision = _common_dyadic(geometry['covariance'].flat)
                    integer_covariance = [integers[j*p:(j+1)*p] for j in range(p)]
                q = _exact_quadratic(row, integer_covariance, precision)
                exact_rows += 1
                if q <= 0:
                    report = _range(0 if q==0 else None, None)
                else:
                    # Normalize before taking the log to avoid subtracting
                    # nearly equal logs of a large numerator and denominator.
                    exponent = q.numerator.bit_length()-q.denominator.bit_length()
                    mantissa = float(q / (Fraction(2) ** exponent))
                    report = _range(1, (exponent*math.log(2.)+math.log(mantissa))/2)
            else:
                report = _range(1, scale+math.log(norm))
        reports.append(report)
        variance.append(_range(None,None) if report['sign'] is None else _range(1,2*report['log_abs']) if report['sign'] else _range(0,None))
    return {'propagated_sampling_sd':[r['value'] for r in reports],
            'propagated_sampling_sd_range':{k:[r[k] for r in reports] for k in ('sign','log_abs','status')},
            'propagated_variance_reports':variance,'factor_reused':True,'new_factorizations':0,'exact_quadratic_rows':exact_rows}
