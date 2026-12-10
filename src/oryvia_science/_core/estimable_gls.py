"""Fixed-shape GLS for estimable linear functions, including rank-deficient designs.

SVD is used to test estimability, not to assign scientific meaning to arbitrary
minimum-norm coefficients. Numerical tolerances are recorded, never tuned to y.
"""
from __future__ import annotations
import math
import numpy as np
from scipy import linalg, stats

SCHEMA = 'oryvia.estimable_contrast_gls.v1'
REFERENCES = [
    {'id':'Lenth2015Estimability','title':'Lenth RV (2015). Estimability Tools for Package Developers. The R Journal 7:195–199.',
     'doi':'10.32614/RJ-2015-016','url':'https://journal.r-project.org/articles/RJ-2015-016/',
     'supports':'Estimable functions belong to the design row space; non-estimable functions must be flagged instead of interpreting an arbitrary generalized-inverse solution.'},
    {'id':'Searle1965Estimable','title':'Searle SR (1965). Additional Results Concerning Estimable Functions and Generalized Inverse Matrices. JRSS B 27:486–490.',
     'doi':'10.1111/j.2517-6161.1965.tb00608.x','url':'https://doi.org/10.1111/j.2517-6161.1965.tb00608.x',
     'supports':'Generalized-inverse estimation and variance of estimable functions in singular linear models.'},
    {'id':'SASEstimableFunctions','title':'SAS/STAT: Estimable Functions.',
     'url':'https://support.sas.com/documentation/cdl/en/statug/66859/HTML/default/statug_intromod_sect042.htm',
     'supports':'A linear function is estimable exactly when its coefficient row is a linear combination of the design rows.'},
]
FORMULAS = [
    {'id':'joint.estimable_gls','latex':r'B=L^{-1}A,\ z=L^{-1}y,\ LL^\top=V,\ c\in\operatorname{row}(B),\quad\widehat\theta=c^\top B^+z,\quad s^2=\|z-BB^+z\|^2/(n-\operatorname{rank}B)',
     'meaning':'A is the full nuisance-plus-marker design; V is a fixed positive-definite covariance shape, and c defines a prespecified original-unit alias-group coefficient or contrast. Non-estimable directions are not reported as estimated coefficients.'},
    {'id':'joint.estimable_gls_interval','latex':r'\widehat\theta\ \pm\ t_{\nu,1-\alpha/2}\,s\sqrt{c^\top(B^\top B)^+c},\quad\nu=n-\operatorname{rank}B>0',
     'meaning':'Pointwise Gaussian t interval for an estimable contrast with fixed correct covariance and fixed design/contrast selection. This is not a simultaneous, selective or causal guarantee; estimating V from the same outcomes invalidates the stated exact finite-sample reference.'},
]
for formula in FORMULAS:
    formula.update(
        symbols=['y: n-vector of outcomes; A: full fixed nuisance and retained marker-group design; β: its coefficient vector',
                 'V: known positive-definite covariance shape; ε|A ~ N(0, σ²V) with σ²>0; L: lower Cholesky factor',
                 'B=L⁻¹A and z=L⁻¹y: whitened design and response; B⁺: Moore–Penrose inverse',
                 'c: prespecified coefficient contrast, with θ=cᵀβ; r=rank(B); ν=n−r',
                 's²: residual estimate of σ²; α: one minus the confidence level; t: Student quantile'],
        units='θ and interval endpoints use the declared outcome unit per original genotype dosage for marker-group coordinates; V is a covariance shape and σ² carries the residual variance unit.',
        assumptions=['Fixed design and contrast chosen without evaluated outcomes; candidate selection and imputation are part of that fixed design.',
                     'Gaussian errors with strictly positive variance and fixed, correctly specified positive-definite V; covariance estimated from the same y has no exact t guarantee here.',
                     'c lies in the whitened design row space at the recorded numerical tolerance; ν>0 and nonzero residual variation are resolved.',
                     'Pointwise inference only; no simultaneous, selective or causal guarantee. Exact duplicate columns target the sum of their original-unit coefficients.'],
        reference_urls=[ref['url'] for ref in REFERENCES])


def factor_design(design, covariance):
    """Whiten an independently column-balanced design without normal equations."""
    A=np.asarray(design,dtype=float);V=np.asarray(covariance,dtype=float)
    if A.ndim!=2 or not A.size or not np.isfinite(A).all():
        raise ValueError('GLS design must be a nonempty finite matrix')
    n,p=A.shape
    if V.shape!=(n,n) or not np.isfinite(V).all() or not np.allclose(V,V.T,rtol=1e-12,atol=0):
        raise ValueError('GLS covariance shape must be finite and symmetric')
    covariance_scale=float(np.max(np.abs(V)))
    if covariance_scale<=0:raise ValueError('GLS covariance shape must be positive definite')
    # A positive scalar is absorbed by the unknown residual variance. Normalize
    # before symmetry averaging, including 1e308 and subnormal covariance units.
    normalized=V/covariance_scale
    L=linalg.cholesky((normalized+normalized.T)*.5,lower=True,check_finite=False)
    raw=np.max(np.abs(A),axis=0);raw=np.where(raw>0,raw,1.)
    W=linalg.solve_triangular(L,A/raw,lower=True,check_finite=False)
    norms=np.array([linalg.norm(W[:,j]) for j in range(p)])
    if not np.isfinite(W).all() or not np.isfinite(norms).all():
        raise ValueError('Whitened GLS design exceeds numerical range')
    norms=np.where(norms>0,norms,1.);B=W/norms
    U,s,vt=linalg.svd(B,full_matrices=False,check_finite=False)
    relative=float(32*np.finfo(float).eps*max(n,p))
    tolerance=relative*float(s[0]) if len(s) else 0.
    rank=int(np.count_nonzero(s>tolerance))
    row_tolerance=float(64*np.finfo(float).eps*max(n,p))
    condition=float(s[0]/s[rank-1]) if rank else None
    public={'design_n':n,'design_column_n':p,'design_rank':rank,'residual_df':n-rank,
            'rank_tolerance':tolerance,'rank_relative_tolerance':relative,
            'estimability_relative_tolerance':row_tolerance,
            'retained_design_condition_number':condition,
            'full_design_rank':rank==p,'column_balancing':'positive max-absolute then whitened L2 column scaling',
            'covariance_normalization_scale':covariance_scale,
            'rank_scope':'Numerical rank at the recorded tolerance; near-collinear retained directions keep their sampling uncertainty.'}
    return {'L':L,'U':U[:,:rank],'s':s[:rank],'vt':vt[:rank],
            'column_log_scale':np.log(raw)+np.log(norms),'public':public}


def contrast_geometry(factor,spec):
    """Normalize a contrast in balanced coordinates; retain its physical scale."""
    R=factor['vt'];p=R.shape[1];tol=factor['public']['estimability_relative_tolerance']
    if 'coordinate' in spec:
        j=spec['coordinate'];divisor=float(spec.get('divisor',1.))
        if isinstance(j,bool) or not isinstance(j,(int,np.integer)) or not 0<=j<p or not math.isfinite(divisor) or divisor<=0:
            raise ValueError('Invalid GLS coordinate contrast or original-unit divisor')
        projected=R[:,j]
        deficit=1.-float(projected@projected)
        # Most p>>n coordinates are plainly non-estimable. Only near-row-space
        # candidates require an O(p*r) projection, so no p-by-p matrix is built.
        if deficit>8*tol:
            error=math.sqrt(max(0.,deficit))
        else:
            residual=-(R.T@projected);residual[j]+=1.
            error=float(linalg.norm(residual))
        log_scale=-math.log(divisor)-float(factor['column_log_scale'][j])
        zero=False
    else:
        c=np.asarray(spec.get('coefficients'),dtype=float)
        if c.shape!=(p,) or not np.isfinite(c).all():
            raise ValueError('GLS contrast coefficients must align with the full design')
        active=c!=0;zero=not np.any(active)
        if zero:
            projected=np.zeros(len(R));log_scale=0.;error=0.
        else:
            logs=np.log(np.abs(c[active]))-factor['column_log_scale'][active]
            log_scale=float(np.max(logs));d=np.zeros(p)
            d[active]=np.sign(c[active])*np.exp(logs-log_scale)
            if np.any(d[active]==0):
                raise ValueError('Contrast scale separation exceeds numerical range')
            norm=float(linalg.norm(d));d/=norm;log_scale+=math.log(norm)
            projected=R@d;error=float(linalg.norm(d-R.T@projected))
    return {'estimable':bool(error<=tol),'row_space_relative_residual':error,
            'estimability_relative_tolerance':tol,'projected':projected,
            'log_scale':log_scale,'zero_contrast':zero}


def _physical(value,log_scale):
    if value==0:return 0.
    total=math.log(abs(value))+log_scale
    if total>math.log(np.finfo(float).max):
        raise ValueError('Physical contrast exceeds floating-point range')
    answer=math.copysign(math.exp(total),value)
    if not math.isfinite(answer) or answer==0:
        raise ValueError('Nonzero physical contrast is outside representable range')
    return answer


def intervals(design,y,covariance,contrast_specs,mass=.95,response_scale=1.):
    """Evaluate prespecified contrasts; unavailable targets never get coefficients.

    y may be in a common normalized unit, with positive response_scale recording
    its physical unit. An outcome anchor must be absorbed by an intercept before
    calling this helper; the caller supplies zero-intercept marker contrasts.
    """
    if not 0<float(mass)<1 or not math.isfinite(response_scale) or response_scale<=0:
        raise ValueError('Invalid GLS confidence level or response scale')
    factor=factor_design(design,covariance);n=factor['public']['design_n'];df=factor['public']['residual_df']
    specs=list(contrast_specs);geometries=[contrast_geometry(factor,spec) for spec in specs]
    diagnostics=[{'contrast_index':i,'estimable':g['estimable'],
                  'row_space_relative_residual':g['row_space_relative_residual'],
                  'estimability_relative_tolerance':g['estimability_relative_tolerance'],
                  'status':'estimable' if g['estimable'] else 'not_likelihood_identifiable'} for i,g in enumerate(geometries)]
    out={'schema':SCHEMA,'status':'not_available','reason':None,'rows':[],
         'target_diagnostics':diagnostics,'geometry':factor['public'],'confidence_level':float(mass),
         'interval_type':'pointwise_frequentist_estimable_contrast_GLS_t',
         'residual_df':df,'estimable_target_n':sum(g['estimable'] for g in geometries),
         'requested_target_n':len(specs),'references':REFERENCES,'formulas':FORMULAS}
    if df<=0:
        out['reason']='no_positive_residual_df'
        return out
    y=np.asarray(y,dtype=float)
    if y.shape!=(n,) or not np.isfinite(y).all():
        raise ValueError('GLS outcome must be finite and align with design')
    yscale=float(np.max(np.abs(y)))
    if not yscale:
        out['reason']='no_numerically_resolved_full_model_residual_variation'
        return out
    z=linalg.solve_triangular(factor['L'],y/yscale,lower=True,check_finite=False)
    U=factor['U'];uy=U.T@z;residual=z-U@uy
    residual_norm=float(linalg.norm(residual));ynorm=float(linalg.norm(z))
    if not np.isfinite([residual_norm,ynorm]).all() or residual_norm<=64*np.finfo(float).eps*max(np.shape(design))*ynorm:
        out['reason']='no_numerically_resolved_full_model_residual_variation'
        return out
    sigma=residual_norm/math.sqrt(df);critical=float(stats.t.isf((1-float(mass))/2,df))
    log_response=math.log(response_scale)+math.log(yscale)
    noise_log=math.log(sigma)+log_response-.5*math.log(factor['public']['covariance_normalization_scale'])
    out['log_residual_variance']=2*noise_log
    try:out['residual_standard_deviation']=_physical(1.,noise_log)
    except ValueError:out['residual_standard_deviation']=None
    try:out['residual_variance']=_physical(1.,2*noise_log)
    except ValueError:out['residual_variance']=None
    for i,g in enumerate(geometries):
        if not g['estimable']:continue
        if g['zero_contrast']:
            out['rows'].append({'contrast_index':i,'mean':0.,'standard_error':0.,'lower':0.,'upper':0.,'df':df})
            diagnostics[i]['status']='available_zero_contrast';continue
        weights=g['projected']/factor['s']
        mean=float(weights@uy);se=sigma*float(linalg.norm(weights))
        log_scale=log_response+g['log_scale']
        try:
            values=[_physical(v,log_scale) for v in (mean,se,mean-critical*se,mean+critical*se)]
            if values[1]<=0 or not values[2]<values[3]:
                raise ValueError('Interval width is not resolved in physical units')
        except (ValueError,OverflowError):
            diagnostics[i]['status']='original_unit_interval_numerically_unresolved';continue
        out['rows'].append({'contrast_index':i,'mean':values[0],'standard_error':values[1],
                           'lower':values[2],'upper':values[3],'confidence_level':float(mass),'df':df})
        diagnostics[i]['status']='available'
    out['available_target_n']=len(out['rows'])
    out['target_availability']='all' if len(out['rows'])==len(specs) else 'subset' if out['rows'] else 'none'
    out['status']='available' if out['rows'] else 'not_available'
    out['reason']='estimable_contrast_intervals_computed' if out['rows'] else 'no_estimable_contrast_with_resolved_interval'
    return out
