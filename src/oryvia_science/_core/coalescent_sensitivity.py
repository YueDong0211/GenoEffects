"""Analytic follow-up diagnostics for fixed two-deme coalescent candidates.

No demographic fit, MCMC or Fisher-information estimate is performed.
The same finite neutral model as coalescent_laplace.py is differentiated. Boundary
zero migrations receive absolute one-sided sensitivities, never a log(0) column.
"""
from __future__ import annotations
import copy
import json
import math
from pathlib import Path
import sys
import numpy as np
from scipy import linalg

import coalescent_laplace as FORWARD

PARAMETERS=(*FORWARD.RATE_KEYS,'mutation_rate_per_base')
PAIRS=('AA','AB','BB')
EPS=np.finfo(float).eps
RATE_DQ=(np.diag([-1.,0.,0.]),np.diag([0.,0.,-1.]),
         np.array([[-2.,2.,0.],[0.,-1.,1.],[0.,0.,0.]]),
         np.array([[0.,0.,0.],[1.,-1.,0.],[0.,2.,-2.]]),np.zeros((3,3)))
ABSORPTION_DQ=np.array([[1.,0.,0.],[0.,0.,1.],[0.,0.,0.],[0.,0.,0.],[0.,0.,0.]])


def _signed_exp_product(logp,value,extra_log=0.):
    if value is None:return None
    if value==0:return 0.
    logabs=logp+math.log(abs(value))+extra_log
    if logabs>math.log(np.finfo(float).max):return None
    return math.copysign(math.exp(logabs),value)


def _ratio_or_none(value,denominator):
    return _signed_exp_product(-math.log(denominator),value)


def _finite_json(value):
    if isinstance(value,dict):return {k:_finite_json(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [_finite_json(v) for v in value]
    if isinstance(value,np.ndarray):return _finite_json(value.tolist())
    if isinstance(value,np.generic):return _finite_json(value.item())
    if isinstance(value,float) and not math.isfinite(value):return None
    return value


def _boundary_absolute_derivatives(Q,q,dA,scale,lam,initial,indices,maximum_count):
    """Full-state right derivatives at zero migrations, in signed-log form.

    Their relative scores may diverge while a rare count probability underflows;
    keeping these separate prevents them destroying active reachable-state scores.
    """
    if not indices:return {}
    B=(lam/scale)*np.eye(3)-Q/scale
    condition=float(np.linalg.cond(B))
    if not math.isfinite(condition) or condition*64*EPS>=1:
        raise ValueError('boundary_full_resolvent_numerically_unresolved')
    factor=linalg.lu_factor(B,check_finite=True)
    solve=lambda rhs:linalg.lu_solve(factor,rhs)
    v=solve(q/scale)
    D=np.column_stack([solve(-(dA[j]/scale)@v) for j in indices])
    normalizer=max(float(np.max(np.abs(v))),float(np.max(np.abs(D))))
    v/=normalizer;D/=normalizer;logscale=math.log(normalizer);rows=[]
    for k in range(maximum_count+1):
        entry={}
        for local,j in enumerate(indices):
            derivative=float(D[initial,local]);sign=float(np.sign(derivative))
            if derivative==0 and v[initial]==0:
                entry[j]={'derivative':None,'sign':None,'log_absolute_derivative':None,
                          'derivative_underflow':None,'status':'unavailable_initial_component_underflow'}
                continue
            logabs=logscale+math.log(abs(derivative)) if derivative else None
            value=sign*math.exp(logabs) if logabs is not None else 0.
            entry[j]={'derivative':value,'sign':sign,'log_absolute_derivative':logabs,
                      'derivative_underflow':bool(logabs is not None and value==0.),'status':'complete'}
        rows.append(entry)
        if k==maximum_count:break
        old_v=v.copy();old_D=D.copy();v=solve(old_v)
        D=np.column_stack([solve(old_D[:,local]-(dA[j]/scale)@v) for local,j in enumerate(indices)])
        normalizer=max(float(np.max(np.abs(v))),float(np.max(np.abs(D))))
        if normalizer<=0 or not np.isfinite(v).all() or not np.isfinite(D).all():raise ValueError('boundary_derivative_numerically_unresolved')
        v/=normalizer;D/=normalizer;logscale+=math.log(lam)-math.log(scale)+math.log(normalizer)
    return rows


def count_sensitivity(model,pair_type,callable_length,mutation_rate_per_base,maximum_count,observation_model='complete_blocks'):
    """Differentiate p(k) for k=0..maximum_count using linear solves only.

    Rescaling is a numerical preconditioner at the evaluation point. Stored D is
    the derivative of the physical vector divided by its recorded scale, not the
    derivative of a normalised-vector function. No derivative of max() is taken.
    """
    if pair_type not in PAIRS:raise ValueError('unknown initial pair')
    if observation_model not in ('complete_blocks','zero_truncated_blocks'):raise ValueError('unknown observation model')
    if type(callable_length) is not int or callable_length<=0:raise ValueError('positive callable length required')
    if type(maximum_count) is not int or not 0<=maximum_count<=10000:raise ValueError('bounded count grid required')
    theta=np.array([model[k] for k in FORWARD.RATE_KEYS]+[mutation_rate_per_base],float)
    if not np.isfinite(theta).all() or (theta<0).any() or (theta[:2]<=0).any():raise ValueError('invalid finite rates')
    if theta[-1]==0:raise ValueError('zero_mutation_clock_log_chart_undefined')
    # Reject an observed initial pair that does not coalesce almost surely. The
    # full 3-state A is nevertheless used for derivatives at zero-migration faces.
    _,_,initial,reached=FORWARD._reachable_system(model,pair_type)
    ca,cb,ab,ba,mu=theta
    Q=np.array([[-ca-2*ab,2*ab,0.],[ba,-ab-ba,ab],[0.,2*ba,-cb-2*ba]])
    q=np.array([ca,0.,cb])
    lam=2*mu*callable_length
    if not math.isfinite(lam):raise ValueError('mutation block rate is not finite')
    dlam=np.array([0.,0.,0.,0.,2.*callable_length])
    dA=np.stack([dlam[j]*np.eye(3)-RATE_DQ[j] for j in range(5)])
    scale=max(lam,float(np.max(np.abs(Q))),float(np.max(q)))
    boundaries=[j for j,t in enumerate(theta) if t==0]
    boundary_condition=float(np.linalg.cond((lam/scale)*np.eye(3)-Q/scale)) if boundaries else None
    try:
        boundary=_boundary_absolute_derivatives(Q,q,dA,scale,lam,PAIRS.index(pair_type),boundaries,maximum_count)
    except (ValueError,linalg.LinAlgError) as exc:
        boundary=[{j:{'derivative':None,'sign':None,'log_absolute_derivative':None,'derivative_underflow':None,
                       'status':'unavailable_boundary_full_resolvent','reason':str(exc)} for j in boundaries} for _ in range(maximum_count+1)]
    Q=Q[np.ix_(reached,reached)];q=q[reached]
    dA=np.stack([matrix[np.ix_(reached,reached)] for matrix in dA])
    dq=ABSORPTION_DQ[:,reached]
    B=(lam/scale)*np.eye(len(reached))-Q/scale
    condition=float(np.linalg.cond(B))
    if not math.isfinite(condition) or condition*64*EPS>=1:
        raise ValueError('resolvent_numerically_unresolved')
    factor=linalg.lu_factor(B,check_finite=True)
    solve=lambda rhs:linalg.lu_solve(factor,rhs)
    v=solve(q/scale)
    if not np.isfinite(v).all() or (v<0).any():raise ValueError('nonpositive or nonfinite forward vector')
    dAlog=np.stack([theta[j]*dA[j] for j in range(5)])
    D=np.column_stack([solve(theta[j]*dq[j]/scale-(dAlog[j]/scale)@v) if theta[j]>0 else np.zeros(len(v)) for j in range(5)])
    g=solve(np.ones(len(v)))
    logselection=math.log(lam)-math.log(scale)+math.log(float(g[initial]))
    if logselection>256*EPS:raise ValueError('selection_probability_exceeds_one')
    logselection=min(0.,logselection)
    selection_scores=[]
    for j in range(5):
        H=solve(-(dAlog[j]/scale)@g)
        selection_scores.append(float((1. if j==4 else 0.)+H[initial]/g[initial]) if theta[j]>0 else None)
    normalizer=float(np.max(v))
    if normalizer<=0:raise ValueError('zero forward vector')
    v/=normalizer;D/=normalizer;logscale=math.log(normalizer)
    rows=[];maximum_backward_error=0.
    for k in range(maximum_count+1):
        if v[initial]<=0:raise ValueError('zero_probability_score_undefined')
        logp=logscale+math.log(v[initial]);p=math.exp(logp)
        log_score=[float(D[initial,j]/v[initial]) if theta[j]>0 else None for j in range(5)]
        absolute_score=np.array([_ratio_or_none(log_score[j],theta[j]) if theta[j]>0 else math.nan for j in range(5)],dtype=object)
        absolute_jacobian=[_signed_exp_product(logp,log_score[j],-math.log(theta[j])) if theta[j]>0 else None for j in range(5)]
        boundary_rows={PARAMETERS[j]:entry for j,entry in boundary[k].items()} if boundaries else {}
        for j in boundaries:
            entry=boundary[k][j];absolute_jacobian[j]=entry['derivative']
            if entry['status']!='complete':
                absolute_score[j]=math.nan
                continue
            relative_logabs=entry['log_absolute_derivative']-logp if entry['sign'] else None
            absolute_score[j]=entry['sign']*math.exp(relative_logabs) if relative_logabs is not None and relative_logabs<=math.log(np.finfo(float).max) else 0. if not entry['sign'] else math.nan
        log_jacobian=[p*x if x is not None else None for x in log_score]
        rows.append({'mutation_count':k,'probability':p,'log_probability':logp,
            'probability_underflow':bool(p==0.),'absolute_parameter_score':_finite_json(absolute_score),
            'probability_jacobian_parameters':absolute_jacobian,
            'zero_migration_right_derivative_details':boundary_rows,
            'score_log_parameters':log_score,'probability_jacobian_log_parameters':log_jacobian,
            'log_jacobian_underflow':any(p*x==0 and x!=0 for x in log_score if x is not None)})
        if k==maximum_count:break
        old_v=v.copy();old_D=D.copy()
        v=solve(old_v)
        D=np.column_stack([solve(old_D[:,j]-(dAlog[j]/scale)@v)+(v if j==4 else 0.) if theta[j]>0 else np.zeros(len(v)) for j in range(5)])
        rhs=old_v
        denom=np.linalg.norm(B)*np.linalg.norm(v)+np.linalg.norm(rhs)
        if denom:maximum_backward_error=max(maximum_backward_error,float(np.linalg.norm(B@v-rhs)/denom))
        normalizer=float(np.max(v))
        if normalizer<=0 or not np.isfinite(v).all() or not np.isfinite(D).all():
            raise ValueError('sensitivity_recurrence_numerically_unresolved')
        v/=normalizer;D/=normalizer;logscale+=math.log(lam)-math.log(scale)+math.log(normalizer)
    selection={'log_probability':logselection,'probability':math.exp(logselection),
               'probability_underflow':math.exp(logselection)==0.,'score_log_parameters':selection_scores,
               'method':'lambda * alpha * inverse(lambda I - Q) * 1; no subtraction of rounded P0'}
    if observation_model=='zero_truncated_blocks':
        zero=rows[0]
        for row in rows:
            raw_logp=row['log_probability'];raw_absolute=row['absolute_parameter_score']
            row['unconditional_log_probability']=raw_logp
            if row['mutation_count']==0:
                row.update(probability=0.,log_probability=None,score_log_parameters=[None]*5,
                           probability_jacobian_log_parameters=[None]*5,probability_jacobian_parameters=[None]*5,
                           absolute_parameter_score=[None]*5,excluded_by_observation_model=True)
                continue
            conditional_logp=raw_logp-logselection
            if conditional_logp>256*EPS*max(1.,abs(raw_logp),abs(logselection)):
                raise ValueError('conditional_probability_exceeds_one')
            conditional_logp=min(0.,conditional_logp);conditional_p=math.exp(conditional_logp)
            pairs=[(row['score_log_parameters'][j],selection_scores[j]) if theta[j]>0 else (None,None) for j in range(5)]
            unresolved=[j for j,(a,b) in enumerate(pairs) if a is not None and abs(a)+abs(b)>0 and abs(a-b)<=64*EPS*(abs(a)+abs(b))]
            scores=[a-b if a is not None and j not in unresolved else None for j,(a,b) in enumerate(pairs)]
            absolute=[_ratio_or_none(scores[j],theta[j]) if scores[j] is not None else None for j in range(5)]
            for j in boundaries:
                detail=zero['zero_migration_right_derivative_details'][PARAMETERS[j]]
                selection_absolute=-_signed_exp_product(-logselection,detail['sign'],detail['log_absolute_derivative']) if detail['status']=='complete' and detail['sign'] else 0. if detail['status']=='complete' else None
                absolute[j]=raw_absolute[j]-selection_absolute if raw_absolute[j] is not None and selection_absolute is not None else None
            row.update(log_probability=conditional_logp,probability=conditional_p,probability_underflow=conditional_p==0.,
                       score_log_parameters=scores,absolute_parameter_score=absolute,
                       probability_jacobian_log_parameters=[conditional_p*x if x is not None else None for x in scores],
                       probability_jacobian_parameters=[_signed_exp_product(conditional_logp,x) if x is not None else None for x in absolute],
                       log_jacobian_underflow=any(conditional_p*x==0 and x!=0 for x in scores if x is not None),
                       unresolved_conditional_score_parameters=[PARAMETERS[j] for j in unresolved],
                       score_numeric_status='unavailable_subtractive_cancellation' if unresolved else 'complete')
    return {'rows':rows,'parameters':list(PARAMETERS),'parameter_values':theta.tolist(),
        'observation_model':observation_model,'selection_probability':selection,
        'active_log_parameter_indices':[j for j,t in enumerate(theta) if t>0],
        'zero_rate_boundary_parameters':[PARAMETERS[j] for j,t in enumerate(theta) if t==0],
        'absolute_boundary_derivative_scope':'Right derivative at a zero migration, with the full three-state resolvent; log derivative is undefined and is not replaced with zero.',
        'numeric':{'resolvent_condition':condition,'condition_times_epsilon':condition*EPS,
                   'boundary_full_resolvent_condition':boundary_condition,
                   'maximum_forward_backward_error':maximum_backward_error,
                   'resolvent_rejection':'64 * binary64 epsilon * condition >= 1',
                   'normalization':'Pointwise common scale for vectors and their physical derivatives; not differentiated as a model parameter.'}}


def count_tail_sensitivity(model,pair_type,callable_length,mu,maximum_count,observation_model,selection):
    """Compute P(K>maximum_count) and active log derivatives by scaled solves.

    The survivor formula is alpha (lambda A^-1)^(K+1) 1. A small positive
    tail is never replaced by 1 minus a sum rounded to one.
    """
    theta=np.array([model[k] for k in FORWARD.RATE_KEYS]+[mu],float)
    Q,q,initial,reached=FORWARD._reachable_system(model,pair_type)
    lam=2*mu*callable_length;scale=max(lam,float(np.max(np.abs(Q))),float(np.max(q)))
    B=(lam/scale)*np.eye(len(Q))-Q/scale
    condition=float(np.linalg.cond(B))
    if not math.isfinite(condition) or condition*64*EPS>=1:raise ValueError('tail_resolvent_numerically_unresolved')
    factor=linalg.lu_factor(B);solve=lambda rhs:linalg.lu_solve(factor,rhs)
    dlam=np.array([0.,0.,0.,0.,2.*callable_length])
    full=np.stack([theta[j]*(dlam[j]*np.eye(3)-RATE_DQ[j]) for j in range(5)])
    dAlog=full[:,reached,:][:,:,reached]
    v=np.ones(len(Q));D=np.zeros((len(Q),5));logscale=0.
    for _ in range(maximum_count+1):
        old_v=v.copy();old_D=D.copy();v=solve(old_v)
        D=np.column_stack([solve(old_D[:,j]-(dAlog[j]/scale)@v)+(v if j==4 else 0.) if theta[j]>0 else np.zeros(len(v)) for j in range(5)])
        norm=float(np.max(v))
        if norm<=0 or not np.isfinite(v).all() or not np.isfinite(D).all():raise ValueError('tail_sensitivity_numerically_unresolved')
        v/=norm;D/=norm;logscale+=math.log(lam)-math.log(scale)+math.log(norm)
    if v[initial]<=0:raise ValueError('tail_initial_component_underflow')
    logp=logscale+math.log(v[initial]);scores=[float(D[initial,j]/v[initial]) if theta[j]>0 else None for j in range(5)]
    if observation_model=='zero_truncated_blocks':
        logp-=selection['log_probability']
        scores=[x-selection['score_log_parameters'][j] if x is not None else None for j,x in enumerate(scores)]
    if logp>512*EPS*max(1.,abs(logscale)):raise ValueError('tail_probability_exceeds_one')
    logp=min(0.,logp);p=math.exp(logp)
    return {'count_bin':'>'+str(maximum_count),'probability':p,'log_probability':logp,
      'probability_underflow':p==0.,'score_log_parameters':scores,
      'probability_jacobian_log_parameters':[_signed_exp_product(logp,x) for x in scores],
      'probability_jacobian_parameters':[_signed_exp_product(logp,x,-math.log(theta[j])) if x is not None else None for j,x in enumerate(scores)],
      'log_jacobian_underflow':any(_signed_exp_product(logp,x)==0 and x!=0 for x in scores if x is not None),
      'tail_method':'Scaled survival resolvent action, not subtraction from one',
      'boundary_absolute_tail_derivative_status':'not_calculated; boundary log coordinates remain undefined' if any(theta==0) else 'not_applicable'}


def _rank(J,relative_tolerance=None):
    J=np.asarray(J,float)
    # Only the right singular vectors and singular values are needed. A full
    # left basis would allocate row_n squared storage for many count bins.
    _,s,Vt=np.linalg.svd(J,full_matrices=False)
    default=max(J.shape)*EPS
    rtol=default if relative_tolerance is None else float(relative_tolerance)
    if not math.isfinite(rtol) or not EPS<=rtol<1:raise ValueError('rank tolerance must be in [epsilon,1)')
    cutoff=rtol*float(s[0]) if len(s) else 0.
    rank=int(np.sum(s>cutoff))
    return {'numerical_rank':rank,'column_n':J.shape[1],'row_n':J.shape[0],
        'singular_values':s.tolist(),'relative_singular_values':(s/s[0]).tolist() if len(s) and s[0]>0 else [0.]*len(s),
        'relative_rank_tolerance':rtol,'absolute_singular_value_cutoff':cutoff,
        'tolerance_origin':'max(matrix dimensions) * binary64 epsilon' if relative_tolerance is None else 'Explicit numerical sensitivity setting; not a biological threshold',
        'right_singular_vectors':Vt.tolist(),'right_singular_basis_complete':J.shape[0]>=J.shape[1],
        'tolerance_sensitivity':[{'relative_tolerance':t,'numerical_rank':int(np.sum(s>t*s[0])) if len(s) else 0} for t in [1e-12,1e-10,1e-8]],
        'interpretation':'Numerical first-order distinguishability of the finite probability map at this candidate and declared design; not global identification, a statistical test, an observed/expected Fisher matrix, or an estimation uncertainty interval.'}


def design_sensitivity(model,design,mutation_rate_per_base,*,clock_fixed,relative_rank_tolerance=None,observation_model='complete_blocks',curve_cache=None):
    """Finite count-bin probability Jacobian, preserving the >K tail as a bin."""
    if type(clock_fixed) is not bool:raise ValueError('clock_fixed must be explicitly Boolean')
    if not isinstance(design,list) or not design:raise ValueError('nonempty declared measurement design required')
    rows=[];diagnostics=[];seen=set();active=None
    for item in design:
        if set(item)!={'pair_type','callable_length','maximum_count'}:raise ValueError('design keys do not match')
        key=(item['pair_type'],item['callable_length'])
        if key in seen:raise ValueError('duplicate design pair and length')
        seen.add(key)
        out=curve_cache[key] if curve_cache is not None else count_sensitivity(model,item['pair_type'],item['callable_length'],mutation_rate_per_base,item['maximum_count'],observation_model)
        active=out['active_log_parameter_indices'];diagnostics.append({'design':copy.deepcopy(item),**out['numeric']})
        values=[r for r in out['rows'] if r['mutation_count']<=item['maximum_count'] and not r.get('excluded_by_observation_model')]
        for row in values:
            rows.append({'pair_type':item['pair_type'],'callable_length':item['callable_length'],'count_bin':str(row['mutation_count']),**row})
        tail=count_tail_sensitivity(model,item['pair_type'],item['callable_length'],mutation_rate_per_base,item['maximum_count'],observation_model,out['selection_probability'])
        total=math.fsum([r['probability'] for r in values]+[tail['probability']])
        if abs(total-1.)>1024*EPS*max(1,len(values)):raise ValueError('count and tail probability normalization unresolved')
        rows.append({'pair_type':item['pair_type'],'callable_length':item['callable_length'],**tail})
    columns=[j for j in active if not(clock_fixed and j==4)]
    J=np.array([[r['probability_jacobian_log_parameters'][j] for j in columns] for r in rows])
    underflow=any(r.get('log_jacobian_underflow') for r in rows)
    unresolved=any(r['probability_jacobian_log_parameters'][j] is None for r in rows for j in columns)
    rank=({'status':'unavailable_probability_jacobian_underflow' if underflow else 'unavailable_score_cancellation','numerical_rank':None,
           'unavailable_reasons':(['probability_jacobian_underflow'] if underflow else [])+(['conditional_score_cancellation'] if unresolved else []),
           'interpretation':'At least one probability derivative is below the floating-point range or a conditional-score subtraction is unresolved. A rank of zero is not inferred.'}
          if underflow or unresolved else {'status':'complete',**_rank(J,relative_rank_tolerance)})
    if len(active)==5 and not unresolved:
        freeJ=np.array([r['probability_jacobian_log_parameters'] for r in rows])
        common_scale_error=float(np.max(np.abs(freeJ@np.ones(5))))
    else:common_scale_error=None
    return {'status':'complete','clock_fixed':clock_fixed,'observation_model':observation_model,'columns':[PARAMETERS[j] for j in columns],
        'rows':rows,'probability_jacobian_log_parameters':J.tolist(),'rank_diagnostic':rank,
        'common_five_rate_scale_null_max_absolute_error':common_scale_error,
        'zero_rate_boundary_parameters':[PARAMETERS[j] for j in range(5) if j not in active],
        'missing_log_columns_are_not_rank_zero_evidence':True,'design_diagnostics':diagnostics,
        'rank_scope':'Interior full column rank of an exact smooth finite measurement map would be a sufficient local-injectivity condition by an invertible minor. Floating-point rank is a diagnostic; deficiency at one point alone need not establish structural non-identifiability. Exact common-rate scale invariance is separately derived.'}


def evaluate_family(payload,design,*,clock_fixed,relative_rank_tolerance=None,fixed_clock_source=None):
    """Keep every fixed candidate, including failures; never normalize a subset."""
    FORWARD.validate_input(payload)
    if clock_fixed and (not isinstance(fixed_clock_source,str) or not fixed_clock_source.strip()):
        raise ValueError('external fixed-clock source is required')
    observation_model=payload.get('observation_model','complete_blocks')
    planned={}
    for block in payload['blocks']:
        key=(block['pair_type'],block['callable_length']);planned[key]=max(planned.get(key,0),block['mutation_count'])
    for item in design:
        key=(item['pair_type'],item['callable_length']);planned[key]=max(planned.get(key,0),item['maximum_count'])
    rows=[]
    for candidate in payload['models']:
        try:
            cache={key:count_sensitivity(candidate,key[0],key[1],payload['mutation_rate_per_base'],count,observation_model) for key,count in planned.items()}
            value=design_sensitivity(candidate,design,payload['mutation_rate_per_base'],clock_fixed=clock_fixed,relative_rank_tolerance=relative_rank_tolerance,observation_model=observation_model,curve_cache=cache)
            observed=[]
            for block in payload['blocks']:
                out=cache[block['pair_type'],block['callable_length']]
                row=out['rows'][block['mutation_count']]
                observed.append({'block_id':block['block_id'],'log_probability':row['log_probability'],'score_log_parameters':row['score_log_parameters']})
            active=[j for j in range(5) if j in out['active_log_parameter_indices'] and not(clock_fixed and j==4)]
            unresolved=any(r['score_log_parameters'][j] is None for r in observed for j in active)
            value.update(model_id=candidate['model_id'],observed_block_n=len(observed),
                working_log_score=math.fsum(r['log_probability'] for r in observed),
                working_log_score_gradient={PARAMETERS[j]:math.fsum(r['score_log_parameters'][j] for r in observed) if all(r['score_log_parameters'][j] is not None for r in observed) else None for j in active},
                working_gradient_status='partial_subtractive_cancellation' if unresolved else 'complete',
                observed_block_scores=observed)
            if unresolved or value['rank_diagnostic'].get('status')!='complete':value['status']='partial'
        except (ValueError,OverflowError,FloatingPointError,linalg.LinAlgError) as exc:
            value={'model_id':candidate['model_id'],'status':'unavailable','reason':str(exc),
                   'planned_block_n':len(payload['blocks']),'working_log_score':None,'working_log_score_gradient':None}
        rows.append(value)
    observed_pairs=sorted({b['pair_type'] for b in payload['blocks']})
    return _finite_json({'schema':'oryvia.coalescent_sensitivity.v1','status':'complete' if all(r['status']=='complete' for r in rows) else 'partial',
        'planned_model_n':len(payload['models']),'available_model_n':sum(r['status']=='complete' for r in rows),
        'forward_score_model_n':sum(r.get('working_log_score') is not None for r in rows),
        'all_declared_model_ids_retained':[r['model_id'] for r in rows],'models':rows,
        'probability_or_posterior_over_successful_candidates':None,'model_prior_reestimated':False,
        'clock_fixed':clock_fixed,'fixed_clock_source':fixed_clock_source,'clock_mode':'external_fixed' if clock_fixed else 'joint_free',
        'observation_model':observation_model,'selection_source':payload.get('selection_source'),
        'observed_pairs':observed_pairs,'design_is_not_additional_observed_data':True,
        'AB_only_global_label_exchange_ambiguity':observed_pairs==['AB'],
        'global_label_exchange_warning':'AB-only counts are unchanged by simultaneously swapping A/B coalescence and backward-migration labels, even if the local numerical Jacobian has full four-column rank.' if observed_pairs==['AB'] else None,
        'parameter_fitting':False,'MCMC':False,
        'sampling_interpretation':('Conditional K>0 working-model score unless independent callable neutral blocks selected exactly by K>0 and all other declared assumptions hold' if payload.get('observation_model','complete_blocks')=='zero_truncated_blocks' else 'Unascertained-block working-model score unless independent callable neutral complete blocks and all other declared assumptions hold'),
        'scope':'Follow-up sensitivity of supplied fixed candidates; no estimator, MCMC, Fisher-information calculation or global-identification certificate.'})


def _native_entry():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--payload',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--clock-fixed',action='store_true')
    args=parser.parse_args()
    from numeric_json import loads as load_scientific_json
    wrapper=load_scientific_json(args.payload.read_text(encoding='utf-8'))
    result=evaluate_family(wrapper['payload'],wrapper['design'],clock_fixed=args.clock_fixed)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(result['status'],str(args.output))
