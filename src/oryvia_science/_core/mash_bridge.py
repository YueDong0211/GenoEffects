"""Native multivariate mashr fitting and exact Gaussian-mixture marginal recovery."""
from __future__ import annotations
import json, math, os, shutil, subprocess
from pathlib import Path
from numbers import Real
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import log_ndtr, logsumexp, ndtr
from engine import _posterior_probability_fields
from platform_runtime import find_executable, r_library, r_library_code, r_environment, run_bounded
from posterior_numeric import (gaussian_mixture_log_tail, gaussian_mixture_mean_sd, gaussian_mixture_tail_quantile,
                               mixture_log_weights, normal_central_band, normal_standardized_difference)

HERE=Path(__file__).resolve().parent
RUNTIME_ROOT=None  # Optional explicit native-resource root; source adapter remains HERE.
R_LIBRARY=r_library(HERE)

def find_rscript():
    return find_executable('Rscript','HAP_RSCRIPT','runtime/R/bin/Rscript.exe',RUNTIME_ROOT or HERE)

def availability():
    exe=find_rscript()
    if not exe:return {'available':False,'reason':'Rscript not found','rscript':None}
    resources=Path(RUNTIME_ROOT or HERE);library=r_library(resources)
    code=r_library_code(resources)+'oryvia_require("mashr"); oryvia_require("jsonlite"); cat("ORYVIA_MASHR=",as.character(packageVersion("mashr")),sep="")'
    try:
        p=run_bounded([exe,'--vanilla','-e',code],capture_output=True,text=True,timeout=30,encoding='utf-8',errors='replace',creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0,env=r_environment(resources))
        available=p.returncode==0 and 'ORYVIA_MASHR=' in p.stdout
        return {'available':available,'rscript':exe,'mashr':p.stdout.split('ORYVIA_MASHR=')[-1].strip() if available else None,'library':str(library),'reason':p.stderr.strip() if not available else ''}
    except Exception as e:return {'available':False,'rscript':exe,'reason':str(e)}

detect_r_info=availability
_UNSPECIFIED_DELTA=object()

def _normalized_mixture_parameters(w,mu,sd):
    w,mu,sd=map(lambda a:np.asarray(a,dtype=float),(w,mu,sd))
    if w.ndim!=1 or mu.shape!=w.shape or sd.shape!=w.shape or not len(w) or not all(np.isfinite(a).all() for a in (w,mu,sd)) or np.any(w<0) or np.any(sd<0) or not np.any(w>0):
        raise ValueError('Finite, aligned Gaussian-mixture parameters and positive total weight are required')
    # Scaling first avoids overflowing the sum of finite positive weights.
    scaled=w/float(np.max(w))
    return scaled/math.fsum(scaled),mu,sd


def _event_probability(w,event):
    """Same-mass event ratio; no clipping or rounded-one CDF subtraction."""
    event=np.asarray(event,dtype=float)
    if event.shape!=w.shape or not np.isfinite(event).all() or np.any(event<0) or np.any(event>1):
        raise ArithmeticError('Mixture component event probabilities must lie in [0,1]')
    return math.fsum(w*event)/math.fsum(w)


def _mixture_tail(value,w,mu,sd,*,upper=False,inclusive=True,log_weights=None):
    logp=gaussian_mixture_log_tail(value,w,mu,sd,upper=upper,inclusive=inclusive,log_weights=log_weights)
    if logp < math.log(np.finfo(float).tiny):
        return logp,math.exp(logp)
    # At ordinary magnitudes direct component tails avoid the rounding of a
    # log/exp round trip, particularly for very precise sign probabilities.
    event=((mu>=value if inclusive else mu>value) if upper else
           (mu<=value if inclusive else mu<value)).astype(float)
    nz=sd>0
    z=normal_standardized_difference(value,mu[nz],sd[nz])
    argument=-z if upper else z
    continuous=ndtr(argument)
    tiny=continuous<np.finfo(float).tiny
    continuous[tiny]=np.exp(log_ndtr(argument[tiny]))
    event[nz]=continuous
    return logp,_event_probability(w,event)


def practical_effect_probabilities(w,mu,sd,delta,*,log_weights=None):
    """Three disjoint events for an explicitly chosen original-effect-unit delta.

    The coordinate is exactly that of mu (favorable B in the mash adapter).
    No threshold, prior, Bayes factor or binary decision is learned here.
    """
    if isinstance(delta,(bool,np.bool_)) or not isinstance(delta,Real) or not np.isfinite(delta) or delta<0:
        raise ValueError('An explicit finite nonnegative effect-unit threshold is required')
    w,mu,sd=_normalized_mixture_parameters(w,mu,sd)
    continuous=sd>0
    _,above=_mixture_tail(delta,w,mu,sd,upper=True,inclusive=False,log_weights=log_weights)
    _,below=_mixture_tail(-delta,w,mu,sd,inclusive=False,log_weights=log_weights)
    band=normal_central_band(mu[continuous],sd[continuous],delta)
    within_event=((mu>=-delta)&(mu<=delta)).astype(float);within_event[continuous]=band
    within=_event_probability(w,within_event)
    return {'delta':float(delta),'threshold_source':'explicit_user_setting',
            'effect_unit':'same_as_input_effect','effect_coordinate':'same_signed_coordinate_as_input_mixture',
            'prob_above_delta':above,'prob_below_negative_delta':below,'prob_within_delta':within,
            'events':'effect>delta; effect<-delta; -delta<=effect<=delta',
            'interpretation':'practical_range' if delta>0 else 'direction_only_point_null',
            'scope':'conditional_on_the_saved_fitted_mixture; not_a_Bayes_factor_or_automatic_decision'}


def mixture_summary(w,mu,sd,delta=_UNSPECIFIED_DELTA,credible_mass=.90,*,practical_effect_confirmed=False,
                    log_weights=None,component_support=None):
    if type(practical_effect_confirmed) is not bool:
        raise ValueError('practical_effect_confirmed must be Boolean')
    if delta is _UNSPECIFIED_DELTA:
        if practical_effect_confirmed:
            raise ValueError('A confirmed practical-effect summary requires an explicit delta')
        delta=0.
    w,mu,sd=_normalized_mixture_parameters(w,mu,sd)
    if not np.isfinite(delta) or not .5<float(credible_mass)<1:
        raise ValueError('Finite threshold and interval mass in (0.5,1) are required')
    nz=sd>0
    logw=mixture_log_weights(w,log_weights)
    active=np.isfinite(logw) if component_support is None else np.asarray(component_support,dtype=bool)
    if active.shape!=w.shape or np.any(np.isfinite(logw)&~active):
        raise ValueError('Component support must include every positive-weight component')
    def tail_at(value,*,upper=False,inclusive=True):
        return _mixture_tail(value,w,mu,sd,upper=upper,inclusive=inclusive,log_weights=logw)
    mean,posterior_sd=gaussian_mixture_mean_sd(w,mu,sd)
    atom=(~nz)&(mu==0)
    risk=tail_at(delta)
    benefit=tail_at(delta,upper=True,inclusive=False)
    le_zero=risk if delta==0 else tail_at(0.)
    ge_zero=tail_at(0.,upper=True)
    tail=(1-float(credible_mass))/2
    result={'benefit_mean':mean,'benefit_q05':gaussian_mixture_tail_quantile(w,mu,sd,tail),'benefit_q95':gaussian_mixture_tail_quantile(w,mu,sd,tail,upper=True),'credible_mass':credible_mass,'lower_probability':tail,'upper_probability':1-tail,'upper_tail_probability':tail,'posterior_sd':posterior_sd,
            'components':{'weights':w.tolist(),'means':mu.tolist(),'sds':sd.tolist()}}
    result.update(_posterior_probability_fields('risk',risk[0],np.any(active&(nz|(mu<=delta)))))
    result.update(_posterior_probability_fields('prob_benefit_gt_delta',benefit[0],
                                                np.any(active&(nz|(mu>delta)))))
    result.update(_posterior_probability_fields('lfsr',min(le_zero[0],ge_zero[0]),
                  np.any(active&(nz|(mu<=0))) and np.any(active&(nz|(mu>=0)))))
    result.update(risk=risk[1],prob_benefit_gt_delta=benefit[1],lfsr=min(le_zero[1],ge_zero[1]))
    result.update(_posterior_probability_fields('pointmass',min(0.,float(logsumexp(logw[atom]))),np.any(active&atom)))
    if np.any((w<np.finfo(float).tiny)&np.isfinite(logw)):
        result['components']['log_weights']=[float(v) if math.isfinite(v) else None for v in logw]
    if practical_effect_confirmed:
        result['practical_effect']=practical_effect_probabilities(w,mu,sd,delta,log_weights=logw)
    return result

def run_mash(beta_df,se_df,out_dir,trait_direction=None,config=None):
    """Return {'rows': [...], 'models': [...], 'receipt': {...}}; one record per estimable pair/model."""
    from mash_configuration import validate_config
    config=validate_config(config);direction=trait_direction or {};out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    if not beta_df.index.equals(se_df.index) or not beta_df.columns.equals(se_df.columns):raise ValueError('Effect and SE labels differ')
    from mash_effect_covariance import validate_effect_error_correlation
    supplied=validate_effect_error_correlation(config.get('effect_error_correlation'),beta_df.index,beta_df.columns)
    if supplied is not None and config.get('correlation_policy')=='common_v_approximation':
        raise ValueError('Supplied effect V cannot be combined with common_v_approximation')
    if 'df' in config or 'degrees_of_freedom' in config:
        raise ValueError('Native bridge uses Gaussian fixed-SE likelihood; finite df conversion/integration is not implemented')
    confirmed=config.get('practical_effect_confirmed',False)
    if type(confirmed) is not bool:raise ValueError('practical_effect_confirmed must be Boolean')
    if confirmed:
        deltas=config.get('deltas',{})
        if not isinstance(deltas,dict):raise ValueError('Explicit deltas must map trait identifiers to effect-unit thresholds')
        for trait in beta_df.columns:
            if trait not in deltas and 'delta' not in config:
                raise ValueError('A confirmed practical-effect summary requires an explicit existing delta for every trait')
            value=deltas.get(trait,config.get('delta'))
            if isinstance(value,(bool,np.bool_)) or not isinstance(value,Real) or not np.isfinite(value) or value<0:
                raise ValueError('Every confirmed delta must be finite, nonnegative and in its trait effect unit')
    beta_df.to_csv(out/'input_beta.tsv',sep='\t',index_label='Pattern');se_df.to_csv(out/'input_se.tsv',sep='\t',index_label='Pattern')
    native_config=dict(config)
    if supplied is not None:
        (out/'input_effect_error_correlation.json').write_text(json.dumps(supplied['input'],ensure_ascii=False,allow_nan=False),encoding='utf8')
        native_config.pop('effect_error_correlation')
        native_config['effect_error_correlation_file']='input_effect_error_correlation.json'
    (out/'config.json').write_text(json.dumps(native_config,ensure_ascii=False),encoding='utf-8')
    ready=availability()
    if not ready['available']:raise RuntimeError('Native mashr unavailable: '+str(ready))
    resources=Path(RUNTIME_ROOT or HERE)
    p=run_bounded([ready['rscript'],'--vanilla',str(HERE/'mash_adapter.R'),str(resources),str(out.resolve()),str((out/'config.json').resolve())],capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=int(config.get('timeout',7200)),creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0,env=r_environment(resources))
    (out/'native_mash.log').write_text(p.stdout+'\n'+p.stderr,encoding='utf-8')
    if p.returncode:raise RuntimeError('Native mashr fitting failed: '+p.stderr[-2500:])
    receipt=json.loads((out/'native_receipt.json').read_text());rows=[];checks=[]
    Y=beta_df.to_numpy(dtype=float);SE=se_df.to_numpy(dtype=float);ids=beta_df.index.astype(str).tolist();traits=beta_df.columns.astype(str).tolist()
    models=['SUPPLIED_V'] if supplied is not None else ['SIMPLE','EM']
    for model in models:
        f=json.loads((out/f'{model}_fit.json').read_text());prior=np.atleast_1d(f['weights']);U=np.array(f['covariances']);train={x:i for i,x in enumerate(f['training_ids'])}
        if supplied is not None:
            if f.get('V_pattern_ids')!=ids or f.get('traits')!=traits:raise ArithmeticError('Native effect V axis order differs from input')
            V_by_effect=np.asarray(f['V_by_effect'],dtype=float)
            if V_by_effect.shape!=supplied['tensor'].shape or not np.array_equal(V_by_effect,supplied['tensor']):
                raise ArithmeticError('Native effect V changed during array transfer')
        else:V=np.array(f['V'])
        if U.ndim==2:U=U[None,:,:]
        refmean=np.asarray(f['reference_mean']);refsd=np.asarray(f['reference_sd']);reflfsr=np.asarray(f['reference_lfsr']);errors=[]
        for i,pid in enumerate(ids):
            obs=np.flatnonzero(np.isfinite(Y[i])&np.isfinite(SE[i])&(SE[i]>0))
            if not len(obs):continue
            effect_V=V_by_effect[i] if supplied is not None else V
            y=Y[i,obs];sigma=effect_V[np.ix_(obs,obs)]*np.outer(SE[i,obs],SE[i,obs]);means=[];sds=[];lw=[]
            for k,cov in enumerate(U):
                c=cov[np.ix_(obs,obs)];total=sigma+c;fac=cho_factor(total,lower=True,check_finite=False)
                m=c@cho_solve(fac,y)
                # Equivalent to C-C(Sigma+C)^-1 C, without subtracting two
                # almost equal prior-scale matrices for a highly precise row.
                post=c@cho_solve(fac,sigma);dv=np.diag((post+post.T)/2)
                variance_scale=max(float(np.max(np.abs(np.diag(post)))),np.finfo(float).tiny)
                if np.min(dv)<-1e-8*variance_scale:raise ArithmeticError('Posterior variance reconstruction failed')
                means.append(m);sds.append(np.sqrt(np.maximum(dv,0)));lw.append(np.log(prior[k])-.5*(2*np.log(np.diag(fac[0])).sum()+y@cho_solve(fac,y)))
            logw=np.asarray(lw)-logsumexp(lw)
            w=np.exp(logw);means=np.array(means);sds=np.array(sds)
            for j,t in enumerate(obs):
                trait=traits[t];sign=direction.get(trait,1);sign=-1 if sign in ('lower',-1,'-1') else 1
                delta=float(config.get('deltas',{}).get(trait,config.get('delta',0)))
                summary=mixture_summary(w,means[:,j]*sign,sds[:,j],delta,config.get('credible_mass',.90),
                                        practical_effect_confirmed=confirmed,log_weights=logw,component_support=prior>0)
                rows.append({'Pattern':pid,'Trait':trait,'Model':model,**summary})
                if pid in train:
                    z=train[pid]
                    unit_scale=max(abs(Y[i,t]),SE[i,t],abs(refmean[z,t]),refsd[z,t],np.finfo(float).tiny)
                    errors.append([abs(summary['benefit_mean']*sign-refmean[z,t])/unit_scale,abs(summary['posterior_sd']-refsd[z,t])/unit_scale,abs(summary['lfsr']-reflfsr[z,t])])
        e=np.max(errors,axis=0).tolist() if errors else [0.,0.,0.]
        if max(e)>1e-5:raise ArithmeticError(f'Native mash replay mismatch {model}: {e}')
        checks.append({'model':model,'mean_sd_unit_relative_lfsr_absolute_errors':e,'error_metric':'mean/SD divided by max(abs(effect), SE, abs(native mean), native SD); lfsr absolute','checked_marginals':len(errors)})
    receipt['replay_checks']=checks;receipt['posterior_method']='Exact fitted-prior Gaussian mixture; point masses preserved; alpha=0'
    receipt['models']=models
    receipt['adapter_source']=str(HERE/'mash_adapter.R');receipt['native_resource_root']=str(resources)
    if supplied is not None:receipt['effect_error_correlation']=supplied['receipt']
    (out/'recovery_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    # Components are returned to the caller and retained in an explicit artifact.
    (out/'recovered_marginals.json').write_text(json.dumps(rows,ensure_ascii=False),encoding='utf-8')
    return {'rows':rows,'models':models,'receipt':receipt}
