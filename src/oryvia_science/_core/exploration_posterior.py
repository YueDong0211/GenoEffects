"""Exploratory summaries of fitted posterior mixtures; primary fits/ranks stay intact."""
from __future__ import annotations
import hashlib
import math
from collections import defaultdict
import numpy as np
from scipy.special import log_ndtr
from posterior_resolution import MarginalMixture
from posterior_numeric import gaussian_mixture_mean_sd, normal_standardized_difference
from exploration_numeric import mixture_positive_part, mixture_lower_tail_mean, mixture_strict_sf

def _plain(x):
    if isinstance(x,dict):return {str(k):_plain(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [_plain(v) for v in x]
    if isinstance(x,np.ndarray):return _plain(x.tolist())
    if isinstance(x,np.generic):return _plain(x.item())
    if isinstance(x,float) and not math.isfinite(x):return None
    return x

def _setting_number(config,key,default,*,integer=False):
    value=config.get(key,default)
    if (isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,float,np.integer,np.floating))
            or not np.isfinite(value) or integer and int(value)!=value):
        raise ValueError(key+' must be a finite '+('integer' if integer else 'number'))
    return int(value) if integer else float(value)

def _parts(c):
    w=np.asarray(c['weights'],float);m=np.asarray(c['means'],float);s=np.asarray(c['sds'],float)
    if not(w.ndim==m.ndim==s.ndim==1 and len(w)==len(m)==len(s) and len(w)>0):raise ValueError('Posterior component dimensions differ')
    if not(np.isfinite(w).all() and np.isfinite(m).all() and np.isfinite(s).all()) or (w<0).any() or (s<0).any():raise ValueError('Invalid posterior mixture')
    if not np.isclose(w.sum(),1,rtol=1e-8,atol=1e-10):raise ValueError('Posterior mixture weights do not sum to one')
    return w/w.sum(),m,s

def _cdf(x,w,m,s,strict=False):
    nz=s>0;x=np.asarray(x)
    scalar=x.ndim==0;z=np.atleast_1d(x).astype(float)
    out=np.exp(log_ndtr(normal_standardized_difference(z[:,None],m[nz],s[nz])))@w[nz]
    atom=m[~nz][None,:]<z[:,None] if strict else m[~nz][None,:]<=z[:,None]
    out=np.clip(out+atom@w[~nz],0.,1.)
    return float(out[0]) if scalar else out

def _quantile(q,w,m,s):
    return MarginalMixture({'weights':w,'means':m,'sds':s}).tail_quantile(q)

def _sf(x,w,m,s):
    """Strict upper mass, including atoms only above the target."""
    return mixture_strict_sf(x,w,m,s)

def _ident(c):
    return {'posterior_id':c['id'],'pattern':c['pattern'],'trait':c['trait'],
      'model':c.get('model','single_trait_EB'),'members':c.get('members',[]),'direction':c.get('direction')}

def posterior_value(result,config):
    alpha=_setting_number(config,'posterior_tail_probability',.05)
    if not 0<alpha<.5:raise ValueError('posterior_tail_probability must be between 0 and 0.5')
    rows=[]
    for c in result.get('components',[]):
        w,m,s=_parts(c);delta=float(c.get('delta',0))
        q=_quantile(alpha,w,m,s)
        tail_mean=mixture_lower_tail_mean(q,alpha,w,m,s)
        excess=mixture_positive_part(w,m,s,delta)
        shortfall=mixture_positive_part(w,m,s,delta,below=True)
        mean=float(w@m)
        rows.append({**_ident(c),'delta':delta,'tail_probability':alpha,'posterior_mean':mean,
          'lower_tail_quantile':q,'lower_tail_mean':tail_mean,'expected_excess':excess,
          'expected_shortfall':shortfall,'excess_minus_shortfall':excess-shortfall,
          'identity_abs_error':abs(excess-shortfall-(mean-delta)),
          'prob_exceeding_target':_sf(delta,w,m,s),'point_mass':float(w[s==0].sum())})
    models=sorted({row['model'] for row in rows})
    return {'status':'complete','rows':rows,'formula_ids':['N03'],'saved_model_settings':models,
      'parameters':{'tail_probability':alpha,'origin':'reporting tail level, configurable; not a learned biological cutoff'},
      'interpretation':'For each saved model setting, report the mean effect in the lower tail, the expected excess above the target and the expected shortfall. The model column identifies the setting used for each row.',
      'interpretation_zh':'分别对实际保存的每个模型设置，计算最弱指定概率质量的平均效应、超过目标的期望幅度与未达目标缺口；模型名称保留在 model 列和 saved_model_settings 中。',
      'scope':'Fitted posterior decision summaries; no new fitting or change to primary ranks.'}

class _RiskTotal:
    """Compensated nonnegative prefix sum without retaining every prefix."""
    def __init__(self):
        self.total=0.;self.correction=0.

    def add(self,value):
        updated=self.total+value
        self.correction+=(self.total-updated)+value if self.total>=value else (value-updated)+self.total
        self.total=updated

    def value(self):
        return math.fsum((self.total,self.correction))


def _compact_risk_curves(prepared):
    """Same complete-tie prefixes, with linear storage instead of prefix copies.

    Sorting is O(J log J). Each candidate/model risk is accumulated once per
    ordering; a model missing from a prefix cannot re-enter its intersection.
    Candidate targets live in one shared dictionary, never in every prefix.
    """
    curves=[];target_dictionary={}
    for trait,records in prepared.items():
        target_dictionary[trait]={r['pattern']:{'delta':next(iter(r['targets'].values())),
            'delta_by_model':dict(r['targets']),'saved_summary_delta':r['delta'],
            'models':sorted(r['risk0'])} for r in records}
        for ordering in ('effect','target_risk'):
            key=(lambda r:-r['mean']) if ordering=='effect' else (lambda r:r['maxriskd'])
            ordered=sorted(records,key=lambda r:(key(r),r['pattern']))
            total0,totald=_RiskTotal(),_RiskTotal();settings=None;model_sums={};all_targets=set();i=0
            while i<len(ordered):
                value=key(ordered[i]);j=i+1
                while j<len(ordered) and math.isclose(key(ordered[j]),value,rel_tol=1e-12,abs_tol=0.):j+=1
                for record in ordered[i:j]:
                    current=set(record['risk0'])
                    if settings is None:
                        settings=current;model_sums={m:_RiskTotal() for m in settings}
                    else:
                        settings.intersection_update(current)
                    total0.add(record['maxrisk0']);totald.add(record['maxriskd'])
                    for model in settings:model_sums[model].add(record['risk0'][model])
                    all_targets.update(record['targets'].values())
                sd0,sdd=total0.value(),totald.value();common=sorted(settings)
                bysetting={m:model_sums[m].value()/j for m in common}
                curves.append({'trait':trait,'ordering':ordering,'candidate_n':j,'new_tied_group_n':j-i,
                    'last_effect_mean':ordered[j-1]['mean'],'last_target_risk':ordered[j-1]['maxriskd'],
                    'mean_direction_risk_envelope':sd0/j,'expected_direction_errors_envelope':sd0,
                    'mean_target_risk_envelope':sdd/j,'expected_target_failures_envelope':sdd,
                    'largest_model_mean_direction_risk':max(bysetting.values()) if bysetting else None,
                    'model_mean_direction_risks':bysetting,'common_model_settings':common,
                    'tie_group_patterns':[r['pattern'] for r in ordered[i:j]],
                    'delta':next(iter(all_targets)) if len(all_targets)==1 else None,
                    'delta_status':'common_threshold' if len(all_targets)==1 else 'candidate_specific_thresholds',
                    'unit':'unique Pattern within one trait'})
                i=j
    return curves,target_dictionary


def list_risk(result,config):
    compact=config.get('list_risk_compact',False)
    if not isinstance(compact,bool):raise ValueError('list_risk_compact must be true or false')
    grouped=defaultdict(list)
    for c in result.get('components',[]):grouped[(c['pattern'],c['trait'])].append(c)
    prepared=defaultdict(list);identities=set()
    for r in result.get('pattern_rows',[]):
        cc=grouped.get((r['pattern'],r['trait']),[])
        if r.get('status')!='OK' or not cc:continue
        if compact:
            identity=(r['pattern'],r['trait'])
            if identity in identities:raise ValueError('Compact list risk requires unique pattern-trait candidates')
            identities.add(identity)
            if not math.isfinite(float(r['benefit_mean'])):raise ValueError('Saved candidate means must be finite')
        risk0={};riskd={};targets={}
        for c in cc:
            w,m,s=_parts(c);model=c.get('model','single_trait_EB');target=float(c.get('delta',0))
            if compact and model in risk0:raise ValueError('Compact list risk requires one distribution per candidate and model')
            if not math.isfinite(target):raise ValueError('Saved practical targets must be finite')
            risk0[model]=_cdf(0,w,m,s);riskd[model]=_cdf(target,w,m,s);targets[model]=target
        if len(set(targets.values()))!=1:
            raise ValueError('One candidate must use the same practical target in every compared model setting; analyze different targets separately')
        prepared[r['trait']].append({'pattern':r['pattern'],'mean':r['benefit_mean'],'delta':r.get('delta',0),
           'risk0':risk0,'riskd':riskd,'targets':targets,'maxrisk0':max(risk0.values()),'maxriskd':max(riskd.values())})
    curves,target_dictionary=_compact_risk_curves(prepared) if compact else ([],None)
    for trait,records in (() if compact else prepared.items()):
        for ordering in ('effect','target_risk'):
            key=(lambda r:-r['mean']) if ordering=='effect' else (lambda r:r['maxriskd'])
            ordered=sorted(records,key=lambda r:(key(r),r['pattern']))
            prefix=[];i=0
            while i<len(ordered):
                value=key(ordered[i]);j=i+1
                while j<len(ordered) and math.isclose(key(ordered[j]),value,rel_tol=1e-12,abs_tol=0.):j+=1
                prefix.extend(ordered[i:j]);n=len(prefix);settings=sorted(set.intersection(*(set(r['risk0']) for r in prefix)))
                sd0=sum(r['maxrisk0'] for r in prefix);sdd=sum(r['maxriskd'] for r in prefix)
                bysetting={m:sum(r['risk0'][m] for r in prefix)/n for m in settings}
                target_rows=[];all_targets=set()
                for record in prefix:
                    values=set(record['targets'].values());all_targets.update(values)
                    target_rows.append({'pattern':record['pattern'],
                      'delta':next(iter(values)) if len(values)==1 else None,
                      'delta_by_model':dict(record['targets']),
                      'saved_summary_delta':record['delta']})
                target_status='common_threshold' if len(all_targets)==1 else 'candidate_specific_thresholds'
                curves.append({'trait':trait,'ordering':ordering,'candidate_n':n,'new_tied_group_n':j-i,
                 'last_effect_mean':ordered[j-1]['mean'],'last_target_risk':ordered[j-1]['maxriskd'],
                 'mean_direction_risk_envelope':sd0/n,'expected_direction_errors_envelope':sd0,
                 'mean_target_risk_envelope':sdd/n,'expected_target_failures_envelope':sdd,
                 'largest_model_mean_direction_risk':max(bysetting.values()) if bysetting else None,
                 'model_mean_direction_risks':bysetting,'common_model_settings':settings,
                 'tie_group_patterns':[r['pattern'] for r in ordered[i:j]],
                 'delta':next(iter(all_targets)) if len(all_targets)==1 else None,
                 'delta_status':target_status,'target_thresholds':target_rows,
                 'unit':'unique Pattern within one trait'})
                i=j
    return {'status':'complete','rows':curves,'formula_ids':['M07','N05'],
      **({'list_risk_compact':True,'candidate_targets':target_dictionary,
          'prefix_reconstruction':'Within each trait and ordering, append each row tie_group_patterns. Resolve targets and model labels once from candidate_targets[trait][pattern]. No candidate or prefix was truncated.',
          'complexity':'O(J log J + K) work for J eligible candidate-trait rows and K saved candidate-model risks; O(J + K) output storage apart from model labels per emitted prefix.'} if compact else {}),
      'saved_model_settings':sorted({model for records in prepared.values() for r in records for model in r['risk0']}),
      **({} if compact else {'candidate_model_settings':[{'trait':trait,'pattern':r['pattern'],'models':sorted(r['risk0'])}
        for trait,records in prepared.items() for r in records]}),
      'interpretation':'Extend each list by effect size or by the risk of missing the target. Include all candidates tied at the boundary and report both sign and target-failure risks.',
      'interpretation_zh':'分别按效应和目标风险扩展名单，整组纳入并列项，同时显示方向风险与未达目标风险。',
      'target_threshold_policy':'A scalar delta is shown only when every candidate in that list uses the same target. Actual targets are retained for each candidate and model; a candidate must have the same target across its compared settings. Heterogeneous candidate targets describe distinct posterior failure events, not one common effect cutoff.',
      'scope':'Posterior expected-count and mean-risk sensitivity envelopes; not BH q-values or independent-model votes.'}

def _posterior_rng(seed,posterior_id):
    digest=hashlib.sha256(str(posterior_id).encode('utf8')).digest()
    key=tuple(int.from_bytes(digest[i:i+4],'little') for i in (0,4))
    return np.random.default_rng(np.random.SeedSequence(entropy=int(seed),spawn_key=key))

def posterior_check(result,config):
    n=_setting_number(config,'posterior_check_draws',4096,integer=True);eta=_setting_number(config,'posterior_check_eta',.05)
    top=_setting_number(config,'posterior_check_top_n',10,integer=True);seed=_setting_number(config,'posterior_check_seed',1,integer=True)
    if n<64 or n>1000000:raise ValueError('posterior_check_draws must be in [64,1000000]')
    if not 0<eta<1:raise ValueError('posterior_check_eta must be in (0,1)')
    if top<0 or seed<0:raise ValueError('posterior_check_top_n and posterior_check_seed must be nonnegative integers')
    selected=set();traits=defaultdict(list)
    for r in result.get('pattern_rows',[]):
        if r.get('status')=='OK':traits[r['trait']].append(r)
    for trait,rows in traits.items():
        ordered=sorted(rows,key=lambda r:(-r['benefit_mean'],r['pattern']))
        selected.update((r['pattern'],trait) for r in (ordered if top<=0 else ordered[:top]))
    rows=[];hist=[]
    for c in sorted(result.get('components',[]),key=lambda x:x['id']):
        if (c['pattern'],c['trait']) not in selected:continue
        # One generator per posterior, derived from the run seed and the stable posterior id
        # (SeedSequence spawn_key), so draws do not depend on chunking or list position.
        rng=_posterior_rng(seed,c['id'])
        w,m,s=_parts(c);kk=rng.choice(len(w),size=n,p=w);draw=m[kk]+s[kk]*rng.standard_normal(n)
        values,counts=np.unique(np.sort(draw),return_counts=True);cumulative=np.cumsum(counts)
        empirical_right=cumulative/n;empirical_left=(cumulative-counts)/n
        D=max(float(np.max(np.abs(empirical_right-_cdf(values,w,m,s)))),float(np.max(np.abs(empirical_left-_cdf(values,w,m,s,strict=True)))))
        bound=math.sqrt((math.log(2)-math.log(eta))/(2*n));mean,posterior_sd=gaussian_mixture_mean_sd(w,m,s);delta=float(c.get('delta',0))
        probability=float(np.mean(draw>delta));truth=_sf(delta,w,m,s)
        rows.append({**_ident(c),'draw_n':n,'seed':seed,'posterior_mean':mean,'simulation_mean':float(draw.mean()),
           'posterior_mean_MCSE':posterior_sd/math.sqrt(n),'exact_target_probability':truth,'simulation_target_probability':probability,
           'target_probability_MCSE':math.sqrt(truth*(1-truth)/n),'CDF_supremum_error':D,'DKW_bound':bound,
           'DKW_eta_per_posterior':eta,'within_DKW_bound':D<=bound,'zero_draw_fraction':float(np.mean(draw==0)),
           'scope':'Independent draws from an existing fitted posterior; per-distribution numerical check.'})
        counts,edges=np.histogram(draw,bins=40)
        hist.extend({**_ident(c),'left':float(edges[i]),'right':float(edges[i+1]),'draw_count':int(counts[i]),'draw_fraction':float(counts[i]/n)} for i in range(len(counts)))
    return {'status':'complete','rows':rows,'histogram':hist,'formula_ids':['N06'],
      'parameters':{'draw_n':n,'seed':seed,'top_n_per_trait':top,'eta_per_posterior':eta},
      'interpretation':'Compare samples drawn from each reconstructed posterior with its exact cumulative distribution. The number of draws controls numerical precision.',
      'interpretation_zh':'从已恢复后验抽样，检查数值分布与精确CDF的一致性。抽样数量影响数值精度，不改变材料数量或原模型。',
      'scope':'DKW is a numerical CDF check per posterior, not simultaneous biological coverage.'}

def augment_posterior_exploration(dataset,result,config=None):
    cfg=config or {};selected=set(cfg.get('modules',[]))|set(cfg.get('exploration_modules',[]));out=result.setdefault('moduleOutputs',{})
    functions={'posterior_value':posterior_value,'list_risk':list_risk,'posterior_check':posterior_check}
    completed=[]
    for key,fn in functions.items():
        if key in selected:out[key]=fn(result,cfg);completed.append(key)
    result.setdefault('methods',{})['posterior_exploration']={'executed':completed,'primary_ranks_changed':False,
       'source_method_cards':['N03','N05','N06'],'posterior_scope':'All metrics calculated separately for each saved model setting.'}
    return _plain(result)
