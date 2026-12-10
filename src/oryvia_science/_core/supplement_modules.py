"""Optional biological interpretation modules; preserve primary ranks and fits."""
from __future__ import annotations
import math
from collections import Counter, defaultdict
import numpy as np
from scipy.special import ndtr
from numeric_result import legacy_json_value as _plain
from numeric_result import legacy_json_value_inplace
from posterior_numeric import normal_standardized_difference

def _strict_cdf(x,component,strict=True):
    w=np.asarray(component['weights'],float);m=np.asarray(component['means'],float);s=np.asarray(component['sds'],float)
    continuous=s>0
    point_indicator=m[~continuous]<x if strict else m[~continuous]<=x
    return float(np.sum(w[continuous]*ndtr(normal_standardized_difference(x,m[continuous],s[continuous])))+np.sum(w[~continuous]*point_indicator))

def _strict_sf(x,component,strict=True):
    """Direct upper tail; never subtract a rounded CDF from one."""
    w=np.asarray(component['weights'],float);m=np.asarray(component['means'],float);s=np.asarray(component['sds'],float)
    continuous=s>0
    point_indicator=m[~continuous]>x if strict else m[~continuous]>=x
    return float(np.sum(w[continuous]*ndtr(-normal_standardized_difference(x,m[continuous],s[continuous])))+np.sum(w[~continuous]*point_indicator))


def _carriers(dataset,result):
    X=np.asarray(dataset['X'],float);Y=np.asarray(dataset['Y'],float)
    ids=dataset['sample_ids'];groups=dataset.get('groups') or [None]*len(ids)
    summary=[];records=[]
    for pat in result['patterns']:
        x=X[:,pat['representative_index']]
        for ti,trait in enumerate(dataset['trait_names']):
            observed=np.isfinite(x)&np.isfinite(Y[:,ti]);carrying=observed&(x>0);noncarrying=observed&(x==0)
            counts=Counter(str(groups[i]) if groups[i] is not None else 'UNLABELLED' for i in np.flatnonzero(carrying))
            summary.append({'pattern':pat['pattern'],'trait':trait,'members':pat['members'],'observed_n':int(observed.sum()),'carrier_n':int(carrying.sum()),'noncarrier_n':int(noncarrying.sum()),'missing_genotype_n':int(np.isnan(x).sum()),'missing_phenotype_n':int(np.isnan(Y[:,ti]).sum()),'carrier_ids':[ids[i] for i in np.flatnonzero(carrying)],'noncarrier_ids':[ids[i] for i in np.flatnonzero(noncarrying)],'carrier_group_counts':dict(sorted(counts.items())),'scope':'material_support_of_pattern; not independent replication or causal attribution'})
            for i in np.flatnonzero(carrying):
                records.append({'pattern':pat['pattern'],'trait':trait,'sample_id':ids[i],'group':groups[i],'hap_dosage':float(x[i]),'observed_phenotype':float(Y[i,ti]),'members':pat['members'],'role':'observed_carrier_material'})
    return {'status':'complete','summary':summary,'material_records':records,'scope':'Observed material support for the current pattern and trait. Genotype >0 identifies carriers; association effects still use the configured binary/dosage model.'}

def _tradeoff(result,config):
    threshold=float(config.get('support_probability',.95))
    if not .5<threshold<1:raise ValueError('support_probability must lie strictly between 0.5 and 1')
    bycomponent=defaultdict(list)
    for component in result.get('components',[]):
        bycomponent[(component['pattern'],component['trait'])].append(component)
    bypattern=defaultdict(list);detail=[]
    for row in result.get('pattern_rows',[]):
        comps=bycomponent.get((row['pattern'],row['trait']),[])
        if row.get('status')!='OK' or not comps:continue
        delta=float(row.get('delta',0))
        setting_support=[]
        for comp in comps:
            setting_support.append({'setting':comp.get('model',comp.get('setting',comp['id'].split('::')[-1] if len(comp['id'].split('::'))>2 else 'single_trait_EB')),'prob_favorable_gt_delta':_strict_sf(delta,comp,strict=True),'prob_unfavorable_lt_minus_delta':_strict_cdf(-delta,comp),'posterior_id':comp['id']})
        unfavorable=min(s['prob_unfavorable_lt_minus_delta'] for s in setting_support)
        favorable=min(s['prob_favorable_gt_delta'] for s in setting_support)
        status='favorable_supported' if favorable>=threshold else 'unfavorable_supported' if unfavorable>=threshold else 'unresolved_at_display_threshold'
        item={'pattern':row['pattern'],'trait':row['trait'],'members':row['members'],'favorable_direction':row['favorable_direction'],'delta':delta,'prob_favorable_gt_delta':favorable,'prob_unfavorable_lt_minus_delta':unfavorable,'setting_support':setting_support,'setting_combination':'minimum_direction_support_across_available_settings; dependent_sensitivity_settings_not_independent_votes','benefit_mean':row['benefit_mean'],'display_status':status,'support_probability_threshold':threshold,'scope':'marginal_posterior_direction_support; no_joint_trait_probability'}
        detail.append(item);bypattern[row['pattern']].append(item)
    summary=[]
    for pat in result['patterns']:
        rs=bypattern[pat['pattern']]
        favorable=[r['trait'] for r in rs if r['display_status']=='favorable_supported'];unfavorable=[r['trait'] for r in rs if r['display_status']=='unfavorable_supported']
        summary.append({'pattern':pat['pattern'],'members':pat['members'],'estimated_trait_n':len(rs),'supported_favorable_traits':favorable,'supported_unfavorable_traits':unfavorable,'supported_favorable_n':len(favorable),'supported_unfavorable_n':len(unfavorable),'direction_tradeoff_observed':bool(favorable and unfavorable),'support_probability_threshold':threshold,'scope':'Different declared trait directions may be supported for one pattern. This does not establish a mechanistic tradeoff or joint probability.'})
    return {'status':'complete','summary':summary,'trait_details':detail,'parameter':{'support_probability':threshold,'origin':'explicit reporting convention; user configurable; not learned or calibrated FDR'},'label':'Favourable and unfavourable responses across traits','label_zh':'多表型有利与不利响应','scope':'Ordinary phenotypes are called traits. Broad resistance requires user-confirmed disease-related traits.'}

def _annotation(dataset,result):
    annotations={a['hap_id']:a for a in dataset.get('annotations',[])}
    members={h:p for p in result['patterns'] for h in p['members']}
    summary=[]
    for h in dataset['hap_names']:
        ann=annotations.get(h,{});pat=members[h]
        ref=str(ann.get('reference_label','')).strip()
        ref_present=bool(ref and ref.lower() not in ['na','n/a','null','unknown','none','unannotated','.'])
        has_gene=bool(str(ann.get('gene_id','')).strip())
        has_og=bool(str(ann.get('og_id',ann.get('og',''))).strip())
        summary.append({'hap':h,'pattern':pat['pattern'],'members':pat['members'],'og_id':ann.get('og_id',ann.get('og','')),'gene_id':ann.get('gene_id',''),'reference_label':ref,'annotation_status':'reference_label_provided' if ref_present else 'gene_or_OG_mapping_only' if has_gene or has_og else 'not_annotated_in_uploaded_reference','source_locus':ann.get('source_locus',h),'encoding':ann.get('encoding',''),'attribution':'shared_pattern_members_not_separately_identified' if len(pat['members'])>1 else 'single_uploaded_Hap_in_carrier_pattern','scope':'A reference annotation catalogue is not a novelty assay; absence does not establish a new gene or locus.'})
    return {'status':'complete','summary':summary,'reference_input_supplied':'annotation' in dataset.get('source_hashes',{}),'scope':'Only uploaded reference information is evaluated; no undocumented external reference mapping.'}

def _subgroup_signal(dataset,config):
    Y=np.asarray(dataset['Y'],float);traits=dataset['trait_names'];groups=dataset.get('groups') or []
    labels=sorted({str(g) for g in groups if g is not None and str(g).strip()})
    if len(labels)<2 or Y.shape[1]<2:return {'status':'not_available','reason':'Requires at least two labelled subgroups and two traits for response-shape decomposition.'}
    group_array=np.array(['' if g is None else str(g) for g in groups])
    means=np.full((len(labels),len(traits)),np.nan)
    for gi,g in enumerate(labels):
        for ti in range(Y.shape[1]):
            vals=Y[group_array==g,ti];vals=vals[np.isfinite(vals)]
            if len(vals):means[gi,ti]=vals.mean()
    if not np.isfinite(means).all():return {'status':'not_computed_missing_group_trait_mean','groups':labels,'traits':traits,'raw_means':means,'reason':'No zero-filling of missing subgroup-trait cells.'}
    mode=config.get('subgroup_signal_scale','standardized')
    if mode=='raw' and not config.get('traits_commensurate',False):raise ValueError('Raw subgroup double centering requires traits_commensurate=true; use standardized otherwise')
    if mode not in ('raw','standardized'):raise ValueError('subgroup_signal_scale must be raw or standardized')
    center=np.nanmean(Y,axis=0) if mode=='standardized' else np.zeros(Y.shape[1])
    scale=np.nanstd(Y,axis=0,ddof=1) if mode=='standardized' else np.ones(Y.shape[1])
    if not np.isfinite(scale).all() or np.any(scale<=1e-12):return {'status':'not_computed_constant_or_unobserved_trait','reason':'Standardized signal decomposition requires positive observed sample SD in each trait.'}
    A=(means-center)/scale
    baseline=A.mean(1,keepdims=True)+A.mean(0,keepdims=True)-A.mean()
    Z=A-baseline
    U,s,Vt=np.linalg.svd(Z,full_matrices=False);total=float(s@s)
    component=[{'component':j+1,'singular_value':float(v),'energy_fraction':float(v*v/total) if total else 0.,'scope':'descriptive_signal_geometry; not a pathway or a significance test'} for j,v in enumerate(s)]
    # Thresholds are displayed numerical sensitivity settings, never fitted optima.
    fractions=config.get('subgroup_shrinkage_fractions',[0,.1,.2,.3,.4,.5,.6,.7,.8,.9,1.])
    fractions=[float(x) for x in fractions]
    if not fractions or any(not math.isfinite(v) or v<0 or v>1 for v in fractions):raise ValueError('subgroup_shrinkage_fractions must be finite values in [0,1]')
    path=[];reconstructions=[]
    for fraction in fractions:
        lam=fraction*float(s[0]);shrunken=np.maximum(s-lam,0)
        interaction=(U*shrunken)@Vt;reconstructed=baseline+interaction
        row={'method':'singular_value_soft_threshold','threshold_fraction_of_max_singular_value':fraction,'lambda_in_current_scale':lam,'effective_rank':int(np.sum(shrunken>max(1.,float(s[0]))*1e-12)),'interaction_energy_retained':float(shrunken@shrunken/total) if total else 0.,'in_sample_distortion_mse':float(np.mean((A-reconstructed)**2)),'maximum_row_sum_of_interaction':float(np.max(np.abs(interaction.sum(1)))),'maximum_column_sum_of_interaction':float(np.max(np.abs(interaction.sum(0)))),'validation_status':'not_cross_validated; no_best_parameter_selected'}
        path.append(row);reconstructions.append({'threshold_fraction':fraction,'reconstructed_matrix':reconstructed,'interaction_matrix':interaction})
    return {'status':'complete_descriptive_sensitivity_only','groups':labels,'traits':traits,'scale_mode':mode,'trait_center':center,'trait_scale':scale,'raw_means':means,'analysis_scale_means':A,'additive_baseline':baseline,'double_centered':Z,'components':component,'scores':U*s,'loadings':Vt.T,'shrinkage_path':path,'reconstructions':reconstructions,'selected_parameter':None,'parameter_selection_status':'No held-out validation was run; no optimal setting or recovered true signal is asserted.','parameter_origin':'Singular-value soft thresholding; fractions enumerate the entire shrinkage path from unchanged to additive-only, not a biological cutoff.','scope':'Equal subgroup weights in additive double centering. Default per-trait scaling enables comparison of response shape across different trait units; values are not absolute disease resistance or Hap-specific effects.','reference':{'title':'A Singular Value Thresholding Algorithm for Matrix Completion','doi':'10.1137/080738970','url':'https://doi.org/10.1137/080738970','usage':'Uses its singular-value soft-threshold operator as a descriptive sensitivity transform; does not claim to fit the matrix-completion objective.'}}

def augment_results(dataset,result,config=None):
    from engine import validate_config
    config=validate_config(config,dataset);selected=set(config.get('modules',[]));out=result.setdefault('moduleOutputs',{})
    if 'carriers' in selected:out['carriers']=_carriers(dataset,result)
    if 'tradeoff' in selected:out['tradeoff']=_tradeoff(result,config)
    if 'annotation' in selected:out['annotation']=_annotation(dataset,result)
    if 'subgroup_signal' in selected:out['subgroup_signal']=_subgroup_signal(dataset,config)
    result.setdefault('methods',{})['supplement_modules']={'executed':[k for k in ['carriers','tradeoff','annotation','subgroup_signal'] if k in selected],'primary_ranks_changed':False,'scope':'Post-fit biological summaries and descriptive signal sensitivity; no additional independent association votes.'}
    return legacy_json_value_inplace(result)
