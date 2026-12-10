"""Two-cohort descriptive shift and exchangeability-aware kernel diagnostics.

No phenotype correction, genotype editing, importance weighting or causal claim.
The optional permutation test concerns the declared complete-case feature panel.
"""
from __future__ import annotations
import argparse
import copy
import json
import math
from numbers import Real
from pathlib import Path
import numpy as np
from scipy.spatial.distance import pdist, squareform
from phenotype_validation import _numeric, _identifiers, _integer, _clean, _digest
from gxe_mixed import _write

METHOD_ID = 'distribution_shift'
SCHEMA = 'oryvia.distribution_shift.v1'
PAYLOAD_KEYS = {'sample_ids', 'features', 'feature_names', 'groups', 'reference_group', 'exchangeability_blocks', 'provenance', 'config'}
CONFIG_KEYS = {'mode', 'bandwidth', 'permutations', 'seed', 'independent_units_confirmed', 'exchangeability_confirmed', 'missing_policy'}
LIMITS = {'max_samples': 500, 'max_features': 64, 'max_kernel_work': 250000000}
REFERENCES = [
 {'id':'Austin2009', 'title':'Austin (2009). Balance diagnostics for comparing the distribution of baseline covariates between treatment groups in propensity-score matched samples. Statistics in Medicine 28:3083–3107.', 'url':'https://pmc.ncbi.nlm.nih.gov/articles/PMC3472075/', 'supports':'Descriptive standardized mean differences using the average within-group sample variance; no balance threshold or propensity-score correction is imported.'},
 {'id':'Gretton2012', 'title':'Gretton et al. (2012). A Kernel Two-Sample Test. Journal of Machine Learning Research 13:723–773.', 'url':'https://jmlr.org/papers/v13/gretton12a.html', 'supports':'Unbiased quadratic-time MMD statistic and a permutation-calibrated two-sample test.'},
 {'id':'PhipsonSmyth2010', 'title':'Phipson and Smyth (2010). Permutation P-values should never be zero. Statistical Applications in Genetics and Molecular Biology 9:Article 39.', 'url':'https://doi.org/10.2202/1544-6115.1585', 'supports':'The plus-one Monte Carlo permutation P value, including the observed ordering.'},
 {'id':'Winkler2014', 'title':'Winkler et al. (2014). Permutation inference for the general linear model. NeuroImage 92:381–397.', 'url':'https://pmc.ncbi.nlm.nih.gov/articles/PMC4010955/', 'supports':'Exchangeability restrictions must follow the experimental design; this module supports within-stratum label permutations only.'},
]
FORMULAS = [
 {'id':'shift.smd', 'latex':r'\mathrm{SMD}_j=\frac{\bar x_{1j}-\bar x_{0j}}{\sqrt{(s_{1j}^2+s_{0j}^2)/2}}', 'meaning':'Comparison minus reference, divided by the equally weighted within-group sample variances. Descriptive; no universal imbalance cutoff is imposed.',
  'symbols':{'j':'one of the prespecified feature columns', '0,1':'declared reference and comparison groups, respectively',
   'bar x_gj':'sample mean of complete-case feature j within group g',
   's_gj^2':'within-group sample variance with denominator group size minus one',
   'SMD_j':'signed standardized mean difference for that feature'},
  'units':'Means and their difference retain feature j’s original unit; sample variances have squared units; SMD is dimensionless.',
  'assumptions':['Each group has at least two retained complete materials. A zero pooled within-group variance makes SMD undefined and is reported explicitly.',
   'The denominator equally weights the two group variances, not group sample sizes.',
   'This describes the selected complete-case cohorts; it does not adjust phenotypes, establish exchangeability or impose a universal imbalance threshold.'],
  'reference_urls':[REFERENCES[0]['url']]},
 {'id':'shift.kernel', 'latex':r'k(z_i,z_j)=\exp\{-\|z_i-z_j\|^2/(2\sigma^2)\}', 'meaning':'Pooled, label-blind feature standardization precedes the Gaussian kernel. Default sigma is the square root of the median positive pooled squared distance.',
  'symbols':{'z_i':'d by 1 vector of retained nonconstant features for material i, centered and scaled by pooled complete-case sample moments',
   'd':'number of nonconstant feature columns with finite positive pooled sample SD',
   'sigma':'positive bandwidth on this standardized feature scale; manual input or the square root of the median positive pooled pairwise squared distance',
   'k(z_i,z_j)':'dimensionless Gaussian similarity between materials i and j'},
  'units':'Standardized feature coordinates, sigma, squared distances relative to sigma squared and kernel values are dimensionless.',
  'assumptions':['The feature panel is declared before analysis. Pooled moments, active features and default bandwidth are label-blind and held fixed under permutation.',
   'An all-constant or numerically unresolved feature panel has no estimable kernel statistic.',
   'The implementation evaluates k-1 using expm1 for stability; a constant kernel cancels exactly from the MMD U-statistic formula.',
   'A Gaussian kernel measures feature-distribution differences and does not specify Gaussian feature distributions or a causal correction.'],
  'reference_urls':[REFERENCES[1]['url']]},
 {'id':'shift.mmd', 'latex':r'\widehat{\mathrm{MMD}}_u^2=\frac{\sum_{i\ne j\in A}k_{ij}}{m(m-1)}+\frac{\sum_{i\ne j\in B}k_{ij}}{n(n-1)}-\frac{2\sum_{i\in A,j\in B}k_{ij}}{mn}', 'meaning':'Unbiased-estimator form for a fixed kernel; pooled sample-dependent scaling and bandwidth do not inherit unconditional unbiasedness. Negative finite-sample values are retained.',
  'symbols':{'A,B':'comparison-group and reference-group material index sets in this formula',
   'm,n':'sizes of A and B, respectively, each at least two', 'k_ij':'Gaussian kernel evaluated for the declared standardized feature panel',
   'sum_i_ne_j':'sum over ordered distinct within-group pairs, excluding diagonal self-similarities',
   'MMD_u^2':'quadratic-time U-statistic-form estimate of squared kernel mean discrepancy'},
  'units':'The Gaussian kernel and this squared discrepancy statistic are dimensionless.',
  'assumptions':['For a fixed kernel and independent identically distributed observations within each cohort, this is the unbiased-estimator form of squared population MMD.',
   'Pooled sample-dependent scaling and bandwidth in this interface do not automatically retain unconditional unbiasedness; permutation interpretation uses the fixed label-blind constructed kernel.',
   'Negative finite-sample values are retained. They are not clipped to zero or treated as negative population distances.',
   'The statistic concerns the declared complete-case feature distributions, not gene-effect magnitude or an automatically corrected cohort.'],
  'reference_urls':[REFERENCES[1]['url']]},
 {'id':'shift.permutation', 'latex':r'p=\frac{1+\sum_{b=1}^{B}I(T_b\ge T_{\mathrm{obs}})}{B+1}', 'meaning':'Upper-tail Monte Carlo P value; labels are shuffled only within the declared exchangeability strata. Kernel construction is label-blind and unchanged by each permutation.',
  'symbols':{'T_obs':'observed MMD U-statistic-form value on the declared complete-case feature panel',
   'B':'positive number of Monte Carlo permutation draws, not the reference-group set B used in the previous formula',
   'T_b':'statistic after draw b independently shuffles labels within each declared stratum, preserving stratum-specific label counts',
   'I':'indicator of an upper-tail exceedance', 'p':'plus-one Monte Carlo upper-tail reference probability, at least 1/(B+1)'},
  'units':'Statistics and probability are dimensionless; B is a count.',
  'assumptions':['Independent observational units and null label exchangeability within the declared strata must both be explicitly confirmed.',
   'Within-stratum permutations are not whole-cluster permutations, kinship correction or support for treating repeated measurements as independent materials.',
   'The prespecified feature panel and every label-blind preprocessing/kernel choice remain unchanged across draws; no feature, bandwidth or result is selected to minimize p.',
   'No probability is computed when permutations are zero or no stratum permits label movement. Roundoff comparisons use the reported 64-epsilon kernel-scale tolerance.',
   'The reference concerns cohort feature distributions under the declared exchangeability null, not causal identity or biological effect significance.'],
  'reference_urls':[REFERENCES[1]['url'],REFERENCES[2]['url'],REFERENCES[3]['url']]},
]


def _labels(values, n, name):
    if not isinstance(values,list) or len(values)!=n or any(not isinstance(v,str) or not v.strip() or len(v)>240 for v in values):
        raise ValueError(name+' requires one nonempty text label per material')
    return np.asarray(values)


def _settings(config):
    if config is None: config={}
    if not isinstance(config,dict) or set(config)-CONFIG_KEYS: raise ValueError('Unknown distribution shift settings')
    c={'mode':'default','permutations':999,'seed':20261023,'independent_units_confirmed':False,'exchangeability_confirmed':False,'missing_policy':'error'}
    c.update(copy.deepcopy(config))
    if c['mode'] not in ('default','manual','data_driven'): raise ValueError('mode must be default, manual or data_driven')
    if c['missing_policy'] not in ('error','complete_case'): raise ValueError('missing_policy must be error or complete_case')
    for key in ('independent_units_confirmed','exchangeability_confirmed'):
        if type(c[key]) is not bool: raise ValueError(key+' must be Boolean')
    c['seed']=_integer(c['seed'],'seed',0,2147483647)
    c['permutations']=_integer(c['permutations'],'permutations',0,1999)
    if c['mode']=='manual':
        v=c.get('bandwidth')
        if isinstance(v,bool) or not isinstance(v,Real) or not math.isfinite(v) or not 1e-6<=v<=1e6: raise ValueError('Manual bandwidth must be in [0.000001,1000000] on the standardized feature scale')
        c['bandwidth']=float(v)
    elif 'bandwidth' in c: raise ValueError('Specify bandwidth only in manual mode; default and data_driven use the label-blind median heuristic')
    return c


def _validate(payload, config):
    if not isinstance(payload,dict) or set(payload)-PAYLOAD_KEYS: raise ValueError('Unknown distribution shift payload fields')
    if config is not None and 'config' in payload: raise ValueError('Supply config inside payload or separately, not both')
    c=_settings(payload.get('config') if config is None else config)
    ids=_identifiers(payload.get('sample_ids'),'sample_ids'); names=_identifiers(payload.get('feature_names'),'feature_names')
    n,p=len(ids),len(names)
    if not 4<=n<=LIMITS['max_samples'] or p>LIMITS['max_features']: raise ValueError('Use 4–500 independent materials and 1–64 declared features')
    X=_numeric(payload.get('features'),'features',(n,p),True)
    if np.any(np.abs(X[np.isfinite(X)])>1e12): raise ValueError('Feature magnitude exceeds the numerical scale limit')
    groups=_labels(payload.get('groups'),n,'groups'); levels=sorted(set(groups.tolist()))
    if len(levels)!=2 or payload.get('reference_group') not in levels: raise ValueError('Declare exactly two groups and a valid reference_group')
    blocks=_labels(payload['exchangeability_blocks'],n,'exchangeability_blocks') if 'exchangeability_blocks' in payload else np.asarray(['all']*n)
    if 'provenance' in payload and not isinstance(payload['provenance'],dict): raise ValueError('provenance must be an object')
    try: json.dumps(payload,allow_nan=False)
    except (ValueError,TypeError): raise ValueError('Inputs must contain finite JSON values') from None
    keep=np.isfinite(X).all(axis=1)
    if not keep.all() and c['missing_policy']=='error': raise ValueError('Missing features: choose complete_case explicitly or provide complete values')
    excluded=[{'sample_id':ids[i],'reason':'missing_feature','features':[names[j] for j in np.flatnonzero(~np.isfinite(X[i]))]} for i in np.flatnonzero(~keep)]
    ids=[v for v,k in zip(ids,keep) if k]; X=X[keep]; groups=groups[keep]; blocks=blocks[keep]
    if any(np.sum(groups==v)<2 for v in levels): raise ValueError('Each group needs at least two complete independent materials')
    work=len(ids)**2*max(1,c['permutations'])
    if work>LIMITS['max_kernel_work']: raise ValueError('Kernel permutation work exceeds 250 million pair evaluations; reduce materials or permutations')
    return c,ids,names,X,groups,blocks,levels,excluded,work


def validate_input(payload,config=None):
    c,ids,names,X,groups,blocks,levels,excluded,work=_validate(payload,config)
    return {'status':'READY','method_id':METHOD_ID,'sample_n':len(ids),'feature_n':len(names),'excluded_n':len(excluded),'estimated_kernel_work':work,'config':c}


def _mmd(K, indicator):
    a=np.flatnonzero(indicator); b=np.flatnonzero(~indicator); m,n=len(a),len(b)
    aa=K[np.ix_(a,a)]; bb=K[np.ix_(b,b)]
    return float((aa.sum()-np.trace(aa))/(m*(m-1))+(bb.sum()-np.trace(bb))/(n*(n-1))-2*K[np.ix_(a,b)].mean())


def _center_scale(X):
    """Stable moments without creating variance in a constant floating column."""
    offset=X-X[0]
    offset_mean=offset.mean(axis=0)
    centered=offset-offset_mean
    magnitude=np.max(np.abs(centered),axis=0)
    normalized=np.divide(centered,magnitude,out=np.zeros_like(centered),where=magnitude>0)
    sd=magnitude*np.sqrt(np.sum(normalized*normalized,axis=0)/(len(X)-1))
    return X[0]+offset_mean,sd,centered


def analyze(payload,config=None,outdir=None):
    original=copy.deepcopy(payload)
    c,ids,names,X,groups,blocks,levels,excluded,work=_validate(payload,config)
    reference=payload['reference_group']; comparison=next(v for v in levels if v!=reference); flag=groups==comparison
    a=X[flag]; b=X[~flag]; means,sd,centered=_center_scale(X)
    a_mean,a_sd,_=_center_scale(a); b_mean,b_sd,_=_center_scale(b)
    active=(np.ptp(X,axis=0)>0)&np.isfinite(sd)&(sd>0)
    rows=[]
    for j,name in enumerate(names):
        diff=float((a[0,j]-b[0,j])+(a[:,j]-a[0,j]).mean()-(b[:,j]-b[0,j]).mean())
        denom=math.hypot(float(a_sd[j]),float(b_sd[j]))/math.sqrt(2)
        rows.append({'feature_id':name,'reference_n':len(b),'comparison_n':len(a),'reference_mean':float(b_mean[j]),'comparison_mean':float(a_mean[j]),
          'mean_difference':diff,'reference_sd':float(b_sd[j]),'comparison_sd':float(a_sd[j]),'smd':diff/denom if denom else None,
          'smd_status':'complete' if denom else 'zero_within_group_variance','pooled_scale_mean':float(means[j]),'pooled_scale_sd':float(sd[j]),'included_in_kernel':bool(active[j])})
    permutation_rows=[]; strata=[np.flatnonzero(blocks==v) for v in sorted(set(blocks.tolist()))]
    block_rows=[{'block_id':str(blocks[index[0]]),'n':len(index),'reference_n':int((~flag[index]).sum()),'comparison_n':int(flag[index].sum()),'labels_can_move':bool(flag[index].any() and not flag[index].all())} for index in strata]
    kernel={'status':'not_estimable','reason':'all_features_constant','p_value':None,'permutation_status':'not_estimable'}
    if active.any():
        Z=centered[:,active]/sd[active]; d2=squareform(pdist(Z,'sqeuclidean')); positive=d2[np.triu_indices(len(ids),1)]; positive=positive[positive>0]
        if not np.isfinite(Z).all() or not np.isfinite(d2).all() or not len(positive):
            raise ValueError('Feature distances are numerically unresolved; no distribution-shift P value was calculated')
        bandwidth=c['bandwidth'] if c['mode']=='manual' else float(np.sqrt(np.median(positive)))
        if not math.isfinite(bandwidth) or bandwidth<=0:
            raise ValueError('Kernel bandwidth is not finite and positive; no distribution-shift P value was calculated')
        # The U statistic cancels any constant kernel exactly. Evaluating k-1
        # with expm1 avoids cancellation when a large bandwidth makes k near 1.
        K=np.expm1(-d2/(2*bandwidth**2)); observed=_mmd(K,flag)
        if not np.isfinite(K).all() or not math.isfinite(observed):
            raise ValueError('Kernel statistic is nonfinite; no distribution-shift P value was calculated')
        tolerance=64*np.finfo(float).eps*float(np.max(np.abs(K)))
        kernel={'status':'complete','mmd_squared_unbiased':observed,'bandwidth':bandwidth,'bandwidth_rule':'manual' if c['mode']=='manual' else 'label_blind_pooled_median_positive_distance','feature_n':int(active.sum()),'p_value':None,'permutation_status':'not_requested',
                'kernel_evaluation':'Gaussian_kernel_minus_constant_one_via_expm1; unchanged_MMD_U_statistic',
                'tail_comparison_roundoff_tolerance':tolerance}
        if c['permutations']:
            if not (c['independent_units_confirmed'] and c['exchangeability_confirmed']): kernel['permutation_status']='assumptions_not_confirmed'
            elif not any(v['labels_can_move'] for v in block_rows): kernel['permutation_status']='no_exchangeable_label_movement'
            else:
                rng=np.random.default_rng(c['seed']); count=0
                for draw in range(c['permutations']):
                    permuted=flag.copy()
                    for index in strata: permuted[index]=rng.permutation(flag[index])
                    value=_mmd(K,permuted)
                    if not math.isfinite(value):
                        raise ValueError('A permutation statistic is nonfinite; no distribution-shift P value was calculated')
                    exceed=value>=observed-tolerance; count+=int(exceed)
                    permutation_rows.append({'draw':draw+1,'mmd_squared_unbiased':value,'at_least_observed':bool(exceed)})
                kernel.update(permutation_status='complete',p_value=(count+1)/(c['permutations']+1),upper_tail_count=count,permutations=c['permutations'],minimum_p_value=1/(c['permutations']+1))
    result={'schema':SCHEMA,'method_id':METHOD_ID,'status':'complete','config':c,'rows':rows,'summary':{'sample_n':len(ids),'feature_n':len(names),'reference_group':reference,'comparison_group':comparison,'excluded_n':len(excluded),**kernel},
      'tables':{'feature_shift':rows,'exchangeability_strata':block_rows,'mmd_permutations':permutation_rows,'excluded_materials':excluded},'kernel':kernel,
      'scope':{'estimand':'Difference between declared complete-case cohort feature distributions; descriptive SMD and conditional exchangeability-calibrated MMD.',
      'permutation':'Independent units must be exchangeable under the null within each supplied stratum. These strata are not kinship correction, repeated-measure clusters or whole-cluster permutations.',
      'selection':'The user declares features before analysis; no feature or kernel selection is optimized against group labels or P values.',
      'correction':'No phenotype, genotype, group membership or association result is changed.'},
      'provenance':copy.deepcopy(payload.get('provenance',{})), 'receipt':{'input_sha256':_digest(original),'config_sha256':_digest(c),'analysis_sample_ids':ids,'estimated_kernel_work':work,'source_modified':False},'formulas':FORMULAS,'references':REFERENCES,'files':[]}
    if outdir is not None: _save(result,original,config,outdir,METHOD_ID)
    return _clean(result)


def _save(result,payload,config,outdir,name):
    out=Path(outdir); out.mkdir(parents=True,exist_ok=True)
    filenames=[n+'.tsv' for n in result['tables']]+[name+'_replay.json',name+'.json']
    if any((out/n).exists() for n in filenames): raise ValueError('Output files already exist; choose a new analysis directory')
    for key,rows in result['tables'].items(): _write(out/(key+'.tsv'),_clean(rows))
    result['files']=filenames
    (out/(name+'_replay.json')).write_text(json.dumps({'payload':payload,'config':config},ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    (out/(name+'.json')).write_text(json.dumps(_clean(result),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')


def example():
    from platform_runtime import registered_example
    return json.loads((registered_example(METHOD_ID)).read_text(encoding='utf8'))['request']


def _native_entry():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--input',required=True); parser.add_argument('--outdir',required=True); args=parser.parse_args()
    from numeric_json import loads as load_scientific_json
    doc=load_scientific_json(Path(args.input).read_text(encoding='utf8')); request=doc.get('request',doc)
    result=analyze(request.get('payload',request),request.get('config') if 'payload' in request else None,args.outdir)
    print(json.dumps({'status':result['status'],'summary':result['summary']},ensure_ascii=False,allow_nan=False))
