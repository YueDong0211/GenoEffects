"""Regional single-causal-variant colocalization with explicit finite priors.

Quantitative-trait unshrunk summary effects only. Shared-variant evidence is
separate from mediation, direction of causation, and multi-signal SuSiE-coloc.
"""
from __future__ import annotations
import copy,hashlib,json,math
from fractions import Fraction
from pathlib import Path
import numpy as np
from scipy import special

METHOD_ID='regional_colocalization'
SCHEMA='oryvia.regional_colocalization.v1'
PAYLOAD_KEYS={'variant_ids','positions','reference_alleles','alternate_alleles','effect_alleles1','effect_alleles2','beta1','se1','beta2','se2','chromosome','assembly1','assembly2','trait1','trait2','unit1','unit2','panel_source','study1_source','study2_source','assumptions','provenance'}
CONFIG_KEYS={'prior_variance1','prior_variance2','effect_prior_source','p_only1','p_only2','p_shared','prior_source','prior_scenarios','sensitivity_source'}
LIMITS={'max_variants':20000,'max_prior_scenarios':32,'max_work_cells':640000,'max_export_bytes':32*1024**2}
ASSUMPTIONS=('complete_regional_panel_confirmed','one_causal_per_trait_confirmed','forward_alleles_confirmed','unshrunk_effects_sampling_se_confirmed','independent_studies_confirmed','quantitative_normal_summary_model_confirmed')
REFERENCES=[
 {'id':'Giambartolomei2014','title':'Bayesian Test for Colocalisation between Pairs of Genetic Association Studies Using Summary Statistics','url':'https://doi.org/10.1371/journal.pgen.1004383','supports':'Regional H0–H4 model and approximate Bayes-factor configuration enumeration under one causal variant per trait.'},
 {'id':'Wakefield2009','title':'Bayes factors for genome-wide association studies: comparison with P-values','url':'https://doi.org/10.1002/gepi.20359','supports':'Normal-summary, normal-effect-prior approximate Bayes factor; the variance must match the reported effect scale.'},
 {'id':'Wallace2020','title':'Eliciting priors and relaxing the single causal variant assumption in colocalisation analyses','url':'https://doi.org/10.1371/journal.pgen.1008720','supports':'Prior sensitivity and limitations of the single-causal-variant assumption.'},
 {'id':'Wallace2021','title':'A more accurate method for colocalisation analysis allowing for multiple causal variants','url':'https://doi.org/10.1371/journal.pgen.1009440','supports':'Multi-signal SuSiE-coloc is a distinct extension and is not silently replaced by this single-signal module.'}]
FORMULAS=[
 {'id':'coloc.summary','latex':r'\widehat\beta_{tj}\mid\beta_{tj}\sim N(\beta_{tj},V_{tj}),\quad V_{tj}=s_{tj}^2,\qquad \beta_{tj}\mid\text{active}\sim N(0,W_t)',
  'meaning':'A quantitative-trait normal summary likelihood and explicit prior variance for an active effect.',
  'symbols':{'t,j':'trait t=1,2 and aligned regional variant j=1,…,m','beta_hat,s':'unshrunk effect estimate and its positive sampling standard error','V,W':'sampling variance and declared positive active-effect prior variance'},'units':'beta_hat and s use trait-specific effect units; V and W use the corresponding squared unit.',
  'assumptions':['same complete regional variant panel and forward reference alleles','normal summary approximation; no selected/shrunken posterior means or posterior SD','study likelihoods independent conditional on a configuration; sample-overlap covariance is not estimated'], 'reference_urls':[REFERENCES[0]['url'],REFERENCES[1]['url']]},
 {'id':'coloc.abf','latex':r'\log B_{tj}=\tfrac12\{\log(1-r_{tj})+r_{tj}(\widehat\beta_{tj}/s_{tj})^2\},\quad r_{tj}=W_t/(V_{tj}+W_t)',
  'meaning':'Normal-prior Bayes factor for the active effect versus zero. It is approximate for the underlying GWAS likelihood, even though the normal integral is analytic.',
  'symbols':{'B_tj':'active-versus-null normal-summary Bayes factor','r_tj':'dimensionless shrinkage factor, not an estimated causal effect'},'units':'B, log B and r are dimensionless.',
  'assumptions':['W_t is supplied with its unit and source','changing trait units by a requires beta,s→a beta,a s and W→a²W','nonrepresentable log evidence makes the declared family unavailable rather than removing the variant'], 'reference_urls':[REFERENCES[1]['url']]},
 {'id':'coloc.finite_prior','latex':r'p_0=1-p_1-p_2-p_{12}>0,\quad a=p_1/p_0,\ b=p_2/p_0,\ c=p_{12}/p_0',
  'meaning':'Explicit independent four-state variant prior, conditioned on at most one active variant per trait in the region. p1 and p2 denote exclusive trait states, not inclusive marginal probabilities.',
  'symbols':{'p_0,p_1,p_2,p_12':'per-variant probabilities for neither, only trait 1, only trait 2, and both traits','a,b,c':'configuration odds relative to the all-null state'},'units':'All probabilities and odds are dimensionless.',
  'assumptions':['the at-most-one-per-trait restriction is part of the model','default rare-state values follow published coloc conventions but the finite p0 normalization is retained explicitly','the region size changes the induced regional prior and is exported'], 'reference_urls':[REFERENCES[0]['url'],REFERENCES[2]['url']]},
 {'id':'coloc.configuration','latex':r'u_0=1,\quad u_1=a\sum_j B_{1j},\quad u_2=b\sum_j B_{2j},\quad u_3=ab\sum_{j\ne k}B_{1j}B_{2k},\quad u_4=c\sum_jB_{1j}B_{2j},\quad P(H_h\mid D)=u_h/\sum_{q=0}^4u_q',
  'meaning':'Enumerate no association, trait-1 only, trait-2 only, two different variants, and one shared variant. H3 uses a linear-time prefix/suffix log sum over distinct pairs without subtracting nearly equal totals.',
  'symbols':{'H_0,…,H_4':'the five mutually exclusive regional model classes','u_h':'unnormalized class weight relative to the all-null configuration','D':'both summary datasets on the same supplied panel'},'units':'Weights and posterior class probabilities are dimensionless.',
  'assumptions':['one causal variant per trait and independent study likelihoods','all variants retained; no significance filtering or silent common-panel reduction','shared variation does not determine exposure direction, mediation or a unique causal gene'], 'reference_urls':[REFERENCES[0]['url'],REFERENCES[2]['url'],REFERENCES[3]['url']]},
 {'id':'coloc.shared_variant','latex':r'P(j\mid H_4,D)=\frac{B_{1j}B_{2j}}{\sum_kB_{1k}B_{2k}},\qquad P(j,H_4\mid D)=P(H_4\mid D)P(j\mid H_4,D)',
  'meaning':'Report both within-H4 variant support and unconditional shared-configuration support, retaining their different denominators.',
  'symbols':{'j':'one aligned regional variant','P(j|H4,D)':'conditional variant probability given a shared causal variant','P(j,H4|D)':'joint posterior mass on that shared configuration'},'units':'Dimensionless probabilities.',
  'assumptions':['conditional support is not a per-gene causal probability','prior scenarios are sensitivity analyses; none is selected by maximizing H4','zero prior mass on H4 leaves its conditional distribution unreported'], 'reference_urls':[REFERENCES[0]['url'],REFERENCES[2]['url']]}]

def _finite_number(x,name):
    if isinstance(x,bool) or not isinstance(x,(int,float)):raise ValueError(name+' requires a finite number')
    try:v=float(x)
    except (OverflowError,ValueError):raise ValueError(name+' requires a finite number') from None
    if not math.isfinite(v):raise ValueError(name+' requires a finite number')
    return v

def _number(x,name,positive=False):
    v=_finite_number(x,name)
    if v<0 or positive and v==0:raise ValueError(name+' requires a finite '+('positive' if positive else 'nonnegative')+' number')
    return v

def _text(x,name,limit=2048):
    if not isinstance(x,str) or not x.strip() or len(x)>limit:raise ValueError(name+' requires bounded explicit text')
    return x

def _prior(row):
    if not isinstance(row,dict) or set(row)-{'scenario_id','p_only1','p_only2','p_shared'}:raise ValueError('Unknown prior-scenario fields')
    p=[_number(row.get(k),k) for k in ('p_only1','p_only2','p_shared')]
    total=math.fsum(p)
    if total>=1:raise ValueError('Four-state prior needs positive p0=1−p_only1−p_only2−p_shared')
    return {'scenario_id':_text(row.get('scenario_id'),'scenario_id',128),'p_only1':p[0],'p_only2':p[1],'p_shared':p[2],'p0':1-total}

def parameters(config=None):
    c=copy.deepcopy({} if config is None else config)
    if not isinstance(c,dict) or set(c)-CONFIG_KEYS:raise ValueError('Unknown colocalization settings')
    for k in ('prior_variance1','prior_variance2'):c[k]=_number(c.get(k),k,True)
    _text(c.get('effect_prior_source'),'effect_prior_source')
    supplied=any(k in c for k in ('p_only1','p_only2','p_shared'))
    if supplied and not all(k in c for k in ('p_only1','p_only2','p_shared')):raise ValueError('Supply all three prior-state probabilities')
    if supplied:_text(c.get('prior_source'),'prior_source')
    else:c.update(p_only1=1e-4,p_only2=1e-4,p_shared=1e-5,prior_source='Published rare-state coloc values; explicit finite four-state normalization, Giambartolomei2014 and Wallace2020')
    base=_prior({k:c[k] for k in ('p_only1','p_only2','p_shared')}|{'scenario_id':'base'})
    rows=c.get('prior_scenarios',[])
    if not isinstance(rows,list) or len(rows)>=LIMITS['max_prior_scenarios']:raise ValueError('Prior-scenario allocation limit exceeded')
    if rows:_text(c.get('sensitivity_source'),'sensitivity_source')
    scenarios=[base]+[_prior(r) for r in rows]
    if len({r['scenario_id'] for r in scenarios})!=len(scenarios):raise ValueError('Unique prior scenario IDs are required')
    return c,scenarios

def _validate(payload,config):
    if not isinstance(payload,dict) or set(payload)-PAYLOAD_KEYS:raise ValueError('Unknown colocalization inputs')
    cfg,scenarios=parameters(config);ids=payload.get('variant_ids')
    if not isinstance(ids,list) or not 1<=len(ids)<=LIMITS['max_variants']:raise ValueError('Regional variant allocation budget exceeded')
    n=len(ids)
    if n*len(scenarios)>LIMITS['max_work_cells']:raise ValueError('Variant-by-prior allocation budget exceeded')
    export_bound=2*(65536+n*3072+n*len(scenarios)*3072+len(scenarios)*5120)
    if export_bound>LIMITS['max_export_bytes']:raise ValueError('Regional export allocation budget exceeded before evidence computation')
    for ident in ids:_text(ident,'variant ID',128)
    if len(set(ids))!=n:raise ValueError('Duplicate regional variant IDs')
    keys=('positions','reference_alleles','alternate_alleles','effect_alleles1','effect_alleles2','beta1','se1','beta2','se2')
    for k in keys:
        if not isinstance(payload.get(k),list) or len(payload[k])!=n:raise ValueError(k+' must match the full declared panel')
    for k in ('chromosome','assembly1','assembly2','trait1','trait2','unit1','unit2','panel_source','study1_source','study2_source'):_text(payload.get(k),k)
    if payload['assembly1']!=payload['assembly2']:raise ValueError('Assembly versions differ; changing labels does not convert coordinates')
    decl=payload.get('assumptions')
    if not isinstance(decl,dict) or set(decl)!=set(ASSUMPTIONS) or any(decl[k] is not True for k in ASSUMPTIONS):raise ValueError('Confirm the regional panel, single causal variant, forward alleles, unshrunk quantitative effects and independent studies')
    coords=set();aligned=[]
    for i,ident in enumerate(ids):
        pos=payload['positions'][i]
        if isinstance(pos,bool) or not isinstance(pos,int) or not 1<=pos<=2**53-1:raise ValueError('Positions require positive one-based exact integers')
        ref=payload['reference_alleles'][i];alt=payload['alternate_alleles'][i]
        if ref not in ('A','C','G','T') or alt not in ('A','C','G','T') or ref==alt:raise ValueError('This route requires explicit biallelic forward-reference SNPs')
        coordinate=(pos,tuple(sorted((ref,alt))))
        if coordinate in coords:raise ValueError('Duplicate canonical regional variant')
        coords.add(coordinate);row={'variant_id':ident,'position':pos,'reference_allele':ref,'alternate_allele':alt}
        for t in (1,2):
            ea=payload['effect_alleles'+str(t)][i]
            if ea not in (ref,alt):raise ValueError('Effect allele is not the declared forward REF/ALT; strand complementation is not guessed')
            beta=_finite_number(payload['beta'+str(t)][i],'unshrunk effect');se=payload['se'+str(t)][i]
            se=_number(se,'sampling SE',True);row['beta'+str(t)]=float(beta) if ea==alt else -float(beta);row['se'+str(t)]=se;row['effect_allele_flipped'+str(t)]=ea==ref
        aligned.append(row)
    provenance=payload.get('provenance',{})
    if not isinstance(provenance,dict) or len(json.dumps(provenance,ensure_ascii=False,allow_nan=False).encode())>65536:raise ValueError('Provenance exceeds metadata budget')
    return aligned,cfg,scenarios

def validate_input(payload,config=None):
    rows,cfg,scenarios=_validate(payload,config)
    return {'status':'READY','method_id':METHOD_ID,'variant_n':len(rows),'scenario_n':len(scenarios),'validation_did_not_fit':True}

def log_abf(beta,se,prior_variance):
    logv=2*math.log(se);logw=math.log(prior_variance);d=logw-logv
    log1mr=-float(np.logaddexp(0.,d));logr=-float(np.logaddexp(0.,-d))
    if beta==0:quad=0.
    else:
        logquad=logr+2*math.log(abs(beta))-logv
        if logquad>math.log(np.finfo(float).max)-math.log(2):raise ValueError('Normal-summary log evidence exceeds numeric range')
        quad=math.exp(logquad)
    result=.5*math.fsum([log1mr,quad])
    if not math.isfinite(result):raise ValueError('Normal-summary log evidence is unresolved')
    return result

def _off_diagonal_logsum(a,b):
    n=len(a);left=np.full(n+1,-np.inf);right=np.full(n+1,-np.inf)
    for i in range(n):left[i+1]=np.logaddexp(left[i],b[i])
    for i in range(n-1,-1,-1):right[i]=np.logaddexp(right[i+1],b[i])
    return float(special.logsumexp([a[i]+np.logaddexp(left[i],right[i+1]) for i in range(n)]))

def _weights(a,b,prior):
    def logodds(k):return math.log(prior[k])-math.log(prior['p0']) if prior[k]>0 else -math.inf
    l1,l2,ls=logodds('p_only1'),logodds('p_only2'),logodds('p_shared')
    A=float(np.max(a));B=float(np.max(b));ar=a-A;br=b-B
    offsets=[0.,l1+float(special.logsumexp(ar)),l2+float(special.logsumexp(br)),l1+l2+_off_diagonal_logsum(ar,br),ls+float(special.logsumexp(ar+br))]
    # A large common log-BF must not absorb configuration counts or prior odds.
    # Exact dyadic arithmetic on only five centers also handles zero-prior
    # configurations without normalizing against an excluded class.
    fa=Fraction.from_float(A);fb=Fraction.from_float(B)
    centers=[Fraction(),fa,fb,fa+fb,fa+fb]
    largest=max(c for c,o in zip(centers,offsets) if math.isfinite(o))
    logs=[]
    for center,offset in zip(centers,offsets):
        if not math.isfinite(offset):logs.append(-math.inf);continue
        try:delta=float(center-largest)
        except OverflowError:delta=-math.inf
        logs.append(delta+offset)
    norm=float(special.logsumexp(logs))
    if not math.isfinite(norm):raise ValueError('Regional class evidence is unresolved')
    return logs,[float(math.exp(v-norm)) for v in logs]

def analyze(payload,config=None,outdir=None):
    rows,cfg,scenarios=_validate(payload,config);failures=[]
    for row in rows:
        for t in (1,2):
            try:row['log_abf'+str(t)]=log_abf(row['beta'+str(t)],row['se'+str(t)],cfg['prior_variance'+str(t)])
            except ValueError as exc:row['log_abf'+str(t)]=None;failures.append({'variant_id':row['variant_id'],'trait_index':t,'reason':str(exc)})
    hyp=[];shared=[];available=not failures
    if available:
        a=np.array([r['log_abf1'] for r in rows]);b=np.array([r['log_abf2'] for r in rows]);same=a+b
        if not np.isfinite(same).all():available=False;failures.append({'variant_id':None,'reason':'Shared log evidence exceeds numeric range; full family retained'})
    if available:
        centered=(a-float(np.max(a)))+(b-float(np.max(b)))
        conditional=special.softmax(centered)
        log_conditional=centered-float(special.logsumexp(centered))
        for prior in scenarios:
            logs,pp=_weights(a,b,prior);_,prior_pp=_weights(np.zeros(len(rows)),np.zeros(len(rows)),prior)
            norm=float(special.logsumexp(logs))
            zero=[False,prior['p_only1']==0,prior['p_only2']==0,len(rows)<2 or prior['p_only1']==0 or prior['p_only2']==0,prior['p_shared']==0]
            hyp.extend({'scenario_id':prior['scenario_id'],'hypothesis':'H'+str(h),'posterior_probability':pp[h],'prior_probability':prior_pp[h],'relative_log_evidence_weight':logs[h] if math.isfinite(logs[h]) else None,'log_posterior_probability':logs[h]-norm if math.isfinite(logs[h]) else None,'probability_underflow':pp[h]==0 and math.isfinite(logs[h]),'zero_prior_or_impossible_class':zero[h]} for h in range(5))
            for row,q,lq in zip(rows,conditional,log_conditional):
                joint=float(pp[4]*q);ljoint=logs[4]-norm+float(lq) if not zero[4] else None
                shared.append({'scenario_id':prior['scenario_id'],'variant_id':row['variant_id'],'conditional_on_H4_probability':float(q) if not zero[4] else None,'log_conditional_on_H4_probability':float(lq) if not zero[4] else None,'joint_shared_probability':joint,'log_joint_shared_probability':ljoint,'joint_probability_underflow':joint==0 and ljoint is not None})
    result={'schema':SCHEMA,'method_id':METHOD_ID,'status':'complete' if available else 'partial','rows':hyp,
      'tables':{'hypothesis_probabilities':hyp,'variant_evidence':rows,'shared_variant_probabilities':shared,'failures':failures},
      'summary':{'variant_n':len(rows),'prior_scenario_n':len(scenarios),'family_available':available,'mediation_identified':False,'causal_direction_identified':False,'multiple_causal_variant_model':False},
      'config':cfg,'prior_scenarios':scenarios,'assumptions':copy.deepcopy(payload['assumptions']),
      'scope':'Single-causal-variant quantitative-trait regional model with explicit finite four-state prior. Shared-variant support does not establish mediation or direction.',
      'provenance':{'input_sha256':hashlib.sha256(json.dumps(payload,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest(),'source':copy.deepcopy(payload.get('provenance',{})),'assembly':payload['assembly1'],'chromosome':payload['chromosome'],'panel_source':payload['panel_source'],'studies':[payload['study1_source'],payload['study2_source']],'units':[payload['unit1'],payload['unit2']]},
      'numerical_policy':{'H3':'Prefix/suffix log-sum over distinct variants, without subtraction','failed_variant_policy':'No variant dropping; regional posterior family unavailable','prior_scenario_selection':'None. All scenarios retained.'},'limits':LIMITS,'formulas':FORMULAS,'references':REFERENCES}
    body=json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)
    if len(body.encode('utf8'))>LIMITS['max_export_bytes']:raise ValueError('Export byte limit exceeded; reduce region or prior scenarios')
    if outdir is not None:
        dest=Path(outdir);dest.mkdir(parents=True,exist_ok=True)
        (dest/'regional_colocalization.json').write_text(body,encoding='utf8')
        (dest/'regional_colocalization_replay.json').write_text(json.dumps({'payload':payload,'config':config or {}},ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    return result

def example():
    n=4
    return {'variant_ids':['synthetic_v'+str(j+1) for j in range(n)],'positions':[100,200,300,400],'reference_alleles':['A']*n,'alternate_alleles':['G']*n,'effect_alleles1':['G']*n,'effect_alleles2':['G']*n,'beta1':[0.,.2,.4,.1],'beta2':[0.,.1,.3,.1],'se1':[.1]*n,'se2':[.1]*n,'chromosome':'synthetic_chr','assembly1':'synthetic_assembly_v1','assembly2':'synthetic_assembly_v1','trait1':'synthetic quantitative trait A','trait2':'synthetic quantitative trait B','unit1':'synthetic unit A per dosage','unit2':'synthetic unit B per dosage','panel_source':'Complete artificial four-variant region','study1_source':'Independent artificial summary study A','study2_source':'Independent artificial summary study B','assumptions':dict.fromkeys(ASSUMPTIONS,True),'provenance':{'synthetic':True}}
