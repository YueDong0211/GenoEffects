"""Carrier-pair interaction and raw ordering versus adjusted-score association.

Statistical product interactions, empirical superiority and conditional score
contrasts are distinct estimands. None is automatically a causal gene effect.
"""
from __future__ import annotations
import argparse
import copy
import json
import math
from numbers import Real
from pathlib import Path
import numpy as np
from scipy import linalg,stats
from gwas_models import null_model_context
from phenotype_validation import _numeric,_identifiers,_integer,_clean,_digest
from gxe_mixed import _write,_bh

SCHEMA='oryvia.carrier_comparison.v1';METHOD_ID='carrier_comparison'
PAYLOAD_KEYS={'sample_ids','genotype','marker_ids','phenotype','covariates','covariate_names','kinship','pairs','exposure_id','category_order','category_scores','trait','unit','provenance','config'}
CONFIG_KEYS={'analysis','mode','kinship_h2','confidence_level','bootstrap_replicates','seed','missing_policy','leave_one_material_out','numeric_score_confirmed','adjustment_scale','direction','min_cell_n'}
LIMITS={'max_samples':1000,'max_kinship_samples':500,'max_markers':256,'max_pairs':64,'max_deletion_work':3000000000}
REFERENCES=[
 {'id':'Cordell2002','title':"Cordell HJ (2002). Epistasis: what it means, what it doesn't mean, and statistical methods to detect it in humans. Human Molecular Genetics 11:2463–2468.",'url':'https://doi.org/10.1093/hmg/11.20.2463','supports':'Separate statistical product interactions from biological epistasis; include both main effects.'},
 {'id':'VarghaDelaney2000','title':'Vargha A, Delaney HD (2000). A Critique and Improvement of the CL Common Language Effect Size Statistics of McGraw and Wong. Journal of Educational and Behavioral Statistics 25:101–132.','url':'https://doi.org/10.3102/10769986025002101','supports':'Probability of superiority with half weight for ties.'},
 {'id':'Cliff1993','title':'Cliff N (1993). Dominance statistics: ordinal analyses to answer ordinal questions. Psychological Bulletin 114:494–509.','url':'https://doi.org/10.1037/0033-2909.114.3.494','supports':'Ordinal dominance P(Y1>Y0)-P(Y1<Y0), not allelic dominance or a linear regression coefficient.'},
 {'id':'Kang2010','title':'Kang HM et al. (2010). Variance component model to account for sample structure in genome-wide association studies. Nature Genetics 42:348–354.','url':'https://pmc.ncbi.nlm.nih.gov/articles/PMC3092069/','supports':'Marker-free/reduced-null covariance fitting, frozen for the subsequent GLS comparison.'},
 {'id':'SciPyMWU','title':'SciPy: Mann–Whitney U statistic.','url':'https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.mannwhitneyu.html','supports':'U statistic as an ordering summary. This module reports no independent-sample rank-test P value.'},
 {'id':'Efron1979','title':'Efron B (1979). Bootstrap methods: another look at the jackknife. Annals of Statistics 7:1–26.','url':'https://doi.org/10.1214/aos/1176344552','supports':'Material-level resampling; this module uses stratified percentile intervals and explicitly limits interpretation under kinship.'},
]
FORMULAS = [{'id': 'carrier.interaction',
  'latex': 'y=C\\gamma+\\beta_Aa+\\beta_Bb+\\beta_{AB}ab+\\epsilon,\\quad\\epsilon\\sim N(0,\\sigma^2\\Omega)',
  'meaning': 'The product coefficient compares the difference for A between B=1 and B=0 on the declared numeric scale, conditional on C. '
             'Both main effects remain in the reduced model.',
  'symbols': {'y': 'n by 1 complete-material phenotype or explicitly scored ordinal outcome',
              'C': 'n by q fixed design including an intercept and supplied covariate columns',
              'gamma': 'q by 1 nuisance coefficients for the actual transformed design',
              'a_b': 'n by 1 binary carrier vectors with states 0 or 1',
              'ab': 'n by 1 elementwise product of those carrier vectors',
              'beta_A_beta_B_beta_AB': 'main-effect and product-interaction coefficients',
              'Omega': 'n by n frozen reduced-null covariance shape, optionally based on normalized supplied kinship',
              'sigma2': 'unknown positive residual variance scale'},
  'units': 'Binary states and Omega are dimensionless. Main and product coefficients have the declared numeric outcome/score unit; sigma '
           'squared has squared outcome units. Nuisance coefficients match their design-column units.',
  'assumptions': ['Both main effects remain in the reduced model, and all four carrier-state cells must satisfy the declared minimum '
                  'support.',
                  'The complete cohort and fixed design must identify the product coefficient; all aliased or unsupported pairs remain '
                  'reported as unavailable.',
                  'The coefficient is a conditional difference-in-differences on this numeric score scale. Statistical interaction is not '
                  'automatically biological epistasis or a causal two-gene effect.'],
  'reference_urls': ['https://doi.org/10.1093/hmg/11.20.2463', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC3092069/']},
 {'id': 'carrier.F',
  'latex': 'F=\\{(RSS_0-RSS_1)/(r_1-r_0)\\}/\\{RSS_1/(n-r_1)\\}',
  'meaning': 'The same reduced-null covariance and complete material set whiten both designs. Known Gaussian covariance shape gives an F '
             'reference; null-estimated shape gives a plug-in approximation.',
  'symbols': {'RSS_0_RSS_1': 'residual sums of squares after whitening reduced and full designs with the SAME frozen covariance shape',
              'r_0_r_1': 'ranks of the reduced and full whitened designs',
              'n': 'number of identical complete materials used in both fits',
              'r_1_minus_r_0': 'numerator degrees of freedom for added identifiable design columns',
              'n_minus_r_1': 'full-model residual degrees of freedom',
              'F': 'upper-tail nested-model variance-ratio statistic'},
  'units': 'Both RSS values have squared outcome units for dimensionless covariance shape; F and its reference probability are '
           'dimensionless.',
  'assumptions': ['The full model nests the reduced model; the material set and covariance shape are fixed identically for both fits, with '
                  'positive residual variance.',
                  'An exact F reference requires Gaussian errors and a correct known covariance shape up to scale. A shape estimated under '
                  'the reduced null gives a plug-in approximation.',
                  'For interaction tests the reduced design includes both main effects; for adjusted carrier ordering it contains the '
                  'declared covariates.',
                  'Optional material deletion keeps principal submatrices of the original covariance and does not refit h2; it is '
                  'conditional sensitivity, not a fully repeated model-selection analysis.'],
  'reference_urls': ['https://doi.org/10.1093/hmg/11.20.2463', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC3092069/']},
 {'id': 'carrier.superiority',
  'latex': 'A=\\frac{U}{n_1n_0}=P_{\\mathrm{emp}}(Y_1>Y_0)+\\tfrac12P_{\\mathrm{emp}}(Y_1=Y_0),\\quad\\delta_{\\mathrm{Cliff}}=2A-1',
  'meaning': 'Empirical ordering among carrier and noncarrier materials, invariant to strictly increasing recoding. It is not a '
             'conditional adjusted mean difference.',
  'symbols': {'Y_1_Y_0': 'carrier and noncarrier values on the declared ordinal ordering',
              'n_1_n_0': 'numbers of complete carrier and noncarrier materials',
              'U': 'carrier-higher Mann–Whitney ordering count with half credit for cross-group ties',
              'P_emp': 'uniform empirical probability across all n1 times n0 cross-group material comparisons',
              'A': 'empirical probability of superiority',
              'delta_Cliff': 'empirical ordinal dominance, 2A-1'},
  'units': 'A, empirical probabilities and Cliff delta are dimensionless; U is an ordering count with half-tie weights.',
  'assumptions': ['Group identities are binary and both groups are present; strictly increasing recoding preserves this unadjusted '
                  'ordering summary.',
                  'Cross-group comparisons share materials and are not n1 times n0 independent observations; no independent-sample '
                  'rank-test P value is generated.',
                  'Optional stratified bootstrap resamples original materials within carrier groups. Its percentile interpretation '
                  'requires independent materials and does not reproduce kinship/family dependence.',
                  'Lower-is-favorable reporting uses 1-A. The raw ordering and any separately adjusted numeric score contrast have '
                  'different estimands.'],
  'reference_urls': ['https://doi.org/10.3102/10769986025002101',
                     'https://doi.org/10.1037/0033-2909.114.3.494',
                     'https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.mannwhitneyu.html',
                     'https://doi.org/10.1214/aos/1176344552']}]


def _settings(config):
 if config is None:config={}
 if not isinstance(config,dict) or set(config)-CONFIG_KEYS:raise ValueError('Unknown carrier comparison settings')
 analysis=config.get('analysis','interaction')
 c={'analysis':analysis,'mode':'default','confidence_level':.95,'bootstrap_replicates':2000,'seed':20261022,
    'missing_policy':'complete_case','leave_one_material_out':False,'numeric_score_confirmed':False,
    'adjustment_scale':'original_numeric' if analysis=='interaction' else 'none','direction':'higher','min_cell_n':1}
 c.update(copy.deepcopy(config))
 if c['analysis'] not in ('interaction','ordered_contrast'):raise ValueError('analysis must be interaction or ordered_contrast')
 if c['mode'] not in ('default','manual','data_driven'):raise ValueError('mode must be default, manual or data_driven')
 if c['missing_policy'] not in ('error','complete_case'):raise ValueError('missing_policy must be error or complete_case')
 if c['direction'] not in ('higher','lower'):raise ValueError('direction must be higher or lower')
 if c['adjustment_scale'] not in ('none','original_numeric','ordinal_scores'):raise ValueError('Choose no adjustment, original_numeric or explicit ordinal_scores')
 for key in ('leave_one_material_out','numeric_score_confirmed'):
  if type(c[key]) is not bool:raise ValueError(key+' must be Boolean')
 if c['analysis']=='interaction' and c['adjustment_scale']=='none':raise ValueError('Gaussian interaction requires a declared numeric outcome scale')
 if c['adjustment_scale']!='none' and c['numeric_score_confirmed'] is not True:raise ValueError('Confirm interpretation of numeric outcome differences before fitting Gaussian score contrasts')
 c['bootstrap_replicates']=_integer(c['bootstrap_replicates'],'bootstrap_replicates',0,10000);c['seed']=_integer(c['seed'],'seed',0,2147483647)
 c['min_cell_n']=_integer(c['min_cell_n'],'min_cell_n',1,100)
 value=c['confidence_level']
 if isinstance(value,bool) or not isinstance(value,Real) or not 0<value<1:raise ValueError('confidence_level must be between zero and one')
 c['confidence_level']=float(value)
 if c['mode']=='manual':
  h=c.get('kinship_h2')
  if isinstance(h,bool) or not isinstance(h,Real) or not math.isfinite(h) or not 0<=h<=1-1e-6:raise ValueError('Manual mode requires kinship_h2 in [0,0.999999]')
  c['kinship_h2']=float(h)
 elif 'kinship_h2' in c:raise ValueError('kinship_h2 is fixed only in manual mode; other modes learn it by reduced-null REML')
 if c['analysis']=='ordered_contrast' and c['adjustment_scale']=='none' and c['leave_one_material_out']:
  raise ValueError('Fixed-covariance deletion needs an explicitly selected adjusted numeric-score model')
 return c


def _validate(payload,config):
 if not isinstance(payload,dict) or set(payload)-PAYLOAD_KEYS:raise ValueError('Unknown carrier comparison payload fields')
 if config is not None and 'config' in payload:raise ValueError('Supply config inside payload or separately, not both')
 c=_settings(payload.get('config') if config is None else config)
 ids=_identifiers(payload.get('sample_ids'),'sample_ids');markers=_identifiers(payload.get('marker_ids'),'marker_ids');n,p=len(ids),len(markers)
 if not 12<=n<=LIMITS['max_samples'] or p>LIMITS['max_markers']:raise ValueError('Carrier comparison accepts 12–1000 materials and up to 256 declared markers')
 X=_numeric(payload.get('genotype'),'genotype',(n,p),True)
 if np.any(np.isfinite(X)&~np.isin(X,[0.,1.])):raise ValueError('genotype must contain original binary carrier indicators 0/1 or null; diploid dosage needs explicit prior carrier encoding')
 raw=payload.get('phenotype')
 if not isinstance(raw,list) or len(raw)!=n:raise ValueError('phenotype must align with sample_ids')
 if any(v is not None and (isinstance(v,bool) or not isinstance(v,(str,Real)) or isinstance(v,str) and not v.strip() or isinstance(v,Real) and (not math.isfinite(v) or abs(v)>1e12)) for v in raw):raise ValueError('Phenotypes require finite numbers, explicit ordered labels or null')
 order=payload.get('category_order');ranks=np.full(n,np.nan)
 if order is not None:
  if not isinstance(order,list) or len(order)<2 or any(isinstance(v,bool) or not isinstance(v,(str,Real)) or isinstance(v,Real) and not math.isfinite(v) for v in order) or len(set(order))!=len(order):raise ValueError('category_order must contain unique finite labels in explicit low-to-high order')
  if any(v is not None and v not in order for v in raw):raise ValueError('Every observed category must occur in category_order')
  ranks=np.array([np.nan if v is None else order.index(v) for v in raw],float)
 elif any(isinstance(v,str) for v in raw):raise ValueError('Text phenotype labels require explicit category_order')
 else:ranks=np.array([np.nan if v is None else float(v) for v in raw])
 score=None
 if c['adjustment_scale']=='original_numeric':
  if any(v is not None and not isinstance(v,Real) for v in raw):raise ValueError('original_numeric adjustment requires actual numeric outcome values')
  if 'category_scores' in payload:raise ValueError('category_scores requires ordinal_scores adjustment')
  score=np.array([np.nan if v is None else float(v) for v in raw])
 elif c['adjustment_scale']=='ordinal_scores':
  if order is None:raise ValueError('ordinal_scores adjustment requires category_order')
  scores=_numeric(payload.get('category_scores'),'category_scores',(len(order),),False)
  if np.any(np.diff(scores)<=0) or np.any(np.abs(scores)>1e12):raise ValueError('Explicit category_scores must be strictly increasing and finite on the declared scale')
  score=np.array([np.nan if v is None else scores[order.index(v)] for v in raw])
 elif 'category_scores' in payload:raise ValueError('Unused category_scores are not accepted')
 Craw=payload.get('covariates',[[] for _ in ids]);names=payload.get('covariate_names',[])
 if not isinstance(Craw,list) or len(Craw)!=n or any(not isinstance(r,list) for r in Craw):raise ValueError('covariates must align with materials')
 q=len(Craw[0]);C=_numeric(Craw,'covariates',(n,q),True)
 if q>20 or np.any(np.abs(C[np.isfinite(C)])>1e12):raise ValueError('Covariates exceed supported dimension or scale')
 if q:names=_identifiers(names,'covariate_names',q)
 elif names!=[]:raise ValueError('covariate_names must match columns')
 K=None
 if 'kinship' in payload:
  if n>LIMITS['max_kinship_samples']:raise ValueError('Dense covariance comparison accepts at most 500 materials')
  K=_numeric(payload['kinship'],'kinship',(n,n),False)
  scale=float(np.max(np.abs(K)))
  if scale<=0:raise ValueError('kinship must be positive semidefinite with positive mean diagonal')
  K=K/scale
  if not np.allclose(K,K.T,rtol=1e-8,atol=1e-10):raise ValueError('kinship must be symmetric')
  eigen,U=linalg.eigh((K+K.T)/2)
  if eigen.min() < -1e-8*np.max(np.abs(eigen)) or np.diag(K).mean()<=0:raise ValueError('kinship must be positive semidefinite with positive mean diagonal')
  K=(U*np.maximum(eigen,0))@U.T;K/=np.diag(K).mean()
 elif c.get('kinship_h2',0.)!=0.:raise ValueError('Nonzero manual kinship_h2 requires supplied K')
 pairs=[];exposure=payload.get('exposure_id')
 if c['analysis']=='interaction':
  pairs=payload.get('pairs')
  if not isinstance(pairs,list) or not 1<=len(pairs)<=LIMITS['max_pairs'] or any(not isinstance(v,list) or len(v)!=2 or v[0] not in markers or v[1] not in markers or v[0]==v[1] for v in pairs):raise ValueError('Declare 1–64 distinct pairs of known carrier marker IDs')
  if len({tuple(sorted(v)) for v in pairs})!=len(pairs):raise ValueError('Repeated/reversed carrier pairs are duplicate hypotheses')
  if exposure is not None:raise ValueError('exposure_id belongs to ordered_contrast')
 else:
  if exposure not in markers:raise ValueError('Choose one known exposure_id for carrier/noncarrier ordering')
  if 'pairs' in payload:raise ValueError('pairs belongs to interaction')
 if c['leave_one_material_out'] and (n>200 or max(1,len(pairs))*n**4>LIMITS['max_deletion_work']):raise ValueError('Fixed-covariance deletion exceeds the dense local budget; reduce the declared pair panel')
 if c['bootstrap_replicates']*n>5000000:raise ValueError('Material bootstrap exceeds the local work budget')
 for key in ('trait','unit'):
  if key in payload and (not isinstance(payload[key],str) or len(payload[key])>200):raise ValueError(key+' must be text')
 if 'provenance' in payload and not isinstance(payload['provenance'],dict):raise ValueError('provenance must be an object')
 try:json.dumps(payload,allow_nan=False)
 except (TypeError,ValueError,RecursionError):raise ValueError('Inputs must contain finite JSON values') from None
 return c,ids,markers,X,ranks,score,C,K,pairs,exposure,names


def validate_input(payload,config=None):
 c,ids,markers,X,ranks,score,C,K,pairs,exposure,names=_validate(payload,config)
 return {'status':'READY','method_id':METHOD_ID,'sample_n':len(ids),'marker_n':len(markers),
         'pair_n':len(pairs),'analysis':c['analysis'],'config':c}


def _null(y,D,K,cfg):
 if np.linalg.matrix_rank(D)!=D.shape[1] or len(y)<=D.shape[1]+3:raise ValueError('Reduced null fixed design is aliased or has insufficient residual degrees of freedom')
 if K is not None:
  diagonal=np.diag(K).mean()
  if diagonal<=0:raise ValueError('Complete-material kinship has no positive mean diagonal')
  K=K/diagonal
 settings={'mode':'manual','h2':cfg['kinship_h2']} if cfg['mode']=='manual' else {'mode':'auto','grid_points':51 if cfg['mode']=='data_driven' else 21}
 context,receipt=null_model_context(y,D,K,settings)
 h=receipt['h2'] or 0.;W=(1-h)*np.eye(len(y))+(h*K if K is not None else 0)
 return W,receipt


def _gls(y,reduced,full,W,level):
 n=len(y);L=linalg.cholesky(W,lower=True)
 whiten=lambda v:linalg.solve_triangular(L,v,lower=True,check_finite=False)
 yw=whiten(y);R=whiten(reduced);A=whiten(full)
 r0=np.linalg.matrix_rank(R);r1=np.linalg.matrix_rank(A)
 if r0!=R.shape[1] or r1!=A.shape[1] or r1<=r0 or n-r1<=1:return {'status':'not_estimable'}
 b0=np.linalg.lstsq(R,yw,rcond=None)[0];b=np.linalg.lstsq(A,yw,rcond=None)[0]
 rss0=float(np.sum((yw-R@b0)**2));rss=float(np.sum((yw-A@b)**2));df=n-r1
 numeric_floor=100*len(y)*np.finfo(float).eps**2*max(float(yw@yw),np.finfo(float).tiny)
 if rss<=max(np.finfo(float).tiny,rss0*1e-12,numeric_floor):return {'status':'zero_or_nearly_zero_residual_variance'}
 inv=linalg.inv(A.T@A);se=float(math.sqrt(max(0.,rss/df*inv[-1,-1])));estimate=float(b[-1]);crit=float(stats.t.isf((1-level)/2,df))
 F=max(0.,rss0-rss)/(r1-r0)/(rss/df)
 return {'status':'complete','effect':estimate,'mean':estimate,'se':se,'lower':estimate-crit*se,'upper':estimate+crit*se,
         'statistic':F,'p_value':float(stats.f.sf(F,r1-r0,df)),'df_num':int(r1-r0),'df_den':int(df),'full_coefficients':b.tolist()}


def _deletion(y,reduced,full,W,ids,original,level):
 rows=[]
 for i,sample in enumerate(ids):
  keep=np.arange(len(ids))!=i;fit=_gls(y[keep],reduced[keep],full[keep],W[np.ix_(keep,keep)],level)
  rows.append({'deleted_sample_id':sample,**fit,'same_effect_sign':bool(fit['status']=='complete' and np.sign(fit['effect'])==np.sign(original))})
 valid=[r for r in rows if r['status']=='complete']
 return {'mode':'fixed_original_null_covariance_principal_submatrix; no REML, prior or selection refit',
     'rows':rows,'valid_deletions':len(valid),'nonestimable_deletions':len(rows)-len(valid),
     'same_sign_fraction_given_valid':float(np.mean([r['same_effect_sign'] for r in valid])) if valid else None,
     'effect_min_given_valid':min((r['effect'] for r in valid),default=None),'effect_max_given_valid':max((r['effect'] for r in valid),default=None)}


def _cohort(ids,rank,score,C,X,columns,cfg):
 usecov=score is not None;keep=np.isfinite(rank)
 if usecov:keep&=np.isfinite(score)&np.isfinite(C).all(axis=1)
 keep&=np.isfinite(X[:,columns]).all(axis=1);excluded=[]
 for i in np.flatnonzero(~keep):
  reasons=[]
  if not np.isfinite(rank[i]):reasons.append('missing_phenotype')
  if usecov and not np.isfinite(C[i]).all():reasons.append('missing_covariate')
  if not np.isfinite(X[i,columns]).all():reasons.append('missing_carrier_state')
  excluded.append({'sample_id':ids[i],'reasons':reasons})
 if excluded and cfg['missing_policy']=='error':raise ValueError('Missing observations in selected carrier comparison')
 return keep,excluded


def _adjustment(C):
 if not C.shape[1]:return np.ones((len(C),1))
 scale=C.std(0)
 if np.any(scale==0):raise ValueError('Covariate is constant in the selected complete cohort')
 return np.column_stack([np.ones(len(C)),(C-C.mean(0))/scale])


def _interaction(data):
 cfg,ids,markers,X,rank,score,C,K,pairs,_,names=data;rows=[];deletions=[]
 for a,b in pairs:
  columns=[markers.index(a),markers.index(b)];keep,excluded=_cohort(ids,rank,score,C,X,columns,cfg)
  sid=[s for s,k in zip(ids,keep) if k];panel=X[keep][:,columns];y=score[keep];n=len(y)
  counts={f'{i}{j}':int(np.sum((panel[:,0]==i)&(panel[:,1]==j))) for i in (0,1) for j in (0,1)}
  row={'pair_id':a+' × '+b,'marker_a':a,'marker_b':b,'n':n,'cell_counts':counts,'analysis_sample_ids':sid,'excluded_samples':excluded,
       'small_cell_lt3':any(v<3 for v in counts.values()),'estimand':'difference-in-differences of two binary carrier states on the declared numeric score scale'}
  if n<8 or min(counts.values())<cfg['min_cell_n']:
   row['status']='insufficient_four_state_support';rows.append(row);continue
  try:
   D=_adjustment(C[keep]);reduced=np.column_stack([D,panel]);full=np.column_stack([reduced,panel[:,0]*panel[:,1]])
   if np.linalg.matrix_rank(full)!=full.shape[1]:raise ValueError('Main effects or product are aliased after covariate adjustment')
   W,receipt=_null(y,reduced,K[np.ix_(keep,keep)] if K is not None else None,cfg)
   fit=_gls(y,reduced,full,W,cfg['confidence_level']);row.update(fit,null_covariance=receipt)
   if fit['status']=='complete' and cfg['leave_one_material_out']:
    check=_deletion(y,reduced,full,W,sid,fit['effect'],cfg['confidence_level']);deletions.extend({'target_id':row['pair_id'],**v} for v in check.pop('rows'));row['deletion_sensitivity']=check
  except ValueError as error:row.update(status='not_estimable',reason=str(error))
  rows.append(row)
 for j,value in _bh([(i,r['p_value']) for i,r in enumerate(rows) if r.get('p_value') is not None]).items():rows[j]['q_value_bh']=value
 return rows,deletions


def _superiority(values,carrier):
 n1=int(carrier.sum());n0=len(carrier)-n1
 if not n1 or not n0:raise ValueError('Both carrier and noncarrier materials are required')
 U=float(stats.rankdata(values,method='average')[carrier].sum()-n1*(n1+1)/2)
 A=U/(n1*n0);left=values[carrier];right=values[~carrier]
 # The tie count is a descriptive count of all cross-group material pairs.
 frequency={x:int(k) for x,k in zip(*np.unique(right,return_counts=True))}
 ties=sum(int(k)*frequency.get(x,0) for x,k in zip(*np.unique(left,return_counts=True)))
 return {'carrier_n':n1,'noncarrier_n':n0,'small_group_lt3':min(n1,n0)<3,'U_carrier_higher':U,'cross_group_pairs':n1*n0,'tie_pairs':ties,
         'probability_superiority':float(A),'cliff_delta':float(2*A-1)}


def _ordered(data):
 cfg,ids,markers,X,rank,score,C,K,_,exposure,names=data;j=markers.index(exposure)
 keep,excluded=_cohort(ids,rank,score,C,X,[j],cfg);sid=[s for s,k in zip(ids,keep) if k];values=rank[keep];carrier=X[keep,j].astype(bool)
 row={'marker_id':exposure,'analysis_sample_ids':sid,'excluded_samples':excluded,'n':len(values),'status':'complete'};deletions=[]
 if not carrier.any() or carrier.all():row['status']='single_carrier_state';return [row],[]
 raw=_superiority(values,carrier);raw['probability_favorable']=raw['probability_superiority'] if cfg['direction']=='higher' else 1-raw['probability_superiority']
 raw['estimand']='unadjusted empirical ordering, ties half weighted; no independent-sample P value generated'
 reps=cfg['bootstrap_replicates'];bootstrap={'status':'not_requested','replicates':reps}
 if reps:
  rng=np.random.default_rng(cfg['seed']);one=np.flatnonzero(carrier);zero=np.flatnonzero(~carrier);samples=[]
  for _ in range(reps):
   select=np.r_[rng.choice(one,len(one),replace=True),rng.choice(zero,len(zero),replace=True)]
   samples.append(_superiority(values[select],np.r_[np.ones(len(one),bool),np.zeros(len(zero),bool)])['probability_superiority'])
  alpha=(1-cfg['confidence_level'])/2;low,high=np.quantile(samples,[alpha,1-alpha])
  bootstrap={'status':'complete','replicates':reps,'confidence_level':cfg['confidence_level'],'probability_superiority_lower':float(low),'probability_superiority_upper':float(high),
    'cliff_delta_lower':float(2*low-1),'cliff_delta_upper':float(2*high-1),'unit':'original material, independently resampled within its carrier group',
    'interpretation':'descriptive material-resampling range; does not reproduce between-material kinship dependence' if K is not None else 'stratified percentile bootstrap under independent materials; no cross-pair pseudoreplication'}
 row.update(raw_ordering=raw,bootstrap=bootstrap)
 if score is not None:
  try:
   y=score[keep];D=_adjustment(C[keep]);full=np.column_stack([D,carrier.astype(float)])
   W,receipt=_null(y,D,K[np.ix_(keep,keep)] if K is not None else None,cfg);adjusted=_gls(y,D,full,W,cfg['confidence_level'])
   row.update(adjusted_score=adjusted,null_covariance=receipt)
   if adjusted['status']=='complete':
    a=np.sign(raw['cliff_delta']);b=np.sign(adjusted['effect']);row['direction_comparison']='same' if a==b and a!=0 else 'opposite' if a*b<0 else 'zero_or_undefined'
    if cfg['leave_one_material_out']:
     check=_deletion(y,D,full,W,sid,adjusted['effect'],cfg['confidence_level']);deletions=[{'target_id':exposure,**v} for v in check.pop('rows')];row['deletion_sensitivity']=check
   else:row['status']='partial'
  except ValueError as error:row.update(status='partial',adjusted_score={'status':'not_estimable','reason':str(error)})
 else:row.update(adjusted_score={'status':'not_requested'},direction_comparison='not_requested')
 return [row],deletions


def analyze(payload,config=None,outdir=None):
 original=copy.deepcopy(payload);data=_validate(payload,config);cfg=data[0]
 rows,deletions=_interaction(data) if cfg['analysis']=='interaction' else _ordered(data)
 status='complete' if rows and all(r['status']=='complete' for r in rows) else 'partial' if any(r['status'] in ('complete','partial') for r in rows) else 'no_estimable_targets'
 summary={'analysis':cfg['analysis'],'target_n':len(rows),'complete_target_n':sum(r['status']=='complete' for r in rows),'deletion_n':len(deletions)}
 result={'schema':SCHEMA,'method_id':METHOD_ID,'status':status,'config':cfg,'rows':rows,'summary':summary,
   'tables':{'carrier_comparisons':rows,'fixed_covariance_deletions':deletions},
   'scope':{'interaction':'Two binary carrier main effects plus their product; scale-dependent conditional Gaussian interaction, not proof of biochemical epistasis',
     'raw_ordering':'Unadjusted empirical carrier/noncarrier probability of superiority and Cliff ordinal delta; not a dominance-genotype encoding or a causal effect',
     'adjusted_score':'Conditional mean-score contrast on an explicit numeric scale; neither equal to raw probability superiority nor an ordinal proportional-odds coefficient',
     'covariance':'Reduced-null REML on each target complete cohort, frozen for nested GLS; F/t are plug-in approximate when covariance shape is estimated',
     'direction_comparison':'Comparison of point-estimate signs for different estimands, not a test that the effects are equal',
     'deletion':'Principal submatrices of the original frozen covariance, with nuisance/target coefficients refitted; no prior, variance or selection relearning',
     'multiplicity':'BH only across eligible declared interaction pairs; original hypothesis selection is not reconstructed'},
   'trait':payload.get('trait',''),'unit':payload.get('unit',''),'category_order':copy.deepcopy(payload.get('category_order')),
   'category_scores':copy.deepcopy(payload.get('category_scores')),'provenance':copy.deepcopy(payload.get('provenance',{})),
   'receipt':{'input_sha256':_digest(original),'config_sha256':_digest(cfg),'source_modified':False,'genotype_imputed':False,
      'original_sample_ids':payload['sample_ids'],'original_marker_ids':payload['marker_ids']},'formulas':FORMULAS,'references':REFERENCES,'files':[]}
 if outdir is not None:
  out=Path(outdir);out.mkdir(parents=True,exist_ok=True)
  for name,table in result['tables'].items():_write(out/(name+'.tsv'),table)
  (out/'carrier_replay.json').write_text(json.dumps({'payload':original,'config':config},ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
  result['files']=['carrier_comparisons.tsv','fixed_covariance_deletions.tsv','carrier_replay.json','carrier_comparison.json']
  (out/'carrier_comparison.json').write_text(json.dumps(_clean(result),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
 return _clean(result)


def example():
 from platform_runtime import registered_example
 document=json.loads((registered_example('carrier_comparison')).read_text(encoding='utf8'))
 return {'method_id':METHOD_ID,'synthetic':True,**document.get('request',document)}


def _native_entry():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',required=True);parser.add_argument('--outdir',required=True)
 from numeric_json import loads as load_scientific_json
 args=parser.parse_args();request=load_scientific_json(Path(args.input).read_text(encoding='utf8'));request=request.get('request',request)
 r=analyze(request.get('payload',request),request.get('config') if 'payload' in request else None,args.outdir);print(json.dumps({'status':r['status'],'summary':r['summary']},ensure_ascii=False))
