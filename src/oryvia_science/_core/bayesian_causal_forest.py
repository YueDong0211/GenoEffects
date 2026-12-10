"""Native Bayesian causal forests for binary exposure and continuous outcomes."""
from __future__ import annotations
import math
import numpy as np
from scipy import optimize, special
from bayesian_native import run_native
from bayesian_sparse import number,numeric_array
import causal_inference as causal

PAYLOAD_KEYS=causal.PAYLOAD_KEYS|{'propensity'}
CONFIG_KEYS={'estimand','credible_mass','design','preexposure_rationale','exposure_definition','population_label','outcome_unit','propensity_mode','propensity_prior_sd','folds','burnin','draws','chains','seed','trees_control','trees_effect','timeout'}
REFERENCES=[{'title':'Hahn, Murray and Carvalho (2020). Bayesian Regression Tree Models for Causal Inference: Regularization, Confounding, and Heterogeneous Effects','url':'https://doi.org/10.1214/19-BA1195'},
 {'title':'Official bcf package reference, version 2.0.2','url':'https://cran.r-project.org/web/packages/bcf/bcf.pdf'},
 {'title':'Vehtari et al. (2021). Rank-normalization, folding, and localization: An improved R-hat for assessing convergence of MCMC','url':'https://doi.org/10.1214/20-BA1221'},
 {'title':'Hernán and Robins (2020). Causal Inference: What If','url':'https://miguelhernan.org/whatifbook'}]
FORMULAS = [{'id': 'bcf.model',
  'latex': 'Y_i=\\mu(C_i,\\hat\\pi_i)+A_i\\tau(C_i)+\\epsilon_i,\\quad\\epsilon_i\\sim N(0,\\sigma^2)',
  'meaning': 'Separate Bayesian tree ensembles regularize the prognostic surface and exposure-effect heterogeneity. '
             'Estimated propensity enters the prognostic model.',
  'symbols': {'i,n,C_i': 'Complete subject i, n=30..2000 retained independent subjects and q=1..32 declared '
                         'pre-exposure covariates; the same raw n by q covariate matrix enters both tree ensembles.',
              'A_i,Y_i': 'Observed binary exposure and continuous outcome, distinct from a GWAS dosage unless a '
                         'binary exposure is explicitly defined.',
              'mu,tau': 'Separate native BCF prognostic and exposure-effect tree ensembles; tau(C_i) is the '
                        'conditional contrast on the outcome scale.',
              'pi_hat_i': 'Supplied propensity or training-fold logistic MAP estimate. include_pi=control adds it to '
                          'the prognostic ensemble only.',
              'epsilon_i,sigma^2': 'Independent Gaussian outcome error and positive residual variance estimated by '
                                   'native bcf2.0.2.'},
  'units': 'Y, mu, tau and residual SD have original outcome unit U; A and propensities are dimensionless. CATE is '
           'an exposed-minus-unexposed outcome contrast.',
  'assumptions': ['Continuous outcome, binary well-defined exposure, consistency, conditional exchangeability given '
                  'declared pre-exposure C, and positivity are required for causal interpretation.',
                  'No kinship/repeated-subject outcome covariance is fitted; native tree priors and propensity '
                  'estimates are conditioned on.',
                  'MCMC diagnostics cover standardized effect, sigma and all reported CATEs; passing them '
                  'establishes numerical adequacy, not identification or independent effect validation.'],
  'reference_urls': ['https://doi.org/10.1214/19-BA1195',
                     'https://cran.r-project.org/web/packages/bcf/bcf.pdf',
                     'https://miguelhernan.org/whatifbook']},
 {'id': 'bcf.standardization',
  'latex': '\\tau_T^{(s)}=|T|^{-1}\\sum_{i\\in T}\\tau^{(s)}(C_i)',
  'meaning': 'Each MCMC draw is standardized over all observed subjects for ATE or exposed subjects for ATT before '
             'constructing its interval.',
  'symbols': {'s,T,|T|': 'Retained joint MCMC draw index, empirical target-subject set and its nonzero size.',
              'T_ATE,T_ATT': 'ATE averages over all retained complete subjects; ATT averages over retained subjects '
                             'with A=1. This is empirical standardization to the observed target covariate '
                             'distribution.',
              'tau^(s)(C_i)': 'Joint draw of subject i exposure contrast from the same BCF fit.',
              'tau_T^(s)': 'Mean of individual contrasts within each joint draw; overall quantiles/SD are calculated '
                           'after this average, not by averaging marginal intervals.',
              'credible_mass': 'Declared equal-tail posterior mass; intervals condition on adjustment set, model, '
                               'propensity and empirical target.'},
  'units': 'Individual and standardized contrasts, means, SDs and interval endpoints have original outcome unit U.',
  'assumptions': ['All individual contrasts in a standardized draw retain their joint dependence.',
                  'The empirical ATE/ATT target is not automatically a transport estimate for a different '
                  'population.',
                  'A causal reading needs consistency, conditional exchangeability and positivity; '
                  'exposure/adjustment definitions cannot be replaced by a small posterior tail probability.'],
  'reference_urls': ['https://doi.org/10.1214/19-BA1195',
                     'https://cran.r-project.org/web/packages/bcf/bcf.pdf',
                     'https://miguelhernan.org/whatifbook']},
 {'id': 'bcf.propensity',
  'latex': '\\mathrm{logit}\\,\\pi_i=d_i^\\top\\eta,\\quad\\eta_j\\sim N(0,s_\\eta^2)',
  'meaning': 'Optional built-in propensity estimates use cross-fitted penalized logistic regression with '
             'training-only covariate scaling; the stated prior SD is a modelling choice.',
  'symbols': {'d_i,eta': 'Fold-specific intercept-plus-standardized-covariate vector (length q+1) and logistic '
                         'coefficients, including a penalized intercept.',
              'pi_i': 'Pr(A_i=1|C_i); fitted without outcome Y.',
              's_eta': 'Explicit propensity_prior_sd, software default 2.5 (not from the BCF paper; Gelman et al. 2008 cited only for the weakly-informative scale convention), applying the zero-mean Normal penalty to every '
                       'coefficient including intercept.',
              'estimation': 'Auto mode minimizes logistic negative log likelihood plus ||eta||^2/(2*s_eta^2) on each '
                            'training fold: a MAP point estimate, not sampled Bayesian propensity draws.',
              'cross_fitting': 'Exposure-stratified seed-defined folds; training-fold covariate means/SDs (ddof=0) '
                               'transform its held-out rows. Constant training columns use scale one.',
              'supplied_mode': 'User propensity aligns to all original IDs and lies strictly in (0,1); retained '
                               'subjects are looked up by their original IDs.'},
  'units': 'Log odds, eta and s_eta on standardized covariates are dimensionless; exported propensities are '
           'probabilities.',
  'assumptions': ['Auto fitting never uses outcomes. Supplied propensity provenance and pre-exposure covariates '
                  'remain user study assumptions.',
                  'Propensities at numerical zero/one are rejected; values are not clipped. Range/tail diagnostics '
                  'describe overlap but do not establish positivity.',
                  'The BCF posterior conditions on these fixed estimates; propensity-fit uncertainty is not '
                  'propagated and the Normal penalty is not an additional MCMC module.'],
  'reference_urls': ['https://doi.org/10.1214/08-AOAS191', 'https://cran.r-project.org/web/packages/bcf/bcf.pdf']}]

def parameters(config=None):
 if config is not None and not isinstance(config,dict):raise ValueError('Bayesian causal forest config must be an object')
 c=dict(config or {})
 if set(c)-CONFIG_KEYS:raise ValueError('Unknown Bayesian causal forest settings')
 out={k:c.get(k,'') for k in ('preexposure_rationale','exposure_definition','population_label','outcome_unit')}
 if any(not isinstance(v,str) or len(v)>20000 for v in out.values()):raise ValueError('Design labels must be text')
 out.update(estimand=c.get('estimand','ATE'),design=c.get('design','unspecified'),propensity_mode=c.get('propensity_mode','auto'))
 if out['estimand'] not in ('ATE','ATT') or out['design'] not in ('unspecified','observational','randomized') or out['propensity_mode'] not in ('auto','supplied'):raise ValueError('Invalid estimand, design or propensity mode')
 for k,default,lo,hi,integer in [('credible_mass',.95,.5,.9999,False),('propensity_prior_sd',2.5,.1,20,False),('folds',3,2,5,True),('burnin',2000,100,20000,True),('draws',2000,100,20000,True),('chains',4,2,8,True),('seed',7,0,2**31-10,True),('trees_control',200,20,500,True),('trees_effect',50,5,200,True),('timeout',7200,30,86400,True)]:out[k]=number(c.get(k,default),k,lo,hi,integer)
 if out['chains']*(out['burnin']+out['draws'])*(out['trees_control']+out['trees_effect'])>100_000_000:raise ValueError('BCF iteration and tree settings exceed the computation budget')
 return out

def _prepare(payload,config=None):
 cfg=parameters(config)
 if not isinstance(payload,dict) or set(payload)-PAYLOAD_KEYS:raise ValueError('Unknown Bayesian causal forest input fields')
 for key in ('outcome','exposure'):numeric_array(payload.get(key),key,1,True)
 numeric_array(payload.get('covariates',[[] for _ in payload.get('sample_ids',[])]),'covariates',2,True)
 if 'propensity' in payload and cfg['propensity_mode']!='supplied':raise ValueError('Supplied propensity requires propensity_mode=supplied')
 data=causal._prepare({k:v for k,v in payload.items() if k!='propensity'},{k:cfg[k] for k in ('estimand','credible_mass','design','preexposure_rationale','exposure_definition','population_label','outcome_unit')})
 n=len(data['y']);q=len(data['names'])
 if not 30<=n<=2000 or not 1<=q<=32:raise ValueError('BCF requires 30 to 2,000 complete subjects and 1 to 32 pre-exposure covariates')
 if min(np.sum(data['a']==0),np.sum(data['a']==1))<10:raise ValueError('BCF requires at least ten observed subjects in each exposure group')
 if n*cfg['draws']*cfg['chains']>20_000_000:raise ValueError('BCF posterior draw matrix exceeds its resource budget')
 if cfg['propensity_mode']=='supplied':
  pi=numeric_array(payload.get('propensity'),'propensity',1)
  if pi.shape!=(data['input_n'],) or not np.isfinite(pi).all() or ((pi<=0)|(pi>=1)).any():raise ValueError('Supplied propensity must align with every original sample and lie strictly between 0 and 1')
  source_ids=causal._ids(payload['sample_ids'],data['input_n'],'sample_ids')
  lookup=dict(zip(source_ids,pi));data['propensity']=np.array([lookup[s] for s in data['ids']])
 return data,cfg

def validate_input(payload,config=None):
 d,c=_prepare(payload,config)
 return {'status':'READY','analysis_n':len(d['y']),'covariate_n':len(d['names'])}

def _propensity(C,a,cfg):
 n=len(a);fold=np.empty(n,int);rng=np.random.default_rng(cfg['seed'])
 for value in (0,1):
  idx=np.flatnonzero(a==value);rng.shuffle(idx);fold[idx]=np.arange(len(idx))%cfg['folds']
 scores=np.empty(n);receipts=[]
 for f in range(cfg['folds']):
  tr=fold!=f;te=~tr;means=C[tr].mean(axis=0);scales=C[tr].std(axis=0);scales[scales<1e-12]=1
  Z=np.column_stack([np.ones(tr.sum()),(C[tr]-means)/scales]);zt=np.column_stack([np.ones(te.sum()),(C[te]-means)/scales])
  inv=1/cfg['propensity_prior_sd']**2
  def fun(b):
   v=Z@b;return float(np.logaddexp(0,v).sum()-a[tr]@v+.5*inv*(b@b))
  def jac(b):return Z.T@(special.expit(Z@b)-a[tr])+inv*b
  opt=optimize.minimize(fun,np.zeros(Z.shape[1]),jac=jac,method='BFGS',options={'gtol':1e-6,'maxiter':500})
  if not opt.success and np.linalg.norm(jac(opt.x))>1e-4:raise ValueError('Propensity model did not converge')
  scores[te]=special.expit(zt@opt.x);receipts.append({'fold':f+1,'train_n':int(tr.sum()),'test_n':int(te.sum()),'train_ids_index':np.flatnonzero(tr).tolist(),'test_ids_index':np.flatnonzero(te).tolist(),'index_space':'complete_case_input_order','scaling':'training_fold_only','converged':bool(opt.success)})
 if ((scores<=0)|(scores>=1)).any():raise ValueError('Estimated propensities reach numerical 0/1; inspect overlap or supply an independently fitted propensity')
 return scores,receipts

def analyze_forest(payload,config=None,outdir=None):
 d,cfg=_prepare(payload,config)
 pi,folds=(d['propensity'],[]) if cfg['propensity_mode']=='supplied' else _propensity(d['C'],d['a'],cfg)
 native=run_native('bayesian_causal_forest',{'sample_ids':d['ids'],'outcome':d['y'].tolist(),'exposure':d['a'].tolist(),'covariates':d['C'].tolist(),'propensity':pi.tolist()},cfg,outdir)
 ds=native.get('chain_diagnostics',[]);ds=[ds] if isinstance(ds,dict) else ds
 # Diagnostics are reported, never silently converted into evidence of convergence.
 def diagnostic_passed(r):
  values=[r.get(k) for k in ('rhat','ess_bulk','ess_tail')]
  return all(isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) for v in values) and values[0]<=1.01 and min(values[1:])>=100*cfg['chains']
 expected_variables={'effect','sigma'}|{'CATE_'+str(i+1) for i in range(len(d['y']))}
 quality=len(ds)==len(expected_variables) and {r.get('variable') for r in ds}==expected_variables and all(diagnostic_passed(r) for r in ds)
 ranges={str(int(a)):[float(pi[d['a']==a].min()),float(pi[d['a']==a].max())] for a in (0,1)}
 overlap=[max(ranges['0'][0],ranges['1'][0]),min(ranges['0'][1],ranges['1'][1])]
 summary={**native['summary'],'estimand':cfg['estimand'],'credible_mass':cfg['credible_mass'],'unit':cfg['outcome_unit']}
 return {'schema':'oryvia.bayesian_causal_forest.v1','status':'complete' if quality else 'partial','summary':summary,'rows':native['rows'],'chain_diagnostic_rows':ds,'excluded_rows':d['excluded'],
 'diagnostics':{'analysis_n':len(d['y']),'input_n':d['input_n'],'mcmc_diagnostics_passed':quality,'diagnostic_rule':'rank-normalized Rhat <= 1.01, bulk and tail ESS >= 100 per chain for standardized effect, sigma and every reported individual contrast','propensity_ranges':ranges,'propensity_range_intersection':overlap,'no_common_range':overlap[0]>overlap[1],'overlap_tail_n':int(((pi<.05)|(pi>.95)).sum()),'propensity_clip_applied':False,'kinship_used':False},
 'propensity_fold_rows':folds,'parameters':cfg,'native':native['native'],'formulas':FORMULAS,'references':REFERENCES,
 'scope':'Nonlinear standardized exposure contrasts under the recorded adjustment set. A causal interpretation requires consistency, conditional exchangeability and positivity. A Hap exposure is not by itself an intervention on an individual gene. MCMC intervals condition on the supplied or cross-fitted propensity estimates.',
 'parameter_origin':'Native BCF tree-prior defaults (200 prognostic trees, 50 effect trees); user-selected MCMC budget and exact per-run diagnostics. Built-in propensity uses a stated Normal(0, 2.5²) coefficient prior on training-standardized covariates; no outcome enters propensity fitting.'}

def example(method_id='bayesian_causal_forest'):
 rng=np.random.default_rng(31);C=rng.normal(size=(120,3));pi=special.expit(.4*C[:,0]);a=rng.binomial(1,pi);y=C[:,0]+.5*C[:,1]**2+a*(.8+.4*(C[:,2]>0))+rng.normal(0,.7,120)
 return {'method_id':method_id,'payload':{'sample_ids':['M'+str(i+1) for i in range(120)],'outcome':y.tolist(),'exposure':a.tolist(),'covariates':C.tolist(),'covariate_names':['pre1','pre2','pre3'],'outcome_name':'synthetic_trait','exposure_name':'synthetic_exposure'},'config':{'estimand':'ATE','design':'observational','preexposure_rationale':'Synthetic baseline covariates precede exposure','exposure_definition':'Simulated binary exposure','burnin':4000,'draws':8000,'chains':4},'synthetic':True}
