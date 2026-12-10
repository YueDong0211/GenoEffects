"""Fixed-design, declared-truth repeated-sampling coefficient interval audit.

This bench measures coverage; it does not retune a model until coverage passes.
Exact duplicated columns are audited as a group-total coefficient, never as
separately observed member effects. Native horseshoe is opt-in and diagnostic gated.
"""
from __future__ import annotations
import argparse
import copy
import importlib
import json
import math
from pathlib import Path
from numbers import Real

import numpy as np
from scipy import linalg, stats
import estimable_gls
from bayesian_joint import analyze_joint, parameters as joint_parameters, _column_standardization, _adjustment_basis
from phenotype_validation import _numeric, _identifiers, _integer, _clean, _digest
from gxe_mixed import _write

METHOD_ID='sparse_calibration'
SCHEMA='oryvia.sparse_calibration.v1'
INTERVAL_SOURCES={
    'bayesian_joint':('conditional_student','finite_prior_mixture','bias_aware_pointwise',
                      'bias_aware_simultaneous','fixed_shape_gls_reference','estimable_contrast_gls'),
    'bayesian_horseshoe':('native_horseshoe',),
    'gaussian_ols_reference':('ols_t',),
}
PAYLOAD_KEYS={'sample_ids','genotype','marker_ids','covariates','covariate_names','kinship','scenarios','provenance','config'}
CONFIG_KEYS={'replicates','credible_mass','mc_confidence_level','seed','models','native_confirmed','genotype_missing_policy'}
LIMITS={'max_samples':300,'max_markers':256,'max_replicates':500,'max_native_replicates':30,'max_work':2000000000}
REFERENCES=[
    {'id':'Morris2019','title':'Morris TP, White IR, Crowther MJ (2019). Using simulation studies to evaluate statistical methods. Statistics in Medicine 38:2074–2102.',
     'url':'https://pmc.ncbi.nlm.nih.gov/articles/PMC6492164/','supports':'Prespecify aims, data-generating mechanisms, estimands, methods and performance measures; report Monte Carlo uncertainty and failed fits.'},
    {'id':'ClopperPearson1934','title':'Clopper CJ, Pearson ES (1934). The use of confidence or fiducial limits illustrated in the case of the binomial. Biometrika 26:404–413.',
     'url':'https://doi.org/10.1093/biomet/26.4.404','supports':'Exact binomial confidence limits for per-target coverage indicators across independently generated repetitions.'},
    {'id':'HoerlKennard1970','title':'Hoerl AE, Kennard RW (1970). Ridge Regression: Biased Estimation for Nonorthogonal Problems. Technometrics 12:55–67.',
     'url':'https://doi.org/10.1080/00401706.1970.10488634','supports':'Ridge shrinkage provides the joint model being audited, rather than a guarantee of frequentist interval coverage.'},
    {'id':'Carvalho2010','title':'Carvalho CM, Polson NG, Scott JG (2010). The horseshoe estimator for sparse signals. Biometrika 97:465–480.',
     'url':'https://doi.org/10.1093/biomet/asq017','supports':'Optional global-local sparse prior. Actual native sampler diagnostics determine interval eligibility in each repetition.'},
    {'id':'SciPyT','title':'SciPy: Student t distribution.','url':'https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.t.html',
     'supports':'Independent full-rank Gaussian OLS reference intervals with estimated residual scale.'},
    {'id':'GneitingRaftery2007','title':'Gneiting T, Raftery AE (2007). Strictly Proper Scoring Rules, Prediction, and Estimation. JASA 102:359–378.',
     'url':'https://sites.stat.washington.edu/people/raftery/Research/PDF/Gneiting2007jasa.pdf',
     'supports':'The interval score combines width and out-of-interval error. Here it is a descriptive fixed-truth simulation loss, not a proof of properness or coverage for fixed coefficients.'},
    {'id':'VanDerPas2017','title':'van der Pas S, Szabo B, van der Vaart A (2017). Uncertainty Quantification for the Horseshoe. Bayesian Analysis 12:1221–1274.',
     'url':'https://arxiv.org/abs/1607.01892',
     'supports':'Adaptive shrinkage uncertainty can fail for intermediate signals; normal-means theory is not a uniform coverage guarantee for the present correlated regression.'},
]
REFERENCES += estimable_gls.REFERENCES
FORMULAS = [{'id': 'calibration.generator',
  'latex': 'y^{(r)}=\\alpha+C\\gamma+X_{\\mathrm{fixed}}\\beta^{\\mathrm{truth}}+\\epsilon^{(r)},\\quad\\epsilon^{(r)}\\sim '
           'N(0,\\sigma^2[(1-h)I+hK_0])',
  'meaning': 'Truth is an explicitly declared benchmark on original dosage units, fixed before simulation, not '
             'a biological effect estimate or a draw from the tested prior.',
  'symbols': ['r=1,…,R: independent phenotype repetitions; n: fixed samples; X_fixed∈Rⁿˣᵖ: submitted '
              'original-unit genotype matrix after its explicitly chosen fixed imputation policy.',
              'α: declared intercept; C∈Rⁿˣᵈ: supplied adjustment columns without the intercept; γ∈Rᵈ: '
              'declared nuisance coefficients; β_truth∈Rᵖ: prespecified benchmark coefficient vector.',
              'σ=noise_sd>0: declared noise SD; 0≤h≤0.99: declared simulation covariance fraction; K₀: fixed '
              'PSD relationship matrix with mean diagonal one.',
              'Within a repetition ε^(r) has the declared covariance, and independent random-number streams '
              'generate different repetitions. All tested methods receive the same generated y^(r) for paired '
              'comparison.',
              'For an exact alias group G_j, the identifiable benchmark target is '
              'β_truth_group,j=Σ_{k∈G_j}β_truth_k; member effects are not separately scored as identified '
              'effects.'],
  'units': 'y^(r), α and ε^(r) have phenotype units; β_truth is phenotype per original genotype unit; γ '
           'follows its nuisance-column units; σ is phenotype SD and σ² is variance. K₀,h are dimensionless.',
  'assumptions': ['Truth, scenarios, candidate groups, preprocessing policy, methods and interval sources are '
                  'fixed before generating or inspecting the simulated outcomes.',
                  'The generator is a declared Gaussian fixed-design benchmark, not an estimate of biological '
                  'truth and not a draw from each tested model’s own prior.',
                  'Missing genotype values require an explicit fixed-column-mean policy; the same frozen '
                  'design is used for every method and repetition.',
                  'The simulation covariance can intentionally differ from an analyzed covariance; '
                  'scenario/model contracts retain that mismatch rather than claiming nominal calibration.'],
  'reference_urls': ['https://pmc.ncbi.nlm.nih.gov/articles/PMC6492164/']},
 {'id': 'calibration.coverage',
  'latex': '\\widehat{\\mathrm{coverage}}_j=R^{-1}\\sum_{r=1}^R1\\{\\mathrm{valid}_{jr}\\}\\,1\\{L_{jr}\\le\\beta_j^{\\mathrm{truth}}\\le '
           'U_{jr}\\}',
  'meaning': 'Missing intervals and diagnostic failures are never counted as covered. Also report conditional '
             'coverage among valid intervals and its denominator.',
  'symbols': ['j: one fixed original-column or exact-alias aggregate target; R: all requested independent '
              'phenotype repetitions, including failed or unavailable fits.',
              'valid_jr: finite ordered endpoints for the requested interval source, with required '
              'fitting/sampling diagnostics satisfied; L_jr,U_jr: original-unit interval endpoints.',
              'β_truth_j: fixed declared target; the success indicator is one only when an admissible interval '
              'contains that truth, and zero for a missing/failed interval.',
              'N_valid,j=Σ_r1{valid_jr}; conditional-valid coverage uses the same covered count divided by '
              'N_valid,j. Both denominators, counts and failed counts are returned; N_valid,j=0 gives no '
              'conditional estimate.'],
  'units': 'Truth and endpoints use the same original coefficient unit. Coverage and valid fractions are '
           'dimensionless repetition-level proportions; R and N_valid,j count repetitions, not samples, chains '
           'or markers.',
  'assumptions': ['Independent repetitions share one frozen truth and design. An interval may be a model-based '
                  'credible interval or a confidence interval; its repeated-sampling coverage is measured '
                  'without conflating the two definitions.',
                  'All-requested coverage counts computational and diagnostic failures as unsuccessful; '
                  'conditional-valid coverage describes the subset that returned admissible intervals and can '
                  'be selection-biased.',
                  'Per-target Clopper–Pearson bounds quantify Monte Carlo uncertainty for that Bernoulli '
                  'success definition; no method is retuned to force a favorable count.'],
  'reference_urls': ['https://pmc.ncbi.nlm.nih.gov/articles/PMC6492164/',
                     'https://doi.org/10.1093/biomet/26.4.404']},
 {'id': 'calibration.mcse',
  'latex': '\\mathrm{MCSE}(\\hat p_j)=\\sqrt{\\hat p_j(1-\\hat p_j)/R},\\quad\\mathrm{MCSE}(\\bar '
           'c)=\\mathrm{SD}(c_1,\\ldots,c_R)/\\sqrt R',
  'meaning': 'Per-target repetitions are independent. Active/zero summaries average coverage within each '
             'repetition first, so correlated markers are not treated as independent binomial trials.',
  'symbols': ['p̂_j: per-target covered fraction among the R requested repetitions. The first MCSE is the '
              'Bernoulli plug-in estimate √(p̂_j(1−p̂_j)/R).',
              'c_r: mean of the covered indicators across a prespecified active/zero or identifiability '
              'stratum within repetition r; correlated target indicators are averaged before estimating Monte '
              'Carlo uncertainty.',
              'c̄=R⁻¹Σ_rc_r; SD(c₁,…,c_R): sample SD with denominator R−1; the second MCSE estimates the SE of '
              'that repetition-level mean when R>1.',
              'The conditional-valid per-target summary uses its own N_valid,j denominator, and numeric '
              'interval-score summaries retain their separate available count. R=1 yields no sample-SD-based '
              'stratum MCSE.'],
  'units': 'Both MCSE values have the same dimensionless proportion unit as the corresponding coverage '
           'estimate. The independent uncertainty unit is a generated phenotype repetition, not a genotype '
           'column or a pooled coefficient trial.',
  'assumptions': ['The requested repetition count is fixed in advance and independent Gaussian/noise streams '
                  'define independent repetitions.',
                  'A plug-in Bernoulli MCSE of zero at p̂=0 or 1 does not prove zero simulation uncertainty; '
                  'the exact binomial interval is also retained.',
                  'Within-repetition dependence between markers, alias groups or methods is preserved; '
                  'treating all target×repetition cells as independent binomial trials would understate '
                  'uncertainty.'],
  'reference_urls': ['https://pmc.ncbi.nlm.nih.gov/articles/PMC6492164/',
                     'https://doi.org/10.1093/biomet/26.4.404']},
 {'id': 'calibration.family',
  'latex': '\\widehat{\\mathrm{coverage}}_{\\mathrm{family}}=R^{-1}\\sum_r\\prod_{j\\in\\mathcal '
           'J}1\\{\\mathrm{valid}_{jr},\\ L_{jr}\\le\\beta_j^{\\mathrm{truth}}\\le U_{jr}\\}',
  'meaning': 'The fixed family contains all varying original-column alias groups; a missing interval makes '
             'that whole repetition unsuccessful. Pointwise intervals do not acquire a simultaneous guarantee '
             'from this diagnostic.',
  'symbols': ['𝒥: all varying submitted original-column alias groups, frozen before outcomes; constant columns '
              'do not define this coefficient family. Varying but nonidentifiable groups remain in it.',
              'R: requested independent phenotype repetitions. For each r, the product is one only if every '
              'j∈𝒥 has a valid interval containing its aggregate fixed truth.',
              'A missing, invalid, diagnostic-failed or nonestimable target makes the complete-family success '
              'zero for that repetition; N_valid,family counts repetitions with all family intervals valid.',
              'All-requested and conditional-valid family proportions and binomial uncertainty are returned '
              'with their own denominators; family success is one Bernoulli outcome per repetition.'],
  'units': 'Family coverage and its MCSE are dimensionless. Family size counts unique varying groups; its '
           'uncertainty sample size counts phenotype repetitions and never equals R×|𝒥|.',
  'assumptions': ['The family is declared independently of outcomes and is held unchanged across methods, '
                  'repetitions and interval sources.',
                  'This audit can measure simultaneous coverage of pointwise intervals, but measurement does '
                  'not grant those intervals a nominal simultaneous guarantee.',
                  'Only an eligible simultaneous bias-aware source with satisfied external bounds carries its '
                  'stated family-coverage argument; Gaussian t or posterior marginal intervals have diagnostic '
                  'family coverage here.'],
  'reference_urls': ['https://pmc.ncbi.nlm.nih.gov/articles/PMC6492164/',
                     'https://doi.org/10.1093/biomet/26.4.404']},
 {'id': 'calibration.interval_score',
  'latex': '\\mathrm{IS}_{\\alpha}(L,U;\\beta)=(U-L)+\\frac{2}{\\alpha}(L-\\beta)_++\\frac{2}{\\alpha}(\\beta-U)_+',
  'meaning': 'A descriptive fixed-truth loss records both interval width and noncoverage. It does not tune the '
             'tested procedure or establish that a fixed parameter is a random predictive target.',
  'symbols': ['α=1−credible_mass∈(0,1): common nominal tail probability; L≤U: valid fixed-target coefficient '
              'interval; β: declared benchmark coefficient truth.',
              '(x)_+=max(x,0); U−L: width cost; the remaining terms penalize lower and upper misses with '
              'weight 2/α.',
              'The loss is computed per target and repetition only for valid intervals with finite numeric '
              'score; mean_interval_score_given_numeric reports its own available denominator.'],
  'units': 'The score has coefficient units, matching width and miss distances. α is dimensionless. Scores '
           'from different trait/genotype scales require an explicit common scaling before numerical '
           'aggregation.',
  'assumptions': ['The score is a descriptive loss for a fixed coefficient truth in this simulation, and is '
                  'never used to tune the evaluated procedure inside the same benchmark.',
                  'Proper predictive interval-score theory concerns a random predictive target and its '
                  'quantiles; it is not automatically a theorem for coverage of a fixed unknown coefficient.',
                  'Failed or overflowing scores remain unavailable and are not replaced by zero or silently '
                  'omitted from the reported denominator.'],
  'reference_urls': ['https://sites.stat.washington.edu/people/raftery/Research/PDF/Gneiting2007jasa.pdf',
                     'https://pmc.ncbi.nlm.nih.gov/articles/PMC6492164/']},
 {'id': 'calibration.weak_prior_limit',
  'latex': '\\nu=n-q,\\quad '
           'r=n-q-p,\\quad\\lim_{\\lambda\\downarrow0}\\frac{H_{\\mathrm{conditional}}}{H_{\\mathrm{GLS}}}=\\sqrt{r/\\nu}\\,\\frac{t_{\\nu,1-\\alpha/2}}{t_{r,1-\\alpha/2}},\\quad\\lim\\mathrm{coverage}=2F_{t_r}(t_{\\nu,1-\\alpha/2}\\sqrt{r/\\nu})-1',
  'meaning': 'For a fixed full-rank Gaussian design and correct fixed covariance, n is sample size, q nuisance '
             'rank, p retained marker-group count, r positive residual df, H interval half-width, t a Student '
             'quantile and F its CDF. The implemented prior b|sigma^2~N(0,sigma^2/lambda I) retains its sigma '
             'normalization: its weak-penalty limit has df n-q, unlike flat-coefficient-prior GLS df n-q-p. '
             'Weak penalties or finite integration do not automatically repair fixed-truth coverage.',
  'symbols': ['n: fixed observations; q: nuisance rank including the intercept; p: full-rank unique varying '
              'marker-group count; ν=n−q and r=n−q−p>0.',
              'λ↓0: weak-ridge-penalty limit of the implemented proper conditional prior b|σ²∼N(0,σ²λ⁻¹I_p), '
              'retaining its σ-dependent normalization at every positive λ.',
              'H_conditional and H_GLS: marginal interval half-widths for the same identified coefficient, at '
              'the same central mass 1−α and fixed correct covariance shape.',
              't_{d,a}: a-quantile of Student t with d degrees of freedom; F_{t_r}: CDF of that distribution. '
              'The GLS variance scale is RSS/r while the limiting conditional posterior scale uses RSS/ν.'],
  'units': 'The half-width ratio and limiting coverage are dimensionless; each half-width itself has '
           'coefficient units. This H denotes interval half-width, not the joint ridge resolution matrix.',
  'assumptions': ['Full-rank fixed Gaussian mean design, correct outcome-independent positive-definite '
                  'covariance shape, resolved residual variation, p>0 and r>0 are required.',
                  'The limit is an analytic repeated-noise calculation at fixed truth; the limiting Student '
                  'posterior has ν degrees of freedom, rather than the r degrees of an independently '
                  'flat-coefficient-prior GLS analysis.',
                  'A proper marker prior made increasingly diffuse is not the same operation as replacing it '
                  'by a σ-independent flat coefficient prior. The formula does not apply to high-dimensional '
                  'or rank-deficient coefficient directions.',
                  'Neither weak shrinkage, finite hyperparameter integration nor strong predictive performance '
                  'alone establishes nominal fixed-truth coefficient coverage.'],
  'reference_urls': ['https://sites.stat.columbia.edu/gelman/book/',
                     'https://pmc.ncbi.nlm.nih.gov/articles/PMC6492164/']}]


FORMULAS += estimable_gls.FORMULAS


import eb_group_intervals
PAYLOAD_KEYS.add('effect_calibration')
FORMULAS.extend(eb_group_intervals.FORMULAS)
REFERENCES.extend(eb_group_intervals.REFERENCES)


def _number(value,name,lo=None,hi=None):
    if isinstance(value,(bool,np.bool_)) or not isinstance(value,Real) or not math.isfinite(value):raise ValueError(name+' must be finite numeric')
    v=float(value)
    if (lo is not None and v<lo) or (hi is not None and v>hi):raise ValueError(name+' outside supported range')
    return v


def _settings(config):
    allowed={'replicates','credible_mass','mc_confidence_level','seed','models','native_confirmed','genotype_missing_policy'}
    if config is None:config={}
    if not isinstance(config,dict) or set(config)-allowed:raise ValueError('Unknown sparse calibration settings')
    c={'replicates':100,'credible_mass':.95,'mc_confidence_level':.95,'seed':20261022,
       'models':[{'model_id':'joint_reml','method_id':'bayesian_joint','config':{'mode':'default'}},
                 {'model_id':'ols_reference','method_id':'gaussian_ols_reference','config':{}}],
       'native_confirmed':False,'genotype_missing_policy':'error'}
    c.update(copy.deepcopy(config))
    c['replicates']=_integer(c['replicates'],'replicates',1,LIMITS['max_replicates']);c['seed']=_integer(c['seed'],'seed',0,2147483647)
    for key in ('credible_mass','mc_confidence_level'):
        c[key]=_number(c[key],key)
        if not .5<c[key]<.9999:raise ValueError(key+' must be between .5 and .9999')
    if c['genotype_missing_policy'] not in ('error','fixed_column_mean'):raise ValueError('genotype_missing_policy must be error or fixed_column_mean')
    if not isinstance(c['native_confirmed'],bool):raise ValueError('native_confirmed must be Boolean')
    if not isinstance(c['models'],list) or not 1<=len(c['models'])<=4:raise ValueError('Select 1–4 prespecified models')
    ids=[]
    for model in c['models']:
        if not isinstance(model,dict) or set(model)-{'model_id','method_id','config','interval_source'}:raise ValueError('Each model declares model_id, method_id, config and optional interval_source')
        model.setdefault('model_id',model.get('method_id'));model.setdefault('config',{})
        if not isinstance(model['model_id'],str) or not model['model_id'].strip() or len(model['model_id'])>120:raise ValueError('model_id requires nonempty text')
        ids.append(model['model_id']);mid=model.get('method_id')
        if mid not in ('bayesian_joint','bayesian_horseshoe','gaussian_ols_reference'):raise ValueError('Unsupported calibration model')
        model.setdefault('interval_source',INTERVAL_SOURCES[mid][0])
        source=model['interval_source']
        if not isinstance(source,str) or source not in INTERVAL_SOURCES[mid]:raise ValueError('interval_source does not belong to the selected method')
        if not isinstance(model['config'],dict):raise ValueError('Model config must be an object')
        if 'credible_mass' in model['config'] and model['config']['credible_mass']!=c['credible_mass']:raise ValueError('All models must use the declared common interval mass')
        if mid=='gaussian_ols_reference' and model['config']:raise ValueError('OLS reference has no tunable settings')
        if source=='finite_prior_mixture' and model['config'].get('hyperparameter_prior') is None:raise ValueError('finite_prior_mixture requires an explicitly declared hyperparameter_prior')
        if source.startswith('bias_aware_'):
            bias=model['config'].get('bias_aware_ci')
            if not isinstance(bias,dict):raise ValueError('Bias-aware interval sources require bias_aware_ci declarations')
            if bias.get('confidence_level')!=c['credible_mass']:raise ValueError('Bias-aware confidence_level must match the common interval mass')
        if mid=='bayesian_horseshoe' and (c['native_confirmed'] is not True or c['replicates']>LIMITS['max_native_replicates']):raise ValueError('Native horseshoe requires explicit native_confirmed and at most 30 repetitions')
        if mid=='bayesian_horseshoe' and not {'burnin','draws','thin','chains'}<=set(model['config']):raise ValueError('Declare native burnin, draws, thin and chains explicitly for a simulation benchmark')
    if len(set(ids))!=len(ids):raise ValueError('model_id must distinguish all prespecified models')
    return c


def _validate(payload,config):
    keys={'sample_ids','genotype','marker_ids','covariates','covariate_names','kinship','scenarios','provenance','config'}
    if not isinstance(payload,dict) or set(payload)-keys:raise ValueError('Unknown sparse calibration payload fields; provide fixed X and benchmark scenarios, not observed outcomes')
    if config is not None and 'config' in payload:raise ValueError('Supply config either separately or within payload')
    c=_settings(payload.get('config') if config is None else config)
    samples=_identifiers(payload.get('sample_ids'),'sample_ids');markers=_identifiers(payload.get('marker_ids'),'marker_ids');n,p=len(samples),len(markers)
    if not 16<=n<=LIMITS['max_samples'] or p>LIMITS['max_markers']:raise ValueError('Calibration requires 16–300 materials and at most 256 markers')
    if n*n*p*c['replicates']*len(c['models'])>LIMITS['max_work']:raise ValueError('Calibration dimensions/repetitions exceed the local work budget')
    X=_numeric(payload.get('genotype'),'genotype',(n,p),True)
    if np.any((X<0)|(X>2)):raise ValueError('Fixed genotype design must contain original diploid 0–2 dosages or null')
    missing=~np.isfinite(X)
    if missing.any() and c['genotype_missing_policy']=='error':raise ValueError('Missing X requires an explicit fixed_column_mean simulation policy')
    counts=np.isfinite(X).sum(0)
    if np.any(counts==0):raise ValueError('Simulation cannot define an entirely missing design column')
    means=np.nansum(X,0)/counts;X=np.where(np.isfinite(X),X,means)
    raw=payload.get('covariates',[[] for _ in samples])
    if not isinstance(raw,list) or len(raw)!=n or any(not isinstance(v,list) for v in raw):raise ValueError('covariates must align with materials')
    q=len(raw[0]);C=_numeric(raw,'covariates',(n,q),False)
    if q>12 or np.any(np.abs(C)>1e8):raise ValueError('Covariate dimensions/magnitude exceed the simulation limit')
    names=payload.get('covariate_names',[])
    if q:names=_identifiers(names,'covariate_names',q)
    elif names!=[]:raise ValueError('covariate_names must match columns')
    D=np.column_stack([np.ones(n),C])
    if np.linalg.matrix_rank(D)!=D.shape[1] or n-D.shape[1]<8:raise ValueError('Fixed nuisance design must have full rank and at least eight residual dimensions')
    K=None
    if 'kinship' in payload:
        K=_numeric(payload['kinship'],'kinship',(n,n),False)
        scale=float(np.max(np.abs(K)))
        if scale<=0:raise ValueError('kinship must be positive semidefinite with positive mean diagonal')
        K=K/scale
        if not np.allclose(K,K.T,rtol=1e-8,atol=1e-10):raise ValueError('kinship must be symmetric')
        eig,U=linalg.eigh((K+K.T)/2)
        if eig.min() < -1e-8*np.max(np.abs(eig)) or np.diag(K).mean()<=0:raise ValueError('kinship must be positive semidefinite with positive mean diagonal')
        K=(U*np.maximum(eig,0))@U.T;K/=np.diag(K).mean()
    scenarios=payload.get('scenarios')
    if not isinstance(scenarios,list) or not 1<=len(scenarios)<=8:raise ValueError('Declare 1–8 scenarios before fitting')
    declared=[];scenario_ids=[]
    for scenario in scenarios:
        allowed={'scenario_id','kind','beta','active_marker_ids','effect_size','noise_sd','noise_h2','intercept','covariate_beta','benchmark_truth_confirmed'}
        if not isinstance(scenario,dict) or set(scenario)-allowed:raise ValueError('Unknown scenario fields')
        sid=scenario.get('scenario_id')
        if not isinstance(sid,str) or not sid.strip() or len(sid)>120:raise ValueError('scenario_id requires nonempty text')
        scenario_ids.append(sid);kind=scenario.get('kind')
        if kind not in ('explicit','null','sparse','dense'):raise ValueError('scenario kind must be explicit, null, sparse or dense')
        if scenario.get('benchmark_truth_confirmed') is not True:raise ValueError('Confirm that scenario truth is a simulation benchmark, not an estimated biological effect')
        if kind=='explicit':
            beta=_numeric(scenario.get('beta'),'truth beta',(p,),False)
            if 'active_marker_ids' in scenario or 'effect_size' in scenario:raise ValueError('Explicit beta cannot be combined with generated scenario settings')
        else:
            if 'beta' in scenario:raise ValueError('beta belongs to explicit scenarios')
            beta=np.zeros(p)
            if kind!='null':
                size=_number(scenario.get('effect_size'),'effect_size',1e-8,1e4)
                active=markers if kind=='dense' else scenario.get('active_marker_ids')
                if not isinstance(active,list) or not active or any(v not in markers for v in active) or len(set(active))!=len(active):raise ValueError('Sparse scenarios require unique active_marker_ids from the original panel')
                if kind=='sparse' and len(active)>=p:raise ValueError('A sparse scenario must retain at least one zero coefficient')
                for j,marker in enumerate(active):beta[markers.index(marker)]=size*(1 if j%2==0 else -1)
            elif 'effect_size' in scenario or 'active_marker_ids' in scenario:raise ValueError('Null scenarios contain no generated effects')
        if np.any(np.abs(beta)>1e4):raise ValueError('Truth beta magnitude exceeds supported scale')
        noise=_number(scenario.get('noise_sd'),'noise_sd',1e-8,1e6);h=_number(scenario.get('noise_h2',0.),'noise_h2',0.,.99)
        if h>0 and K is None:raise ValueError('Positive noise_h2 requires supplied kinship')
        gamma=_numeric(scenario.get('covariate_beta',[0.]*q),'covariate_beta',(q,),False)
        if np.any(np.abs(gamma)>1e4):raise ValueError('covariate_beta magnitude exceeds supported scale')
        declared.append({'scenario_id':sid,'kind':kind,'truth_beta':beta.tolist(),'noise_sd':noise,'noise_h2':h,
            'intercept':_number(scenario.get('intercept',0.),'intercept',-1e8,1e8),'covariate_beta':gamma.tolist(),
            'truth_scale':'phenotype unit per original genotype unit','benchmark_truth_confirmed':True,
            'construction':'explicit fixed coefficients' if kind=='explicit' else 'zero coefficients' if kind=='null' else 'declared original IDs with alternating signs; no prior draws'})
    if len(set(scenario_ids))!=len(scenario_ids):raise ValueError('scenario_id must be unique')
    if n*n*p*c['replicates']*len(c['models'])*len(scenarios)>LIMITS['max_work']:raise ValueError('Scenario count exceeds the calibration work budget')
    try:json.dumps(payload,allow_nan=False)
    except (TypeError,ValueError,RecursionError):raise ValueError('Inputs must be finite JSON values') from None
    return c,samples,markers,X,C,D,K,declared,int(missing.sum()),names


def _targets(X,D,markers):
    groups={}
    for j in range(X.shape[1]):
        # Exact numeric equality includes +0 and -0; no approximate clustering.
        key=np.ascontiguousarray(np.where(X[:,j]==0.,0.,X[:,j])).tobytes()
        groups.setdefault(key,[]).append(j)
    values=list(groups.values());representatives=np.array([g[0] for g in values])
    moments=_column_standardization(X);scales=moments['scales']
    varying=[k for k,g in enumerate(values) if scales[g[0]]>0]
    Z=moments['standardized'][:,representatives[varying]]
    _,_,C,_,_,_=_adjustment_basis(D[:,1:])
    factor=estimable_gls.factor_design(np.column_stack([C,Z]),np.eye(len(X)))
    geometry={k:estimable_gls.contrast_geometry(factor,{'coordinate':C.shape[1]+j}) for j,k in enumerate(varying)}
    result=[]
    for k,group in enumerate(values):
        variable=bool(scales[group[0]]>0)
        identified=variable and geometry[k]['estimable']
        result.append({'target_id':markers[group[0]],'members':[markers[j] for j in group],
            'indices':group,'target_kind':'alias_group_total' if len(group)>1 else 'single_column',
            'design_status':'identifiable' if identified else 'not_likelihood_identifiable',
            'has_variation':variable,'attribution':'sum of member coefficients; individual members not identifiable' if len(group)>1 else 'original column coefficient'})
    return result


def _ols(payload,mass):
    X=np.array(payload['genotype'],float);C=np.array(payload.get('covariates',[[] for _ in payload['sample_ids']]),float)
    D=np.column_stack([np.ones(len(X)),C]);targets=_targets(X,D,payload['marker_ids']);valid=[t for t in targets if t['has_variation']]
    A=np.column_stack([D,X[:,[t['indices'][0] for t in valid]]]);n,p=A.shape
    if n<=p+2 or np.linalg.matrix_rank(A)!=p:raise ValueError('OLS reference requires an identifiable full-rank coefficient design and positive residual degrees of freedom')
    y=np.array(payload['phenotype']);inv=linalg.inv(A.T@A);coef=inv@(A.T@y);res=y-A@coef;sigma2=float(res@res)/(n-p)
    if sigma2<=0:raise ValueError('OLS reference has no residual variance')
    critical=float(stats.t.ppf((1+mass)/2,n-p));rows=[]
    for k,t in enumerate(valid):
        j=D.shape[1]+k;se=float(np.sqrt(sigma2*inv[j,j]));mean=float(coef[j])
        rows.append({'marker_id':t['target_id'],'members':t['members'],'mean':mean,'lower':mean-critical*se,'upper':mean+critical*se})
    return {'status':'complete','rows':rows,'diagnostics':{'reference':'ordinary Gaussian t confidence intervals, not Bayesian credible intervals','residual_df':n-p}}


def _native_status(models):
    if not any(m['method_id']=='bayesian_horseshoe' for m in models):return {}
    native=importlib.import_module('bayesian_horseshoe');return {'bayesian_horseshoe':native.availability()}


def _fit(model,payload,mass,seed):
    mid=model['method_id'];config=copy.deepcopy(model['config'])
    if mid=='gaussian_ols_reference':return _ols(payload,mass)
    config.update(credible_mass=mass,seed=int(seed))
    if model['interval_source']=='estimable_contrast_gls':config['estimable_contrast_reference']=True
    if mid=='bayesian_joint':return analyze_joint(payload,config)
    return importlib.import_module('bayesian_horseshoe').analyze(payload,config)


def _model_preflight(model,mass,has_kinship):
    mid=model['method_id'];source=model['interval_source']
    if mid=='bayesian_joint':
        requested={**model['config'],'credible_mass':mass}
        if source=='estimable_contrast_gls':requested['estimable_contrast_reference']=True
        cfg=joint_parameters(requested,has_kinship)
        if source in ('fixed_shape_gls_reference','estimable_contrast_gls') and cfg['kinship_h2'] is None:
            raise ValueError(source+' requires a prespecified kinship_h2; same-outcome estimation is not a fixed-shape reference')
    elif mid=='bayesian_horseshoe':
        importlib.import_module('bayesian_horseshoe').parameters({**model['config'],'credible_mass':mass})


def _selected_intervals(model,result):
    """Read only the requested component; never fall back to conditional rows."""
    source=model['interval_source'];component=result;field='rows'
    if source=='finite_prior_mixture':
        field='hyperparameter_mixture';component=result.get(field)
        expected='complete'
    elif source.startswith('bias_aware_'):
        field='effect_interval_bias_aware';component=result.get(field)
        expected='computed'
    elif source=='fixed_shape_gls_reference':
        field='effect_interval_reference';component=result.get(field)
        expected='available'
    elif source=='estimable_contrast_gls':
        field='effect_interval_estimable_reference';component=result.get(field)
        expected='available'
    else:expected='complete'
    if not isinstance(component,dict) or component.get('status')!=expected:
        reason=component.get('reason') if isinstance(component,dict) else 'missing component'
        raise ValueError('Requested interval source unavailable: '+source+'; '+str(reason))
    if source in ('fixed_shape_gls_reference','estimable_contrast_gls') and component.get('covariance_shape_scope')!='fixed_declared':
        raise ValueError('Requested GLS reference did not retain its fixed covariance shape')
    selected=[]
    for row in component.get('rows',[]):
        item=copy.deepcopy(row)
        if source.startswith('bias_aware_'):
            prefix='simultaneous' if source=='bias_aware_simultaneous' else 'pointwise'
            item.update(mean=row.get('center'),lower=row.get(prefix+'_lower'),upper=row.get(prefix+'_upper'))
        selected.append(item)
    receipt={'interval_source':source,'result_path':field,'component_schema':component.get('schema'),
             'component_status':component.get('status'),'selected_rows_sha256':_digest(selected),
             'default_conditional_rows_used':field=='rows',
             'conditional_rows_scope':result.get('conditional_rows_scope'),
             'source_parameters':copy.deepcopy(component.get('prior',component.get('assumptions',{}))),
             'node_rows':copy.deepcopy(component.get('node_rows',[])),
             'target_diagnostics':copy.deepcopy(component.get('target_diagnostics',[])),
             'target_availability':component.get('target_availability'),
             'geometry':copy.deepcopy(component.get('geometry',{})),
             'references':copy.deepcopy(component.get('references',[])),
             'interval_type':component.get('interval_type',source),
             'coverage_scope':component.get('coverage_statement',component.get('calibration_scope',component.get('scope')))}
    return selected,receipt


def _scenario_contract(model,scenario,X,K,targets,D=None):
    """Design/truth check only; the synthetic y is deliberately not accepted."""
    source=model['interval_source'];n=len(X);truth=np.array(scenario['truth_beta'])
    result={'scenario_id':scenario['scenario_id'],'model_id':model['model_id'],'interval_source':source,
            'target':'original_unit_alias_group_joint_coefficient',
            'assumption_status':'no_uniform_fixed_truth_coverage_claim',
            'nominal_guarantee_applies_at_recorded_tolerance':None,
            'verification_scope':'declared synthetic design and truth only; not a verification of real biological assumptions',
            'candidate_selection':'fixed supplied design, independent of every generated phenotype',
            'truth_or_generated_outcome_used_for_tuning':False}
    if source not in ('bias_aware_pointwise','bias_aware_simultaneous','fixed_shape_gls_reference','estimable_contrast_gls','ols_t'):
        return result
    cfg=model['config'];h=float(cfg.get('kinship_h2',0.) or 0.) if K is not None else 0.
    V=(1-h)*np.eye(n)+(h*K if K is not None else 0.)
    true_h=scenario['noise_h2'];Vtrue=(1-true_h)*np.eye(n)+(true_h*K if K is not None else 0.)
    eps=np.finfo(float).eps
    if source in ('fixed_shape_gls_reference','estimable_contrast_gls','ols_t'):
        # Both shapes have mean diagonal one, so proportionality means equality.
        delta=float(linalg.norm(V-Vtrue));tol=128*eps*n*max(float(linalg.norm(V)),float(linalg.norm(Vtrue)))
        covariance_holds=bool(delta<=tol)
        raw_nuisance=np.empty((n,0)) if D is None else D[:,1:]
        _,_,nuisance,_,_,_=_adjustment_basis(raw_nuisance)
        varying=[t for t in targets if t['has_variation']]
        moments=_column_standardization(X)
        design=np.column_stack([nuisance,moments['standardized'][:,[t['indices'][0] for t in varying]]])
        factor=estimable_gls.factor_design(design,V)
        geometry=factor['public'];df_ok=geometry['residual_df']>0
        per_target=[]
        for k,target in enumerate(varying):
            identified=estimable_gls.contrast_geometry(factor,{'coordinate':nuisance.shape[1]+k})['estimable']
            applicable=bool(covariance_holds and df_ok and identified and
                            (source=='estimable_contrast_gls' or geometry['full_design_rank']))
            per_target.append({'target_id':target['target_id'],'estimable':bool(identified),
                               'nominal_pointwise_reference_conditions_satisfied':applicable})
        all_applicable=bool(per_target) and all(t['nominal_pointwise_reference_conditions_satisfied'] for t in per_target)
        some_applicable=any(t['nominal_pointwise_reference_conditions_satisfied'] for t in per_target)
        status='satisfied_at_recorded_tolerance' if all_applicable else 'satisfied_for_estimable_targets_only' if some_applicable else 'reference_conditions_not_satisfied'
        result.update(assumption_status=status,
                      nominal_guarantee_applies_at_recorded_tolerance=all_applicable,
                      nominal_guarantee_scope='All requested varying targets satisfy pointwise reference conditions; this Boolean never asserts simultaneous coverage.',
                      covariance_shape_matches_declared_generator=covariance_holds,
                      covariance_shape_difference_norm=delta,covariance_shape_tolerance=tol,
                      design_applicability=geometry,pointwise_target_applicability=per_target,
                      some_targets_satisfy_reference_conditions=some_applicable,
                      interval_claim='pointwise_Gaussian_t_for_estimable_targets_with_positive_residual_df' if source=='estimable_contrast_gls' else 'pointwise_Gaussian_t_if_full_design_identifiable_with_positive_residual_df',
                      applicability_boundary='Covariance equality alone is insufficient. Actual fit must resolve residual variation and original-unit endpoints; all supplied targets remain in the audit family.',
                      rank_and_residual_df_checked_in_each_actual_fit=True)
        return result
    bound=cfg['bias_aware_ci'];scales=_column_standardization(X)['scales']
    standardized=np.array([scales[t['indices'][0]]*math.fsum(float(truth[j]) for j in t['indices'])
                           for t in targets if t['has_variation']])
    norm=float(linalg.norm(standardized));radius=bound['coefficient_l2_bound']
    b_tol=128*eps*max(X.shape)*max(norm,radius)
    coefficient_holds=norm<=radius+b_tol
    # Normalize before subtraction/eigendecomposition, retaining the physical scale.
    true_variance=scenario['noise_sd']**2;upper=bound['noise_variance_upper_bound']
    common=max(true_variance,upper)
    delta=(upper/common)*V-(true_variance/common)*Vtrue
    minimum=float(linalg.eigvalsh((delta+delta.T)*.5)[0])
    covariance_tol=128*eps*n*max(float(linalg.norm((upper/common)*V,2)),float(linalg.norm((true_variance/common)*Vtrue,2)))
    covariance_holds=minimum>=-covariance_tol;holds=coefficient_holds and covariance_holds
    result.update(assumption_status='satisfied_at_recorded_tolerance' if holds else 'violated_in_declared_scenario',
        nominal_guarantee_applies_at_recorded_tolerance=holds,
        standardized_alias_truth_l2_norm=norm,declared_coefficient_l2_bound=radius,
        coefficient_bound_tolerance=b_tol,coefficient_ball_holds_at_recorded_tolerance=coefficient_holds,
        normalized_covariance_bound_min_eigenvalue=minimum,covariance_comparison_scale=common,
        covariance_bound_tolerance=covariance_tol,covariance_bound_holds_at_recorded_tolerance=covariance_holds,
        interval_claim='simultaneous_Gaussian_bias_bound' if source=='bias_aware_simultaneous' else 'pointwise_Gaussian_bias_bound',
        declared_assumptions=copy.deepcopy(bound),
        numerical_verification='Scale-aware floating-point checks, not an interval-arithmetic proof; a violated bound is retained as a misspecification stress test.')
    return result


def _interval_score(lower,upper,truth,mass):
    value=(upper-lower)+2/(1-mass)*(max(lower-truth,0.)+max(truth-upper,0.))
    return float(value) if math.isfinite(value) else None


def _family_audit(records,targets,contracts,level):
    family=[t['target_id'] for t in targets if t['has_variation']]
    groups={};lookup={(c['scenario_id'],c['model_id']):c for c in contracts}
    for row in records:groups.setdefault((row['scenario_id'],row['model_id'],row['repetition']),{})[row['target_id']]=row
    repetitions=[];batches={}
    for (scenario,model,rep),by_id in groups.items():
        chosen=[by_id[t] for t in family if t in by_id]
        valid=bool(family) and len(chosen)==len(family) and all(r['interval_valid'] for r in chosen)
        covered=valid and all(r['covered'] for r in chosen);contract=lookup[(scenario,model)]
        row={'scenario_id':scenario,'model_id':model,'repetition':rep,'interval_source':contract['interval_source'],
             'family_size':len(family),'valid_family':valid,'family_covered':bool(covered),
             'failed_or_missing_target_count':len(family)-sum(r['interval_valid'] for r in chosen),
             'assumption_status':contract['assumption_status']}
        repetitions.append(row);batches.setdefault((scenario,model),[]).append(row)
    metrics=[]
    for (scenario,model),rows in batches.items():
        valid=sum(r['valid_family'] for r in rows);covered=sum(r['family_covered'] for r in rows);contract=lookup[(scenario,model)]
        metrics.append({'scenario_id':scenario,'model_id':model,'interval_source':contract['interval_source'],
            'family_size':len(family),'family_target_ids':family,'requested_repetitions':len(rows),'valid_families':valid,
            'failed_or_missing_families':len(rows)-valid,'covered_count':covered,
            'family_coverage_all_repetitions':_binomial(covered,len(rows),level),
            'family_coverage_given_valid':_binomial(covered,valid,level),
            'assumption_status':contract['assumption_status'],
            'nominal_family_guarantee_applies_at_recorded_tolerance':contract['nominal_guarantee_applies_at_recorded_tolerance'] if contract['interval_source']=='bias_aware_simultaneous' else False,
            'coverage_scope':'whole fixed family per independent phenotype repetition; pointwise sources have diagnostic family coverage only'})
    return repetitions,metrics


def _binomial(success,n,level):
    if n==0:return {'estimate':None,'mcse':None,'lower':None,'upper':None,'n':0}
    p=success/n;alpha=1-level
    return {'estimate':p,'mcse':math.sqrt(p*(1-p)/n),
        'lower':float(stats.beta.ppf(alpha/2,success,n-success+1)) if success else 0.,
        'upper':float(stats.beta.ppf(1-alpha/2,success+1,n-success)) if success<n else 1.,'n':n}


def _summarize(records,replicates,level):
    groups={}
    for row in records:
        key=(row['scenario_id'],row['model_id'],row['target_id']);groups.setdefault(key,[]).append(row)
    by_target=[]
    for (scenario,model,target),rows in groups.items():
        first=rows[0];valid=[r for r in rows if r['interval_valid']];covered=sum(r['covered'] for r in valid)
        errors=np.array([r['estimate']-r['truth'] for r in valid]);widths=[r['upper']-r['lower'] for r in valid]
        scores=[r['interval_score'] for r in valid if r.get('interval_score') is not None]
        by_target.append({'scenario_id':scenario,'model_id':model,'target_id':target,'members':first['members'],
            'interval_source':first.get('interval_source','conditional_student'),'assumption_status':first.get('assumption_status'),
            'target_kind':first['target_kind'],'design_status':first['design_status'],'effect_class':first['effect_class'],'truth':first['truth'],
            'requested_repetitions':replicates,'valid_intervals':len(valid),'failed_or_missing_intervals':replicates-len(valid),
            'covered_count':covered,'coverage_all_repetitions':_binomial(covered,replicates,level),
            'coverage_given_valid':_binomial(covered,len(valid),level),'bias_given_valid':float(errors.mean()) if len(valid) else None,
            'rmse_given_valid':float(np.sqrt(np.mean(errors**2))) if len(valid) else None,
            'mean_width_given_valid':float(np.mean(widths)) if widths else None,
            'mean_interval_score_given_numeric':float(np.mean(scores)) if scores else None,'numeric_interval_score_count':len(scores),
            'sign_accuracy_given_valid':float(np.mean([np.sign(r['estimate'])==np.sign(r['truth']) for r in valid])) if valid and first['truth']!=0 else None,
            'wrong_sign_exclusion_count':sum(r['wrong_sign_exclusion'] for r in valid)})
    strata={}
    for row in records:
        key=(row['scenario_id'],row['model_id'],row['effect_class'],row['target_kind'],row['design_status']);strata.setdefault(key,{}).setdefault(row['repetition'],[]).append(row)
    summaries=[]
    for key,reps in strata.items():
        coverage=[];valid_fractions=[];bias=[];mse=[];widths=[];scores=[]
        for rows in reps.values():
            coverage.append(sum(r['covered'] for r in rows)/len(rows));valid=[r for r in rows if r['interval_valid']]
            valid_fractions.append(len(valid)/len(rows))
            if valid:
                errors=np.array([r['estimate']-r['truth'] for r in valid]);bias.append(float(errors.mean()));mse.append(float(np.mean(errors**2)))
                widths.append(float(np.mean([r['upper']-r['lower'] for r in valid])))
                loss=[r['interval_score'] for r in valid if r.get('interval_score') is not None]
                if loss:scores.append(float(np.mean(loss)))
        first=next(iter(reps.values()))[0]
        summaries.append({'scenario_id':key[0],'model_id':key[1],'effect_class':key[2],'target_kind':key[3],'design_status':key[4],
            'interval_source':first.get('interval_source','conditional_student'),'assumption_status':first.get('assumption_status'),
            'target_count':len(next(iter(reps.values()))),'repetitions':len(reps),'coverage_all_repetitions':float(np.mean(coverage)),
            'coverage_mcse_by_repetition':float(np.std(coverage,ddof=1)/math.sqrt(len(coverage))) if len(coverage)>1 else None,
            'valid_interval_fraction':float(np.mean(valid_fractions)),'mean_bias_given_valid':float(np.mean(bias)) if bias else None,
            'rmse_given_valid':float(np.sqrt(np.mean(mse))) if mse else None,
            'mean_width_given_valid':float(np.mean(widths)) if widths else None,
            'mean_interval_score_given_numeric':float(np.mean(scores)) if scores else None,
            'repetitions_with_numeric_interval_score':len(scores),
            'uncertainty_unit':'independent simulated phenotype repetition; correlated targets averaged within repetition first'})
    return by_target,summaries


def validate_input(payload,config=None):
    """Pure benchmark input/model-setting preflight; no simulation or native run."""
    if isinstance(payload,dict) and 'effect_calibration' in payload:
        return eb_group_intervals.compute(payload,config,check=True)
    cfg,samples,markers,X,C,D,K,scenarios,missing,names=_validate(payload,config)
    for model in cfg['models']:_model_preflight(model,cfg['credible_mass'],K is not None)
    targets=_targets(X,D,markers)
    contracts=[_scenario_contract(model,scenario,X,K,targets,D) for scenario in scenarios for model in cfg['models']]
    return {'status':'READY','method_id':METHOD_ID,'analysis_n':len(samples),'sample_n':len(samples),
            'marker_n':len(markers),'scenario_n':len(scenarios),
            'requested_model_fits':cfg['replicates']*len(scenarios)*len(cfg['models']),'config':cfg,
            'scenario_model_contracts':contracts,'available_interval_sources':INTERVAL_SOURCES}


def example():
    from platform_runtime import registered_example
    document=json.loads((registered_example('sparse_calibration')).read_text(encoding='utf8'))
    return {'method_id':METHOD_ID,'synthetic':True,**document.get('request',document)}


def analyze(payload,config=None,outdir=None):
    if isinstance(payload,dict) and 'effect_calibration' in payload:
        return eb_group_intervals.compute(payload,config,outdir)
    original=copy.deepcopy(payload);cfg,samples,markers,X,C,D,K,scenarios,missing,names=_validate(payload,config)
    # Validate model settings before producing any simulated outcomes.
    for model in cfg['models']:_model_preflight(model,cfg['credible_mass'],K is not None)
    native=_native_status(cfg['models']);targets=_targets(X,D,markers);rows=[];fit_rows=[];generated=[]
    contracts=[_scenario_contract(model,scenario,X,K,targets,D) for scenario in scenarios for model in cfg['models']]
    contract_lookup={(c['scenario_id'],c['model_id']):c for c in contracts}
    for s,scenario in enumerate(scenarios):
        beta=np.array(scenario['truth_beta']);mean=scenario['intercept']+C@np.array(scenario['covariate_beta'])+X@beta
        h=scenario['noise_h2'];cov=(1-h)*np.eye(len(samples))+(h*K if K is not None else 0);chol=linalg.cholesky(cov,lower=True)
        for r in range(cfg['replicates']):
            noise_seed=[cfg['seed'],s,r,719];rng=np.random.default_rng(np.random.SeedSequence(noise_seed))
            y=mean+scenario['noise_sd']*(chol@rng.normal(size=len(samples)))
            generated.append({'scenario_id':scenario['scenario_id'],'repetition':r+1,'noise_seed':noise_seed,
                'phenotype_sha256':_digest(y.tolist()),'phenotype':y.tolist()})
            base={'sample_ids':samples,'marker_ids':markers,'genotype':X.tolist(),'phenotype':y.tolist(),
                  'covariates':C.tolist(),'covariate_names':names,'trait':'declared_simulation_benchmark',
                  'provenance':{'kind':'fixed_design_simulation','scenario_id':scenario['scenario_id'],'repetition':r+1}}
            if K is not None:base['kinship']=K.tolist()
            for m,model in enumerate(cfg['models']):
                seed=int(np.random.SeedSequence([cfg['seed'],s,r,m,917]).generate_state(1)[0]%(2**31-20))
                mid=model['method_id'];method_result=None;reason=None;status='complete'
                if mid in native and not native[mid].get('available'):
                    status='unavailable';reason=str(native[mid].get('reason'))
                else:
                    try:
                        method_result=_fit(model,base,cfg['credible_mass'],seed)
                        if method_result.get('status')!='complete':status='fit_or_diagnostic_failure';reason='Model did not return complete status'
                        if mid=='bayesian_horseshoe':
                            diagnostic=method_result.get('diagnostics',{})
                            if diagnostic.get('mcmc_diagnostics_complete') is not True or diagnostic.get('mcmc_diagnostics_passed') is not True:
                                status='fit_or_diagnostic_failure';reason='Native MCMC diagnostics incomplete or failed'
                    except (ValueError,RuntimeError,OSError,linalg.LinAlgError) as exc:status='fit_failed';reason=str(exc)[:1000]
                result_rows={};source_receipt=None
                if status=='complete':
                    try:
                        selected_rows,source_receipt=_selected_intervals(model,method_result)
                    except (ValueError,TypeError) as exc:
                        status='interval_source_unavailable';reason=str(exc)[:1000]
                if status=='complete':
                    try:
                        for row in selected_rows:
                            members=row.get('members',[row.get('marker_id')]);key=tuple(sorted(members))
                            if not members or len(set(members))!=len(members) or key in result_rows or not set(members)<=set(markers):raise ValueError('Duplicate or unknown model coefficient identities')
                            result_rows[key]=row
                    except (ValueError,TypeError):status='invalid_coefficient_identity';reason='Model returned invalid target identities';result_rows={}
                fit_rows.append({'scenario_id':scenario['scenario_id'],'repetition':r+1,'model_id':model['model_id'],'method_id':mid,
                    'interval_source':model['interval_source'],'interval_source_receipt':source_receipt,
                    'model_seed':seed,'status':status,'reason':reason,'config':copy.deepcopy(model['config']),
                    'parameters':_clean(method_result.get('parameters',method_result.get('config',{}))) if method_result else {},
                    'diagnostics':_clean(method_result.get('diagnostics',{})) if method_result else {}})
                for target in targets:
                    truth=math.fsum(float(beta[j]) for j in target['indices']);row=result_rows.get(tuple(sorted(target['members'])));valid=status=='complete' and row is not None
                    if valid:
                        values=[row.get(k) for k in ('mean','lower','upper')]
                        valid=all(isinstance(v,Real) and not isinstance(v,bool) and math.isfinite(v) for v in values) and values[1]<=values[2]
                    target_reason=None
                    if not valid and source_receipt:
                        diagnostic=next((d for d in source_receipt.get('target_diagnostics',[]) if sorted(d.get('members',[]))==sorted(target['members'])),None)
                        if diagnostic:target_reason=diagnostic.get('status')
                    estimate=float(row['mean']) if valid else None;lower=float(row['lower']) if valid else None;upper=float(row['upper']) if valid else None
                    rows.append({'scenario_id':scenario['scenario_id'],'repetition':r+1,'model_id':model['model_id'],'method_id':mid,
                        'interval_source':model['interval_source'],
                        'assumption_status':contract_lookup[(scenario['scenario_id'],model['model_id'])]['assumption_status'],
                        'target_id':target['target_id'],'members':target['members'],'target_kind':target['target_kind'],
                        'design_status':target['design_status'],'truth':truth,'effect_class':'active' if truth!=0 else 'zero',
                        'interval_valid':bool(valid),'interval_status':'valid' if valid else target_reason or (status if status!='complete' else 'missing_or_invalid_interval'),
                        'estimate':estimate,'lower':lower,'upper':upper,'covered':bool(valid and lower<=truth<=upper),
                        'interval_score':_interval_score(lower,upper,truth,cfg['credible_mass']) if valid else None,
                        'interval_score_scope':'descriptive fixed-truth width and miss loss, not a tuning criterion',
                        'wrong_sign_exclusion':bool(valid and truth!=0 and ((truth>0 and upper<0) or (truth<0 and lower>0)))})
    per_target,summaries=_summarize(rows,cfg['replicates'],cfg['mc_confidence_level'])
    family_rows,family_metrics=_family_audit(rows,targets,contracts,cfg['mc_confidence_level'])
    all_complete=all(r['status']=='complete' for r in fit_rows) and all(r['interval_valid'] for r in rows if next(t for t in targets if t['target_id']==r['target_id'])['has_variation'])
    result={'schema':SCHEMA,'method_id':METHOD_ID,'status':'complete' if all_complete else 'partial','config':cfg,
        'rows':summaries,'summary_rows':summaries,'target_metrics':per_target,'repetition_rows':rows,'fit_rows':fit_rows,
        'family_repetition_rows':family_rows,'family_metrics':family_metrics,'scenario_model_contracts':contracts,
        'declared_scenarios':scenarios,'targets':[{k:v for k,v in t.items() if k!='indices'} for t in targets],
        'generated_phenotypes':generated,'native_availability':native,
        'scope':{'purpose':'fixed-design repeated-sampling benchmark; truth is prespecified and not a fitted biological claim',
            'coverage':'measured performance for each declared scenario/model; no parameter changes after inspecting results',
            'interval_source':'explicit component selection; omitted source preserves the method-specific default; unavailable components never fall back to conditional intervals',
            'family':'all varying supplied alias groups fixed before outcomes; constant columns do not define a coefficient family; pointwise sources have diagnostic family coverage only',
            'assumptions':'external bias/noise bounds are checked against declared simulation truth, not learned from it; violations remain separate misspecification scenarios',
            'evaluation':'prespecify configurations and scenarios before evaluation; reusing these results to tune requires fresh independent validation repetitions and scenarios',
            'prediction':'coefficient coverage is not future-phenotype conformal coverage, PIP calibration or causal identification',
            'not_a_pass_claim':'complete means the requested runs finished; it does not mean coverage reaches the nominal mass',
            'aliases':'exact duplicated original columns target the sum of true coefficients; never individual member coverage',
            'nonidentifiability':'targets not identifiable from the fixed likelihood are marked and summarized separately',
            'failures':'failed, unavailable, missing and diagnostic-rejected intervals are not covered; conditional-valid and all-requested denominators both retained',
            'Monte_Carlo':'binomial per-target intervals across independent repetitions; active/zero summaries use repetition-level MCSE, not a false marker-independent binomial sample size',
            'OLS_reference':'full-rank ordinary Gaussian t confidence intervals; with correlated noise and no GLS this is an intentionally specified comparator, not a correct GLS oracle',
            'scientific_scope':'coverage under the declared fixed design/noise law does not prove causal identification or transport to another phenotype/design'},
        'receipt':{'input_sha256':_digest(original),'config_sha256':_digest(cfg),'source_modified':False,
            'numpy_version':np.__version__,'fixed_design_sha256':_digest(X.tolist()),'fixed_missing_genotype_cells':missing,
            'truth_learned_from_tested_prior':False,'parameters_retuned_across_repetitions':False,
            'interval_source_protocol':'explicit_source_v1','scenario_model_contracts_sha256':_digest(contracts),
            'model_refit_count':len(fit_rows),'original_sample_ids':samples,'original_marker_ids':markers},
        'provenance':copy.deepcopy(payload.get('provenance',{})),'references':REFERENCES,'formulas':FORMULAS,'files':[]}
    if outdir is not None:
        out=Path(outdir);out.mkdir(parents=True,exist_ok=True)
        tables={'calibration_summary.tsv':summaries,'calibration_targets.tsv':per_target,'calibration_repetitions.tsv':rows,
            'calibration_fit_status.tsv':fit_rows,'calibration_generated_phenotypes.tsv':generated,
            'calibration_family_repetitions.tsv':family_rows,'calibration_family_summary.tsv':family_metrics,
            'calibration_scenario_contracts.tsv':contracts}
        for name,table in tables.items():_write(out/name,table)
        (out/'calibration_replay.json').write_text(json.dumps({'payload':original,'config':config},ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
        result['files']=[*tables,'calibration_replay.json','sparse_calibration.json']
        (out/'sparse_calibration.json').write_text(json.dumps(_clean(result),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    return _clean(result)


def _native_entry():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',required=True);parser.add_argument('--outdir',required=True)
    from numeric_json import loads as load_scientific_json
    args=parser.parse_args();request=load_scientific_json(Path(args.input).read_text(encoding='utf8'));request=request.get('request',request)
    r=analyze(request.get('payload',request),request.get('config') if 'payload' in request else None,args.outdir)
    print(json.dumps({'status':r['status'],'summary_rows':r['summary_rows']},ensure_ascii=False))
