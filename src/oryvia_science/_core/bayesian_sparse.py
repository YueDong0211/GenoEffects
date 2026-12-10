"""Individual-level SuSiE with alias-aware inputs and explicit GLS contrasts.

Native susieR 0.14.2 supplies IBSS and credible sets. The transformation and
source accounting below admit carrier indicators as well as SNP dosages.
"""
from __future__ import annotations
import copy, json, math, numbers
from fractions import Fraction
import numpy as np
from scipy import linalg, optimize
from bayesian_native import run_native

PAYLOAD_KEYS={'regional_sufficient','sample_ids','genotype','marker_ids','phenotype','covariates','covariate_names','kinship','trait','provenance'}
CONFIG_KEYS={'mode','L','L_grid','folds','seed','credible_mass','scaled_prior_variance','residual_variance','estimate_prior_variance','estimate_residual_variance','kinship_h2','min_abs_corr','max_iter','tol','refine','timeout'}
REFERENCES=[{'title':'Wang et al. (2020). A simple new approach to variable selection in regression, with application to genetic fine mapping','url':'https://doi.org/10.1111/rssb.12388'},
 {'title':'SuSiE official reference and source','url':'https://stephenslab.github.io/susieR/reference/susie.html'},
 {'title':'susieR 0.14.2 source archive','url':'https://cran.r-project.org/src/contrib/susieR_0.14.2.tar.gz'}]
FORMULAS = [{'id': 'susie.model',
  'latex': 'y^*=X^*\\sum_{l=1}^{L}b_l+\\epsilon,\\quad \\epsilon\\sim N(0,\\sigma^2 I),\\quad '
           'b_l=\\gamma_l\\theta_l,\\quad\\theta_l\\sim N(0,V_l)',
  'meaning': 'Each single-effect slot selects one unique genotype column. Native IBSS estimates a variational '
             'posterior.',
  'symbols': ['n: admitted observations; q=rank(C); m=n−q residual contrasts; p: unique varying genotype alias '
              'groups; y*∈Rᵐ and X*∈Rᵐˣᵖ: nuisance-free whitened data.',
              'L: upper bound on single-effect slots; the actual fit caps it at min(requested L,p,m−2). b_l∈Rᵖ '
              'is the l-th single-effect vector.',
              'γ_l∈{e₁,…,e_p}: one-hot group indicator; θ_l∈R: its nonzero standardized coefficient; V_l≥0: '
              'its Gaussian prior variance. The initial selection prior is uniform over the p submitted '
              'groups. Exact affine equivalence is determined on the admitted training rows before covariance adjustment.',
              'σ²>0: residual variance in contrast space. The adapter initializes slot variance by '
              'scaled_prior_variance×(y*ᵀy*/m), compensating native centered var(y*) without changing the '
              'likelihood.',
              'estimate_prior_variance and estimate_residual_variance control native empirical-Bayes learning '
              'versus supplied fixed values. susieR 0.14.2 runs IBSS with intercept=FALSE and '
              'standardize=FALSE after the explicit contrast transform.'],
  'units': 'X* is dimensionless; y*, θ_l and b_l have phenotype units; V_l and σ² have squared phenotype '
           'units. Original-unit group means and SDs divide by their training genotype SD d_j. '
           'scaled_prior_variance is dimensionless, not itself V_l.',
  'assumptions': ['Gaussian residual likelihood after the supplied fixed or plug-in covariance whitening; '
                  'exact affine recodings on admitted observations target one coefficient on the representative scale.',
                  'The SuSiE prior is a sum of L single-effect distributions, and IBSS supplies a variational '
                  'approximation rather than an exact joint posterior.',
                  'Hyperparameters learned by native optimization or the null covariance fit are conditioned '
                  'on; their uncertainty is not integrated by reported PIPs or SDs.',
                  'Data-driven mode chooses L by material-level cross-validation of rows with observed outcome and requested covariates, with preprocessing fitted '
                  'within training folds; predictive selection does not establish causal identification.'],
  'reference_urls': ['https://doi.org/10.1111/rssb.12388',
                     'https://cran.r-project.org/src/contrib/susieR_0.14.2.tar.gz',
                     'https://stephenslab.github.io/susieR/reference/susie.html']},
 {'id': 'susie.contrast',
  'latex': 'y^*=Q_2^\\top W y,\\quad X^*=Q_2^\\top W Z,\\quad W\\Omega W^\\top=I,\\quad Q_2^\\top WC=0',
  'meaning': 'Whiten covariance and remove nuisance columns in an orthonormal residual basis of dimension '
             'n−rank(C).',
  'symbols': ['C∈Rⁿˣᵠ: full-rank nuisance design including an intercept; Z∈Rⁿˣᵖ: centered, '
              'sample-SD-standardized unique genotype columns on the admitted training cohort.',
              'K₀∈Rⁿˣⁿ: supplied PSD relationship matrix divided by admitted mean diagonal; Ω=(1−h)I+hK₀. '
              'Without kinship Ω=I.',
              'W∈Rⁿˣⁿ: inverse lower-Cholesky factor of Ω, so WΩWᵀ=I; W is a whitening operator, not an '
              'additional fitted regression.',
              'Q₂∈Rⁿˣᵐ, m=n−q: orthonormal columns spanning the complement of WC, with Q₂ᵀQ₂=I_m and Q₂ᵀWC=0.',
              'X*=Q₂ᵀWZ∈Rᵐˣᵖ, y*=Q₂ᵀWy∈Rᵐ. A change of orthonormal residual basis preserves X*ᵀX*, X*ᵀy* and '
              'y*ᵀy*.'],
  'units': 'Ω, K₀, W, Q₂ and standardized X* are dimensionless. y* retains phenotype units and its residual '
           'sum of squares has squared phenotype units.',
  'assumptions': ['C has full retained column rank and Ω is positive definite. The transform is exact for a '
                  'fixed correctly specified Gaussian covariance shape.',
                  'h is either supplied or estimated under the phenotype null by REML and then held fixed; '
                  'null-estimated h produces a conditional plug-in covariance analysis.',
                  'No extra intercept or recentering is applied after the residual contrast transformation; '
                  'the slot-prior initialization and purity geometry preserve orthogonal-basis invariance.',
                  'A known covariance transform alone does not make the subsequent variational approximation '
                  'exact.'],
  'reference_urls': ['https://doi.org/10.1111/rssb.12388',
                     'https://cran.r-project.org/src/contrib/susieR_0.14.2.tar.gz',
                     'https://doi.org/10.1038/ng.548']},
 {'id': 'susie.pip',
  'latex': '\\mathrm{PIP}_j=1-\\prod_{l=1}^{L}(1-\\alpha_{lj})',
  'meaning': 'Approximate inclusion probability under the fitted SuSiE model; credible sets describe '
             'correlated statistical candidates.',
  'symbols': ['α_lj: variational posterior probability that single-effect slot l selects submitted unique '
              'genotype group j; for each slot these probabilities sum to one over its admitted candidate '
              'support.',
              'L: fitted single-effect slot count; PIP_j: probability that at least one slot selects group j '
              'under the product approximation across slot indicators.',
              'j indexes an exact-alias group, not each indistinguishable original marker independently. A '
              'credible set accumulates assignment mass within one slot and is filtered by minimum absolute '
              'GLS-column cosine.',
              'credible_mass: requested per-slot posterior mass; min_abs_corr: minimum resolved pairwise '
              'absolute cosine in the nuisance-free whitened design, distinct from a posterior probability or '
              'an error-rate threshold.'],
  'units': 'α_lj, PIP_j, credible mass and GLS cosines are dimensionless probabilities or normalized '
           'similarities. They are not phenotype effect sizes, p-values or a measure of biological effect '
           'magnitude.',
  'assumptions': ['The product is evaluated under the fitted factorized SuSiE approximation; it is not a '
                  'general identity for dependent slot posteriors.',
                  'Candidate support, L, prior variances, covariance, preprocessing and the selected native '
                  'solution are part of the conditioning information.',
                  'Credible-set mass and purity apply to correlated statistical candidates; neither guarantees '
                  'frequentist coverage under arbitrary fixed truth, simultaneous error control, or confirmed '
                  'causal genes.',
                  'Unavailable or budget-incomplete purity checks are retained as excluded/incomplete outputs '
                  'rather than declared valid sets.'],
  'reference_urls': ['https://doi.org/10.1111/rssb.12388',
                     'https://stephenslab.github.io/susieR/reference/susie.html',
                     'https://cran.r-project.org/src/contrib/susieR_0.14.2.tar.gz']}]

FORMULAS.append({
 'id':'susie.affine_group',
 'latex':r'x_j=a_j+b_jx_r,\quad Z_j=\operatorname{sign}(b_j)Z_r,\quad\sum_{j\in G}x_j\beta_j=\sum_{j\in G}a_j\beta_j+x_r\sum_{j\in G}b_j\beta_j',
 'meaning':'After adjustment for an intercept, members of an exact affine genotype group share one fitted direction. The representative-scale slope is a weighted sum of the otherwise unidentifiable member slopes.',
 'symbols':['r: first submitted member among admitted varying columns in group G.',
            'a_j and b_j: exact intercept and nonzero slope of member j relative to r on admitted training samples.',
            'Z: centered and sample-SD-standardized genotype; beta_j: coefficient in the original coding.'],
 'units':'a_j has the genotype unit of j; b_j has units of j per unit of r; the aggregate slope is in phenotype units per one representative genotype unit.',
 'assumptions':['An intercept and a common single-effect prior on standardized genotype directions. One unit of selection prior mass is assigned per distinct included direction.',
                'Equality is tested on the binary64 values actually submitted. Ordinary high LD does not imply exact affine equivalence.'],
 'reference_urls':[REFERENCES[0]['url'],REFERENCES[1]['url']]})
FORMULAS.append({
 'id':'susie.alias_prediction',
 'latex':r'u_{ij}=(x_{ij}-a_j)/b_j,\quad \tilde u_{iG}=(\min_{j\in G}u_{ij}+\max_{j\in G}u_{ij})/2',
 'meaning':'For a new sample, the midrange is the minimax squared-error point over predictions obtained using any one training-equivalent member per group. The endpoints enumerate a deterministic extrapolation envelope, not a sampling or posterior interval.',
 'symbols':['i: held-out sample; G: group identified solely on the training rows.',
            'u_ij: held-out value of member j converted to representative units.'],
 'units':'The group coordinate is in units of its representative genotype; multiplying by the fitted group slope gives phenotype units.',
 'assumptions':['Alternative extrapolations each use one member to carry the entire fitted group effect. No member-specific effect or causal probability is identified. Squared-error loss is symmetric and no prior over these alternatives is assumed.'],
 'reference_urls':[REFERENCES[0]['url']]})

def number(v,name,lo,hi,integer=False):
 if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not lo<=v<=hi or integer and int(v)!=v:raise ValueError(name+' is outside the supported range')
 return int(v) if integer else float(v)

def numeric_array(value,name,ndim,missing=False):
 """Do not let NumPy silently reinterpret Boolean or text cells as numbers."""
 try:raw=np.asarray(value,dtype=object)
 except (TypeError,ValueError):raise ValueError(name+' must be a rectangular numeric array') from None
 if raw.ndim!=ndim:raise ValueError(name+' has an invalid number of dimensions')
 for value in raw.flat:
  if value is None and missing:continue
  if isinstance(value,(bool,np.bool_)) or not isinstance(value,numbers.Real):raise ValueError(name+' values must be numeric'+(' or null' if missing else '')+'; text and Boolean cells are invalid')
  if math.isinf(float(value)) or not missing and not math.isfinite(float(value)):raise ValueError(name+' contains nonfinite values')
 return np.asarray(raw,dtype=float)

def parameters(config=None):
 if config is not None and not isinstance(config,dict):raise ValueError('SuSiE config must be an object')
 c=dict(config or {})
 if set(c)-CONFIG_KEYS:raise ValueError('Unknown SuSiE settings: '+', '.join(sorted(set(c)-CONFIG_KEYS)))
 mode=c.get('mode','default')
 if mode not in ('default','manual','data_driven'):raise ValueError('mode must be default, manual or data_driven')
 out={'mode':mode,'L':number(c.get('L',10),'L',1,50,True),'folds':number(c.get('folds',3),'folds',2,5,True),'seed':number(c.get('seed',7),'seed',0,2**31-1,True),
 'credible_mass':number(c.get('credible_mass',.95),'credible_mass',.5,.9999),'scaled_prior_variance':number(c.get('scaled_prior_variance',.2),'scaled_prior_variance',1e-8,100),
 'min_abs_corr':number(c.get('min_abs_corr',.5),'min_abs_corr',0,1),'max_iter':number(c.get('max_iter',100),'max_iter',10,1000,True),
 'tol':number(c.get('tol',.001),'tol',1e-10,.1),'refine':c.get('refine',True),'estimate_prior_variance':c.get('estimate_prior_variance',True),
 'estimate_residual_variance':c.get('estimate_residual_variance',True),'residual_variance':c.get('residual_variance'),
 'kinship_h2':c.get('kinship_h2','null_reml'),'timeout':number(c.get('timeout',7200),'timeout',30,86400,True)}
 for k in ('refine','estimate_prior_variance','estimate_residual_variance'):
  if not isinstance(out[k],bool):raise ValueError(k+' must be boolean')
 if out['kinship_h2']!='null_reml':out['kinship_h2']=number(out['kinship_h2'],'kinship_h2',0,.999)
 if out['residual_variance'] is not None:out['residual_variance']=number(out['residual_variance'],'residual_variance',1e-12,1e12)
 if not out['estimate_residual_variance'] and out['residual_variance'] is None:raise ValueError('A fixed residual variance must be supplied explicitly')
 grid=c.get('L_grid',[1,3,5,10])
 if not isinstance(grid,list) or not 1<=len(grid)<=6:raise ValueError('L_grid must contain 1 to 6 values')
 out['L_grid']=sorted(set(number(v,'L_grid',1,50,True) for v in grid))
 return out

def validate_input(payload,config=None):
 if isinstance(payload,dict) and "regional_sufficient" in payload:
  from regional_sufficient import validate
  return validate(payload,parameters(config))
 cfg=parameters(config)
 if not isinstance(payload,dict) or set(payload)-PAYLOAD_KEYS:raise ValueError('Unknown or invalid SuSiE input fields')
 ids=payload.get('sample_ids');markers=payload.get('marker_ids')
 for values,name in ((ids,'sample_ids'),(markers,'marker_ids')):
  if not isinstance(values,list) or not values or any(not isinstance(v,str) or not v.strip() or len(v)>256 for v in values) or len(set(v.strip() for v in values))!=len(values):raise ValueError(name+' must be unique nonempty text identifiers')
 n=len(ids);p=len(markers)
 if not 8<=n<=800 or not 1<=p<=10000 or n*p>2_000_000:raise ValueError('SuSiE input exceeds its sample or matrix budget')
 X=numeric_array(payload.get('genotype'),'genotype',2);y=numeric_array(payload.get('phenotype'),'phenotype',1,True)
 C=numeric_array(payload.get('covariates',[[] for _ in ids]),'covariates',2,True)
 if X.shape!=(n,p) or y.shape!=(n,) or C.ndim!=2 or C.shape[0]!=n or C.shape[1]>32:raise ValueError('Input dimensions do not align with sample and marker IDs')
 if not np.isfinite(X).all() or ((X<0)|(X>2)).any():raise ValueError('Genotypes must be finite carrier indicators or 0..2 dosages; imputation is an explicit upstream step')
 if np.isinf(y).any() or np.isinf(C).any():raise ValueError('Infinite phenotype/covariates are invalid')
 names=payload.get('covariate_names',['C'+str(i+1) for i in range(C.shape[1])])
 if not isinstance(names,list) or len(names)!=C.shape[1] or any(not isinstance(v,str) or not v.strip() or len(v)>256 for v in names) or len(set(v.strip() for v in names))!=len(names):raise ValueError('covariate_names must align uniquely')
 keep=np.isfinite(y)&np.isfinite(C).all(axis=1)
 if keep.sum()<max(8,C.shape[1]+4):raise ValueError('Too few complete observations after phenotype/covariate exclusion')
 D=np.column_stack([np.ones(keep.sum()),C[keep]])
 if np.linalg.matrix_rank(D)!=D.shape[1]:raise ValueError('Covariates plus intercept must have full column rank; remove constant or dependent columns')
 if not math.isfinite(float(np.var(y[keep]))) or np.var(y[keep])<=0:raise ValueError('The observed phenotype has zero or numerically unsupported variance')
 residual=y[keep]-D@np.linalg.lstsq(D,y[keep],rcond=None)[0]
 if np.linalg.norm(residual)<=np.finfo(float).eps*max(1.,np.linalg.norm(y[keep]))*64:raise ValueError('The phenotype has no residual variation after covariate adjustment')
 if not isinstance(payload.get('trait','phenotype'),str) or not payload.get('trait','phenotype').strip():raise ValueError('trait must be nonempty text')
 if not isinstance(payload.get('provenance',{}),dict):raise ValueError('provenance must be an object')
 try:json.dumps(payload.get('provenance',{}),allow_nan=False)
 except (TypeError,ValueError,OverflowError,RecursionError):raise ValueError('provenance must contain finite JSON values') from None
 K=payload.get('kinship')
 if K is not None:
  K=numeric_array(K,'kinship',2)
  if K.shape!=(n,n) or not np.isfinite(K).all() or not np.allclose(K,K.T,rtol=1e-8,atol=1e-10):raise ValueError('Kinship must be a finite symmetric sample-aligned matrix')
  e=np.linalg.eigvalsh(K)
  if e[0]<-1e-8*max(1,e[-1]) or np.trace(K)<=0:raise ValueError('Kinship must be positive semidefinite with positive trace')
 return {'status':'READY','n':n,'p':p,'observed_n':int(keep.sum()),'config':cfg}

def _genotype_directions(X, marker_ids, scales):
 """Group exact affine recodings on the observed rows, with no LD threshold.

 A shared order pattern is a cheap necessary condition. Exact normalized
 level spacings then test proportionality of differences in binary64 input.
 The first member supplies the coordinate for a group, as for duplicates.
 """
 def level_spacings(levels, start, span):
  return tuple((Fraction(float(x))-start)/span for x in levels[1:-1])
 groups=[]; excluded=[]; patterns={}; transforms={}
 for j in range(X.shape[1]):
  if scales[j]<=1e-12:
   excluded.append({'marker_id':marker_ids[j],'reason':'no_variation_in_observed_samples' if np.ptp(X[:,j])==0 else 'below_genotype_sd_threshold'});continue
  levels, ranks=np.unique(X[:,j],return_inverse=True)
  first=int(np.flatnonzero(ranks!=ranks[0])[0])
  if ranks[first]<ranks[0]:
   levels=levels[::-1];ranks=len(levels)-1-ranks
  # n <= 800 across the full input and every training fold.
  order=ranks.astype(np.uint16).tobytes()
  start=Fraction(float(levels[0]));span=Fraction(float(levels[-1]))-start
  if order not in patterns:
   g=len(groups); groups.append([j]);patterns[order]=(g,levels,start,span,{})
   transforms[j]=(Fraction(0),Fraction(1))
   continue
  first_group,base_levels,base_start,base_span,spacings=patterns[order]
  if not spacings:
   spacings[level_spacings(base_levels,base_start,base_span)]=(first_group,base_start,base_span)
  key=level_spacings(levels,start,span)
  if key not in spacings:
   g=len(groups);groups.append([j]);spacings[key]=(g,start,span)
   transforms[j]=(Fraction(0),Fraction(1))
  else:
   g,ref_start,ref_span=spacings[key]
   slope=span/ref_span
   transforms[j]=(start-slope*ref_start,slope)
   groups[g].append(j)
 return groups,transforms,excluded


def _prepare(payload,cfg):
 validate_input(payload,cfg)
 ids=payload['sample_ids'];X=np.asarray(payload['genotype'],float);y=np.asarray(payload['phenotype'],float)
 C=np.asarray(payload.get('covariates',[[] for _ in ids]),float)
 keep=np.isfinite(y)&np.isfinite(C).all(axis=1);X=X[keep];y=y[keep];C=np.column_stack([np.ones(len(y)),C[keep]])
 means=X.mean(axis=0);scales=X.std(axis=0,ddof=1)
 groups,transforms,excluded=_genotype_directions(X,payload['marker_ids'],scales)
 if not groups:raise ValueError('No varying genotype columns remain')
 idx=[g[0] for g in groups];Z=(X[:,idx]-means[idx])/scales[idx]
 n=len(y);K=None
 if payload.get('kinship') is not None:
  K=np.asarray(payload['kinship'],float)[np.ix_(keep,keep)];K=K/np.mean(np.diag(K))
 h=cfg['kinship_h2']
 def transform(h):
  V=np.eye(n) if K is None else (1-h)*np.eye(n)+h*K
  chol=linalg.cholesky(V,lower=True);Wy=linalg.solve_triangular(chol,y,lower=True);WC=linalg.solve_triangular(chol,C,lower=True)
  Q,R=linalg.qr(WC,mode='full');q=C.shape[1];res=Q[:,q:].T@Wy
  return chol,Wy,WC,Q[:,q:],R[:q,:q],res
 if K is None:h=0.
 elif h=='null_reml':
  def loss(h):
   ch,wy,wc,Q,R,res=transform(h);s=res@res
   return np.log(np.diag(ch)).sum()+np.log(np.abs(np.diag(R))).sum()+.5*len(res)*np.log(s/len(res))
  fit=optimize.minimize_scalar(loss,bounds=(0,.999),method='bounded',options={'xatol':1e-6})
  if not fit.success:raise ValueError('Null kinship REML did not converge')
  h=min([0.,.999,float(fit.x)],key=loss)
 ch,wy,wc,Q,R,res=transform(h);WZ=linalg.solve_triangular(ch,Z,lower=True);ZX=Q.T@WZ
 active=np.sum(ZX*ZX,axis=0)>1e-12
 for k in np.flatnonzero(~active):excluded.extend({'marker_id':payload['marker_ids'][j],'reason':'absorbed_by_covariates'} for j in groups[k])
 groups=[g for g,a in zip(groups,active) if a];idx=np.array([g[0] for g in groups],int);ZX=ZX[:,active]
 if not len(groups):raise ValueError('All genotype columns are absorbed by covariates')
 return {'X':ZX,'y':res,'groups':groups,'alias_transforms':transforms,'scales':scales[idx],'means':means[idx],'h2':float(h),'keep':keep,'C':C,'WC':wc,'Wy':wy,'WZ':WZ[:,active],'chol':ch,'excluded':excluded,'indices':idx,'raw_y':y}

def _fit(payload,cfg,L,outdir=None):
 d=_prepare(payload,cfg);L=min(L,len(d['groups']),len(d['y'])-2)
 c={**cfg,'L':L};c['residual_variance']=cfg['residual_variance'] or float(d['y']@d['y']/len(d['y']))
 fit=run_native('bayesian_sparse',{'X':d['X'].tolist(),'y':d['y'].tolist()},c,outdir)
 beta_std=np.atleast_1d(np.asarray(fit['mean'],float));pip=np.atleast_1d(np.asarray(fit['pip'],float))
 a=np.atleast_2d(np.asarray(fit['alpha'],float));m=np.atleast_2d(np.asarray(fit['conditional_mean'],float));m2=np.atleast_2d(np.asarray(fit['conditional_second_moment'],float))
 p=len(d['groups'])
 if beta_std.shape!=(p,) or pip.shape!=(p,) or a.shape!=(L,p) or m.shape!=a.shape or m2.shape!=a.shape or not all(np.isfinite(v).all() for v in (beta_std,pip,a,m,m2)) or np.any((pip<0)|(pip>1)) or np.any(a<0) or not np.allclose(a.sum(axis=1),1.,atol=1e-7):raise ValueError('Native SuSiE posterior dimensions or probabilities are invalid')
 means=beta_std/d['scales']
 sd=np.sqrt(np.maximum(0,np.sum(a*m2-(a*m)**2,axis=0)))/d['scales']
 gamma=linalg.lstsq(d['WC'],d['Wy']-d['WZ']@beta_std)[0]
 intercept=gamma[0]-np.sum(d['means']*means)
 rows=[{'marker_id':payload['marker_ids'][g[0]],'members':[payload['marker_ids'][j] for j in g],'alias_n':len(g),'mean':float(means[k]),'sd':float(sd[k]),'pip':float(pip[k]),'effect_scale':'original_genotype_and_phenotype_units','member_attribution':('group_total' if all(d['alias_transforms'][j]==(0,1) for j in g) else 'affine_group_contrast') if len(g)>1 else 'individual_column'} for k,g in enumerate(d['groups'])]
 sets=[]
 for cs in fit.get('credible_sets') or []:
  indices=cs['indices'];indices=[indices] if isinstance(indices,int) else indices
  sets.append({'set_id':cs['id'],'coverage':cs['coverage'],'min_abs_corr':cs['min_abs_corr'],'group_n':len(indices),'groups':[rows[k]['marker_id'] for k in indices],'members':sum([rows[k]['members'] for k in indices],[])})
 return fit,d,rows,sets,{'intercept':float(intercept),'covariate_coefficients':gamma[1:].tolist(),'marker_coefficients':means.tolist(),'marker_indices':d['indices'].tolist(),
  'alias_prediction_rule':'For each group convert each member to representative units (x_member - offset_exact) / slope_exact; use the midpoint of the smallest and largest converted coordinates for new rows. Singleton groups use their raw marker value.'}

def _alias_rows(d, marker_ids):
 result=[]
 for members in d['groups']:
  if len(members)<2: continue
  for j in members:
   offset,slope=d['alias_transforms'][j]
   result.append({'representative':marker_ids[members[0]],'member':marker_ids[j],
                  'offset_exact':str(offset),'slope_exact':str(slope),
                  'same_direction':slope>0})
 return result


def _validation_prediction(X, C, model, d):
 """Midrange predictions under alternative single-member extrapolations.

 Each equivalent column can supply the group coordinate on a new sample.
 The midpoint minimizes maximal squared prediction error over these finite
 choices; duplicating one member does not move the bounds.
 """
 Z=X[:,model['marker_indices']].copy()
 changed=np.zeros(len(X),dtype=bool)
 for k,members in enumerate(d['groups']):
  if len(members)<2: continue
  rep=Z[:,k].copy();low=rep.copy();high=rep.copy()
  for j in members[1:]:
   offset,slope=d['alias_transforms'][j]
   if (offset,slope)==(0,1):
    recovered=X[:,j];changed|=recovered!=rep
   else:
    pairs,inv=np.unique(np.column_stack([rep,X[:,j]]),axis=0,return_inverse=True)
    coordinates=[];disagrees=[]
    for reference,member in pairs:
     value=(Fraction(float(member))-offset)/slope
     coordinates.append(float(value));disagrees.append(value!=Fraction(float(reference)))
    recovered=np.asarray(coordinates)[inv];changed|=np.asarray(disagrees)[inv]
   low=np.minimum(low,recovered);high=np.maximum(high,recovered)
  Z[:,k]=low+(high-low)/2
 return model['intercept']+Z@np.asarray(model['marker_coefficients'])+C@np.asarray(model['covariate_coefficients']),changed


def analyze_sparse(payload,config=None,outdir=None):
 if isinstance(payload,dict) and "regional_sufficient" in payload:
  from regional_sufficient import analyze
  return analyze(payload,parameters(config),outdir)
 cfg=parameters(config);validate_input(payload,cfg);tuning=[];selected=cfg['L']
 if cfg['mode']=='data_driven':
  n=len(payload['sample_ids'])
  phen=np.asarray(payload['phenotype'],float)
  cov=np.asarray(payload.get('covariates',[[] for _ in range(n)]),float)
  X_all=np.asarray(payload['genotype'],float)
  observed=np.flatnonzero(np.isfinite(phen)&np.isfinite(cov).all(axis=1))
  fold=np.full(n,-1,int)
  fold[np.random.default_rng(cfg['seed']).permutation(observed)]=np.arange(len(observed))%cfg['folds']
  splits=[(observed[fold[observed]!=f],observed[fold[observed]==f]) for f in range(cfg['folds'])]
  required=max(8,cov.shape[1]+4)
  if min(len(train) for train,_ in splits)<required:
   raise ValueError(f'SuSiE tuning needs at least {required} complete training materials per fold. Given {len(observed)} complete materials and {cfg["folds"]} folds, the smallest training set has {min(len(t) for t,_ in splits)}.')
  for L in cfg['L_grid']:
   losses=[];alias_disagreement_n=0
   for train,test in splits:
    part=copy.deepcopy(payload)
    for key in ('sample_ids','genotype','phenotype','covariates'):
     if key in part:part[key]=[payload[key][i] for i in train]
    if part.get('kinship') is not None:part['kinship']=np.asarray(payload['kinship'])[np.ix_(train,train)].tolist()
    fit,d,rows,sets,model=_fit(part,{**cfg,'mode':'default'},L)
    if not fit['converged']:raise ValueError('A SuSiE tuning fold did not converge; increase max_iter or review collinearity')
    pred,changed=_validation_prediction(X_all[test],cov[test],model,d)
    if not np.isfinite(pred).all():raise ValueError('Held-out SuSiE predictions exceed the finite numeric range')
    alias_disagreement_n+=int(changed.sum())
    losses.extend(((phen[test]-pred)**2).tolist())
   tuning.append({'L':L,'heldout_mse':float(np.mean(losses)),'heldout_n':len(losses),'heldout_alias_disagreement_n':alias_disagreement_n,'score':'fixed_effect_prediction; no heldout outcome enters fitting'})
  selected=min(tuning,key=lambda x:(x['heldout_mse'],x['L']))['L']
 fit,d,rows,sets,model=_fit(payload,cfg,selected,outdir)
 purity_complete=not any(row.get('reason')=='purity_computation_budget' for row in fit.get('credible_set_exclusions',[]))
 return {'schema':'oryvia.bayesian_sparse.v1','status':'complete' if fit['converged'] and purity_complete else 'partial','rows':rows,'credible_sets':sets,'credible_set_exclusions':fit.get('credible_set_exclusions',[]),'excluded_rows':d['excluded'],
  'diagnostics':{'input_n':len(payload['sample_ids']),'analysis_n':int(d['keep'].sum()),'unscorable_input_n':int((~d['keep']).sum()),'residual_dimension':len(d['y']),'input_marker_n':len(payload['marker_ids']),'unique_marker_n':len(rows),'kinship_h2':d['h2'],'kinship_normalization':'mean_observed_diagonal=1','converged':fit['converged'],'iterations':fit['iterations'],'elbo':fit['elbo'],'residual_variance':fit['residual_variance'],'prior_variances':fit['prior_variance'],'credible_set_purity_complete':purity_complete,'credible_set_geometry':'Exact absolute cosines of GLS residual-contrast columns; invariant under orthonormal changes of residual basis.'},
  'model':model,'alias_coordinates':_alias_rows(d,payload['marker_ids']),'parameters':{**cfg,'selected_L':selected},'tuning_rows':tuning,'validation_folds':([{'fold':f+1,'training_complete_n':len(train),'validation_complete_n':len(test)} for f,(train,test) in enumerate(splits)] if tuning else []),'native':fit['native'],'formulas':FORMULAS,'references':REFERENCES,
  'parameter_origin':'Native susieR 0.14.2 runs IBSS. scaled_prior_variance multiplies the invariant GLS residual mean square to initialise each slot variance; estimate_prior_variance controls its subsequent learning. L bounds signal count. Data-driven mode chooses L by material-level cross-validation with preprocessing inside each training fold. GLS covariance is fixed at null REML or the declared h2.',
  'scope':'One group per exact affine genotype direction on the admitted observations. For x_j=a_j+b_j*x_ref, the identifiable coefficient on the representative scale is the sum of b_j times the corresponding member coefficients. PIP is assigned to the group. Exact offsets/slopes are exported per member. No coefficient allocation within a group is learned. Cross-validation scores the midpoint of predictions obtained by using any one training-equivalent member per group on new rows and counts the rows where training equivalence breaks. This extrapolation convention assumes the group effect can be represented by one of its members. Joint sparse Gaussian association on unique genotype directions. PIPs and credible sets are conditional on the supplied candidate universe, GLS covariance and empirical-Bayes variances. Exact aliases share one group coefficient. This is statistical signal allocation; causal interpretation requires additional identification evidence.'}

def example(method_id='bayesian_sparse'):
 rng=np.random.default_rng(43);X=rng.binomial(2,.3,(90,16));X[:,1]=X[:,0];C=rng.normal(size=(90,2));y=.6*C[:,0]+1.3*X[:,0]-.8*X[:,7]+rng.normal(size=90)
 return {'method_id':method_id,'payload':{'sample_ids':['M'+str(i+1) for i in range(90)],'genotype':X.tolist(),'marker_ids':['V'+str(i+1) for i in range(16)],'phenotype':y.tolist(),'covariates':C.tolist(),'covariate_names':['C1','C2'],'trait':'synthetic_trait'},'config':{'mode':'default','L':3,'credible_mass':.95,'kinship_h2':0,'refine':True},'synthetic':True}
