"""Gaussian conditional-association networks using native graphical horseshoe.

Genomic distance annotates an undirected edge; it supplies no regulatory
direction or causal identification. Row covariance and covariates are removed
in an orthonormal residual-contrast basis before the native scatter likelihood.
"""
from __future__ import annotations
import copy, hashlib, json, math, subprocess, tempfile
from pathlib import Path
import numpy as np
from scipy import linalg
from numeric_result import legacy_json_value as _plain
from platform_runtime import find_executable, r_environment, r_library_code, run_bounded

HERE=Path(__file__).resolve().parent
METHOD_ID='regulatory_network';SCHEMA='oryvia.regulatory_network.v1'
PAYLOAD_KEYS={'sample_ids','matrix','feature_ids','covariates','covariate_names','kinship','feature_metadata','provenance'}
CONFIG_KEYS={'gaussian_observations_confirmed','kinship_h2','standardize','burnin','draws','thin','chains','seed','credible_mass','effect_delta','long_range_bp','distance_rationale','timeout'}
REFERENCES=[
 {'title':'Li Y, Craig BA, Bhadra A. The Graphical Horseshoe Estimator for Inverse Covariance Matrices (2019). Journal of Computational and Graphical Statistics.','url':'https://doi.org/10.1080/10618600.2019.1575744','supports':'Global-local shrinkage of off-diagonal precision elements; conditional dependence in a Gaussian model.'},
 {'title':'GHS 0.1: Graphical Horseshoe MCMC Sampler','url':'https://cran.r-project.org/package=GHS','supports':'Native GHS_est implementation. Its source and example use unnormalised cross-products rather than a covariance divided by n.'},
 {'title':'Vehtari et al. (2021). Rank-Normalization, Folding, and Localization: An Improved R-hat for Assessing Convergence of MCMC.','url':'https://doi.org/10.1214/20-BA1221','supports':'Rank-normalized Rhat and bulk/tail effective sample sizes.'}]
FORMULAS = [{'id': 'network.likelihood',
  'latex': 'Y^*=Q_2^TL^{-1}Y,\\quad S=Y^{*T}Y^*,\\quad p(\\Omega\\mid S)\\propto '
           '|\\Omega|^{(n-r)/2}\\exp[-\\mathrm{tr}(S\\Omega)/2]p(\\Omega)',
  'meaning': 'LLᵀ is a declared row-covariance shape; Q2 removes the whitened fixed design. The scatter uses n-r '
             'residual contrasts.',
  'symbols': {'n,p,r': 'n retained subjects, p=3..24 continuous measurement features and rank r of full-rank '
                       'intercept-plus-covariate design D; residual contrast count n-r is passed to GHS.',
              'L,Q_2': 'n by n lower Cholesky factor of fixed row covariance V=(1-h)I+h*K_0 and n by (n-r) '
                       'orthonormal basis orthogonal to L^-1 D. K_0 has mean diagonal one; h is fixed.',
              'Y,Y^*': 'n by p working measurement matrix and (n-r) by p residual contrasts. When standardize=true, '
                       'columns are also divided by their residual RMS sqrt(sum(R_j^2)/(n-r)); those computed scales '
                       'are conditioned on.',
              'S': 'p by p unnormalized scatter Y*^T Y*, not sample covariance divided by n or n-r.',
              'Omega': 'p by p positive-definite feature precision in working measurement coordinates, distinct from '
                       'row covariance V.',
              'p(Omega)': 'Native GHS0.1 graphical-horseshoe prior on precision with global/local shrinkage; '
                          'preprocessing, candidate features and row shape are held fixed.'},
  'units': 'Without feature standardization, Omega_ij has inverse U_i*U_j units and S_ij has U_i*U_j. Standardized '
           'coordinates are dimensionless; exported precision is divided by the two recorded feature scales.',
  'assumptions': ['Continuous Gaussian measurement features are explicitly confirmed; carrier/dosage indicators are '
                  'not accepted as Gaussian expression measurements.',
                  'Nuisance design and residual feature matrix must have full rank, with at least eight residual '
                  'contrasts; exact aliases are rejected.',
                  'Posterior inference is conditional on chosen features, row covariance and optional empirical '
                  'residual scales. It does not propagate their estimation/selection uncertainty or infer a directed '
                  'regulatory mechanism.'],
  'reference_urls': ['https://doi.org/10.1080/10618600.2019.1575744', 'https://cran.r-project.org/package=GHS']},
 {'id': 'network.partial',
  'latex': '\\rho_{ij\\mid -ij}=-\\Omega_{ij}/\\sqrt{\\Omega_{ii}\\Omega_{jj}}',
  'meaning': 'Partial correlation is transformed draw by draw. It is an undirected Gaussian conditional association.',
  'symbols': {'i,j,-ij': 'Two distinct supplied feature indices and conditioning on every other supplied feature '
                         'within this precision model.',
              'Omega_ij,Omega_ii,Omega_jj': 'Off-diagonal and positive diagonal entries of one joint precision draw, '
                                            'in the same working feature units.',
              'rho_ij|-ij': 'Partial correlation transformed from every draw before means, intervals and '
                            'sign/magnitude probabilities; not a ratio of posterior mean entries.',
              'effect_delta': 'Declared practical partial-correlation magnitude threshold (default 0.1), '
                              'dimensionless and not a probability or proof of biological importance.',
              'genomic_distance': 'Optional same-build, same-chromosome coordinate separation; long_range_bp labels '
                                  'an undirected edge only.'},
  'units': 'Partial correlation, its intervals and effect_delta are dimensionless and invariant to positive diagonal '
           'feature-unit changes.',
  'assumptions': ['Gaussian conditional dependence is relative to the supplied feature universe and nuisance/row '
                  'adjustment.',
                  'Precision must be positive definite; monitored edge, diagonal and local/global scale chains must '
                  'satisfy recorded diagnostics for complete status.',
                  'Neither partial correlation, a long genomic distance nor posterior sign evidence establishes '
                  'regulatory direction, temporal transmission or causation.'],
  'reference_urls': ['https://doi.org/10.1080/10618600.2019.1575744', 'https://cran.r-project.org/package=GHS']}]

def _digest(v):return hashlib.sha256(json.dumps(_plain(v),ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def _int(v,key,lo,hi):
 if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or int(v)!=v or not lo<=v<=hi:raise ValueError(f'{key} must be an integer in [{lo},{hi}]')
 return int(v)
def _ids(a,key):
 if not isinstance(a,list) or not a or any(not isinstance(v,str) or not v.strip() or len(v)>200 or any(ord(c)<32 for c in v) for v in a) or len(set(a))!=len(a):raise ValueError(key+' must be unique nonempty identifiers')
 return a
def _array(a,shape,key):
 try:obj=np.asarray(a,dtype=object)
 except (TypeError,ValueError):raise ValueError(key+' must be rectangular') from None
 if obj.shape!=shape or any(isinstance(v,(bool,np.bool_)) or not isinstance(v,(int,float,np.number)) or not math.isfinite(float(v)) for v in obj.flat):raise ValueError(key+' requires finite numbers with the declared dimensions')
 return np.asarray(a,dtype=float)
def parameters(config=None):
 cfg=copy.deepcopy(config or {})
 if not isinstance(cfg,dict) or set(cfg)-CONFIG_KEYS:raise ValueError('Unknown network settings')
 if cfg.get('gaussian_observations_confirmed') is not True:raise ValueError('Confirm continuous Gaussian measurement features; dosage/carrier indicators are not Gaussian expression measurements')
 c={'gaussian_observations_confirmed':True,'standardize':cfg.get('standardize',True),'kinship_h2':cfg.get('kinship_h2',0),
    'burnin':_int(cfg.get('burnin',3000),'burnin',100,100000),'draws':_int(cfg.get('draws',4000),'draws',200,20000),
    'chains':_int(cfg.get('chains',4),'chains',2,8),'thin':_int(cfg.get('thin',2),'thin',1,20),
    'seed':_int(cfg.get('seed',20261022),'seed',0,2147483630),'credible_mass':cfg.get('credible_mass',.95),
    'effect_delta':cfg.get('effect_delta',.1),'long_range_bp':cfg.get('long_range_bp'),'distance_rationale':cfg.get('distance_rationale',''),
    'timeout':_int(cfg.get('timeout',7200),'timeout',30,86400)}
 if type(c['standardize']) is not bool:raise ValueError('standardize must be Boolean')
 for key,lo,hi in [('credible_mass',0,1),('kinship_h2',0,1),('effect_delta',0,1)]:
  v=c[key]
  if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or (not lo<v<hi if key=='credible_mass' else not lo<=v<hi):raise ValueError('Invalid '+key)
 if c['long_range_bp'] is not None:
  c['long_range_bp']=_int(c['long_range_bp'],'long_range_bp',1,10**12)
  if not isinstance(c['distance_rationale'],str) or not c['distance_rationale'].strip():raise ValueError('Supply a rationale for the chosen genomic distance cutoff')
 if c['draws']*c['thin']>50000:raise ValueError('Native saved-draw budget exceeded')
 return c
def _prepare(payload,config=None):
 if not isinstance(payload,dict) or set(payload)-PAYLOAD_KEYS:raise ValueError('Unknown network payload fields')
 c=parameters(config);ids=_ids(payload.get('sample_ids'),'Sample IDs');features=_ids(payload.get('feature_ids'),'Feature IDs');n,p=len(ids),len(features)
 if not 12<=n<=1000 or not 3<=p<=24:raise ValueError('Network analysis supports 12–1000 samples and 3–24 selected measurement features')
 if c['chains']*c['draws']*c['thin']*p*p>20000000:raise ValueError('Network posterior storage budget exceeded')
 Y=_array(payload.get('matrix'),(n,p),'Measurement matrix');raw=payload.get('covariates',[[] for _ in ids]);names=payload.get('covariate_names',[])
 if not isinstance(names,list) or len(names)>20 or len(set(names))!=len(names):raise ValueError('Invalid covariate names')
 if names:_ids(names,'Covariate names')
 C=_array(raw,(n,len(names)),'Covariates');D=np.column_stack((np.ones(n),C))
 if np.linalg.matrix_rank(D)!=D.shape[1] or n-D.shape[1]<8:raise ValueError('Fixed design is aliased or has fewer than eight residual contrasts')
 K=payload.get('kinship');V=np.eye(n)
 if K is not None:
  K=_array(K,(n,n),'Kinship')
  if not np.allclose(K,K.T,atol=1e-10,rtol=1e-10) or np.linalg.eigvalsh(K).min()<-1e-9 or np.trace(K)<=0:raise ValueError('Kinship must be symmetric positive semidefinite with positive trace')
  V=(1-c['kinship_h2'])*V+c['kinship_h2']*K/(np.trace(K)/n)
 elif c['kinship_h2']!=0:raise ValueError('A nonzero row covariance fraction requires kinship')
 L=linalg.cholesky(V,lower=True);Dstar=linalg.solve_triangular(L,D,lower=True)
 Q=linalg.qr(Dstar,mode='full')[0];Q2=Q[:,D.shape[1]:]
 R=Q2.T@linalg.solve_triangular(L,Y,lower=True);scales=np.sqrt(np.sum(R*R,axis=0)/R.shape[0])
 if np.any(scales<=np.finfo(float).eps*np.maximum(1,np.linalg.norm(Y,axis=0))*64):raise ValueError('A selected feature has zero residual variation')
 if c['standardize']:R=R/scales
 else:scales=np.ones(p)
 if np.linalg.matrix_rank(R)<p:raise ValueError('Measurement features are exactly aliased in residual space; choose distinct features')
 metadata=payload.get('feature_metadata',[])
 if not isinstance(metadata,list):raise ValueError('Feature metadata must be ID-keyed records')
 mm={}
 for row in metadata:
  if not isinstance(row,dict) or set(row)-{'feature_id','chromosome','position','genome_build'} or row.get('feature_id') not in features or row['feature_id'] in mm:raise ValueError('Unknown or duplicate feature metadata ID')
  if not isinstance(row.get('chromosome'),str) or not row['chromosome'].strip():raise ValueError('Declare feature chromosomes explicitly')
  _int(row.get('position'),'feature position',1,10**12)
  if not isinstance(row.get('genome_build'),str) or not row['genome_build'].strip():raise ValueError('Genomic positions require an explicit genome build')
  mm[row['feature_id']]=copy.deepcopy(row)
 if len({r['genome_build'] for r in mm.values()})>1:raise ValueError('Network genomic positions must use the same assembly')
 return {'config':c,'ids':ids,'features':features,'scatter':R.T@R,'residual_n':R.shape[0],'covariate_n':len(names),'scales':scales,'metadata':mm,'payload_hash':_digest(payload)}
def validate_input(payload,config=None):
 d=_prepare(payload,config);return {'sample_n':len(d['ids']),'feature_n':len(d['features']),'residual_n':d['residual_n'],'config':d['config']}
def _diagnostic_state(diagnostics,p,chains):
 ne=p*(p-1)//2
 expected={*('rho_'+str(i+1) for i in range(ne)),*('omega_diag_'+str(i+1) for i in range(p)),
           'tau_squared',*('local_squared_'+str(i+1) for i in range(ne))}
 if not isinstance(diagnostics,list) or any(not isinstance(r,dict) for r in diagnostics):return False,False
 names=[r.get('variable') for r in diagnostics]
 complete=len(names)==len(expected) and all(isinstance(v,str) for v in names) and len(set(names))==len(names) and set(names)==expected
 def passrow(row):return all(isinstance(row.get(k),(int,float)) and not isinstance(row[k],bool) and math.isfinite(row[k]) for k in ['rhat','ess_bulk','ess_tail','mcse_mean']) and row['rhat']<=1.01 and min(row['ess_bulk'],row['ess_tail'])>=100*chains and row['mcse_mean']>=0
 return complete,complete and all(passrow(row) for row in diagnostics)
def availability(root=None):
 root=Path(root or HERE);exe=find_executable('Rscript','HAP_RSCRIPT','runtime/R/bin/Rscript.exe',root=root)
 if not exe:return {'available':False,'reason':'Native R is not configured','setup':'Install GHS 0.1, posterior and jsonlite into the explicitly selected R library, and configure the platform-native Rscript.'}
 code=r_library_code(root)+'oryvia_require("GHS");oryvia_require("posterior");stopifnot(as.character(packageVersion("GHS"))=="0.1");cat("ORYVIA_GHS_READY")'
 try:
  r=run_bounded([str(exe),'--vanilla','-e',code],capture_output=True,text=True,encoding='utf8',errors='replace',timeout=45,env=r_environment(root),creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
  return {'available':r.returncode==0 and 'ORYVIA_GHS_READY' in r.stdout,'reason':r.stderr[-2000:],'setup':'Install GHS 0.1, posterior and jsonlite into the explicitly selected R library, and configure the platform-native Rscript.'}
 except (OSError,subprocess.SubprocessError) as e:return {'available':False,'reason':str(e),'setup':'Install GHS 0.1, posterior and jsonlite into the explicitly selected R library, and configure the platform-native Rscript.'}
def analyze(payload,config=None,outdir=None):
 d=_prepare(payload,config);ready=availability()
 if not ready['available']:raise ValueError('Native GHS is unavailable. '+ready['setup']+' '+ready['reason'])
 temp=tempfile.TemporaryDirectory(prefix='oryvia_network_') if outdir is None else None
 work=Path(temp.name) if temp else Path(outdir);work.mkdir(parents=True,exist_ok=True)
 try:
  adapter=(HERE/'regulatory_network.R').read_bytes();runtime=(HERE/'r_runtime.R').read_bytes()
  (work/'native_adapter.R').write_bytes(adapter);(work/'native_runtime.R').write_bytes(runtime)
  (work/'input.json').write_text(json.dumps({'payload':{'scatter':d['scatter'].tolist(),'residual_n':d['residual_n']},'config':d['config']},allow_nan=False),encoding='utf8')
  exe=find_executable('Rscript','HAP_RSCRIPT','runtime/R/bin/Rscript.exe',root=HERE)
  with (work/'native.log').open('w',encoding='utf8') as log:
   r=run_bounded([str(exe),'--vanilla',str((work/'native_adapter.R').resolve()),str(HERE),str(work.resolve())],cwd=work,stdout=log,stderr=subprocess.STDOUT,timeout=d['config']['timeout'],env=r_environment(HERE),creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
  if r.returncode:raise ValueError('Native GHS fit failed: '+(work/'native.log').read_text(encoding='utf8',errors='replace')[-3000:])
  result=json.loads((work/'native_result.json').read_text(encoding='utf8'))
  if result.get('native',{}).get('package')!='GHS' or result['native'].get('version')!='0.1':raise ValueError('Native network package/version mismatch')
  diagnostics=result['diagnostics'];rows=[]
  if isinstance(diagnostics,dict):diagnostics=[diagnostics]
  for row in result['edges']:
   a=d['features'][row.pop('i')];b=d['features'][row.pop('j')];ma=d['metadata'].get(a);mb=d['metadata'].get(b)
   distance=abs(ma['position']-mb['position']) if ma and mb and ma['chromosome']==mb['chromosome'] else None
   relation='unmapped' if not ma or not mb else 'interchromosomal' if ma['chromosome']!=mb['chromosome'] else 'same_chromosome'
   if distance is not None and d['config']['long_range_bp'] is not None:relation='long_range' if distance>=d['config']['long_range_bp'] else 'below_declared_distance'
   rows.append({'feature_a':a,'feature_b':b,**row,'genomic_distance_bp':distance,'genomic_relation':relation})
  diagnostic_complete,passed=_diagnostic_state(diagnostics,len(d['features']),d['config']['chains'])
  output={'schema':SCHEMA,'method_id':METHOD_ID,'status':'complete' if passed else 'partial','rows':rows,
    'summary':{'sample_n':len(d['ids']),'feature_n':len(d['features']),'edge_n':len(rows),'residual_n':d['residual_n'],'diagnostics_passed':passed},
    'tables':{'network_edges':rows,'mcmc_diagnostics':diagnostics,'feature_scaling':[{'feature_id':s,'residual_scale':float(d['scales'][i])} for i,s in enumerate(d['features'])]},
    'diagnostics':{'complete':diagnostic_complete,'passed':passed,'criteria':'All monitored partial correlations, diagonal precision, local and global scales: rank Rhat <=1.01 and bulk/tail ESS >=100 per chain; mean MCSE retained.'},
    'config':d['config'],'native':result['native'],'precision_mean_standardized':result['precision_mean'],
    'precision_mean':(np.asarray(result['precision_mean'])/np.outer(d['scales'],d['scales'])).tolist(),
    'precision_scale':'original_measurement_units_after_declared_row_whitening_and_covariate_adjustment',
    'formulas':FORMULAS,'references':REFERENCES,
    'scope':'Undirected conditional association among supplied continuous measurement features under a Gaussian precision model. Genomic distance labels do not establish a regulatory direction or causal edge.',
    'provenance':{'input_sha256':d['payload_hash'],'adapter_sha256':hashlib.sha256(adapter).hexdigest(),'scatter_sha256':_digest(d['scatter']),'input_unchanged':_digest(payload)==d['payload_hash']},
    'files':['network_chains.rds','native_result.json','native.log','input.json','native_adapter.R','native_runtime.R']}
  (work/'network.json').write_text(json.dumps(_plain(output),indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
  return _plain(output)
 except subprocess.TimeoutExpired as e:raise ValueError('Native GHS exceeded its time budget; sampling is incomplete') from e
 finally:
  if temp:temp.cleanup()
def example():
 rng=np.random.default_rng(274);n=80;Y=rng.normal(size=(n,4));Y[:,1]=.7*Y[:,0]+.5*Y[:,1]
 return {'method_id':METHOD_ID,'synthetic':True,'payload':{'sample_ids':['sample_'+str(i+1) for i in range(n)],'matrix':Y.tolist(),'feature_ids':['expression_A','expression_B','expression_C','expression_D']},'config':{'gaussian_observations_confirmed':True,'standardize':True,'burnin':3000,'draws':4000,'thin':2,'chains':4,'seed':20261022,'credible_mass':.95,'effect_delta':.1}}
