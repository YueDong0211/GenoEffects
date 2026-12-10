"""Fixed external graph filtering with sampling-noise risk correction.

Known covariance fixed-candidate calculations, finite-grid diagnostics, and
independent-repeat evaluation retain separate interpretation.
"""
from __future__ import annotations
import copy
import hashlib
import json
import math
from numbers import Real
from fractions import Fraction
from pathlib import Path
import numpy as np
from scipy import linalg, special
from covariance_geometry import covariance_geometry, propagated_from_geometry

METHOD_ID='fixed_graph_risk'
SCHEMA='oryvia.fixed_graph_risk.v1'
PAYLOAD_KEYS={'values','profile_ids','node_ids','measurement_semantics','sampling_covariance',
 'sampling_covariances','covariance_status','covariance_source','adjacency','graph_kind','graph_source',
 'value_unit','assumptions','replicate_values','replicate_profile_ids','replicate_node_ids',
 'replicate_sampling_covariance','replicate_sampling_covariances','replicate_covariance_status',
 'replicate_covariance_source','replicate_source','provenance'}
CONFIG_KEYS={'mode','tau','tau_source','tau_grid','tau_grid_source','filter','retain_candidate_profiles'}
LIMITS={'max_nodes':128,'max_profiles':1000,'max_candidates':32,'max_dense_work':500_000_000,
 'max_covariance_cells':2_000_000,'max_export_cells':600_000,'max_export_bytes':64*1024*1024}
BASE_DECLARATIONS=('external_fixed_graph_confirmed','zero_mean_measurement_error_confirmed',
 'unbiased_measurement_confirmed','commensurate_units_confirmed','candidate_family_prespecified_confirmed')
REFERENCES=[
 {'id':'Stein1981','title':'Stein CM (1981). Estimation of the mean of a multivariate normal distribution. Annals of Statistics 9:1135–1151.',
  'doi':'10.1214/aos/1176345632','url':'https://doi.org/10.1214/aos/1176345632',
  'supports':'Gaussian unbiased risk estimation. The fixed linear identity here also has a direct second-moment proof.'},
 {'id':'Eldar2009','title':'Eldar YC (2009). Generalized SURE for exponential families: applications to regularization. IEEE Transactions on Signal Processing 57:471–481.',
  'doi':'10.1109/TSP.2008.2008212','url':'https://arxiv.org/pdf/0804.3010',
  'supports':'Generalized risk estimation for correlated Gaussian/exponential-family models; relevant to regularization selection. No blanket selected-risk unbiasedness is imported.'},
 {'id':'Shuman2013','title':'Shuman DI et al. (2013). The emerging field of signal processing on graphs. IEEE Signal Processing Magazine 30:83–98.',
  'doi':'10.1109/MSP.2012.2235192','url':'https://doi.org/10.1109/MSP.2012.2235192',
  'supports':'Graph spectral operators and filters; a graph Laplacian is not a Laplace transform.'},
 {'id':'TibshiraniRosset2019','title':'Tibshirani RJ and Rosset S (2019). Excess optimism: how biased is the apparent error of an estimator tuned by SURE? Journal of the American Statistical Association 114:697–712.',
  'doi':'10.1080/01621459.2018.1429276','url':'https://doi.org/10.1080/01621459.2018.1429276',
  'supports':'Optimism introduced by minimizing SURE; a minimum tuning score is not automatically unbiased selected-procedure risk.'},
 {'id':'Gelman2013','title':'Gelman A et al. (2013). Bayesian Data Analysis, third edition. CRC Press.',
  'url':'https://www.stat.columbia.edu/~gelman/book/',
  'supports':'Posterior decision theory and squared-loss posterior mean action; the elementary conditional decomposition is given directly in the companion note.'},
 {'id':'Cauchois2021','title':'Cauchois M, Ali A and Duchi J (2021). A comment and erratum on Excess Optimism: How Biased is the Apparent Error of an Estimator Tuned by SURE?',
  'doi':'10.48550/arXiv.2112.14353','url':'https://arxiv.org/abs/2112.14353',
  'supports':'Corrects the prior published bounds. This module does not import its oracle guarantees and uses independent finite-noise counterexamples for selection optimism.'}]


def _formula(ident,latex,meaning,symbols,units,assumptions,refs):
    return {'id':ident,'latex':latex,'meaning':meaning,'symbols':symbols,'units':units,
            'assumptions':assumptions,'reference_urls':refs}


FORMULAS=[
 _formula('linear_risk.measurement',r'y_i=\mu_i+\epsilon_i,\quad E\epsilon_i=0,\quad\operatorname{Cov}(\epsilon_i)=\Sigma_i',
  'Each input profile is a declared unbiased measurement of a fixed latent mean, with supplied sampling covariance.',
  ['i=1,…,n indexes profiles; y_i,μ_i,ε_i∈Rᵖ use aligned graph nodes.',
   'Σ_i∈Rᵖˣᵖ is a sampling/measurement-error covariance, shared or profile-specific; it is not a posterior covariance.',
   'Raw unbiased measurements and unshrunk unbiased effect estimates are allowed under their declarations; selected or EB-shrunken posterior means are not substituted.'],
  'y and μ have one common declared measurement unit; Σ has its square. A unit rescaling a requires y→ay and Σ→a²Σ.',
  ['Fixed latent mean and zero-mean error with finite second moments. Gaussian errors are not needed for the fixed linear identity.',
   'Known covariance yields an unbiased risk estimate; plug-in covariance yields a diagnostic unless further justified.',
   'Profiles need not be mutually independent for their average risk expectation; no independence-based MCSE is inferred from profile count.'],[REFERENCES[0]['url'],REFERENCES[1]['url']]),
 _formula('linear_risk.filter',r'L=D_{|W|}-W,\quad\widetilde L=L/\lambda_{\max}(L),\quad H_\tau=e^{-\tau\widetilde L}\ \text{or}\ (I+\tau\widetilde L)^{-1}',
  'Use a fixed externally supplied graph and a prespecified finite family of heat or Tikhonov linear filters.',
  ['W∈Rᵖˣᵖ is symmetric with zero diagonal; unsigned W≥0 or explicitly declared signed edges.',
   'D_|W| has diagonal Σ_j|W_ij|; zero graphs use L=0 and H=I. Nonzero L is normalized by its largest eigenvalue.',
   'τ≥0 is dimensionless; H_0=I exactly. Signed graphs need not preserve a constant profile.'],
  'W and L share an edge-weight unit; normalized L, τ and H are dimensionless; filtered profiles retain original measurement units.',
  ['Graph, candidate τ values and transformations are fixed independently of evaluated measurement errors.',
   'Default uses τ=0 only. Manual settings and data-driven grids require explicit sources; no nonzero grid is invented.',
   'No graph learning, physical-time inference, generative diffusion or causal regulation is fitted.'],[REFERENCES[2]['url']]),
 _formula('linear_risk.oracle',r'R(H)=E\|Hy-\mu\|^2=\|(H-I)\mu\|^2+\operatorname{tr}(H\Sigma H^T)',
  'The original-unit risk contains both bias from removing real structure and transformed measurement variance.',
  ['H is one fixed p×p linear operator, not an outcome-selected adaptive rule.',
   'R(H) is total expected squared error for one profile; R(H)/p is coordinate-mean squared error.',
   'μ is available only in declared synthetic benchmarks; the analysis input does not request or infer it.'],
  'Risk has squared measurement units; dividing by p changes aggregation, not its physical unit.',
  ['Eε=0 and covariance Σ are sufficient. No correct-graph assumption is needed for the identity.',
   'A mismatched graph can increase bias and total risk; removed components are not automatically noise.'],[REFERENCES[0]['url']]),
 _formula('linear_risk.estimate',r'\widehat R_H(y)=\|(H-I)y\|^2+2\operatorname{tr}(H\Sigma)-\operatorname{tr}\Sigma,\quad E\widehat R_H=R(H)',
  'A covariance correction turns residual squared error into an unbiased estimate of fixed-candidate latent-mean risk.',
  ['Σ is the known sampling covariance for this profile; H is fixed independently of y.',
   'The trace uses HΣ even when H is nonsymmetric; the general fixed-linear identity does not require HΣ=ΣH.',
   'Negative estimates are valid realized values and are retained. Signed log magnitude is retained outside floating-point range.'],
  'Residual energy, both trace terms and the risk estimate use squared original measurement units.',
  ['Finite second moments and correct known Σ. No Gaussian distribution is needed for this linear special case.',
   'Using estimated covariance or data-estimated graph changes the stated unbiasedness claim; the module labels plug-in covariance explicitly.',
   'Numerical PSD tolerances and roundoff projections are recorded; they are not statistical tuning parameters.'],[REFERENCES[0]['url'],REFERENCES[1]['url']]),
 _formula('linear_risk.selection',r'\widehat\tau=\arg\min_{\tau\in\mathcal T}\frac1{np}\sum_i\widehat R_{H_\tau}(y_i)',
  'Data-driven mode selects only among the explicitly sourced candidate family using the original-unit mean risk estimate.',
  ['𝒯 is a prespecified finite grid including immutable identity baseline zero; exact score ties choose smaller τ.',
   'n profiles and p coordinates determine the stated average, without implicit trait zscoring.',
   'The reported minimum is a same-data selection score and is not an unbiased estimate of R(H_τhat(y)).'],
  'The selected score has squared measurement units; τ remains dimensionless.',
  ['Fixed-candidate unbiasedness does not survive minimization over noisy scores.',
   'Independent repeat measurements can evaluate the chosen rule; they never select τ in this module.',
   'An unresolved candidate score stops selection rather than dropping that candidate.'],[REFERENCES[3]['url'],REFERENCES[5]['url'],REFERENCES[1]['url']]),
 _formula('linear_risk.repeat',r'\widehat R_{\mathrm{repeat}}=\|y^\prime-\widehat\mu(y)\|^2-\operatorname{tr}\Sigma^\prime,\quad E[\widehat R_{\mathrm{repeat}}\mid y]=\|\mu-\widehat\mu(y)\|^2',
  'An independent unbiased repeat with the same latent mean assesses a frozen prediction, including a same-data-selected smoother.',
  ['y′ uses exactly matched profile/node IDs and original measurement units; E(y′|y)=μ and Cov(y′|y)=Σ′.',
   'μhat(y) can depend on original y and its selected τ; the repeat is excluded from that selection.',
   'Known Σ′ gives the displayed conditional identity; plug-in Σ′ is a labelled corrected-repeat diagnostic.'],
  'Repeat observed error and corrected latent-mean risk have squared measurement units; negative corrected realizations are retained.',
  ['Explicit sample/profile matching, same latent mean, unbiased repeat error and independence from original errors/selection.',
   'Different biological states or unmatched populations do not satisfy same-latent-mean validation.',
   'The elementary conditional second-moment identity is independently derived here; it does not identify true genes or causal effects.'],[REFERENCES[0]['url']])]




FORMULAS.append(_formula('linear_risk.propagation',
 r'V_H=\operatorname{Cov}(Hy)=H\Sigma H^T,\qquad \operatorname{SD}_j(Hy)=\sqrt{(V_H)_{jj}}',
 'Propagate supplied sampling covariance around the filtered mean H mu for one fixed linear operator, without constructing intervals for the original latent mean.',
 ['H is the supplied floating-point filter, Sigma the aligned measurement-error covariance, and j an aligned graph node.',
  'The displayed propagated standard deviation targets fluctuations around H mu, not bias from replacing mu by H mu.',
  'For an outcome-selected H, substituting its realized matrix is only a fixed-operator plug-in description, not the covariance of the adaptive selection rule.'],
 'V_H has squared input units; propagated standard deviations retain the declared original measurement unit.',
 ['Finite second moments suffice for a fixed H; no Gaussian sampling assumption is added.',
  'Known versus estimated sampling covariance remains explicit; no posterior SD is substituted.',
  'Shared covariance geometry is cached once and reused for all aligned profiles at the selected filter. The full propagated p by p matrix is not exported.'],
 [REFERENCES[0]['url'],REFERENCES[1]['url']]))

def _finite_real(value):
    if isinstance(value,(bool,np.bool_)) or not isinstance(value,Real):return False
    try:return math.isfinite(float(value))
    except (OverflowError,TypeError,ValueError):return False


def _number(value,name):
    if not _finite_real(value) or value<0:raise ValueError(name+' must be finite nonnegative numeric')
    return float(value)


def _source(value,name):
    maximum=128 if name=='value_unit' else 4096
    if not isinstance(value,str) or not value.strip() or len(value)>maximum or len(value.encode('utf8'))>4*maximum:
        raise ValueError(name+' requires bounded explicit text (IO limit '+str(maximum)+' characters / '+str(4*maximum)+' UTF-8 bytes)')
    return value


def parameters(config=None):
    if config is not None and not isinstance(config,dict):raise ValueError('Settings must be an object')
    c=dict(config or {})
    if set(c)-CONFIG_KEYS:raise ValueError('Unknown settings')
    retain=c.get('retain_candidate_profiles',False)
    if not isinstance(retain,bool):raise ValueError('retain_candidate_profiles must be Boolean')
    mode=c.get('mode','default');f=c.get('filter','heat')
    if mode not in ('default','manual','data_driven') or f not in ('heat','tikhonov'):raise ValueError('Unknown mode or filter')
    if mode=='default':
        if set(c)&{'tau','tau_source','tau_grid','tau_grid_source'}:raise ValueError('Default is identity; use manual or data_driven to supply smoothing')
        return {'mode':mode,'filter':f,'tau':0.,'tau_grid':[0.],'parameter_source':'Identity/no smoothing; no nonzero default','retain_candidate_profiles':retain}
    if mode=='manual':
        if 'tau' not in c or set(c)&{'tau_grid','tau_grid_source'}:raise ValueError('Manual mode requires tau and no data-driven grid')
        tau=_number(c['tau'],'tau');origin=_source(c.get('tau_source'),'tau_source')
        return {'mode':mode,'filter':f,'tau':tau,'tau_grid':sorted(set([0.,tau])),'parameter_source':origin,'retain_candidate_profiles':retain}
    if set(c)&{'tau','tau_source'}:raise ValueError('Data-driven mode requires an explicit grid instead of tau')
    grid=c.get('tau_grid')
    if not isinstance(grid,list) or not 1<=len(grid)<=LIMITS['max_candidates']:raise ValueError('Provide an explicit bounded tau_grid')
    grid=sorted(set([0.]+[_number(v,'tau_grid') for v in grid]))
    if not 2<=len(grid)<=LIMITS['max_candidates']:raise ValueError('Data-driven grid requires zero and at least one positive value within budget')
    return {'mode':mode,'filter':f,'tau':None,'tau_grid':grid,'parameter_source':_source(c.get('tau_grid_source'),'tau_grid_source'),'retain_candidate_profiles':retain}


def _preflight_shape(value,name,expected=None,axes=None):
    """Inspect bounded built-in containers or ndarray shapes before any allocation."""
    if isinstance(value,np.ndarray):
        shape=value.shape
        if len(shape)!=len(expected if expected is not None else axes):raise ValueError(name+' shape mismatch')
        if expected is not None and shape!=tuple(expected):raise ValueError(name+' shape mismatch')
        if axes is not None and any(d<1 or d>limit for d,limit in zip(shape,axes)):
            raise ValueError(name+' allocation budget exceeded before array conversion')
        return tuple(shape)
    if not isinstance(value,(list,tuple)):raise ValueError(name+' requires a rectangular list or ndarray')
    bounds=expected if expected is not None else axes
    def walk(node,depth):
        if not isinstance(node,(list,tuple,np.ndarray)):raise ValueError(name+' must be rectangular')
        size=len(node)
        if expected is not None:
            if size!=bounds[depth]:raise ValueError(name+' shape mismatch')
        elif not 1<=size<=bounds[depth]:raise ValueError(name+' allocation budget exceeded before array conversion')
        if depth==len(bounds)-1:
            if any(not _finite_real(v) for v in node):raise ValueError(name+' requires finite scalar numbers with no extra nested axis')
            return (size,)
        child_shape=None
        for child in node:
            child_dims=walk(child,depth+1)
            if child_shape is None:child_shape=child_dims
            elif child_shape!=child_dims:raise ValueError(name+' must be rectangular')
        return (size,)+child_shape
    return walk(value,0)


def _array(value,name,shape):
    _preflight_shape(value,name,expected=shape)
    try:a=np.asarray(value,dtype=object)
    except (TypeError,ValueError):raise ValueError(name+' must be rectangular') from None
    if a.shape!=tuple(shape):raise ValueError(name+' shape mismatch after conversion')
    if any(not _finite_real(v) for v in a.flat):raise ValueError(name+' requires finite numbers')
    return np.asarray(a,float)


def _covariance_shape(payload,prefix,n,p):
    common=prefix+'sampling_covariance';per=prefix+'sampling_covariances'
    if (common in payload)==(per in payload):raise ValueError('Supply exactly one of '+common+' or '+per)
    key=common if common in payload else per
    shape=(p,p) if key==common else (n,p,p)
    cells=math.prod(shape)
    if cells>LIMITS['max_covariance_cells']:raise ValueError('Covariance cell budget exceeded before array conversion')
    _preflight_shape(payload[key],key,expected=shape)
    return cells,1 if key==common else n


def _provenance(value):
    if not isinstance(value,dict):raise ValueError('provenance must be an object')
    remaining=[1024]
    def check(v):
        remaining[0]-=1
        if remaining[0]<0:raise ValueError('provenance allocation budget exceeded')
        if isinstance(v,dict):
            if len(v)>128:raise ValueError('provenance object budget exceeded')
            for k,item in v.items():
                if not isinstance(k,str) or len(k)>128:raise ValueError('provenance key must be bounded text')
                check(item)
        elif isinstance(v,(list,tuple)):
            if len(v)>128:raise ValueError('provenance list budget exceeded')
            for item in v:check(item)
        elif isinstance(v,str):
            if len(v)>4096:raise ValueError('provenance text budget exceeded')
        elif v is not None and not isinstance(v,(bool,int,float)):raise ValueError('provenance must contain JSON values')
    check(value)
    encoded=json.dumps(value,allow_nan=False)
    if len(encoded.encode('utf8'))>65536:raise ValueError('provenance byte budget exceeded')
    return copy.deepcopy(value)


def _ids(value,n,name):
    if not isinstance(value,list) or len(value)!=n or any(not isinstance(v,str) or not v.strip() or len(v)>128 or len(v.encode('utf8'))>512 for v in value) or len(set(value))!=n:
        raise ValueError(name+' requires unique aligned nonempty IDs (IO limit 128 characters / 512 UTF-8 bytes each)')
    return value.copy()


def _covariances(payload,prefix,n,p,return_geometry=False):
    common=prefix+'sampling_covariance';per=prefix+'sampling_covariances'
    if (common in payload)==(per in payload):raise ValueError('Supply exactly one of '+common+' or '+per)
    raw=_array(payload.get(common,payload.get(per)),common,(p,p) if common in payload else (n,p,p))
    if common in payload:raw=raw[None,:,:]
    values=[];records=[];geometries=[]
    for i,S in enumerate(raw):
        geometry=covariance_geometry(S);values.append(geometry['covariance']);geometries.append(geometry)
        records.append({'profile_index':'shared_all_profiles' if common in payload else i,
                        'scale':float(np.max(np.abs(S))),
                        'symmetry_roundoff_normalized':geometry['diagnostics']['symmetry_roundoff_correlation'],
                        **geometry['diagnostics']})
    covariance=np.broadcast_to(np.asarray(values),(n,p,p)) if common in payload else np.asarray(values)
    if return_geometry:return covariance,records,geometries
    return covariance,records


def _validate(payload,config):
    if not isinstance(payload,dict) or set(payload)-PAYLOAD_KEYS:raise ValueError('Unknown or invalid input fields')
    cfg=parameters(config)
    n,p=_preflight_shape(payload.get('values'),'values',axes=(LIMITS['max_profiles'],LIMITS['max_nodes']))
    repeat_keys={k for k in payload if k.startswith('replicate_')}
    if repeat_keys and 'replicate_values' not in payload:raise ValueError('Replicate metadata needs replicate_values')
    # Allocation guards are checked on shapes and lengths before np.asarray/object conversion.
    cov_cells,covariance_groups=_covariance_shape(payload,'',n,p)
    signal_covariance_groups=covariance_groups
    if repeat_keys:
        extra,groups=_covariance_shape(payload,'replicate_',n,p);cov_cells+=extra;covariance_groups+=groups
        if cov_cells>LIMITS['max_covariance_cells']:raise ValueError('Combined covariance cell budget exceeded before array conversion')
        _preflight_shape(payload['replicate_values'],'replicate_values',expected=(n,p))
    _preflight_shape(payload.get('adjacency'),'adjacency',expected=(p,p))
    candidate_n=len(cfg['tau_grid']);vector_copies=candidate_n if cfg['retain_candidate_profiles'] else 0
    vector_cells=n*p*(8+4*bool(repeat_keys))*(1+vector_copies)
    propagation_cells=n*(8*p+32)  # selected SD/range/variance reports and metadata
    export_cells=n*p+candidate_n*n*40+n*40+vector_cells+propagation_cells
    # The historical adapter can retain analysis and flattened tables: reserve both copies.
    export_bytes=2*(1_048_576+candidate_n*n*3072+n*(1+vector_copies)*3072+64*(n*p+vector_cells)+n*(640*p+2048))
    if export_cells>LIMITS['max_export_cells'] or export_bytes>LIMITS['max_export_bytes']:
        raise ValueError('Export allocation budget exceeded before array conversion; reduce submitted profiles/grid or disable full candidate profiles')
    # Conservative arithmetic proxy, not a biological parameter or time guarantee.
    # Count term-wise risk/repeat work, selected vectors, cached covariance
    # factorizations and the selected H-times-factor products per unique Sigma.
    propagation_work=signal_covariance_groups*(p**3+p*p)
    budget=p**3*(covariance_groups+1)+(16+8*bool(repeat_keys))*candidate_n*n*p*p+(4+2*bool(repeat_keys))*n*p*p+propagation_work
    if budget>LIMITS['max_dense_work']:raise ValueError('Dense work budget exceeded before matrix factorization')
    ids=_ids(payload.get('profile_ids'),n,'profile_ids');nodes=_ids(payload.get('node_ids'),p,'node_ids')
    if payload.get('measurement_semantics') not in ('raw_unbiased_measurements','unshrunk_unbiased_effect_estimates'):
        raise ValueError('Use raw unbiased measurements or unshrunk unbiased effects; posterior/EB means are not accepted: the posterior mean already minimizes squared loss under its own posterior, and posterior SD is not sampling noise')
    decl=payload.get('assumptions',{})
    allowed_declarations=set(BASE_DECLARATIONS)|{'known_sampling_covariance_confirmed','independent_replicate_confirmed','replicate_same_latent_mean_confirmed','replicate_matching_confirmed','known_replicate_sampling_covariance_confirmed'}
    if not isinstance(decl,dict) or set(decl)-allowed_declarations or any(not isinstance(v,bool) for v in decl.values()):raise ValueError('assumptions requires only the declared Boolean confirmation fields')
    if any(decl.get(k) is not True for k in BASE_DECLARATIONS):raise ValueError('Confirm fixed external graph/candidates, unbiased zero-mean measurement and common units')
    for key in ('value_unit','graph_source','covariance_source'):_source(payload.get(key),key)
    status=payload.get('covariance_status')
    if status not in ('known','plug_in'):raise ValueError('Declare known or plug_in sampling covariance')
    if status=='known' and decl.get('known_sampling_covariance_confirmed') is not True:raise ValueError('Confirm known sampling covariance')
    Y=_array(payload['values'],'values',(n,p));W=_array(payload.get('adjacency'),'adjacency',(p,p));kind=payload.get('graph_kind','unsigned')
    scale=float(np.max(np.abs(W)));Wn=W/scale if scale else W.copy()
    if kind not in ('signed','unsigned') or kind=='unsigned' and np.any(W<0):raise ValueError('Declare signed graph edges explicitly')
    if np.any(np.diag(W)!=0) or not np.allclose(Wn,Wn.T,rtol=0,atol=64*np.finfo(float).eps*p):raise ValueError('Graph must be symmetric with zero diagonal')
    Wn=(Wn+Wn.T)*.5
    cov,diagnostics,cov_geometries=_covariances(payload,'',n,p,return_geometry=True)
    repeat=None;repeat_cov=None;repeat_diagnostics=[];repeat_status=None;repeat_geometries=[]
    if repeat_keys:
        if any(decl.get(k) is not True for k in ('independent_replicate_confirmed','replicate_same_latent_mean_confirmed','replicate_matching_confirmed')):
            raise ValueError('Confirm independent, matched repeat measurements of the same latent mean')
        if _ids(payload.get('replicate_profile_ids'),n,'replicate_profile_ids')!=ids or _ids(payload.get('replicate_node_ids'),p,'replicate_node_ids')!=nodes:
            raise ValueError('Repeat IDs must match the original profile/node order exactly')
        for key in ('replicate_source','replicate_covariance_source'):_source(payload.get(key),key)
        repeat_status=payload.get('replicate_covariance_status')
        if repeat_status not in ('known','plug_in'):raise ValueError('Declare known or plug_in repeat covariance')
        if repeat_status=='known' and decl.get('known_replicate_sampling_covariance_confirmed') is not True:raise ValueError('Confirm known repeat sampling covariance')
        repeat=_array(payload['replicate_values'],'replicate_values',Y.shape)
        repeat_cov,repeat_diagnostics,repeat_geometries=_covariances(payload,'replicate_',n,p,return_geometry=True)
    provenance=_provenance(payload.get('provenance',{}))
    resources={'dense_work_proxy':budget,'covariance_cells':cov_cells,'cached_covariance_factor_cells':cov_cells,'selected_propagation_work_proxy':propagation_work,'selected_propagation_export_cells':propagation_cells,'unique_signal_covariance_groups':signal_covariance_groups,'export_cells_upper_bound':export_cells,
               'export_bytes_conservative_bound':export_bytes,'limits':dict(LIMITS),
               'guards_are_statistical_parameters':False,'full_candidate_profiles':cfg['retain_candidate_profiles'],
               'historical_adapter_output_copies_reserved':2,'text_limits_are_io_not_statistical':True}
    return {'covariance_geometries':cov_geometries,'repeat_covariance_geometries':repeat_geometries,
            'Y':Y,'W_normalized':Wn,'edge_scale':scale,'cov':cov,'covariance_diagnostics':diagnostics,
            'repeat':repeat,'repeat_cov':repeat_cov,'repeat_covariance_diagnostics':repeat_diagnostics,
            'covariance_status':status,'repeat_covariance_status':repeat_status,'ids':ids,'nodes':nodes,
            'n':n,'p':p,'budget':budget,'resources':resources,'cfg':cfg,'declarations':copy.deepcopy(decl),'provenance':provenance}


def validate_input(payload,config=None):
    """Pure input/PSD/budget checks; no smoother, fitting, prediction or export."""
    d=_validate(payload,config)
    return {'status':'READY','method_id':METHOD_ID,'profile_n':d['n'],'node_n':d['p'],
            'candidate_n':len(d['cfg']['tau_grid']),'dense_work_proxy':d['budget'],'config':d['cfg'],
            'covariance_status':d['covariance_status'],'repeat_supplied':d['repeat'] is not None,
            'fixed_candidate_unbiased_claim':d['covariance_status']=='known','resource_budget':d['resources'],'validation_did_not_fit':True}


def _report(sign,log_abs,value=None):
    if sign==0:return {'value':0.,'sign':0,'log_abs':None,'status':'exact_zero'}
    if sign is None:return {'value':None,'sign':None,'log_abs':None,'status':'unresolved_cancellation'}
    if value is not None and math.isfinite(value) and value!=0:return {'value':float(value),'sign':int(sign),'log_abs':float(log_abs),'status':'finite'}
    try:v=math.exp(log_abs)
    except OverflowError:v=math.inf
    return {'value':sign*v if math.isfinite(v) and v>0 else None,'sign':int(sign),'log_abs':float(log_abs),
            'status':'finite' if math.isfinite(v) and v>0 else 'overflow_log_retained' if math.isinf(v) else 'underflow_log_retained'}


def _scaled(coefficient,scale,power=1):
    if coefficient==0 or scale==0:return _report(0,None)
    log_abs=math.log(abs(coefficient))+power*math.log(scale)
    with np.errstate(over='ignore',under='ignore'):value=float(coefficient*scale) if power==1 else float((coefficient*scale)*scale)
    return _report(1 if coefficient>0 else -1,log_abs,value)


def _combine(terms,divisor=1.):
    if any(t['sign'] is None for t in terms):return _report(None,None)
    terms=[t for t in terms if t['sign']]
    if not terms:return _report(0,None)
    if all(t['value'] is not None for t in terms):
        try:raw=math.fsum(t['value'] for t in terms)/divisor
        except OverflowError:raw=None
        if raw is not None and math.isfinite(raw) and raw!=0:return _report(1 if raw>0 else -1,math.log(abs(raw)),raw)
        if raw==0 and math.fsum(t['value'] for t in terms)==0:return _report(0,None)
    positive=[t['log_abs']-math.log(divisor) for t in terms if t['sign']>0]
    negative=[t['log_abs']-math.log(divisor) for t in terms if t['sign']<0]
    if not positive:return _report(-1,float(special.logsumexp(negative)))
    if not negative:return _report(1,float(special.logsumexp(positive)))
    lp=float(special.logsumexp(positive));ln=float(special.logsumexp(negative))
    if lp==ln:return _report(None,None)
    large,small=(lp,ln) if lp>ln else (ln,lp)
    return _report(1 if lp>ln else -1,large+math.log(-math.expm1(small-large)))


def _vector(values,scale):
    records=[_scaled(float(v),scale) for v in values]
    return {'values':[r['value'] for r in records],'signs':[r['sign'] for r in records],
            'log_abs':[r['log_abs'] for r in records],'status':[r['status'] for r in records]}


def _energy(normalized,scale):return _scaled(math.fsum(float(v)*float(v) for v in normalized),scale,2)


def _scalar_report(value):
    return _report(1 if value>0 else -1,math.log(abs(float(value))),float(value)) if value else _report(0,None)


def _negate(report):
    return {**report,'sign':-report['sign'] if report['sign'] is not None else None,
            'value':-report['value'] if report['value'] is not None else None}


def _product_report(left,right):
    if left['sign'] is None or right['sign'] is None:return _report(None,None)
    if not left['sign'] or not right['sign']:return _report(0,None)
    value=left['value']*right['value'] if left['value'] is not None and right['value'] is not None else None
    return _report(left['sign']*right['sign'],left['log_abs']+right['log_abs'],value)


def _range_vector(reports):
    return {'values':[r['value'] for r in reports],'signs':[r['sign'] for r in reports],
            'log_abs':[r['log_abs'] for r in reports],'status':[r['status'] for r in reports]}


def _dot_report(pairs,budget):
    pairs=[(float(a),float(b)) for a,b in pairs if a!=0 and b!=0]
    terms=[_product_report(_scalar_report(a),_scalar_report(b)) for a,b in pairs]
    result=_combine(terms)
    # fsum cannot recover the rounding errors of products already rounded to
    # the same float. Check cancellation using exact supplied dyadic inputs.
    if _needs_exact(result,terms,len(pairs)):
        if not _take_exact_budget(budget,len(pairs)):return _report(None,None)
        exact=sum((Fraction.from_float(a)*Fraction.from_float(b) for a,b in pairs),Fraction())
        return _fraction_report(exact)
    return result


def _matvec_reports(matrix,values,exact_budget=None):
    budget=exact_budget if exact_budget is not None else {'remaining':200_000,'used':0}
    return [_dot_report(zip(row,values),budget) for row in matrix]


def _square_reports(reports):
    squared=[]
    for r in reports:
        if r['sign'] is None:squared.append(_report(None,None))
        elif not r['sign']:squared.append(_report(0,None))
        else:
            value=r['value']*r['value'] if r['value'] is not None else None
            squared.append(_report(1,2*r['log_abs'],value))
    return squared


def _covariance_trace_terms(H,S,correction=False):
    terms=[];p=len(S)
    for i in range(p):
        product=_product_report(_scalar_report(float(H[i,i])),_scalar_report(float(S[i,i])))
        if correction:terms.extend([product,product,_negate(_scalar_report(float(S[i,i])))])
        else:terms.append(product)
        for j in range(i+1,p):
            # Keep both H entries separate: even their sum may hide a small term.
            for coefficient in (float(H[i,j]),float(H[j,i])):
                product=_product_report(_scalar_report(coefficient),_scalar_report(float(S[i,j])))
                terms.extend([product,product] if correction else [product])
    return terms


def _linear_vectors(y,H,exact_budget=None):
    budget=exact_budget if exact_budget is not None else {'remaining':200_000,'used':0}
    before=budget['used']
    if np.array_equal(H,np.eye(len(y))):
        prediction=[_scalar_report(float(v)) for v in y];residual=[_report(0,None) for v in y]
    else:
        prediction=_matvec_reports(H,y,budget)
        # Do not pre-merge 1-H_jj: that subtraction can discard a weak H_jj.
        residual=[_dot_report([(1.,y[j])]+[(-float(h),v) for h,v in zip(row,y)],budget) for j,row in enumerate(H)]
    return {'prediction':_range_vector(prediction)['values'],'prediction_reports':prediction,
      'prediction_range':_range_vector(prediction),'removed_component':_range_vector(residual)['values'],
      'removed_component_range':_range_vector(residual),'residual_reports':residual,
      'vector_exact_fallback_products':budget['used']-before,
      '_exact_linear_map':(y,H)}


def _fraction_report(value):
    if value==0:return _report(0,None)
    log_abs=math.log(abs(value.numerator))-math.log(value.denominator)
    try:raw=float(value)
    except OverflowError:raw=None
    return _report(1 if value>0 else -1,log_abs,raw)


def _needs_exact(report,terms,p):
    nonzero=[r for r in terms if r['sign']]
    if report['sign'] is None:return True
    if not nonzero or not any(r['sign']==1 for r in nonzero) or not any(r['sign']==-1 for r in nonzero):return False
    if report['sign']==0:return True
    absolute=_combine([{**r,'sign':1,'value':abs(r['value']) if r['value'] is not None else None} for r in nonzero])
    if absolute['sign'] is None:return True
    guard=32*np.finfo(float).eps*(p*p+p+1)
    return report['log_abs']-absolute['log_abs']<=math.log(guard)


def _take_exact_budget(budget,work):
    if budget['remaining']<work:return False
    budget['remaining']-=work;budget['used']+=work;return True


def _exact_linear_values(y,H):
    fy=[Fraction.from_float(float(v)) for v in y]
    prediction=[sum((Fraction.from_float(float(h))*v for h,v in zip(row,fy)),Fraction()) for row in H]
    return fy,prediction


def _exact_fixed_risk(y,H,S,return_components=False):
    fy,prediction=_exact_linear_values(y,H)
    energy=sum(((a-b)**2 for a,b in zip(fy,prediction)),Fraction())
    trace=sum((Fraction.from_float(float(H[i,j]))*Fraction.from_float(float(S[j,i])) for i in range(len(y)) for j in range(len(y))),Fraction())
    noise=sum((Fraction.from_float(float(v)) for v in np.diag(S)),Fraction())
    risk=energy+2*trace-noise
    return (risk,energy,trace,noise) if return_components else risk


def fixed_linear_risk(y,H,covariance,exact_budget=None):
    y=np.asarray(y,float);H=np.asarray(H,float);S=np.asarray(covariance,float);p=len(y)
    budget=exact_budget if exact_budget is not None else {'remaining':200_000,'used':0};before=budget['used']
    result=_linear_vectors(y,H,budget);energy_terms=_square_reports(result['residual_reports']);energy=_combine(energy_terms)
    trace_terms=[_scalar_report(float(value)) for value in np.diag(S)]
    response_terms=_covariance_trace_terms(H,S);correction_terms=_covariance_trace_terms(H,S,True)
    risk_terms=energy_terms+correction_terms;risk=_combine(risk_terms);mse=_combine(risk_terms,p)
    noise=_combine(trace_terms);response=_combine(response_terms);correction=_combine(correction_terms)
    # A resolved total is not a certificate that a cancellation-prone
    # intermediate was resolved. Do not label a rounded intermediate exact zero.
    if _needs_exact(response,response_terms,p):response=_report(None,None)
    if _needs_exact(correction,correction_terms,p):correction=_report(None,None)
    arithmetic='termwise_float_signed_log';spent=0
    # Exactness is only for the supplied floating-point operator/data/covariance.
    # It does not certify upstream eigenvectors, graph construction or model truth.
    if _needs_exact(risk,risk_terms,p):
        work=3*p*p+p
        if _take_exact_budget(budget,work):
            exact,e,t,n=_exact_fixed_risk(y,H,S,return_components=True)
            risk=_fraction_report(exact);mse=_fraction_report(exact/p)
            energy=_fraction_report(e);response=_fraction_report(t);noise=_fraction_report(n);correction=_fraction_report(2*t-n)
            arithmetic='dyadic_exact_cancellation_fallback';spent=work
        else:risk=_report(None,None);mse=_report(None,None);arithmetic='unresolved_exact_budget_exhausted'
    return {**result,'residual_squared_error':energy['value'],'residual_energy_report':energy,
            'noise_trace_report':noise,'response_covariance_trace_report':response,
            'risk_correction_report':correction,'risk_estimate_sum':risk['value'],'risk_sum_report':risk,
            'risk_estimate_mse':mse['value'],'risk_mse_report':mse,'negative_estimate_retained':risk['sign']==-1,
            'risk_arithmetic':arithmetic,'exact_fallback_products':budget['used']-before}


def _repeat_residuals(prediction,y,exact_budget=None):
    budget=exact_budget if exact_budget is not None else {'remaining':200_000,'used':0}
    if isinstance(prediction,dict):
        if 'prediction_reports' not in prediction:raise ValueError('Prediction reports required; globally scaled legacy coordinates are not a range-safe substitute')
        predicted=prediction['prediction_reports']
        if '_exact_linear_map' in prediction:
            original,H=prediction['_exact_linear_map']
            if len(original)!=len(y):raise ValueError('Repeat prediction shape mismatch')
            return [_dot_report([(1.,value)]+[(-float(h),v) for h,v in zip(row,original)],budget) for value,row in zip(y,H)]
    else:predicted=[_scalar_report(float(v)) for v in np.asarray(prediction,float)]
    if len(predicted)!=len(y):raise ValueError('Repeat prediction shape mismatch')
    return [_combine([_scalar_report(float(value)),_negate(pred)]) for value,pred in zip(y,predicted)]


def independent_replicate_risk(prediction,replicate,replicate_covariance,exact_budget=None):
    y=np.asarray(replicate,float);S=np.asarray(replicate_covariance,float);p=len(y)
    budget=exact_budget if exact_budget is not None else {'remaining':200_000,'used':0};before=budget['used']
    residual=_repeat_residuals(prediction,y,budget);energies=_square_reports(residual)
    trace_terms=[_scalar_report(float(v)) for v in np.diag(S)]
    risk_terms=energies+[_negate(r) for r in trace_terms];risk=_combine(risk_terms);mse=_combine(risk_terms,p)
    arithmetic='termwise_float_signed_log';spent=0
    if _needs_exact(risk,risk_terms,p):
        work=2*p*p+2*p if isinstance(prediction,dict) else 3*p
        if _take_exact_budget(budget,work):
            if isinstance(prediction,dict):
                if '_exact_linear_map' not in prediction:raise ValueError('Exact linear map required for a cancellation fallback')
                original,H=prediction['_exact_linear_map'];_,fpred=_exact_linear_values(original,H)
            else:fpred=[Fraction.from_float(float(v)) for v in prediction]
            fy=[Fraction.from_float(float(v)) for v in y]
            exact=sum(((a-b)**2 for a,b in zip(fy,fpred)),Fraction())-sum((Fraction.from_float(float(v)) for v in np.diag(S)),Fraction())
            risk=_fraction_report(exact);mse=_fraction_report(exact/p);arithmetic='dyadic_exact_cancellation_fallback';spent=work
        else:risk=_report(None,None);mse=_report(None,None);arithmetic='unresolved_exact_budget_exhausted'
    return {'repeat_removed_component':_range_vector(residual),'repeat_observation_energy_report':_combine(energies),
            'repeat_noise_trace_report':_combine(trace_terms),'latent_mean_risk_estimate_sum':risk['value'],'latent_risk_sum_report':risk,
            'latent_mean_risk_estimate_mse':mse['value'],'latent_risk_mse_report':mse,'negative_estimate_retained':risk['sign']==-1,
            'risk_arithmetic':arithmetic,'exact_fallback_products':budget['used']-before}


def _graph(d):
    W=d['W_normalized'];L=np.diag(np.abs(W).sum(1))-W
    ev,U=linalg.eigh((L+L.T)*.5);tol=128*np.finfo(float).eps*d['p']*max(1.,float(np.max(np.abs(ev))))
    if ev[0]<-tol:raise ValueError('Graph Laplacian did not resolve as PSD')
    ev=np.maximum(ev,0);largest=float(ev[-1]);spectrum=ev/largest if largest>tol else np.zeros_like(ev)
    return spectrum,U,{'normalized_eigenvalues':spectrum.tolist(),'edge_scale':d['edge_scale'],
                       'lambda_max_in_scaled_edge_units':largest,'psd_tolerance':tol,
                       'zero_graph':bool(largest<=tol)}


def _operator(spectrum,U,tau,f):
    if tau==0 or not np.any(spectrum):return np.eye(len(spectrum))
    gains=np.exp(-tau*spectrum) if f=='heat' else 1/(1+tau*spectrum)
    return (U*gains)@U.T


def _key(report):
    if report['sign'] is None:raise ValueError('An unresolved score cannot be excluded from selection')
    return (0,-report['log_abs']) if report['sign']<0 else (1,0.) if report['sign']==0 else (2,report['log_abs'])


def _clean(x):
    if isinstance(x,np.ndarray):return _clean(x.tolist())
    if isinstance(x,np.generic):return _clean(x.item())
    if isinstance(x,dict):return {k:_clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [_clean(v) for v in x]
    return x


_SCALAR_FIELDS=('residual_squared_error','residual_energy_report','noise_trace_report',
 'response_covariance_trace_report','risk_correction_report','risk_estimate_sum','risk_sum_report',
 'risk_estimate_mse','risk_mse_report','negative_estimate_retained','risk_arithmetic','exact_fallback_products')


def _scalar_row(result,ident,tau,known,status,repeat=None):
    row={'profile_id':ident,'tau':tau,**{k:result[k] for k in _SCALAR_FIELDS},
         'fixed_candidate_unbiased_under_declarations':known,'covariance_status':status}
    if repeat is not None:row['repeat_evaluation']={k:v for k,v in repeat.items() if k!='repeat_removed_component'}
    return row


def _full_profile(result,row,repeat=None):
    full=dict(row)
    full.update(prediction=result['prediction'],removed_component=result['removed_component'],
                prediction_range={k:v for k,v in result['prediction_range'].items() if k!='values'},
                removed_component_range={k:v for k,v in result['removed_component_range'].items() if k!='values'})
    if repeat is not None:full['repeat_removed_component']=repeat['repeat_removed_component']
    return full


def analyze(payload,config=None,outdir=None):
    d=_validate(payload,config);cfg=d['cfg'];spectrum,U,graph=_graph(d)
    risk_rows=[];curve=[];candidate_profiles=[];known=d['covariance_status']=='known'
    exact_budget={'remaining':200_000,'used':0}
    for tau in cfg['tau_grid']:
        H=_operator(spectrum,U,tau,cfg['filter']);batch=[]
        for i,y in enumerate(d['Y']):
            result=fixed_linear_risk(y,H,d['cov'][i],exact_budget);repeat=None
            if d['repeat'] is not None:
                repeat=independent_replicate_risk(result,d['repeat'][i],d['repeat_cov'][i],exact_budget)
                repeat['known_covariance_conditional_risk_claim']=d['repeat_covariance_status']=='known'
            record=_scalar_row(result,d['ids'][i],tau,known,d['covariance_status'],repeat)
            risk_rows.append(record);batch.append(record)
            if cfg['retain_candidate_profiles']:candidate_profiles.append(_full_profile(result,record,repeat))
        score=_combine([r['risk_sum_report'] for r in batch],d['n']*d['p'])
        item={'tau':tau,'mean_risk_estimate_mse':score['value'],'score_report':score,'profile_n':d['n'],
              'unit':payload['value_unit']+' squared','fixed_candidate_unbiased_under_declarations':known}
        if d['repeat'] is not None:item['repeat_corrected_mean_risk_report']=_combine([r['repeat_evaluation']['latent_risk_sum_report'] for r in batch],d['n']*d['p'])
        curve.append(item)
    selected_profiles=[]
    if cfg['mode']=='data_driven' and any(r['score_report']['sign'] is None for r in curve):
        selected={'status':'unavailable_unresolved_candidate','tau':None,'same_data_minimum_is_unbiased_selected_risk':False}
    else:
        tau=min(curve,key=lambda r:(_key(r['score_report']),r['tau']))['tau'] if cfg['mode']=='data_driven' else cfg['tau']
        chosen=next(r for r in curve if r['tau']==tau)
        selected={'status':'complete','tau':tau,'selection':'same_data_minimum_ure' if cfg['mode']=='data_driven' else 'fixed_declared_parameter',
                  'score_report':chosen['score_report'],'same_data_minimum_is_unbiased_selected_risk':False,
                  'fixed_declared_score_unbiased_under_declarations':known and cfg['mode']!='data_driven'}
        if d['repeat'] is not None:
            selected['independent_repeat_risk_report']=chosen['repeat_corrected_mean_risk_report']
            selected['repeat_not_used_for_selection']=True
            selected['repeat_conditional_unbiased_claim']=d['repeat_covariance_status']=='known'
        # Recompute only the selected vectors: no all-candidate vector cache is retained by default.
        H=_operator(spectrum,U,tau,cfg['filter'])
        rows=[r for r in risk_rows if r['tau']==tau]
        propagated_cache={}
        for i,y in enumerate(d['Y']):
            result=_linear_vectors(y,H,exact_budget);repeat=None
            if d['repeat'] is not None:repeat={'repeat_removed_component':_range_vector(_repeat_residuals(result,d['repeat'][i],exact_budget))}
            full=_full_profile(result,rows[i],repeat)
            full['selected_vector_exact_fallback_products']=result['vector_exact_fallback_products']
            if any(r['sign'] is None for r in result['prediction_reports']+result['residual_reports']):
                selected['status']='partial_unresolved_vectors'
            if repeat is not None and any(v is None for v in repeat['repeat_removed_component']['signs']):
                selected['status']='partial_unresolved_repeat_vectors'
            geometry_index=0 if len(d['covariance_geometries'])==1 else i
            if geometry_index not in propagated_cache:
                propagated_cache[geometry_index]=propagated_from_geometry(H,d['covariance_geometries'][geometry_index])
            full.update(propagated_cache[geometry_index])
            if any(v is None for v in full['propagated_sampling_sd_range']['sign']):
                selected['status']='partial_unresolved_propagation'
            full['sampling_noise_propagation']={
                'target_mean':'H mu for a fixed H','covariance_status':d['covariance_status'],
                'operator_is_fixed':cfg['mode']!='data_driven',
                'fixed_operator_known_covariance_identity':known and cfg['mode']!='data_driven',
                'selected_operator_covariance_claim':False,'original_mu_confidence_interval_claim':False,
                'interpretation':'Fixed-H plug-in description only for an outcome-selected operator' if cfg['mode']=='data_driven' else 'Fixed-operator sampling covariance around H mu',
                'full_p_by_p_covariance_exported':False}
            selected_profiles.append(full)
        d['resources']['selected_propagation_unique_computations']=len(propagated_cache)
        d['resources']['selected_propagation_profile_reuses']=d['n']-len(propagated_cache)
    d['resources'].update(exact_arithmetic_products_limit=200_000,exact_arithmetic_products_used=exact_budget['used'])
    output=_clean({'schema':SCHEMA,'method_id':METHOD_ID,'status':'complete' if selected['status']=='complete' and all(r['score_report']['sign'] is not None for r in curve) else 'partial','risk_rows':risk_rows,'curve':curve,'selected':selected,
      'raw_values':d['Y'],'selected_profiles':selected_profiles,'profile_ids':d['ids'],'node_ids':d['nodes'],'config':cfg,'graph':graph,
      'covariance_status':d['covariance_status'],'covariance_diagnostics':d['covariance_diagnostics'],
      'repeat_covariance_status':d['repeat_covariance_status'],'repeat_covariance_diagnostics':d['repeat_covariance_diagnostics'],
      'assumptions':d['declarations'],'provenance':d['provenance'],'resource_budget':d['resources'],'formulas':FORMULAS,'references':REFERENCES,
      'numeric_log_coordinate':'Per-coordinate signed log magnitudes retain original numeric units; risk logs are relative to one squared declared value unit. Row-wise direct residual and trace contractions avoid global rescaling loss.',
      'value_unit':payload['value_unit'],'input_sources':{k:payload.get(k) for k in ('graph_source','covariance_source','replicate_source','replicate_covariance_source') if k in payload},'measurement_semantics':payload['measurement_semantics'],'source_verification':'Declarations recorded, not independently established by this matrix.',
      'risk_claim':'Fixed linear known-sampling-covariance identity' if known else 'Plug-in covariance diagnostic; no unbiasedness guarantee',
      'original_values_replaced':False,'new_dependencies':False})
    output['summary']={'profile_n':d['n'],'node_n':d['p'],'candidate_n':len(curve),'selected_tau':selected.get('tau'),'covariance_status':d['covariance_status'],'risk_unit':payload['value_unit']+' squared','same_data_minimum_is_unbiased_selected_risk':False}
    if cfg['retain_candidate_profiles']:output['candidate_profiles']=_clean(candidate_profiles)
    serialized=json.dumps(output,ensure_ascii=False,indent=2,allow_nan=False)
    if len(serialized.encode('utf8'))>LIMITS['max_export_bytes']:raise ValueError('Actual serialized export exceeds the explicit byte budget; no output written')
    if outdir is not None:
        folder=Path(outdir);folder.mkdir(parents=True,exist_ok=True)
        (folder/'result.json').write_text(serialized,encoding='utf8')
        (folder/'fixed_graph_risk_replay.json').write_text(json.dumps({'payload':payload,'config':config or {}},ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    return output


def example():
    p=4;W=np.diag(np.ones(p-1),1);W=W+W.T
    return {'synthetic':True,'method_id':METHOD_ID,'payload':{'values':[[.1,.15,.12,.08],[.2,-.1,.1,-.2]],
      'profile_ids':['synthetic_profile_A','synthetic_profile_B'],'node_ids':['n1','n2','n3','n4'],
      'measurement_semantics':'raw_unbiased_measurements','adjacency':W.tolist(),'graph_kind':'unsigned',
      'sampling_covariance':(np.eye(p)*.01).tolist(),'covariance_status':'known',
      'covariance_source':'Known noise model in this synthetic example','graph_source':'Prespecified synthetic path',
      'value_unit':'synthetic signal unit','assumptions':{**dict.fromkeys(BASE_DECLARATIONS,True),'known_sampling_covariance_confirmed':True},
      'provenance':{'kind':'synthetic','private_study_data':False}},'config':{'mode':'default'}}
