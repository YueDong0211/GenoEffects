"""Bounded, immutable HTTP orchestration for the registered method library."""
from __future__ import annotations
import copy,gzip,hashlib,json,math
from pathlib import Path

MAX_REQUEST_BYTES=20*1024**2
MAX_SAVED_BYTES=64*1024**2
MAX_MATRIX_CELLS=2_000_000
MAX_WORK=100_000_000
from method_input_contracts import base_payload_keys
PAYLOAD_KEYS=base_payload_keys()
from bayesian_joint import PAYLOAD_KEYS as _JOINT_PAYLOAD_KEYS
from bayesian_sparse import PAYLOAD_KEYS as _SPARSE_PAYLOAD_KEYS
from bayesian_causal_forest import PAYLOAD_KEYS as _FOREST_PAYLOAD_KEYS
from bayesian_evolution import PHYLOGENY_KEYS as _PHYLOGENY_PAYLOAD_KEYS, SELECTION_KEYS as _SELECTION_PAYLOAD_KEYS
from conditional_joint import PAYLOAD_KEYS as _CONDITIONAL_PAYLOAD_KEYS
from spectral_signal import PAYLOAD_KEYS as _SIGNAL_PAYLOAD_KEYS
from matched_filter import PAYLOAD_KEYS as _MATCHED_PAYLOAD_KEYS
from study_sources import METHODS as STUDY_METHODS, SELECTOR_KEYS as STUDY_SELECTOR_KEYS
from complete_registry import modules as _complete_modules
from complete_sources import METHODS as _COMPLETE_SOURCE_METHODS, SELECTOR_KEYS as _COMPLETE_SELECTORS
COMPLETE_MODULES = _complete_modules()
STUDY_METHODS = STUDY_METHODS | (_COMPLETE_SOURCE_METHODS & set(COMPLETE_MODULES))
STUDY_SELECTOR_KEYS = {**STUDY_SELECTOR_KEYS, **{key: _COMPLETE_SELECTORS[key] for key in STUDY_METHODS & _COMPLETE_SOURCE_METHODS}}
PAYLOAD_KEYS.update({key: set(module.PAYLOAD_KEYS) for key, module in COMPLETE_MODULES.items()})
from ordinal_association import PAYLOAD_KEYS as _ORDINAL_KEYS
from hap_omnibus import PAYLOAD_KEYS as _HAP_KEYS
from phenotype_validation import PAYLOAD_KEYS as _VALIDATION_KEYS
PAYLOAD_KEYS.update(ordinal_association=set(_ORDINAL_KEYS),hap_omnibus=set(_HAP_KEYS),phenotype_validation=set(_VALIDATION_KEYS))
PAYLOAD_KEYS.update({'bayesian_joint':set(_JOINT_PAYLOAD_KEYS), 'bayesian_sparse':set(_SPARSE_PAYLOAD_KEYS),
                    'bayesian_causal_forest':set(_FOREST_PAYLOAD_KEYS), 'bayesian_phylogeny':set(_PHYLOGENY_PAYLOAD_KEYS),
                    'bayesian_selection':set(_SELECTION_PAYLOAD_KEYS), 'conditional_joint':set(_CONDITIONAL_PAYLOAD_KEYS),
                    'spectral_signal':set(_SIGNAL_PAYLOAD_KEYS), 'matched_filter':set(_MATCHED_PAYLOAD_KEYS)})
MATRIX_METHODS={'bayesian_joint','bayesian_sparse','conditional_joint'}
CAUSAL_METHODS={'bayesian_gformula','bayesian_causal_forest'}
PROFILE_METHODS={'spectral_signal'}
SAVED_MATRIX_METHODS=MATRIX_METHODS|{'bayesian_causal_forest'}|PROFILE_METHODS|STUDY_METHODS

class _PreparedAlignedRequest(dict):
 """In-process source receipt; JSON uploads cannot construct this type.

 The serialized request remains a portable matrix replay. Its uploaded replay
 is labelled supplied_json, with the original receipt retained in the payload.
 Only the server's aligned-column resolver attaches trusted source ownership.
 """
 def __init__(self,request,source):
  from historical_methods import digest
  super().__init__(copy.deepcopy(request))
  self._resolved_source=copy.deepcopy(source)
  self._resolved_request_sha256=digest(request)

def _json(value,limit,label):
 try:body=json.dumps(value,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf8')
 except (TypeError,ValueError,OverflowError,RecursionError) as exc:raise ValueError(label+' must contain finite, JSON-serializable values') from exc
 if len(body)>limit:raise ValueError(f'{label} exceeds the {limit//1024**2} MB method-library limit')
 return body

def _integer(value,name,lo,hi):
 if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or int(value)!=value or not lo<=value<=hi:raise ValueError(f'{name} must be an integer in [{lo},{hi}]')
 return int(value)

def _entry(method_id):
 from historical_methods import catalog
 if not isinstance(method_id,str):raise ValueError('method_id must be a registered string identifier')
 entry=next((m for m in catalog()['methods'] if m['id']==method_id),None)
 if entry is None:raise ValueError('Unknown method: '+method_id)
 return entry

def method_example(method_id):
 from historical_methods import example
 _entry(method_id)
 return example(method_id)

def validate_request(request):
 """Fast checks before a job is queued; no scientific calculation or path access."""
 from historical_methods import CONFIG_KEYS
 if not isinstance(request,dict):raise ValueError('Method request must be an object')
 unknown=set(request)-{'method_id','payload','config','run_id','synthetic','dataset_id','matrix_run_id'}
 if unknown:raise ValueError('Unknown method request fields: '+', '.join(sorted(unknown)))
 _json(request,MAX_REQUEST_BYTES,'Method request')
 method=request.get('method_id');entry=_entry(method)
 if not entry.get('callable'):raise ValueError('This method is viewed through its registered existing workflow or historical result')
 data=request.get('payload',{});cfg=request.get('config',{})
 if not isinstance(data,dict) or not isinstance(cfg,dict):raise ValueError('payload and config must be objects')
 if set(cfg)-CONFIG_KEYS[method]:raise ValueError('Unknown '+method+' settings: '+', '.join(sorted(set(cfg)-CONFIG_KEYS[method])))
 source_selector='dataset_id' in request or 'matrix_run_id' in request
 if sum(field in request for field in ('dataset_id','matrix_run_id','run_id'))>1:raise ValueError('Choose exactly one current dataset, saved matrix run or saved posterior source')
 payload_keys=(STUDY_SELECTOR_KEYS[method] if method in STUDY_METHODS else {'conditions'} if method in PROFILE_METHODS else {'trait','exposure','covariates'} if method in CAUSAL_METHODS else {'trait','markers'} if method in MATRIX_METHODS else {'trait','pairs'}) if source_selector else PAYLOAD_KEYS.get(method,{'saved_result'})
 if set(data)-payload_keys:raise ValueError('Unknown payload fields for '+method+': '+', '.join(sorted(set(data)-payload_keys)))
 if 'synthetic' in request and not isinstance(request['synthetic'],bool):raise ValueError('synthetic must be true or false')
 if 'matrix_run_id' in request:
  from saved_matrix_source import validate_id
  validate_id(request['matrix_run_id'])
  if method not in SAVED_MATRIX_METHODS:raise ValueError('Saved original matrix input is not registered for this method')
  if request.get('synthetic'):raise ValueError('A saved matrix source cannot be relabelled as a registered synthetic example')
 if 'dataset_id' in request:
  if method not in {'pair_identifiability'}|CAUSAL_METHODS|MATRIX_METHODS|PROFILE_METHODS|STUDY_METHODS:raise ValueError('Aligned dataset input is not registered for this method')
  ident=request['dataset_id']
  if not isinstance(ident,str) or not ident or len(ident)>100 or not ident.replace('_','').isalnum():raise ValueError('Invalid aligned dataset identifier')
  allowed=STUDY_SELECTOR_KEYS[method] if method in STUDY_METHODS else {'conditions'} if method in PROFILE_METHODS else {'trait','exposure','covariates'} if method in CAUSAL_METHODS else {'trait','markers'} if method in MATRIX_METHODS else {'trait','pairs'}
  if set(data)-allowed or 'run_id' in request:raise ValueError('Choose aligned dataset or supplied matrices, not both')
  if request.get('synthetic'):raise ValueError('An aligned dataset cannot be relabelled as the registered synthetic example')
 if 'run_id' in request:
  ident=request['run_id']
  if not isinstance(ident,str) or not ident or len(ident)>100 or not ident.replace('_','').isalnum():raise ValueError('Invalid saved run identifier')
  if PAYLOAD_KEYS.get(method) is not None:raise ValueError('Saved run references are available only for posterior-result methods')
  if 'saved_result' in data:raise ValueError('Supply run_id or payload.saved_result, not both')
 if method in CAUSAL_METHODS and not source_selector and 'sample_ids' not in data:raise ValueError('Original sample IDs are required for causal input')
 if not source_selector:_limits(method,data,cfg)
 return request

def prepare_method_request(request,datasets,here=None):
 """Freeze explicitly selected aligned columns before the background job starts."""
 validate_request(request)
 if 'matrix_run_id' in request:
  if here is None:raise ValueError('Saved matrix selection requires the application source resolver')
  from saved_matrix_source import load_saved_matrix
  data,receipt=load_saved_matrix(here,request['matrix_run_id'])
  # Reuse the same original-column resolver, then replace its memory-dataset
  # receipt with the exact completed-run owner and byte hashes.
  selector={k:copy.deepcopy(v) for k,v in request.items() if k!='matrix_run_id'}
  selector['dataset_id']=request['matrix_run_id']
  resolved=_prepare_study_request(selector,data) if request['method_id'] in STUDY_METHODS else _prepare_profile_request(selector,data) if request['method_id'] in PROFILE_METHODS else _prepare_causal_request(selector,data) if request['method_id'] in CAUSAL_METHODS else _prepare_matrix_request(selector,data)
  source={**copy.deepcopy(resolved._resolved_source),**receipt}
  source.pop('dataset_id',None)
  provenance=resolved['payload'].get('provenance',{})
  provenance={**copy.deepcopy(provenance),**receipt}
  provenance.pop('dataset_id',None)
  resolved['payload']['provenance']=provenance
  return _PreparedAlignedRequest(dict(resolved),source)
 if 'dataset_id' not in request:return copy.deepcopy(request)
 ident=request['dataset_id'];data=datasets.get(ident)
 if data is None:raise ValueError('Aligned dataset is no longer available; reopen or reimport the matrices')
 if request['method_id'] in STUDY_METHODS:return _prepare_study_request(request,data)
 if request['method_id'] in CAUSAL_METHODS:return _prepare_causal_request(request,data)
 if request['method_id'] in MATRIX_METHODS:return _prepare_matrix_request(request,data)
 if request['method_id'] in PROFILE_METHODS:return _prepare_profile_request(request,data)
 payload=request.get('payload',{});trait=payload.get('trait');pairs=payload.get('pairs')
 traits=data.get('trait_names',[]);haps=data.get('hap_names',[])
 if trait not in traits:raise ValueError('Choose a phenotype present in this aligned dataset')
 if not isinstance(pairs,list) or not 1<=len(pairs)<=512:raise ValueError('Choose 1 to 512 explicit candidate pairs')
 selected=[]
 for pair in pairs:
  names=[pair.get('hap_a'),pair.get('hap_b')] if isinstance(pair,dict) else pair
  if not isinstance(names,list) or len(names)!=2 or any(not isinstance(h,str) or h not in haps for h in names):raise ValueError('Each pair must name two existing candidate columns')
  for name in names:
   if name not in selected:selected.append(name)
 mode=data.get('encoding',{});mode=mode.get('mode') if isinstance(mode,dict) else mode
 if mode not in ('binary','categorical'):raise ValueError('This diagnostic requires carrier indicators; dosage is not converted to carrier status automatically')
 indices=[haps.index(h) for h in selected];j=traits.index(trait)
 from historical_methods import digest
 resolved={'genotype':[[row[i] for i in indices] for row in data['X']],
           'sample_ids':data['sample_ids'],'hap_ids':selected,
           'phenotype':[row[j] for row in data['Y']],
           'covariates':data.get('C',[[] for _ in data['sample_ids']]),
           'trait':trait,'pairs':pairs,
           'provenance':{'source_kind':'aligned_dataset','dataset_id':ident,
                         'source_hashes':data.get('source_hashes',{}),
                         'encoding':mode,'covariate_names':data.get('covariate_names',[]),
                         'sample_ids_sha256':digest(data['sample_ids']),
                         'selected_columns_sha256':digest(selected)}}
 result=copy.deepcopy({k:v for k,v in request.items() if k!='dataset_id'})
 result['payload']=copy.deepcopy(resolved)
 validate_request(result)
 source={**copy.deepcopy(resolved['provenance']),
         'selected_trait':trait,'selected_columns':copy.deepcopy(selected),
         'source_run_id':None}
 return _PreparedAlignedRequest(result,source)

def _prepare_study_request(request,data):
 if request['method_id'] in _COMPLETE_SOURCE_METHODS:
  from complete_sources import resolve
 else:
  from study_sources import resolve
 resolved,source=resolve(request,data)
 validate_request(resolved)
 return _PreparedAlignedRequest(resolved,source)

def _prepare_profile_request(request,data):
 """Keep original phenotype coordinates; filtering is recorded by the analyzer."""
 import numpy as np
 from historical_methods import digest
 traits=data.get('trait_names',[]);samples=data.get('sample_ids',[]);raw=data.get('Y')
 if not isinstance(traits,list) or any(not isinstance(v,str) or not v for v in traits) or len(set(traits))!=len(traits):raise ValueError('Source condition IDs must be unique text')
 if not isinstance(samples,list) or not samples or any(not isinstance(v,str) or not v for v in samples) or len(set(samples))!=len(samples):raise ValueError('Source sample IDs must be unique text')
 chosen=request.get('payload',{}).get('conditions',traits)
 if not isinstance(chosen,list) or not chosen or any(not isinstance(v,str) or v not in traits for v in chosen) or len(set(chosen))!=len(chosen):raise ValueError('Choose unique original phenotype columns')
 if not isinstance(raw,(list,np.ndarray)) or len(raw)!=len(samples) or any(not isinstance(r,(list,tuple,np.ndarray)) or len(r)!=len(traits) for r in raw):raise ValueError('Original phenotype dimensions do not align with identifiers')
 indices=[traits.index(v) for v in chosen];matrix=[]
 for row in raw:
  converted=[]
  for j in indices:
   v=row[j]
   if v is None:converted.append(None);continue
   if isinstance(v,(bool,np.bool_)) or not isinstance(v,(int,float,np.integer,np.floating)) or abs(v)>1e100 or np.isinf(v):raise ValueError('Phenotypes require finite-scale numeric values or explicit missing entries')
   converted.append(float(v) if np.isfinite(v) else None)
  matrix.append(converted)
 source={'source_kind':'aligned_dataset','dataset_id':request['dataset_id'],'source_hashes':copy.deepcopy(data.get('source_hashes',{})),
         'selected_conditions':chosen,'sample_ids_sha256':digest(samples),'selected_columns_sha256':digest(chosen),'phenotype_role':'Original observations; no association estimates or inferred noise covariance substituted.'}
 result=copy.deepcopy({k:v for k,v in request.items() if k!='dataset_id'})
 result['payload']={'matrix':matrix,'row_ids':samples,'condition_ids':chosen,'provenance':source}
 validate_request(result)
 return _PreparedAlignedRequest(result,{**source,'source_run_id':None})

def _prepare_matrix_request(request,data):
 """Freeze observed original design columns; filtering is explicit and aligned."""
 import numpy as np
 from historical_methods import digest
 selector=request.get('payload',{});trait=selector.get('trait')
 traits=data.get('trait_names',[]);markers=data.get('hap_names',[]);samples=data.get('sample_ids',[])
 if not isinstance(traits,list) or any(not isinstance(s,str) or not s for s in traits) or len(set(traits))!=len(traits) or trait not in traits:raise ValueError('Choose a phenotype with a unique original ID in this aligned dataset')
 if not isinstance(samples,list) or not samples or any(not isinstance(s,str) or not s for s in samples) or len(set(samples))!=len(samples):raise ValueError('Aligned sample IDs must be nonempty and unique')
 if not isinstance(markers,list) or any(not isinstance(s,str) or not s for s in markers) or len(set(markers))!=len(markers):raise ValueError('Aligned marker IDs must be unique')
 selected=selector.get('markers',markers)
 if not isinstance(selected,list) or not selected or any(not isinstance(s,str) or s not in markers for s in selected) or len(set(selected))!=len(selected):raise ValueError('markers must select unique existing original columns')
 n=len(samples);indices=[markers.index(s) for s in selected];trait_index=traits.index(trait)
 if n>800 or len(selected)>10000 or n*len(selected)>MAX_MATRIX_CELLS:raise ValueError('Select at most 800 samples, 10000 original columns and 2000000 matrix cells')
 names=data.get('covariate_names',[]);raw_C=data.get('C')
 if not isinstance(names,list) or any(not isinstance(s,str) or not s for s in names) or len(set(names))!=len(names):raise ValueError('Aligned covariate names must be unique text identifiers')
 if raw_C is None:raw_C=[[] for _ in samples]
 raw_X=data.get('X');raw_Y=data.get('Y')
 if not isinstance(raw_X,(list,np.ndarray)) or not isinstance(raw_Y,(list,np.ndarray)) or len(raw_X)!=n or len(raw_Y)!=n or any(not isinstance(row,(list,tuple,np.ndarray)) or len(row)!=len(markers) for row in raw_X) or any(not isinstance(row,(list,tuple,np.ndarray)) or len(row)!=len(traits) for row in raw_Y):raise ValueError('Aligned dimensions do not match their sample and column IDs')
 def numeric(values,label):
  try:
   obj=np.asarray(values,dtype=object)
   if any(v is not None and (isinstance(v,(bool,np.bool_,str,list,dict)) or not isinstance(v,(int,float,np.integer,np.floating))) for v in obj.flat):raise ValueError(label+' must contain original numeric values or missing entries')
   return np.asarray(values,dtype=float)
  except (TypeError,OverflowError):raise ValueError(label+' must be numeric and rectangular') from None
 # Materialize only the explicit chosen columns; a small selection never
 # expands an arbitrarily large aligned source panel into a dense full copy.
 chosen=numeric([[row[j] for j in indices] for row in raw_X],'Aligned genotype')
 y=numeric([row[trait_index] for row in raw_Y],'Aligned phenotype');C=numeric(raw_C,'Aligned covariates')
 if C.shape!=(n,len(names)):raise ValueError('Aligned covariate dimensions do not match their sample and column IDs')
 if np.isinf(chosen).any() or np.isinf(y).any() or np.isinf(C).any():raise ValueError('Infinite aligned input values are invalid')
 keep=np.isfinite(y)&np.isfinite(chosen).all(axis=1)&np.isfinite(C).all(axis=1)
 excluded=[]
 for i in np.flatnonzero(~keep):
  reasons=[]
  if not np.isfinite(y[i]):reasons.append('selected_trait_missing')
  if not np.isfinite(chosen[i]).all():reasons.append('selected_marker_missing')
  if not np.isfinite(C[i]).all():reasons.append('covariate_missing')
  excluded.append({'sample_id':samples[i],'reasons':reasons})
 K=data.get('K')
 if K is not None:
  K=numeric(K,'Aligned kinship')
  if K.shape!=(n,n) or not np.isfinite(K).all():raise ValueError('Aligned kinship must be a finite square matrix in source sample order')
  # Validate the original matrix before subsetting: excluded phenotypes cannot
  # hide an invalid source covariance.
  scale=float(np.max(np.abs(K)))
  if scale==0:raise ValueError('Aligned source kinship must be PSD with positive trace')
  normalized=K/scale
  if not np.allclose(normalized,normalized.T,rtol=1e-10,atol=1e-10):raise ValueError('Aligned source kinship must be symmetric')
  ev=np.linalg.eigvalsh((normalized+normalized.T)/2)
  tol=np.finfo(float).eps*n*float(np.max(np.abs(ev)))*64
  if ev[0]<-tol or np.mean(np.diag(normalized))<=0:raise ValueError('Aligned source kinship must be PSD with positive trace')
  # Validation is scale invariant and precedes the phenotype mask. Preserve
  # the original supplied matrix units for the selected method; add no jitter.
  K=K[np.ix_(keep,keep)].tolist()
 kept_ids=[s for s,k in zip(samples,keep) if k]
 mode=data.get('encoding',{});mode=mode.get('mode') if isinstance(mode,dict) else mode
 provenance={'source_kind':'aligned_dataset','dataset_id':request['dataset_id'],
             'source_hashes':copy.deepcopy(data.get('source_hashes',{})),'encoding':mode,
             'selected_trait':trait,'selected_columns':list(selected),'source_sample_n':n,'analysis_sample_n':len(kept_ids),
             'sample_ids_sha256':digest(kept_ids),'source_sample_ids_sha256':digest(samples),'selected_columns_sha256':digest(selected),
             'excluded_samples':excluded,'missingness':'Complete cases of selected trait, selected genotype columns and every supplied covariate; X,C,K subset by exactly the same source indices.',
             'marker_identity':'Original source IDs retained; no re-haplotyping, automatic matching or allele recoding.'}
 panel={'sample_ids':kept_ids,'genotype':chosen[keep].tolist(),'marker_ids':list(selected),'phenotype':y[keep].tolist(),
        'covariates':C[keep].tolist(),'covariate_names':copy.deepcopy(names),'trait':trait,'provenance':provenance}
 if K is not None:panel['kinship']=K
 resolved=copy.deepcopy({k:v for k,v in request.items() if k!='dataset_id'});resolved['payload']=panel
 validate_request(resolved)
 return _PreparedAlignedRequest(resolved,{**provenance,'source_run_id':None})

def _prepare_causal_request(request,data):
 """Resolve only explicit original columns, keeping source ownership server-side."""
 from historical_methods import digest
 if request['method_id']=='bayesian_causal_forest' and request.get('config',{}).get('propensity_mode','auto')=='supplied':raise ValueError('Supplied propensity scores require the complete individual-level payload with its propensity vector; aligned column selection uses auto propensity')
 selector=request.get('payload',{});trait=selector.get('trait');exposure=selector.get('exposure');selected=selector.get('covariates',[])
 traits=data.get('trait_names',[]);haps=data.get('hap_names',[]);names=data.get('covariate_names',[])
 if trait not in traits or exposure not in haps:raise ValueError('Choose an existing phenotype and exposure column')
 if not isinstance(selected,list) or any(not isinstance(c,str) or c not in names for c in selected) or len(set(selected))!=len(selected):raise ValueError('Choose unique existing pre-exposure covariate columns')
 mode=data.get('encoding',{});mode=mode.get('mode') if isinstance(mode,dict) else mode
 if mode not in ('binary','categorical'):raise ValueError('This causal contrast requires an original binary exposure column')
 sample_ids=data.get('sample_ids',[]);n=len(sample_ids);j=traits.index(trait);k=haps.index(exposure);indices=[names.index(c) for c in selected]
 if len(set(sample_ids))!=n:raise ValueError('Sample IDs must be unique')
 if len(data.get('X',[]))!=n or len(data.get('Y',[]))!=n or any(len(row)!=len(haps) for row in data['X']) or any(len(row)!=len(traits) for row in data['Y']):raise ValueError('Aligned phenotype and genotype dimensions do not match sample IDs')
 C=data.get('C',[[] for _ in sample_ids])
 if len(C)!=n or any(len(row)!=len(names) for row in C):raise ValueError('Aligned covariate dimensions do not match sample IDs')
 provenance={'source_kind':'aligned_dataset','dataset_id':request['dataset_id'],'source_hashes':copy.deepcopy(data.get('source_hashes',{})),'encoding':mode,'selected_trait':trait,'selected_exposure':exposure,'selected_covariates':selected,'sample_ids_sha256':digest(sample_ids),'covariate_role':'Explicitly selected pre-exposure adjustment set; role is specified by the study design','kinship_present_in_aligned_source':data.get('K') is not None,'kinship_used':False}
 panel={'sample_ids':sample_ids,'outcome':[row[j] for row in data['Y']],'exposure':[row[k] for row in data['X']],'covariates':[[row[i] for i in indices] for row in C],'covariate_names':selected,'outcome_name':trait,'exposure_name':exposure,'provenance':provenance}
 resolved=copy.deepcopy({k:v for k,v in request.items() if k!='dataset_id'});resolved['payload']=copy.deepcopy(panel);validate_request(resolved)
 return _PreparedAlignedRequest(resolved,provenance)

def _limits(method,data,cfg):
 if method in COMPLETE_MODULES:
  COMPLETE_MODULES[method].validate_input(data,cfg)
  return
 if method in STUDY_METHODS:
  import importlib
  importlib.import_module(method).validate_input(data,cfg)
  return
 if method in ('spectral_signal','matched_filter'):
  from spectral_signal import validate_input as spectral_validate
  from matched_filter import validate_input as matched_validate
  (spectral_validate if method=='spectral_signal' else matched_validate)(data,cfg)
  return
 if method in ('bayesian_joint','bayesian_sparse','conditional_joint','bayesian_causal_forest','bayesian_phylogeny','bayesian_selection'):
  # These are shape/parameter validators only; none probes or starts native R.
  if method=='bayesian_joint':
   from bayesian_joint import validate_input
  elif method=='bayesian_sparse':
   from bayesian_sparse import validate_input
  elif method=='conditional_joint':
   from conditional_joint import validate_input
  elif method=='bayesian_causal_forest':
   from bayesian_causal_forest import validate_input
  elif method=='bayesian_phylogeny':
   from bayesian_evolution import validate_phylogeny as validate_input
  else:
   from bayesian_evolution import validate_selection as validate_input
  validate_input(data,cfg)
  return
 if method=='bayesian_mr_cause':
  from cause_mr import validate_mr
  validate_mr(data,cfg)
 if method=='bayesian_gformula':
  if 'sample_ids' not in data:return
  import causal_inference as causal
  ids=data.get('sample_ids');ys=data.get('outcome');xs=data.get('exposure');cs=data.get('covariates')
  if not isinstance(ids,list) or not 1<=len(ids)<=causal.MAX_SAMPLES:raise ValueError('Causal input exceeds the sample budget')
  n=len(ids)
  if any(not isinstance(s,str) or not s for s in ids) or len(set(ids))!=n:raise ValueError('Sample IDs must be nonempty and unique')
  if not isinstance(ys,list) or not isinstance(xs,list) or len(ys)!=n or len(xs)!=n:raise ValueError('Outcome and exposure must align with sample IDs')
  if any(v is not None and (isinstance(v,bool) or not isinstance(v,(int,float)) or v not in (0,1)) for v in xs):raise ValueError('Exposure must use original numeric 0/1 values')
  if cs is None:cs=[[] for _ in ids]
  if not isinstance(cs,list) or len(cs)!=n or any(not isinstance(row,list) for row in cs):raise ValueError('Covariates must align with sample IDs')
  q=len(cs[0]);p=2+q*(2 if cfg.get('interactions',False) else 1)
  if any(len(row)!=q for row in cs) or q>causal.MAX_COVARIATES or p>causal.MAX_DESIGN_COLUMNS or n*max(1,p)>causal.MAX_MATRIX_CELLS or n*p*p>causal.MAX_WORK:raise ValueError('Causal design exceeds its matrix or computation budget')
  from causal_inference import validate_causal
  validate_causal(data,cfg)
 if method=='functional_evidence':
  from functional_evidence import _metadata,_parameters,MAX_GENES,MAX_EDGES,MAX_GMT_BYTES
  _metadata(data);_parameters(cfg)
  for field in ('candidate_genes','background_genes'):
   values=data.get(field)
   if not isinstance(values,list) or len(values)>MAX_GENES:raise ValueError(field+' must contain at most 1,000,000 identifiers')
  representations=[key for key in ('gene_sets','gmt_text','annotation_rows') if key in data]
  if len(representations)!=1:raise ValueError('Supply exactly one annotation representation')
  if 'gmt_text' in data and (not isinstance(data['gmt_text'],str) or len(data['gmt_text'].encode('utf8'))>MAX_GMT_BYTES):raise ValueError('GMT exceeds its 64 MB input limit')
  for field in ('gene_sets','annotation_rows','id_mapping'):
   if field in data and (not isinstance(data[field],list) or len(data[field])>MAX_EDGES):raise ValueError(field+' must contain at most 2,000,000 records')
 if method=='categorical_association':
  from categorical_association import validate_contingency
  validate_contingency(data,cfg)
 matrix=data.get('genotype') if method=='pair_identifiability' else data.get('matrix');n=p=0
 if matrix is not None:
  if not isinstance(matrix,list) or not matrix or len(matrix)>20_000:raise ValueError('matrix must contain 1 to 20,000 rows')
  if not isinstance(matrix[0],list) or not matrix[0]:raise ValueError('matrix must contain nonempty array rows')
  n,p=len(matrix),len(matrix[0])
  if p>100_000 or n*p>MAX_MATRIX_CELLS:raise ValueError('Matrix exceeds 100,000 columns or 2,000,000 cells; select an explicit subset')
  if any(not isinstance(r,list) or len(r)!=p for r in matrix):raise ValueError('matrix must be rectangular')
 if method in ('phenotype_graph','environment_structure') and n*p*p>MAX_WORK:raise ValueError('Matrix geometry exceeds the documented 100 million row-column work budget; select fewer conditions')
 if method=='measurement_sensitivity':
  reps=_integer(cfg.get('replicates',200),'replicates',2,2000);scales=cfg.get('noise_scales',[0,.5,1,2])
  if not isinstance(scales,list) or not 1<=len(scales)<=20:raise ValueError('noise_scales must contain 1 to 20 levels')
  factor=min(n,p) if cfg.get('analysis','pca')=='pca' else 1
  if n*p*reps*len(scales)*factor>MAX_WORK:raise ValueError('Perturbation request exceeds the documented 100 million work budget; reduce selected data or repetitions')
 if method=='stress_response':
  reps=_integer(cfg.get('bootstrap_replicates',2000),'bootstrap_replicates',0,10000)
  if n*reps>MAX_WORK:raise ValueError('Bootstrap exceeds 100 million resampled observations')
 if method=='domestication_simulation':
  reps=_integer(cfg.get('replicates',50),'replicates',2,100000);gens=_integer(cfg.get('generations',20),'generations',1,10000)
  if reps*(gens+1)>5_000_000:raise ValueError('Simulation exceeds 5 million stored generation states')
 result=data.get('saved_result')
 if result is None:return
 if not isinstance(result,dict):raise ValueError('saved_result must be an object')
 for field in ('rows','pattern_rows','components'):
  records=result.get(field,[])
  if not isinstance(records,list) or len(records)>100_000:raise ValueError(field+' must contain at most 100,000 records')
  if any(not isinstance(r,dict) for r in records):raise ValueError(field+' must contain record objects')
 components=result.get('components',[]);patterns=result.get('pattern_rows',[])
 compact_list=cfg.get('list_risk_compact',False) if method=='list_risk' else False
 if method=='list_risk' and not isinstance(compact_list,bool):raise ValueError('list_risk_compact must be true or false')
 if method in ('posterior_value','list_risk','posterior_check'):
  distribution_limit=50000 if compact_list else 10000
  if len(components)>distribution_limit:raise ValueError('Select at most '+format(distribution_limit,',')+' posterior distributions')
  count=0
  for c in components:
   parts=c.get('weights',[])
   if not isinstance(parts,list) or not 1<=len(parts)<=1024:raise ValueError('Each saved posterior needs 1 to 1024 mixture components')
   count+=len(parts)
  if count>200000:raise ValueError('Total mixture components exceed 200,000')
 if method=='list_risk' and len(patterns)>(50000 if compact_list else 3000):
  raise ValueError('Compact list-risk summaries support at most 50,000 candidate-condition records, 50,000 distributions and 200,000 mixture components' if compact_list else 'List-risk prefix summaries support at most 3,000 candidate-condition records per request; use list_risk_compact for larger lists')
 if method=='posterior_check':
  draws=_integer(cfg.get('posterior_check_draws',4096),'posterior_check_draws',64,1_000_000)
  top=_integer(cfg.get('posterior_check_top_n',10),'posterior_check_top_n',0,10000)
  by={}
  for r in patterns:
   if r.get('status')=='OK':by.setdefault(r.get('trait'),[]).append(r)
  selected=set()
  for trait,rows in by.items():
   try:rows=sorted(rows,key=lambda r:(-float(r['benefit_mean']),str(r['pattern'])))
   except (KeyError,TypeError,ValueError) as exc:raise ValueError('Saved candidate means and identifiers are required') from exc
   selected.update((r.get('pattern'),trait) for r in (rows if top==0 else rows[:top]))
  selected_components=[c for c in components if (c.get('pattern'),c.get('trait')) in selected]
  if draws*len(selected_components)>5_000_000 or draws*sum(len(c['weights']) for c in selected_components)>MAX_WORK:raise ValueError('Posterior check exceeds 5 million draws or 100 million mixture-CDF operations; lower draw count or top_n')
 if method=='ranking_sensitivity':
  count=len(patterns);maximum=_integer(cfg.get('max_weight_sets',2000),'max_weight_sets',1,5000)
  _integer(cfg.get('grid_steps',4),'grid_steps',1,100);_integer(cfg.get('top_k',10),'top_k',1,10000)
  if count>5000 or count*maximum>5_000_000:raise ValueError('Ranking sensitivity exceeds 5,000 candidates or 5 million candidate-weight entries; choose an explicit subset')

def _saved_result(here,ident):
 root=(Path(here)/'runs').resolve();folder=root/ident
 if folder.is_symlink() or not folder.is_dir() or root not in folder.resolve().parents:raise ValueError('Unknown local saved run')
 path=folder/'results.json.gz';status=folder/'status.json'
 for item in (path,status):
  if item.is_symlink() or not item.is_file() or folder.resolve() not in item.resolve().parents:raise ValueError('Unknown local saved result')
 if path.stat().st_size>MAX_SAVED_BYTES or status.stat().st_size>1024**2:raise ValueError('Saved run exceeds the method-library input limit')
 if json.loads(status.read_text(encoding='utf8')).get('status')!='complete':raise ValueError('Choose a completed saved run')
 with gzip.open(path,'rb') as f:body=f.read(MAX_SAVED_BYTES+1)
 if len(body)>MAX_SAVED_BYTES:raise ValueError('Expanded saved result exceeds 64 MB; supply an explicit subset')
 from numeric_json import loads as load_scientific_json
 result=load_scientific_json(body)
 if not isinstance(result,dict) or result.get('run_id')!=ident:raise ValueError('Saved result ID does not match the requested run')
 return result,{'source_kind':'completed_local_run','source_run_id':ident,'saved_result_sha256':hashlib.sha256(body).hexdigest(),'saved_compressed_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}

def execute_method(dest,request,here):
 from historical_methods import run_method,digest,example
 validate_request(request)
 if 'dataset_id' in request or 'matrix_run_id' in request:raise ValueError('Resolve the selected original matrices before executing this method')
 dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
 data=copy.deepcopy(request.get('payload',{}));cfg=copy.deepcopy(request.get('config',{}));method=request['method_id']
 def write(name,value):(dest/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
 write('request.json',request);write('config.json',cfg)
 source={'source_kind':'supplied_json','source_run_id':None}
 if isinstance(request,_PreparedAlignedRequest):
  if digest(request)!=request._resolved_request_sha256:raise ValueError('Resolved aligned request changed after source selection; select the input again')
  source=copy.deepcopy(request._resolved_source)
 if request.get('run_id'):data['saved_result'],source=_saved_result(here,request['run_id'])
 _json(data,MAX_SAVED_BYTES,'Resolved method input');_limits(method,data,cfg)
 ex=example(method);matches=bool(ex.get('synthetic') and digest(ex.get('payload'))==digest(data))
 saved=data.get('saved_result',{})
 inherited=source.get('synthetic') is True or (isinstance(saved,dict) and (saved.get('synthetic') is True or saved.get('source_provenance',{}).get('synthetic') is True))
 synthetic=request.get('synthetic') is True or matches or inherited
 source.update(synthetic=synthetic,synthetic_declared=request.get('synthetic',False),synthetic_inherited=inherited,origin_classification='synthetic' if synthetic else 'undeclared',matches_registered_example=matches,method_id=method,input_sha256=digest(data),config_sha256=digest(cfg),input_limits={'request_bytes':MAX_REQUEST_BYTES,'resolved_input_bytes':MAX_SAVED_BYTES,'matrix_cells':MAX_MATRIX_CELLS,'max_work_units':MAX_WORK,'meaning':'Computational budgets, not statistical or biological thresholds'})
 write('input.json',data);write('source_provenance.json',source)
 result=run_method(method,data,cfg,outdir=dest)
 write('inference_contract.json',result['inference_contract'])
 from evidence_dimensions import summarize_evidence
 result['evidence_dimensions']=summarize_evidence(method,result)
 write('evidence_dimensions.json',result['evidence_dimensions'])
 result['source_provenance']=source
 result.setdefault('provenance',{})['service_source']=source
 complete_states={'complete'}
 if method=='categorical_association':complete_states.update({'degenerate_margin','no_discordant_pairs'})
 result['execution_status']='complete' if result.get('status') in complete_states else 'partial'
 result['files']=sorted(f.name for f in dest.iterdir() if f.is_file() and f.suffix in ('.json','.tsv'))
 write('result.json',result)
 return result
