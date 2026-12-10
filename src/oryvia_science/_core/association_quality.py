"""Cohort-level genotype filtering and leave-one-chromosome-out kinship."""
from pathlib import Path
import csv,json,math,hashlib
import numpy as np

REFERENCES=[
 {'title':'PLINK 2: missingness and allele-frequency/count filters','url':'https://www.cog-genomics.org/plink/2.0/filter'},
 {'title':'VanRaden (2008). Efficient methods to compute genomic predictions','url':'https://doi.org/10.3168/jds.2007-0980'},
 {'title':'FaST-LMM: leave-one-chromosome-out association analysis','url':'https://fastlmm.github.io/FaST-LMM/'}]

def plain(x):
 if isinstance(x,np.ndarray):return plain(x.tolist())
 if isinstance(x,np.generic):return plain(x.item())
 if isinstance(x,dict):return {k:plain(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [plain(v) for v in x]
 if isinstance(x,float) and not math.isfinite(x):return None
 return x

def write(path,rows,fields):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields,delimiter='\t',lineterminator='\n',extrasaction='ignore');w.writeheader();w.writerows(plain(rows))

def quality_config(config=None):
 if config is not None and not isinstance(config,dict):raise ValueError('association_qc must be an object')
 cfg=dict(config or {});allowed={'enabled','sample_missing_max','variant_missing_max','maf_min','mac_min'}
 if set(cfg)-allowed:raise ValueError('Unknown association_qc field: '+', '.join(sorted(set(cfg)-allowed)))
 if not isinstance(cfg.get('enabled',False),bool):raise ValueError('association_qc.enabled must be true or false')
 cfg['enabled']=cfg.get('enabled',False)
 for key,maximum in [('sample_missing_max',1),('variant_missing_max',1),('maf_min',.5),('mac_min',None)]:
  value=cfg.get(key)
  if value is not None:
   if isinstance(value,bool):raise ValueError(key+' must be numeric')
   try:value=float(value)
   except (TypeError,ValueError):raise ValueError(key+' must be numeric')
   if not math.isfinite(value) or value<0 or maximum is not None and value>maximum:raise ValueError('Invalid '+key)
  cfg[key]=value
 if cfg['enabled'] and all(cfg[k] is None for k in allowed-{'enabled'}):raise ValueError('Enable at least one explicit association quality threshold')
 return cfg

def _aligned_dosage(X,sample_ids,variants):
 X=np.asarray(X,dtype=float)
 if X.ndim!=2 or X.shape!=(len(sample_ids),len(variants)) or not all(X.shape):raise ValueError('QC/LOCO matrix dimensions do not match nonempty labels')
 if any(not isinstance(s,str) or not s.strip() for s in sample_ids) or len(set(sample_ids))!=len(sample_ids):raise ValueError('QC/LOCO sample IDs must be unique nonempty text')
 marker_ids=[v.get('marker_id') if isinstance(v,dict) else None for v in variants]
 if any(not isinstance(m,str) or not m.strip() for m in marker_ids) or len(set(marker_ids))!=len(marker_ids):raise ValueError('QC/LOCO marker IDs must be unique nonempty text')
 if np.isinf(X).any() or np.any((X[np.isfinite(X)]<0)|(X[np.isfinite(X)]>2)):raise ValueError('QC/LOCO requires diploid dosage in [0,2]; only NaN is missing')
 return X

def filter_cohort(X,sample_ids,variants,config=None,outdir=None):
 X=_aligned_dosage(X,sample_ids,variants);cfg=quality_config(config)
 initial_miss=np.mean(~np.isfinite(X),axis=0);prekeep=np.ones(X.shape[1],bool)
 if cfg['enabled'] and cfg['variant_missing_max'] is not None:prekeep=initial_miss<=cfg['variant_missing_max']
 if not prekeep.any():raise ValueError('No variants remain after initial missingness filtering')
 sample_miss=np.mean(~np.isfinite(X[:,prekeep]),axis=1);skeep=np.ones(X.shape[0],bool)
 if cfg['enabled'] and cfg['sample_missing_max'] is not None:skeep=sample_miss<=cfg['sample_missing_max']
 if not skeep.any():raise ValueError('No samples remain after sample missingness filtering')
 A=X[skeep];n=np.isfinite(A).sum(0);allele=np.nansum(A,axis=0);p=np.divide(allele,2*n,out=np.full(A.shape[1],np.nan),where=n>0)
 maf=np.minimum(p,1-p);mac=np.minimum(allele,2*n-allele);miss=1-n/len(A);mkeep=np.ones(A.shape[1],bool)
 rows=[]
 for j,v in enumerate(variants):
  reasons=[]
  if cfg['enabled']:
   if not prekeep[j]:reasons.append('initial_variant_missing_max')
   if n[j]==0:reasons.append('no_observed_genotype')
   for key,value,fail in [('variant_missing_max',miss[j],lambda a,b:a>b),('maf_min',maf[j],lambda a,b:a<b),('mac_min',mac[j],lambda a,b:a<b)]:
    if cfg[key] is not None and fail(value,cfg[key]):reasons.append(key)
  mkeep[j]=not reasons
  rows.append({'marker_id':v['marker_id'],'chromosome':str(v.get('chromosome','')),'initial_missing_fraction':float(initial_miss[j]),'observed_n':int(n[j]),'missing_fraction':float(miss[j]),'counted_allele_frequency':float(p[j]),'maf':float(maf[j]),'minor_allele_dosage_count':float(mac[j]),'retained':bool(mkeep[j]),'reason':';'.join(reasons)})
 if not mkeep.any():raise ValueError('No variants remain after association quality filtering')
 srows=[{'sample_id':s,'missing_fraction':float(sample_miss[i]),'retained':bool(skeep[i]),'reason':'' if skeep[i] else 'sample_missing_max'} for i,s in enumerate(sample_ids)]
 receipt={'schema':'oryvia.association_qc.v1','config':cfg,'input_sample_n':len(sample_ids),'retained_sample_n':int(skeep.sum()),'input_variant_n':len(variants),'retained_variant_n':int(mkeep.sum()),'sample_rows':srows,'variant_preview':rows[:200],
  'order':'ID/covariate alignment; initial marker missingness; sample missingness on retained markers; final marker missingness/MAF/MAC on retained samples; structure; trait-specific analysis. Excluded markers do not re-enter. No iterative threshold optimisation.',
  'scope':'Association and structure variant universe. Per-trait complete observations can have different allele frequencies; exact n and frequency remain in association results.',
  'count_definition':'MAC = min(sum dosage, 2*n_observed - sum dosage); expected allele copies for continuous dosages.',
  'formulas':['missing_i = 1 - observed_i / M','p_j = sum_i g_ij / (2 n_j)','MAF_j = min(p_j,1-p_j)','MAC_j = 2 n_j MAF_j'],
  'parameter_provenance':'Thresholds are optional explicit study choices; disabled by default. No phenotype values, P values or discovery counts select the cutoffs.',
  'references':REFERENCES[:1],'files':['sample_qc.tsv','variant_qc.tsv','quality_receipt.json']}
 if outdir:
  out=Path(outdir);out.mkdir(parents=True,exist_ok=True);write(out/'sample_qc.tsv',srows,list(srows[0]));write(out/'variant_qc.tsv',rows,list(rows[0]));(out/'quality_receipt.json').write_text(json.dumps(plain(receipt),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
 return skeep,mkeep,plain(receipt)

def chromosome_key(value):
 # Use source labels verbatim: alias resolution belongs to the reference audit.
 return str(value).strip()

def loco_kinships(X,sample_ids,variants,panel_ids,outdir=None):
 X=_aligned_dosage(X,sample_ids,variants)
 chromosomes=[chromosome_key(v.get('chromosome','')) for v in variants]
 if any(not c or c in ('.','NA','None','0') for c in chromosomes):raise ValueError('LOCO requires a declared chromosome for each tested variant')
 # Reject potentially synonymous labels rather than exclude only half a chromosome.
 aliases={}
 for c in dict.fromkeys(chromosomes):
  alias=c.lower().removeprefix('chr');alias=str(int(alias)) if alias.isdigit() else alias
  if alias in aliases and aliases[alias]!=c:raise ValueError('Resolve chromosome aliases before LOCO: '+aliases[alias]+' / '+c)
  aliases[alias]=c
 if isinstance(panel_ids,(str,bytes)) or panel_ids is None:raise ValueError('LOCO panel IDs must be an explicit sequence')
 panel_ids=list(panel_ids)
 if any(not isinstance(m,str) or not m.strip() for m in panel_ids) or len(set(panel_ids))!=len(panel_ids):raise ValueError('LOCO panel IDs must be unique nonempty text')
 panel=set(panel_ids)
 if panel-{v['marker_id'] for v in variants}:raise ValueError('LOCO panel contains unknown marker IDs')
 indices=np.array([j for j,v in enumerate(variants) if v['marker_id'] in panel],int)
 if not len(indices):raise ValueError('LOCO structure panel is empty')
 from engine import dense_cohort_budget
 dense_cohort_budget(len(sample_ids),len(set(chromosomes)))
 matrices={};records=[]
 for chrom in dict.fromkeys(chromosomes):
  chosen=np.array([j for j in indices if chromosomes[j]!=chrom],int)
  if not len(chosen):raise ValueError('LOCO has no structure markers outside chromosome '+chrom)
  A=X[:,chosen];count=np.isfinite(A).sum(0);mean=np.divide(np.nansum(A,axis=0),count,out=np.zeros(len(chosen)),where=count>0);p=mean/2;den=float(np.sum(2*p*(1-p)))
  if den<=0:raise ValueError('LOCO outside-chromosome panel is monomorphic: '+chrom)
  Z=np.where(np.isfinite(A),A,mean)-mean;K=Z@Z.T/den
  scale=float(np.diag(K).mean())
  if scale<=0:raise ValueError('LOCO kinship has zero mean diagonal: '+chrom)
  K/=scale;matrices[chrom]=K
  ids=[variants[j]['marker_id'] for j in chosen]
  records.append({'excluded_chromosome':chrom,'marker_n':len(ids),'denominator':den,'mean_diagonal_before_normalization':scale,'panel_sha256':hashlib.sha256(json.dumps(ids).encode()).hexdigest(),'marker_ids':ids})
 receipt={'enabled':True,'schema':'oryvia.loco.v1','sample_ids':sample_ids,'chromosomes':records,
  'formula':'K[-c] = Z[-c] Z[-c]^T / sum_{j outside c} 2 p_j (1-p_j); divide K[-c] by its mean diagonal.',
  'scope':'Native MLM with automatic kinship. Each chromosome uses outside-chromosome structure markers and a separately fitted null REML covariance; global fixed-effect PCs are retained. No claim of automatic optimal PC choice.',
  'missingness':'Mean dosage imputation in the structure panel only. Association complete-case policy is unchanged.','references':REFERENCES[1:],'files':['loco_receipt.json']}
 if outdir:
  from gwas_models import write_table
  out=Path(outdir);out.mkdir(parents=True,exist_ok=True)
  for index,record in enumerate(records,1):
   name=f'loco_kinship_{index:03d}.tsv';K=matrices[record['excluded_chromosome']]
   write_table(out/name,['sample_id',*sample_ids],[[s,*K[i].tolist()] for i,s in enumerate(sample_ids)])
   record['matrix_file']=name;record['matrix_sha256']=hashlib.sha256((out/name).read_bytes()).hexdigest();receipt['files'].append(name)
  (out/'loco_receipt.json').write_text(json.dumps(plain(receipt),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
 return matrices,plain(receipt)
