"""Source-preserving orchestration of explicit research questions and batch scans."""
from pathlib import Path
import copy,csv,hashlib,io,json,shutil
import numpy as np

MODULES=('stress_response','perturbation','population','domestication','batch_gwas')
FUTURE=[
 {'id':'binary_mixed','title':'Generalized mixed models: SAIGE','status':'external_method','input':'Binary or quantitative outcome with appropriate coding, covariates and relatedness','purpose':'Use a matching outcome likelihood, including imbalanced binary traits; import native results into the GWAS adapter.','formula':'logit Pr(y_i=1) = C_i alpha + g_ij beta_j + u_i','parameters':'Trait type, event counts and covariance are explicit. Current native GLM/MLM scans remain quantitative; this external model is not auto-substituted.','url':'https://saigegit.github.io/SAIGE-doc/'},
 {'id':'replicated_environment','title':'sommer multi-environment mixed models','status':'external_method','input':'Replicate-level phenotype, genotype, environment, block and covariance records','purpose':'Estimate design-adjusted genotype and genotype-by-environment components before response analysis.','formula':'y = X b + Z_g u_g + Z_ge u_ge + Z_b u_b + epsilon','parameters':'Design and covariance structures must be estimable from the actual replication. Model comparison does not choose the configuration with most GWAS hits.','url':'https://github.com/covaruber/sommer'},
 {'id':'fine_mapping','title':'SuSiE RSS summary-statistic fine-mapping','status':'external_method','input':'Allele-aligned regional summary effects/SE, sample size and matched signed LD','purpose':'Fit SuSiE RSS from regional summary statistics and LD. Individual-design SuSiE and conditional/joint GLS are already available in the ORYVIA method library.','formula':'beta = sum_l b_l; PIP_j = 1 - product_l (1 - alpha_lj)','parameters':'L and credible-set coverage are declared; inspect allele direction, LD compatibility, purity and convergence. This external route is not executed by the individual-design adapter.','url':'https://stephenslab.github.io/susieR/articles/finemapping_summary_statistics.html'},
 {'id':'sequence_tree','title':'IQ-TREE sequence phylogeny','status':'external_method','input':'Homologous aligned nucleotide or protein sequences','purpose':'Estimate a substitution-model tree with branch support.','formula':'L(T,theta) = product_sites P(alignment_site | T,theta)','parameters':'Model selection and branch support belong to the sequence analysis; a dosage-distance NJ tree is not this estimator.','url':'https://www.iqtree.org/doc/Tutorial'},
 {'id':'crop_water','title':'AquaCrop water-response simulation','status':'external_method','input':'Weather, soil, crop and management records with observed calibration/validation data','purpose':'Simulate water-limited crop growth and yield.','formula':'B = WP* sum(Tr / ETo); Y = HI B (conceptual summary)','parameters':'Use crop/soil parameterisation and independent validation; no prediction from a genotype matrix alone.','url':'https://www.fao.org/aquacrop/overview/about-aquacrop/'},
 {'id':'forward_evolution','title':'SLiM evolutionary scenarios','status':'external_method','input':'Explicit demography, recombination, mating and selection scenarios','purpose':'Extend the native single-locus scenario to linked loci and population histories.','formula':'Forward individual-based simulation under declared demographic and genetic transitions','parameters':'Population history, selfing and linkage must be supplied or inferred separately.','url':'https://messerlab.org/slim/'},
 {'id':'coalescent','title':'msprime ancestral simulation','status':'external_method','input':'Demography, mutation and recombination models','purpose':'Generate genealogies and neutral data for calibration studies.','formula':'Ancestral process conditional on demography and recombination','parameters':'Simulation calibration uses matched sampling and ascertainment.','url':'https://tskit.dev/msprime/docs/stable/intro.html'}]

def catalog():
 from stress_response import REFERENCES as S
 from population_evolution import REFERENCES as P
 from association_quality import REFERENCES as Q
 return {'schema':'oryvia.research_extensions_catalog.v1','modules':[{'id':k,'title':k,'input':'explicit scenario' if k=='domestication' else 'registered input or labelled synthetic example'} for k in MODULES],
   'templates':[{'name':n,'url':'/api/research-extensions-template/'+n} for n in ('stress_matrix.tsv','population_dosage.tsv','population_groups.tsv','stress_config.json','perturbation_config.json','domestication_config.json','batch_example.json')],
   'references':S+P+Q,'extensions':FUTURE,'batch_limit':30}

def example(module):
 if module not in MODULES:raise ValueError('Unknown research module')
 rng=np.random.default_rng(20261015);n=32
 ids=[f'S{i+1:03d}' for i in range(n)]
 if module in ('stress_response','perturbation'):
  baseline=rng.uniform(6,10,n);slope=rng.uniform(-2,-.2,n)
  matrix=np.column_stack([baseline+slope*x+rng.normal(0,.12,n) for x in (0,.5,1)]).tolist()
  cfg={'control_trait':'control','stress_trait':'stress','unit':'g per plant','phenotype':'dry biomass','comparable_confirmed':True,'direction':'higher','ratio_scale_confirmed':True,'yield_indices':True,'yield_like_confirmed':True,'bootstrap_replicates':500,'confidence_level':.95,'seed':20261015,'env_intensity':{'control':0,'moderate':.5,'stress':1},'env_intensity_unit':'synthetic stress index'}
  if module=='perturbation':cfg={'analysis':'pca','measurement_sd':.15,'noise_scales':[0,.5,1,2],'replicates':100,'seed':20261015,'pca_components':1,'standardize':True,'row_bootstrap':True}
  return {'module':module,'source':{'kind':'direct','matrix':matrix,'sample_ids':ids,'trait_names':['control','moderate','stress'],'synthetic':True},'config':cfg}
 if module=='population':
  matrix=np.concatenate([rng.binomial(2,.25,(n//2,48)),rng.binomial(2,.65,(n//2,48))]).tolist()
  return {'module':module,'source':{'kind':'direct','matrix':matrix,'sample_ids':ids,'marker_ids':[f'v{j+1:03d}' for j in range(48)],'groups':['A']*(n//2)+['B']*(n//2),'synthetic':True},'config':{'distance':'dosage','min_pair_n':10,'min_group_n':2,'nj':True,'diploid_dosage_confirmed':True}}
 if module=='domestication':return {'module':module,'source':{'kind':'example'},'config':{'p0':.2,'N':100,'generations':80,'replicates':500,'s':.05,'h':.5,'seed':20261015,'bottleneck':{'start':20,'end':35,'N':30}}}
 # A real miniature GLM/MLM scan, not a prerecorded result.
 X=rng.binomial(2,.35,(48,30));sid=[f'S{i+1:03d}' for i in range(48)]
 y=10+X[:,0]*1.2+rng.normal(0,.7,48);z=20-X[:,5]*1.5+rng.normal(0,1,48)
 lines=['##fileformat=VCFv4.3','##reference=ORYVIA_SYNTHETIC_1','##contig=<ID=1,length=1000000>','##contig=<ID=2,length=1000000>','##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">','#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t'+'\t'.join(sid)]
 for j in range(30):lines.append('\t'.join([str(j//15+1),str((j%15+1)*1000),f'v{j+1:03d}','A','G','.','PASS','.','GT',*(['0/0','0/1','1/1'][v] for v in X[:,j])]))
 phen='sample_id\theight\tmass\n'+'\n'.join(f'{s}\t{a}\t{b}' for s,a,b in zip(sid,y,z))+'\n'
 files=[{'name':'synthetic.vcf','kind':'vcf','role':'genotype','text':'\n'.join(lines)+'\n'},{'name':'synthetic_traits.tsv','role':'phenotype','kind':'phenotype','text':phen}]
 return {'module':module,'source':{'kind':'workflow','files':files,'synthetic':True},'config':{'models':['GLM','MLM'],'traits':['height','mass'],'base_config':{'modules':['posterior'],'structure':{'pca_mode':'none'},'trait_settings':{'height':{'effect_unit':'cm','effect_direction':'higher'},'mass':{'effect_unit':'g','effect_direction':'higher'}}}}}

def template(name):
 if name.endswith('_config.json'):
  mod={'stress_config.json':'stress_response','perturbation_config.json':'perturbation','domestication_config.json':'domestication'}.get(name)
  if not mod:raise ValueError('Unknown template')
  return json.dumps(example(mod)['config'],ensure_ascii=False,indent=2).encode(),'application/json'
 if name=='batch_example.json':return json.dumps(example('batch_gwas'),ensure_ascii=False,indent=2).encode(),'application/json'
 if name not in ('stress_matrix.tsv','population_dosage.tsv','population_groups.tsv'):raise ValueError('Unknown template')
 src=example('stress_response' if name=='stress_matrix.tsv' else 'population')['source'];s=io.StringIO();w=csv.writer(s,delimiter='\t',lineterminator='\n')
 if name=='population_groups.tsv':w.writerow(['sample_id','group']);w.writerows(zip(src['sample_ids'],src['groups']))
 else:w.writerow(['sample_id',*src.get('trait_names',src.get('marker_ids',[]))]);w.writerows([[sid,*row] for sid,row in zip(src['sample_ids'],src['matrix'])])
 return s.getvalue().encode(),'text/tab-separated-values; charset=utf-8'

def uploaded_table(upload_id,dest,role='phenotype'):
 import workstation_extensions as W
 from generic_workflow import _read
 origin=W.folder('uploads',upload_id);meta=W.read(origin/'meta.json')
 item=W.sources([{'upload_id':upload_id,'name':meta['name'],'role':role}],dest)[0]
 header,rows,info=_read(item['path'])
 return header,rows,{'kind':'upload','upload_id':upload_id,'file':item,'table':info}

def matrix_source(source,dest,population=False):
 import workstation_extensions as W
 from generic_workflow import _number
 kind=source.get('kind')
 if kind=='direct':
  W.json_save(dest/'direct_input.json',source)
  return source['matrix'],source['sample_ids'],source.get('marker_ids' if population else 'trait_names',[]),source.get('groups'),{'kind':'direct','sha256':W.digest(dest/'direct_input.json'),'synthetic':source.get('synthetic') is True}
 if kind=='upload':
  h,rows,receipt=uploaded_table(source['upload_id'],dest/'inputs','genotype' if population else 'phenotype')
  return [[_number(v) for v in row[1:]] for row in rows],[str(row[0]) for row in rows],h[1:],None,receipt
 if kind=='genotype' and population:
  from genomic_annotation import classify_source,parse_vcf,parse_dosage
  from generic_workflow import convert_plink
  src=W.sources(source.get('files',[]),dest/'inputs');inventory=[{**s,**classify_source(s['path']),**({'kind':s['kind']} if s.get('kind') not in (None,'auto') else {})} for s in src]
  vcfs=[s for s in inventory if s['kind']=='vcf'];maps=[s for s in inventory if s['kind']=='variant_map'];matrices=[s for s in inventory if s.get('role')=='genotype' and s['kind']=='dosage_matrix'];binary=[s for s in inventory if s['kind'] in ('plink_component','bim','pvar')]
  if len(vcfs)==1:geno=parse_vcf(vcfs[0]['path'],max_variants=100000,dosage_field=source.get('dosage_field','GT'),filter_policy=source.get('vcf_filter_policy','retain_all'))
  elif binary and not vcfs:geno=parse_vcf(convert_plink(binary,dest/'plink',source.get('autosome_count')),max_variants=100000,dosage_field='DS')
  elif len(matrices)==1 and len(maps)==1:geno=parse_dosage(matrices[0]['path'],maps[0]['path'])
  else:raise ValueError('Choose one VCF, one complete PLINK dataset, or one dosage matrix with its variant map')
  return np.asarray(geno['dosages'],float).T,geno['sample_ids'],[v['marker_id'] for v in geno['variants']],None,{'kind':'genotype','files':src,'diagnostics':geno.get('diagnostics'),'allele_semantics':geno.get('estimator_scope')}
 raise ValueError('Choose a supported matrix source')

def _batch_hash(value):
 return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def _batch_file_record(source):
 return {k:copy.deepcopy(source[k]) for k in ('name','role','kind','size','sha256','upload_id','normalization','original_table_sha256','population_source') if k in source}


def _batch_configuration(base,model,trait,has_kinship):
 """Derive model-specific settings without changing the scientific contrast."""
 cfg=copy.deepcopy(base);cfg.update(association_model=model,traits=[trait])
 st=copy.deepcopy(cfg.get('structure',{}));changes=[]
 def change(field,before,after,reason):
  if before!=after:changes.append({'field':field,'requested':before,'effective':after,'reason':reason})
 requested=st.get('kinship_mode')
 if model=='MLM':
  # A base GLM configuration can say none. The batch MLM must have a K;
  # use an uploaded matrix when present, as the single-model resolver does.
  effective=('uploaded' if has_kinship else 'auto') if requested in (None,'none') else requested
  change('structure.kinship_mode',requested,effective,'MLM requires uploaded or genotype-derived kinship')
  st['kinship_mode']=effective
 else:
  change('structure.kinship_mode',requested,'none',model+' has no external random-effect kinship term')
  st['kinship_mode']='none'
  if 'variance_fit' in cfg:
   change('variance_fit',cfg.pop('variance_fit'),None,'Null variance fitting applies to MLM only')
  change('loco',cfg.get('loco'),{'enabled':False},'LOCO applies to automatic-kinship MLM only')
  cfg['loco']={'enabled':False}
 if model!='FarmCPU' and 'farmcpu' in cfg:
  change('farmcpu',cfg.pop('farmcpu'),None,'Pseudo-QTN settings apply to FarmCPU only')
 cfg['structure']=st
 return cfg,changes


def _batch_preflight(cfg,has_kinship):
 """Use the existing engine's configuration policies before copying inputs."""
 from association_encoding import encoding_settings,resolve_parameter_strategy
 from gwas_models import resolve_model,variance_settings
 effective,strategy=resolve_parameter_strategy(cfg)
 encoding=encoding_settings(effective.get('association_encoding'))
 model,structure=resolve_model(effective,has_kinship)
 unit=effective.get('hypothesis_unit','variant')
 if unit not in ('variant','pattern'):raise ValueError('hypothesis_unit must be variant or pattern')
 loco=effective.get('loco',{})
 if not isinstance(loco,dict) or set(loco)-{'enabled'} or not isinstance(loco.get('enabled',False),bool):raise ValueError('loco accepts only enabled: true or false')
 if unit=='pattern' and (model=='FarmCPU' or loco.get('enabled',False)):
  raise ValueError('Pattern testing supports GLM or global-kinship MLM; FarmCPU and LOCO require variant testing. The requested hypothesis unit was not changed.')
 if model=='FarmCPU' and encoding['mode']!='additive':
  raise ValueError('FarmCPU requires additive dosage encoding; dominant and recessive contrasts remain available in GLM/MLM. The requested contrast was not changed.')
 if loco.get('enabled',False) and (model!='MLM' or structure['kinship_mode']!='auto'):
  raise ValueError('LOCO requires MLM with automatic kinship; uploaded kinship cannot provide chromosome-specific exclusions')
 if model=='MLM':variance_settings(effective.get('variance_fit'))
 return strategy


def _batch_result_scope(result,trait):
 rows=result['normalized']['rows'];alignment=result.get('alignment',{});encoding=result.get('association_encoding',{})
 cohort=alignment.get('sample_ids',[]);observed=alignment.get('trait_nonmissing_samples',{}).get(trait,[])
 entities=sorted({str(row['marker_id']) for row in rows})
 return {'aligned_sample_n':len(cohort),'aligned_sample_ids_sha256':_batch_hash(cohort),
         'phenotype_observed_n':len(observed),'phenotype_observed_ids_sha256':_batch_hash(observed),
         'tested_entity_n':len(entities),'tested_entity_ids_sha256':_batch_hash(entities),
         'association_matrix_sha256':encoding.get('association_matrix_sha256'),
         'raw_matrix_sha256':encoding.get('raw_matrix_sha256'),
         'association_encoding':encoding.get('mode'),'hypothesis_unit':result.get('config',{}).get('hypothesis_unit','variant'),
         'effect_units':sorted({str(row.get('effect_unit','')) for row in rows}),
         'effect_directions':sorted({str(row.get('effect_direction','unknown')) for row in rows}),
         'reference_identity':{key:copy.deepcopy(result.get('config',{}).get(key)) for key in ('assembly_id','reference_context','reference_declarations','reference_aliases')},
         'association_n_range':[min(row['n'] for row in rows),max(row['n'] for row in rows)] if rows else [],
         'missingness':result.get('model_details',{}).get('missingness'),
         'effect_scope':result.get('model_details',{}).get('effect_scope','Covariate-adjusted marginal marker effect'),
         'p_value_reference':result.get('model_details',{}).get('p_value')}


def _batch_export(dest,jobs,fields):
 """Export one saved child at a time, rather than retain every batch row in RAM."""
 import workstation_extensions as W
 from gwas_adapter import table_tsv
 with (dest/'batch_associations.tsv').open('w',encoding='utf-8-sig',newline='') as stream:
  writer=csv.writer(stream,delimiter='\t',lineterminator='\n');writer.writerow(fields)
  for job in jobs:
   if job['status']!='complete':continue
   saved=W.read(W.folder('workflow',job['workflow_id'])/'result.json')
   for source in saved['normalized']['rows']:
    row={**source,'batch_model':job['model'],'workflow_id':job['workflow_id']};values=[]
    for field in fields:
     value=row.get(field)
     if value is None:value=''
     if isinstance(value,(dict,list)):value=json.dumps(value,ensure_ascii=False,separators=(',',':'))
     if isinstance(value,str) and value.startswith(('=','+','-','@','\t','\r')):value="'"+value
     values.append(value)
    writer.writerow(values)
 (dest/'batch_jobs.tsv').write_text(table_tsv(jobs),encoding='utf8')


def run_batch(dest,payload):
 import workstation_extensions as W
 dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
 cfg=payload.get('config',{});source=payload.get('source',{})
 if not isinstance(cfg,dict) or not isinstance(source,dict):raise ValueError('Batch config and source must be objects')
 models=cfg.get('models',[]);traits=cfg.get('traits',[])
 if not isinstance(models,list) or not models or any(not isinstance(m,str) for m in models) or len(set(models))!=len(models) or set(models)-{'GLM','MLM','FarmCPU'}:raise ValueError('Choose distinct GLM/MLM/FarmCPU models')
 if not isinstance(traits,list) or not traits or any(not isinstance(t,str) or not t.strip() for t in traits) or len(set(traits))!=len(traits) or len(traits)*len(models)>30:raise ValueError('Choose distinct traits, at most 30 model-trait jobs')
 if source.get('kind')!='workflow':raise ValueError('Batch uses the genotype association input files')
 base=copy.deepcopy(cfg.get('base_config',{}));files=source.get('files',[])
 if not isinstance(base,dict) or not isinstance(files,list) or not files:raise ValueError('Batch needs workflow files and settings')
 if any(not isinstance(f,dict) for f in files):raise ValueError('Each workflow file must be an object')
 if not isinstance(base.get('structure',{}),dict):raise ValueError('structure must be an object')
 if base.get('study_design'):raise ValueError('Export derived response traits first, then select them explicitly for batch scans')
 label=W.project_name(payload.get('name'))
 # Capture shared bytes once; never re-read a mutable upload for later models.
 captured=W.sources(files,dest/'inputs')
 for original,record in zip(files,captured):
  if original.get('upload_id'):
   meta=W.read(W.folder('uploads',original['upload_id'])/'meta.json')
   if meta.get('sha256')!=record['sha256'] or meta.get('size')!=record['size']:
    raise ValueError('Registered upload bytes changed: '+record['name'])
   record['upload_id']=original['upload_id']
   if meta.get('population_source'):record['population_source']=copy.deepcopy(meta['population_source'])
  if record.get('original_table'):record['original_table_sha256']=W.digest(Path(record['original_table']))
 kinships=[s for s in captured if s.get('role')=='kinship']
 if len(kinships)>1:raise ValueError('Choose one shared kinship matrix')
 phenotypes=[s for s in captured if s.get('role')=='phenotype']
 if len(phenotypes)!=1:raise ValueError('Choose one shared phenotype table')
 from generic_workflow import _indexed
 available,_,_=_indexed(phenotypes[0]['path'])
 if not set(traits)<=set(available):raise ValueError('Batch traits are absent from the phenotype table: '+', '.join(t for t in traits if t not in available))
 if not isinstance(base.get('trait_settings',{}),dict):raise ValueError('trait_settings must be an object')
 shared=[_batch_file_record(s) for s in captured]
 contract={'schema':'oryvia.batch_comparison_contract.v1','shared_inputs':shared,
           'shared_input_sha256':_batch_hash(sorted(shared,key=lambda r:r['name'])),
           'requested_base_config':copy.deepcopy(base),'requested_base_config_sha256':_batch_hash(base),
           'models':models,'traits':traits,'trait_settings':copy.deepcopy(base.get('trait_settings',{})),
           'execution':'sequential original model-trait workflows; no marker or sample subsampling by the batch orchestrator',
           'filtering':'User-declared QC and original engine format/estimability exclusions remain recorded in each child result',
           'comparison':'Parallel sensitivity analyses on shared source data; effects may differ because of covariance, pseudo-QTN conditioning and missingness handling',
           'evidence_combination':'none; correlated model P values are not independent evidence, votes, or inputs to Fisher/Stouffer combination',
           'multiple_testing':'BH separately within each trait/model/declared contrast; no across-model FDR guarantee and no choice by minimum P or hit count'}
 W.json_save(dest/'batch_contract.json',contract)
 jobs=[];fields=['batch_model','workflow_id']
 for trait in traits:
  for model in models:
   run_cfg,changes=_batch_configuration(base,model,trait,bool(kinships))
   used=[s for s in captured if model=='MLM' or s.get('role')!='kinship']
   excluded=[{**_batch_file_record(s),'reason':model+' does not accept an external random-effect kinship term'} for s in captured if model!='MLM' and s.get('role')=='kinship']
   input_policy={'shared_input_sha256':contract['shared_input_sha256'],'used':[_batch_file_record(s) for s in used],'excluded':excluded}
   key=W.ident();child=W.folder('workflow',key);child.mkdir(parents=True)
   entry={'model':model,'trait':trait,'workflow_id':key,'config':run_cfg,'policy':[r['reason'] for r in changes],
          'model_config_changes':changes,'input_policy':input_policy,'parameter_mode':base.get('parameter_mode','legacy_explicit')}
   common={'id':key,'batch_id':dest.name,**({'project_name':label,'name':label} if label else {})}
   W.json_save(child/'status.json',{**common,'status':'running'});W.json_save(child/'config.json',run_cfg)
   W.json_save(child/'batch_input_policy.json',input_policy)
   stage='configuration'
   try:
    entry['preflight_parameter_strategy']=_batch_preflight(run_cfg,bool(kinships) if model=='MLM' else False)
    stage='input_integrity';target=child/'inputs';target.mkdir();local=[]
    for s in used:
     source_path=Path(s['path'])
     if W.digest(source_path)!=s['sha256']:raise ValueError('Frozen batch input changed: '+s['name'])
     destination=target/s['name'];shutil.copyfile(source_path,destination)
     if W.digest(destination)!=s['sha256']:raise ValueError('Child input copy changed: '+s['name'])
     v={**s,'path':str(destination)}
     if s.get('original_table'):
      original=Path(s['original_table']);saved=target/original.relative_to(dest/'inputs');saved.parent.mkdir(parents=True,exist_ok=True)
      shutil.copyfile(original,saved)
      if W.digest(saved)!=s['original_table_sha256']:raise ValueError('Original table receipt changed: '+s['name'])
      v['original_table']=str(saved)
     local.append(v)
    stage='analysis'
    from generic_workflow import run_workflow
    result=run_workflow(local,run_cfg,child/'analysis')
    if label:result['project_name']=label
    entry['resolved_parameter_strategy']=result.get('parameter_strategy')
    entry['comparison_scope']=_batch_result_scope(result,trait)
    result['batch_contract']={'batch_id':dest.name,'shared_input_sha256':contract['shared_input_sha256'],
                              'input_policy':input_policy,'model_config_changes':changes,'comparison_scope':entry['comparison_scope'],
                              'evidence_combination':'none'}
    stage='publication';result=W.publish_pipeline_result(child,result)
    result.update(id=key,download_url=f'/api/workflow-download/{key}',batch_id=dest.name)
    W.json_save(child/'result.json',result);W.json_save(child/'completion_receipt.json',{**common,'analysis_status':'complete'})
    W.bundle(child);W.json_save(child/'status.json',{**common,'status':'complete'})
    entry.update(status='complete',sample_n=result['sample_n'],variant_n=result['variant_n'],result_url=f'/api/workflow-result/{key}',download_url=f'/api/workflow-download/{key}')
    pack=dest/'child_results';pack.mkdir(exist_ok=True);shutil.copyfile(child/'bundle.zip',pack/(key+'.zip'))
    for row in result['normalized']['rows']:
     for field in row:
      if field not in fields:fields.append(field)
    del result
   except Exception as e:
    error={'type':type(e).__name__,'stage':stage,'message':str(e)}
    entry.update(status='failed',error=str(e),failure=error)
    W.json_save(child/'failure.json',{**common,**error,'config':run_cfg,'input_policy':input_policy})
    W.json_save(child/'status.json',{**common,'status':'failed','error':str(e)})
    try:
     W.bundle(child);pack=dest/'child_results';pack.mkdir(exist_ok=True)
     shutil.copyfile(child/'bundle.zip',pack/(key+'.zip'))
     entry['failure_download_url']=f'/api/workflow-download/{key}'
    except Exception as archive_error:
     entry['diagnostic_archive_error']=str(archive_error)
   jobs.append(entry);W.json_save(dest/'batch_progress.json',{'jobs':jobs,'planned':len(traits)*len(models)})
 _batch_export(dest,jobs,fields)
 comparison=[]
 for trait in traits:
  completed_jobs=[j for j in jobs if j['trait']==trait and j['status']=='complete']
  scopes=[j['comparison_scope'] for j in completed_jobs]
  comparison.append({'trait':trait,'completed_models':[j['model'] for j in completed_jobs],
   'shared_design_checks':{key:(len({_batch_hash(s.get(key)) for s in scopes})==1 if len(scopes)>1 else None) for key in ('aligned_sample_ids_sha256','phenotype_observed_ids_sha256','tested_entity_ids_sha256','association_matrix_sha256','association_encoding','hypothesis_unit','effect_units','effect_directions','reference_identity')},
   'interpretation':'Matching checks describe input comparability, not independent replication or identical effect estimands. Consult each model missingness and effect scope.'})
 W.json_save(dest/'batch_comparison.json',comparison)
 completed=sum(j['status']=='complete' for j in jobs);failed=len(jobs)-completed
 return {'execution_status':'complete' if not failed else 'partial' if completed else 'failed','jobs':jobs,'planned':len(jobs),'completed':completed,'failed':failed,
         'multiple_testing':contract['multiple_testing'],'contract':contract,'comparisons':comparison,
         'source':{'kind':'workflow','files':captured,'shared_input_sha256':contract['shared_input_sha256'],'synthetic':source.get('synthetic') is True},
         'outputs':['batch_associations.tsv','batch_jobs.tsv','batch_contract.json','batch_comparison.json']}

def run(dest,payload):
 import workstation_extensions as W
 dest=Path(dest);dest.mkdir(parents=True,exist_ok=True);module=payload.get('module')
 if module not in MODULES:raise ValueError('Unknown research module')
 payload=copy.deepcopy(payload)
 if payload.get('source',{}).get('kind')=='example':
  demo=example(module);demo['config'].update(payload.get('config',{}))
  if payload.get('groups_upload_id'):demo['groups_upload_id']=payload['groups_upload_id']
  payload=demo
 cfg=dict(payload.get('config',{}));source=payload.get('source',{});W.json_save(dest/'request.json',payload)
 if module=='batch_gwas':analysis=run_batch(dest,payload);receipt=analysis['source']
 elif module=='domestication':
  from population_evolution import simulate_domestication
  analysis=simulate_domestication(cfg,dest/'analysis');receipt={'kind':'declared_simulation','synthetic':True}
 else:
  pop=module=='population';confirmed=cfg.pop('diploid_dosage_confirmed',False)
  if pop and source.get('kind')!='genotype' and confirmed is not True:raise ValueError('Confirm biallelic diploid allele dosages; carrier indicators are not diploid genotypes')
  matrix,samples,columns,groups,receipt=matrix_source(source,dest,pop)
  if payload.get('groups_upload_id'):
   h,rows,gr=uploaded_table(payload['groups_upload_id'],dest/'groups','groups');ids=[str(r[0]) for r in rows]
   if len(h)!=2 or len(ids)!=len(set(ids)):raise ValueError('Group table must have two columns and unique sample IDs')
   byid={str(r[0]):str(r[1]).strip() or None for r in rows};groups=[byid.get(s) for s in samples];receipt['group_source']=gr;receipt['unmatched_group_ids']=[s for s in ids if s not in set(samples)]
  if pop:
   from population_evolution import analyze_population
   analysis=analyze_population(matrix,samples,columns,groups,cfg,dest/'analysis')
  else:
   from stress_response import analyze_stress,analyze_perturbation
   analysis=(analyze_stress if module=='stress_response' else analyze_perturbation)(matrix,samples,columns,cfg,dest/'analysis')
 W.json_save(dest/'source.json',receipt)
 status=analysis.get('execution_status','complete')
 return {'schema':'oryvia.research_extensions.v1','status':status,'execution_status':status,'module':module,'config':payload.get('config',{}),'source':receipt,'analysis':analysis,'references':analysis.get('references',[])}
