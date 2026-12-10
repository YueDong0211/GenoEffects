"""General quantitative-trait association to annotated LD candidate regions.

The existing validated OLS/null-REML-GLS engine supplies effect estimates. A
bundled PLINK executable decodes binary genotypes; it is not labelled as MLM.
"""
from __future__ import annotations
import csv,gzip,hashlib,io,json,math,os,re,subprocess,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import stats
from engine import _design,_kinship,_covariance_context,_scan_context,_bh,_plain,_student_reference_probability
from platform_runtime import run_bounded

HERE=Path(__file__).resolve().parent
PLINK=HERE/'runtime'/'plink2'/'plink2.exe'
ROBUSTNESS_CONTEXT_BYTES=128*1024*1024  # Retained diagnostic contexts, predictors and shared cohort IDs; a computational memory budget.
MODEL_CONTEXT_CACHE_BYTES=128*1024*1024

def _trim_model_contexts(contexts):
    """Bound reusable dense projections; a caller may still hold its current fit."""
    sizes={key:sum(v.nbytes for v in value.values() if isinstance(v,np.ndarray)) for key,value in contexts.items()}
    total=sum(sizes.values())
    while contexts and (len(contexts)>64 or total>MODEL_CONTEXT_CACHE_BYTES):
        key=next(iter(contexts));total-=sizes[key];contexts.pop(key)
    return total

REFS=[{'title':'PLINK 2 input and export','url':'https://www.cog-genomics.org/plink/2.0/data'},
 {'title':'Variance component model to account for sample structure in GWAS (EMMAX principle)','url':'https://doi.org/10.1038/ng.548'},
 {'title':'Mixed linear model approach adapted for GWAS (P3D principle)','url':'https://doi.org/10.1038/ng.546'},
 {'title':'Adaptive shrinkage','url':'https://doi.org/10.1093/biostatistics/kxw041'},
 {'title':'NCBI GFF3','url':'https://www.ncbi.nlm.nih.gov/datasets/docs/v2/reference-docs/file-formats/annotation-files/about-ncbi-gff3/'}]
def tools_status():
    from gwas_models import rmvp_status
    from platform_runtime import find_executable
    native_plink=find_executable('plink2','HAP_PLINK2','runtime/plink2/plink2.exe')
    rmvp=rmvp_status()
    return {'native_quantitative':True,'plink2':{'available':bool(native_plink),'executable':native_plink,'purpose':'PLINK binary genotype conversion'},'rmvp':rmvp,
      'models':{'GLM':{'available':True,'engine':'native covariate-adjusted OLS'},'MLM':{'available':True,'engine':'native null-REML GLS; variance ratio fixed within each complete-case cohort'},'FarmCPU':{**rmvp,'engine':'rMVP::MVP.FarmCPU'}},
      'structure':{'automatic_pca':True,'automatic_kinship':True,'uploaded_covariates':True,'uploaded_kinship':True,'pc_count_auto':'broken-stick descriptive heuristic'},
      'association_encodings':{'additive':{'models':['GLM','MLM','FarmCPU'],'inputs':['GT','DS','dosage_matrix']},'dominant':{'models':['GLM','MLM'],'inputs':['GT','confirmed_hardcall_matrix']},'recessive':{'models':['GLM','MLM'],'inputs':['GT','confirmed_hardcall_matrix']}},
      'parameter_modes':['default','manual','data_driven'],
      'hypothesis_units':{'variant':{'models':['GLM','MLM','FarmCPU']},'pattern':{'models':['GLM','MLM'],'loco':False,'definition':'identical encoded vector and full missingness mask across aligned samples'}},
      'inputs':['VCF','VCF.gz','PLINK bed/bim/fam','PLINK pgen/pvar/psam','dosage matrix + variant map'],'reference_only':['FASTA'],'reference_inputs':['NCBI Datasets genome ZIP with GFF3/GTF','GFF3','GTF','NCBI feature table','NCBI sequence_report.jsonl','NCBI assembly report'],'ncbi_reference_package':True,'read_alignment_pipeline':False}
def _read(path):
    from io_tables import _table
    return _table({'filename':Path(path).name,'data_base64':__import__('base64').b64encode(Path(path).read_bytes()).decode()},'phenotype')
def _indexed(path):
    h,rows,meta=_read(path);ids=[str(r[0]) for r in rows]
    if len(set(ids))!=len(ids) or any(not i for i in ids):raise ValueError('Sample IDs must be nonempty and unique: '+str(path))
    return h[1:],dict(zip(ids,[r[1:] for r in rows])),meta
def _raw_tsv(rows):
    """Internal serialization preserves IDs; spreadsheet escaping is export only."""
    fields=list(dict.fromkeys(key for row in rows for key in row))
    stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=fields,delimiter='\t',lineterminator='\n')
    writer.writeheader();writer.writerows(rows);return stream.getvalue()
def _number(value):
    if str(value).strip().lower() in ('','na','nan','n/a','.','null','none'):return np.nan
    from numeric_json import finite_scalar
    return finite_scalar(value, 'Workflow numeric input')
def reference_audit_sources(inventory):
    """Shared source/ID policy for upload preflight and the executed workflow."""
    kinds={'vcf','pvar','gff3','gtf','fasta','sequence_report','assembly_report','variant_map','bim','feature_table','bed_annotation'}
    result=[]
    for item in inventory:
        if item['kind'] not in kinds and not (item['kind']=='plink_component' and Path(item['path']).suffix.lower() in ('.bim','.pvar')):continue
        result.append({**item,'id':item.get('id') or item.get('upload_id') or Path(item['path']).name,**({'assembly_accession':item['assembly_id']} if item.get('assembly_id') else {})})
    return result
def convert_plink(files,outdir,autosome_count):
    from platform_runtime import find_executable, clean_environment
    native_plink=find_executable('plink2','HAP_PLINK2','runtime/plink2/plink2.exe')
    if not native_plink:raise ValueError('Native PLINK 2 not found; set HAP_PLINK2 or add plink2 to PATH')
    value=float(autosome_count)
    if not math.isfinite(value) or value!=int(value):raise ValueError('Organism autosome count must be an integer')
    count=int(value)
    if not 1<=count<=95:raise ValueError('For binary PLINK files, supply the organism autosome count (1–95); sex-chromosome handling requires a dedicated workflow')
    byext={}
    for s in files:
        path=Path(s['path']);extension=path.suffix.lower()
        if extension in byext:raise ValueError('Multiple PLINK components of the same type: '+extension)
        byext[extension]=path
    legacy=all(x in byext for x in ('.bed','.bim','.fam'));pgen=all(x in byext for x in ('.pgen','.pvar','.psam'))
    if legacy and pgen:raise ValueError('Choose one PLINK BED or PGEN dataset')
    if legacy:args=['--bed',str(byext['.bed']),'--bim',str(byext['.bim']),'--fam',str(byext['.fam'])]
    elif pgen:args=['--pgen',str(byext['.pgen']),'--pvar',str(byext['.pvar']),'--psam',str(byext['.psam'])]
    else:raise ValueError('A complete BED/BIM/FAM or PGEN/PVAR/PSAM set is required')
    out=Path(outdir);out.mkdir(parents=True,exist_ok=True);prefix=out/'converted'
    command=[str(native_plink),*args,'--chr-set',str(count),'no-x','no-y','no-xy','no-mt','--allow-extra-chr','--export','vcf','id-paste=iid','vcf-dosage=DS','--out',str(prefix)]
    run=run_bounded(command,capture_output=True,text=True,encoding='utf8',errors='replace',timeout=3600,env=clean_environment(HERE),creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
    (out/'conversion_console.txt').write_text(run.stdout+'\n'+run.stderr,encoding='utf8')
    (out/'command.json').write_text(json.dumps(command,indent=2),encoding='utf8')
    if run.returncode:raise ValueError('PLINK conversion failed: '+run.stderr[-2000:])
    return prefix.with_suffix('.vcf')

def _association_order(row, identity=None):
    """Order known positive tails; a reported zero without a log has no magnitude."""
    log_p=row.get('log_p_value')
    score=row.get('neg_log10_p',row.get('minus_log10_p'))
    p=row.get('p_value')
    if log_p is not None and math.isfinite(float(log_p)) and float(log_p)<=0:
        value=float(log_p)
    elif p is not None and math.isfinite(float(p)) and 0<float(p)<=1:
        value=math.log(float(p))
    elif score is not None and math.isfinite(float(score)) and float(score)>=0:
        # Keep this in base10 to avoid multiplying an extreme finite score into
        # infinity; all returned known scores use the same base10 coordinates.
        return (0,-float(score),str(identity if identity is not None else row['marker_id']))
    else:
        return (1,0.,str(identity if identity is not None else row['marker_id']))
    return (0,value/math.log(10.),str(identity if identity is not None else row['marker_id']))


def _passes_bh(row, alpha):
    if _association_order(row)[0]:return False
    score=row.get('input_subset_bh_neg_log10_q')
    if score is not None and math.isfinite(float(score)):
        return float(score)>=-math.log10(alpha)
    q=row.get('input_subset_bh_q')
    return q is not None and math.isfinite(float(q)) and 0<float(q)<=alpha


def _retain_robustness_candidate(pools, row, context, x, sample_ids, settings, pattern_by_marker, memory):
    """Retain only the explicitly bounded leading real scan contexts."""
    from association_robustness import MAX_SAMPLES,MAX_COLUMNS
    if not settings["enabled"] or not (any(settings[key] for key in ('material_deletion', 'hc3', 'ovb')) or settings['bootstrap']['enabled']):
        return
    group = pattern_by_marker.get(row["marker_id"])
    if group and group["members"][0]["marker_id"] != row["marker_id"]:
        return
    unit = group["pattern_id"] if group else row["marker_id"]
    pool = pools.setdefault(row["trait"], {})
    order = _association_order(row, unit)
    if order[0]:return
    limit = settings["top_n"]
    if limit and len(pool) >= limit:
        worst = max(pool, key=lambda key: pool[key]["order"])
        if order >= pool[worst]["order"]:
            return
        previous=pool[worst].get('ctx')
        if previous is not None:
            memory['retained_bytes']-=pool[worst]['candidate_bytes']
            old=memory['contexts'][id(previous)];old['count']-=1
            if old['count']==0:
                memory['retained_bytes']-=old['bytes'];del memory['contexts'][id(previous)]
        del pool[worst]
    arrays={id(value):value for value in context.values() if isinstance(value,np.ndarray)}
    size=sum(value.nbytes for value in arrays.values())+sys.getsizeof(())+len(sample_ids)*np.dtype(np.intp).itemsize
    candidate_bytes=np.asarray(x).nbytes
    known=memory['contexts'].get(id(context))
    limited=memory['retained_bytes']+candidate_bytes+(0 if known else size)>memory['limit_bytes']
    dimension_limit=len(sample_ids)>MAX_SAMPLES or context['D'].shape[1]>MAX_COLUMNS
    limited=limited or dimension_limit
    cohort_key=context.get('context_id')
    cohort_hash=memory['cohort_hashes'].get(cohort_key)
    if cohort_hash is None:
        cohort_hash=hashlib.sha256(json.dumps(sample_ids,ensure_ascii=False).encode()).hexdigest()
        if cohort_key:
            if len(memory['cohort_hashes'])>=64:memory['cohort_hashes'].pop(next(iter(memory['cohort_hashes'])))
            memory['cohort_hashes'][cohort_key]=cohort_hash
    entry={"order":order,"row":row,"ctx":None if limited else context,"sample_n":len(sample_ids),
           "sample_ids_sha256":cohort_hash,"context_bytes":size,"candidate_bytes":0 if limited else candidate_bytes}
    if limited:
        entry['resource_limit']='fitted_context_exceeds_additional_check_dimension_limits' if dimension_limit else 'original_fitted_context_retention_exceeds_declared_memory_budget'
        memory['rejected_attempts']+=1
    else:
        entry['x']=np.asarray(x,float).copy()
        memory['retained_bytes']+=candidate_bytes
        if known:known['count']+=1
        else:
            known={'count':1,'bytes':size,'sample_ids':tuple(sample_ids)}
            memory['contexts'][id(context)]=known;memory['retained_bytes']+=size
        entry['sample_ids']=known['sample_ids']
        memory['peak_bytes']=max(memory['peak_bytes'],memory['retained_bytes'])
    pool[unit]=entry


def _workflow_robustness(summary_rows, pools, settings, inventory, model, pattern_by_marker, memory):
    from association_robustness import analyze_candidate, unsupported_candidate, resource_limited_candidate, summarize
    chosen = []
    if settings["enabled"]:
        for trait in dict.fromkeys(row["trait"] for row in summary_rows):
            ordered = sorted((row for row in summary_rows if row["trait"] == trait and not _association_order(row)[0]), key=_association_order)
            chosen.extend(ordered if settings["top_n"] == 0 else ordered[:settings["top_n"]])
    records, completed_work = [], 0
    candidate_checks = any(settings[key] for key in ('material_deletion', 'hc3', 'ovb')) or settings['bootstrap']['enabled']
    for row in chosen:
        identity = {key: row.get(key) for key in ("marker_id", "trait", "model", "pattern_id", "members", "member_count", "independent_test_id", "null_context_id", "beta", "se", "p_value", "neg_log10_p", "log_p_value", "p_value_status", "p_value_scientific", "kinship_excluded_chromosome")}
        identity.update(id=row.get("independent_test_id"), hypothesis_unit="pattern" if row.get("pattern_id") else "variant")
        unit = row.get("pattern_id") or row["marker_id"]
        ref = pools.get(row["trait"], {}).get(unit)
        if not candidate_checks:
            record = analyze_candidate({}, None, (), identity, settings)
        elif model == "FarmCPU":
            record = unsupported_candidate(identity, "Native rMVP FarmCPU does not expose the fitted OLS/GLS context required by these checks", settings)
        else:
            if ref is None:
                raise ArithmeticError("Selected robustness candidate lost its original fitted context")
            if ref.get('resource_limit'):
                record=resource_limited_candidate(identity,ref['resource_limit'],settings)
                record['source']={'sample_n':ref['sample_n'],'sample_ids_sha256':ref['sample_ids_sha256'],'null_context_id':row.get('null_context_id')}
            else:
                record = analyze_candidate(ref["ctx"], ref["x"], ref["sample_ids"], identity, settings,
                                           remaining_work=max(0, settings["max_total_work"] - completed_work))
        completed_work += record.get("work", {}).get("completed", 0)
        records.append(record)
    source = {"kind": "individual_genotype_phenotype_workflow", "association_model": model,
              "inputs": [{key: entry.get(key) for key in ("name", "sha256", "role", "upload_id")} for entry in inventory]}
    scope = {"selection": "within_trait_known_log_probability_ascending_then_test_id; no_discovery_cutoff; unresolved_reported_zero_not_ranked", "top_n_per_trait": settings["top_n"],
             "unresolved_probability_n": sum(bool(_association_order(row)[0]) for row in summary_rows),
             "eligible_candidate_n": len(summary_rows), "selected_candidate_n": len(chosen), "not_selected_candidate_n": len(summary_rows) - len(chosen),
             "pattern_aliases_checked_once": bool(pattern_by_marker), "main_association_refitted": False,
             "posterior_refitted": False, "main_ranks_changed": False}
    report = summarize(records, settings, scope=scope, source=source)
    report["budget"] = {"max_total_work": settings["max_total_work"], "completed_work": completed_work,
                        "context_memory":{"limit_bytes":memory['limit_bytes'],"peak_retained_bytes":memory['peak_bytes'],
                            "unique_retained_contexts":len(memory['contexts']),"rejected_capture_attempts":memory['rejected_attempts'],
                            "selected_candidates_limited":sum(bool(ref.get('resource_limit')) for pool in pools.values() for ref in pool.values())}}
    return report


def run_workflow(sources,config,outdir):
    from genomic_annotation import classify_source,parse_vcf,parse_dosage,analyze_region,vcf_filter_policy
    from gwas_adapter import normalize_gwas,table_tsv,run_summary_posterior
    from association_encoding import encoding_settings,encode_association,resolve_parameter_strategy,exact_pattern_units,collapse_pattern_associations,test_identity,REFERENCES as ENCODING_REFS
    out=Path(outdir);out.mkdir(parents=True,exist_ok=True);cfg,parameter_strategy=resolve_parameter_strategy(config)
    from association_robustness import resolve_config
    robustness_config=resolve_config(cfg.get('robustness'))
    encoding_cfg=encoding_settings(cfg.get('association_encoding'));cfg['association_encoding']=encoding_cfg
    hypothesis_unit=cfg.get('hypothesis_unit','variant');cfg['hypothesis_unit']=hypothesis_unit
    if hypothesis_unit not in ('variant','pattern'):raise ValueError('hypothesis_unit must be variant or pattern')
    if not isinstance(cfg.get('loco',{}),dict):raise ValueError('loco must be an object')
    if hypothesis_unit=='pattern' and (cfg.get('association_model')=='FarmCPU' or cfg.get('loco',{}).get('enabled',False)):
        raise ValueError('Pattern testing supports GLM or global-kinship MLM; FarmCPU and LOCO require variant testing')
    if cfg.get('association_model')=='FarmCPU' and encoding_cfg['mode']!='additive':raise ValueError('FarmCPU currently requires additive dosage encoding; use GLM or MLM for dominant or recessive contrasts')
    from ncbi_reference import expand_reference_sources
    original_sources=list(sources)
    sources,reference_packages=expand_reference_sources(sources,out/'ncbi_reference',cfg.get('assembly_id') or cfg.get('region',{}).get('assembly_id'))
    if reference_packages:
        cfg['assembly_id']=reference_packages[0]['selected_assembly']
        cfg['region']={**cfg.get('region',{}),'assembly_id':cfg['assembly_id']}
    modules=list(dict.fromkeys(['qc','association']+cfg.get('modules',[])))
    if set(modules)-{'qc','association','posterior','genes','manhattan','qq','volcano'}:raise ValueError('Unknown workflow module')
    from workflow_supplement import configuration as supplement_configuration
    supplement_cfg=supplement_configuration(cfg.get('supplementary'))
    if supplement_cfg and 'posterior' not in modules:raise ValueError('Supplementary posterior comparisons require Bayesian effect estimation')
    inventory=[]
    for source in sources:
        item={**source,**classify_source(source['path'])}
        if source.get('kind') not in (None,'auto'):item['kind']=source['kind']
        inventory.append(item)
    from assembly_audit import audit_reference_assembly,write_assembly_audit
    assembly_review=audit_reference_assembly(reference_audit_sources(inventory),cfg.get('reference_declarations'),cfg.get('reference_aliases'))
    write_assembly_audit(assembly_review,out/'reference_audit')
    roles=defaultdict(list);kinds=defaultdict(list)
    for s in inventory:roles[s.get('role')].append(s);kinds[s['kind']].append(s)
    filter_policy=vcf_filter_policy(cfg.get('vcf_filter_policy','retain_all'))
    if filter_policy!='retain_all' and not kinds['vcf']:
        raise ValueError('VCF FILTER selection requires an original VCF; PLINK and dosage matrices do not preserve the source FILTER field')
    if any(s.get('role')=='genotype' for s in kinds['dosage_matrix']) and (kinds['vcf'] or kinds['plink_component']):raise ValueError('Choose one genotype source: VCF, PLINK or dosage matrix')
    if len(roles['phenotype'])!=1:raise ValueError('Choose one phenotype table (sample_id followed by quantitative traits)')
    phen=roles['phenotype'][0];traits,phenidx,phenmeta=_indexed(phen['path'])
    selected=cfg.get('traits',traits)
    if not isinstance(selected,list) or any(not isinstance(t,str) for t in selected) or len(selected)!=len(set(selected)) or not selected or not set(selected)<=set(traits):raise ValueError('Choose nonempty, unique trait names present in the phenotype table')
    trait_settings=cfg.get('trait_settings',{})
    if not isinstance(trait_settings,dict) or set(trait_settings)-set(traits):raise ValueError('trait_settings must map known trait names to units and favorable directions')
    trait_settings={t:dict(s) if isinstance(s,dict) else s for t,s in trait_settings.items()}
    if kinds['vcf'] and kinds['plink_component']:raise ValueError('Choose one genotype source: VCF, PLINK or dosage matrix')
    original_assembly_review=None;conversion_reference=None
    if kinds['vcf']:
        if len(kinds['vcf'])!=1:raise ValueError('Provide one genotype VCF')
        geno=parse_vcf(kinds['vcf'][0]['path'],dosage_field=cfg.get('dosage_field','GT'),max_variants=100000,filter_policy=filter_policy)
    elif kinds['plink_component']:
        converted=convert_plink(kinds['plink_component'],out/'plink_conversion',cfg.get('autosome_count',0))
        geno=parse_vcf(converted,dosage_field=cfg.get('dosage_field','GT'),max_variants=100000)
        coordinate_source=next((s for s in assembly_review['sources'] if s['kind'] in ('bim','pvar')),None)
        converted_source={'name':converted.name,'path':str(converted),'id':'plink_converted_vcf','kind':'vcf'}
        if coordinate_source and len(coordinate_source['assembly_accessions'])==1:converted_source['assembly_accession']=coordinate_source['assembly_accessions'][0]
        sources=[s for s in sources if Path(s['path']).suffix.lower() not in ('.bed','.bim','.fam','.pgen','.pvar','.psam')]+[converted_source]
        audit_inventory=[s for s in inventory if s['kind']!='plink_component']+[{**converted_source,**classify_source(converted)}]
        converted_aliases={**(cfg.get('reference_aliases') or {})}
        converted_declarations={**(cfg.get('reference_declarations') or {})}
        if coordinate_source:converted_aliases['plink_converted_vcf']=coordinate_source.get('resolved_aliases',{})
        if converted_source.get('assembly_accession'):
            converted_declarations['plink_converted_vcf']={'assembly_accession':converted_source['assembly_accession'],'confirmed':True,'note':'Inherited from the original PLINK coordinate source after deterministic conversion; original identity and SHA256 retained.'}
        original_assembly_review=assembly_review
        assembly_review=audit_reference_assembly(reference_audit_sources(audit_inventory),converted_declarations,converted_aliases)
        conversion_reference={'source_coordinate_id':coordinate_source['id'] if coordinate_source else None,'source_coordinate_sha256':coordinate_source['sha256'] if coordinate_source else None,'converted_vcf_sha256':classify_source(converted)['sha256'],'assembly_inheritance':'unique assembly accession from original coordinate metadata/declaration; converted VCF coordinates and lengths re-audited'}
        write_assembly_audit(original_assembly_review,out/'reference_audit'/'original_plink')
        write_assembly_audit(assembly_review,out/'reference_audit')
    else:
        matrices=[s for s in kinds['dosage_matrix'] if s.get('role')=='genotype']
        if len(matrices)!=1 or len(kinds['variant_map'])!=1:raise ValueError('Provide a VCF, a complete PLINK set, or dosage matrix plus marker/coordinate/allele map')
        geno=parse_dosage(matrices[0]['path'],kinds['variant_map'][0]['path'],hardcalls=encoding_cfg['mode']!='additive')
    genotype_qc=geno.get('vcf_qc')
    if genotype_qc is not None:
        genotype_qc={**genotype_qc,'input_origin':'uploaded_vcf' if kinds['vcf'] else 'plink_conversion','original_filter_available':bool(kinds['vcf'])}
        (out/'input_vcf_qc.json').write_text(json.dumps(genotype_qc,ensure_ascii=False,indent=2),encoding='utf8')
        (out/'input_vcf_filter_counts.tsv').write_text(table_tsv([{'source_filter':key,'record_n':value} for key,value in genotype_qc['source_filter_counts'].items()]),encoding='utf8')
        excluded=geno.get('filter_exclusions',[])
        if excluded:
            text=table_tsv(excluded)
        else:
            text='line\tmarker_id\tchromosome\tposition\tsource_filter\tpolicy\tstatus\n'
        (out/'excluded_vcf_filter_records.tsv').write_text(text,encoding='utf8')
    if not geno['variants']:raise ValueError('No eligible diploid biallelic variants remain after the declared VCF FILTER policy and format checks')
    if len(geno['variants'])>100000:raise ValueError('This local quantitative workflow accepts at most 100000 eligible variants; no variants were silently truncated')
    from variant_tags import classify_variant
    for v in geno['variants']:
        effect=v.get('effect_allele');ref=v.get('ref');alt=v.get('alt')
        if not effect or not ref or not alt or ref==alt or effect not in (ref,alt):raise ValueError('Variant map requires distinct ref/alt alleles and an effect_allele matching one; dosage must count the declared effect allele')
        v['effect_allele']=effect;v['other_allele']=alt if effect==ref else ref
        v['variant_tags']=classify_variant(ref,alt)
    sample_ids=[s for s in geno['sample_ids'] if s in phenidx];cov=None;kin=None;meta={};covariate_missing=[];covariate_names=[]
    from engine import dense_cohort_budget
    if len(sample_ids)<5:raise ValueError('Fewer than five matched samples')
    if roles['covariates']:
        if len(roles['covariates'])!=1:raise ValueError('Choose one covariate table')
        cn,ci,cm=_indexed(roles['covariates'][0]['path']);covariate_missing=[s for s in sample_ids if s not in ci];sample_ids=[s for s in sample_ids if s in ci];cov=[[_number(x) for x in ci[s]] for s in sample_ids];meta['covariates']={**cm,'column_names':cn};covariate_names=['uploaded:'+name for name in cn]
        if len(sample_ids)<5:raise ValueError('Fewer than five samples remain after covariate alignment')
    cohort_budget=dense_cohort_budget(len(sample_ids))
    if roles['kinship']:
        if len(roles['kinship'])!=1:raise ValueError('Choose one kinship matrix')
        kn,ki,km=_indexed(roles['kinship'][0]['path'])
        if len(set(kn))!=len(kn) or set(kn)!=set(ki):raise ValueError('Uploaded kinship must have identical unique row and column sample IDs')
        if any(s not in ki or s not in kn for s in sample_ids):raise ValueError('Kinship IDs must cover all aligned samples')
        kin=np.array([[_number(ki[s][kn.index(t)]) for t in sample_ids] for s in sample_ids]);meta['kinship']=km
    indices=[geno['sample_ids'].index(s) for s in sample_ids]
    X=np.array(geno['dosages'],dtype=float)[:,indices].T
    # Validate the original input before QC so a discarded fractional dosage
    # cannot turn an undeclared dosage file into a hardcall matrix.
    source_kind='vcf' if kinds['vcf'] else 'plink' if kinds['plink_component'] else 'matrix'
    encode_association(np.array(geno['dosages'],dtype=float).T,geno['variants'],encoding_cfg,source_kind,geno['sample_ids'])
    from association_quality import filter_cohort,loco_kinships,REFERENCES as QUALITY_REFS
    sk,mk,association_quality=filter_cohort(X,sample_ids,geno['variants'],cfg.get('association_qc'),out/'association_quality')
    sample_ids=[s for s,yes in zip(sample_ids,sk) if yes];X=X[np.ix_(sk,mk)]
    if len(sample_ids)<5:raise ValueError('Fewer than five samples remain after association quality filtering')
    if cov is not None:cov=np.asarray(cov,float)[sk].tolist()
    if kin is not None:kin=kin[np.ix_(sk,sk)]
    geno['variants']=[v for v,yes in zip(geno['variants'],mk) if yes]
    association_X,encoding_receipt=encode_association(X,geno['variants'],encoding_cfg,source_kind,sample_ids)
    pattern_by_marker,pattern_receipt=exact_pattern_units(association_X,geno['variants'],sample_ids,encoding_cfg['mode']) if hypothesis_unit=='pattern' else ({},None)
    from sample_identity import analyze_sample_identity
    identity_review=analyze_sample_identity(X,sample_ids,geno['variants'],cfg.get('sample_identity'),out/'sample_identity')
    study_result=None;derived_ids=[];trait_exclusions=[]
    if cfg.get('study_design'):
        from study_design import analyze_study_design,write_study_design
        study_cfg=cfg['study_design']
        if not isinstance(study_cfg,dict):raise ValueError('study_design must be an object')
        if not isinstance(study_cfg.get('include_original',True),bool):raise ValueError('study_design include_original must be true or false')
        study_result=analyze_study_design([phenidx[s] for s in sample_ids],sample_ids,traits,study_cfg.get('metadata',[]),study_cfg.get('contrasts',[]))
        write_study_design(study_result,out/'study_design')
        derived_ids=study_result['derived_trait_ids'];traits=list(traits)+derived_ids
        phenidx={s:list(values)+(study_result['derived_matrix'][sample_ids.index(s)] if s in sample_ids else [None]*len(derived_ids)) for s,values in phenidx.items()}
        for setting in study_result['derived_metadata']:
            trait_settings[setting['trait_id']]={k:setting[k] for k in ('effect_unit','effect_direction','trait_type','delta') if k in setting}
        selected=(list(selected) if study_cfg.get('include_original',True) else [])+derived_ids
        if not selected:raise ValueError('Choose original traits or at least one paired response contrast')
    from gwas_models import resolve_model,prepare_structure,run_farmcpu,null_model_context,variance_settings,REFERENCES as MODEL_REFS,DIAGNOSTIC_REFERENCES
    selected_model,structure_config=resolve_model(cfg,kin is not None)
    loco_cfg=cfg.get('loco',{})
    if not isinstance(loco_cfg,dict) or set(loco_cfg)-{'enabled'} or not isinstance(loco_cfg.get('enabled',False),bool):raise ValueError('loco accepts only enabled: true or false')
    use_loco=loco_cfg.get('enabled',False)
    if use_loco and (selected_model!='MLM' or structure_config['kinship_mode']!='auto'):raise ValueError('LOCO requires native MLM with automatic kinship')
    base_design,_=_design(cov,len(sample_ids))
    variance_cfg=variance_settings(cfg.get('variance_fit')) if selected_model=='MLM' else None
    if selected_model!='MLM' and cfg.get('variance_fit') is not None:
        other_variance=variance_settings(cfg['variance_fit'])
        if other_variance['mode']=='manual':raise ValueError('A fixed null variance fraction applies only to MLM')
    pcs,automatic_kin,structure=prepare_structure(X,sample_ids,geno['variants'],structure_config,out/'preprocessing',fixed_effect_rank=base_design.shape[1])
    loco_matrices,loco_receipt=loco_kinships(X,sample_ids,geno['variants'],structure['structure_marker_ids'],out/'preprocessing') if use_loco else ({},{'enabled':False})
    if pcs is not None and pcs.shape[1]:
        cov=np.column_stack([np.asarray(cov,float),pcs]).tolist() if cov is not None else pcs.tolist()
        meta['automatic_pc_columns']=[f'PC{i+1}' for i in range(pcs.shape[1])]
        covariate_names += [f'auto:PC{i+1}' for i in range(pcs.shape[1])]
    if structure_config['kinship_mode']=='auto':kin=automatic_kin
    elif structure_config['kinship_mode']=='none':kin=None
    D,dropped=_design(cov,len(sample_ids));K,kmeta=_kinship(kin,len(sample_ids))
    kmeta.update(source=structure_config['kinship_mode'],uploaded_input_used=structure_config['kinship_mode']=='uploaded')
    if K is not None:
        from gwas_models import write_table
        kinship_name='global_reference_kinship.tsv' if use_loco else 'model_kinship.tsv'
        kmeta.update(matrix_file=kinship_name,matrix_scope='Global reference only; fitted chromosome-specific matrices are listed in loco_receipt.json' if use_loco else 'Kinship used for model fitting')
        write_table(out/'preprocessing'/kinship_name,['sample_id',*sample_ids],[[s,*K[i].tolist()] for i,s in enumerate(sample_ids)])
    from gwas_models import write_table
    meta['model_design_columns']=['intercept']+[name for i,name in enumerate(covariate_names) if i not in dropped]
    meta['design_scaling']='Nonconstant covariates and PCs centered and divided by their standard deviation before fitting; marker dosage remains on the declared allele-count scale.'
    write_table(out/'preprocessing'/'model_design.tsv',['sample_id',*meta['model_design_columns']],[[s,*D[i].tolist()] for i,s in enumerate(sample_ids)])
    from gwas_residual_diagnostics import DiagnosticCollector
    residual_diagnostics=DiagnosticCollector(cfg.get('residual_diagnostics'))
    robustness_pools={};robustness_memory={'contexts':{},'cohort_hashes':{},'retained_bytes':0,'peak_bytes':0,'limit_bytes':ROBUSTNESS_CONTEXT_BYTES,'rejected_attempts':0}
    rows=[];exclusions=[];contexts={};previous_context_key=None;trait_vectors={};farmcpu_runs={};null_summaries={};null_paths=[];model='rMVP_FarmCPU' if selected_model=='FarmCPU' else 'null_REML_GLS' if K is not None else 'covariate_OLS' if cov else 'OLS'
    if use_loco:model='null_REML_GLS_LOCO'
    if encoding_cfg['mode']!='additive':model+='_'+encoding_cfg['mode']
    if hypothesis_unit=='pattern':model+='_pattern'
    for trait in selected:
        column=traits.index(trait);Y=np.array([_number(phenidx[s][column]) for s in sample_ids]);trait_vectors[trait]=Y
        setting=trait_settings.get(trait,{})
        if not isinstance(setting,dict):raise ValueError('Each trait_settings entry must be an object')
        declared_type=setting.get('trait_type','quantitative')
        if declared_type not in ('quantitative','ordinal'):raise ValueError('Trait '+trait+' requires a suitable outcome model; quantitative workflow not selected')
        if declared_type=='ordinal' and setting.get('ordinal_as_quantitative') is not True:raise ValueError('Ordinal trait '+trait+' requires explicit numeric-score interpretation')
        direction=setting.get('effect_direction',cfg.get('effect_direction','unknown'));unit=setting.get('effect_unit',cfg.get('effect_unit',''))
        if any(math.isinf(v) for v in Y):raise ValueError('Infinite phenotype value')
        observed=np.unique(Y[np.isfinite(Y)])
        if len(observed)<3 or (trait in derived_ids and np.ptp(observed)<=1e-12):
            if trait in derived_ids:
                trait_exclusions.append({'trait':trait,'reason':'derived response has fewer than three distinct observed values','observed_n':int(np.isfinite(Y).sum()),'distinct_values':len(observed)})
                continue
            raise ValueError('The quantitative workflow requires ≥3 distinct values; binary traits need a suitable binary-outcome model or imported GWAS results')
        if selected_model=='FarmCPU':
            native,excluded,receipt=run_farmcpu(X,Y,D,sample_ids,geno['variants'],cfg.get('farmcpu',{}),out/'farmcpu'/f'{selected.index(trait)+1:03d}')
            farmcpu_runs[trait]=receipt
            for r in native:
                j=r.pop('index');v=geno['variants'][j];observed_mask=np.isfinite(Y)&np.isfinite(X[:,j])
                r.update(residual_df=None,test_statistic=None,p_reference='native_rMVP_substitution',effect_allele_frequency=float(X[observed_mask,j].mean()/2),dosage_coding='diploid_effect_allele_count_0_to_2',null_context_id=None,variance_boundary=None)
                rows.append({'marker_id':v['marker_id'],'chromosome':v['chromosome'],'position':v['position'],'ref':v.get('ref'),'alt':v.get('alt') or v['effect_allele'],**v['variant_tags'],'effect_allele':v['effect_allele'],'other_allele':v['other_allele'],**r,'trait':trait,'model':model,'h2_null':None,'effect_direction':direction,'effect_unit':unit})
            exclusions.extend({'marker_id':geno['variants'][r['index']]['marker_id'],'trait':trait,'reason':r['reason'],'n':int(np.isfinite(Y).sum())} for r in excluded)
            continue
        for j,v in enumerate(geno['variants']):
            chrom=str(v['chromosome']).strip() if use_loco else '';current_k=loco_matrices[chrom] if use_loco else K
            mask=np.isfinite(Y)&np.isfinite(X[:,j]);key=(trait,chrom,mask.tobytes())
            try:
                # The current fit is already held by the scan. Reuse it for an
                # adjacent equal mask even when it exceeds the reusable cache.
                if key==previous_context_key and key not in contexts:
                    contexts[key]=context
                if key not in contexts:
                    ctx,fit_diagnostic=null_model_context(Y[mask],D[mask],current_k[np.ix_(mask,mask)] if current_k is not None else None,cfg.get('variance_fit'))
                    covariance_hash=hashlib.sha256(np.asarray(current_k[np.ix_(mask,mask)],dtype='<f8').tobytes()).hexdigest() if current_k is not None else 'identity'
                    fit_diagnostic['covariance_sha256']=covariance_hash
                    context_identity=[trait,chrom,fit_diagnostic['response_sha256'],fit_diagnostic['fixed_design_sha256'],covariance_hash,fit_diagnostic.get('h2')]
                    cid=hashlib.sha256(json.dumps(context_identity).encode()+mask.tobytes()).hexdigest()[:20];ctx['context_id']=cid
                    fit_diagnostic['excluded_chromosome']=chrom or None
                    contexts[key]=ctx
                    residual_diagnostics.add(ctx,[s for s,yes in zip(sample_ids,mask) if yes],{'context_id':cid,'trait':trait,'model':model,'effect_unit':unit,'trait_type':declared_type,'excluded_chromosome':chrom or None})
                    if cid not in null_summaries:
                        null_summaries[cid]={'context_id':cid,'trait':trait,'model':model,**{k:v for k,v in fit_diagnostic.items() if k not in ('curve','references','refinements')},'sample_mask_packbits_hex':np.packbits(mask).tobytes().hex(),'estimable_marker_n':0}
                        if fit_diagnostic['curve'] and len(null_paths)<128:
                            null_paths.append({'context_id':cid,'trait':trait,'model':model,'sample_ids':[s for s,yes in zip(sample_ids,mask) if yes],**fit_diagnostic})
                context=contexts[key]
                previous_context_key=key
                b,se,info,good=_scan_context(context,association_X[mask,j:j+1])
                _trim_model_contexts(contexts)
                if not math.isfinite(b[0]) or not math.isfinite(se[0]) or se[0]<=0:raise ValueError('non_estimable_variant')
                probability=_student_reference_probability(float(b[0]),float(se[0]),context['df'])
                null_summaries[context['context_id']]['estimable_marker_n']+=1
                rows.append({'marker_id':v['marker_id'],'chromosome':v['chromosome'],'position':v['position'],'ref':v.get('ref'),'alt':v.get('alt') or v['effect_allele'],**v['variant_tags'],'effect_allele':v['effect_allele'],'other_allele':v['other_allele'],'beta':float(b[0]),'se':float(se[0]),**probability,'neg_log10_p':probability['minus_log10_p'],'n':int(mask.sum()),'trait':trait,'model':model,'h2_null':context['h2'],'residual_df':int(context['df']),'test_statistic':float(b[0]/se[0]),'p_reference':'two_sided_t_null_covariance_fixed' if K is not None else 'two_sided_t','effect_allele_frequency':float(X[mask,j].mean()/2),'n_observed_genotype':int(mask.sum()),'dosage_imputed_n':0,'dosage_coding':'diploid_effect_allele_count_0_to_2','null_context_id':context['context_id'],'variance_boundary':null_summaries[context['context_id']]['boundary'],'effect_direction':direction,'effect_unit':unit})
                _retain_robustness_candidate(robustness_pools,rows[-1],context,association_X[mask,j],[s for s,yes in zip(sample_ids,mask) if yes],robustness_config,pattern_by_marker,robustness_memory)
            except ValueError as e:exclusions.append({'marker_id':v['marker_id'],'trait':trait,'reason':str(e),'n':int(mask.sum())})
    if not rows:raise ValueError('No estimable associations; inspect variation and covariates')
    variant_column={v['marker_id']:j for j,v in enumerate(geno['variants'])}
    for row in rows:
        j=variant_column[row['marker_id']];observed_mask=np.isfinite(trait_vectors[row['trait']])&np.isfinite(X[:,j])
        row['association_encoding']=encoding_cfg['mode']
        row['dosage_coding']=encoding_receipt['dosage_coding']
        row['beta_interpretation']=encoding_receipt['beta_interpretation']
        row['predictor_observed_mean']=float(association_X[observed_mask,j].mean())
        row['contrast_positive_n']=int(np.sum(association_X[observed_mask,j]==1)) if encoding_cfg['mode']!='additive' else None
        row['contrast_zero_n']=int(np.sum(association_X[observed_mask,j]==0)) if encoding_cfg['mode']!='additive' else None
        row['hypothesis_unit']=hypothesis_unit
        group=pattern_by_marker.get(row['marker_id'])
        row['pattern_id']=group['pattern_id'] if group else None
        row['member_count']=group['member_count'] if group else 1
        fitted_context=row.get('null_context_id') or hashlib.sha256(encoding_receipt['association_matrix_sha256'].encode()+np.asarray(trait_vectors[row['trait']],dtype='<f8').tobytes()+np.asarray(D,dtype='<f8').tobytes()+json.dumps(cfg.get('farmcpu',{}),sort_keys=True).encode()).hexdigest()
        row['independent_test_id']=test_identity(row['pattern_id'] or row['marker_id'],row['trait'],row['model'],fitted_context)
    summary_rows=collapse_pattern_associations(rows,pattern_by_marker) if hypothesis_unit=='pattern' else rows
    norm=normalize_gwas({'text':_raw_tsv(summary_rows),'format':'standard','source_name':'workstation_adjusted_associations.tsv','effect_direction':cfg.get('effect_direction','unknown'),'effect_unit':cfg.get('effect_unit',''),'full_results':True,'effect_coding_confirmed':True,'comparable_effects_confirmed':True,'marker_type':hypothesis_unit})
    norm['provenance']['association_encoding']=encoding_receipt
    norm['provenance']['hypothesis_unit']=hypothesis_unit
    norm['provenance']['multiple_testing_scope']='BH across all estimable '+hypothesis_unit+'s within each trait/model and declared association contrast; correlation between distinct tests is retained'
    for row in rows:row['kinship_excluded_chromosome']=str(row['chromosome']) if use_loco else None
    detail_fields=('log_p_value','minus_log10_p','p_value_status','p_value_scientific','residual_df','test_statistic','p_reference','effect_allele_frequency','n_observed_genotype','dosage_imputed_n','dosage_coding','null_context_id','variance_boundary','h2_null','kinship_excluded_chromosome','association_encoding','beta_interpretation','hypothesis_unit','independent_test_id','predictor_observed_mean','contrast_positive_n','contrast_zero_n','pattern_id','member_count','members')
    lookup={(r['marker_id'],r['trait'],r['model']):r for r in summary_rows}
    for row in norm['rows']:
        source=lookup[(row['marker_id'],row['trait'],row['model'])]
        row.update({k:source.get(k) for k in detail_fields})
        if hypothesis_unit=='pattern':row.update(entity_type='pattern_summary',marker_type='pattern',variant_type='shared_design_pattern')
    if hypothesis_unit=='pattern':
        norm['provenance']['marker_type']='pattern'
        test_rows={r['independent_test_id']:r for r in norm['rows']}
        for row in rows:
            row['input_subset_bh_q']=test_rows[row['independent_test_id']]['input_subset_bh_q']
            row['input_subset_bh_neg_log10_q']=test_rows[row['independent_test_id']]['input_subset_bh_neg_log10_q']
            row['display_role']='member_coordinate_alias'
    result={'schema':'oryvia.general_workflow.v1','status':'complete','modules':modules,'trait_domain':cfg.get('trait_domain','general'),'model':model,'sample_n':len(sample_ids),'variant_n':len(geno['variants']),'normalized':norm,'references':REFS,'exclusions':exclusions,'input_inventory':inventory,'genotype_diagnostics':geno['diagnostics'],'alignment':{'sample_ids':sample_ids,'phenotype_only':[s for s in phenidx if s not in geno['sample_ids']],'genotype_only':[s for s in geno['sample_ids'] if s not in phenidx],'missing_covariate_rows':covariate_missing,'trait_nonmissing_samples':{t:[s for i,s in enumerate(sample_ids) if np.isfinite(y[i])] for t,y in trait_vectors.items()}},'model_details':{'kinship':kmeta,'covariates':meta,'constant_covariates_removed':dropped,'p_value':'two-sided t reference; null REML covariance treated as fixed for GLS','variant_limit':100000,'missingness':'pairwise complete observations; no imputation','posterior_grouping':'separate empirical prior for each trait and source model; trait units and directions retained','association_unit':hypothesis_unit+' with declared '+encoding_cfg['mode']+' contrast'},'config':cfg}
    result['robustness']=_workflow_robustness(summary_rows,robustness_pools,robustness_config,inventory,selected_model,pattern_by_marker,robustness_memory)
    result['model_details']['probability_representation']='finite log Student tails and neg_log10_p retained through import, diagnostic selection and gene leads; binary64 underflow is not exact zero; existing estimable-only BH family retained'
    result['association_model']=selected_model;result['preprocessing']=structure;result['references']=REFS+MODEL_REFS
    result['association_encoding']=encoding_receipt;result['parameter_strategy']=parameter_strategy;result['references']+=ENCODING_REFS
    result['hypothesis_unit']=hypothesis_unit
    if pattern_receipt:
        result['hypothesis_units']=pattern_receipt;result['member_associations']=rows
        pattern_receipt['estimable_test_n']=len(norm['rows'])
        pattern_receipt['family_counts']=[{'trait':t,'model':mo,'test_n':sum(r['trait']==t and r['model']==mo for r in norm['rows'])} for t,mo in dict.fromkeys((r['trait'],r['model']) for r in norm['rows'])]
        result['references']+=pattern_receipt['references']
        (out/'pattern_membership.tsv').write_text(table_tsv([{'pattern_id':g['pattern_id'],'member_count':g['member_count'],**member} for g in pattern_receipt['groups'] for member in g['members']]),encoding='utf8')
        (out/'hypothesis_units.json').write_text(json.dumps(_plain(pattern_receipt),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
        (out/'unique_association_tests.tsv').write_text(table_tsv(norm['rows']),encoding='utf8')
    result['model_details']['dense_cohort_workspace']=cohort_budget
    result['model_details']['model_context_cache']={'budget_bytes':MODEL_CONTEXT_CACHE_BYTES,'entry_limit':64,'scope':'Reusable contexts; the current scan fit is retained separately and reused for an adjacent identical sample mask.'}
    result['model_details']['association_unit']=hypothesis_unit+' with declared '+encoding_cfg['mode']+' contrast; haplotype matrices use the aligned matrix workflow'
    result['model_details']['covariates']['design_scaling']='Nonconstant covariates and PCs are standardized; the marker uses the declared '+encoding_cfg['mode']+' contrast without rescaling.'
    parameter_strategy['resolved']['structure']=structure_config
    parameter_strategy['resolved']['variance_fit']=variance_cfg
    parameter_strategy['resolved']['association_model']=selected_model
    cfg['structure']=structure_config
    if selected_model!='MLM':cfg.pop('variance_fit',None)
    parameter_strategy['actual']={'pc_count':structure.get('pca',{}).get('pc_count',0),'kinship_source':structure_config['kinship_mode'],'model_selection':'explicit user choice or legacy availability-of-K rule; no association-significance optimization'}
    result['association_quality']=association_quality;result['loco']=loco_receipt;result['references']+=QUALITY_REFS if use_loco else QUALITY_REFS[:1]
    result['sample_identity']=identity_review
    result['references']+=identity_review['references']
    diagnostic_dir=out/'diagnostics';diagnostic_dir.mkdir(exist_ok=True)
    summaries=list(null_summaries.values());(diagnostic_dir/'null_model_cohorts.tsv').write_text(table_tsv(summaries),encoding='utf8')
    path_rows=[{'context_id':r['context_id'],'trait':r['trait'],**p} for r in null_paths for p in r['curve']]
    (diagnostic_dir/'variance_parameter_paths.tsv').write_text(table_tsv(path_rows),encoding='utf8')
    included_set=set(sample_ids)
    alignment_rows=[{'sample_id':s,'in_genotype':s in geno['sample_ids'],'in_phenotype':s in phenidx,'missing_covariate_row':s in covariate_missing,'included_after_alignment':s in included_set} for s in dict.fromkeys(geno['sample_ids']+list(phenidx))]
    (diagnostic_dir/'sample_alignment.tsv').write_text(table_tsv(alignment_rows),encoding='utf8')
    effect_fields=['marker_id','trait','model','effect_allele','other_allele','dosage_coding','association_encoding','beta_interpretation','hypothesis_unit','independent_test_id','pattern_id','member_count','effect_allele_frequency','predictor_observed_mean','contrast_positive_n','contrast_zero_n','beta','se','test_statistic','residual_df','p_value','neg_log10_p','log_p_value','p_value_status','p_value_scientific','p_reference','n','n_observed_genotype','dosage_imputed_n','h2_null','variance_boundary','null_context_id','kinship_excluded_chromosome']
    (diagnostic_dir/'association_details.tsv').write_text(table_tsv([{k:r.get(k) for k in effect_fields} for r in rows]),encoding='utf8')
    result['analysis_diagnostics']={'schema':'oryvia.gwas_diagnostics.v1','source_model':selected_model,'pc_parameter_path':structure.get('pca',{}).get('parameter_path',[]),'variance_settings':variance_cfg,
       'null_context_count':len(summaries),'null_context_preview':summaries[:128],'null_paths':null_paths,'path_export_limit':128,'path_omitted_count':max(0,len([s for s in summaries if s['method']=='null_REML'])-len(null_paths)),
       'null_context_summary_complete':True,'sample_alignment_counts':{'genotype':len(geno['sample_ids']),'phenotype':len(phenidx),'aligned':len(sample_ids),'missing_covariate_rows':len(covariate_missing)},
       'design':{'sample_n':len(sample_ids),'rank':int(np.linalg.matrix_rank(D)),'columns':meta['model_design_columns'],'condition_number':float(np.linalg.cond(D)),'constant_covariates_removed':dropped},
       'effect_coding':{'dosage':'0/1/2 copies of the reported effect allele (continuous dosages supported)','beta_unit':'phenotype unit per additional effect-allele copy','vcf_counted_allele':'ALT','dosage_matrix_counted_allele':'explicit map effect_allele','allele_frequency_scope':'observed genotype values in the association cohort'},
       'selection_policy':'PC recommendation uses genotype spectrum only. MLM variance uses null REML only. P values, hit counts and candidate ranks are not optimization targets. Correlated model outputs are not independent votes.',
       'files':['diagnostics/null_model_cohorts.tsv','diagnostics/variance_parameter_paths.tsv','diagnostics/sample_alignment.tsv','diagnostics/association_details.tsv'],'references':DIAGNOSTIC_REFERENCES}
    result['analysis_diagnostics']['files'].append('diagnostics/analysis_diagnostics.json')
    result['analysis_diagnostics']['effect_coding'].update(dosage=encoding_receipt['dosage_coding'],beta_unit=encoding_receipt['beta_interpretation'],allele_frequency_scope='original diploid allele dosage in the association cohort, before contrast encoding')
    result['analysis_diagnostics']['parameter_strategy']=parameter_strategy
    result['analysis_diagnostics']['association_encoding']=encoding_receipt
    result['analysis_diagnostics']['hypothesis_unit']=hypothesis_unit
    for filename,value in [('association_encoding.json',encoding_receipt),('parameter_strategy.json',parameter_strategy)]:
        (diagnostic_dir/filename).write_text(json.dumps(_plain(value),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
        result['analysis_diagnostics']['files'].append('diagnostics/'+filename)
    result['analysis_diagnostics']['loco']=loco_receipt;result['analysis_diagnostics']['association_quality']=association_quality
    result['analysis_diagnostics']['sample_identity']={k:identity_review.get(k) for k in ('status','sample_n','marker_n','exact_profile_group_n','samples_in_exact_groups','pairwise')}
    result['analysis_diagnostics']['files'].extend('sample_identity/'+name for name in identity_review['files'])
    residual_export=residual_diagnostics.write(diagnostic_dir/'residuals',selected_model,observed_contexts=len(summaries))
    residual_export['directory']='diagnostics/residuals'
    result['analysis_diagnostics']['residual_diagnostics']=residual_export
    result['analysis_diagnostics']['files'].extend('diagnostics/residuals/'+name for name in residual_export['files'])
    (diagnostic_dir/'analysis_diagnostics.json').write_text(json.dumps(_plain(result['analysis_diagnostics']),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    result['references']+=DIAGNOSTIC_REFERENCES
    result['assembly_review']=assembly_review
    if original_assembly_review:
        result['original_assembly_review']=original_assembly_review;result['conversion_reference']=conversion_reference
    result['module_status']={m:'complete' for m in modules}
    result['references']+=assembly_review['references']
    result['trait_exclusions']=trait_exclusions
    if study_result:
        result['study_design']=study_result;result['references']+=study_result['references']
    result['model_details']['trait_analysis']='separate per-trait scans; no joint multivariate GWAS'
    if farmcpu_runs:
        result['farmcpu_runs']=farmcpu_runs
        result['model_details'].update(p_value='native rMVP FarmCPU output including pseudo-QTN substitution; not recomputed from beta/SE',missingness='phenotype-complete cohort; within-trait mean dosage imputation for FarmCPU',effect_scope='conditional effect after data-adaptive pseudo-QTN selection; EB layer conditions on reported effect and SE')
    result['genotype_qc']=genotype_qc
    if reference_packages:
        from ncbi_reference import REFERENCES as NCBI_REFS
        result['reference_packages']=reference_packages
        result['original_input_inventory']=[{**s,**classify_source(s['path'])} for s in original_sources]
        result['references']+=NCBI_REFS
    (out/'association_results.tsv').write_text(table_tsv(rows),encoding='utf8');(out/'excluded_associations.tsv').write_text(table_tsv(exclusions),encoding='utf8')
    posterior=None
    if 'posterior' in modules:
        estimable_traits={r['trait'] for r in rows}
        deltas={t:setting['delta'] for t,setting in trait_settings.items() if t in estimable_traits and 'delta' in setting}
        posterior=run_summary_posterior(norm,out/'posterior',{'credible_mass':float(cfg.get('credible_mass',.9)),'delta':float(cfg.get('delta',0)),'delta_by_trait':deltas});result['posterior']=posterior
    plots=[m for m in modules if m in ('manhattan','qq','volcano')]
    if plots:
        from standard_gwas_figures import render_gwas_figures
        result['figures']=render_gwas_figures(norm,{'plots':plots,'locale':cfg.get('locale','en'),'full_universe_confirmed':True},out/'figures')
    if 'genes' in modules and not assembly_review['can_annotate']:
        result['module_status']['genes']='awaiting_reference_confirmation'
        result['annotation_status']={'status':assembly_review['status'],'message':'Association completed. Confirm compatible reference metadata before candidate-gene annotation.','issues':assembly_review['issues']}
        result['regions']=[];result['candidate_genes']=[]
    if 'genes' in modules and assembly_review['can_annotate']:
        mode=cfg.get('lead_rule','bh');alpha=float(cfg.get('alpha',.05));lead_ids=cfg.get('lead_markers') or []
        if not 0<alpha<1:raise ValueError('alpha must be between 0 and 1')
        if mode=='bh':
            selectedrows=[r for r in norm['rows'] if _passes_bh(r,alpha)]
            selectedrows=sorted(selectedrows,key=_association_order)
        elif mode=='manual':
            if not lead_ids:raise ValueError('Choose at least one lead marker')
            if not isinstance(lead_ids,list) or len(set(lead_ids))!=len(lead_ids):raise ValueError('Lead markers must be a list of unique IDs')
            valid_leads={r['marker_id'] for r in norm['rows']}|({member['marker_id'] for r in norm['rows'] for member in r.get('members') or []} if hypothesis_unit=='pattern' else set())
            unknown=set(lead_ids)-valid_leads
            if unknown:raise ValueError('Lead marker has no estimable association: '+', '.join(sorted(unknown)))
            selectedrows=[r for r in norm['rows'] if r['marker_id'] in lead_ids or hypothesis_unit=='pattern' and any(m['marker_id'] in lead_ids for m in r.get('members') or [])]
        else:raise ValueError('Lead rule must be bh or manual')
        if hypothesis_unit=='pattern':
            selectedrows=[{**r,**member,'pattern_id':r['marker_id'],'independent_test_id':r['independent_test_id'],'display_role':'member_coordinate_alias'} for r in selectedrows for member in r['members'] if mode!='manual' or r['marker_id'] in lead_ids or member['marker_id'] in lead_ids]
        if len(selectedrows)>50:raise ValueError('More than 50 marker–trait leads; select a reviewed lead list or a tighter documented threshold')
        result['lead_rule']={'mode':mode,'alpha':alpha,'hypothesis_unit':hypothesis_unit,'scope':'BH on unique '+hypothesis_unit+' tests within each trait/model; each source-member lead retains its own association cohort and original dosage LD; member aliases do not count as independent tests; annotation is positional evidence'};result['regions']=[];genes=[]
        variant_index={v['marker_id']:i for i,v in enumerate(geno['variants'])}
        for k,association in enumerate(selectedrows):
            marker=association['marker_id'];trait=association['trait'];j=variant_index[marker]
            cohort=[s for i,s in enumerate(sample_ids) if np.isfinite(trait_vectors[trait][i]) and (selected_model=='FarmCPU' or np.isfinite(X[i,j]))]
            region=analyze_region(sources,{**cfg.get('region',{}),'mode':'ld','lead_marker':marker,'dosage_field':cfg.get('dosage_field','GT'),'vcf_filter_policy':filter_policy,'autosome_count':cfg.get('autosome_count',cfg.get('region',{}).get('autosome_count')),'sample_ids':cohort,'eligible_marker_ids':[v['marker_id'] for v in geno['variants']]},out/'regions'/f'{k+1:03d}',reference_audit=assembly_review)
            region['lead_association']={key:association.get(key) for key in ('marker_id','trait','model','beta','se','p_value','neg_log10_p','log_p_value','p_value_status','p_value_scientific','input_subset_bh_q','input_subset_bh_neg_log10_q','n','effect_allele','effect_unit','pattern_id','independent_test_id','hypothesis_unit','association_encoding','display_role')}
            region['ld_input_encoding']='original diploid dosage; '+encoding_cfg['mode']+' association contrast is not used as the LD input'
            (out/'regions'/f'{k+1:03d}'/'region_result.json').write_text(json.dumps(_plain(region),ensure_ascii=False,allow_nan=False),encoding='utf8')
            result['regions'].append(region)
            genes.extend({'lead_marker':marker,'trait':trait,'association_n':association['n'],'pattern_id':association.get('pattern_id'),'independent_test_id':association.get('independent_test_id'),**g} for g in region.get('genes',[]))
        result['candidate_genes']=genes;(out/'candidate_genes.tsv').write_text(table_tsv(genes),encoding='utf8')
    (out/'methods_references.json').write_text(json.dumps(result['references'],indent=2),encoding='utf8')
    if supplement_cfg:
        from workflow_supplement import calculate as calculate_supplement
        result['supplementary']=calculate_supplement(result,supplement_cfg,out/'supplementary')
    from eb_power_sensitivity import build_report as likelihood_power_report
    posterior=result.get('posterior') or {}
    result['robustness']['likelihood_power']=likelihood_power_report(posterior.get('rows',[]),posterior.get('priors',[]),robustness_config,
        remaining_work=max(0,robustness_config['max_total_work']-result['robustness']['summary']['work_completed']))
    result['robustness']['summary']['combined_work_estimate']=result['robustness']['summary']['work_completed']+result['robustness']['likelihood_power']['work_budget']['used_estimate']
    result['robustness']['budget']['combined_work_estimate']=result['robustness']['summary']['combined_work_estimate']
    from association_robustness import write_outputs as write_robustness
    result['robustness']['directory']='robustness'
    result['robustness']=write_robustness(result['robustness'],out/'robustness')
    return _plain(result)
