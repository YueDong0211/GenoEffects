"""Create a new aligned response dataset from a completed environment run."""
from __future__ import annotations
import copy, hashlib, json, secrets
from pathlib import Path
import numpy as np

def genetic_digest(data):
    def clean(v):
        if isinstance(v,np.ndarray):return clean(v.tolist())
        if isinstance(v,np.generic):return clean(v.item())
        if isinstance(v,dict):return {str(k):clean(x) for k,x in v.items()}
        if isinstance(v,(list,tuple)):return [clean(x) for x in v]
        if isinstance(v,float) and not np.isfinite(v):return None
        return v
    fields=('sample_ids','hap_names','X','C','covariate_names','K','groups','annotations','encoding')
    body={key:clean(data.get(key)) for key in fields}
    return hashlib.sha256(json.dumps(body,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf8')).hexdigest()

def continue_saved(here, run_id, datasets):
    from workstation_extensions import safe_id, prepare_environment_request
    from environment_structure import analyze_environment_structure
    root=(Path(here)/'workspace_data'/'environment-structure').resolve()
    folder=root/safe_id(run_id)
    if not folder.is_dir() or folder.is_symlink() or folder.resolve().parent!=root:
        raise ValueError('Unknown completed environmental-response analysis')
    def read(name):
        p=folder/name
        if p.is_symlink() or not p.is_file() or p.stat().st_size>64*1024**2 or not p.resolve().is_relative_to(folder.resolve()):raise ValueError('Environmental-response source is unavailable')
        return json.loads(p.read_text(encoding='utf8'))
    if read('status.json').get('status')!='complete':raise ValueError('Choose a completed environmental-response analysis')
    source=read('source.json');original=read('input.json');result=read('result.json')
    if source.get('kind')!='aligned_phenotype_dataset' or not source.get('dataset_id'):
        raise ValueError('Direct continuation requires original aligned genotype and phenotype data')
    parent=datasets.get(source['dataset_id'])
    if parent is None:raise ValueError('Reopen the original matrix source before continuing this result')
    from study_sources import _ids, _shape
    covariate_names=_ids(parent.get('covariate_names',[]),'Source covariate IDs',True)
    covariates=parent.get('C')
    if covariates is None:
        if covariate_names:raise ValueError('Source covariate names have no corresponding original matrix')
        covariates=[[] for _ in parent['sample_ids']]
    _shape(covariates,len(parent['sample_ids']),len(covariate_names),'Source covariates')
    if not source.get('genetic_state_sha256') or source['genetic_state_sha256']!=genetic_digest(parent):
        raise ValueError('The genetic source snapshot is unavailable or changed; rerun the environmental analysis from the original matrices')
    prepared=prepare_environment_request({'dataset_id':source['dataset_id'],'environment_metadata':original['environment_metadata'],'config':original['config']},datasets)
    for key in ('sample_ids_sha256','selected_matrix_sha256','selected_columns_sha256','source_hashes'):
        if prepared.resolved_source.get(key)!=source.get(key):raise ValueError('The original environmental-response source changed')
    filehash=hashlib.sha256((folder/'input.json').read_bytes()).hexdigest()
    if filehash!=source.get('resolved_input_sha256'):raise ValueError('Environmental-response replay input changed')
    replay=analyze_environment_structure(original['matrix'],original['sample_ids'],original['environment_metadata'],original['config'])
    if replay['sample_metrics']!=result.get('sample_metrics') or replay['source_sha256']!=result.get('source_sha256'):
        raise ValueError('Environmental-response result does not match its saved observations')
    samples=replay['sample_ids'];indices=[parent['sample_ids'].index(s) for s in samples]
    definitions=replay['response_phenotypes']['columns'];traits=[r['column'] for r in definitions]
    Y=[[row[r['metric']] for r in definitions] for row in replay['sample_metrics']]
    new=copy.deepcopy(parent)
    new.update(sample_ids=samples,trait_names=traits,Y=Y,
               X=[copy.deepcopy(parent['X'][i]) for i in indices],
               C=[copy.deepcopy(covariates[i]) for i in indices],
               covariate_names=copy.deepcopy(covariate_names))
    if parent.get('K') is not None:new['K']=np.asarray(parent['K'])[np.ix_(indices,indices)].tolist()
    if parent.get('groups') is not None:new['groups']=[copy.deepcopy(parent['groups'][i]) for i in indices]
    new['source_hashes']=copy.deepcopy(parent.get('source_hashes',{}))
    new['source_hashes']['environment_response_input']=filehash
    new['source_hashes']['environment_response_result']=hashlib.sha256((folder/'result.json').read_bytes()).hexdigest()
    new['input_report']={**copy.deepcopy(parent.get('input_report',{})),
                         'derived_response':{'source_run_id':run_id,'original_dataset_id':source['dataset_id'],
                          'definitions':definitions,'conditions':replay['environment_ids'],
                          'excluded_sample_ids':[r['sample_id'] for r in replay['excluded_samples']],
                          'trait_direction':'Choose explicitly before association; stability does not imply breeding desirability.'}}
    report=new['input_report']
    report['matrix_dimensions']={'Y':[len(samples),len(traits)],'X':[len(samples),len(new['hap_names'])],'C':[len(samples),len(new.get('covariate_names',[]))]}
    report['alignment']={**report.get('alignment',{}),'retained_sample_ids':list(samples),'retained_n':len(samples)}
    report['missing_counts']={'phenotype':sum(v is None for row in Y for v in row),
                              'haplotype':sum(v is None for row in new['X'] for v in row),
                              'covariates':sum(v is None for row in new['C'] for v in row)}
    key=secrets.token_hex(8);datasets[key]=new
    return key,new
