"""Authenticated workstation adapters, immutable jobs and bounded chunk uploads."""
from __future__ import annotations
import base64, hashlib, json, mimetypes, secrets, shutil, threading, time, zipfile, math, re
from pathlib import Path
from datetime import datetime, timezone

HERE=Path(__file__).resolve().parent
ROOT=HERE/'workspace_data'
LOCK=threading.RLock()
POOL=None
DATASET_STORE={}
REFERENCE_LIBRARY=None
CAPABILITY_CACHE={'time':0,'data':None}
CAPABILITY_LOCK=threading.Lock()

def _probe_runtime_capabilities():
    from mash_bridge import availability
    from gwas_models import rmvp_status
    from platform_runtime import platform_info
    from cause_mr import availability as cause_availability
    return {'mashr':availability(),'farmcpu':rmvp_status(),'cause':cause_availability(HERE),'platform':platform_info()}

def runtime_capabilities():
    """Single-flight runtime probes never hold the upload/status file lock."""
    with CAPABILITY_LOCK:
        if CAPABILITY_CACHE['data'] is None or time.monotonic()-CAPABILITY_CACHE['time']>30:
            data=_probe_runtime_capabilities()
            CAPABILITY_CACHE.update(time=time.monotonic(),data=data)
        return CAPABILITY_CACHE['data']
def configure(pool,datasets=None):
    global POOL,DATASET_STORE,REFERENCE_LIBRARY
    POOL=pool;DATASET_STORE=datasets if datasets is not None else {};ROOT.mkdir(exist_ok=True)
    from reference_library import ReferenceLibrary
    if REFERENCE_LIBRARY is None or REFERENCE_LIBRARY.root != (ROOT/'reference_library').resolve():
        REFERENCE_LIBRARY=ReferenceLibrary(ROOT/'reference_library',ROOT/'uploads')
def ident():return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+secrets.token_hex(4)
def safe_id(value):
    value=str(value)
    if not value or not value.replace('_','').isalnum() or len(value)>100:raise ValueError('Invalid record ID')
    return value

def project_name(value):
    """Validate display metadata; names never select a directory or dataset."""
    if value is None:return ''
    if not isinstance(value,str) or len(value)>120 or any(ord(c)<32 or ord(c)==127 for c in value):
        raise ValueError('Use a project name of up to 120 characters without control characters')
    return value.strip()
def folder(kind,key):return ROOT/kind/safe_id(key)
def safe_name(name):
    name=str(name)
    if not name or name!=name.rstrip(' .') or Path(name).name!=name or any(c in name for c in ':\\/<>|?*') or any(ord(c)<32 for c in name) or len(name)>180 or name.lower() in ('meta.json','meta.tmp','data') or re.match(r'^(con|prn|aux|nul|com[0-9]|lpt[0-9])(?:\.|$)',name,re.I):raise ValueError('Unsupported file name; use a plain descriptive file name')
    return name
def json_save(path,data):
    def clean(x):
        if hasattr(x,'tolist'):return clean(x.tolist())
        if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
        if isinstance(x,(list,tuple)):return [clean(v) for v in x]
        if isinstance(x,float) and not math.isfinite(x):return None
        if isinstance(x,Path):return str(x)
        return x
    with LOCK:
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(clean(data),ensure_ascii=False,allow_nan=False),encoding='utf8')
        for attempt in range(20):
            try:tmp.replace(path);break
            except PermissionError:
                if attempt==19:raise
                time.sleep(.015*(attempt+1))
def read(path):
    with LOCK:
        for attempt in range(20):
            try:return json.loads(path.read_text(encoding='utf8'))
            except PermissionError:
                if attempt==19:raise
                time.sleep(.015*(attempt+1))
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
    return h.hexdigest()
def sources(files,dest):
    if not isinstance(files,list) or len(files)>30:raise ValueError('Supply up to 30 input files')
    dest.mkdir(parents=True,exist_ok=True);seen=set();out=[]
    for f in files:
        name=safe_name(f.get('name') or f.get('filename') or 'input.txt')
        if name.casefold() in seen:raise ValueError('Use unique plain file names')
        seen.add(name.casefold());path=dest/name
        if f.get('upload_id'):
            src=folder('uploads',f['upload_id']);meta=read(src/'meta.json')
            if meta.get('status')!='complete' or meta['name']!=name:raise ValueError('Upload not finalized or file name mismatch')
            shutil.copyfile(src/meta['name'],path)
        elif 'base64' in f or 'data_base64' in f:path.write_bytes(base64.b64decode(f.get('base64',f.get('data_base64')),validate=True))
        elif 'text' in f:path.write_text(str(f['text']),encoding='utf8')
        else:raise ValueError('Input file contents required')
        record={'name':name,'path':str(path),'size':path.stat().st_size,'sha256':digest(path),'role':f.get('role'),'kind':f.get('kind')}
        if f.get('upload_id') and meta.get('normalization'):
            record['normalization']=meta['normalization']
            origin=folder('uploads',meta['normalization']['original_upload_id']);ometa=read(origin/'meta.json')
            original=origin/ometa['name']
            if digest(original)!=meta['normalization']['source']['sha256']:raise ValueError('Original spreadsheet hash changed')
            saved=dest/'original_tables'/f['upload_id']/ometa['name'];saved.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(original,saved);record['original_table']=str(saved)
        out.append(record)
    return out
def bundle(dest):
    target=dest/'bundle.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in dest.rglob('*'):
            if p.is_file() and p!=target and not (p.parent==dest and p.name in ('status.tmp','result.tmp','completion_receipt.tmp')):
                if p==dest/'status.json' and (dest/'completion_receipt.json').exists():z.writestr('status.json',json.dumps({**read(p),'status':read(dest/'completion_receipt.json').get('analysis_status','complete'),'result_available':True},ensure_ascii=False))
                else:z.write(p,p.relative_to(dest).as_posix())
    return target
def send_download(handler,path,filename):
    path=Path(path)
    handler.send_response(200)
    handler.send_header('Content-Type',mimetypes.guess_type(path.name)[0] or 'application/octet-stream')
    handler.send_header('Content-Length',str(path.stat().st_size))
    handler.send_header('Content-Disposition','attachment; filename="'+safe_name(filename)+'"')
    handler.send_header('X-Content-Type-Options','nosniff');handler.send_header('Cache-Control','no-store')
    handler.end_headers()
    try:
        with path.open('rb') as src:shutil.copyfileobj(src,handler.wfile,128*1024)
    except (BrokenPipeError,ConnectionResetError,ConnectionAbortedError):pass
def job(kind,fn,payload):
    label=project_name(payload.get('name'))
    key=ident();dest=folder(kind,key);dest.mkdir(parents=True)
    state={'id':key,'status':'queued','created_at':datetime.now(timezone.utc).isoformat(),'status_url':f'/api/{kind}-status/{key}','result_url':f'/api/{kind}-result/{key}'}
    if label:state.update(name=label,project_name=label)
    json_save(dest/'status.json',state)
    def work():
        try:
            json_save(dest/'status.json',{**state,'status':'running'})
            result=fn(dest,payload);result.update(id=key,download_url=f'/api/{kind}-download/{key}')
            if label:result['project_name']=label
            robustness_receipt=None
            if kind=='workflow' and isinstance(result.get('robustness'),dict):
                result['robustness']['source'].update(workflow_id=key,**({'project_name':label} if label else {}))
                result['robustness']['directory']='robustness'
                json_save(dest/'analysis'/'robustness'/'robustness.json',result['robustness'])
                robustness_receipt={name:result['robustness'].get(name) for name in ('schema','source','scope','summary','files')}
                robustness_receipt['directory']='analysis/robustness'
            outcome=result.get('execution_status','complete')
            if outcome not in ('complete','partial','failed'):raise ValueError('Invalid final execution status')
            json_save(dest/'result.json',result)
            json_save(dest/'completion_receipt.json',{'id':key,'analysis_status':outcome,'created_at':datetime.now(timezone.utc).isoformat(),**({'project_name':label} if label else {}),**({'robustness':robustness_receipt} if robustness_receipt else {})})
            bundle(dest);json_save(dest/'status.json',{**state,'status':outcome,'result_available':True})
        except Exception as e:json_save(dest/'status.json',{**state,'status':'failed','error':str(e)})
    POOL.submit(work);return state
def run_posterior(dest,payload):
    from gwas_adapter import run_summary_posterior
    original=read(folder('gwas-import',payload['import_id'])/'normalized_gwas.json')
    json_save(dest/'source.json',{'import_id':payload['import_id'],'sha256':original['provenance']['source_sha256']})
    json_save(dest/'normalized_source.json',original)
    return {**run_summary_posterior(original,dest/'posterior',payload.get('config')),'import_id':payload['import_id']}

def run_method_library(dest,payload):
    from method_library_service import execute_method
    return execute_method(dest,payload,HERE)

def saved_method_replay(kind,key):
    """Read a bounded, completed local GxE request without copying inputs.

    This portable request retains verified local lineage in payload provenance.
    Resubmission is still supplied JSON, not a transfer of trusted ownership.
    No client-supplied filename or path participates in source selection.
    """
    import copy
    from historical_methods import digest as value_digest
    from method_library_service import MAX_REQUEST_BYTES,MAX_SAVED_BYTES,validate_request
    from saved_records import HISTORY_LOCK,history_metadata
    if kind!='method-library' or not isinstance(key,str) or not re.fullmatch(r'[A-Za-z0-9_]{1,100}',key):
        raise ValueError('Invalid saved method identity')
    def linked(path):return path.is_symlink() or getattr(path,'is_junction',lambda:False)()
    with HISTORY_LOCK,LOCK:
        root=Path(ROOT)
        if linked(root) or not root.is_dir():raise ValueError('Local workspace is unavailable')
        root=root.resolve();base=root/'method-library';dest=base/key;calculation=dest/'calculation'
        for path,parent in ((base,root),(dest,base),(calculation,dest)):
            if linked(path) or not path.is_dir() or path.resolve().parent!=parent.resolve():
                raise ValueError('Saved method input is missing or linked outside its directory')
        meta=history_metadata(root).get('records',{}).get(kind+'/'+key,{})
        if not isinstance(meta,dict):raise ValueError('Saved history metadata is invalid')
        if meta.get('deleted'):raise ValueError('Restore this analysis from the history recycle bin before continuing')
        def load(name,limit):
            path=dest/name
            if linked(path) or not path.is_file() or path.resolve().parent!=path.parent.resolve():
                raise ValueError('Saved method input or receipt is missing or linked')
            # Fixed nested locations were validated above; reject all replacements.
            if dest.resolve() not in path.resolve().parents:raise ValueError('Invalid saved input location')
            with path.open('rb') as stream:body=stream.read(limit+1)
            if len(body)>limit:raise ValueError('Saved method file exceeds its input limit')
            from numeric_json import loads as load_scientific_json
            data=load_scientific_json(body.decode('utf8'))
            if not isinstance(data,dict):raise ValueError('Saved method file must contain an object')
            return data,hashlib.sha256(body).hexdigest()
        state,_=load('status.json',1024**2)
        completion,_=load('completion_receipt.json',1024**2)
        if state.get('id')!=key or state.get('status') not in ('complete','partial') or state.get('result_available') is not True:
            raise ValueError('Choose a finished saved analysis with available results')
        if completion.get('id')!=key or completion.get('analysis_status')!=state['status']:
            raise ValueError('Saved completion receipt does not match this analysis')
        result,_=load('result.json',MAX_SAVED_BYTES)
        source,_=load('source_provenance.json',1024**2)
        replay,replay_hash=load('calculation/gxe_replay.json',MAX_REQUEST_BYTES)
        if result.get('id')!=key or result.get('method_id')!='gxe_mixed' or source.get('method_id')!='gxe_mixed':
            raise ValueError('Saved-input continuation currently supports GxE analyses only')
        if result.get('source_provenance')!=source or result.get('execution_status')!=state['status']:
            raise ValueError('Saved source receipt does not match the analysis result')
        if set(replay)!={'payload','config'} or not isinstance(replay['payload'],dict) or not isinstance(replay['config'],dict):
            raise ValueError('Saved GxE replay is not a complete portable input')
        payload=copy.deepcopy(replay['payload']);config=copy.deepcopy(replay['config'])
        input_hash=value_digest(payload);config_hash=value_digest(config)
        analysis=result.get('analysis',{})
        receipt=analysis.get('receipt') if isinstance(analysis,dict) else None
        if (not isinstance(analysis,dict) or analysis.get('method_id')!='gxe_mixed'
                or not isinstance(receipt,dict) or receipt.get('input_sha256')!=input_hash
                or source.get('input_sha256')!=input_hash or source.get('config_sha256')!=config_hash):
            raise ValueError('Saved input or configuration no longer matches the analysis receipts')
        if not isinstance(source.get('synthetic'),bool):raise ValueError('Saved synthetic-input provenance is missing')
        provenance=copy.deepcopy(payload.get('provenance',{}))
        if not isinstance(provenance,dict):raise ValueError('Saved input provenance is invalid')
        lineage={'kind':kind,'id':key,'method_id':'gxe_mixed',
                 'replay_file':'calculation/gxe_replay.json','replay_sha256':replay_hash,
                 'source_input_sha256':input_hash,'source_config_sha256':config_hash,
                 'source_provenance':copy.deepcopy(source)}
        # History names are editable display metadata, not scientific inputs.
        # Preserve the original project name separately when a record was renamed.
        def saved_label(record,field):
            if field not in record:return ''
            if not isinstance(record[field],str):raise ValueError('Saved analysis name must be text')
            return project_name(record[field])
        original_name=saved_label(result,'project_name')
        display_name=saved_label(meta,'name') or original_name
        if display_name:
            lineage.update(source_name=original_name or display_name,display_name=display_name)
        if 'oryvia_replay' in provenance:lineage['previous']=provenance['oryvia_replay']
        provenance['oryvia_replay']=lineage;payload['provenance']=provenance
        request={'method_id':'gxe_mixed','payload':payload,'config':config,'synthetic':source['synthetic']}
        validate_request(request)
        return request
def run_figures(dest,payload):
    from standard_gwas_figures import render_gwas_figures
    original=read(folder('gwas-import',payload['import_id'])/'normalized_gwas.json');cfg=payload.get('config',{})
    posterior=None
    if cfg.get('posterior_id'):
        posterior=read(folder('gwas-posterior',cfg['posterior_id'])/'result.json')
        if posterior.get('import_id')!=payload['import_id']:raise ValueError('Posterior belongs to another import')
    result=render_gwas_figures(original,cfg,dest/'render',source_receipt={'import_id':payload['import_id']},posterior=posterior)
    result['file_base_url']=f'/api/gwas-figures-file/{dest.name}/render/'
    result['file_url']=result['file_base_url']
    for page in result.get('pages',[]):page['urls']={k:result['file_base_url']+str(v).replace('\\','/') for k,v in page.get('files',{}).items()}
    return result
def run_region(dest,payload):
    from genomic_annotation import analyze_region
    src=sources(payload.get('files',[]),dest/'inputs')
    return analyze_region(src,payload.get('options',{}),dest/'analysis')

def run_phenotype_graph(dest,payload):
    from phenotype_graph import analyze
    options=dict(payload)
    if sum(bool(payload.get(k)) for k in ('upload_id','dataset_id','matrix'))!=1:raise ValueError('Choose one graph input source')
    if payload.get('upload_id'):
        origin=folder('uploads',payload['upload_id']);meta=read(origin/'meta.json')
        if meta.get('status')!='complete':raise ValueError('Upload not complete')
        from io_tables import _table,DEFAULT_MISSING
        src=sources([{'upload_id':payload['upload_id'],'name':meta['name'],'role':'phenotype'}],dest/'inputs')[0]
        header,rows,info=_table({'filename':meta['name'],'data_base64':base64.b64encode(Path(src['path']).read_bytes()).decode()},'graph input')
        options.update(row_ids=[r[0] for r in rows],trait_ids=header[1:],matrix=[[None if v in DEFAULT_MISSING else float(v) for v in r[1:]] for r in rows],source={'kind':'uploaded_trait_matrix','upload_id':payload['upload_id'],'file':src})
    elif payload.get('dataset_id'):
        data=DATASET_STORE[payload['dataset_id']]
        options.update(matrix=data['Y'],row_ids=data['sample_ids'],trait_ids=data['trait_names'],source={'kind':'aligned_phenotype_dataset','dataset_id':payload['dataset_id'],'sources':data.get('hashes',data.get('source_info',{}))})
    return analyze(options,dest/'analysis')
def run_crossdisciplinary(dest,payload):
    import gzip
    from crossdisciplinary_lab import run_crossdisciplinary as calculate,export_crossdisciplinary
    selected=[k for k in ('parent_run_id','workflow_id','posterior_id') if payload.get(k)]
    if len(selected)!=1:raise ValueError('Select exactly one saved posterior source')
    field=selected[0];key=safe_id(payload[field])
    if field=='parent_run_id':
        source=HERE/'runs'/key/'results.json.gz'
        original=json.loads(gzip.decompress(source.read_bytes()))
    else:
        source=folder('workflow' if field=='workflow_id' else 'gwas-posterior',key)/'result.json'
        original=read(source)
        posterior=original.get('posterior') if field=='workflow_id' else original
        if not isinstance(posterior,dict) or not (posterior.get('rows') or posterior.get('components')):raise ValueError('Saved posterior components required')
        # The source adapter retains outer workflow eligibility and the exact
        # posterior mixtures. Preserve source identity instead of relabelling it.
    receipt={field:key,'source_sha256':digest(source),'source_file':source.name,
             'source_relative_path':source.relative_to(HERE).as_posix(),
             'outer_schema':original.get('schema',original.get('schema_version')),
             'outer_run_id':original.get('run_id',original.get('id'))}
    result=calculate(original,payload.get('config',{}),receipt)
    export_crossdisciplinary(result,dest/'analysis',source_result=original);shutil.copyfile(source,dest/('source_'+source.name))
    return result
class _PreparedEnvironmentRequest(dict):
    """Server-owned snapshot; JSON clients cannot construct this type."""
    def __init__(self,payload,source):
        super().__init__(payload)
        self.resolved_source=source

def prepare_environment_request(payload,datasets):
    """Freeze selected aligned phenotype columns before queue submission."""
    import copy
    from environment_structure import MAX_CELLS,MAX_ENVIRONMENTS
    if not isinstance(payload,dict):raise ValueError('Environment request must be an object')
    allowed={'upload_id','dataset_id','matrix','sample_ids','environment_metadata','config','source'}
    if set(payload)-allowed:raise ValueError('Unknown environment request fields')
    modes=[k for k in ('upload_id','dataset_id','matrix') if k in payload]
    if len(modes)!=1:raise ValueError('Choose one uploaded, aligned or direct environment matrix')
    mode=modes[0]
    if mode!='matrix' and ('sample_ids' in payload or 'source' in payload):raise ValueError('Stored inputs use server-resolved sample IDs and source records')
    if mode=='upload_id' and (not isinstance(payload['upload_id'],str) or safe_id(payload['upload_id'])!=payload['upload_id']):raise ValueError('Invalid upload ID')
    if mode!='dataset_id':return copy.deepcopy(payload)
    key=payload['dataset_id']
    if not isinstance(key,str) or safe_id(key)!=key:raise ValueError('Invalid aligned dataset ID')
    data=datasets.get(key)
    if data is None:raise ValueError('Aligned dataset is no longer available; reopen or reimport the matrices')
    metadata=payload.get('environment_metadata')
    if not isinstance(metadata,list) or not 3<=len(metadata)<=MAX_ENVIRONMENTS or any(not isinstance(m,dict) for m in metadata):raise ValueError('Select 3 to 128 explicit environment columns')
    selected=[m.get('trait_id') for m in metadata]
    traits=data.get('trait_names',[]);sample_ids=data.get('sample_ids',[]);values=data.get('Y',[])
    if any(not isinstance(c,str) or c not in traits for c in selected) or len(set(selected))!=len(selected) or len(set(traits))!=len(traits):raise ValueError('Select unique existing phenotype columns by their original names')
    if len(sample_ids)*len(selected)>MAX_CELLS:raise ValueError('Environment analysis limit: 1,000,000 selected input cells')
    if len(values)!=len(sample_ids) or any(len(row)!=len(traits) for row in values):raise ValueError('Aligned phenotype dimensions do not match sample and trait identifiers')
    indices=[traits.index(c) for c in selected]
    frozen=copy.deepcopy({'sample_ids':sample_ids,'matrix':[[row[i] for i in indices] for row in values],
                          'environment_metadata':metadata,'config':payload.get('config',{})})
    def content_hash(value):
        return hashlib.sha256(json.dumps(value,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf8')).hexdigest()
    source={'kind':'aligned_phenotype_dataset','dataset_id':key,'selected_columns':selected,
            'source_hashes':copy.deepcopy(data.get('source_hashes',{})),
            'sample_ids_sha256':content_hash(frozen['sample_ids']),
            'selected_columns_sha256':content_hash(selected),
            'selected_matrix_sha256':content_hash({'sample_ids':frozen['sample_ids'],'trait_ids':selected,'matrix':frozen['matrix']}),
            'selected_column_count':len(selected),'aligned_sample_count':len(sample_ids)}
    from environment_continue import genetic_digest
    source['genetic_state_sha256']=genetic_digest(data)
    return _PreparedEnvironmentRequest(frozen,source)

def run_environment_structure(dest,payload):
    from environment_structure import analyze_environment_structure
    if not isinstance(payload,_PreparedEnvironmentRequest):payload=prepare_environment_request(payload,DATASET_STORE)
    metadata=payload.get('environment_metadata',[])
    if payload.get('upload_id'):
        from io_tables import _table,DEFAULT_MISSING
        key=safe_id(payload['upload_id']);origin=folder('uploads',key);meta=read(origin/'meta.json')
        src=sources([{'upload_id':key,'name':meta['name'],'role':'phenotype'}],dest/'inputs')[0]
        header,rows,info=_table({'filename':meta['name'],'data_base64':base64.b64encode(Path(src['path']).read_bytes()).decode()},'environment matrix')
        selected=[m['trait_id'] for m in metadata]
        if len(set(selected))!=len(selected) or any(c not in header[1:] for c in selected):raise ValueError('Select unique existing numeric columns by their original names')
        indices=[header.index(c) for c in selected]
        matrix=[[None if r[i] in DEFAULT_MISSING else float(r[i]) for i in indices] for r in rows];sample_ids=[r[0] for r in rows]
        json_save(dest/'source.json',{'kind':'uploaded_phenotype_matrix','upload_id':key,'source':src,'selected_columns':selected})
    else:
        matrix=payload['matrix'];sample_ids=payload.get('sample_ids',[])
        source=payload.resolved_source if isinstance(payload,_PreparedEnvironmentRequest) else {'kind':'direct_matrix','declared_metadata':payload.get('source',{})}
        json_save(dest/'source.json',source)
    json_save(dest/'input.json',{'matrix':matrix,'sample_ids':sample_ids,'environment_metadata':metadata,'config':payload.get('config',{})})
    result=analyze_environment_structure(matrix,sample_ids,metadata,payload.get('config',{}),dest/'analysis')
    if (dest/'source.json').exists():result['source']=read(dest/'source.json')
    result['source']['resolved_input_sha256']=digest(dest/'input.json')
    json_save(dest/'source.json',result['source'])
    result['response_phenotypes']['source']=result['source']
    json_save(dest/'analysis'/'response_phenotypes_metadata.json',result['response_phenotypes'])
    result['response_phenotypes']['table_url']=f'/api/environment-structure-file/{dest.name}/analysis/response_phenotypes.tsv'
    result['response_phenotypes']['metadata_url']=f'/api/environment-structure-file/{dest.name}/analysis/response_phenotypes_metadata.json'
    json_save(dest/'analysis'/'environment_structure.json',result)
    return result
def run_read_mapping(dest,payload):
    from read_mapping import run_mapping
    inputs=[]
    for f in payload.get('files',[]):
        key=safe_id(f['upload_id']);origin=folder('uploads',key);meta=read(origin/'meta.json')
        if meta.get('status')!='complete':raise ValueError('Upload not complete')
        inputs.append({'name':meta['name'],'path':str(origin/meta['name']),'size':meta['size'],'sha256':meta['sha256'],'upload_id':key,'role':f['role']})
    cfg=dict(payload.get('config',{}))
    if payload.get('reference_id'):
        if any(f['role']=='reference' for f in inputs):raise ValueError('Choose a local-library reference or an uploaded FASTA')
        source=REFERENCE_LIBRARY.resolve_mapping_reference(payload['reference_id'],dest/'reference')
        source['role']='reference';inputs.append(source)
        if cfg.get('assembly_id') and cfg['assembly_id']!=source['assembly_id']:raise ValueError('Declared assembly does not match selected reference version')
        cfg['assembly_id']=source['assembly_id']
    return run_mapping(inputs,cfg,dest)
def run_pipeline(dest,payload):
    from generic_workflow import run_workflow
    src=sources(payload.get('files',[]),dest/'inputs')
    result=run_workflow(src,payload.get('config',{}),dest/'analysis')
    label=project_name(payload.get('name'))
    if label:
        result['project_name']=label
        json_save(dest/'project.json',{'schema':'oryvia.project.v1','name':label,'input_files':[{'name':s['name'],'sha256':s['sha256'],'role':s['role']} for s in src]})
    # Retain input identity for downstream phenotype tools. A changed upload
    # selection in the browser must not silently replace this analysis source.
    result['continuation_inputs']=[{'upload_id':f['upload_id'],'name':s['name'],'role':s['role'],'sha256':s['sha256']}
                                  for f,s in zip(payload.get('files',[]),src) if f.get('upload_id')]
    return publish_pipeline_result(dest,result)

def publish_pipeline_result(dest,result):
    # Publish normalized association as its own immutable import for plotting.
    if result.get('normalized'):
        from gwas_adapter import write_import
        label=project_name(result.get('project_name'))
        identity={'workflow_id':dest.name,**({'project_name':label} if label else {})}
        display={'name':label} if label else {}
        result['normalized'].update(identity)
        key=ident();target=folder('gwas-import',key);write_import(result['normalized'],target)
        result['import_id']=key;result['normalized']['id']=key
        result['normalized']['download_url']='/api/gwas-download/'+key
        json_save(target/'normalized_gwas.json',result['normalized'])
        json_save(target/'source.json',{**identity,'source_sha256':result['normalized']['provenance']['source_sha256']})
        json_save(target/'status.json',{'id':key,'status':'complete',**identity,**display})
        json_save(target/'completion_receipt.json',{'id':key,'analysis_status':'complete',**identity})
        bundle(target)
        if result.get('posterior'):
            postkey=ident();postdir=folder('gwas-posterior',postkey)
            result['posterior'].update(id=postkey,import_id=key,download_url=f'/api/gwas-posterior-download/{postkey}',**identity)
            json_save(postdir/'normalized_source.json',result['normalized'])
            json_save(postdir/'source.json',{**identity,'import_id':key,'source_sha256':result['normalized']['provenance']['source_sha256']})
            json_save(postdir/'result.json',result['posterior'])
            json_save(postdir/'status.json',{'id':postkey,'status':'complete',**identity,**display})
            json_save(postdir/'completion_receipt.json',{'id':postkey,'analysis_status':'complete',**identity})
            bundle(postdir)
    return result

def workflow_preflight(payload):
    """Read registered inputs with the same assembly policy as an executed run."""
    from generic_workflow import reference_audit_sources,tools_status
    from genomic_annotation import classify_source
    from ncbi_reference import expand_reference_sources
    from assembly_audit import audit_reference_assembly
    files=payload.get('files',[]);cfg=payload.get('config',{})
    if not isinstance(files,list) or len(files)>30:raise ValueError('Supply up to 30 registered inputs')
    src=[]
    for f in files:
        key=safe_id(f['upload_id']);dest=folder('uploads',key);meta=read(dest/'meta.json')
        if meta.get('status')!='complete' or meta['name']!=f.get('name',f.get('filename')):raise ValueError('Upload not finalized or name mismatch')
        src.append({'name':meta['name'],'path':str(dest/meta['name']),'sha256':meta['sha256'],'size':meta['size'],'role':f.get('role'),'kind':f.get('kind')})
    # The run stores the same basenames as its source identifiers.
    key=hashlib.sha256(json.dumps({'sources':[(s['name'],s['sha256']) for s in src],'assembly':cfg.get('assembly_id')},sort_keys=True).encode()).hexdigest()[:24]
    expanded,packages=expand_reference_sources(src,ROOT/'reference_preflight'/key,cfg.get('assembly_id'))
    inventory=[]
    for source in expanded:
        item={**source,**classify_source(source['path'])}
        if source.get('kind') not in (None,'auto'):item['kind']=source['kind']
        inventory.append(item)
    review=audit_reference_assembly(reference_audit_sources(inventory),cfg.get('reference_declarations'),cfg.get('reference_aliases'))
    return {'schema':'oryvia.workflow_preflight.v1','reference_audit':review,'reference_packages':packages,'tools':tools_status(),'analysis_started':False}
def get(handler,path):
    if path.startswith('/api/method-library-replay/'):
        handler.send(saved_method_replay('method-library',path[len('/api/method-library-replay/'):]))
        return True
    if path.startswith('/api/bayesian-saved-input/'):
        from saved_matrix_source import saved_input_menu
        handler.send(saved_input_menu(HERE,path[len('/api/bayesian-saved-input/'):]))
        return True
    if path.startswith('/api/bayesian-runtime/'):
        package=path.rsplit('/',1)[-1]
        if package=='MCMCglmm':
            from generalized_kinship import availability
            state=availability(HERE)
        elif package=='horseshoe':
            from bayesian_horseshoe import availability
            state=availability(HERE)
        elif package=='GHS':
            from regulatory_network import availability
            state=availability(HERE)
        else:
            from bayesian_native import availability
            state=availability(package,HERE)
        handler.send(state);return True
    if path.startswith('/api/bayesian-native-example/'):
        method=path.rsplit('/',1)[-1]
        if method=='bayesian_sparse':
            from bayesian_sparse import example
        elif method=='bayesian_causal_forest':
            from bayesian_causal_forest import example
        else:raise ValueError('Unknown native Bayesian example')
        handler.send(example());return True
    if path=='/api/method-library-catalog':
        from historical_methods import catalog
        handler.send(catalog());return True
    if path.startswith('/api/method-library-example/'):
        from method_library_service import method_example
        handler.send(method_example(path.rsplit('/',1)[-1]));return True
    if path=='/api/platform-guide':
        guide=HERE/'docs'/'ENVIRONMENT.md'
        if not guide.is_file():guide=HERE/'README_CROSS_PLATFORM.md'
        handler.send(guide.read_bytes(),ctype='text/plain; charset=utf-8',download='ORYVIA_platform_guide.md');return True
    if path=='/api/runtime-capabilities':
        handler.send(runtime_capabilities());return True
    if path=='/api/research-extensions-catalog':
        from research_extensions import catalog
        handler.send(catalog());return True
    if path.startswith('/api/research-extensions-example/'):
        from research_extensions import example
        handler.send(example(path.rsplit('/',1)[-1]));return True
    if path.startswith('/api/research-extensions-template/'):
        from research_extensions import template
        name=safe_name(path.rsplit('/',1)[-1]);data,ctype=template(name);handler.send(data,ctype=ctype,download=name);return True
    if path=='/api/read-mapping-tools':
        from read_mapping import available
        handler.send(available());return True
    if path=='/api/reference-library/local':
        handler.send(REFERENCE_LIBRARY.list_local());return True
    if path.startswith('/api/reference-library/jobs/'):
        handler.send(REFERENCE_LIBRARY.job_status(path.rsplit('/',1)[-1]));return True
    if path.startswith('/api/reference-library/file/'):
        target=REFERENCE_LIBRARY.file_path(path.rsplit('/',1)[-1])
        handler.send_response(200);handler.send_header('Content-Type','application/zip')
        handler.send_header('Content-Length',str(target.stat().st_size))
        handler.send_header('Content-Disposition','attachment; filename="'+target.name+'"')
        handler.send_header('Cache-Control','no-store');handler.send_header('X-Content-Type-Options','nosniff')
        handler.end_headers()
        try:
            with target.open('rb') as stream:shutil.copyfileobj(stream,handler.wfile,128*1024)
        except (BrokenPipeError,ConnectionResetError,ConnectionAbortedError):pass
        return True
    if path=='/api/workspace-runs':
        from saved_records import list_records
        handler.send(list_records(ROOT));return True
    if path=='/api/workflow-tools':
        from generic_workflow import tools_status
        handler.send(tools_status());return True
    for kind in ('gwas-import','gwas-posterior','gwas-figures','genomic-annotation','workflow','crossdisciplinary','phenotype-graph','environment-structure','read-mapping','research-extensions','method-library'):
        for operation in ('status','result','download','file'):
            prefix=f'/api/{kind}-{operation}/'
            if not path.startswith(prefix):continue
            bits=path[len(prefix):].split('/',1);dest=folder(kind,bits[0])
            if operation in ('status','result'):handler.send(read(dest/('normalized_gwas.json' if kind=='gwas-import' and operation=='result' else operation+'.json')))
            elif operation=='download':
                send_download(handler,dest/'bundle.zip',kind+'_'+bits[0]+'.zip')
            else:
                if len(bits)!=2:raise ValueError('File name required')
                file=(dest/bits[1]).resolve()
                if dest.resolve() not in file.parents or not file.is_file():raise ValueError('Unknown output file')
                rel=file.relative_to(dest.resolve())
                is_input=rel.parts[0]=='inputs'
                if kind=='read-mapping':send_download(handler,file,file.name);return True
                handler.send(file.read_bytes(),ctype=mimetypes.guess_type(file.name)[0] or 'application/octet-stream',
                             download='source_input'+file.suffix if is_input else None,
                             headers={'Content-Security-Policy':"sandbox; default-src 'none'; style-src 'unsafe-inline'; img-src data:"})
            return True
    # Adapter's original URL is shorter for imports.
    if path.startswith('/api/gwas-download/'):
        dest=folder('gwas-import',path.rsplit('/',1)[-1]);send_download(handler,dest/'bundle.zip','gwas_import.zip');return True
    return False
def post(handler,path,payload):
    if path=='/api/history-manage':
        from saved_records import manage_history
        handler.send(manage_history(ROOT,payload));return True
    if path=='/api/method-library-run':
        from method_library_service import prepare_method_request
        prepared=prepare_method_request(payload,DATASET_STORE,HERE)
        handler.send(job('method-library',run_method_library,prepared),202);return True
    if path=='/api/research-extensions':
        from research_extensions import run
        handler.send(job('research-extensions',run,payload),202);return True
    if path=='/api/read-mapping-cancel':
        from read_mapping import cancel
        handler.send(cancel(safe_id(payload['id'])));return True
    if path in ('/api/read-mapping','/api/environment-structure'):
        kind,fn=('read-mapping',run_read_mapping) if path.endswith('read-mapping') else ('environment-structure',run_environment_structure)
        if kind=='environment-structure':payload=prepare_environment_request(payload,DATASET_STORE)
        handler.send(job(kind,fn,payload),202);return True
    if path.startswith('/api/reference-library/'):
        action=path.rsplit('/',1)[-1]
        if action=='catalog':handler.send(REFERENCE_LIBRARY.catalog(payload))
        elif action=='preview':handler.send(REFERENCE_LIBRARY.preview(payload))
        elif action=='download':handler.send(REFERENCE_LIBRARY.start_download(payload),202)
        elif action=='import':handler.send(REFERENCE_LIBRARY.import_uploaded(payload['upload_id'],payload.get('accession')),202)
        elif action=='cancel':handler.send(REFERENCE_LIBRARY.cancel(payload['id']))
        else:raise ValueError('Unknown reference library operation')
        return True
    if path=='/api/workflow-preflight':
        handler.send(workflow_preflight(payload));return True
    if path=='/api/robustness-table':
        from robust_table_intake import read_table
        if set(payload)-{'upload_id','config'}:raise ValueError('Unknown robustness-table request fields')
        key=safe_id(payload['upload_id']);dest=folder('uploads',key);meta=read(dest/'meta.json')
        if meta.get('status')!='complete':raise ValueError('Upload not complete')
        source=dest/meta['name']
        if source.is_symlink() or source.resolve().parent!=dest.resolve() or not source.is_file():raise ValueError('Analysis upload is unavailable')
        handler.send(read_table(source,payload.get('config',{})));return True
    if path=='/api/robustness-graph':
        from robust_table_intake import graph_from_edges
        if set(payload)!={'node_ids','edges'}:raise ValueError('Graph assembly needs node_ids and edges')
        handler.send({'adjacency':graph_from_edges(payload['node_ids'],payload['edges'])});return True
    if path=='/api/extended-table':
        from complete_sources import read_table
        if set(payload)-{'upload_id','config'}:raise ValueError('Unknown extended-table request fields')
        key=safe_id(payload['upload_id']);dest=folder('uploads',key);meta=read(dest/'meta.json')
        if meta.get('status')!='complete':raise ValueError('Upload not complete')
        source=dest/meta['name']
        if source.is_symlink() or source.resolve().parent!=dest.resolve() or not source.is_file():raise ValueError('Analysis upload is unavailable')
        handler.send(read_table(source,payload.get('config',{})));return True
    if path=='/api/study-label-table':
        from study_sources import read_label_table
        if set(payload)-{'upload_id','config'}:raise ValueError('Unknown label-table request fields')
        key=safe_id(payload['upload_id']);dest=folder('uploads',key);meta=read(dest/'meta.json')
        if meta.get('status')!='complete':raise ValueError('Upload not complete')
        source=dest/meta['name']
        if source.is_symlink() or source.resolve().parent!=dest.resolve() or not source.is_file():raise ValueError('Label upload is unavailable')
        handler.send(read_label_table(source,payload.get('config',{})));return True
    if path in ('/api/table-inspect','/api/table-preview','/api/table-normalize'):
        from table_intake import inspect_table,normalize_table
        key=safe_id(payload['upload_id']);dest=folder('uploads',key);meta=read(dest/'meta.json')
        if meta.get('status')!='complete':raise ValueError('Upload not complete')
        source=dest/meta['name'];config=payload.get('config',{})
        if path.endswith('inspect'):
            handler.send(inspect_table(source,config));return True
        normalized=normalize_table(source,config)
        if path.endswith('preview'):
            handler.send({k:v for k,v in normalized.items() if k!='text'});return True
        newkey=ident();target=folder('uploads',newkey);target.mkdir(parents=True)
        name=safe_name(normalized['filename']);(target/name).write_text(normalized['text'],encoding='utf8')
        receipt={**normalized['receipt'],'original_upload_id':key}
        nmeta={'name':name,'size':(target/name).stat().st_size,'received':(target/name).stat().st_size,'status':'complete','sha256':digest(target/name),'normalization':receipt}
        json_save(target/'meta.json',nmeta);json_save(target/'normalization.json',receipt)
        handler.send({'upload_id':newkey,**nmeta,'role':config.get('role','phenotype'),'text':normalized['text'],'preview':normalized['preview']});return True
    if path.startswith('/api/uploads/'):
        with LOCK:
            if path.endswith('/init'):
                name=safe_name(payload.get('name',''));size=int(payload.get('size',-1))
                if not 0<=size<=20*1024**3:raise ValueError('File size up to 20 GB required')
                key=ident();dest=folder('uploads',key);dest.mkdir(parents=True);(dest/name).touch()
                meta={'name':name,'size':size,'received':0,'status':'uploading'};json_save(dest/'meta.json',meta)
                handler.send({'upload_id':key,**meta});return True
            dest=folder('uploads',payload['upload_id']);meta=read(dest/'meta.json')
            if meta['status']!='uploading':raise ValueError('Upload already finalized')
            if path.endswith('/chunk'):
                offset=int(payload['offset']);raw=base64.b64decode(payload['base64'],validate=True)
                if offset!=meta['received'] or not 0<len(raw)<=4*1024**2 or offset+len(raw)>meta['size']:raise ValueError('Invalid upload chunk or offset')
                with (dest/meta['name']).open('ab') as f:f.write(raw)
                meta['received']+=len(raw);json_save(dest/'meta.json',meta);handler.send({'received':meta['received']});return True
            if path.endswith('/finish'):
                if meta['received']!=meta['size']:raise ValueError('Upload incomplete')
                meta.update(status='complete',sha256=digest(dest/meta['name']));json_save(dest/'meta.json',meta)
                handler.send({'upload_id':payload['upload_id'],**meta});return True
            raise ValueError('Unknown upload operation')
    if path=='/api/workflow-inspect':
        from genomic_annotation import classify_source
        rows=[]
        for item in payload.get('files',[]):
            dest=folder('uploads',item['upload_id']);meta=read(dest/'meta.json')
            if meta.get('status')!='complete':raise ValueError('Upload not complete')
            info=classify_source(dest/meta['name']);info['upload_id']=item['upload_id'];rows.append(info)
        handler.send({'files':rows,'mandatory':['sample_alignment','source_provenance','association'],'og_required':False});return True
    if path=='/api/gwas-import':
        from gwas_adapter import normalize_gwas,write_import
        result=normalize_gwas(payload);key=ident();result.update(id=key,download_url='/api/gwas-download/'+key)
        dest=folder('gwas-import',key);write_import(result,dest);bundle(dest);handler.send(result,201);return True
    routes={'/api/gwas-posterior':('gwas-posterior',run_posterior),'/api/gwas-figures':('gwas-figures',run_figures),'/api/genomic-annotation':('genomic-annotation',run_region),'/api/workflow':('workflow',run_pipeline),'/api/crossdisciplinary':('crossdisciplinary',run_crossdisciplinary),'/api/phenotype-graph':('phenotype-graph',run_phenotype_graph)}
    if path in routes:
        kind,fn=routes[path];handler.send(job(kind,fn,payload),202);return True
    return False
