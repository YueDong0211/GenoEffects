"""List saved workstation jobs without loading scientific result matrices."""
from datetime import datetime, timezone
import json
import os
import re
import shutil
import tempfile
import threading
from pathlib import Path

KINDS=('workflow','gwas-import','gwas-posterior','gwas-figures',
       'genomic-annotation','crossdisciplinary','phenotype-graph','environment-structure','read-mapping','research-extensions','method-library')

HISTORY_LOCK=threading.RLock()


def _history_path(root):
    root=Path(root).resolve()
    target=root/'history_metadata.json'
    if target.is_symlink() or target.resolve().parent!=root:
        raise ValueError('History metadata path is invalid')
    return target


def history_metadata(root):
    with HISTORY_LOCK:
        path=_history_path(root)
        if not path.exists():return {'schema':1,'revision':0,'records':{}}
        if path.stat().st_size>8*1024*1024:raise ValueError('History metadata exceeds its size limit')
        data=json.loads(path.read_text(encoding='utf8'))
        if not isinstance(data,dict) or data.get('schema')!=1 or type(data.get('revision')) is not int or data['revision']<0 or not isinstance(data.get('records'),dict):
            raise ValueError('History metadata could not be read; original results are retained')
        for key,record in data['records'].items():
            kind,sep,identity=key.partition('/')
            if not sep or kind not in ('native',*KINDS) or not re.fullmatch(r'[A-Za-z0-9_]{1,100}',identity) or not isinstance(record,dict):
                raise ValueError('History record metadata is invalid; original results are retained')
            if any(field in record and type(record[field]) is not bool for field in ('deleted','purge_pending')) or (record.get('purge_pending') and record.get('deleted') is not True):
                raise ValueError('History deletion state is invalid; original results are retained')
            if any(field in record and not isinstance(record[field],str) for field in ('name','note')):
                raise ValueError('History display metadata is invalid; original results are retained')
        return data


def _write_history(root,data):
    path=_history_path(root);path.parent.mkdir(parents=True,exist_ok=True)
    body=json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)
    if len(body.encode('utf8'))>8*1024*1024:raise ValueError('History metadata exceeds its size limit')
    descriptor,temporary=tempfile.mkstemp(prefix='.history_',suffix='.tmp',dir=path.parent)
    try:
        with os.fdopen(descriptor,'w',encoding='utf8') as stream:stream.write(body);stream.flush();os.fsync(stream.fileno())
        os.replace(temporary,path)
    finally:
        if os.path.exists(temporary):os.unlink(temporary)


def _validate_purge_tree(dest):
    """Only the selected run tree is eligible, never linked input locations."""
    for directory,dirs,files in os.walk(dest,followlinks=False):
        for name in [*dirs,*files]:
            entry=Path(directory)/name
            if entry.is_symlink() or getattr(entry,'is_junction',lambda:False)() or not entry.resolve().is_relative_to(dest.resolve()):
                raise ValueError('A selected analysis contains a linked path; it was not deleted')


def _record_directory(root, kind, identity):
    """Resolve one literal run identity without following linked run locations."""
    root=Path(root).resolve()
    base=root.parent/'runs' if kind=='native' else root/kind
    if base.is_symlink() or getattr(base,'is_junction',lambda:False)():
        raise ValueError('History base directory is linked')
    if base.exists() and not base.is_dir():
        raise ValueError('History base directory is invalid')
    dest=base/identity
    if dest.is_symlink() or getattr(dest,'is_junction',lambda:False)():
        raise ValueError('History source is linked')
    if dest.resolve().parent!=base.resolve():
        raise ValueError('History source is outside its directory')
    return dest


def _directory_absent(dest):
    # A permission failure, a file in place of a directory or a broken link is
    # not evidence that the run is absent. Call after _record_directory checks.
    try:dest.lstat()
    except FileNotFoundError:return True
    return False


def _validate_record_state(dest, kind, *, deleting=False, allow_missing=False):
    status=dest/'status.json'
    if status.is_symlink() or getattr(status,'is_junction',lambda:False)():
        raise ValueError('History status is linked')
    if status.is_file():
        try:state=json.loads(status.read_text(encoding='utf8'))
        except (ValueError,UnicodeError):state={}
        if not isinstance(state,dict):state={}
        if deleting and state.get('status') in ('running','queued','pending'):
            raise ValueError('A selected analysis is still running; finish it before deleting its history entry')
    elif not (kind=='gwas-import' and (dest/'normalized_gwas.json').is_file()) and not allow_missing:
        raise ValueError('History record metadata is missing')


def manage_history(root,payload):
    """Edit display metadata or move records into/out of the history recycle bin.

    Trash is reversible. Explicit purge removes only already-trashed run trees.
    User source files outside those trees are never selected for deletion.
    """
    if not isinstance(payload,dict) or set(payload)-{'action','records','revision','name','note','confirm_permanent'}:
        raise ValueError('Unknown history management fields')
    action=payload.get('action');selected=payload.get('records')
    if action not in ('edit','trash','restore','purge') or not isinstance(selected,list) or not 1<=len(selected)<=10000:
        raise ValueError('Choose an edit, delete or restore action and existing records')
    if action=='purge' and payload.get('confirm_permanent') is not True:
        raise ValueError('Confirm permanent deletion of the selected recycled analyses')
    if action!='purge' and 'confirm_permanent' in payload:raise ValueError('Permanent confirmation requires the purge action')
    if action=='edit' and len(selected)!=1:raise ValueError('Edit one history record at a time')
    if action!='edit' and ('name' in payload or 'note' in payload):raise ValueError('Display fields require the edit action')
    keys=[]
    for row in selected:
        if not isinstance(row,dict) or set(row)!={'id','kind'} or row.get('kind') not in ('native',*KINDS) or not isinstance(row.get('id'),str) or not re.fullmatch(r'[A-Za-z0-9_]{1,100}',row['id']):
            raise ValueError('Invalid history record identity')
        keys.append(row['kind']+'/'+row['id'])
    if len(set(keys))!=len(keys):raise ValueError('Choose unique history records')
    name,note=payload.get('name',''),payload.get('note','')
    if action=='edit' and (not isinstance(name,str) or not isinstance(note,str) or len(name)>120 or len(note)>2000 or any(ord(c)<32 for c in name) or any(ord(c)<32 and c not in '\n\r\t' for c in note)):
        raise ValueError('Use a name of up to 120 characters and a note of up to 2000 characters')
    with HISTORY_LOCK:
        data=history_metadata(root)
        if type(payload.get('revision')) is not int or payload['revision']!=data['revision']:
            raise ValueError('History changed in another window. Refresh before saving')
        # Validate the whole batch before writing any display metadata.
        validated_identity={};previous_pending={}
        for row in selected:
            key=row['kind']+'/'+row['id']
            previous=data['records'].get(key,{})
            previous_pending[key]=previous.get('purge_pending') is True
            if action=='purge' and previous.get('deleted') is not True:
                raise ValueError('Only recycled analyses can be permanently deleted')
            if action=='restore' and previous.get('purge_pending'):
                raise ValueError('Permanent deletion is incomplete; retry deletion instead of restoring partial files')
            dest=_record_directory(root,row['kind'],row['id'])
            # Older cleanup tools removed some run trees without clearing their
            # already-deleted display entries. Explicit purge may close these
            # tombstones even when no earlier purge_pending flag exists.
            if action=='purge' and _directory_absent(dest):
                validated_identity[key]=None
                continue
            if not dest.is_dir():
                raise ValueError('History source is missing or linked outside its directory')
            identity=dest.lstat()
            validated_identity[key]=(identity.st_dev,identity.st_ino)
            _validate_record_state(dest,row['kind'],deleting=action in ('trash','purge'),
                allow_missing=action=='purge' and previous_pending[key])
            if action=='purge':_validate_purge_tree(dest)
        now=datetime.now(timezone.utc).isoformat()
        if action=='purge':
            # Save intent first. An interrupted/locked deletion remains visible
            # and retryable even if status.json has already been removed.
            for key in keys:data['records'][key].update(purge_pending=True,purge_started_at=now)
            data['revision']+=1;_write_history(root,data)
            removed=[];failed=[];files_touched=False
            for row,key in zip(selected,keys):
                try:
                    dest=_record_directory(root,row['kind'],row['id'])
                    if not _directory_absent(dest):
                        identity=dest.lstat()
                        if validated_identity[key] is None or (identity.st_dev,identity.st_ino)!=validated_identity[key]:
                            raise ValueError('Analysis files appeared or were replaced after confirmation; refresh and review this record before deleting it')
                        _validate_record_state(dest,row['kind'],deleting=True,allow_missing=previous_pending[key])
                        _validate_purge_tree(dest)
                        files_touched=True
                        shutil.rmtree(dest)
                    if not _directory_absent(dest):raise OSError('Run directory still exists')
                    data['records'].pop(key,None);removed.append(row)
                except (OSError,ValueError) as error:
                    message=str(error) if isinstance(error,ValueError) else 'Some analysis files could not be deleted. Close files in use and retry.'
                    data['records'][key]['purge_error']=message
                    failed.append({**row,'error':message})
            _write_history(root,data)
            return {'status':'partial' if failed else 'complete','action':action,'affected':len(removed),'removed':removed,'failed':failed,'history':data,'scientific_files_changed':files_touched}
        for key in keys:
            record=dict(data['records'].get(key,{}))
            if action=='edit':record.update(name=name.strip(),note=note.strip())
            elif action=='trash':record.update(deleted=True,deleted_at=now)
            else:record.update(deleted=False,deleted_at=None)
            record['updated_at']=now;data['records'][key]=record
        data['revision']+=1
        _write_history(root,data)
        return {'status':'complete','action':action,'affected':len(keys),'history':data,'scientific_files_changed':False}

def list_records(root):
    root=Path(root).resolve()
    rows=[]
    for kind in KINDS:
        base=root/kind
        if not base.is_dir() or base.is_symlink():continue
        for dest in base.iterdir():
            if not dest.name.replace('_','').isalnum() or len(dest.name)>100:continue
            try:
                if not dest.is_dir() or dest.is_symlink() or root not in dest.resolve().parents:continue
            except OSError:
                rows.append({'id':dest.name,'kind':kind,'status':'unreadable','result_available':False,
                    'result_url':None,'download_url':None,'created_at':'',
                    'error':'Saved analysis files cannot currently be accessed.'})
                continue
            status_file=dest/'status.json'
            result_file=dest/('normalized_gwas.json' if kind=='gwas-import' else 'result.json')
            if not status_file.is_file() and not (kind=='gwas-import' and result_file.is_file()):continue
            try:
                state=json.loads(status_file.read_text(encoding='utf8')) if status_file.is_file() else {'status':'complete'}
                if not isinstance(state,dict):raise ValueError('Record metadata must be an object')
                status=state.get('status','unknown')
                ready=(status=='complete' or state.get('result_available') is True) and result_file.is_file()
                anchor=status_file if status_file.is_file() else result_file
                created=state.get('created_at') or datetime.fromtimestamp(anchor.stat().st_mtime,timezone.utc).isoformat()
                rows.append({'id':dest.name,'kind':kind,'status':status,'created_at':created,
                             'name':state.get('name') or state.get('project_name') or '',
                             'project_name':state.get('project_name') or state.get('name') or '',
                             'result_available':ready,'error':str(state.get('error',''))[:500],
                             'result_url':f'/api/{kind}-result/{dest.name}' if ready else None,
                             'download_url':f'/api/{kind}-download/{dest.name}' if ready and (dest/'bundle.zip').is_file() else None})
            except (OSError,ValueError,TypeError):
                rows.append({'id':dest.name,'kind':kind,'status':'unreadable','result_available':False,
                             'created_at':'','error':'Saved record metadata could not be read.'})
    output={'runs':sorted(rows,key=lambda row:(row['created_at'],row['id']),reverse=True)}
    try:
        output['history']=history_metadata(root)
        # Preserve retry access after partial deletion or process interruption.
        pending={k:v for k,v in output['history']['records'].items() if isinstance(v,dict) and v.get('purge_pending')}
        output['runs']=[r for r in output['runs'] if r['kind']+'/'+r['id'] not in pending]
        for key,meta in pending.items():
            kind,sep,identity=key.partition('/')
            if sep and kind in ('native',*KINDS) and re.fullmatch(r'[A-Za-z0-9_]{1,100}',identity):
                output['runs'].append({'kind':kind,'id':identity,'name':meta.get('name',''),'status':'partial','result_available':False,'created_at':meta.get('purge_started_at',''),'purge_pending':True,'error':meta.get('purge_error','Permanent deletion was interrupted; retry to finish.')})
        # Expose old deleted tombstones whose files were removed outside this
        # API. A user can explicitly clear the metadata; listing never changes
        # history and never offers restore/download for nonexistent files.
        for key,meta in output['history']['records'].items():
            if meta.get('deleted') is not True or key in pending:continue
            kind,identity=key.split('/',1)
            try:
                dest=_record_directory(root,kind,identity)
                missing=_directory_absent(dest)
            except (OSError,ValueError):continue
            if missing:
                output['runs'].append({'kind':kind,'id':identity,'name':meta.get('name',''),
                    'status':'missing','files_missing':True,'purge_pending':False,
                    'result_available':False,'result_url':None,'download_url':None,
                    'created_at':meta.get('deleted_at') or meta.get('updated_at',''),
                    'error':'Saved analysis files are no longer present; permanently delete to remove the remaining history entry.'})
    except (OSError,ValueError,TypeError):
        # A damaged display index must not hide valid scientific records.
        output.update(history={'schema':1,'revision':0,'records':{},'unavailable':True},
                      history_error='History display metadata could not be read; original results remain available.')
    return output
