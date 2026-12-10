"""Local short-read DNA mapping using a native Bowtie 2 installation."""
from __future__ import annotations
import csv,gzip,hashlib,itertools,json,os,re,shutil,subprocess,threading,time,functools,platform,signal
from pathlib import Path
from platform_runtime import clean_environment, check_output_bounded, kill_tree

HERE=Path(__file__).resolve().parent
_locks={};_guard=threading.Lock();_cancel={}
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda:f.read(4*1024**2),b''):h.update(part)
    return h.hexdigest()
def save(path,obj):Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')
def textopen(path):return gzip.open(path,'rt',encoding='ascii') if str(path).lower().endswith('.gz') else Path(path).open(encoding='ascii')
@functools.lru_cache(maxsize=24)
def _probe_version(exe,mtime,size):
    """Cache only an identified file version, not an unavailable environment."""
    try:
        output=check_output_bounded([str(exe),'--version'],text=True,encoding='utf8',errors='replace',stderr=subprocess.STDOUT,timeout=10,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0,env=clean_environment(HERE))
        found=re.search(r'\bversion\s+(\S+)',output)
        if not found:raise LookupError('Bowtie 2 version text was not found')
        return found.group(1)
    except (OSError,subprocess.SubprocessError) as exc:raise LookupError('Bowtie 2 version probe failed') from exc

def _version(exe):
    if not exe:return None
    try:
        st=Path(exe).stat()
        return _probe_version(str(exe),st.st_mtime_ns,st.st_size)
    except (OSError,LookupError):return None

def _supported(version):
    match=re.fullmatch(r'2\.(\d+)\.(\d+)(?:[-+].*)?',version or '')
    return bool(match and (int(match.group(1)),int(match.group(2)))>=(5,0))

def available():
    from platform_runtime import find_executable
    paths={};versions={};profiles={};explicit_wrappers=bool(os.environ.get('HAP_BOWTIE2') or os.environ.get('HAP_BOWTIE2_BUILD'))
    explicit_direct=any(os.environ.get(key) for key in ('HAP_BOWTIE2_ALIGN_S','HAP_BOWTIE2_ALIGN_L','HAP_BOWTIE2_BUILD_S','HAP_BOWTIE2_BUILD_L'))
    conflicting=explicit_wrappers and explicit_direct
    # Native Unix installations provide the standard wrapper scripts. Windows
    # keeps using the bundled executables unless an override is explicitly set.
    if not conflicting and (explicit_wrappers or (os.name!='nt' and not explicit_direct)):
        for name,envname in [('bowtie2','HAP_BOWTIE2'),('bowtie2-build','HAP_BOWTIE2_BUILD')]:
            paths[name]=find_executable(name,envname,root=HERE);versions[name]=_version(paths[name])
        a,b=versions.get('bowtie2'),versions.get('bowtie2-build')
        if a==b and _supported(a):
            profile={'align':paths['bowtie2'],'build':paths['bowtie2-build'],'version':a,'mode':'wrapper'}
            profiles={'small':dict(profile),'large':dict(profile)}
    if not profiles and not explicit_wrappers:
        for name in ('bowtie2-align-s','bowtie2-align-l','bowtie2-build-s','bowtie2-build-l'):
            envname='HAP_'+name.upper().replace('-','_')
            paths[name]=find_executable(name,envname,'runtime/bowtie2/'+name+'.exe',root=HERE)
            versions[name]=_version(paths[name])
        for size,suffix in [('small','s'),('large','l')]:
            a,b='bowtie2-align-'+suffix,'bowtie2-build-'+suffix
            if versions[a]==versions[b] and _supported(versions[a]):
                profiles[size]={'align':paths[a],'build':paths[b],'version':versions[a],'mode':'direct'}
    good=bool(profiles.get('small'))
    return {'available':good,'executables':versions,'executable_paths':paths,'profiles':profiles,'tool':'Bowtie 2',
      'version':profiles.get('small',{}).get('version'),'supported_version_family':'2.5 or later within major version 2',
      'bundled_tested_version':'2.5.5','platform':platform.system(),'large_index_available':bool(profiles.get('large')),
      'unavailable_reason':None if good else ('Choose either wrapper overrides or direct-binary overrides, not both' if conflicting else 'Explicit Bowtie 2 wrapper override is missing, incompatible, or has a mismatched version' if explicit_wrappers else 'Native Bowtie 2 aligner and builder with matching supported versions were not found'),
      'input':'short-read DNA / FASTQ / Phred+33','output':'SAM.gz','cpu_count':os.cpu_count() or 1,'default_threads':min(4,os.cpu_count() or 1),'manual':'https://bowtie-bio.sourceforge.net/bowtie2/manual.shtml','paper':'https://doi.org/10.1038/nmeth.1923'}

def _build_command(profile,threads,ref,index,large):
    command=[profile['build'],'--threads',threads]
    if profile['mode']=='wrapper' and large:command.append('--large-index')
    return command+[ref,index]

def _index_is_large(normalized_fasta_bytes):
    # Official bowtie2-build lowers the small-index ceiling to 2 GiB when
    # compiled with libsais. Large indexes remain valid for smaller references.
    return normalized_fasta_bytes>=2*1024**3-200

def _alignment_command(profile,preset,threads,sample,index,sam,reads,fragment_max,large=False):
    command=[profile['align'],'--'+preset,'--end-to-end','--phred33','--seed','0','--reorder','-p',threads,'--rg-id',sample,'--rg','SM:'+sample,'-x',index,'-S',sam]
    if profile['mode']=='wrapper' and large:command.append('--large-index')
    return command+(['-1',reads[0],'-2',reads[1],'-X',fragment_max] if len(reads)==2 else ['-U',reads[0]])
def integer(value,name):
    if isinstance(value,bool):raise ValueError(name+' must be an integer')
    try:n=int(value)
    except (TypeError,ValueError,OverflowError):raise ValueError(name+' must be an integer')
    if str(value).strip()!=str(n) and not (isinstance(value,float) and value==n):raise ValueError(name+' must be an integer')
    return n
def cancel(key):
    with _guard:
        event=_cancel.get(key)
        if event:event.set()
    return {'id':key,'cancel_requested':event is not None}
def _records(path):
    with textopen(path) as f:
        for n in itertools.count(1):
            header=f.readline()
            if not header:break
            seq=f.readline().rstrip('\r\n');plus=f.readline().rstrip('\r\n');qual=f.readline().rstrip('\r\n')
            if not header.startswith('@') or not header[1:].strip() or not plus.startswith('+') or not seq or len(seq)!=len(qual):raise ValueError(f'FASTQ record {n}: expected four lines with matching sequence/quality lengths')
            if re.search('[^ACGTNacgtn]',seq):raise ValueError(f'FASTQ record {n}: DNA sequence must use A, C, G, T or N')
            if any(ord(q)<33 or ord(q)>126 for q in qual):raise ValueError(f'FASTQ record {n}: invalid Phred+33 quality character')
            name=header[1:].strip().split()[0]
            yield name,seq.upper(),qual
def _check(event):
    if event.is_set():raise RuntimeError('Mapping cancelled by user')
def normalize_reads(paths,outdir,event):
    paired=len(paths)==2;counts={'fragments':0,'reads':0,'bases':0,'min_length':None,'max_length':0,'q30_bases':0,'n_bases':0,'paired':paired};files=[outdir/f'reads_{i+1}.fastq' for i in range(len(paths))]
    handles=[p.open('w',encoding='ascii',newline='\n') for p in files]
    try:
        for group in itertools.zip_longest(*[_records(p) for p in paths]):
            _check(event)
            if any(r is None for r in group):raise ValueError('Paired FASTQ files contain different numbers of records')
            names=[re.sub(r'/[12]$','',r[0]) for r in group]
            if paired and names[0]!=names[1]:raise ValueError(f'Paired FASTQ identifiers differ at fragment {counts["fragments"]+1}')
            counts['fragments']+=1
            for i,(name,seq,quality) in enumerate(group):
                handles[i].write('@'+name+'\n'+seq+'\n+\n'+quality+'\n');length=len(seq)
                counts['reads']+=1;counts['bases']+=length;counts['min_length']=min(counts['min_length'] or length,length);counts['max_length']=max(counts['max_length'],length);counts['q30_bases']+=sum(ord(c)>=63 for c in quality);counts['n_bases']+=seq.count('N')
    finally:
        for f in handles:f.close()
    if counts['reads']==0:raise ValueError('FASTQ is empty')
    counts['q30_fraction']=counts['q30_bases']/counts['bases'];counts['n_fraction']=counts['n_bases']/counts['bases']
    return files,counts
def normalize_reference(path,target,event):
    sequences=[];seen=set();current=None;bases=0
    with textopen(path) as src,Path(target).open('w',encoding='ascii',newline='\n') as out:
        for line in src:
            _check(event);line=line.strip()
            if not line:continue
            if line.startswith('>'):
                fields=line[1:].split()
                if not fields:raise ValueError('FASTA sequence name is empty')
                name=fields[0]
                if name in seen:raise ValueError('Duplicate FASTA sequence name: '+name)
                seen.add(name);current={'sequence':name,'length':0};sequences.append(current);out.write('>'+name+'\n')
            else:
                if current is None:raise ValueError('FASTA must start with a sequence header')
                seq=line.upper()
                if re.search('[^ACGTRYSWKMBDHVN]',seq):raise ValueError('Invalid DNA symbol in reference FASTA')
                current['length']+=len(seq);bases+=len(seq);out.write(seq+'\n')
    if not sequences or any(s['length']==0 for s in sequences):raise ValueError('Reference contains no bases or an empty sequence')
    return {'bases':bases,'sequences':sequences,'normalized_sha256':sha(target)}
def _run(cmd,log,event,commands):
    commands.append([str(v) for v in cmd])
    with Path(log).open('wb') as f:
        proc=subprocess.Popen([str(v) for v in cmd],stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0,start_new_session=os.name!='nt',env=clean_environment(HERE))
        try:
            while proc.poll() is None:
                if event.wait(.2):
                    if os.name=='nt':kill_tree(proc.pid)
                    else:
                        try:os.killpg(proc.pid,signal.SIGTERM)
                        except ProcessLookupError:pass
                    proc.wait(timeout=20);raise RuntimeError('Mapping cancelled by user')
        finally:
            if proc.poll() is None:
                if os.name=='nt':kill_tree(proc.pid)
                else:
                    try:os.killpg(proc.pid,signal.SIGKILL)
                    except ProcessLookupError:pass
                proc.wait()
    if proc.returncode:raise RuntimeError(f'Bowtie 2 exited with code {proc.returncode}; see {Path(log).name}')
def run_mapping(inputs,config,outdir,cache=None):
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True);key=outdir.name;event=threading.Event()
    with _guard:_cancel[key]=event
    scratch=outdir/'temporary';scratch.mkdir(exist_ok=True);commands=[]
    try:
        tool_status=available()
        if not tool_status['available']:raise ValueError(tool_status['unavailable_reason'])
        role={}
        for row in inputs:
            name=row.get('role')
            if name not in ('reference','read1','read2') or name in role:raise ValueError('Provide one reference, one read1 and optionally one read2')
            role[name]=row
        if not {'reference','read1'}<=role.keys():raise ValueError('Reference FASTA and read1 FASTQ are required')
        if config.get('assay','dna_short_reads')!='dna_short_reads':raise ValueError('This module supports short-read genomic DNA')
        threads=integer(config.get('threads',min(4,os.cpu_count() or 1)),'Threads')
        if not 1<=threads<=max(1,os.cpu_count() or 1):raise ValueError('Threads must fit the local CPU count')
        preset=config.get('preset','sensitive')
        if preset not in ('very-fast','fast','sensitive','very-sensitive'):raise ValueError('Unknown Bowtie 2 preset')
        sample=str(config.get('sample_id','sample')).strip()
        if not re.fullmatch(r'[A-Za-z0-9_.-]{1,100}',sample):raise ValueError('Sample identifier: use 1–100 letters, digits, underscores, dots or hyphens')
        assembly=str(config.get('assembly_id','')).strip()
        if not assembly:raise ValueError('Enter the reference assembly name or accession and version')
        fragment_max=integer(config.get('max_fragment_length',500),'Maximum fragment length')
        if not 1<=fragment_max<=2147483647:raise ValueError('Maximum fragment length must be a positive 32-bit integer')
        cfg={'assay':'dna_short_reads','threads':threads,'preset':preset,'sample_id':sample,'assembly_id':assembly,'max_fragment_length':fragment_max,'quality_encoding':'Phred+33','alignment_mode':'end-to-end','seed':0}
        save(outdir/'progress.json',{'stage':'checking_reads'});reads,qc=normalize_reads([role[k]['path'] for k in ('read1','read2') if k in role],scratch,event)
        save(outdir/'progress.json',{'stage':'checking_reference'});ref=scratch/'reference.fa';ref_info=normalize_reference(role['reference']['path'],ref,event)
        save(outdir/'input_manifest.json',{'files':inputs,'reference':ref_info,'config':cfg})
        cache=Path(cache or HERE/'workspace_data'/'mapping_indices');cache.mkdir(parents=True,exist_ok=True)
        large=_index_is_large(ref.stat().st_size);profile=tool_status['profiles'].get('large' if large else 'small')
        if not profile:raise ValueError('Native Bowtie 2 large-index executables are required for this reference')
        tool_version=profile['version']
        idxid=hashlib.sha256(('bowtie2-'+tool_version+':'+ref_info['normalized_sha256']).encode()).hexdigest();idxdir=cache/idxid;idx=idxdir/'reference'
        with _guard:lock=_locks.setdefault(idxid,threading.Lock())
        while not lock.acquire(timeout=.2):_check(event)
        try:
            receipt=idxdir/'complete.json';index_suffix='bt2l' if large else 'bt2';required=[idxdir/('reference.'+s+'.'+index_suffix) for s in ('1','2','3','4','rev.1','rev.2')]
            try:record=json.loads(receipt.read_text())
            except (OSError,ValueError):record={}
            valid=(record.get('reference_sha256')==ref_info['normalized_sha256'] and record.get('version')==tool_version and record.get('files')==[p.name for p in required] and all(p.is_file() and p.stat().st_size>0 for p in required))
            if not valid:
                idxdir.mkdir(parents=True,exist_ok=True);save(outdir/'progress.json',{'stage':'building_index'})
                _run(_build_command(profile,threads,ref,idx,large),outdir/'index.log',event,commands)
                if not all(p.exists() for p in required):raise RuntimeError('Bowtie 2 index incomplete')
                save(receipt,{'reference_sha256':ref_info['normalized_sha256'],'version':tool_version,'index_format':index_suffix,'files':[p.name for p in required]})
            else:(outdir/'index.log').write_text('Reused a complete index with matching reference SHA256 and Bowtie 2 version.\n')
        finally:lock.release()
        save(outdir/'progress.json',{'stage':'aligning'});sam=scratch/'alignment.sam'
        cmd=_alignment_command(profile,preset,threads,sample,idx,sam,reads,fragment_max,large)
        _run(cmd,outdir/'alignment.log',event,commands)
        stats={'primary_records':0,'mapped_reads':0,'properly_paired_reads':0,'secondary_records':0,'supplementary_records':0};contigs={s['sequence']:0 for s in ref_info['sequences']}
        save(outdir/'progress.json',{'stage':'summarizing'})
        with sam.open(encoding='ascii') as src,gzip.open(outdir/'alignment.sam.gz','wt',encoding='ascii',newline='\n') as target:
            for line in src:
                _check(event);target.write(line)
                if line.startswith('@'):continue
                cols=line.rstrip('\n').split('\t');flag=int(cols[1])
                if flag&256:stats['secondary_records']+=1;continue
                if flag&2048:stats['supplementary_records']+=1;continue
                stats['primary_records']+=1
                if not flag&4:stats['mapped_reads']+=1;contigs[cols[2]]=contigs.get(cols[2],0)+1
                if flag&2:stats['properly_paired_reads']+=1
        if stats['primary_records']!=qc['reads']:raise RuntimeError('SAM primary record count does not match input reads')
        stats['mapped_fraction']=stats['mapped_reads']/qc['reads']
        with (outdir/'sequence_counts.tsv').open('w',newline='',encoding='utf8') as f:
            w=csv.writer(f,delimiter='\t');w.writerow(['sequence','length','mapped_primary_reads']);w.writerows((s['sequence'],s['length'],contigs[s['sequence']]) for s in ref_info['sequences'])
        save(outdir/'commands.json',commands);save(outdir/'progress.json',{'stage':'complete'})
        result={'schema':'oryvia.read_mapping.v1','tool':tool_status,'executed_profile':profile,'config':cfg,'read_qc':qc,'alignment':stats,'reference':ref_info,'index_reused':valid,'index_format':index_suffix,'index_policy':'64-bit index at normalized FASTA size >= 2 GiB - 200 bytes, covering libsais small-index capacity','files':['alignment.sam.gz','sequence_counts.tsv','input_manifest.json','commands.json','index.log','alignment.log'],'references':[{'title':'Fast gapped-read alignment with Bowtie 2','doi':'10.1038/nmeth.1923','url':'https://doi.org/10.1038/nmeth.1923'}]}
        save(outdir/'mapping_result.json',result);return result
    finally:
        save(outdir/'commands.json',commands)
        # Only job-local temporary files created above are removed.
        if scratch.resolve().parent==outdir.resolve() and scratch.exists():shutil.rmtree(scratch)
        with _guard:_cancel.pop(key,None)
