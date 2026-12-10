"""Isolated, version-checked native SuSiE and Bayesian causal forest workers."""
from __future__ import annotations
import hashlib, json, os, subprocess, tempfile
from pathlib import Path
from platform_runtime import find_executable, r_environment, r_library_code, run_bounded

HERE=Path(__file__).resolve().parent
VERSIONS={'susieR':'0.14.2','bcf':'2.0.2'}

def availability(package, root=None):
    if package not in VERSIONS:raise ValueError('Unknown native Bayesian package')
    root=Path(root or HERE)
    extra=', posterior' if package=='bcf' else ''
    setup=f'Install {package} {VERSIONS[package]}, jsonlite{extra} into the explicitly selected R library, and configure the platform-native Rscript'
    exe=find_executable('Rscript','HAP_RSCRIPT','runtime/R/bin/Rscript.exe',root=root)
    if not exe:return {'available':False,'package':package,'required_version':VERSIONS[package],'reason':'Native R is not configured','setup':setup}
    code=r_library_code(root)+f'oryvia_require("{package}");stopifnot(as.character(packageVersion("{package}"))=="{VERSIONS[package]}");cat("ORYVIA_NATIVE_READY")'
    try:
        r=run_bounded([str(exe),'--vanilla','-e',code],capture_output=True,text=True,encoding='utf8',errors='replace',timeout=45,env=r_environment(root),creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        ok=r.returncode==0 and 'ORYVIA_NATIVE_READY' in r.stdout
        return {'available':ok,'package':package,'required_version':VERSIONS[package],'version':VERSIONS[package] if ok else None,'reason':None if ok else r.stderr[-2000:],'setup':setup}
    except (OSError,subprocess.SubprocessError) as e:return {'available':False,'package':package,'required_version':VERSIONS[package],'reason':str(e),'setup':setup}

def run_native(method,payload,config,outdir=None,root=None):
    packages={'bayesian_sparse':'susieR','bayesian_causal_forest':'bcf'}
    if method not in packages:raise ValueError('Unknown native Bayesian method')
    package=packages[method]
    root=Path(root or HERE);ready=availability(package,root)
    if not ready['available']:raise ValueError(package+' '+VERSIONS[package]+' is not ready. '+ready['setup']+'. '+str(ready.get('reason','')))
    temp=tempfile.TemporaryDirectory(prefix='oryvia_bayes_') if outdir is None else None
    work=Path(temp.name) if temp else Path(outdir)
    work.mkdir(parents=True,exist_ok=True)
    try:
        # Rscript reads successive expressions from its file. A software update
        # must not move those offsets while a long MCMC expression is running.
        adapter=(root/'bayesian_adapter.R').read_bytes()
        runtime=(root/'r_runtime.R').read_bytes()
        adapter_snapshot=work/'native_adapter.R';runtime_snapshot=work/'native_runtime.R'
        adapter_snapshot.write_bytes(adapter);runtime_snapshot.write_bytes(runtime)
        implementation={'adapter_sha256':hashlib.sha256(adapter).hexdigest(),
                        'runtime_sha256':hashlib.sha256(runtime).hexdigest(),
                        'adapter_snapshot':adapter_snapshot.name,'runtime_snapshot':runtime_snapshot.name}
        body={'method':method,'payload':payload,'config':config,'implementation':implementation}
        (work/'input.json').write_text(json.dumps(body,ensure_ascii=False,allow_nan=False),encoding='utf8')
        exe=find_executable('Rscript','HAP_RSCRIPT','runtime/R/bin/Rscript.exe',root=root)
        try:
            with (work/'native.log').open('w',encoding='utf8') as log:
                r=run_bounded([str(exe),'--vanilla',str(adapter_snapshot.resolve()),str(root),str(work.resolve())],cwd=work,env=r_environment(root),stdout=log,stderr=subprocess.STDOUT,timeout=config.get('timeout',7200),creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        except subprocess.TimeoutExpired as error:
            raise ValueError('Native '+package+' exceeded its configured time budget; the fit is incomplete') from error
        if r.returncode:raise ValueError('Native '+package+' fit failed: '+(work/'native.log').read_text(encoding='utf8',errors='replace')[-3500:])
        result=json.loads((work/'native_result.json').read_text(encoding='utf8'))
        if result.get('native',{}).get('version')!=VERSIONS[package] or result.get('native',{}).get('package')!=package:raise ValueError('Native result package or version mismatch')
        result['native'].update(implementation)
        (work/'native_result.json').write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8')
        return result
    finally:
        if temp:temp.cleanup()
