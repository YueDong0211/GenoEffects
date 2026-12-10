"""First-stage strength of a frozen score on matched expression scales."""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import re
import tempfile
from pathlib import Path
import numpy as np
from scipy import linalg, stats

spec=importlib.util.spec_from_file_location('scale_sensitivity',Path(__file__).with_name('scale_sensitivity.so'))
core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)

def sha(data):return hashlib.sha256(data).hexdigest()
def encoded(value):return json.dumps(value,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf8')

def read_table(path, optional=()):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        reader=csv.DictReader(stream,delimiter='\t')
        fields=reader.fieldnames or []
        rows=list(reader)
    if not rows or len(fields)!=len(set(fields)) or any(set(row)!=set(fields) or any(v is None or v!=v.strip() or (not v and k not in optional) for k,v in row.items()) for row in rows):
        raise ValueError('Table needs unique headers, complete non-empty aligned values and no surrounding whitespace')
    return fields,rows

def numeric(value):
    num=float(value)
    if not math.isfinite(num):
        raise ValueError('All measurements, covariates and scores must be finite')
    return num

def read_kinship(path,ids):
    if path is None:return None
    fields,rows=read_table(path)
    if fields!=['sample_id',*ids] or [r['sample_id'] for r in rows]!=ids:
        raise ValueError('Kinship row and column IDs must exactly match the sample order')
    return np.array([[numeric(row[k]) for k in ids] for row in rows])

def statistics(beta,se,df):
    if df<1 or se<=0:raise ValueError('Positive residual df and standard error required')
    wald=(beta/se)**2
    if not math.isfinite(wald):raise ValueError('Unrepresentable Wald statistic')
    t=stats.t.ppf(.975,df)
    return dict(beta=float(beta),se=float(se),residual_df=df,F=float(wald),partial_R2=float(wald/(wald+df)),
                model_interval=[float(beta-t*se),float(beta+t*se)],status='estimated')

def individual(path,kinship_path,cohort,score_id):
    fields,rows=read_table(path)
    if not {'sample_id','score'} <= set(fields):raise ValueError('Supply sample_id and frozen score')
    pcs=[x for x in fields if x.startswith('pc_')]
    labels=[x for x in fields if x.startswith('y_')]
    has_counts={'expression','reference'}.issubset(fields)
    if has_counts==bool(labels) or set(fields)-{'sample_id','score',*pcs,*labels,*(['expression','reference'] if has_counts else [])}:
        raise ValueError('Supply expression/reference, or named y_ scales, plus optional pc_ covariates')
    if any(not re.fullmatch(r'y_[A-Za-z][A-Za-z0-9_]*',x) for x in labels):raise ValueError('Invalid response column identifier')
    ids=[r['sample_id'] for r in rows]
    if len(set(ids))!=len(rows) or len(rows)>1200:raise ValueError('Provide one measurement per material and at most 1200 materials per dense fit')
    g=np.array([numeric(r['score']) for r in rows])
    cov=np.array([[numeric(r[k]) for k in pcs] for r in rows])
    K=read_kinship(kinship_path,ids)
    if has_counts:
        x=np.array([numeric(r['expression']) for r in rows]);q=np.array([numeric(r['reference']) for r in rows])
        if np.any(x<0) or np.any(q<=0):raise ValueError('Expression must be nonnegative and library reference strictly positive')
        lx=np.full(len(x),-np.inf);np.log(x,out=lx,where=x>0)
        values={'reported':np.logaddexp(0,lx)/np.log(2),'relative':np.logaddexp(0,lx-np.log(q))/np.log(2)}
    else:
        values={k[2:]:np.array([numeric(r[k]) for r in rows]) for k in labels}
    info={'schema':'oryvia.expression_strength/1','kind':'individual','cohort_id':cohort,'score_id':score_id,
          'n':len(ids),'sample_set_sha256':sha(encoded(sorted(ids))),'source_sha256':sha(path.read_bytes()),
          'kinship_sha256':sha(kinship_path.read_bytes()) if kinship_path else None,'pc_names':pcs,'scales':{}}
    requests={}
    if len(ids)<=cov.shape[1]+2:
        info['scales']={k:{'status':'not_estimable','reason':'insufficient_residual_df'} for k in values}
        return info,requests
    try:
        rotation,s,eigenvalues=core._model_basis(g,cov,K)
    except ValueError as exc:
        if str(exc) not in ('covariates need full rank and residual degrees of freedom','score is constant after adjustment'):
            raise
        info['scales']={k:{'status':'not_estimable','reason':str(exc)} for k in values}
        return info,requests
    X=np.column_stack([np.ones(len(g)),cov,g])
    for name,y in values.items():
        centered=y-y.mean();z=rotation@centered
        if np.linalg.norm(z)<=np.finfo(float).eps*len(y)*max(np.finfo(float).tiny,np.linalg.norm(centered)):
            info['scales'][name]={'status':'not_estimable','reason':'response_has_no_residual_variation'}
            continue
        h=core._profile(z,eigenvalues)
        try:
            fit=core._association(z,s,eigenvalues,h)
        except ValueError as exc:
            if str(exc)!='response has no estimable residual variance':raise
            info['scales'][name]={'status':'not_estimable','reason':str(exc)};continue
        info['scales'][name]=dict(statistics(fit['beta'],fit['se'],fit['residual_df']),h=h)
        if K is None or h==0.:WX,wy=X,y
        else:
            L=linalg.cholesky((1-h)*np.eye(len(y))+h*K,lower=True)
            WX=linalg.solve_triangular(L,X,lower=True); wy=linalg.solve_triangular(L,y,lower=True)
        for mode,design in [('null',WX[:,:-1]),('full',WX)]:
            payload={'sample_ids':ids,'design':design.tolist(),'outcome':wy.tolist(),'unit':name,
                     'provenance':dict(cohort_id=cohort,score_id=score_id,scale=name,h=h,prewhitened=True,model=mode,
                                       source_sha256=info['source_sha256'],sample_set_sha256=info['sample_set_sha256'])}
            requests[name+'-'+mode]=dict(method_id='inference_diagnostics',config=dict(kind='residual_projection'),payload=payload)
    return info,requests

def write_tsv(path, fields, rows):
    with path.open('w', encoding='utf8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def score_rows(path, columns, score_id, identifier, optional=()):
    fields, rows = read_table(path, optional=optional)
    if set(fields) != set(columns):
        raise ValueError(f'Unexpected columns in score table {path.name}')
    matched = {}
    for row in rows:
        if row[identifier] != score_id:
            continue
        sample = row['sample_id']
        if sample in matched:
            raise ValueError(f'Duplicate material in {path.name} for {score_id}: {sample}')
        matched[sample] = row
    return matched


def projected(args, destination):
    fields, observations = read_table(args.table)
    if 'sample_id' not in fields or 'score' in fields:
        raise ValueError('Provide measurements with sample_id and without a score column')
    ids = [row['sample_id'] for row in observations]
    if len(set(ids)) != len(ids) or len(ids) > 1200:
        raise ValueError('Provide one row per material and at most 1200 materials')
    projection_fields = ('sample_id', 'score', 'called_after_qc', 'direct_meanfill', 'reconstructed',
                         'max_calibration_identity', 'tag_called_fraction', 'status')
    projection = score_rows(args.dosage, projection_fields, args.score_id, 'score',
                            optional=('max_calibration_identity',))
    if not projection:
        raise ValueError(f'Score {args.score_id!r} is absent from the projection')
    measured = score_rows(args.measured, ('sample_id', 'score_id', 'value'), args.score_id,
                          'score_id') if args.measured else {}
    value_field = 'reconstructed' if args.use_reconstruction else 'direct_meanfill'
    sources, matched, kept = [], [], []
    for index, observation in enumerate(observations):
        sample = observation['sample_id']
        entry = projection.get(sample)
        status = entry['status'] if entry else 'absent'
        if entry and status not in ('optional_reconstruction', 'diagnostic_only'):
            raise ValueError(f'Unrecognized projection status for {sample}: {status}')
        if sample in measured:
            value, source = measured[sample]['value'], 'measured'
        elif entry is None:
            raise ValueError(f'No matching measured or projected score for material {sample!r}')
        elif status == 'diagnostic_only' or (not args.use_reconstruction and int(entry['called_after_qc']) == 0):
            if not args.omit_diagnostic:
                raise ValueError(f'{sample}: {status}, eligible calls={entry["called_after_qc"]}; review material or use --omit-diagnostic')
            value, source = '', 'excluded'
        else:
            if int(entry['called_after_qc']) < 0:
                raise ValueError(f'Negative called_after_qc for {sample}')
            value, source = entry[value_field], value_field
        if source != 'excluded':
            numeric(value)
            kept.append(index)
            matched.append(dict(observation, score=value))
        sources.append(dict(sample_id=sample, score_id=args.score_id, source=source,
                            projection_status=status, called_after_qc=entry['called_after_qc'] if entry else '',
                            used_value=value))
    if not matched:
        raise ValueError('No eligible matched materials')
    matched_file = destination/'matched.tsv'
    write_tsv(matched_file, ['sample_id','score',*[f for f in fields if f!='sample_id']], matched)
    write_tsv(destination/'score-sources.tsv', list(sources[0]), sources)
    kinship_used = args.kinship
    if args.kinship and len(kept) != len(ids):
        full = read_kinship(args.kinship, ids)
        chosen = [ids[i] for i in kept]
        kinship_used = destination/'matched-kinship.tsv'
        write_tsv(kinship_used, ['sample_id', *chosen],
                  (dict(zip(['sample_id', *chosen], [ids[i], *full[i, kept]])) for i in kept))
    info, requests = individual(matched_file, kinship_used, args.cohort, args.score_id)
    used_sources = {mode:sum(row['source']==mode for row in sources)
                    for mode in ('measured','direct_meanfill','reconstructed','excluded')}
    join = dict(score_id=args.score_id, projected_value=value_field, sources=used_sources,
                drop_diagnostic=args.omit_diagnostic, measurements_sha256=sha(args.table.read_bytes()),
                dosage_sha256=sha(args.dosage.read_bytes()),
                measured_sha256=sha(args.measured.read_bytes()) if args.measured else None,
                original_kinship_sha256=sha(args.kinship.read_bytes()) if args.kinship else None,
                source_audit_sha256=sha((destination/'score-sources.tsv').read_bytes()))
    info['score_join'] = join
    for request in requests.values():
        request['payload']['provenance']['score_join'] = join
    return info, requests


def summaries(path):
    fields,rows=read_table(path)
    keys=['cohort_id','score_id','sample_set_sha256','adjustment_id']
    if set(fields)!={*keys,'scale','effect_unit','beta','se','df'}:raise ValueError('Invalid summary headers')
    grouping={tuple(r[k] for k in keys) for r in rows}
    if len(grouping)!=1 or len({r['scale'] for r in rows})!=len(rows) or not re.fullmatch(r'[0-9a-f]{64}',rows[0]['sample_set_sha256']):
        raise ValueError('Summary rows must declare the same sample set, score and adjustment and distinct scales')
    outputs={}
    for row in rows:
        beta,se,df=numeric(row['beta']),numeric(row['se']),int(row['df'])
        if se<0:raise ValueError('Negative standard error')
        outputs[row['scale']]=dict(statistics(beta,se,df),unit=row['effect_unit']) if se>0 and df>0 else dict(status='not_estimable',reason='nonpositive_se_or_df',unit=row['effect_unit'])
    return {'schema':'oryvia.expression_strength/1','kind':'summary','source_sha256':sha(path.read_bytes()),**dict(zip(keys,next(iter(grouping)))),'scales':outputs},{}
def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='mode',required=True)
    a=sub.add_parser('individual')
    j=sub.add_parser('projected',help='Join a dosage-transfer table to expression measurements by exact material and score IDs')
    j.add_argument('--dosage',type=Path,required=True)
    j.add_argument('--measured',type=Path)
    j.add_argument('--use-reconstruction',action='store_true')
    j.add_argument('--omit-diagnostic',action='store_true')
    for parser in (a,j):
        parser.add_argument('--kinship',type=Path)
        parser.add_argument('--cohort',required=True)
        parser.add_argument('--score-id',required=True)
    b=sub.add_parser('summary')
    for parser in (a,b,j):
        parser.add_argument('--table',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    out=args.out.resolve()
    if out.exists():raise ValueError('Choose a new output directory')
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent,prefix='.oryvia-expression-') as temp:
        parent=Path(temp).resolve()
        if parent.parent!=out.parent:raise RuntimeError('Invalid staging parent')
        dest=parent/'result';dest.mkdir()
        if args.mode=='projected':
            info,requests=projected(args,dest)
        elif args.mode=='individual':
            info,requests=individual(args.table,args.kinship,args.cohort,args.score_id)
        else:
            info,requests=summaries(args.table)
        (dest/'strength.json').write_bytes(encoded(info))
        for name,request in requests.items():(dest/(name+'.json')).write_bytes(encoded(request))
        if out.exists():raise FileExistsError(out)
        os.rename(dest,out)
def _native_entry():
    try:
        main()
    except (ValueError, OSError) as exc:
        import sys
        sys.exit(str(exc))

