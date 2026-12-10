"""Descriptive additive/interaction decomposition on a declared environment matrix.

No replicate-error variance, significance test or genetic causal effect is inferred
from one value per material/environment cell. Original values are retained.
"""
from __future__ import annotations
import csv,hashlib,json,math
from pathlib import Path
import numpy as np
from study_design import _identifier,_value

MAX_CELLS=1_000_000
MAX_ENVIRONMENTS=128
REFERENCES=[
 {'title':'Finlay KW and Wilkinson GN (1963). The analysis of adaptation in a plant-breeding programme. Australian Journal of Agricultural Research 14, 742–754.','url':'https://doi.org/10.1071/AR9630742','use':'Regression on a mean environmental index; implemented on the user-declared input scale, without automatic logarithms.'},
 {'title':'Gauch HG and Zobel RW (1988). Predictive and postdictive success of statistical analyses of yield trials. Theoretical and Applied Genetics 76, 1–10.','url':'https://doi.org/10.1007/BF00288824','use':'Additive effects followed by multiplicative decomposition of interaction; this module provides the descriptive decomposition, not replicated predictive validation.'},
 {'title':'Wricke G (1962). Über eine Methode zur Erfassung der ökologischen Streubreite in Feldversuchen. Zeitschrift für Pflanzenzüchtung 47, 92–96.','url':'https://cran.r-project.org/web/packages/toolStability/toolStability.pdf','use':'Ecovalence sum of squared interaction deviations; original bibliographic reference and formula corroborated by the official toolStability manual.'},
 {'title':'Gauch HG (1988). Model Selection and Validation for Yield Trials with Interaction. Biometrics 44, 705–715.','url':'https://doi.org/10.2307/2531585','use':'Distinction between descriptive fit and validation; no unreplicated F test or automatic predictive rank selection is performed.'}]

def _write(path,columns,rows):
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n');w.writerow(columns);w.writerows(rows)

def _plain(value):
    if isinstance(value,np.ndarray):return _plain(value.tolist())
    if isinstance(value,np.generic):return _plain(value.item())
    if isinstance(value,dict):return {k:_plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [_plain(v) for v in value]
    if isinstance(value,float) and not math.isfinite(value):return None
    return value

def analyze_environment_structure(matrix,sample_ids,environment_metadata,config=None,outdir=None):
    """Rows are unique materials, columns explicitly declared environments.

    Metadata follows matrix column order, with environment_id, phenotype, unit,
    optional trait_id and scale. selected_environments selects a subset before
    complete-row filtering. display_dimensions controls a descriptive low-rank
    reconstruction, never a significant-axis or candidate discovery rule.
    """
    if config is not None and not isinstance(config,dict):raise ValueError('Environment config must be an object')
    cfg=dict(config or {});allowed={'comparable_confirmed','selected_environments','display_dimensions','conditional_slope_se'}
    if set(cfg)-allowed:raise ValueError('Unknown environment settings: '+', '.join(sorted(set(cfg)-allowed)))
    if cfg.get('comparable_confirmed') is not True:raise ValueError('Confirm comparable environments measuring the same phenotype, unit and scale')
    if not isinstance(sample_ids,list) or not isinstance(environment_metadata,list):raise ValueError('Sample IDs and environment metadata must be arrays')
    samples=[_identifier(s,'sample_id') for s in sample_ids]
    if not samples or len(samples)!=len(set(samples)):raise ValueError('Sample identifiers must be unique and nonempty; resolve biological replicates explicitly')
    meta=[]
    for row in environment_metadata:
        if not isinstance(row,dict):raise ValueError('Each environment metadata row must be an object')
        clean={k:_identifier(row.get(k),k) for k in ('environment_id','phenotype','unit')}
        clean['scale']=_identifier(row.get('scale','original'),'scale')
        clean['trait_id']=_identifier(row.get('trait_id',clean['environment_id']),'trait_id')
        meta.append(clean)
    ids=[r['environment_id'] for r in meta]
    if len(set(ids))!=len(ids) or not ids:raise ValueError('Environment identifiers must be unique')
    if len({r['trait_id'] for r in meta})!=len(meta):raise ValueError('Source trait identifiers must be unique')
    if len(samples)*len(ids)>MAX_CELLS or len(ids)>MAX_ENVIRONMENTS:raise ValueError('Environment analysis limit: 1,000,000 input cells and 128 environment columns')
    if not isinstance(matrix,(list,np.ndarray)) or len(matrix)!=len(samples) or any(len(row)!=len(ids) for row in matrix):raise ValueError('Matrix must match sample IDs and environment metadata')
    values=[[_value(v) for v in row] for row in matrix]
    X=np.array([[np.nan if v is None else v for v in row] for row in values],dtype=float)
    chosen=cfg.get('selected_environments',ids)
    if not isinstance(chosen,list) or len(chosen)!=len(set(chosen)) or any(v not in ids for v in chosen):raise ValueError('Selected environments must be unique known IDs')
    if len(chosen)<3:raise ValueError('Select at least three environments')
    indexes=[ids.index(v) for v in chosen];chosen_meta=[meta[j] for j in indexes]
    if any(len({m[k] for m in chosen_meta})!=1 for k in ('phenotype','unit','scale')):raise ValueError('Selected environments must measure the same phenotype, unit and scale')
    if not isinstance(cfg.get('conditional_slope_se',False),bool):raise ValueError('conditional_slope_se must be boolean')
    request=cfg.get('display_dimensions',2)
    if isinstance(request,bool) or not isinstance(request,(int,float)) or not np.isfinite(request) or request!=int(request) or not 0<=request<=MAX_ENVIRONMENTS:raise ValueError('display_dimensions must be an integer between 0 and 128')
    subset=X[:,indexes];keep=np.isfinite(subset).all(axis=1);Y=subset[keep]
    included=[s for s,k in zip(samples,keep) if k]
    excluded=[{'sample_id':samples[i],'reason':'missing_in_selected_environments','missing_environments':[chosen[j] for j in np.flatnonzero(~np.isfinite(subset[i]))]} for i in np.flatnonzero(~keep)]
    if len(included)<3:raise ValueError('At least three complete samples are required across selected environments')
    n,m=Y.shape;mu=float(Y.mean());row_mean=Y.mean(axis=1);col_mean=Y.mean(axis=0)
    interaction=Y-row_mean[:,None]-col_mean[None,:]+mu
    U,s,Vt=np.linalg.svd(interaction,full_matrices=False)
    tol=np.finfo(float).eps*max(Y.shape)*max(1.,float(np.linalg.norm(Y)))
    s[s<tol]=0.;rank=int(np.sum(s>0));r=min(n-1,m-1);U=U[:,:r];s=s[:r];Vt=Vt[:r]
    # Deterministic orientation only; degenerate axes can rotate without changing reconstruction.
    for axis in range(r):
        if U[np.argmax(np.abs(U[:,axis])),axis]<0:U[:,axis]*=-1;Vt[axis]*=-1
    energy=s*s;total_interaction=float(np.sum(interaction**2));effective_zero=total_interaction<=tol**2
    fractions=energy/total_interaction if not effective_zero else np.zeros_like(energy)
    dimensions=min(int(request),rank);low=(U[:,:dimensions]*s[:dimensions])@Vt[:dimensions]
    additive=row_mean[:,None]+col_mean[None,:]-mu;reconstruction=additive+low;residual=Y-reconstruction
    eco=np.sum(interaction**2,axis=1);env_energy=np.sum(interaction**2,axis=0)
    environment_index=col_mean-mu;index_ss=float(environment_index@environment_index);index_variable=index_ss>tol**2
    slopes=(Y-row_mean[:,None])@environment_index/index_ss if index_variable else np.full(n,np.nan)
    fwfit=row_mean[:,None]+slopes[:,None]*environment_index if index_variable else np.full_like(Y,np.nan)
    fwres=Y-fwfit;fw_sse=np.sum(fwres**2,axis=1);conditional_se=np.sqrt((fw_sse/(m-2))/index_ss) if index_variable else np.full(n,np.nan)
    metrics=[{'sample_id':smp,'mean':row_mean[i],'ecovalence':eco[i],'interaction_energy_fraction':eco[i]/total_interaction if not effective_zero else None,
              'finlay_wilkinson_slope':slopes[i],'slope_status':'estimated' if index_variable else 'constant_environment_index',
              'deviation_ss':fw_sse[i],'deviation_rmse':np.sqrt(fw_sse[i]/m),'conditional_slope_se':conditional_se[i] if cfg.get('conditional_slope_se',False) else None,
              'conditional_residual_df':m-2 if index_variable and cfg.get('conditional_slope_se',False) else None} for i,smp in enumerate(included)]
    environments=[{**record,'mean':col_mean[j],'environment_index':environment_index[j],'interaction_energy':env_energy[j]} for j,record in enumerate(chosen_meta)]
    spectrum=[{'axis':i+1,'singular_value':s[i],'interaction_energy':energy[i],'fraction':fractions[i] if not effective_zero else None,'cumulative_fraction':fractions[:i+1].sum() if not effective_zero else None,'displayed':i<dimensions} for i in range(r)]
    scores=U*np.sqrt(s);loadings=Vt.T*np.sqrt(s)
    # GGE removes environmental means only. Material main effects therefore
    # remain in this separate decomposition; AMMI stability metrics stay based
    # on the double-centred interaction above.
    gge_matrix=Y-col_mean[None,:]
    gu,gs,gvt=np.linalg.svd(gge_matrix,full_matrices=False)
    gr=min(n-1,m);gu=gu[:,:gr];gs=gs[:gr];gvt=gvt[:gr]
    gs[gs<tol]=0.
    for axis in range(gr):
        if gu[np.argmax(np.abs(gu[:,axis])),axis]<0:gu[:,axis]*=-1;gvt[axis]*=-1
    gscore=gu*np.sqrt(gs);gload=gvt.T*np.sqrt(gs);ge=gs*gs;gss=float(np.sum(gge_matrix**2))
    gge_spectrum=[{'axis':i+1,'singular_value':float(v),'gge_energy':float(ge[i]),'fraction':float(ge[i]/gss) if gss>tol**2 else None} for i,v in enumerate(gs)]
    canonical={'sample_ids':samples,'metadata':meta,'matrix':values};sha=hashlib.sha256(json.dumps(canonical,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    result={'schema':'oryvia.environment_structure.v1','status':'complete','source_sha256':sha,'input_sample_n':len(samples),'sample_n':n,'environment_n':m,
      'sample_ids':included,'environment_ids':chosen,'phenotype':chosen_meta[0]['phenotype'],'unit':chosen_meta[0]['unit'],'scale':chosen_meta[0]['scale'],
      'config':cfg,'excluded_samples':excluded,'excluded_environment_ids':[v for v in ids if v not in chosen],
      'grand_mean':mu,'sample_metrics':metrics,'environment_metrics':environments,'spectrum':spectrum,
      'gge':{'centering':'environment_mean_only','scaling':'symmetric_sqrt_singular_value','rank':int(np.sum(gs>0)),
             'total_gge_ss':gss,'spectrum':gge_spectrum,'sample_ids':included[:200],'environment_ids':chosen,
             'sample_scores':gscore[:200,:min(10,gr)].tolist(),'environment_loadings':gload[:,:min(10,gr)].tolist(),
             'available_axes':min(10,gr),'scope':'GGE retains material main effects plus interaction; no trial-error test or favourable-direction selection.'},
      'decomposition':{'interaction_rank':rank,'requested_display_dimensions':int(request),'display_dimensions':dimensions,'total_centered_ss':float(np.sum((Y-mu)**2)),
         'sample_main_ss':float(m*np.sum((row_mean-mu)**2)),'environment_main_ss':float(n*np.sum((col_mean-mu)**2)),
         'interaction_ss':total_interaction,'displayed_interaction_ss':float(np.sum(energy[:dimensions])),'reconstruction_residual_ss':float(np.sum(residual**2)),
         'svd_tolerance':tol,'score_scaling':'symmetric sqrt singular value: scores @ loadings.T reconstructs interaction',
         'axis_scope':'Coordinate axes are descriptive. Sign and degenerate-axis rotations do not define biological pathways.'},
      'plot':{'sample_ids':included[:200],'environment_ids':chosen,'input':Y[:200].tolist(),'interaction':interaction[:200].tolist(),
              'reconstruction':reconstruction[:200].tolist(),'sample_scores':scores[:200,:min(10,r)].tolist(),'environment_loadings':loadings[:,:min(10,r)].tolist(),
              'preview_row_limit':200,'available_axes':min(10,r)},
      'inference':{'mode':'descriptive_complete_submatrix','replicate_error_estimated':False,'p_values_generated':False,
          'missingness':'Complete rows across selected environments only; no imputation or deletion of original observations.',
          'dimension_selection':'User display choice capped at numerical rank. Spectrum is descriptive; no predictive or significance-based rank selection.',
          'finlay_wilkinson_scale':'Input scale as explicitly declared; no automatic log transform.',
          'slope_se':'Conditional OLS standard error with fixed estimated environment index and independent equal-variance environment residuals; it excludes uncertainty in the shared index, replicate error and dependence among environments. Not a calibrated replication interval.',
          'ecovalence_scope':'Low ecovalence describes weak interaction; it does not imply a favorable phenotype mean or a genetic association.'},
      'response_phenotypes':{
          'schema':'oryvia.response_phenotypes.v1','table':'response_phenotypes.tsv','id_column':'sample_id',
          'phenotype':chosen_meta[0]['phenotype'],'input_unit':chosen_meta[0]['unit'],'input_scale':chosen_meta[0]['scale'],
          'environment_ids':chosen,'environment_metadata':chosen_meta,'source_matrix_sha256':sha,
          'sample_ids':included,'excluded_sample_ids':[row['sample_id'] for row in excluded],
          'missing_value':'empty cell','sample_scope':'Complete materials across the selected environments; no imputation.',
          'columns':[
              {'column':'response_mean','metric':'mean','unit':chosen_meta[0]['unit'],'formula':'mean_j(Y_ij)','definition':'Mean phenotype across the selected environments.'},
              {'column':'response_slope','metric':'finlay_wilkinson_slope','unit':'dimensionless','formula':'sum_j[e_j (Y_ij - mean_j(Y_ij))] / sum_j(e_j^2)','definition':'Finlay-Wilkinson slope on the estimated mean environment index; missing when that index is constant.'},
              {'column':'response_ecovalence','metric':'ecovalence','unit':'('+chosen_meta[0]['unit']+')^2','formula':'sum_j(I_ij^2)','definition':'Sum of squared double-centered interaction deviations across the selected environments.'},
              {'column':'response_deviation_rmse','metric':'deviation_rmse','unit':chosen_meta[0]['unit'],'formula':'sqrt(mean_j[(Y_ij - mean_j(Y_ij) - b_i e_j)^2])','definition':'Root mean squared deviation from the fitted response line; missing when the environment index is constant.'}],
          'interpretation':'Derived phenotype descriptors on the declared input scale. Select direction and association design separately when reimporting; no association is run by this export.',
          'environment_index':'e_j = mean_i(Y_ij) - mean_ij(Y_ij), estimated from the retained materials.'},
      'references':REFERENCES,'files':[]}
    if outdir is not None:
        out=Path(outdir);out.mkdir(parents=True,exist_ok=True)
        def table(name,columns,rows):_write(out/name,columns,_plain(list(rows)));result['files'].append(name)
        table('original_matrix.tsv',['sample_id',*ids],[[s,*row] for s,row in zip(samples,values)])
        table('environment_metadata.tsv',list(meta[0]),[list(row.values()) for row in meta])
        table('excluded_samples.tsv',['sample_id','reason','missing_environments'],[[x['sample_id'],x['reason'],';'.join(x['missing_environments'])] for x in excluded])
        for name,arr in [('complete_matrix.tsv',Y),('interaction_matrix.tsv',interaction),('display_reconstruction.tsv',reconstruction),('display_residual.tsv',residual)]:table(name,['sample_id',*chosen],[[smp,*arr[i]] for i,smp in enumerate(included)])
        table('sample_metrics.tsv',list(metrics[0]),[list(row.values()) for row in metrics])
        response_columns=result['response_phenotypes']['columns']
        table('response_phenotypes.tsv',['sample_id',*[c['column'] for c in response_columns]],
              [[row['sample_id'],*[row[c['metric']] for c in response_columns]] for row in metrics])
        result['files'].append('response_phenotypes_metadata.json')
        (out/'response_phenotypes_metadata.json').write_text(json.dumps(_plain(result['response_phenotypes']),indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
        table('environment_metrics.tsv',list(environments[0]),[list(row.values()) for row in environments])
        table('singular_spectrum.tsv',list(spectrum[0]),[list(row.values()) for row in spectrum])
        table('sample_scores.tsv',['sample_id',*[f'IPCA{i+1}' for i in range(r)]],[[smp,*scores[i]] for i,smp in enumerate(included)])
        table('environment_loadings.tsv',['environment_id',*[f'IPCA{i+1}' for i in range(r)]],[[env,*loadings[i]] for i,env in enumerate(chosen)])
        table('gge_spectrum.tsv',list(gge_spectrum[0]),[list(row.values()) for row in gge_spectrum])
        table('gge_sample_scores.tsv',['sample_id',*[f'GGE{i+1}' for i in range(gr)]],[[smp,*gscore[i]] for i,smp in enumerate(included)])
        table('gge_environment_loadings.tsv',['environment_id',*[f'GGE{i+1}' for i in range(gr)]],[[env,*gload[i]] for i,env in enumerate(chosen)])
        result['files'].append('environment_structure.json');(out/'environment_structure.json').write_text(json.dumps(_plain(result),indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
    return _plain(result)
