"""Explicit effect-specific measurement-error correlations for native mash.

SEs specify marginal scales, not cross-trait covariance. Correlations here are
supplied fixed inputs; their scientific correctness is not inferred from SEs.
"""
from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path
import numpy as np

SCHEMA='oryvia.effect_error_correlation.v1'
MAX_CORRELATION_CELLS=2_000_000
KEYS={'schema','pattern_ids','trait_ids','correlations','matrix_type','effect_coordinate',
      'source','estimation_method','same_effect_definition_confirmed'}


def validate_effect_error_correlation(value,pattern_ids,trait_ids):
    if value is None:return None
    if not isinstance(value,dict) or set(value)!=KEYS:
        raise ValueError('effect_error_correlation requires exactly the documented explicit fields')
    if value['schema']!=SCHEMA or value['matrix_type']!='correlation' or value['effect_coordinate']!='raw_association_beta':
        raise ValueError('Effect V must be declared as raw-association-beta measurement-error correlation')
    if value['same_effect_definition_confirmed'] is not True:
        raise ValueError('Effect definitions and coordinates must be explicitly confirmed')
    for key in ('source','estimation_method'):
        if not isinstance(value[key],str) or not value[key].strip():raise ValueError(key+' requires a nonempty source declaration')
    expected=[list(map(str,pattern_ids)),list(map(str,trait_ids))]
    for key,wanted in zip(('pattern_ids','trait_ids'),expected):
        ids=value[key]
        if not isinstance(ids,list) or any(not isinstance(x,str) or not x.strip() for x in ids) or len(ids)!=len(set(ids)) or len(wanted)!=len(set(wanted)) or ids!=wanted:
            raise ValueError(key+' must uniquely match the full effect/SE axes in exact order')
    n,r=len(expected[0]),len(expected[1])
    if n<1 or r<2 or n*r*r>MAX_CORRELATION_CELLS:
        raise ValueError('Effect correlation tensor exceeds the N by R by R budget or has invalid axes')
    raw=value['correlations']
    if not isinstance(raw,list) or len(raw)!=n or any(not isinstance(a,list) or len(a)!=r or any(not isinstance(row,list) or len(row)!=r for row in a) for a in raw):
        raise ValueError('correlations must be an explicit N by R by R list, with no truncation')
    for a in raw:
        for row in a:
            if any(isinstance(x,(bool,np.bool_)) or not isinstance(x,(int,float,np.integer,np.floating)) for x in row):
                raise ValueError('Effect correlations must be real numbers, not strings or booleans')
    try:tensor=np.asarray(raw,dtype=float)
    except (ValueError,OverflowError):raise ValueError('Effect correlations must be finite real numbers') from None
    if not np.isfinite(tensor).all():raise ValueError('Effect correlations must be finite')
    tolerance=64*np.finfo(float).eps*r
    asymmetry=float(np.max(np.abs(tensor-tensor.swapaxes(1,2))))
    if asymmetry>tolerance or np.max(np.abs(np.diagonal(tensor,axis1=1,axis2=2)-1))>tolerance or np.max(np.abs(tensor))>1+tolerance:
        raise ValueError('Each effect correlation must be symmetric with unit diagonal and values in [-1,1]')
    tensor=(tensor+tensor.swapaxes(1,2))*.5
    try:np.linalg.cholesky(tensor)
    except np.linalg.LinAlgError:raise ValueError('Each effect correlation must be positive definite; no ridge/jitter is added') from None
    canonical=copy.deepcopy(value);canonical['correlations']=np.asarray(raw,dtype=float).tolist()
    encoded=json.dumps(canonical,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf8')
    receipt={'schema':SCHEMA,'pattern_ids':expected[0],'trait_ids':expected[1],
        'application_layout':'N_by_R_by_R','native_layout':'R_by_R_by_N','effect_n':n,'trait_n':r,
        'matrix_type':'correlation','effect_coordinate':'raw_association_beta',
        'covariance_definition':'Sigma_j = diag(original_SE_j) V_j diag(original_SE_j); observed-trait principal submatrix for missing traits',
        'source':value['source'],'estimation_method':value['estimation_method'],
        'input_sha256':hashlib.sha256(encoded).hexdigest(),'symmetry_max_error':asymmetry,'symmetry_tolerance':tolerance,
        'declaration_verification':'user_declared_not_independently_verified',
        'uncertainty':'V_j and estimated SE_j conditioned on; their estimation uncertainty and finite residual df are not integrated',
        'jitter_added':False,'scientific_calibration_established':False}
    return {'tensor':tensor,'input':canonical,'receipt':receipt}


def native_model_files(result,location):
    """Actual saved model identities, with the pre-model-list format retained."""
    models=result.get('priors',{}).get('native_mash',{}).get('models') or result.get('methods',{}).get('native_receipt',{}).get('models')
    if isinstance(models,str):models=[models]
    if not models:
        models=['SIMPLE','EM'] if all((Path(location)/f'{m}_fit.json').is_file() for m in ('SIMPLE','EM')) else ['SUPPLIED_V'] if (Path(location)/'SUPPLIED_V_fit.json').is_file() else ['SIMPLE','EM']
    if len(models)!=len(set(models)) or not set(models)<={'SIMPLE','EM','SUPPLIED_V'}:
        raise ValueError('Unsupported or repeated native model identities')
    return list(models),[Path(location)/f'{m}_fit.json' for m in models]


def effect_correlations_from_fit(fit):
    """Indexed supplied correlations; no matrix is guessed for an absent ID."""
    if 'V_by_effect' not in fit:return None
    if 'V' in fit:raise ValueError('Native fit has conflicting common and effect-specific V')
    ids=fit.get('V_pattern_ids');traits=fit.get('traits');values=fit['V_by_effect']
    if not isinstance(ids,list) or len(ids)!=len(set(ids)) or not isinstance(traits,list) or not isinstance(values,list) or len(values)!=len(ids):
        raise ValueError('Native effect-V axes are invalid')
    mapping={}
    for pid,value in zip(ids,values):
        matrix=np.asarray(value,dtype=float)
        if matrix.shape!=(len(traits),len(traits)) or not np.isfinite(matrix).all():raise ValueError('Native effect V dimensions/values are invalid')
        mapping[pid]=matrix
    return mapping
