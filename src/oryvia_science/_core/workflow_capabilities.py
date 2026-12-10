"""Dataset-dependent execution contract shared by all matrix-run callers."""
from __future__ import annotations
import copy

def annotation_labels(annotation):
    raw = annotation.get('og_id') or annotation.get('og') or annotation.get('OG') or ''
    return sorted({label.strip() for label in str(raw).split(';') if label.strip()})


def capabilities(d):
    annotations=d.get('annotations') or []
    if isinstance(annotations, dict):
        annotations=[value if isinstance(value,dict) else {'og':value} for value in annotations.values()]
    return {'core':bool(d.get('sample_ids')) and bool(d.get('trait_names')) and bool(d.get('hap_names')),
            'groups':any(x is not None and str(x).strip() for x in (d.get('groups') or [])),
            'multi_trait':len(d.get('trait_names') or [])>=2,
            'og':any(annotation_labels(a) for a in annotations),
            'annotation':any(a.get('gene_id') or annotation_labels(a) or a.get('reference_label') for a in annotations)}

DEPENDENCIES={'association':['core'],'stability':['core'],'carriers':['core'],
 'subgroup':['core','groups'],'subgroup_signal':['core','groups','multi_trait'],
 'og':['core','og'],'coverage':['core','multi_trait'],'tradeoff':['core','multi_trait'],
 'response':['core','multi_trait'],'annotation':['core','annotation']}

def validate_modules(d,config):
    c=copy.deepcopy(config);selected=c.get('modules',['association'])
    if not isinstance(selected,list) or any(not isinstance(x,str) for x in selected):raise ValueError('modules must be a list of module IDs')
    if set(selected)-set(DEPENDENCIES):raise ValueError('Unknown modules: '+', '.join(sorted(set(selected)-set(DEPENDENCIES))))
    selected=list(dict.fromkeys(['association']+selected));available=capabilities(d)
    missing={m:[k for k in DEPENDENCIES[m] if not available[k]] for m in selected}
    missing={m:v for m,v in missing.items() if v}
    if missing:raise ValueError('Unavailable modules for current data: '+str(missing))
    c['modules']=selected;c['trait_domain']=c.get('trait_domain','general')
    if c['trait_domain'] not in ('general','disease'):raise ValueError('Unknown trait domain')
    c['capabilities']=available;c['mandatory_steps']=['sample_identity_alignment','encoding_and_missingness','source_provenance','association']
    return c
