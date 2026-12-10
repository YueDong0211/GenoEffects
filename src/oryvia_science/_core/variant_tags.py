"""Variant types derived only from explicit allele strings.

Common prefix and suffix bases are removed for classification, without changing
the source alleles, coordinates or effect coding. No population frequency or
phenotype effect is inferred from a sequence-type label.
"""
from __future__ import annotations
import re

def classify_variant(ref, alt):
    r='' if ref is None else str(ref).strip().upper()
    a='' if alt is None else str(alt).strip().upper()
    out={'variant_type':'unknown','variant_type_source':'explicit_REF_ALT',
         'ref_length':len(r) if re.fullmatch('[ACGT]+',r) else None,
         'alt_length':len(a) if re.fullmatch('[ACGT]+',a) else None,
         'length_change':None,'prefix_trim_bp':0,'suffix_trim_bp':0,
         'trimmed_ref':None,'trimmed_alt':None,'variant_type_note':None}
    if not r or not a or r in ('.','-') or a in ('.','-'):
        out['variant_type_note']='missing_or_unanchored_allele';return out
    if ',' in a or ',' in r:
        out['variant_type_note']='multiallelic_record_requires_explicit_split';return out
    if any(x in r+a for x in '<>[]') or a=='*':
        out['variant_type']='symbolic';out['variant_type_note']='symbolic_or_breakend_allele; length_not_inferred';return out
    if not re.fullmatch('[ACGT]+',r) or not re.fullmatch('[ACGT]+',a):
        out['variant_type_note']='ambiguous_or_non_DNA_allele';return out
    out['length_change']=len(a)-len(r)
    if r==a:
        out['variant_type_note']='identical_alleles';return out
    while r and a and r[0]==a[0]:
        r=r[1:];a=a[1:];out['prefix_trim_bp']+=1
    while r and a and r[-1]==a[-1]:
        r=r[:-1];a=a[:-1];out['suffix_trim_bp']+=1
    out['trimmed_ref']=r;out['trimmed_alt']=a
    out['variant_type']='insertion' if not r else 'deletion' if not a else 'SNP' if len(r)==len(a)==1 else 'MNV' if len(r)==len(a) else 'complex'
    return out

# Simple import name for callers that need only this classifier.
classify=classify_variant
