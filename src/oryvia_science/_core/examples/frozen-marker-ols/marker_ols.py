"""Prepare least-squares requests and predict new accessions from the fitted coefficients."""
import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import defaultdict
from datetime import date
from pathlib import Path

SCHEMA = "oryvia.historical_marker_ols.v1"
MISSING = {"", ".", "NA"}

def tables(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        names = reader.fieldnames or []
        if len(names) != len(set(names)) or not names:
            raise ValueError(f"Invalid header in {path}")
        rows = list(reader)
    if not rows or any(None in row or None in row.values() for row in rows):
        raise ValueError(f"Empty table or inconsistent column counts in {path}")
    return names, rows

def required(columns, names):
    absent = set(names) - set(columns)
    if absent:
        raise ValueError("Missing column(s): " + ", ".join(sorted(absent)))

def token(value):
    if not value or value.strip() != value:
        raise ValueError("Missing identifier or leading/trailing whitespace")
    return value

def number(value):
    n = float(value)
    if not math.isfinite(n):
        raise ValueError("Numeric input must be finite")
    return n

def day(value):
    d = date.fromisoformat(value)
    if value != d.isoformat():
        raise ValueError("Use dates in YYYY-MM-DD format")
    return d

def signature(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()

def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, separators=(",", ":"), allow_nan=False)

def markers(path):
    names, rows = tables(path)
    required(names, ["marker", "counted_allele", "center"])
    cols, centers, identifiers = [], [], set()
    for row in rows:
        marker, allele = token(row["marker"]), token(row["counted_allele"])
        if allele not in ("A","C","G","T") or marker in identifiers:
            raise ValueError("Marker IDs must be unique and counted alleles must be A, C, G or T")
        identifiers.add(marker)
        center = number(row["center"])
        if not 0 <= center <= 2:
            raise ValueError("A diploid dosage center must be between 0 and 2")
        cols.append(marker + ":" + allele); centers.append(center)
    return cols, centers

def dosages(path, cols, centers):
    names, rows = tables(path)
    required(names, ["sample_id", *cols])
    indexed = {}
    for row in rows:
        name = token(row["sample_id"])
        if name in indexed:
            raise ValueError("Repeated genotype ID: " + name)
        values = [None if row[c] in MISSING else number(row[c]) for c in cols]
        if any(v is not None and not 0 <= v <= 2 for v in values):
            raise ValueError("Observed diploid dosages must be between 0 and 2")
        count = sum(v is not None for v in values)
        indexed[name] = (count / len(cols), [0. if v is None else v-c for v,c in zip(values,centers)])
    return indexed

def vector(geno, ident, threshold):
    if ident not in geno or geno[ident][0] < threshold:
        raise ValueError(f"Genotype absent or below required call rate for {ident}")
    return geno[ident][1]

def prepare(args):
    cols, centers = markers(args.markers)
    if not 0 < args.min_call <= 1:
        raise ValueError("Minimum called fraction must be in (0,1]")
    geno = dosages(args.genotypes,cols,centers)
    names, rows = tables(args.history)
    required(names, ["sample_id","group","trial","season","available_date","trait","unit","value"])
    if args.omit_fold is not None: required(names, ["fold"])
    cutoff = day(args.before)
    obs, signatures, member, dates = {}, {}, {}, []
    for row in rows:
        if row["trait"] != args.trait or row["unit"] != args.unit or row["season"] != args.season:
            continue
        ident, grp, trial = map(token,(row["sample_id"],row["group"],row["trial"]))
        fold = token(row["fold"]) if "fold" in row else ""
        if signatures.setdefault(grp,fold) != fold or member.setdefault(ident,grp) != grp:
            raise ValueError("A group crosses folds or a material changes group")
        available = day(row["available_date"])
        if available >= cutoff or (args.omit_fold is not None and fold == args.omit_fold):continue
        key=(ident,trial)
        if key in obs:
            raise ValueError("Expected one historical observation per material and trial")
        obs[key] = (grp,number(row["value"])); dates.append(available)
    if args.omit_fold is not None and args.omit_fold not in signatures.values():
        raise ValueError("Requested held-out fold is absent from the selected history")
    groups = defaultdict(list)
    for (ident,trial),(grp,y) in obs.items():
        groups[grp].append((y,vector(geno,ident,args.min_call)))
    keys=sorted(groups)
    if len(keys) <= len(cols)+1:
        raise ValueError("Need more distinct historical groups than fitted coefficients")
    design=[];ybar=[]
    for grp in keys:
        group=groups[grp]
        ybar.append(math.fsum(y for y,z in group)/len(group))
        design.append([1.]+[math.fsum(v)/len(group) for v in zip(*(z for y,z in group))])
    panel=dict(columns=cols,centers=centers,call_rate=args.min_call,trait=args.trait,unit=args.unit)
    training=dict(schema=SCHEMA,panel=panel,cutoff=cutoff.isoformat(),latest_available=max(dates).isoformat(),season=args.season,
                  omitted_fold=args.omit_fold,training_samples=sorted({s for s,t in obs}),training_groups=keys,training_trials=sorted({t for s,t in obs}))
    training["design_digest"]=signature([keys,design,ybar])
    write_json(args.out,dict(method_id="inference_diagnostics",config={"kind":"residual_projection"},
               payload=dict(sample_ids=keys,design_names=["intercept"]+cols,design=design,outcome=ybar,unit=args.unit,provenance=training)))

def extract(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, mode="rt", encoding="utf-8-sig") as f:
        fit=json.load(f)
    if isinstance(fit,dict) and "analysis" in fit:fit=fit["analysis"]
    p=fit.get("provenance",{})
    if (fit.get("method_id")!="inference_diagnostics" or fit.get("status")!="complete" or fit.get("config",{}).get("kind")!="residual_projection"
        or p.get("schema")!=SCHEMA or fit.get("summary",{}).get("coefficient_identifiability")!="full_rank"):
        raise ValueError("Supply a completed, full-rank native residual_projection result made from prepare")
    beta=[number(v) for v in fit["coefficients"]]
    if len(beta)!=len(p["panel"]["columns"])+1:raise ValueError("Fit dimensions changed")
    return p,beta

def predict(args):
    fits=[extract(p) for p in args.fit]
    pan=fits[0][0]["panel"]; cut=fits[0][0]["cutoff"]
    if any(p["panel"]!=pan or p["cutoff"]!=cut for p,b in fits):
        raise ValueError("Fits must share the marker centers, call-rate rule, trait, unit and cutoff")
    events=defaultdict(set);fingerprints=set()
    for p,b in fits:
        k=(p["omitted_fold"],p["design_digest"])
        if p["omitted_fold"] in events[p["season"]] or k in fingerprints:
            raise ValueError("Duplicate season/fold or repeated training design")
        events[p["season"]].add(p["omitted_fold"]);fingerprints.add(k)
    if len(events)>1 and (not args.mix_seasons or any(v!=next(iter(events.values())) for v in events.values())):
        raise ValueError("Season mixing requires matching fitted fold sets and an explicit request")
    geno=dosages(args.genotypes,pan["columns"],pan["centers"])
    names,rows=tables(args.targets)
    required(names,["sample_id","group","trial","season","forecast_date","trait","unit"])
    if set(names)-{"sample_id","group","trial","season","forecast_date","trait","unit"}:
        raise ValueError("Target manifest only accepts declared identifiers, date, trait and unit")
    training_ids=set().union(*(p["training_samples"] for p,b in fits))
    training_groups=set().union(*(p["training_groups"] for p,b in fits))
    trials=set().union(*(p["training_trials"] for p,b in fits))
    seen=set();out=[]
    for row in rows:
        ident,grp,trial=map(token,(row["sample_id"],row["group"],row["trial"]))
        if (ident,trial) in seen:raise ValueError("Repeated target material and trial")
        seen.add((ident,trial))
        if trial in trials or ident in training_ids or grp in training_groups or day(row["forecast_date"])<day(cut):
            raise ValueError("Target must be a new material/group/trial with a valid post-training forecast date")
        if row["trait"]!=pan["trait"] or row["unit"]!=pan["unit"]:
            raise ValueError("Target trait or units differ from training")
        if row["season"] not in events and not (args.mix_seasons and len(events)>1 and row["season"]=="mixed"):
            raise ValueError("Missing season model for target")
        if len(events)>1 and row["season"]!="mixed":
            raise ValueError("Use a mixed target label when pooling seasons")
        z=vector(geno,ident,pan["call_rate"])
        values=[b[0]+math.fsum(v*w for v,w in zip(z,b[1:])) for _,b in fits]
        out.append(dict(**row,call_rate=geno[ident][0],pred_ols=math.fsum(values)/len(values)))
    with args.out.open("x",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(out[0]),delimiter="\t",lineterminator="\n")
        writer.writeheader();writer.writerows(out)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest="command",required=True)
    fit=subs.add_parser("prepare")
    for name in ("markers","genotypes","history","out"):fit.add_argument("--"+name,required=True,type=Path)
    for name in ("season","trait","unit","before"):fit.add_argument("--"+name,required=True)
    fit.add_argument("--omit-fold");fit.add_argument("--min-call",type=float,default=.8)
    pre=subs.add_parser("predict")
    for name in ("genotypes","targets","out"):pre.add_argument("--"+name,required=True,type=Path)
    pre.add_argument("--fit",action="append",required=True,type=Path);pre.add_argument("--mix-seasons",action="store_true")
    args=parser.parse_args()
    try:
        (prepare if args.command=="prepare" else predict)(args)
    except (KeyError, ValueError, OSError, OverflowError) as exc:
        parser.exit(2,str(exc)+"\n")
def _native_entry():
    main()

