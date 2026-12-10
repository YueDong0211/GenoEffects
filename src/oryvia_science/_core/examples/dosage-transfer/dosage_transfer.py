"""Validate optional fixed-score transfer between diploid genotyping platforms."""
import argparse
import csv
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

SCHEMA = "oryvia.dosage_transfer.v1"
INPUT_KEYS = {"ids","markers","tags","fingerprint_names","direct","fallback","tag_calls","fingerprint"}

def identifiers(a):
    arr=np.asarray(a)
    if arr.ndim!=1 or arr.dtype.kind not in "US" or not len(arr):
        raise ValueError("Provide a nonempty vector of strings")
    names=[x.decode() if isinstance(x,bytes) else str(x) for x in arr]
    if any(not n.strip() or n.strip()!=n for n in names) or len(set(names))!=len(names):
        raise ValueError("IDs must be unique nonempty strings")
    return names

def calls(a,n,p):
    x=np.asarray(a)
    if x.shape!=(n,p) or x.dtype.kind not in "fiu" or not np.isin(x,[-1,0,1,2]).all():
        raise ValueError("Expected a diploid hard-call matrix with values -1, 0, 1 or 2")
    return x.astype(np.int8)

def collection(path,reference=False):
    with np.load(path,allow_pickle=False) as z:
        required=INPUT_KEYS | ({"truth"} if reference else set())
        if set(z.files)!=required:raise ValueError("The genotype archive must contain exactly the declared inputs")
        names={k:identifiers(z[k]) for k in ("ids","markers","tags","fingerprint_names")}
        n=len(names["ids"])
        if set(names["fingerprint_names"]) & (set(names["markers"])|set(names["tags"])):
            raise ValueError("Identity fingerprints must be separate from score loci and tags")
        fields={"direct":"markers","fallback":"markers","tag_calls":"tags","fingerprint":"fingerprint_names"}
        if reference:fields["truth"]="markers"
        return dict(**names,**{k:calls(z[k],n,len(names[v])) for k,v in fields.items()})

def frozen_scores(path,markers):
    j=json.loads(path.read_text(encoding="utf-8-sig"))
    if set(j)!={"markers","scores"} or j["markers"]!=markers:
        raise ValueError("Frozen score allele identifiers and order must match the reference")
    if not j["scores"]:raise ValueError("At least one frozen score is required")
    identifiers([s["id"] for s in j["scores"]])
    for s in j["scores"]:
        if set(s)!={"id","weights","centers","location","scale"}:
            raise ValueError("Each score needs discovery weights, dosage centers and scale")
        w,c=np.array(s["weights"],float),np.array(s["centers"],float)
        if (w.shape!=(len(markers),) or c.shape!=w.shape or not np.isfinite(w).all() or not np.any(w)
            or not np.isfinite(c).all() or np.any((c<0)|(c>2)) or not np.isfinite(s["location"])
            or not np.isfinite(s["scale"]) or s["scale"]<=0):raise ValueError("Invalid frozen score parameters")
    return j["scores"]

def components(x,ids,minimum,concordance):
    parent=list(range(len(ids)))
    def root(i):
        while i!=parent[i]:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    for i in range(len(x)):
        valid=(x[:i]>=0)&(x[i]>=0)
        n=valid.sum(1)
        if np.any(n<minimum):
            raise ValueError("Insufficient shared background calls to separate calibration genetic groups")
        matches=((x[:i]==x[i])&valid).sum(1)
        for j in np.flatnonzero((n>=minimum)&(matches>=concordance*n)):
            parent[root(i)]=root(int(j))
    sets={}
    for i,ident in enumerate(ids):sets.setdefault(root(i),[]).append(ident)
    def order(s):return (0,int(s),s) if s.isdecimal() else (1,s,s)
    keys={k:min(names,key=order) for k,names in sets.items()}
    return np.array([keys[root(i)] for i in range(len(ids))])

def accept(x,y,minimum,purity,min_carriers):
    ok=(x>=0)&(y>=0);count=ok.sum(0);match=((x==y)&ok).sum(0)
    support=np.minimum(((y>0)&ok).sum(0),((y<2)&ok).sum(0))
    return (count>=minimum)&(match>=purity*count)&(support>=min_carriers)

def estimate(reference,train,method):
    y=reference["truth"][train]
    verify=lambda x:accept(x,y,method["min_both"],method["concordance"],method["min_carriers"])
    trusted=verify(reference["direct"][train]);fallback=verify(reference["fallback"][train])
    z=reference["tag_calls"][train].astype(float)
    seen=z>=0; count=seen.sum(0)
    means=np.where(seen,z,0).sum(0)/np.maximum(count,1)
    zb=np.where(seen,z-means,0)
    sd=np.sqrt(np.sum(zb*zb,axis=0)/np.maximum(count,1))
    keep=(count>=method["tag_coverage"]*len(train))&(sd>np.sqrt(np.finfo(float).eps))
    lookup={s:i for i,s in enumerate(reference["markers"])}
    for j,tag in enumerate(reference["tags"]):
        if keep[j] and tag in lookup:
            keep[j]=accept(z[:,j:j+1],y[:,lookup[tag]:lookup[tag]+1],method["min_both"],method["concordance"],method["min_carriers"])[0]
    sd=np.where(keep,sd,1.)
    design=zb[:,keep]/sd[keep]
    # Fit each response only to rows with an observed reference call. Share decompositions for identical masks.
    patterns={}
    for k in range(y.shape[1]):
        mask=y[:,k]>=0
        if mask.any():patterns.setdefault(mask.tobytes(),[]).append(k)
    pieces=[]
    intercept=np.zeros(y.shape[1]);observed=y.max(0)>=0
    for packed,ix in patterns.items():
        mask=np.frombuffer(packed,dtype=bool)
        X=design[mask];Y=y[np.ix_(mask,ix)].astype(float)
        xm=X.mean(0);ym=Y.mean(0);X=X-xm
        eig,vec=np.linalg.eigh(X.T@X)
        proj=vec.T@(X.T@(Y-ym))
        pieces.append((ix,xm,ym,vec,np.maximum(eig,0.),proj))
        intercept[ix]=ym
    return (trusted,fallback,keep,means,sd,observed,intercept,pieces)

def fixed(parts,penalty,nmarkers):
    direct,fallback,keep,means,sd,observed,intercept,pieces=parts
    B=np.zeros((int(keep.sum()),nmarkers));a=intercept.copy()
    for ix,xm,ym,vec,eig,proj in pieces:
        c=vec@(proj/(eig[:,None]+penalty))
        B[:,ix]=c
        a[ix]=ym-xm@c
    return dict(direct_ok=direct,fallback_ok=fallback,keep=keep,tag_mean=means,tag_sd=sd,observed=observed,coef=B,intercept=a)

def apply(model,data,ix):
    x=data["direct"][ix];back=data["fallback"][ix]
    ob=np.where((x>=0)&model["direct_ok"],x,np.where((back>=0)&model["fallback_ok"],back,np.nan))
    keep=model["keep"];t=data["tag_calls"][ix][:,keep]
    z=np.where(t>=0,(t-model["tag_mean"][keep])/model["tag_sd"][keep],0.)
    inferred=np.clip(model["intercept"]+z@model["coef"],0.,2.)
    inferred[:,~model["observed"]]=np.nan
    inferred[~(t>=0).any(axis=1)]=np.nan
    return ob,np.where(np.isfinite(ob),ob,inferred)

def tune(ref,train,folds,opt):
    sums=np.zeros(len(opt["lambdas"]));count=0
    for f in np.unique(folds[train]):
        a=train[folds[train]!=f];b=train[folds[train]==f]
        if not len(a):raise ValueError("Insufficient independent groups for inner validation")
        pieces=estimate(ref,a,opt)
        for k,penalty in enumerate(opt["lambdas"]):
            obs,pred=apply(fixed(pieces,penalty,len(ref["markers"])),ref,b)
            y=ref["truth"][b]
            valid=~np.isfinite(obs)&np.isfinite(pred)&(y>=0)
            if k==0:count+=valid.sum()
            sums[k]+=np.sum(np.square(pred[valid]-y[valid]))
    ix=min(range(len(sums)),key=lambda k:(sums[k],-opt["lambdas"][k]))
    return opt["lambdas"][ix],int(count)

def score(x,spec):
    a=np.where(np.isfinite(x),x,np.asarray(spec["centers"]))
    return (a@np.asarray(spec["weights"])-spec["location"])/spec["scale"]

def paired_ci(values,group,seed):
    _,idx=np.unique(group,return_inverse=True)
    n=np.bincount(idx);v=np.bincount(idx,weights=values)/n
    rng=np.random.default_rng(seed);vals=[]
    for _ in range(100):
        vals.extend(v[rng.integers(0,len(v),(100,len(v)))].mean(1))
    return dict(group_equal_mse_reduction=float(v.mean()),interval=np.quantile(vals,[.025,.975]).tolist())

def fit(args):
    ref=collection(args.reference,True);scores=frozen_scores(args.scores,ref["markers"])
    lam=sorted(set(args.lambdas))
    if (not lam or min(lam)<=0 or not np.isfinite(lam).all() or args.folds<3
       or not 0<args.concordance<=1 or not 0<args.tag_coverage<=1
       or not 0<args.fingerprint_concordance<=1 or args.min_both<1 or args.min_carriers<0 or not 1<=args.min_fingerprint<=len(ref["fingerprint_names"])):
        raise ValueError("Invalid validation parameters or insufficient fingerprint columns")
    opt=dict(min_carriers=args.min_carriers,lambdas=lam,min_both=args.min_both,concordance=args.concordance,tag_coverage=args.tag_coverage)
    labels=components(ref["fingerprint"],ref["ids"],args.min_fingerprint,args.fingerprint_concordance)
    folds=np.array([int.from_bytes(hashlib.sha256(s.encode()).digest()[:4],"little")%args.folds for s in labels])
    if len(np.unique(folds))!=args.folds:raise ValueError("Insufficient genetic groups for the requested fold allocation")
    indices=np.arange(len(labels));base=np.full(ref["truth"].shape,np.nan);imputed=base.copy();stats=[]
    for k in range(args.folds):
        tr=indices[folds!=k];te=indices[folds==k]
        penalty,count=tune(ref,tr,folds,opt);p=estimate(ref,tr,opt);m=fixed(p,penalty,len(ref["markers"]))
        base[te],imputed[te]=apply(m,ref,te)
        stats.append(dict(fold=k,n_train=len(tr),n_validation=len(te),penalty=penalty,inner_unobserved_truth_pairs=count,
                          trusted_direct=[s for s,flag in zip(ref["markers"],m["direct_ok"]) if flag],
                          trusted_fallback=[s for s,flag in zip(ref["markers"],m["fallback_ok"]) if flag],tags_used=int(m["keep"].sum())))
    penalty,count=tune(ref,indices,folds,opt)
    m=fixed(estimate(ref,indices,opt),penalty,len(ref["markers"]))
    si=[];rows=[]
    for s in scores:
        ok=(ref["truth"][:,np.array(s["weights"])!=0]>=0).all(1)
        if ok.sum()<3 or np.unique(labels[ok]).size<3:
            si.append(dict(id=s["id"],n=int(ok.sum()),groups=len(np.unique(labels[ok])),
                           state="diagnostic_only",reason="insufficient_complete_reference_groups",
                           group_equal_mse_reduction=None,interval=[None,None],fold_gains=[],
                           direct_R2=None,reconstructed_R2=None,direct_rmse=None,reconstructed_rmse=None))
            continue
        target=score(ref["truth"][ok],s);baseline=score(base[ok],s);proposed=score(imputed[ok],s)
        eb=baseline-target;ep=proposed-target
        spread=np.sum((target-target.mean())**2)
        out=dict(id=s["id"],n=int(ok.sum()),groups=len(np.unique(labels[ok])),direct_rmse=float(np.sqrt(np.mean(eb**2))),
                 reconstructed_rmse=float(np.sqrt(np.mean(ep**2))),direct_R2=float(1-eb@eb/spread) if spread else None,
                 reconstructed_R2=float(1-ep@ep/spread) if spread else None,**paired_ci(eb**2-ep**2,labels[ok],20261119))
        loss_base,loss_recon=eb**2,ep**2
        fold_values=[]
        for k in range(args.folds):
            take=folds[ok]==k
            if take.any():
                _,where=np.unique(labels[ok][take],return_inverse=True)
                group_loss=np.bincount(where,weights=(loss_base-loss_recon)[take])/np.bincount(where)
                fold_values.append(dict(fold=k,group_equal_mse_reduction=float(group_loss.mean())))
        out["fold_gains"]=fold_values
        out["state"]=("validated_in_reference" if out["interval"][0]>0 and out["reconstructed_R2"] is not None
                      else "diagnostic_only")
        si.append(out)
        rows.extend((ref["ids"][i],labels[i],folds[i],s["id"],y,b,v) for i,y,b,v in zip(indices[ok],target,baseline,proposed))
    score_states={row["id"]:row["state"] for row in si}
    state="validated_in_reference" if all(x=="validated_in_reference" for x in score_states.values()) else "diagnostic_only"
    tag_rates=(ref["tag_calls"][:,m["keep"]]>=0).mean(1) if m["keep"].any() else np.zeros(len(indices))
    meta=dict(minimum_training_tag_fraction=float(tag_rates.min()),schema=SCHEMA,markers=ref["markers"],tags=ref["tags"],fingerprint_names=ref["fingerprint_names"],ids=ref["ids"],
              scores=scores,options=opt,min_fingerprint=args.min_fingerprint,fingerprint_concordance=args.fingerprint_concordance,
              final_penalty=penalty,state=state,score_states=score_states)
    report=dict(schema=SCHEMA,score_comparison=si,outer_folds=stats,state=state,score_states=score_states,final_penalty=penalty,final_inner_count=count,
                reference_sha256=hashlib.sha256(args.reference.read_bytes()).hexdigest(),scores_sha256=hashlib.sha256(args.scores.read_bytes()).hexdigest())
    if args.out.exists():raise ValueError("Choose a new output directory")
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        stage=Path(tmp)/"fit";stage.mkdir()
        np.savez_compressed(stage/"model.npz",metadata=np.array(json.dumps(meta)),fingerprint=ref["fingerprint"],**m)
        (stage/"validation.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
        with (stage/"heldout.tsv").open("w",newline="",encoding="utf-8") as stream:
            w=csv.writer(stream,delimiter="\t",lineterminator="\n");w.writerow(["sample_id","fingerprint_group","outer_fold","score","true","direct_meanfill","reconstructed"]);w.writerows(rows)
        stage.rename(args.out)

def project(args):
    data=collection(args.input)
    with np.load(args.model,allow_pickle=False) as content:
        m={k:content[k] for k in content.files}
    meta=json.loads(str(m.pop("metadata")))
    if meta["schema"]!=SCHEMA or any(data[k]!=meta[k] for k in ("markers","tags","fingerprint_names")):raise ValueError("Marker/tag/fingerprint identity or allele order differs")
    if set(data["ids"])&set(meta["ids"]):raise ValueError("Calibration accessions must use their held-out projections")
    ix=np.arange(len(data["ids"]));raw,dose=apply(m,data,ix)
    tag_rates=(data["tag_calls"][:,m["keep"]]>=0).mean(1) if m["keep"].any() else np.zeros(len(ix))
    rows=[];near=[]
    profile=m["fingerprint"]
    for x in data["fingerprint"]:
        valid=(profile>=0)&(x>=0);n=valid.sum(1);ag=((profile==x)&valid).sum(1)
        rates=np.divide(ag,n,out=np.full(len(n),-1.),where=n>=meta["min_fingerprint"])
        near.append(None if np.any(n<meta["min_fingerprint"]) else float(np.max(rates)))
    for s in meta["scores"]:
        b=score(raw,s);v=score(dose,s)
        score_state=meta["score_states"][s["id"]] if "score_states" in meta else meta["state"]
        if score_state not in ("validated_in_reference","diagnostic_only"):
            raise ValueError("Unrecognized calibration state for "+s["id"])
        called=np.isfinite(raw[:,np.asarray(s["weights"])!=0]).sum(axis=1)
        for i,name in enumerate(data["ids"]):
            flagged=(near[i] is None or near[i]>=meta["fingerprint_concordance"] or tag_rates[i]<=0 or tag_rates[i]<meta["minimum_training_tag_fraction"])
            status="diagnostic_only" if flagged or score_state=="diagnostic_only" else "optional_reconstruction"
            rows.append((name,s["id"],int(called[i]),b[i],v[i],near[i],tag_rates[i],status))
    with args.out.open("x",encoding="utf-8",newline="") as f:
        w=csv.writer(f,delimiter="\t",lineterminator="\n");w.writerow(["sample_id","score","called_after_qc","direct_meanfill","reconstructed","max_calibration_identity","tag_called_fraction","status"]);w.writerows(rows)

def main():
    ap=argparse.ArgumentParser(description=__doc__);sub=ap.add_subparsers(dest="mode",required=True)
    a=sub.add_parser("fit");b=sub.add_parser("project")
    for p,sets in [(a,["reference","scores","out"]),(b,["model","input","out"])]:
        for opt in sets:p.add_argument("--"+opt,type=Path,required=True)
    a.add_argument("--min-carriers",type=int,default=0,help="Minimum training carriers of each allele at a directly comparable locus")
    a.add_argument("--folds",type=int,default=5);a.add_argument("--min-both",type=int,default=30)
    a.add_argument("--concordance",type=float,default=.97);a.add_argument("--tag-coverage",type=float,default=.8)
    a.add_argument("--min-fingerprint",type=int,default=100);a.add_argument("--fingerprint-concordance",type=float,default=.97)
    a.add_argument("--lambdas",type=float,nargs="+",default=[.1,1.,10.,100.])
    args=ap.parse_args()
    try:(fit if args.mode=="fit" else project)(args)
    except (ValueError,KeyError,OSError,OverflowError) as exc:ap.exit(2,str(exc)+"\n")
def _native_entry():
    main()

