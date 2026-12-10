"""Historical REML calibration with location, environment and material effects; no target outcomes."""
from datetime import date
from fractions import Fraction
import math

import numpy as np
from scipy import linalg, optimize, sparse


def _date(s):
    if not isinstance(s,str) or date.fromisoformat(s).isoformat()!=s:
        raise ValueError("Date must use ISO YYYY-MM-DD")
    return date.fromisoformat(s)


def _keys(rows, names):
    if not isinstance(rows,list) or not rows:
        raise ValueError("Nonempty record list required")
    for row in rows:
        if not isinstance(row,dict) or set(row)!=names:
            raise ValueError("A record has missing, unknown or mixed fields")
        for k in names-{"observed","score"}:
            if not isinstance(row[k],str) or not row[k] or row[k].strip()!=row[k]:
                raise ValueError("Identifiers and dates must be unambiguous strings")
        for k in names&{"observed","score"}:
            if isinstance(row[k],bool) or not isinstance(row[k],(int,float)) or not np.isfinite(row[k]):
                raise ValueError("Numeric measurements must be finite")


def _onehot(values, levels):
    return np.column_stack([np.asarray(values)==k for k in levels]).astype(float)


def _numeric_vector(rows, key):
    return np.asarray([float(row[key]) for row in rows], dtype=float)


def _as_float(x):
    try:
        f=float(x)
    except OverflowError:
        return None
    return f if math.isfinite(f) and (f!=0. or not x) else None


def _affine(origin, scale, values):
    out=[]
    for v in values:
        x=float(v)
        f=origin+scale*x
        if not math.isfinite(f):
            f=_as_float(Fraction(origin)+Fraction(scale)*Fraction(x))
        if f is None:raise ValueError("Prediction exceeds the numeric range of its outcome unit")
        out.append(float(f))
    return np.asarray(out)


def _scale(values):
    origin=float(values[0])
    with np.errstate(over="ignore"):
        diff=values-origin
    if not np.all(np.isfinite(diff)):
        origin=0.;diff=values.copy()
    amp=float(np.max(np.abs(diff)))
    return origin,amp,diff/(amp or 1.)


def _identifiable(X,Zparts,names,material_ids):
    # REML sees each random kernel only after removing fixed effects. Detect
    # dependencies in their Gram matrix without constructing n-by-n kernels.
    n=len(X);q=np.linalg.qr(X,mode="reduced")[0]
    zlist=[sparse.csr_matrix(z) for z in Zparts]
    if material_ids is not None:
        zlist.append(sparse.csr_matrix((np.ones(n),(np.arange(n),material_ids)),shape=(n,int(material_ids.max())+1)))
    if not zlist:return []
    kq=[z@(z.T@q) for z in zlist]
    qkq=[q.T@v for v in kq]
    count=len(zlist)
    g=np.zeros((count+1,count+1));g[0,0]=n-X.shape[1]
    for i,zi in enumerate(zlist):
        g[i+1,0]=g[0,i+1]=zi.multiply(zi).sum()-np.trace(qkq[i])
        for j in range(i+1):
            prod=zi.T@zlist[j]
            g[i+1,j+1]=g[j+1,i+1]=prod.multiply(prod).sum()-2*np.sum(kq[i]*kq[j])+np.sum(qkq[i]*qkq[j])
    accepted=[0]
    for i in range(1,count+1):
        ix=accepted+[i]; sub=g[np.ix_(ix,ix)];ds=np.sqrt(np.maximum(sub.diagonal(),0.))
        if ds[-1]<=np.sqrt(np.finfo(float).eps)*max(1.,ds[0]):continue
        corr=sub/np.outer(ds,ds)
        if np.min(np.linalg.eigvalsh(corr))>1.e-10:accepted.append(i)
    return [i-1 for i in accepted[1:]]


def predict(history, targets, unit, score_model=True):
    if type(score_model) is not bool:raise ValueError("score_model must be a boolean")
    fields={"sample_id","group","site","environment","season","score"}
    _keys(history,fields|{"observed","available"})
    _keys(targets,fields|{"forecast_date"})
    if not isinstance(unit,str) or not unit.strip():
        raise ValueError("Declare outcome unit")
    if len(history)>12000 or len(targets)>12000:
        raise ValueError("Historical calibration accepts up to 12000 rows per partition")
    if max(_date(x["available"]) for x in history)>=min(_date(x["forecast_date"]) for x in targets):
        raise ValueError("All historical measurements must precede every forecast")
    if {x["group"] for x in history}&{x["group"] for x in targets} or {x["sample_id"] for x in history}&{x["sample_id"] for x in targets}:
        raise ValueError("Historical and target genetic groups and materials must be disjoint")
    if {x["environment"] for x in history}&{x["environment"] for x in targets}:
        raise ValueError("Forecast environments must have no current-season observations")
    known={}; material={}; pairs=set()
    for r in history+targets:
        key=(r["environment"],r["sample_id"])
        if key in pairs: raise ValueError("Aggregate plot replicates within material and environment")
        pairs.add(key)
        at=(r["site"],r["season"])
        if known.setdefault(r["environment"],at)!=at:
            raise ValueError("Environment identifiers must refer to a unique site and season")
        at=(r["group"],r["score"])
        if material.setdefault(r["sample_id"],at)!=at:
            raise ValueError("A material must retain its original score and group")
    n=len(history)
    a=lambda name:np.array([x[name] for x in history])
    t=lambda name:np.array([x[name] for x in targets])
    sites=sorted(set(a("site")));env=sorted(set(a("environment")));seasons=sorted(set(a("season")))
    if len(env)>160 or len(sites)>80 or len(seasons)>12:
        raise ValueError("Too many environmental categories for this dense small-panel estimator")
    if any(s not in seasons for s in t("season")):
        raise ValueError("A target season has no historical fixed-effect reference")
    _,unique_material=np.unique(a("sample_id"),return_index=True)
    raw_scores=_numeric_vector(history,"score"); target_scores=_numeric_vector(targets,"score")
    sx,amp,normalized=_scale(raw_scores[unique_material]);center=float(normalized.mean());sdrel=float(normalized.std())
    if score_model and sdrel==0:raise ValueError("Historical score has no between-material variation")
    mean=float(_affine(sx,amp,[center])[0]);sd=_as_float(Fraction(amp)*Fraction(sdrel))
    if score_model:
        with np.errstate(over="ignore", invalid="ignore"):
            z=((raw_scores-sx)/amp-center)/sdrel
            zt=((target_scores-sx)/amp-center)/sdrel
        if not np.isfinite(z).all() or not np.isfinite(zt).all():raise ValueError("Target score lies outside representable standardized range")
    else:
        z=np.zeros(n);zt=np.zeros(len(targets))
    levels=seasons[1:]
    fixed=[np.ones(n)]+[(a("season")==s).astype(float) for s in levels]
    pred_fix=[np.ones(len(targets))]+[(t("season")==s).astype(float) for s in levels]
    if score_model: fixed.append(z);pred_fix.append(zt)
    X=np.column_stack(fixed);XT=np.column_stack(pred_fix);p=X.shape[1]
    if n<=p+1 or np.linalg.matrix_rank(X)!=p:
        raise ValueError("Fixed slope requires independent variation beyond seasonal intercepts")
    ori,ys,y=_scale(_numeric_vector(history,"observed"))
    def anchored_rows(slopes):
        # Historical group means receive equal weight within the matched reference.
        # Work in the centered fitting coordinates to retain small score differences.
        train_site=a("site");train_season=a("season");group=a("group");cache={}
        known=set(zip(train_site,train_season))
        out=[]
        for target,score,slope in zip(targets,zt,slopes,strict=True):
            site,season=target["site"],target["season"]
            matched=(site,season) in known
            key=(site if matched else None,season)
            if key not in cache:
                choose=(train_season==season)
                if matched:choose&=(train_site==site)
                labels,ix,counts=np.unique(group[choose],return_inverse=True,return_counts=True)
                weighted=lambda v:float(np.mean(np.bincount(ix,weights=v[choose])/counts))
                cache[key]=(weighted(y),weighted(z),len(labels))
            mu,ref_score,count=cache[key]
            centered_prediction=mu+slope*(score-ref_score)
            out.append(dict(historical_mean=float(_affine(ori,ys,[mu])[0]),
                            anchored_prediction=float(_affine(ori,ys,[centered_prediction])[0]),
                            historical_reference="site_season" if matched else "pooled_season",
                            historical_groups=count))
        return out

    fixed_beta=linalg.lstsq(X,y)[0]
    residual=y-X@fixed_beta
    if ys==0 or np.linalg.norm(residual)<=32*np.finfo(float).eps*max(np.linalg.norm(y),1.)*max(1.,np.linalg.cond(X)):
        pred=_affine(ori,ys,XT@fixed_beta)
        return dict(unit=unit,method="history_in_fixed_effect_space",variances={"residual":None},
                    n_history=n,n_materials=len(unique_material),n_sites=len(sites),n_environments=len(env),
                    score_mean=mean,score_sd=sd,predictions=[{**x,**anchor,"prediction":float(v),"fixed_effect_prediction":float(v),"seen_site":x["site"] in sites} for x,v,anchor in zip(targets,pred,anchored_rows(np.full(len(targets),fixed_beta[-1] if score_model else 0.)),strict=True)],
                    forecast_uncertainty="Historical residual undetectable at working precision; variance components and future precision are unidentified.")
    Zparts=[];Tparts=[];component=[];bounds_note=[]
    def add(name,ztrain,ztest):
        Zparts.append(ztrain);Tparts.append(ztest);component.append(name)
    site_z=_onehot(a("site"),sites); site_t=_onehot(t("site"),sites)
    if len(sites)>1:
        add("site_intercept",site_z,site_t)
    if len(env)>len(sites):
        add("environment_intercept",_onehot(a("environment"),env),np.zeros((len(targets),len(env))))
    elif len(env)>1:
        bounds_note.append("One environment per site: combined intercept is identifiable only under an assumed transfer to later seasons; no independent environmental variance estimate.")
    if score_model and len(sites)>1 and all(np.ptp(z[a("site")==k])>0 for k in sites):
        add("site_slope",site_z*z[:,None],site_t*zt[:,None])
    material_ids,inverse=np.unique(a("sample_id"),return_inverse=True)
    counts=np.bincount(inverse)
    has_mat=bool(np.max(counts)>1)
    names_all=component+(["material_intercept"] if has_mat else [])
    accepted=_identifiable(X,Zparts,names_all,inverse if has_mat else None)
    omitted=[name for i,name in enumerate(names_all) if i not in accepted]
    if omitted:bounds_note.append("Aliased with earlier restricted-covariance components: "+", ".join(omitted))
    has_mat=has_mat and len(component) in accepted
    chosen=[i for i in accepted if i<len(component)]
    Zparts=[Zparts[i] for i in chosen];Tparts=[Tparts[i] for i in chosen];component=[component[i] for i in chosen]
    Z=np.column_stack(Zparts) if Zparts else np.empty((n,0))
    ZT=np.column_stack(Tparts) if Tparts else np.empty((len(targets),0))
    owners=np.repeat(np.arange(len(component)),[v.shape[1] for v in Zparts]).astype(int)
    A=np.column_stack([X,y,Z]);A0=A.T@A
    S=np.zeros((len(material_ids),A.shape[1]));np.add.at(S,inverse,A)
    ga=A.shape[1];B=p+1
    def solve(logpars,full=False):
        pars=np.expm1(logpars)
        rg=pars[-1] if has_mat else 0.
        base=A0-S.T@((rg/(1+rg*counts))[:,None]*S)
        base=(base+base.T)/2.
        nz=Z.shape[1];g=np.sqrt(pars[owners]) if nz else np.array([])
        ldV=float(np.log1p(rg*counts).sum())
        H=base[:B,:B]
        if nz:
            middle=np.eye(nz)+g[:,None]*base[B:,B:]*g
            L=linalg.cho_factor(middle,lower=True,check_finite=False)
            rhs=g[:,None]*base[B:,:B]
            coef=linalg.cho_solve(L,rhs,check_finite=False)
            H=H-rhs.T@coef
            ldV+=2*np.log(np.diag(L[0])).sum()
        HF=linalg.cho_factor(H[:p,:p],lower=True,check_finite=False)
        beta=linalg.cho_solve(HF,H[:p,p],check_finite=False)
        rss=float(H[p,p]-H[p,:p]@beta)
        if rss<=np.finfo(float).eps*max(1.,abs(H[p,p])):
            if full:raise ValueError("Historical residual variance is numerically unidentified")
            return np.inf
        obj=float(ldV+2*np.log(np.diag(HF[0])).sum()+(n-p)*np.log(rss/(n-p)))
        if not full:return obj
        u=g*(coef[:,p]-coef[:,:p]@beta) if nz else np.array([])
        return beta,u,rss/(n-p),obj
    npar=len(component)+int(has_mat)
    cap=np.log1p(1.e6)
    if npar:
        opt=[]; messages=[]
        for start in [.03,.8]:
            sol=optimize.minimize(solve,np.full(npar,np.log1p(start)),method="L-BFGS-B",bounds=[(0.,cap)]*npar,
                                  options={"ftol":2e-11,"gtol":3e-5,"maxiter":260,"maxls":45})
            messages.append(str(sol.message))
            if sol.success and np.isfinite(sol.fun):opt.append(sol)
        if not opt:raise ValueError("REML optimizer failed for both starts: "+" | ".join(messages))
        chosen=min(opt,key=lambda s:s.fun);params=chosen.x
    else:params=np.array([])
    beta,u,rvar,objective=solve(params,True);rr=np.expm1(params)
    names=component+(["material_intercept"] if has_mat else [])
    fit_vars={n:float(v*rvar) for n,v in zip(names,rr)};fit_vars["residual"]=rvar
    vals={n:_as_float(Fraction(v)*Fraction(ys)**2) for n,v in fit_vars.items()}
    if any(v is None for v in vals.values()):bounds_note.append("Original-unit variance out of binary64 range; use fit-unit variance times outcome_scale squared.")
    if np.any(params>cap-1.e-5):bounds_note.append("Variance ratio reached numerical search limit.")
    if any(v==0 for v in vals.values()):bounds_note.append("One or more variance components were estimated exactly at zero.")
    if len(sites)<5:bounds_note.append("Few locations identify the site variance; no precise variance-component interval is implied.")
    predicted=_affine(ori,ys,XT@beta+ZT@u)
    slopes=np.full(len(targets),beta[-1] if score_model else 0.)
    if "site_slope" in component:
        j=component.index("site_slope")
        slopes+=site_t@u[owners==j]
    anchors=anchored_rows(slopes)
    fixed_pred=_affine(ori,ys,XT@beta)
    if not np.all(np.isfinite(predicted)):raise ValueError("Forecast outside representable range")
    return dict(unit=unit,method="gaussian_REML_site_environment",variances=vals, variance_scope="Outcome units squared; site-slope variance is per training SD of the frozen score.",
                standardized_objective=objective,variances_in_fit_units=fit_vars,outcome_scale=ys, numerical_notes=bounds_note, n_history=n,n_materials=len(material_ids),
                n_sites=len(sites),n_environments=len(env), score_mean=mean,score_sd=sd,
                common_slope_original_scale=_as_float(Fraction(float(beta[-1]))*Fraction(ys)/(Fraction(amp)*Fraction(sdrel))) if score_model else None,
                predictions=[{**x,**anchor,"prediction":float(pred),"fixed_effect_prediction":float(fp),"seen_site":x["site"] in sites} for x,pred,fp,anchor in zip(targets,predicted,fixed_pred,anchors,strict=True)],
                forecast_uncertainty="Point predictions and fitted variance components only. Future-year mean, parameter uncertainty and extrapolation error require independent assessment.")

