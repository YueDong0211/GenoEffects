"""Opt-in exploratory calculations that never overwrite primary results.

Finite weight-grid sensitivity is a preference analysis, not learned truth or
posterior ranking probability. Matched signals use observed effect/SE vectors
and the native mash fit's error correlation; they are not an extra validation.
"""
from __future__ import annotations
import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import linalg, stats
from mash_effect_covariance import native_model_files, effect_correlations_from_fit


def _plain(x):
    if isinstance(x, dict):return {str(k):_plain(v) for k,v in x.items()}
    if isinstance(x, (list,tuple)):return [_plain(v) for v in x]
    if isinstance(x,np.ndarray):return _plain(x.tolist())
    if isinstance(x,np.integer):return int(x)
    if isinstance(x,np.bool_):return bool(x)
    if isinstance(x,(float,np.floating)):return float(x) if np.isfinite(x) else None
    return x


def _finite(v):
    return v is not None and isinstance(v,(int,float,np.number)) and np.isfinite(v)


def _compositions(total, dimensions):
    if dimensions==1:
        yield (total,)
    else:
        for first in range(total+1):
            for tail in _compositions(total-first,dimensions-1):
                yield (first,)+tail


def simplex_weights(dimensions,steps=4,maximum=2000):
    steps=int(steps)
    if not 1<=steps<=30:
        raise ValueError("Weight-grid steps must be between 1 and 30; they set the exploration resolution, not a significance threshold.")
    count=math.comb(steps+dimensions-1,dimensions-1)
    extra=int(steps%dimensions!=0)
    if count+extra>int(maximum):
        raise ValueError(f"These settings give {count+extra} weight combinations, above the limit of {maximum}. Use fewer grid steps.")
    weights=np.asarray(list(_compositions(steps,dimensions)),float)/steps
    tags=["simplex_grid"]*len(weights)
    if extra:
        weights=np.vstack([weights,np.full(dimensions,1/dimensions)])
        tags.append("equal_weight_reference_added_to_grid")
    return weights,tags


def _percentile(values):
    values=np.asarray(values,float)
    return (stats.rankdata(values,method="average")-1)/(len(values)-1) if len(values)>1 else np.full(len(values),.5)


def _frontier(points):
    # Larger is better on every transformed metric. Equality does not dominate.
    return np.array([not np.any(np.all(points>=x,axis=1)&np.any(points>x,axis=1)) for x in points])


def ranking_sensitivity(result,config=None):
    cfg=dict(config or {})
    top_k=int(cfg.get("top_k",10))
    if top_k<1:raise ValueError("Exploration top-k must be at least 1.")
    steps=int(cfg.get("grid_steps",4))
    maximum=int(cfg.get("max_weight_sets",2000))
    rows=result.get("pattern_rows",[])
    if not rows:return {"status":"unavailable","reason":"The main result de-duplicated by pattern is missing."}
    grouped=defaultdict(list)
    excluded=[]
    for r in rows:
        if r.get("status")!="OK" or not all(_finite(r.get(k)) for k in ("benefit_mean","benefit_q05","risk")):
            excluded.append({"pattern":r.get("pattern"),"trait":r.get("trait"),"reason":"The main model is not estimable or has no finite posterior metric"})
            continue
        checked=(r.get("stability_status")=="checked_all_material_deletions" and r.get("loo_failed_n",0)==0 and _finite(r.get("loo_max_abs_change")))
        group="all_material_deletions_checked" if checked else "stability_unavailable_or_incomplete"
        grouped[(r["trait"],group)].append(r)
    summaries,grids,groups,metric_rows=[],[],[],[]
    for (trait,stratum),rs in sorted(grouped.items()):
        rs=sorted(rs,key=lambda r:r["pattern"])
        fields=["benefit_mean","benefit_q05","risk"]
        signs=[1,1,-1]
        if stratum=="all_material_deletions_checked":fields.append("loo_max_abs_change");signs.append(-1)
        raw=np.array([[r[f] for f in fields] for r in rs],float)
        transformed=raw*np.asarray(signs)
        # Average tied ranks are half-integers. Keep their doubled numerators
        # exact instead of defining ties by a decimal rounding tolerance.
        rank_numerators=np.column_stack([2*stats.rankdata(transformed[:,j],method='average')-2 for j in range(len(fields))]).astype(np.int64)
        count=len(rs)
        percentiles=rank_numerators/(2*(count-1)) if count>1 else np.full_like(rank_numerators,.5,dtype=float)
        weights,tags=simplex_weights(len(fields),steps,maximum)
        grid_coefficients=np.asarray(list(_compositions(steps,len(fields))),dtype=np.int64)
        scores=np.zeros((count,len(weights)))
        k=min(top_k,count)
        ranks=np.zeros_like(scores);shares=np.zeros_like(scores)
        best_tie=np.zeros_like(scores);worst_tie=np.zeros_like(scores)
        for wi,w in enumerate(weights):
            equal=tags[wi]=='equal_weight_reference_added_to_grid'
            coefficients=np.ones(len(fields),dtype=np.int64) if equal else grid_coefficients[wi]
            denominator=2*(count-1)*(len(fields) if equal else steps) if count>1 else 2
            score_numerator=rank_numerators@coefficients if count>1 else np.ones(count,dtype=np.int64)
            scores[:,wi]=score_numerator/denominator
            rank=stats.rankdata(-score_numerator,method="average")
            low=stats.rankdata(-score_numerator,method="min")
            high=stats.rankdata(-score_numerator,method="max")
            share=np.clip((k-low+1)/(high-low+1),0,1)
            ranks[:,wi]=rank;shares[:,wi]=share;best_tie[:,wi]=low;worst_tie[:,wi]=high
            selected=np.flatnonzero(share>0)
            selected=selected[np.argsort(rank[selected],kind="stable")]
            grids.append({"trait":trait,"stratum":stratum,"weight_id":f"W{wi+1:04d}","weights":dict(zip(fields,w.tolist())),"grid_origin":tags[wi],"score_denominator":denominator,"tie_rule":"exact_integer_rank_numerators","top_k":k,"top_patterns":[rs[i]["pattern"] for i in selected[:max(50,2*k)]],"top_patterns_truncated":len(selected)>max(50,2*k),"positive_top_k_share_pattern_n":len(selected),"total_fractional_top_k_mass":float(share.sum())})
        frontier=_frontier(transformed)
        with np.errstate(invalid="ignore",divide="ignore"):
            corr=np.corrcoef(percentiles,rowvar=False) if count>1 else np.full((len(fields),len(fields)),np.nan)
        groups.append({"trait":trait,"stratum":stratum,"pattern_n":count,"criteria":fields,"larger_is_better":[s==1 for s in signs],"weight_set_n":len(weights),"grid_steps":steps,"top_k_requested":top_k,"top_k_effective":k,"percentile_correlation":corr,"constant_criteria":[fields[j] for j in range(len(fields)) if np.ptp(raw[:,j])==0],"pareto_frontier_n":int(frontier.sum()),"scope":"Rank comparisons only within this trait and stability stratum; not between strata."})
        for i,r in enumerate(rs):
            summaries.append({"pattern":r["pattern"],"trait":trait,"hap":r.get("hap"),"members":r.get("members",[]),"stratum":stratum,"main_rank":r.get("rank"),"pattern_n_in_stratum":count,"weight_set_n":len(weights),"top_k":k,"top_k_frequency":float(shares[i].mean()),"rank_median":float(np.median(ranks[i])),"rank_min":float(ranks[i].min()),"rank_max":float(ranks[i].max()),"best_tie_rank":int(best_tie[i].min()),"worst_tie_rank":int(worst_tie[i].max()),"pareto_frontier":bool(frontier[i]),"score_min":float(scores[i].min()),"score_max":float(scores[i].max()),"metric_percentiles":dict(zip(fields,percentiles[i].tolist())),"scope":"finite_weight_grid_sensitivity; not_posterior_probability_or_optimized_true_weights"})
            for j,f in enumerate(fields):
                metric_rows.append({"pattern":r["pattern"],"trait":trait,"stratum":stratum,"criterion":f,"original_value":raw[i,j],"direction":"higher" if signs[j]>0 else "lower","favorable_percentile":percentiles[i,j]})
    return {"status":"complete" if grouped else "no_estimable_pairs","summary":summaries,"weight_grid":grids,"strata":groups,"metric_values":metric_rows,"excluded":excluded,"formula":{"percentile":"u_ij=(average_rank(s_j*x_ij)-1)/(n-1); if n=1, u=.5", "score":"S_i(w)=sum_j w_j*u_ij; w_j>=0, sum(w)=1", "grid":"w_j=k_j/m, integer k_j>=0, sum(k)=m; equal-weight reference added if absent", "score_order_exact":"For n>1, a_ij=2*average_rank_ij-2 is integer; grid ordering uses sum_j a_ij*k_j with common denominator 2*(n-1)*m. Added equal weights use k_j=1,m=criterion_count. No decimal rounding tolerance defines ties.", "top_k_ties":"share_i(w)=clip((k-rank_min_i+1)/(rank_max_i-rank_min_i+1),0,1)","top_k_frequency":"mean_w share_i(w); equal representation of the enumerated grid points, not probability under a learned weight distribution"},"interpretation":["The original main ranking is unchanged; this shows which candidates stay near the top when the evaluation preferences change.","Rank ranges cover only the finite weight grid that was enumerated, not strict bounds over all continuous weights.","Percentiles come from the data; the data do not show any weighting to be true or optimal, and correlated metrics may still carry overlapping information.","Stability is computed separately for fully and partly checked candidates; missing stability is not filled with 0.","Tied candidates share top-k positions when selection frequency is computed, so the top-k shares of each weighting sum exactly to k."]}


def matched_signal(result,dataset,config=None):
    cfg=dict(config or {})
    location=result.get("methods",{}).get("native_output_dir") or result.get("receipt",{}).get("config",{}).get("native_output_dir")
    if not location:
        return {"status":"unavailable","reason":"This run has no native mash error-correlation matrix V; V cannot be reconstructed from posterior means or SDs.","required":"native_mash/SIMPLE_fit.json and EM_fit.json"}
    models,files=native_model_files(result,location)
    if not all(p.is_file() for p in files):
        return {"status":"unavailable","reason":"The source files of the native mash fit are incomplete.","required":[str(p) for p in files]}
    rows=result.get("pattern_rows",[])
    bypattern=defaultdict(dict)
    for r in rows:
        if r.get("status")=="OK":bypattern[r["pattern"]][r["trait"]]=r
    summaries,template_rows,sources,excluded=[],[],[],[]
    for model,path in zip(models,files):
        content=path.read_bytes();fit=json.loads(content)
        traits=fit["traits"]
        if isinstance(traits,str):traits=[traits]
        specific=effect_correlations_from_fit(fit)
        V=None if specific is not None else np.asarray(fit["V"],float)
        t=len(traits)
        directions={}
        for trait in traits:
            choices={r[trait].get("favorable_direction") for r in bypattern.values() if trait in r}
            if not choices or not choices.issubset({"lower","higher"}) or len(choices)!=1:
                raise ValueError(f"The favourable direction for {trait} is inconsistent or missing.")
            directions[trait]=next(iter(choices))
        sign=np.array([-1. if directions[t]=="lower" else 1. for t in traits])
        templates=[("shared_favorable",np.ones(t))]+[(f"trait:{name}",np.eye(t)[i]) for i,name in enumerate(traits)]
        # Optional supplied templates must explicitly name every trait; this
        # avoids interpreting a physical/time sequence from arbitrary columns.
        for name,definition in (cfg.get("templates",{}) or {}).items():
            if set(definition)!=set(traits):raise ValueError(f"Template {name} must contain exactly these trait names.")
            v=np.array([definition[t] for t in traits],float)
            if not np.isfinite(v).all() or not np.any(v):raise ValueError(f"Template {name} is empty or not finite.")
            templates.append((f"custom:{name}",v))
        def metric(matrix):
            if matrix.shape!=(t,t) or not np.isfinite(matrix).all():raise ValueError(f"The V matrix of {model} has invalid dimensions or values.")
            if not np.allclose(matrix,matrix.T,rtol=1e-8,atol=1e-10):raise ValueError(f"The V matrix of {model} is not symmetric; template decomposition stopped.")
            favorable=(matrix+matrix.T)*.5*np.outer(sign,sign)
            factor=linalg.cho_factor(favorable,lower=True,check_finite=True)
            precision=linalg.cho_solve(factor,np.eye(t))
            norms={name:float(c@precision@c) for name,c in templates}
            return favorable,precision,norms,linalg.eigvalsh(favorable)
        V_favorable=Omega=norm=spectra=None
        if specific is None:V_favorable,Omega,norm,spectra=metric(V)
        source={"model":model,"path":str(path.resolve()),"sha256":hashlib.sha256(content).hexdigest(),"traits":traits,"original_error_correlation":V,"favorable_error_correlation":V_favorable,"favorable_signs":dict(zip(traits,sign)),"minimum_eigenvalue":float(spectra.min()) if spectra is not None else None,"condition_number":float(spectra.max()/spectra.min()) if spectra is not None else None,"basis":"observed_adjusted_beta/SE; per-pattern native measurement correlation" if specific is not None else "observed_adjusted_beta/SE; native_mash_noise_correlation","not_original_information_scale":True,
                "measurement_correlation_layout":"effect_specific" if specific is not None else "common",
                "effect_matrix_lookup":"V_pattern_ids and V_by_effect in the source fit file; no common whitening basis" if specific is not None else "V"}
        sources.append(source)
        for pattern,traitrows in sorted(bypattern.items()):
            missing=[t for t in traits if t not in traitrows or not _finite(traitrows[t].get("beta")) or not _finite(traitrows[t].get("se")) or traitrows[t]["se"]<=0]
            if missing:
                if model==models[0]:excluded.append({"pattern":pattern,"missing_traits":missing,"reason":"The template module handles only patterns with beta and SE for every trait; missing values are not filled with 0."})
                continue
            if specific is not None:
                if pattern not in specific:raise ValueError('Effect-specific V does not contain the exact pattern ID')
                V_favorable,Omega,norm,spectra=metric(specific[pattern])
            a=np.array([traitrows[t]["beta"]/traitrows[t]["se"] for t in traits])*sign
            Oa=Omega@a
            Q=float(a@Oa)
            Ts={name:float(c@Oa/math.sqrt(norm[name])) for name,c in templates}
            T_shared=Ts["shared_favorable"]
            Qshape=Q-T_shared*T_shared
            if Qshape < -1e-8*max(1,Q):raise ArithmeticError("The whitened shape energy is clearly negative; check the numerical conditioning.")
            Qshape=max(0.,Qshape)
            shape_fraction=Qshape/Q if Q>0 else None
            r=next(iter(traitrows.values()))
            summaries.append({"pattern":pattern,"hap":r.get("hap"),"members":r.get("members",[]),"model":model,"trait_n":t,"T_shared":T_shared,"Q_total":Q,"Q_shared":T_shared*T_shared,"Q_shape":Qshape,"shape_energy_fraction":shape_fraction,"shared_energy_fraction":1-shape_fraction if shape_fraction is not None else None,"favorable_standardized_effects":dict(zip(traits,a)),"mean_favorable_standardized_effect":float(a.mean()),"scope":"noise_standardized_adjusted_effect_geometry; descriptive_not_additional_independent_evidence",
                "measurement_correlation_layout":"effect_specific" if specific is not None else "common",
                "measurement_error_pattern_id":pattern if specific is not None else None,
                "minimum_error_correlation_eigenvalue":float(spectra.min()),"error_correlation_condition_number":float(spectra.max()/spectra.min())})
            for name,c in templates:
                T=Ts[name]
                alignment=(float(c@Omega@np.ones(t))**2/(norm[name]*norm["shared_favorable"]))
                template_rows.append({"pattern":pattern,"model":model,"template":name,"T":T,"template_energy":T*T,"template_coefficients":dict(zip(traits,c)),"template_metric_norm2":norm[name],"alignment_with_shared_template":float(np.clip(alignment,0,1)),"scope":"standardized_matched_component; templates_overlap_and_energies_must_not_be_summed"})
    return {"status":"complete","models":models,"summary":summaries,"templates":template_rows,"source_receipts":sources,"excluded":excluded,"formula":{"favorable_scaling":"a=D*(beta_hat/SE), V_favorable=D*V_j*D when effect-specific; D=diag(-1 for lower,+1 for higher)","precision":"Omega_j=V_favorable_j^{-1}; each row uses its own metric when supplied", "matched_template":"T_c=(c^T Omega a)/sqrt(c^T Omega c)","total_energy":"Q=a^T Omega a", "shape_energy":"Q_shape=Q-T_ones^2>=0", "template_alignment":"Align(c1,c2)=(c1^T Omega c2)^2/((c1^T Omega c1)(c2^T Omega c2))"},"interpretation":["This module uses the noise-standardised representation of adjusted effects and SEs; it is not a value-by-value replay of the historical sqrt(I)*beta information-scale formula.","A positive T_shared is the shared component towards all declared favourable directions; the total energy Q does not distinguish resistance from susceptibility or better from worse.","Q_shape is the remaining standardised shape energy that the shared template does not explain; it does not by itself indicate a specific mechanism.","Single-trait templates and the shared template are usually not orthogonal, so their energies cannot be added up as a total.","No new significance or discovery threshold was calibrated, so no p values are reported. Each fitted model is computed separately; per-effect V uses each row's own metric, so there is no common whitened coordinate system.","Posterior shrinkage effects are not used here; this is a correlated-noise geometry branch of the original adjusted effects, and the main ranking remains the reference for posterior effects."]}


def run_explorations(dataset,result,config=None):
    cfg=dict(config or {});start=time.time()
    selected=cfg.get("exploration_modules",cfg.get("modules",["ranking_sensitivity","matched_signal"]))
    posterior_extensions={"posterior_value","list_risk","posterior_check"}
    unknown=set(selected)-{"ranking_sensitivity","matched_signal"}-posterior_extensions
    if unknown:raise ValueError("Exploration modules that cannot be computed automatically yet: "+", ".join(sorted(unknown)))
    before=hashlib.sha256(json.dumps(result,ensure_ascii=False,sort_keys=True,allow_nan=False).encode()).hexdigest()
    out={}
    if "ranking_sensitivity" in selected:out["ranking_sensitivity"]=ranking_sensitivity(result,cfg.get("ranking_sensitivity"))
    if "matched_signal" in selected:out["matched_signal"]=matched_signal(result,dataset,cfg.get("matched_signal"))
    after=hashlib.sha256(json.dumps(result,ensure_ascii=False,sort_keys=True,allow_nan=False).encode()).hexdigest()
    if before!=after:raise AssertionError("An exploration module changed the original results unexpectedly.")
    return _plain({"schema":"HAP_WORKSTATION_EXPLORATION_V1","modules":out,"methods":{"rank_grid":"finite_simplex_preference_sensitivity_on_empirical_percentiles","matched_filter":"observed_summary_z_vector_with_native_error_correlation_precision","independent_validation":False,"primary_ranks_changed":False,"parameters":"explicit_numerical_exploration_settings; not_learned_optimal_weights_or_formal_discovery_thresholds"},"receipt":{"seconds":time.time()-start,"source_run_id":result.get("run_id"),"source_result_sha256":before,"config":cfg,"selected_modules":selected,"executed_here":list(out),"delegated_posterior_modules":sorted(set(selected)&posterior_extensions),"original_result_unchanged":True}})
