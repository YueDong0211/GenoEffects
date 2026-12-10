"""Saved-effect geometry, posterior state agreement and conditional rank ranges.

Model settings stay separate. Geometry uses complete profiles on a declared
commensurate scale; three-state agreement uses exact saved probabilities or
Gaussian mixture marginals, retaining atoms at zero.
"""
from __future__ import annotations
import csv
import copy
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import time
import numpy as np
from scipy.linalg import orth, svdvals
from scipy.special import ndtr
from numeric_result import legacy_json_value as plain
from posterior_numeric import gaussian_mixture_mean_sd

SCHEMA = "oryvia.crossdisciplinary.v1"
REFERENCES = [
    {"id": "Hill1973", "title": "Diversity and Evenness: A Unifying Notation and Its Consequences", "url": "https://doi.org/10.2307/1934352", "supports": "Inverse-Simpson effective number; applied here to normalized absolute effect amplitudes."},
    {"id": "BjorckGolub1973", "title": "Numerical Methods for Computing Angles Between Linear Subspaces", "url": "https://doi.org/10.1090/S0025-5718-1973-0348991-3", "supports": "Principal angles from singular values of orthonormal cross-products."},
    {"id": "KnyazevArgentati2002", "title": "Principal Angles between Subspaces in an A-Based Scalar Product: Algorithms and Perturbation Estimates", "url": "https://doi.org/10.1137/S1064827500377332", "supports": "Stable principal angles from paired cosine and residual-sine singular values."},
    {"id": "Urbut2019", "title": "Flexible statistical methods for estimating and testing effects in genomic studies with multiple conditions", "url": "https://doi.org/10.1038/s41588-018-0268-8", "supports": "Multivariate adaptive shrinkage and model-conditional posterior summaries."},
    {"id": "mashr", "title": "Introduction to mashr", "url": "https://stephenslab.github.io/mashr/articles/intro_mash.html", "supports": "Saved posterior mean and uncertainty semantics."},
    {"id": "scipySubspaces", "title": "SciPy subspace_angles", "url": "https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.subspace_angles.html", "supports": "Numerical subspace comparison."},
]
FORMULAS = {'response_geometry': [{'id': 'B04.1',
                        'latex': 'RMS_h=\\sqrt{R^{-1}\\sum_{s=1}^{R}\\mu_{hs}^{2}}',
                        'meaning': 'RMS of the saved posterior mean profile; amplitude in the declared effect '
                                   'units.',
                        'symbols': ['h: one submitted pattern/alias-group hypothesis; s=1,…,R: selected '
                                    'condition or trait; μ_hs: saved posterior mean on a declared common '
                                    'favorable-effect scale.',
                                    'R: number of conditions, not simulated repetitions, sample size or '
                                    'independent discoveries; RMS_h is the Euclidean norm of the saved mean '
                                    'profile divided by √R.',
                                    'Each model setting is summarized separately. Profiles missing any '
                                    'selected condition are excluded with reasons, rather than filled with '
                                    'zeros.'],
                        'units': 'RMS and μ_hs have the same common effect unit. A comparison across traits '
                                 'requires commensurate units and the same effect estimand; a checkbox records '
                                 'this declaration rather than proving it.',
                        'assumptions': ['Saved means already use the declared favorable-effect orientation; '
                                        'direction labels are checked for compatibility and do not themselves '
                                        'flip supplied numbers.',
                                        'The profile is complete on the selected conditions and comparable '
                                        'scale. This is amplitude of posterior means, without uncertainty '
                                        'propagation, a causal target or a sample-size correction.'],
                        'reference_urls': ['https://doi.org/10.1038/s41588-018-0268-8',
                                           'https://stephenslab.github.io/mashr/articles/intro_mash.html']},
                       {'id': 'B04.2',
                        'latex': 'p_{hs}=|\\mu_{hs}|/\\sum_t|\\mu_{ht}|,\\qquad '
                                 'N_{\\mathrm{eff},h}=\\left(\\sum_s p_{hs}^{2}\\right)^{-1}',
                        'meaning': 'Effective number of equally weighted conditions contributing absolute mean '
                                   'effect.',
                        'symbols': ['a_h=Σ_t|μ_ht|>0: total absolute saved-mean amplitude across the R '
                                    'conditions; p_hs=|μ_hs|/a_h is its normalized nonnegative share.',
                                    'N_eff,h=(Σ_sp_hs²)⁻¹ lies in [1,R] for a nonzero profile; it equals R for '
                                    'equal absolute amplitudes and one when a single condition carries all '
                                    'amplitude.',
                                    'This is an inverse-Simpson/Hill number applied to deterministic '
                                    'normalized effect amplitudes, not a count of independent samples or '
                                    'nonzero causal pathways.'],
                        'units': 'p_hs is dimensionless and N_eff,h is an effective condition count. '
                                 'Multiplying a complete profile by a common nonzero unit factor leaves both '
                                 'unchanged.',
                        'assumptions': ['The same commensurate complete profile as the RMS summary is used; '
                                        'the denominator must be positive.',
                                        'All-zero mean profiles return no effective count rather than '
                                        'assigning a uniform distribution. The descriptive shares do not use '
                                        'posterior sign probability or uncertainty.'],
                        'reference_urls': ['https://doi.org/10.2307/1934352']},
                       {'id': 'B04.3',
                        'latex': 'C_h=\\frac{|\\sum_s\\mu_{hs}|}{\\sum_s|\\mu_{hs}|},\\qquad K_h=1-C_h',
                        'meaning': 'C is directional coherence; K is cancellation. Undefined for an all-zero '
                                   'profile.',
                        'symbols': ['C_h: absolute net signed saved-mean amplitude divided by total absolute '
                                    'amplitude; K_h=1−C_h: cancellation fraction.',
                                    'μ_hs: saved favorable-direction mean for condition s; Σ_s|μ_hs| must be '
                                    'positive. Both ratios lie in [0,1] by the triangle inequality.',
                                    'C_h=1 means no cancellation among the nonzero means, including a '
                                    'uniformly unfavorable profile; C_h=0 means exact cancellation of positive '
                                    'and negative means.'],
                        'units': 'Coherence and cancellation are dimensionless descriptive ratios and '
                                 'invariant to a common nonzero scale factor. They are not probabilities, '
                                 'calibrated confidence scores or effect magnitudes.',
                        'assumptions': ['All selected conditions share the declared effect scale and estimand; '
                                        'zero profiles leave these ratios undefined.',
                                        'Means with the same sign are directionally coherent even when they '
                                        'are unfavorable. No independence across conditions or biological '
                                        'mechanism follows from coherence.'],
                        'reference_urls': ['https://doi.org/10.1038/s41588-018-0268-8',
                                           'https://stephenslab.github.io/mashr/articles/intro_mash.html']},
                       {'id': 'M26.diagonal',
                        'latex': 'E(\\|B_h\\|^2\\mid D)=\\sum_s\\mu_{hs}^{2}+\\sum_s\\sigma_{hs}^{2}',
                        'meaning': 'Exact marginal second-moment identity for the identity metric; no '
                                   'cross-condition covariance is needed.',
                        'symbols': ['B_h=(B_h1,…,B_hR)ᵀ: vector of saved posterior condition effects; D: the '
                                    'conditioning data and fitted model setting.',
                                    'μ_hs=E(B_hs|D); σ_hs²=Var(B_hs|D): marginal posterior variance. The saved '
                                    'sd must denote posterior SD, not a sampling SE or Student scale.',
                                    '‖B_h‖²=Σ_sB_hs² uses the identity metric; applying E(B²)=E(B)²+Var(B) '
                                    'coordinatewise gives this exact second-moment identity.',
                                    'root_expected_mean_square is √(E‖B_h‖²/R); it differs from RMS of μ '
                                    'alone. No joint covariance is needed for this unprojected identity '
                                    'metric.'],
                        'units': 'Squared norm, mean-profile energy and summed marginal variances have squared '
                                 'common-effect units; their square roots have common-effect units. Retained log '
                                 'energies are natural logarithms relative to one squared declared effect unit.',
                        'assumptions': ['Every selected marginal has a finite mean and variance and a complete '
                                        'profile; any unavailable SD makes uncertainty-energy quantities '
                                        'unavailable.',
                                        'Normalized norms retain representable amplitudes even when squared '
                                        'energy is outside numeric range. Such energy retains an explicit '
                                        'overflow/underflow status and its finite log; exact zero is separate.',
                                        'The identity metric is essential. A projected or general quadratic '
                                        'metric can require cross-condition covariance, which this module does '
                                        'not reconstruct from marginal SDs.',
                                        'This identity does not provide a probability of a joint response, a '
                                        'mechanism score or independent validation.'],
                        'reference_urls': ['https://doi.org/10.1038/s41588-018-0268-8',
                                           'https://stephenslab.github.io/mashr/articles/intro_mash.html']},
                       {'id': 'M26.fraction',
                        'latex': 'F_{\\mathrm{unc},h}=\\frac{\\sum_s\\sigma_{hs}^{2}}{\\sum_s\\mu_{hs}^{2}+\\sum_s\\sigma_{hs}^{2}}',
                        'meaning': 'Fraction of expected squared magnitude contributed by marginal '
                                   'uncertainty; not a calibrated confidence score.',
                        'symbols': ['F_unc,h: ratio of marginal uncertainty energy Σ_sσ_hs² to expected '
                                    'squared effect magnitude Σ_sμ_hs²+Σ_sσ_hs².',
                                    'μ_hs and σ_hs: saved posterior mean and actual posterior SD for each '
                                    'selected condition; the denominator must be positive.',
                                    'The numerator and denominator are descriptive posterior second moments. '
                                    'F_unc,h∈[0,1] when these finite quantities are resolved.'],
                        'units': 'The fraction is dimensionless; both energies have squared common-effect '
                                 'units. It is invariant to a common unit rescaling, with no universal '
                                 'biological cutoff.',
                        'assumptions': ['All selected means and marginal variances are present and finite on a '
                                        'common scale; an exactly zero total leaves the ratio undefined.',
                                        'A small ratio means the saved model has relatively small marginal '
                                        'variance compared with its means. It does not certify true-effect '
                                        'accuracy, calibration, sign correctness or uncertainty between '
                                        'alternative fitted models.'],
                        'reference_urls': ['https://doi.org/10.1038/s41588-018-0268-8',
                                           'https://stephenslab.github.io/mashr/articles/intro_mash.html']},
                       {'id': 'SVD.structure',
                        'latex': 'M^{(a)}=U^{(a)}D^{(a)}V^{(a)\\top},\\quad '
                                 '\\cos\\theta_j=\\sigma_j(V_r^{(a)\\top}V_r^{(b)})',
                        'meaning': 'Principal angles compare condition subspaces without matching axis signs '
                                   'or labels.',
                        'symbols': ['M^(a),M^(b)∈Rᴴˣᴿ: saved mean matrices for the same H shared complete '
                                    'patterns and R selected conditions in two model settings.',
                                    'M=UDVᵀ: thin singular value decomposition; columns of V_r∈Rᴿˣʳ are '
                                    'orthonormal bases for leading r-dimensional condition subspaces.',
                                    'σ_j(V_r^(a)ᵀV_r^(b))∈[0,1]: singular values of the cross-basis product; '
                                    'θ_j∈[0,π/2] are principal angles. Internal formulas use radians and '
                                    'exported angles are degrees.',
                                    'Supported r runs from one to the smaller recorded numerical rank. '
                                    'Centering is explicitly none or per-pattern row centering; missing shared '
                                    'profiles are excluded.',
                                    'Boundary singular-value gaps and rank tolerances are returned. A tied or '
                                    'nearly tied boundary can make the selected leading-r subspace unstable '
                                    'even though the SVD itself is numerically resolved.'],
                        'units': 'Singular values D have common-effect units; V bases, cosine values and '
                                 'energy fractions are dimensionless. Principal angles are angular '
                                 'measurements and are exported in degrees.',
                        'assumptions': ['Both matrices use exactly the same ordered shared patterns, condition '
                                        'axes, scale, effect estimand and declared centering.',
                                        'No axis-sign or axis-label matching is needed within each subspace. '
                                        'The method reports every supported rank rather than selecting an '
                                        'optimal latent-factor rank.',
                                        'Geometry concerns saved posterior means. It does not fit a '
                                        'factor-analysis noise model, propagate posterior subspace uncertainty '
                                        'or provide significance of a principal angle.'],
                        'reference_urls': ['https://doi.org/10.1090/S0025-5718-1973-0348991-3',
                                           'https://doi.org/10.1137/S1064827500377332',
                                           'https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.subspace_angles.html']},
                       {'id': 'SVD.overlap',
                        'latex': 'O_r=r^{-1}\\|V_r^{(a)\\top}V_r^{(b)}\\|_F^2,\\quad '
                                 'd_r^2=r-\\|V_r^{(a)\\top}V_r^{(b)}\\|_F^2',
                        'meaning': 'Normalized projector overlap and squared chordal distance, shown for every '
                                   'supported rank.',
                        'symbols': ['r: common supported subspace dimension; V_r^(a),V_r^(b)∈Rᴿˣʳ: orthonormal '
                                    'bases in the same condition coordinate system.',
                                    'O_r=r⁻¹Σ_jcos²θ_j∈[0,1]: normalized projector overlap; '
                                    'd_r²=Σ_jsin²θ_j∈[0,r]: squared chordal distance.',
                                    'Equivalently, with P_a=V_r^(a)V_r^(a)ᵀ and P_b analogously, '
                                    'd_r²=½‖P_a−P_b‖_F² and O_r=tr(P_aP_b)/r.',
                                    '‖·‖_F is Frobenius norm; all supported ranks are shown together with '
                                    'reconstruction energy, rank tolerances and boundary gaps.'],
                        'units': 'Overlap and squared chordal distance are dimensionless. The latter has range '
                                 '[0,r] and is not an angle, p-value or a sampling distance in phenotype '
                                 'units.',
                        'assumptions': ['Bases have equal dimension r and orthonormal columns on the same R '
                                        'conditions; coordinate-specific trait rescaling changes the '
                                        'comparison geometry.',
                                        'Identical subspaces give overlap one and distance zero. Agreement can '
                                        'reflect common fitted structure or shared model assumptions and is '
                                        'not independent replication evidence.'],
                        'reference_urls': ['https://doi.org/10.1090/S0025-5718-1973-0348991-3',
                                           'https://doi.org/10.1137/S1064827500377332',
                                           'https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.subspace_angles.html']}],
 'sign_state_agreement': [{'id': 'B05.1',
                           'latex': 'P_h^{(a)}=(P(B_h<0),P(B_h=0),P(B_h>0))',
                           'meaning': 'Three mutually exclusive sign states on the same declared '
                                      'favourable-effect scale.',
                           'symbols': ['h (and condition s when applicable): one matched saved effect; a: '
                                       'fitted model setting; B_h^(a): already favorably oriented posterior '
                                       'effect in that setting.',
                                       'P_- =P(B<0), P_0=P(B=0), P_+=P(B>0) are three disjoint masses summing '
                                       'to one. Continuous Gaussian components contribute zero exact point '
                                       'mass; zero-SD atoms can contribute it.',
                                       'The module accepts explicitly saved exact sign probabilities or '
                                       'calculates them from the saved Gaussian mixture including atoms; it '
                                       'does not infer them from mean and SD alone.'],
                           'units': 'All three entries are dimensionless posterior probabilities. The zero '
                                    'state means an exact atom at zero, not a confidence interval containing '
                                    'zero or an unspecified near-zero tolerance.',
                           'assumptions': ['The same pattern, condition, estimand, effect orientation and '
                                           'scale are matched across settings; saved direction labels alone do '
                                           'not reorient means/probabilities.',
                                           'Probabilities are conditional on each saved fitted setting. '
                                           'Missing exact sign-state information is retained as an exclusion '
                                           'rather than reconstructed with a Gaussian approximation.'],
                           'reference_urls': ['https://doi.org/10.1038/s41588-018-0268-8',
                                              'https://stephenslab.github.io/mashr/articles/intro_mash.html']},
                          {'id': 'B05.2',
                           'latex': 'TV(P,Q)=\\tfrac12\\sum_{z\\in\\{-,0,+\\}}|P_z-Q_z|,\\qquad '
                                    'A=\\sum_z\\min(P_z,Q_z)=1-TV(P,Q)',
                           'meaning': 'Shared sign-state mass between settings. High agreement may reflect '
                                      'shared null or adverse evidence.',
                           'symbols': ['P,Q∈[0,1]³: matched normalized sign-state distributions under two '
                                       'saved settings on the states {−,0,+}.',
                                       'TV(P,Q)=½Σ_z|P_z−Q_z|∈[0,1]: total-variation distance on this '
                                       'three-state space; A=Σ_zmin(P_z,Q_z) is shared probability mass.',
                                       'The exact identity A=1−TV follows by summing min(p,q)=(p+q−|p−q|)/2 '
                                       'and using ΣP=ΣQ=1.',
                                       'Shared adverse, null and favorable masses are returned separately; '
                                       'high total A can be caused entirely by shared null or adverse '
                                       'probability.'],
                           'units': 'TV and A are dimensionless probability-distribution comparisons, with no '
                                    'default significance cutoff. They do not measure effect amplitude or '
                                    'joint dependence between candidate genes.',
                           'assumptions': ['Both complete three-state distributions describe the same oriented '
                                           'effect under saved settings; the settings are compared, not '
                                           'treated as independent observations.',
                                           'A is an algebraic overlap of marginals, not the probability that '
                                           'two independent or correlated true effects agree under a new joint '
                                           'model.',
                                           'The source references support underlying saved posterior '
                                           'semantics; the three-state overlap identity is calculated directly '
                                           'and imports no biological-agreement theorem.'],
                           'reference_urls': ['https://doi.org/10.1038/s41588-018-0268-8',
                                              'https://stephenslab.github.io/mashr/articles/intro_mash.html']},
                          {'id': 'B05.3',
                           'latex': 'A^+_{hs}=\\min(P^{(a)}(B_{hs}>0),P^{(b)}(B_{hs}>0))',
                           'meaning': 'Shared favourable-state mass, retained separately from total agreement.',
                           'symbols': ['P^(a)(B_hs>0),P^(b)(B_hs>0): strict favorable-state probabilities for '
                                       'matched pattern h and condition s under settings a,b.',
                                       'A_hs^+=min(P_+^(a),P_+^(b)): the portion of favorable-state '
                                       'probability shared by both marginal distributions.',
                                       'This is one state’s contribution to total overlap A, retained '
                                       'separately from shared zero and adverse mass.'],
                           'units': 'A_hs^+ is dimensionless probability mass. It is neither a favorable '
                                    'effect size nor the probability of joint success in two settings.',
                           'assumptions': ['Both saved effects already use the same favorable orientation, '
                                           'scale and estimand and have exact sign-state probabilities.',
                                           'Taking a minimum does not combine likelihoods, multiply '
                                           'independent evidence or create a posterior consensus. The output '
                                           'remains a model-sensitivity description.'],
                           'reference_urls': ['https://doi.org/10.1038/s41588-018-0268-8',
                                              'https://stephenslab.github.io/mashr/articles/intro_mash.html']}]}



def digest(value):
    return hashlib.sha256(json.dumps(plain(value),sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode()).hexdigest()


def number(value, name, optional=False):
    if value is None and optional: return None
    if isinstance(value,bool): raise ValueError(name+" must be numeric")
    try: result=float(value)
    except (TypeError,ValueError): raise ValueError(name+" must be finite") from None
    if not math.isfinite(result): raise ValueError(name+" must be finite")
    if isinstance(value, str) and result == 0:
        # This field is explicitly numeric; identifier strings never enter here.
        from io_tables import _number
        _number(value, set(), name)
    return result


def _mixture_row(c,metadata):
    w=np.asarray(c["weights"],float);mu=np.asarray(c["means"],float);sd=np.asarray(c["sds"],float)
    if not (w.ndim==mu.ndim==sd.ndim==1 and len(w)==len(mu)==len(sd) and len(w)>0):
        raise ValueError("Mixture component dimensions differ")
    if not (np.isfinite(w).all() and np.isfinite(mu).all() and np.isfinite(sd).all()) or (w<0).any() or (sd<0).any():
        raise ValueError("Invalid saved posterior mixture")
    if not np.isclose(w.sum(),1,rtol=1e-8,atol=1e-10): raise ValueError("Mixture weights do not sum to one")
    w=w/w.sum();nz=sd>0;mean,posterior_sd=gaussian_mixture_mean_sd(w,mu,sd)
    neg=float(w[nz]@ndtr(-mu[nz]/sd[nz])+w[~nz]@(mu[~nz]<0))
    zero=float(w[(sd==0)&(mu==0)].sum())
    positive=float(w[nz]@ndtr(mu[nz]/sd[nz])+w[~nz]@(mu[~nz]>0))
    # Three disjoint states exhaust the original mixture. Floating sums of
    # components can exceed one by one ulp even with normalized weights.
    total = math.fsum((neg, zero, positive))
    neg, zero, positive = neg/total, zero/total, positive/total
    return {"pattern":c["pattern"],"trait":c["trait"],"model":c.get("model","single_trait_EB"),
      "hap":c.get("hap",metadata.get("hap")),"members":copy.deepcopy(c.get("members",metadata.get("members",[]))),
      **{key:copy.deepcopy(metadata[key]) for key in ("hypothesis_unit","association_encoding","beta_interpretation","pattern_id","independent_test_id","member_count","ranking_identity_tier") if key in metadata},
      "mean":mean,"sd":posterior_sd,"prob_negative":neg,"prob_zero":zero,"prob_positive":positive,
      "direction":c.get("direction",metadata.get("favorable_direction")),
      "scale_id":metadata.get("scale_id","saved_trait_scale"),"estimand_id":metadata.get("estimand_id",metadata.get("effect_unit","adjusted_carrier_or_dosage_effect")),
      "probability_source":"exact_saved_gaussian_mixture_with_atoms"}


def normalize_rows(result):
    if result.get("schema")=="oryvia.crossdisciplinary_input.v1":
        raw=result.get("rows",[]);source="explicit_saved_posterior_summaries"
    elif result.get("schema")=="oryvia.gwas_posterior.v1":
        from posterior_resolution import gwas_comparison_contract, _member_payload
        raw=[];source="existing_gwas_saved_marginal_components"
        for r in result.get("rows",[]):
            if not r.get("components"):
                continue
            contract=gwas_comparison_contract(r,result.get("scope"))
            if contract["hypothesis_unit"] == "pattern" and r.get("pattern_id") not in (None,r["marker_id"]):
                raise ValueError("Conflicting pattern and marker identifiers in saved posterior")
            members,_,member_errors=_member_payload([r],r.get("pattern_id") or r["marker_id"],"gwas",contract["hypothesis_unit"])
            if member_errors:
                raise ValueError("Invalid saved member identity: "+", ".join(member_errors))
            c={**r["components"],"pattern":r.get("pattern_id") or r["marker_id"],"trait":r["trait"],
               "model":str(r["model"])+" / "+str(r["posterior_model"]),
               "direction":r["effect_direction"],"hap":r.get("hap_id"),"members":members}
            meta={"scale_id":json.dumps([r["effect_unit"],r.get("effect_scale","reported_effect_scale")],ensure_ascii=False),
                  "estimand_id":json.dumps([contract["estimand"],contract["ranking_identity_tier"]],ensure_ascii=False),
                  **{key:copy.deepcopy(r[key]) for key in ("hypothesis_unit","association_encoding","beta_interpretation","pattern_id","independent_test_id","member_count") if key in r},
                  "ranking_identity_tier":contract["ranking_identity_tier"]}
            raw.append(_mixture_row(c,meta))
    else:
        meta={(r["pattern"],r["trait"]):r for r in result.get("pattern_rows",[])}
        raw=[_mixture_row(c,meta.get((c["pattern"],c["trait"]),{})) for c in result.get("components",[])]
        source="existing_run_saved_marginal_components"
    if not raw: return [],source
    rows=[];seen=set()
    for original in raw:
        r=dict(original)
        for k in ("pattern","trait","model"):
            if not str(r.get(k,"")).strip(): raise ValueError("Missing "+k)
            r[k]=str(r[k])
        key=(r["pattern"],r["trait"],r["model"])
        if key in seen: raise ValueError("Duplicate pattern/trait/model: "+repr(key))
        seen.add(key)
        r["mean"]=number(r.get("mean"),"posterior mean")
        r["sd"]=number(r.get("sd"),"posterior SD",True)
        if r["sd"] is not None and r["sd"]<0: raise ValueError("Posterior SD must be nonnegative")
        direction=r.get("direction")
        if direction not in ("lower","higher"): raise ValueError("Favourable direction must be explicit for every effect")
        r["scale_id"]=str(r.get("scale_id","saved_trait_scale"));r["estimand_id"]=str(r.get("estimand_id","adjusted_effect"))
        fields=("prob_negative","prob_zero","prob_positive")
        if any(r.get(k) is not None for k in fields):
            ps=np.array([number(r.get(k),k) for k in fields])
            if np.any(ps<0) or np.any(ps>1) or not np.isclose(ps.sum(),1,rtol=1e-8,atol=1e-10):
                raise ValueError("Saved three-state probabilities are invalid for "+repr(key))
            r["probability_sum_error_before_normalization"]=float(ps.sum()-1)
            r.update(dict(zip(fields,(ps/ps.sum()).tolist())))
        rows.append(r)
    # Every condition has the same direction and model scale within a run.
    for trait in {r["trait"] for r in rows}:
        labels={(r["direction"],r["scale_id"],r["estimand_id"]) for r in rows if r["trait"]==trait}
        if len(labels)!=1: raise ValueError("Incompatible orientation, scale or estimand within trait "+trait)
    return rows,source


def _principal_angles(A, B):
    """Principal angles in ascending order, in radians.

    Knyazev and Argentati (2002): the cross-product gives cosines, while
    the orthogonal residual gives sines. Descending cosines must be paired
    with ascending sines before choosing a branch. arcsin is better
    conditioned below pi/4; arccos is better conditioned above pi/4.
    In particular, a shared subspace must not use arccos(1 - roundoff).
    """
    qa, qb = orth(A), orth(B)
    if qa.shape[0] != qb.shape[0]:
        raise ValueError("Subspace bases must have the same number of rows")
    cross = qa.T.conj() @ qb
    cosine = np.clip(svdvals(cross), 0., 1.)
    if not len(cosine):
        return np.empty(0, dtype=float)
    residual = qb - qa @ cross if qa.shape[1] >= qb.shape[1] else qa - qb @ cross.T.conj()
    sine = np.clip(svdvals(residual)[::-1], 0., 1.)
    angles = np.where(cosine * cosine >= .5, np.arcsin(sine), np.arccos(cosine))
    return np.sort(angles)


def _from_nonnegative_log(log_value):
    """Represent a nonnegative quantity without losing its range diagnosis.

    A null log denotes exact zero. Finite logs are logarithms of numerical
    values in the declared effect unit (squared for energy), not unit-free
    physical logarithms. Range-limited positive values retain their log.
    """
    if log_value is None:
        return 0., "exact_zero"
    try:
        value=math.exp(log_value)
    except OverflowError:
        return None,"overflow_log_retained"
    if value==0.:
        return None,"underflow_log_retained"
    return value,"finite"


def _profile_norm(values):
    """Scale before squaring; the RMS remains finite at every finite scale."""
    values=np.asarray(values,float);n=len(values)
    scale=float(np.max(np.abs(values)))
    if scale==0.:
        return {"scale":0.,"normalized":values.copy(),"absolute_sum":0.,
                "rms":0.,"rms_log":None,"rms_status":"exact_zero",
                "energy":0.,"energy_log":None,"energy_status":"exact_zero"}
    normalized=values/scale
    squared=math.fsum(float(v)*float(v) for v in normalized)
    absolute=math.fsum(abs(float(v)) for v in normalized)
    log_energy=2*math.log(scale)+math.log(squared)
    energy,status=_from_nonnegative_log(log_energy)
    rms=scale*math.sqrt(squared/n)
    return {"scale":scale,"normalized":normalized,"absolute_sum":absolute,
            "rms":rms,"rms_log":.5*(log_energy-math.log(n)),
            "rms_status":"finite" if rms>0 else "underflow_log_retained",
            "energy":energy,"energy_log":log_energy,"energy_status":status}


def _sum_nonnegative_logs(left,right):
    if left is None:return right
    if right is None:return left
    larger=max(left,right)
    return larger+math.log1p(math.exp(min(left,right)-larger))


def geometry(rows,cfg):
    if cfg.get("commensurate_scale_confirmed") is not True:
        return {"status":"unavailable","reason_code":"commensurate_scale_required","required":["commensurate_scale_confirmed"]}
    traits=[str(t) for t in cfg.get("traits",[]) ] or sorted({r["trait"] for r in rows})
    if len(set(traits))!=len(traits) or not set(traits).issubset({r["trait"] for r in rows}): raise ValueError("Selected traits must be unique and present")
    if len(traits)<2: return {"status":"unavailable","reason_code":"at_least_two_conditions_required"}
    selected=[r for r in rows if r["trait"] in traits]
    families={(r["scale_id"],r["estimand_id"]) for r in selected}
    if len(families)!=1: return {"status":"unavailable","reason_code":"one_comparable_scale_and_estimand_required"}
    by={}
    for r in selected: by.setdefault((r["model"],r["pattern"]),{})[r["trait"]]=r
    profiles=[];excluded=[];matrices={};source_rows=[]
    for (model,pattern),rs in sorted(by.items()):
        missing=[t for t in traits if t not in rs]
        if missing:
            excluded.append({"model":model,"pattern":pattern,"reason":"incomplete_selected_profile","missing_traits":missing});continue
        mu=np.array([rs[t]["mean"] for t in traits]);moments=_profile_norm(mu)
        valid=moments['scale']>0
        p=np.abs(moments['normalized'])/moments['absolute_sum'] if valid else np.zeros(len(traits))
        coherence=min(1.,abs(math.fsum(map(float,moments['normalized'])))/moments['absolute_sum']) if valid else None
        uncertainty=_profile_norm([rs[t]['sd'] for t in traits]) if all(rs[t]['sd'] is not None for t in traits) else None
        total_log=_sum_nonnegative_logs(moments['energy_log'],uncertainty['energy_log']) if uncertainty is not None else None
        total,total_status=_from_nonnegative_log(total_log) if uncertainty is not None else (None,'missing_marginal_sd')
        if uncertainty is not None:
            root=math.hypot(moments['rms'],uncertainty['rms'])
            root_status='finite' if math.isfinite(root) and root>0 else 'exact_zero' if total_log is None else 'overflow_log_retained' if not math.isfinite(root) else 'underflow_log_retained'
            root=root if math.isfinite(root) else None
            root_log=.5*(total_log-math.log(len(traits))) if total_log is not None else None
            fraction_log=uncertainty['energy_log']-total_log if uncertainty['energy_log'] is not None and total_log is not None else None
            fraction,fraction_status=_from_nonnegative_log(fraction_log) if total_log is not None else (None,'zero_total_energy')
        else:
            root=root_log=fraction=fraction_log=None;root_status=fraction_status='missing_marginal_sd'
        statuses=[moments['energy_status'],moments['rms_status'],total_status,root_status,fraction_status]
        if uncertainty is not None:statuses.append(uncertainty['energy_status'])
        limited=any('log_retained' in status for status in statuses)
        first=rs[traits[0]]
        profiles.append({"pattern":pattern,"model":model,"hap":first.get("hap"),"trait_n":len(traits),
          "members":copy.deepcopy(first.get("members",[])),
          **{key:copy.deepcopy(first[key]) for key in ("hypothesis_unit","association_encoding","beta_interpretation","pattern_id","member_count","ranking_identity_tier") if key in first},
          "mean_effect":math.fsum(float(v)/len(traits) for v in mu),
          "rms_mean_effect":moments['rms'],"rms_mean_effect_log":moments['rms_log'],"rms_mean_effect_status":moments['rms_status'],
          "mean_profile_energy":moments['energy'],"mean_profile_energy_log":moments['energy_log'],"mean_profile_energy_status":moments['energy_status'],
          "effective_condition_n":float(1/(p@p)) if valid else None,"directional_coherence":coherence,"cancellation":1-coherence if valid else None,
          "positive_mean_n":int((mu>0).sum()),"negative_mean_n":int((mu<0).sum()),"zero_mean_n":int((mu==0).sum()),
          "marginal_uncertainty_energy":uncertainty['energy'] if uncertainty is not None else None,
          "marginal_uncertainty_energy_log":uncertainty['energy_log'] if uncertainty is not None else None,
          "marginal_uncertainty_energy_status":uncertainty['energy_status'] if uncertainty is not None else 'missing_marginal_sd',
          "expected_squared_magnitude":total,"expected_squared_magnitude_log":total_log,"expected_squared_magnitude_status":total_status,
          "root_expected_mean_square":root,"root_expected_mean_square_log":root_log,"root_expected_mean_square_status":root_status,
          "uncertainty_energy_fraction":fraction,"uncertainty_energy_fraction_log":fraction_log,"uncertainty_energy_fraction_status":fraction_status,
          "expected_favourable_condition_n":sum(rs[t]["prob_positive"] for t in traits) if all(rs[t].get("prob_positive") is not None for t in traits) else None,
          "profile_status":"all_zero_mean_profile" if not valid else "complete_with_log_range_values" if limited else "complete",
          "numeric_status":"range_limited_values_retained_in_logs" if limited else 'finite',
          "numeric_log_reference":"Natural logarithms of numerical energy in squared declared effect units, RMS in declared effect units, and dimensionless uncertainty fraction; null log means exact zero or explicit unavailable status.",
          "scale_id":first["scale_id"],"estimand_id":first["estimand_id"]})
        matrices.setdefault(model,{})[pattern]=mu
        source_rows.extend({"pattern":pattern,"model":model,"trait":t,"mean":rs[t]["mean"],"sd":rs[t]["sd"],"absolute_amplitude_share":float(p[i]) if valid else None,
                            "members":copy.deepcopy(rs[t].get("members",[])),"independent_test_id":rs[t].get("independent_test_id")} for i,t in enumerate(traits))
    subspace=[];subspace_status=[]
    center=cfg.get("subspace_centering","none")
    if center not in ("none","row"):raise ValueError("subspace_centering must be none or row")
    for a,b in itertools.combinations(sorted(matrices),2):
        common=sorted(set(matrices[a])&set(matrices[b]))
        if len(common)<2:
            subspace_status.append({"model_a":a,"model_b":b,"status":"too_few_complete_shared_patterns","pattern_n":len(common)});continue
        A=np.array([matrices[a][p] for p in common]);B=np.array([matrices[b][p] for p in common])
        matrix_scale_a=float(np.max(np.abs(A)));matrix_scale_b=float(np.max(np.abs(B)))
        if matrix_scale_a>0:A=A/matrix_scale_a
        if matrix_scale_b>0:B=B/matrix_scale_b
        if center=="row":A=A-A.mean(axis=1,keepdims=True);B=B-B.mean(axis=1,keepdims=True)
        _,sa,va=np.linalg.svd(A,full_matrices=False);_,sb,vb=np.linalg.svd(B,full_matrices=False)
        tol_a=np.finfo(float).eps*max(A.shape)*(sa[0] if len(sa) else 0);tol_b=np.finfo(float).eps*max(B.shape)*(sb[0] if len(sb) else 0)
        ra=int((sa>tol_a).sum());rb=int((sb>tol_b).sum());rank=min(ra,rb)
        for r in range(1,rank+1):
            sv=np.linalg.svd(va[:r]@vb[:r].T,compute_uv=False);sv=np.clip(sv,0,1)
            overlap=float(np.sum(sv*sv));angles=np.degrees(_principal_angles(va[:r].T,vb[:r].T))
            ea=float(np.sum(sa[:r]**2)/np.sum(sa**2));eb=float(np.sum(sb[:r]**2)/np.sum(sb**2))
            subspace.append({"model_a":a,"model_b":b,"rank":r,"pattern_n":len(common),"trait_n":len(traits),"projector_overlap":overlap/r,
              "squared_chordal_distance":max(0.,r-overlap),"maximum_principal_angle_deg":float(angles.max()),"principal_angles_deg":angles,
              "energy_fraction_a":ea,"energy_fraction_b":eb,"relative_reconstruction_error_a":math.sqrt(max(0,1-ea)),"relative_reconstruction_error_b":math.sqrt(max(0,1-eb)),
              "boundary_gap_a":float((sa[r-1]-sa[r])/sa[0]) if r<len(sa) else None,"boundary_gap_b":float((sb[r-1]-sb[r])/sb[0]) if r<len(sb) else None})
        subspace_status.append({"model_a":a,"model_b":b,"status":"complete" if rank else "zero_matrix","pattern_n":len(common),"numerical_rank_a":ra,"numerical_rank_b":rb,"rank_tolerance_a":tol_a,"rank_tolerance_b":tol_b,
          "matrix_normalization_scale_a":matrix_scale_a,"matrix_normalization_scale_b":matrix_scale_b,
          "rank_tolerance_coordinate":"Each matrix is divided by its positive recorded max-absolute scale before centering/SVD; zero matrices remain zero. This uniform scaling preserves subspaces and relative energy.","shared_pattern_ids":common})
    return plain({"status":"complete" if profiles else "no_complete_profiles","profile_rows":profiles,"profile_values":source_rows,"excluded":excluded,
      "subspace_rows":subspace,"subspace_status":subspace_status,"traits":traits,"centering":center,"formula_ids":["B04","M26.diagonal","SVD.structure"],
      "scope":"Descriptive geometry of saved posterior means; SVD reference is not an FA model. All supported ranks are reported without selecting an optimal rank.",
      "moment_scope":"The identity metric uses marginal variances only. Projected uncertainty or probability of joint responses requires joint covariance and is not calculated.",
      "ranking_role":"supporting_profile_and_model_sensitivity; no_primary_ranking_change"})


def agreement(rows,cfg):
    grouped={}
    selected=set(cfg.get("traits",[]) or [])
    for r in rows:
        if not selected or r["trait"] in selected:grouped.setdefault((r["pattern"],r["trait"]),{})[r["model"]]=r
    output=[];excluded=[]
    for (pattern,trait),by in sorted(grouped.items()):
        if len(by)<2:
            excluded.append({"pattern":pattern,"trait":trait,"reason":"one_saved_model_setting"});continue
        for a,b in itertools.combinations(sorted(by),2):
            A,B=by[a],by[b];fields=("prob_negative","prob_zero","prob_positive")
            if not all(r.get(k) is not None for r in (A,B) for k in fields):
                excluded.append({"pattern":pattern,"trait":trait,"model_a":a,"model_b":b,"reason":"exact_sign_state_probabilities_missing"});continue
            p=np.array([A[k] for k in fields]);q=np.array([B[k] for k in fields]);shared=np.minimum(p,q);tv=float(np.abs(p-q).sum()/2)
            output.append({"pattern":pattern,"trait":trait,"model_a":a,"model_b":b,"hap":A.get("hap"),"mean_a":A["mean"],"mean_b":B["mean"],
              "members_a":copy.deepcopy(A.get("members",[])),"members_b":copy.deepcopy(B.get("members",[])),
              "independent_test_id_a":A.get("independent_test_id"),"independent_test_id_b":B.get("independent_test_id"),
              "absolute_mean_change":abs(A["mean"]-B["mean"]),"prob_negative_a":p[0],"prob_zero_a":p[1],"prob_positive_a":p[2],
              "prob_negative_b":q[0],"prob_zero_b":q[1],"prob_positive_b":q[2],"total_variation":tv,"shared_state_mass":float(shared.sum()),
              "shared_unfavourable_mass":shared[0],"shared_zero_mass":shared[1],"shared_favourable_mass":shared[2],
              "mean_direction_agrees":bool(np.sign(A["mean"])==np.sign(B["mean"])),"identity_abs_error":abs(float(shared.sum())-(1-tv))})
    return plain({"status":"complete" if output else "unavailable","reason_code":None if output else "two_matched_probability_settings_required",
      "rows":output,"excluded":excluded,"formula_ids":["B05"],
      "scope":"Sensitivity of posterior sign states across settings fitted to the same data; total agreement and shared favourable mass are distinct.",
      "ranking_role":"supporting_model_sensitivity; not_an_independent_vote_or_combined_posterior"})


def _analysis_source(result):
    """Select saved posteriors without dropping workflow-level eligibility."""
    if not isinstance(result, dict):
        raise ValueError("Saved result must be an object")
    schema = result.get("schema", "")
    if schema == "oryvia.general_workflow.v1":
        posterior = result.get("posterior")
        if not isinstance(posterior, dict):
            raise ValueError("Workflow has no saved posterior object")
        status_keys = ("status", "posterior_status", "strength_rank_status", "exact_rank_status",
                       "rank_status", "ranking_status", "converged", "optimizer_converged",
                       "posterior_converged", "native_em_converged", "rank_eligible",
                       "ranking_eligible", "eligible_for_ranking", "posterior_ready",
                       "reason", "rank_reason", "strength_rank_reason", "exact_rank_reason")
        selected = dict(posterior)
        prior_upstream = posterior.get("resolution_upstream_statuses", [])
        if not isinstance(prior_upstream, list):
            raise ValueError("resolution_upstream_statuses must be a list")
        selected["resolution_upstream_statuses"] = prior_upstream + [
            {k: result[k] for k in status_keys if k in result}]
        return selected, {"source_kind": "workflow_saved_posterior", "selection_path": "$.posterior",
                          "selected_source_sha256": digest(posterior), "analysis_input_sha256": digest(selected),
                          "outer_schema": schema, "selected_schema": posterior.get("schema"),
                          "upstream_status_inherited": True}
    kind = ("existing_gwas_saved_marginal_components" if schema == "oryvia.gwas_posterior.v1"
            else "explicit_saved_posterior_summaries" if schema == "oryvia.crossdisciplinary_input.v1"
            else "existing_run_saved_marginal_components")
    return result, {"source_kind": kind, "selection_path": "$", "selected_source_sha256": digest(result),
                    "analysis_input_sha256": digest(result), "outer_schema": schema,
                    "selected_schema": schema, "upstream_status_inherited": False}


def _source_labels(result):
    """Describe the stored source even when no moment normalization is needed."""
    native = bool(result.get("components"))
    records = result.get("components", []) if native else result.get("rows", result.get("posterior_rows", result.get("pattern_rows", [])))
    records = records if isinstance(records, list) else []
    methods = result.get("methods") if isinstance(result.get("methods"), dict) else {}
    summary_only = result.get("schema") == "oryvia.crossdisciplinary_input.v1"
    traits, models, source_models, posterior_models = set(), set(), set(), set()
    for row in records:
        if not isinstance(row, dict):
            continue
        trait = row.get("trait", row.get("strain"))
        if trait is not None:
            traits.add(str(trait))
        posterior = row.get("posterior_model", row.get("model", "single_trait_EB") if native else "not_reported")
        association = row.get("source_model", methods.get("association", "not_reported") if native else row.get("model", "not_reported"))
        posterior_models.add(str(posterior)); source_models.add(str(association))
        models.add(str(row.get("model", "not_reported")) if summary_only else str(posterior) if native else str(association) + " / " + str(posterior))
    return {"models": sorted(models), "traits": sorted(traits), "source_models": sorted(source_models),
            "posterior_models": sorted(posterior_models), "stored_posterior_rows": len(records)}


def run_crossdisciplinary(result,config=None,source_receipt=None):
    started=time.time();cfg=dict(config or {});before=digest(result)
    selected=cfg.get("modules",["response_geometry","sign_state_agreement"])
    allowed=set(FORMULAS)|{"posterior_resolution"}
    if not isinstance(selected,list) or not selected or set(selected)-allowed:raise ValueError("Select registered effect-comparison modules")
    analysis_source, adaptation = _analysis_source(result)
    normalization_error = None
    try:
        rows,source=normalize_rows(analysis_source) if set(selected)&set(FORMULAS) else ([], adaptation["source_kind"])
    except (ValueError, KeyError, TypeError) as exc:
        # Comparison modules require a common scale. Resolution explicitly
        # partitions unlike scales, so one module must not block the other.
        if "posterior_resolution" not in selected:
            raise
        rows, source = [], adaptation["source_kind"]
        normalization_error = str(exc)
    if len({r['model'] for r in rows})>8:raise ValueError("At most eight comparable settings can be explored together")
    out={}
    if "response_geometry" in selected:out["response_geometry"]=geometry(rows,cfg) if rows else {"status":"unavailable","reason_code":"saved_posterior_missing"}
    if "sign_state_agreement" in selected:out["sign_state_agreement"]=agreement(rows,cfg) if rows else {"status":"unavailable","reason_code":"saved_posterior_missing"}
    if normalization_error is not None:
        for module in set(selected) & set(FORMULAS):
            out[module] = {"status":"unavailable","reason_code":"incompatible_saved_comparison_input","detail":normalization_error}
    formulas={k:FORMULAS[k] for k in selected if k in FORMULAS}
    references=list(REFERENCES)
    if "posterior_resolution" in selected:
        from posterior_resolution import analyze_resolution
        resolution=analyze_resolution(analysis_source,{k:cfg[k] for k in ("alpha","top_k","traits","delta_by_trait","practical_selection") if k in cfg})
        out["posterior_resolution"]=resolution
        formulas["posterior_resolution"]=resolution.get("formulas",[])
        known={r.get("url") for r in references}
        references.extend(r for r in resolution.get("references",[]) if r.get("url") not in known)
    if digest(result)!=before:raise AssertionError("Source result changed")
    labels = _source_labels(analysis_source)
    selected_traits = cfg.get("traits") or labels["traits"]
    normalized_labels = {"models": sorted({r['model'] for r in rows}), "traits": sorted({r['trait'] for r in rows})}
    module_statuses = {key: value.get("status", "not_reported") for key, value in out.items()}
    resolution_summary = out.get("posterior_resolution", {}).get("source_summary", {})
    if all(status == "complete" for status in module_statuses.values()):
        status = "complete"
    elif any(status in ("complete", "partial") for status in module_statuses.values()):
        status = "partial"
    else:
        status = "unavailable"
    return plain({"schema":SCHEMA,"status":status,"modules":out,"formulas":formulas,"references":references,
      "receipt":{"source_run_id":result.get("run_id", analysis_source.get("run_id")),"source_result_sha256":before,"normalized_rows_sha256":digest(rows),"source_kind":adaptation["source_kind"],
      "source_receipt":source_receipt or {},"source_selection":adaptation,"normalized_rows":len(rows),
      **labels, "analyzed_traits": sorted(selected_traits), "normalized_labels": normalized_labels,
      "module_statuses": module_statuses, "resolution_source_summary": resolution_summary,
      "config":cfg,"original_result_unchanged":True,"new_model_fit":False,"independent_validation":False,"seconds":time.time()-started}})


def _flat_record(record, prefix=""):
    flat = {}
    for key, value in record.items():
        name = prefix + str(key)
        if isinstance(value, dict):
            flat.update(_flat_record(value, name + "."))
        elif isinstance(value, (list, tuple, np.ndarray)):
            flat[name] = json.dumps(plain(value), ensure_ascii=False, allow_nan=False)
        else:
            flat[name] = plain(value)
    return flat


def _spreadsheet_cell(value):
    # Numeric negative effects remain numbers. Only text that could become an
    # Excel formula receives the standard literal-text prefix; JSON is exact.
    if isinstance(value, str) and (value.lstrip().startswith(("=", "+", "-", "@")) or value.startswith(("\t", "\r", "\n"))):
        return "'" + value
    return value


def export_crossdisciplinary(output,outdir,source_result=None):
    """Write portable tables/JSON/methods; caller selects a trusted run directory."""
    if source_result is not None and digest(source_result) != output.get("receipt", {}).get("source_result_sha256"):
        raise ValueError("Export source does not match the analyzed source hash")
    folder=Path(outdir);folder.mkdir(parents=True,exist_ok=True);files=[]
    def save(name,text):
        (folder/name).write_text(text,encoding="utf-8");files.append(name)
    save("result.json",json.dumps(plain(output),ensure_ascii=False,indent=2,allow_nan=False))
    save("receipt.json",json.dumps(plain(output.get("receipt", {})),ensure_ascii=False,indent=2,allow_nan=False))
    save("replay_config.json",json.dumps(plain(output.get("receipt", {}).get("config", {})),ensure_ascii=False,indent=2,allow_nan=False))
    if source_result is not None:
        save("replay_source.json",json.dumps(plain(source_result),ensure_ascii=False,indent=2,allow_nan=False))
    for module,data in output.get("modules",{}).items():
        for key,rows in data.items():
            if not isinstance(rows,list) or not rows or not isinstance(rows[0],dict):continue
            if module == "posterior_resolution" and key == "groups":
                rows = [{k:v for k,v in row.items() if k != "rows"} for row in rows]
            rows = [_flat_record(row) for row in rows]
            fields=list(dict.fromkeys(k for row in rows for k in row));buf=io.StringIO();writer=csv.writer(buf,delimiter="\t",lineterminator="\n")
            writer.writerow([_spreadsheet_cell(k) for k in fields])
            for row in rows:writer.writerow([_spreadsheet_cell(row.get(k)) for k in fields])
            save(module+"__"+key+".tsv",buf.getvalue())
    save("formulas_and_references.json",json.dumps({"formulas":output["formulas"],"references":output["references"]},ensure_ascii=False,indent=2))
    manifest = {"schema":"oryvia.crossdisciplinary_export.v1", "source_result_sha256":output.get("receipt",{}).get("source_result_sha256"),
                "source_included":source_result is not None,"replay":"run_crossdisciplinary(replay_source, replay_config, receipt.source_receipt)",
                "tables":"Nested objects are flattened with dotted field names. Lists remain JSON arrays. Groups exclude repeated row arrays.",
                "spreadsheet_text":"Formula-like text is prefixed with an apostrophe in TSV only; numerical values and canonical result.json are unchanged.",
                "files":[{"name":name,"sha256":hashlib.sha256((folder/name).read_bytes()).hexdigest()} for name in files]}
    save("export_manifest.json",json.dumps(manifest,ensure_ascii=False,indent=2,allow_nan=False))
    return files
