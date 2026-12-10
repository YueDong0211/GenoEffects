"""Declared paired stress responses and measurement-perturbation sensitivity.

Rows are unique materials. Columns are measured traits/environments. No fitted
Hap effect, posterior distribution, or treatment identity is inferred from names.
"""
from __future__ import annotations
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from scipy.linalg import orthogonal_procrustes, subspace_angles
from scipy.stats import rankdata
from study_design import _identifier, _value

MAX_CELLS=1_000_000
MAX_SIMULATION_CELLS=100_000_000
REFERENCES=[
 {'id':'Rosielle1981','title':'Rosielle AA, Hamblin J. Theoretical Aspects of Selection for Yield in Stress and Non-Stress Environment. Crop Science 21, 943–946 (1981).','url':'https://doi.org/10.2135/cropsci1981.0011183X002100060033x','supports':'TOL and MP; loss alone and productivity answer different selection questions.'},
 {'id':'Fischer1978','title':'Fischer RA, Maurer R. Drought resistance in spring wheat cultivars. I. Grain yield responses. Australian Journal of Agricultural Research 29, 897–912 (1978).','url':'https://doi.org/10.1071/AR9780897','supports':'Stress susceptibility relative to the cohort reduction in yield.'},
 {'id':'Fernandez1992','title':'Fernandez GCJ. Effective selection criteria for assessing plant stress tolerance. Adaptation of Food Crops to Temperature and Water Stress, 257–270 (1992).','url':'https://doi.org/10.22001/wvc.72511','full_text':'https://worldveg.tind.io/record/72511/files/eam0709.pdf','supports':'GMP and STI; STI denominator is squared mean CONTROL yield of the paired cohort.'},
 {'id':'Efron1979','title':'Efron B. Bootstrap Methods: Another Look at the Jackknife. Annals of Statistics 7, 1–26 (1979).','url':'https://doi.org/10.1214/aos/1176344552','supports':'Resampling the independent material, retaining its paired measurements.'},
 {'id':'SciPyBootstrap','title':'SciPy bootstrap documentation','url':'https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html','supports':'Paired resampling uses the same row indices in both measurements; percentile intervals.'},
 {'id':'NISTMean','title':'NIST/SEMATECH: Estimating an average regression response','url':'https://www.itl.nist.gov/div898/handbook/pmd/section5/pmd511.htm','supports':'Conditional regression mean uncertainty.'},
 {'id':'NISTPrediction','title':'NIST/SEMATECH: Predicting a new response','url':'https://www.itl.nist.gov/div898/handbook/pmd/section5/pmd512.htm','supports':'Prediction intervals include residual variance in addition to mean uncertainty.'},
 {'id':'Kusmec2017','title':'Kusmec A et al. Distinct genetic architectures for phenotype means and plasticities in Zea mays. Nature Plants 3, 715–723 (2017).','url':'https://doi.org/10.1038/s41477-017-0007-7','supports':'Biological distinction between mean performance and plasticity; our observed-gradient OLS is not that paper’s Bayesian Finlay–Wilkinson fit.'},
 {'id':'JCGM101','title':'JCGM 101:2008. Propagation of distributions using a Monte Carlo method.','url':'https://www.bipm.org/documents/20126/2071204/JCGM_101_2008_E.pdf','supports':'Propagate explicitly specified measurement distributions through a calculation; sensitivity to supplied SD is not recovery of unobserved truth.'},
 {'id':'SciPySubspace','title':'SciPy subspace_angles documentation','url':'https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.subspace_angles.html','supports':'Principal angles compare invariant subspaces without arbitrary sign/axis matching.'},
 {'id':'SciPyProcrustes','title':'SciPy orthogonal_procrustes documentation','url':'https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.orthogonal_procrustes.html','supports':'Align loading bases by orthogonal rotation/reflection; no rescaling or translation.'},
 {'id':'Ioffe2010','title':'Ioffe S. Improved Consistent Sampling, Weighted Minhash and L1 Sketching. ICDM (2010).','url':'https://research.google/pubs/improved-consistent-sampling-weighted-minhash-and-l1-sketching/','full_text':'https://research.google.com/pubs/archive/36928.pdf','supports':'Weighted Jaccard similarity, equation 1; computed exactly here without MinHash approximation.'},
]
FORMULAS = {'stress': [{'id': 'paired_change',
             'latex': '\\Delta_i=Y_{is}-Y_{ic},\\quad F_i=d\\Delta_i,\\quad d\\in\\{+1,-1\\}',
             'meaning': 'Stress minus control; d=+1 when higher values are favourable and d=-1 when lower values are favourable.',
             'references': ['SciPyBootstrap'],
             'symbols': {'i': 'one complete material with paired control and stress measurements',
                         'Y_ic_Y_is': 'control and stress values for the same material',
                         'Delta_i': 'stress-minus-control observed change',
                         'd': 'declared favorable direction, +1 for higher and -1 for lower',
                         'F_i': 'direction-oriented change, d times Delta_i'},
             'units': 'Control, stress, Delta_i and F_i share the declared phenotype unit; d is dimensionless.',
             'assumptions': ['Control and stress measure the same phenotype on comparable units and scale; identities are unique materials '
                             'and incomplete pairs are recorded.',
                             'The direction is explicitly chosen rather than inferred from names. An observed paired difference is not '
                             'automatically a treatment effect or a haplotype effect.'],
             'reference_urls': ['https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html']},
            {'id': 'yield_indices',
             'latex': 'TOL_i=Y_{ic}-Y_{is},\\quad MP_i=(Y_{ic}+Y_{is})/2,\\quad GMP_i=\\sqrt{Y_{ic}Y_{is}}',
             'meaning': 'Yield loss and productivity; reported separately rather than combined into a universal score.',
             'references': ['Rosielle1981', 'Fernandez1992'],
             'symbols': {'Y_ic_Y_is': 'paired nonnegative control and stress yields on a declared comparable ratio scale',
                         'TOL_i': 'control-minus-stress yield loss',
                         'MP_i': 'arithmetic mean productivity of the pair',
                         'GMP_i': 'geometric mean productivity of the pair'},
             'units': 'TOL, MP and GMP retain the declared yield unit.',
             'assumptions': ['Yield-like interpretation, common scale and a meaningful ratio-scale zero must be explicitly confirmed '
                             'before these optional indices are computed.',
                             'Inputs are nonnegative; zero yield is allowed in GMP. Productivity and loss answer separate questions and '
                             'are not combined into an automatic universal rank.'],
             'reference_urls': ['https://doi.org/10.2135/cropsci1981.0011183X002100060033x', 'https://doi.org/10.22001/wvc.72511']},
            {'id': 'stress_indices',
             'latex': 'SI=1-\\bar Y_s/\\bar Y_c,\\quad STI_i=Y_{ic}Y_{is}/\\bar Y_c^2,\\quad SSI_i=(1-Y_{is}/Y_{ic})/SI',
             'meaning': 'All cohort means use the same complete paired materials. SSI is withheld when control is zero or the cohort has '
                        'no positive yield reduction.',
             'references': ['Fischer1978', 'Rosielle1981', 'Fernandez1992'],
             'symbols': {'bar_Y_c_bar_Y_s': 'control and stress means over exactly the same complete paired material cohort',
                         'SI': 'cohort stress intensity, 1 minus mean stress/control ratio',
                         'STI_i': 'material stress-tolerance index using squared cohort mean CONTROL yield',
                         'SSI_i': 'material susceptibility relative to the cohort reduction',
                         'Y_ic_Y_is': 'nonnegative paired yields on the declared ratio scale'},
             'units': 'SI, STI and SSI are dimensionless.',
             'assumptions': ['A positive mean control yield is needed for SI/STI; SSI additionally requires positive material control '
                             'yield and numerically positive cohort reduction.',
                             'The same complete-pair cohort supplies both means. No positive stress reduction or a zero control value '
                             'makes the corresponding ratio interpretation unavailable.',
                             'The denominators depend on this cohort; values are not transportable intrinsic genetic parameters or causal '
                             'evidence.'],
             'reference_urls': ['https://doi.org/10.2135/cropsci1981.0011183X002100060033x', 'https://doi.org/10.1071/AR9780897', 'https://doi.org/10.22001/wvc.72511']},
            {'id': 'paired_bootstrap',
             'latex': 'I_b\\sim\\mathrm{Uniform}\\{1,\\ldots,n\\}^n,\\quad '
                      '\\bar\\Delta^{*(b)}=n^{-1}\\sum_{j=1}^n(Y_{I_{bj},s}-Y_{I_{bj},c})',
             'meaning': 'Sample materials with replacement; keep control and stress together. Quantiles give a percentile interval for the '
                        'cohort mean change.',
             'references': ['Efron1979', 'SciPyBootstrap'],
             'symbols': {'n': 'number of complete paired materials',
                         'b': 'bootstrap replicate index',
                         'I_b': 'length-n vector of independent uniform draws with replacement from material indices 1 through n',
                         'I_bj': 'original material index selected for bootstrap row j',
                         'bar_Delta_star': 'cohort mean paired change in one resampled material cohort'},
             'units': 'Bootstrap mean changes and percentile endpoints retain the phenotype unit; indices and replicate counts are '
                      'unitless counts.',
             'assumptions': ['The resampling unit is the independent biological material, preserving its control/stress pair; the '
                             'n-squared cross-pairs are not independent observations.',
                             'Percentile intervals target the cohort mean under independent-material sampling, not an interval for each '
                             'material or a haplotype effect.',
                             'Whole-row resampling does not reproduce kinship, family/cluster dependence or repeated-measure sampling; '
                             'disabling bootstrap or insufficient pairs leaves endpoints unavailable.'],
             'reference_urls': ['https://doi.org/10.1214/aos/1176344552',
                                'https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html']},
            {'id': 'reaction_norm',
             'latex': '\\hat b_i=\\frac{\\sum_j(x_j-\\bar x)(Y_{ij}-\\bar Y_i)}{\\sum_j(x_j-\\bar x)^2},\\quad \\hat Y_i(x)=\\bar '
                      'Y_i+\\hat b_i(x-\\bar x)',
             'meaning': 'OLS response to an explicitly supplied measured gradient, evaluated within that material’s observed range.',
             'references': ['NISTMean', 'Kusmec2017'],
             'symbols': {'i': 'one material whose curve is fitted separately',
                         'j': 'its observed distinct measured-gradient level',
                         'm': 'number of observed gradient-response points for this material',
                         'x_j': 'explicitly supplied measured environmental intensity',
                         'bar_x_bar_Y_i': 'within-material observed means of gradient and phenotype',
                         'hat_b_i': 'OLS slope with intercept',
                         'hat_Y_i_x': 'fitted conditional mean at a requested intensity x'},
             'units': 'x uses the declared gradient unit; Y and fitted means use the phenotype unit; slope has phenotype units per '
                      'gradient unit.',
             'assumptions': ['At least two observed distinct gradient levels are needed for a slope; each material uses only its own '
                             'nonmissing observations.',
                             'Predictions remain within that material’s observed gradient range; two points have no residual degrees of '
                             'freedom for an uncertainty interval.',
                             'The supplied measured gradient is treated as fixed. This differs from a shared environment index estimated '
                             'from cohort phenotypes and is not a fitted genetic reaction norm.'],
             'reference_urls': ['https://www.itl.nist.gov/div898/handbook/pmd/section5/pmd511.htm',
                                'https://doi.org/10.1038/s41477-017-0007-7']},
            {'id': 'conditional_interval',
             'latex': 'h(x)=m^{-1}+(x-\\bar x)^2/S_{xx},\\quad CI=\\hat Y\\pm t_{1-\\alpha/2,m-2}s\\sqrt{h(x)},\\quad PI=\\hat Y\\pm '
                      't_{1-\\alpha/2,m-2}s\\sqrt{1+h(x)}',
             'meaning': 'Conditional pointwise OLS intervals require at least three observations and independent homoscedastic normal '
                        'regression errors; PI concerns a further observation under that fitted model.',
             'references': ['NISTMean', 'NISTPrediction'],
             'symbols': {'m': 'number of this material’s observed distinct gradient points',
                         'S_xx': 'sum_j (x_j-bar_x)^2, strictly positive',
                         's': 'residual SD sqrt(SSE/(m-2)) for this material’s OLS line',
                         'h_x': 'dimensionless mean-prediction leverage at x',
                         'alpha': 'one minus requested confidence level',
                         't_quantile': 'Student upper quantile with m-2 residual degrees of freedom',
                         'CI_PI': 'pointwise interval for the conditional mean and a new independent response, respectively'},
             'units': 'S_xx has squared gradient units; h(x) and Student quantiles are dimensionless; s and both interval endpoints have '
                      'phenotype units.',
             'assumptions': ['These are per-material conditional OLS intervals given the supplied fixed measured gradient, requiring m>=3, '
                             'a linear mean, and independent homoscedastic normal errors.',
                             'A prediction interval includes one additional residual error term; a mean-response interval does not.',
                             'Intervals are pointwise, not simultaneous bands, and exclude gradient uncertainty, between-material '
                             'dependence and genotype-effect uncertainty. No extrapolation is performed.'],
             'reference_urls': ['https://www.itl.nist.gov/div898/handbook/pmd/section5/pmd511.htm',
                                'https://www.itl.nist.gov/div898/handbook/pmd/section5/pmd512.htm']}],
 'perturbation': [{'id': 'measurement_noise',
                   'latex': 'X^{*(b,\\lambda)}_{ij}=X_{ij}+\\lambda\\sigma_j Z^{(b)}_{ij},\\quad Z^{(b)}_{ij}\\overset{iid}{\\sim}N(0,1)',
                   'meaning': 'Independent additive measurement-error scenarios; sigma is supplied in the original trait units. Values are '
                              'not clipped or logit-transformed.',
                   'references': ['JCGM101'],
                   'symbols': {'X': 'n by p complete baseline observation matrix for the selected traits',
                               'X_star': 'same-sized perturbed matrix before any optional whole-material bootstrap',
                               'b': 'simulation replicate index',
                               'lambda': 'declared nonnegative dimensionless measurement-noise multiplier',
                               'sigma_j': 'strictly positive user-supplied measurement SD in original trait j units',
                               'Z_bij': 'independent standard-normal scenario draw for material i and trait j'},
                   'units': 'X, X_star and sigma_j use original trait units; lambda and Z are dimensionless.',
                   'assumptions': ['Independent additive Gaussian measurement errors and their supplied SDs define sensitivity scenarios; '
                                   'no covariance or unobserved truth is recovered.',
                                   'No clipping or link transformation is applied, so perturbed values can leave biological ranges; the '
                                   'stated additive scenario determines the result.',
                                   'Optional row bootstrap resamples complete materials after perturbation; its zero-noise case probes '
                                   'material composition, and duplicate draws are not new independent materials.'],
                   'reference_urls': ['https://www.bipm.org/documents/20126/2071204/JCGM_101_2008_E.pdf',
                                      'https://doi.org/10.1214/aos/1176344552']},
                  {'id': 'subspace',
                   'latex': '\\cos\\theta_l=\\sigma_l(V_k^\\top V_k^*),\\quad O_k=k^{-1}\\|V_k^\\top V_k^*\\|_F^2',
                   'meaning': 'Principal angles and projector overlap compare the k-dimensional trait loading spaces.',
                   'references': ['SciPySubspace'],
                   'symbols': {'V_k': 'p by k orthonormal baseline trait-loading basis from the centered matrix',
                               'V_k_star': 'p by k perturbed or bootstrapped loading basis on the same fixed trait panel and scale',
                               'theta_l': 'principal angle in [0,pi/2] paired with a singular value of V_k-transpose V_k_star',
                               'sigma_l': 'singular value, not a measurement-noise SD in this formula',
                               'O_k': 'mean squared cosine of the k principal angles, lying in [0,1]'},
                   'units': 'Principal angles are mathematical radians, with maximum angle exported in degrees. Projector overlap O_k and '
                            'orthonormal loading coordinates are dimensionless.',
                   'assumptions': ['Both compared bases have the same fixed k and trait panel; rank-deficient draws are flagged rather '
                                   'than assigned perfect agreement.',
                                   'When standardization is requested, every draw uses baseline trait SDs and separately recomputes its '
                                   'center.',
                                   'Signs and rotations within a loading subspace are immaterial. A small singular gap at the k boundary '
                                   'can make the selected subspace unstable; agreement is not biological correctness.'],
                   'reference_urls': ['https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.subspace_angles.html']},
                  {'id': 'procrustes',
                   'latex': 'd_P=k^{-1/2}\\min_{R^\\top R=I}\\|V_k^*R-V_k\\|_F',
                   'meaning': 'Loading-space distance after sign, permutation and orthogonal rotation alignment.',
                   'references': ['SciPyProcrustes'],
                   'symbols': {'V_k_V_k_star': 'p by k orthonormal baseline and scenario loading matrices',
                               'R': 'k by k orthogonal alignment matrix, allowing rotation and reflection',
                               'I': 'k by k identity matrix',
                               'd_P': 'Frobenius loading-basis discrepancy after optimal orthogonal alignment, divided by sqrt(k)'},
                   'units': 'The normalized loading distance is dimensionless; no physical trait rescaling is performed by R.',
                   'assumptions': ['The same trait panel, fitting scale and k are used; numerical-rank failures remain unavailable.',
                                   'Orthogonal Procrustes resolves sign, permutation and within-space orientation, without fitting '
                                   'translations or arbitrary rescaling.',
                                   'The distance describes scenario sensitivity conditional on this chosen subspace, not posterior '
                                   'uncertainty or causal-mechanism stability.'],
                   'reference_urls': ['https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.orthogonal_procrustes.html']},
                  {'id': 'rank_sensitivity',
                   'latex': '\\mathrm{RMSE}_{rank}=\\sqrt{n^{-1}\\sum_i(r_i^*-r_i)^2},\\quad '
                            'J_w=\\frac{\\sum_i\\min(w_i,w_i^*)}{\\sum_i\\max(w_i,w_i^*)}',
                   'meaning': 'Average ranks for ties; Top-k boundary ties share the remaining slots fractionally. This compares a '
                              'declared material-level paired contrast, not Hap effects.',
                   'references': ['JCGM101', 'Ioffe2010'],
                   'symbols': {'n': 'number of the same complete material identities compared before and after measurement perturbation',
                               'r_i_r_i_star': 'descending favorable-change ranks, with average ranks for ties',
                               'k': 'declared Top-k material count',
                               'w_i_w_i_star': 'Top-k membership weights in [0,1]; a boundary tie shares the remaining slots so each '
                                               'weight vector sums to k',
                               'RMSE_rank': 'root mean squared within-material rank displacement',
                               'J_w': 'exact weighted Jaccard overlap, sum of minima divided by sum of maxima'},
                   'units': 'Ranks, rank RMSE and weighted Jaccard are dimensionless, with rank RMSE depending on cohort size; contrasts '
                            'themselves retain phenotype units.',
                   'assumptions': ['Ordering uses the explicitly oriented paired contrast on the same material set, not fitted haplotype '
                                   'effects or pairwise pseudo-replicates.',
                                   'Rank and Top-k comparisons are calculated for the measurement-noise scenario; whole-material bootstrap '
                                   'changes composition and is not assigned a fictitious fixed-identity rank comparison.',
                                   'Simulation quantiles reflect declared perturbation scenarios; they are not posterior probabilities, '
                                   'selection-adjusted evidence or independent biological validation.'],
                   'reference_urls': ['https://www.bipm.org/documents/20126/2071204/JCGM_101_2008_E.pdf',
                                      'https://research.google/pubs/improved-consistent-sampling-weighted-minhash-and-l1-sketching/']}]}

def _plain(x):
 if isinstance(x,np.ndarray):return _plain(x.tolist())
 if isinstance(x,np.generic):return _plain(x.item())
 if isinstance(x,dict):return {str(k):_plain(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [_plain(v) for v in x]
 if isinstance(x,float) and not math.isfinite(x):return None
 return x

def _number(x,label,positive=False):
 if isinstance(x,bool):raise ValueError(label+' must be numeric')
 try:x=float(x)
 except (TypeError,ValueError):raise ValueError(label+' must be finite') from None
 if not math.isfinite(x) or positive and x<=0:raise ValueError(label+' must be finite'+(' and positive' if positive else ''))
 return x

def _integer(x,label,lo,hi):
 v=_number(x,label)
 if v!=int(v) or not lo<=v<=hi:raise ValueError(f'{label} must be an integer from {lo} to {hi}')
 return int(v)

def _boolean(cfg,key,default=False):
 value=cfg.get(key,default)
 if not isinstance(value,bool):raise ValueError(key+' must be boolean')
 return value

def _input(matrix,sample_ids,trait_names):
 if not isinstance(sample_ids,(list,tuple)) or not isinstance(trait_names,(list,tuple)):raise ValueError('Sample IDs and trait names must be arrays')
 samples=[_identifier(v,'sample_id') for v in sample_ids];traits=[_identifier(v,'trait_name') for v in trait_names]
 if not samples or not traits or len(samples)!=len(set(samples)) or len(traits)!=len(set(traits)):raise ValueError('Sample and trait IDs must be nonempty and unique; resolve replicate identity before analysis')
 if len(samples)*len(traits)>MAX_CELLS or len(traits)>128:raise ValueError('Analysis limit: one million cells and 128 traits')
 if not isinstance(matrix,(list,tuple,np.ndarray)) or len(matrix)!=len(samples) or any(not isinstance(row,(list,tuple,np.ndarray)) or len(row)!=len(traits) for row in matrix):raise ValueError('Matrix must have sample rows and trait columns matching the identifiers')
 values=[[_value(v) for v in row] for row in matrix]
 array=np.array([[np.nan if v is None else v for v in row] for row in values],dtype=float)
 digest=hashlib.sha256(json.dumps({'samples':samples,'traits':traits,'matrix':values},sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()
 return array,samples,traits,values,digest

def _config(config,allowed):
 if not isinstance(config,dict):raise ValueError('Config must be an object')
 if set(config)-allowed:raise ValueError('Unknown settings: '+', '.join(sorted(set(config)-allowed)))
 return dict(config)

def _paired_settings(cfg,traits):
 if cfg.get('comparable_confirmed') is not True:raise ValueError('Confirm that the selected columns measure the same phenotype, unit and scale on paired materials')
 control=_identifier(cfg.get('control_trait'),'control_trait');stress=_identifier(cfg.get('stress_trait'),'stress_trait')
 if control==stress or control not in traits or stress not in traits:raise ValueError('Choose distinct, known control and stress traits')
 direction=cfg.get('direction')
 if direction not in ('higher','lower'):raise ValueError('direction must be higher or lower')
 unit=_identifier(cfg.get('unit'),'unit');phenotype=_identifier(cfg.get('phenotype'),'phenotype')
 return traits.index(control),traits.index(stress),1 if direction=='higher' else -1,unit,phenotype

def _interval(values,level):
 a=np.asarray(values,dtype=float);a=a[np.isfinite(a)]
 if not a.size:return {'mean':None,'lower':None,'upper':None,'valid_n':0}
 lo,hi=np.quantile(a,[(1-level)/2,(1+level)/2])
 return {'mean':float(a.mean()),'lower':float(lo),'upper':float(hi),'valid_n':int(a.size)}

def _bootstrap_pairs(pair,direction,replicates,level,rng):
 estimates=np.array([pair[:,0].mean(),pair[:,1].mean(),(pair[:,1]-pair[:,0]).mean(),direction*(pair[:,1]-pair[:,0]).mean()])
 names=['control_mean','stress_mean','mean_change','mean_favorable_change']
 out={'method':'paired_material_percentile','replicates':replicates,'confidence_level':level,'independent_unit':'material','intervals':{}}
 if not replicates or len(pair)<2:
  out['status']='disabled' if not replicates else 'insufficient_materials'
  out['intervals']={name:{'estimate':float(est),'lower':None,'upper':None} for name,est in zip(names,estimates)}
  return out
 draws=np.empty((replicates,4))
 for b in range(replicates):
  means=pair[rng.integers(0,len(pair),size=len(pair))].mean(axis=0)
  draws[b]=[means[0],means[1],means[1]-means[0],direction*(means[1]-means[0])]
 out['status']='complete'
 for j,name in enumerate(names):
  v=_interval(draws[:,j],level);out['intervals'][name]={'estimate':float(estimates[j]),'lower':v['lower'],'upper':v['upper']}
 return out

def _write_table(path,rows,columns=None):
 columns=columns or list(dict.fromkeys(k for row in rows for k in row))
 with path.open('w',encoding='utf8',newline='') as handle:
  writer=csv.DictWriter(handle,fieldnames=columns,delimiter='\t',lineterminator='\n');writer.writeheader()
  for row in rows:writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in row.items()})

def _export(result,outdir,values,samples,traits,tables):
 result=_plain(result)
 if outdir is None:return result
 dest=Path(outdir);dest.mkdir(parents=True,exist_ok=True)
 stem='stress_response' if result['schema']=='oryvia.stress_response.v1' else 'perturbation'
 result['files']=[stem+'.json','original_matrix.tsv','analysis_config.json','methods_references.json']+list(tables)
 with (dest/'original_matrix.tsv').open('w',encoding='utf8',newline='') as handle:
  writer=csv.writer(handle,delimiter='\t',lineterminator='\n');writer.writerow(['sample_id']+traits)
  writer.writerows([[sid]+row for sid,row in zip(samples,values)])
 for name,data in tables.items():_write_table(dest/name,_plain(data))
 (dest/'analysis_config.json').write_text(json.dumps(result['config'],ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
 (dest/'methods_references.json').write_text(json.dumps(result['references'],ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
 (dest/(stem+'.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
 return result

def _reaction_norm(X,samples,traits,cfg,level):
 intensity=cfg.get('env_intensity')
 if intensity is None:return {'status':'not_requested','rows':[],'curves':[],'observations':[],'excluded_samples':[]}
 if not isinstance(intensity,dict) or len(intensity)<2 or any(k not in traits for k in intensity):raise ValueError('env_intensity needs at least two known traits with explicit numeric levels')
 intensity_unit=_identifier(cfg.get('env_intensity_unit'),'env_intensity_unit')
 ordered=sorted(((_number(v,'environment intensity'),k) for k,v in intensity.items()))
 levels=np.array([v for v,k in ordered]);names=[k for v,k in ordered]
 if len(set(levels))!=len(levels):raise ValueError('A one-dimensional reaction norm requires distinct intensity levels; resolve repeated environments explicitly')
 request=cfg.get('prediction_intensities',levels.tolist())
 if not isinstance(request,(list,tuple)) or not request or len(request)>200:raise ValueError('prediction_intensities must contain 1–200 numeric levels')
 requested=sorted(set(_number(v,'prediction intensity') for v in request))
 if min(requested)<levels.min() or max(requested)>levels.max():raise ValueError('Predictions must remain inside the observed intensity range')
 from fractions import Fraction
 from reaction_geometry import fit_material
 exact_levels=[Fraction.from_float(float(v)) for v in levels]
 exact_requests=[Fraction.from_float(float(v)) for v in requested]
 data=X[:,[traits.index(k) for k in names]];rows=[];curves=[];observations=[];excluded=[]
 for sid,vals in zip(samples,data):
  good=np.isfinite(vals);x=levels[good];y=vals[good];n=len(x)
  observations.extend({'sample_id':sid,'trait':names[j],'intensity':float(levels[j]),'value':float(vals[j])} for j in np.flatnonzero(good))
  if n<2:excluded.append({'sample_id':sid,'reason':'fewer_than_two_observed_intensities'});continue
  row,material_curves=fit_material([exact_levels[j] for j in np.flatnonzero(good)], y, exact_requests, level, sid)
  rows.append(row);curves.extend(material_curves)
 return {'status':'complete','intensity_unit':intensity_unit,'trait_order':names,'observed_range':[float(levels.min()),float(levels.max())],
         'prediction_intensities':requested,'confidence_level':level,'interval_type':'pointwise conditional OLS; no extrapolation',
         'error_model':'independent normal residuals with constant variance conditional on the supplied gradient',
         'rows':rows,'curves':curves,'observations':observations,'excluded_samples':excluded}

def analyze_stress(matrix,sample_ids,trait_names,config,outdir=None):
 allowed={'control_trait','stress_trait','unit','phenotype','comparable_confirmed','direction','yield_indices','yield_like_confirmed','ratio_scale_confirmed','bootstrap_replicates','confidence_level','seed','env_intensity','env_intensity_unit','prediction_intensities'}
 cfg=_config(config,allowed);X,samples,traits,values,digest=_input(matrix,sample_ids,trait_names)
 c,s,d,unit,phenotype=_paired_settings(cfg,traits)
 yield_indices=_boolean(cfg,'yield_indices');yield_confirmed=_boolean(cfg,'yield_like_confirmed');ratio=_boolean(cfg,'ratio_scale_confirmed') or yield_indices
 if yield_indices and (not yield_confirmed or d!=1):raise ValueError('Yield indices require explicit yield_like_confirmed=true and higher-is-better direction')
 replicates=_integer(cfg.get('bootstrap_replicates',2000),'bootstrap_replicates',0,10000);seed=_integer(cfg.get('seed',0),'seed',0,2**32-1)
 if replicates==1:raise ValueError('Use zero to disable bootstrap, or at least two resamples')
 level=_number(cfg.get('confidence_level',.95),'confidence_level')
 if not 0<level<1:raise ValueError('confidence_level must be between zero and one')
 pair=X[:,[c,s]];keep=np.isfinite(pair).all(axis=1);Y=pair[keep];ids=[v for v,k in zip(samples,keep) if k]
 excluded=[{'sample_id':samples[i],'reason':'incomplete_control_stress_pair','missing_traits':[traits[[c,s][j]] for j in np.flatnonzero(~np.isfinite(pair[i]))]} for i in np.flatnonzero(~keep)]
 if not len(Y):raise ValueError('No complete paired materials remain')
 if replicates*len(Y)>MAX_SIMULATION_CELLS:raise ValueError('Bootstrap exceeds the 100-million sampled-value work limit; reduce replicates')
 if yield_indices and np.any(Y<0):raise ValueError('Yield indices require nonnegative control and stress values on a ratio scale')
 if not np.isfinite(Y[:,1]-Y[:,0]).all():raise ValueError('Paired changes exceed floating-point range')
 control_mean=float(Y[:,0].mean());stress_mean=float(Y[:,1].mean())
 si=1-stress_mean/control_mean if yield_indices and control_mean>0 else None
 positive_si=si is not None and si>np.finfo(float).eps*max(1,abs(stress_mean/control_mean))
 rows=[]
 for sid,(a,b) in zip(ids,Y):
  r={'sample_id':sid,'control':float(a),'stress':float(b),'change':float(b-a),'favorable_change':float(d*(b-a)),
     'ratio':float(b/a) if ratio and a!=0 else None,'relative_change':float((b-a)/a) if ratio and a!=0 else None,
     'ratio_status':'estimated' if ratio and a!=0 else 'zero_control' if ratio else 'ratio_scale_not_confirmed',
     'TOL':None,'MP':None,'GMP':None,'STI':None,'SSI':None,'index_status':'not_requested'}
  if yield_indices:
   r.update(TOL=float(a-b),MP=float(a/2+b/2),GMP=float(math.sqrt(a)*math.sqrt(b)),STI=float((a/control_mean)*(b/control_mean)) if control_mean>0 else None,
            SSI=float((1-b/a)/si) if a>0 and positive_si else None,
            index_status='complete' if a>0 and positive_si else 'zero_control' if a==0 else 'cohort_has_no_positive_stress_loss')
  rows.append(r)
 boot=_bootstrap_pairs(Y,d,replicates,level,np.random.default_rng(seed))
 summary={'paired_n':len(Y),'input_n':len(samples),'excluded_n':len(excluded),'control_mean':control_mean,'stress_mean':stress_mean,
          'mean_change':float((Y[:,1]-Y[:,0]).mean()),'mean_favorable_change':float(d*(Y[:,1]-Y[:,0]).mean()),
          'cohort_stress_intensity':si,'cohort_stress_intensity_status':'estimated' if positive_si else 'not_requested' if not yield_indices else 'undefined_zero_control_mean' if si is None else 'no_positive_stress_loss',
          'bootstrap':boot}
 reaction=_reaction_norm(X,samples,traits,cfg,level)
 cfg.update(bootstrap_replicates=replicates,confidence_level=level,seed=seed,yield_indices=yield_indices,yield_like_confirmed=yield_confirmed,ratio_scale_confirmed=ratio)
 result={'schema':'oryvia.stress_response.v1','status':'complete','config':cfg,'unit':unit,'phenotype':phenotype,'rows':rows,'summary':summary,'excluded_samples':excluded,'reaction_norm':reaction,
         'plot':{'paired':[{k:r[k] for k in ('sample_id','control','stress','change','favorable_change')} for r in rows],
                 'change':[{'sample_id':r['sample_id'],'value':r['favorable_change']} for r in rows],'reaction':reaction['curves'],'observations':reaction['observations']},
         'receipt':{'input_sha256':digest,'independent_unit':'unique material','paired_complete_case':True,'bootstrap_target':'cohort mean, not individual-material or Hap effect','ratio_zero_point_explicit':ratio,'new_hap_effect_estimated':False,'source_modified':False},
         'formulas':FORMULAS['stress'],'references':[r for r in REFERENCES if r['id'] not in ('JCGM101','SciPySubspace','SciPyProcrustes','Ioffe2010')],'files':[]}
 intervals=[{'quantity':k,**v,'confidence_level':level,'method':boot['method'],'n':len(Y)} for k,v in boot['intervals'].items()]
 return _export(result,outdir,values,samples,traits,{'stress_materials.tsv':rows,'stress_cohort_intervals.tsv':intervals,'excluded_materials.tsv':excluded,
                'reaction_norm_coefficients.tsv':reaction['rows'],'reaction_norm_predictions.tsv':reaction['curves'],'reaction_norm_observations.tsv':reaction['observations']})

def _basis(A,k,scale):
 Z=(A-A.mean(axis=0))/scale
 _,sv,Vt=np.linalg.svd(Z,full_matrices=False)
 tol=np.finfo(float).eps*max(Z.shape)*(sv[0] if len(sv) else 0)
 rank=int(np.sum(sv>tol))
 return Vt[:k].T if rank>=k else None,sv,rank

def _top_weights(value,k):
 cutoff=np.sort(value)[-k];above=value>cutoff;tied=value==cutoff
 weights=above.astype(float);weights[tied]=(k-int(above.sum()))/int(tied.sum())
 return weights

def analyze_perturbation(matrix,sample_ids,trait_names,config,outdir=None):
 allowed={'analysis','measurement_sd','noise_scales','replicates','seed','row_bootstrap','confidence_level','selected_traits','pca_components','standardize',
          'control_trait','stress_trait','unit','phenotype','comparable_confirmed','direction','top_k'}
 cfg=_config(config,allowed);X,samples,traits,values,digest=_input(matrix,sample_ids,trait_names)
 analysis=cfg.get('analysis','pca')
 if analysis not in ('pca','paired_contrast'):raise ValueError('analysis must be pca or paired_contrast')
 reps=_integer(cfg.get('replicates',200),'replicates',2,2000);seed=_integer(cfg.get('seed',0),'seed',0,2**32-1)
 row_bootstrap=_boolean(cfg,'row_bootstrap',True);standardize=_boolean(cfg,'standardize',False)
 level=_number(cfg.get('confidence_level',.95),'confidence_level')
 if not 0<level<1:raise ValueError('confidence_level must be between zero and one')
 scales=cfg.get('noise_scales',[0,.5,1,2])
 if not isinstance(scales,(list,tuple)) or not 1<=len(scales)<=9:raise ValueError('noise_scales needs one to nine nonnegative multipliers')
 scales=[_number(v,'noise scale') for v in scales]
 if min(scales)<0 or max(scales)>20 or len(set(scales))!=len(scales):raise ValueError('Noise scales must be unique numbers from 0 to 20')
 if analysis=='paired_contrast':
  c,s,d,unit,phenotype=_paired_settings(cfg,traits);chosen=[traits[c],traits[s]]
 else:
  chosen=cfg.get('selected_traits',traits)
  if not isinstance(chosen,list) or len(chosen)<2 or len(set(chosen))!=len(chosen) or any(v not in traits for v in chosen):raise ValueError('PCA needs at least two distinct known traits')
 indexes=[traits.index(v) for v in chosen];subset=X[:,indexes];keep=np.isfinite(subset).all(axis=1);Y=subset[keep];ids=[v for v,k in zip(samples,keep) if k]
 excluded=[{'sample_id':samples[i],'reason':'missing_in_selected_traits','missing_traits':[chosen[j] for j in np.flatnonzero(~np.isfinite(subset[i]))]} for i in np.flatnonzero(~keep)]
 if len(Y)<3:raise ValueError('Perturbation sensitivity requires at least three complete materials')
 if len(Y)*len(chosen)*reps*len(scales)*(2 if row_bootstrap else 1)>MAX_SIMULATION_CELLS:raise ValueError('Simulation exceeds the 100-million-cell work limit; reduce replicates or selected traits')
 sd=cfg.get('measurement_sd')
 if isinstance(sd,dict):
  if any(v not in traits for v in sd) or any(v not in sd for v in chosen):raise ValueError('measurement_sd must cover every selected trait and contain no unknown traits')
  sigma=np.array([_number(sd[v],'measurement_sd for '+v,True) for v in chosen])
 else:sigma=np.repeat(_number(sd,'measurement_sd',True),len(chosen))
 resolved_sigma=dict(zip(chosen,sigma.tolist()));rng=np.random.default_rng(seed);replicate_metrics=[];summaries=[];rows=[];excluded_traits=[]
 if analysis=='pca':
  spreads=Y.std(axis=0,ddof=1);variable=spreads>0
  excluded_traits=[{'trait':chosen[i],'reason':'constant_in_complete_baseline'} for i in np.flatnonzero(~variable)]
  Y=Y[:,variable];sigma=sigma[variable];chosen=[v for v,k in zip(chosen,variable) if k]
  if len(chosen)<2:raise ValueError('At least two nonconstant selected traits are required')
  unitscale=spreads[variable] if standardize else np.ones(len(chosen))
  _,sv,baseline_rank=_basis(Y,1,unitscale)
  default_k=min(2,baseline_rank,len(chosen)-1)
  k=_integer(cfg.get('pca_components',default_k),'pca_components',1,min(len(chosen)-1,len(Y)-1))
  if k>baseline_rank:raise ValueError('pca_components exceeds the baseline numerical rank')
  V0,sv,_=_basis(Y,k,unitscale);scores=(Y-Y.mean(axis=0))/unitscale@V0
  baseline={'sample_ids':ids,'traits':chosen,'components':k,'numerical_rank':baseline_rank,'loadings':V0,'scores':scores,'singular_values':sv,
            'scale':unitscale,'scale_mode':'fixed_baseline_sd' if standardize else 'original_units',
            'boundary_singular_gap':float(sv[k-1]-(sv[k] if k<len(sv) else 0))}
 else:
  contrast=d*(Y[:,1]-Y[:,0]);r0=rankdata(-contrast,method='average');top_k=_integer(cfg.get('top_k',min(10,len(Y))),'top_k',1,len(Y));w0=_top_weights(contrast,top_k)
  baseline={'sample_ids':ids,'traits':chosen,'contrast':contrast,'ranks':r0,'top_weights':w0,'top_k':top_k,'direction':cfg['direction'],'unit':unit,'phenotype':phenotype}
 for noise_scale in scales:
  local={'measurement_noise':[]}
  if row_bootstrap:local['material_bootstrap']=[]
  rank_draws=[];value_draws=[];weight_draws=[]
  for b in range(reps):
   perturbed=Y+noise_scale*sigma*rng.standard_normal(Y.shape)
   scenarios={'measurement_noise':perturbed}
   if row_bootstrap:scenarios['material_bootstrap']=perturbed[rng.integers(0,len(Y),size=len(Y))]
   for scenario,A in scenarios.items():
    rec={'scenario':scenario,'noise_scale':noise_scale,'replicate':b+1,'status':'complete'}
    if analysis=='pca':
     V,_,rank=_basis(A,k,unitscale);rec['numerical_rank']=rank
     if V is None:rec.update(status='rank_deficient',max_angle_deg=None,projector_overlap=None,procrustes_distance=None)
     else:
      angles=subspace_angles(V0,V);rotation,_=orthogonal_procrustes(V,V0)
      rec.update(max_angle_deg=float(np.degrees(angles).max()),projector_overlap=float(np.clip(np.linalg.norm(V0.T@V,'fro')**2/k,0,1)),procrustes_distance=float(np.linalg.norm(V@rotation-V0,'fro')/math.sqrt(k)))
    else:
     change=d*(A[:,1]-A[:,0]);rec['mean_favorable_change']=float(change.mean())
     if scenario=='measurement_noise':
      ranks=rankdata(-change,method='average');weights=_top_weights(change,top_k)
      rec.update(rank_rmse=float(np.sqrt(np.mean((ranks-r0)**2))),top_k_weighted_overlap=float(np.minimum(weights,w0).sum()/np.maximum(weights,w0).sum()))
      rank_draws.append(ranks);value_draws.append(change);weight_draws.append(weights)
    local[scenario].append(rec);replicate_metrics.append(rec)
  for scenario,records in local.items():
   metrics=['max_angle_deg','projector_overlap','procrustes_distance'] if analysis=='pca' else ['mean_favorable_change']+(['rank_rmse','top_k_weighted_overlap'] if scenario=='measurement_noise' else [])
   row={'scenario':scenario,'noise_scale':noise_scale,'replicates':reps,'valid_replicates':sum(r['status']=='complete' for r in records),'rank_deficient_replicates':sum(r['status']=='rank_deficient' for r in records),'interval_level':level,'interval_type':'simulation_quantiles'}
   for metric in metrics:
    interval=_interval([r[metric] for r in records if r.get(metric) is not None],level)
    for suffix in ('mean','lower','upper'):row[metric+'_'+suffix]=interval[suffix]
   summaries.append(row)
  if analysis=='paired_contrast':
   ranks=np.array(rank_draws);changes=np.array(value_draws);weights=np.array(weight_draws)
   for j,sid in enumerate(ids):
    ri=_interval(ranks[:,j],level);vi=_interval(changes[:,j],level)
    rows.append({'sample_id':sid,'noise_scale':noise_scale,'control':float(Y[j,0]),'stress':float(Y[j,1]),'baseline_favorable_change':float(contrast[j]),'baseline_rank':float(r0[j]),
                 'perturbed_change_mean':vi['mean'],'perturbed_change_lower':vi['lower'],'perturbed_change_upper':vi['upper'],
                 'mean_rank':ri['mean'],'rank_lower':ri['lower'],'rank_upper':ri['upper'],'top_k_frequency':float(weights[:,j].mean()),
                 'top_k_frequency_mc_se':float(weights[:,j].std(ddof=1)/math.sqrt(reps)),'positive_change_frequency':float(np.mean(changes[:,j]>0))})
 cfg.update(analysis=analysis,measurement_sd=resolved_sigma,noise_scales=scales,replicates=reps,seed=seed,row_bootstrap=row_bootstrap,confidence_level=level,standardize=standardize)
 if analysis=='pca':cfg.update(pca_components=k,selected_traits=chosen)
 else:cfg['top_k']=top_k
 result={'schema':'oryvia.perturbation.v1','status':'complete','config':cfg,'baseline':baseline,'rows':rows,'summary':summaries,'replicate_metrics':replicate_metrics,'excluded_samples':excluded,'excluded_traits':excluded_traits,
         'scenarios':{'measurement_noise':'Gaussian measurement perturbation only; scale zero reproduces the observed baseline',
                      'material_bootstrap':'The same measurement perturbation followed by whole-material resampling; scale zero isolates material composition'},
         'plot':{'sensitivity':summaries,'sample_ranks':rows,'baseline_scores':baseline.get('scores',[]),'baseline_loadings':baseline.get('loadings',[])},
         'receipt':{'input_sha256':digest,'independent_unit':'unique material','input_n':len(samples),'complete_n':len(Y),'measurement_model':'independent additive Gaussian noise in original units',
                    'row_bootstrap':'paired whole-material rows; duplicates remain one resampled unit' if row_bootstrap else 'disabled','pca_scaling':'fixed baseline scale in all simulations' if analysis=='pca' else 'not_applicable',
                    'interpretation':'sensitivity to specified measurement error and material composition','intervals_are_posterior':False,'new_hap_effect_estimated':False,'source_modified':False},
         'formulas':FORMULAS['perturbation'],'references':[r for r in REFERENCES if r['id'] in ('JCGM101','SciPySubspace','SciPyProcrustes','Efron1979','Ioffe2010')],'files':[]}
 return _export(result,outdir,values,samples,traits,{'perturbation_summary.tsv':summaries,'perturbation_replicates.tsv':replicate_metrics,'perturbation_sample_ranks.tsv':rows,'excluded_materials.tsv':excluded,'excluded_traits.tsv':excluded_traits})
