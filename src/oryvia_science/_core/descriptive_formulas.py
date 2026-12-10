"""Canonical, pre-run equations for existing descriptive adapters.

These definitions expose the operations already executed by their owning
modules. They do not introduce fitted parameters, change input or certify
inferential validity. Source functions and reference roles are explicit.
"""
from __future__ import annotations

import copy


def _f(ident, latex, meaning, source, units, assumptions, urls):
    return {'id': ident, 'latex': latex, 'meaning': meaning,
            'source_anchors': [source], 'units': units,
            'assumptions': assumptions, 'reference_urls': urls}


RANK = 'https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.rankdata.html'
FW = 'https://doi.org/10.1071/AR9630742'
WRICKE = 'https://cran.r-project.org/web/packages/toolStability/toolStability.pdf'
SVD = 'https://numpy.org/doc/stable/reference/generated/numpy.linalg.svd.html'
FST = 'https://scikit-allel.readthedocs.io/en/stable/stats/fst.html'
NJ = 'https://doi.org/10.1093/oxfordjournals.molbev.a040454'
WF = 'https://doi.org/10.1155/2008/257864'
DIFF = 'https://www.cog-genomics.org/plink/2.0/diff'

FORMULAS = {'ranking_sensitivity': [{'id': 'ranking.percentiles',
                          'latex': 'u_{ij}=\\begin{cases}(\\operatorname{rank}_{\\rm '
                                   'average}(s_jx_{ij})-1)/(n-1),&n>1\\\\1/2,&n=1\\end{cases}',
                          'meaning': 'Within one trait and stability stratum, i indexes n eligible candidates '
                                     'and j a criterion. Larger favorable means and lower quantiles use s_j=1; '
                                     'risk and complete-deletion change use s_j=-1. Average ranks retain ties.',
                          'source_anchors': ['exploration.py:ranking_sensitivity'],
                          'units': 'u and ranks are dimensionless; source criteria retain their own units in '
                                   'exports.',
                          'assumptions': 'Only compare candidates within the same trait and availability '
                                         'stratum. Correlated criteria can repeat information.',
                          'reference_urls': ['https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.rankdata.html'],
                          'symbols': {'i,n': 'eligible candidate index and count within one trait/availability '
                                             'stratum',
                                      'j,d': 'criterion index and number of included criteria',
                                      'x_ij': 'original saved criterion value',
                                      's_j': 'prespecified favorable direction, +1 or -1',
                                      'rank_average': 'ascending rank with numerical ties averaged',
                                      'u_ij': 'favorable empirical percentile; one eligible candidate receives '
                                              '1/2'}},
                         {'id': 'ranking.grid',
                          'latex': 'S_i(w)=\\sum_{j=1}^{d}w_ju_{ij},\\quad w_j=k_j/m,\\quad k_j\\in\\mathbb '
                                   'N_0,\\quad\\sum_jk_j=m',
                          'meaning': 'm is the declared grid_steps and d the number of available criteria. '
                                     'Enumerate finite simplex weights and add the equal-weight reference if '
                                     'absent. The grid supplies preference scenarios; it is not a fitted '
                                     'probability law.',
                          'source_anchors': ['exploration.py:simplex_weights'],
                          'units': 'S and weights are dimensionless; m is a computational resolution.',
                          'assumptions': 'Rank ranges cover the enumerated grid, not every continuous weight '
                                         'vector. Numerical score ties are defined after rounding to 12 '
                                         'decimal places.',
                          'reference_urls': ['https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.rankdata.html'],
                          'symbols': {'i': 'candidate index',
                                      'j,d': 'criterion index and count',
                                      'w': 'dimensionless simplex preference vector',
                                      'k_j,m': 'nonnegative grid integer and positive grid resolution; sum '
                                               'k_j=m',
                                      'u_ij': 'empirical favorable percentile',
                                      'S_i': 'weighted percentile score, not probability of validity'}},
                         {'id': 'ranking.tied_membership',
                          'latex': 'a_i(w)=\\min\\!\\left\\{1,\\max\\!\\left[0,\\frac{k-r_i^{\\min}(w)+1}{r_i^{\\max}(w)-r_i^{\\min}(w)+1}\\right]\\right\\},\\quad '
                                   'f_i=|\\mathcal W|^{-1}\\sum_{w\\in\\mathcal W}a_i(w)',
                          'meaning': 'k is min(requested top_k,n); r_min and r_max are the descending-score '
                                     'positions spanned by the tie containing candidate i. Every tied group '
                                     'shares remaining positions evenly, so sum_i a_i(w)=k. f_i is the mean '
                                     'finite-grid share.',
                          'source_anchors': ['exploration.py:ranking_sensitivity'],
                          'units': 'a and f are fractions between zero and one.',
                          'assumptions': 'A finite-grid share is a sensitivity summary, not a posterior '
                                         'selection probability or a false-discovery guarantee.',
                          'reference_urls': ['https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.rankdata.html'],
                          'symbols': {'W': 'explicit finite set of enumerated weight vectors',
                                      'k': 'requested top count capped at eligible candidate count',
                                      'r_i^min,r_i^max': 'descending rank endpoints of the complete numerical '
                                                         'tie group',
                                      'a_i(w)': 'fractional share of remaining top-k positions',
                                      'f_i': 'average top-k share over W, with sum_i a_i(w)=k'}}],
 'environment_structure': [{'id': 'environment.additive_interaction',
                            'latex': 'I_{ij}=Y_{ij}-\\bar Y_{i\\cdot}-\\bar Y_{\\cdot j}+\\bar '
                                     'Y_{\\cdot\\cdot},\\quad I=U\\Sigma V^T,\\quad\\widehat '
                                     'Y^{(k)}_{ij}=\\bar Y_{i\\cdot}+\\bar Y_{\\cdot j}-\\bar '
                                     'Y_{\\cdot\\cdot}+(U_k\\Sigma_kV_k^T)_{ij}',
                            'meaning': 'Y contains n complete material rows and m selected environments '
                                       'measuring one phenotype. Means weight every retained cell equally. k '
                                       'is the requested display dimension capped at numerical rank. The '
                                       'exported residual is Y minus this reconstruction.',
                            'source_anchors': ['environment_structure.py:analyze_environment_structure'],
                            'units': 'Y, I, reconstruction and residual have the input phenotype unit.',
                            'assumptions': 'Environment selection precedes complete-row filtering. This '
                                           'decomposition does not estimate replicate-error variance or select '
                                           'a predictive rank.',
                            'reference_urls': ['https://numpy.org/doc/stable/reference/generated/numpy.linalg.svd.html',
                                               'https://doi.org/10.2307/2531585'],
                            'symbols': {'Y': 'n by m complete material-environment matrix of one comparable '
                                             'phenotype',
                                        'i,j': 'material and environment indices',
                                        'bar Y': 'equal-cell row, column and grand means identified by dotted '
                                                 'indices',
                                        'I': 'double-centered interaction matrix',
                                        'U,Sigma,V': 'SVD orthonormal factors and nonnegative singular-value '
                                                     'matrix',
                                        'k': 'declared display rank capped at numerical rank; not a '
                                             'cross-validated model dimension'}},
                           {'id': 'environment.ecovalence',
                            'latex': 'W_i=\\sum_{j=1}^{m}I_{ij}^2,\\quad e_j=\\bar Y_{\\cdot j}-\\bar '
                                     'Y_{\\cdot\\cdot},\\quad b_i=\\frac{\\sum_je_j(Y_{ij}-\\bar '
                                     'Y_{i\\cdot})}{\\sum_je_j^2}',
                            'meaning': 'W_i is Wricke ecovalence; e_j is the observed environment index; b_i '
                                       'is the Finlay–Wilkinson slope on that index. A constant index makes '
                                       'the slope undefined. Low W_i describes little interaction and is '
                                       'distinct from a favorable mean.',
                            'source_anchors': ['environment_structure.py:analyze_environment_structure'],
                            'units': 'W_i: phenotype unit squared; e_j: phenotype unit; b_i: dimensionless.',
                            'assumptions': 'All selected environments share the same phenotype, unit and '
                                           'scale. No automatic logarithmic transformation is applied.',
                            'reference_urls': ['https://doi.org/10.1071/AR9630742',
                                               'https://cran.r-project.org/web/packages/toolStability/toolStability.pdf'],
                            'symbols': {'I_ij': 'double-centered interaction for material i/environment j',
                                        'W_i': 'sum of squared interactions across m environments',
                                        'e_j': 'observed environment mean minus grand mean',
                                        'b_i': 'OLS slope of material phenotype on that observed index'}},
                           {'id': 'environment.deviation',
                            'latex': 'R_{ij}=Y_{ij}-\\bar '
                                     'Y_{i\\cdot}-b_ie_j,\\quad\\operatorname{RMSE}_i=\\sqrt{m^{-1}\\sum_jR_{ij}^2},\\quad\\operatorname{SE}(b_i\\mid '
                                     'e)=\\sqrt{\\frac{\\sum_jR_{ij}^2}{(m-2)\\sum_je_j^2}}',
                            'meaning': 'Deviation RMSE divides by m; the optional conditional slope SE '
                                       'estimates residual variance with m-2 degrees of freedom. The SE '
                                       'conditions on the observed environmental index.',
                            'source_anchors': ['environment_structure.py:analyze_environment_structure'],
                            'units': 'RMSE: phenotype unit; slope SE: dimensionless.',
                            'assumptions': 'Slope SE requires independent homoscedastic environment residuals '
                                           'with a fixed index; uncertainty from estimating the shared index '
                                           'is excluded.',
                            'reference_urls': ['https://doi.org/10.1071/AR9630742'],
                            'symbols': {'R_ij': 'deviation from material mean plus the fitted index slope',
                                        'm': 'number of selected measured environments',
                                        'b_i,e_j': 'material slope and observed environment index',
                                        'SE(b_i|e)': 'conditional OLS slope standard error, with residual df '
                                                     'm-2'}},
                           {'id': 'environment.gge',
                            'latex': 'G_{ij}=Y_{ij}-\\bar Y_{\\cdot j},\\quad G=U_G\\Sigma_GV_G^T,\\quad '
                                     'T=U_G\\Sigma_G^{1/2},\\quad P=V_G\\Sigma_G^{1/2},\\quad TP^T=G',
                            'meaning': 'The separate GGE display removes environment means only, retaining '
                                       'material main effects and interactions. Symmetric square-root '
                                       'singular-value scaling defines the plotted scores T and loadings P; '
                                       'the same scaling is used for the interaction display.',
                            'source_anchors': ['environment_structure.py:analyze_environment_structure'],
                            'units': 'The product TP^T has the phenotype unit; the symmetric factors split '
                                     'that scale.',
                            'assumptions': 'Axis sign and rotations within tied singular subspaces are '
                                           'coordinate choices. No biological pathway count or test is '
                                           'inferred from displayed axes.',
                            'reference_urls': ['https://numpy.org/doc/stable/reference/generated/numpy.linalg.svd.html'],
                            'symbols': {'G': 'n by m matrix after removing each environment mean only',
                                        'U_G,Sigma_G,V_G': 'SVD factors of G',
                                        'T,P': 'symmetrically scaled material scores and environment loadings',
                                        'TP^T': 'full-rank reconstruction; a displayed truncation reconstructs '
                                                'only its retained component'}}],
 'population_structure': [{'id': 'population.frequencies',
                           'latex': '\\widehat p_j=\\frac{\\sum_{i\\in O_j}g_{ij}}{2|O_j|},\\quad '
                                    'H_{E,j}=2\\widehat p_j(1-\\widehat p_j),\\quad '
                                    'H_{O,j}=|O_j|^{-1}\\sum_{i\\in O_j}\\mathbf1(g_{ij}=1)',
                           'meaning': 'g is diploid ALT dosage and O_j contains observed materials at marker j '
                                      'within the stated group. H_E is plug-in gene diversity. H_O is returned '
                                      'only when every observed value in that group-marker cell is an exact '
                                      '0/1/2 hardcall.',
                           'source_anchors': ['population_evolution.py:_marker_stats'],
                           'units': 'Frequencies and heterozygosities are dimensionless fractions.',
                           'assumptions': 'Continuous dosages support descriptive allele frequencies but do '
                                          'not identify observed heterozygous calls. Missing observations '
                                          'change each marker denominator.',
                           'reference_urls': ['https://scikit-allel.readthedocs.io/en/stable/stats/fst.html'],
                           'symbols': {'j,i': 'marker and material indices within a declared group',
                                       'O_j': 'materials with observed dosage at marker j',
                                       'g_ij': 'diploid ALT-copy dosage in [0,2]',
                                       'p_hat_j': 'ALT allele-frequency estimate',
                                       'H_E,j': 'plug-in expected heterozygosity 2p(1-p)',
                                       'H_O,j': 'fraction of exact heterozygous hardcalls; unavailable for '
                                                'continuous dosages'}},
                          {'id': 'population.hudson',
                           'latex': 'A_j=(p_{1j}-p_{2j})^2-\\frac{p_{1j}(1-p_{1j})}{n_{1j}-1}-\\frac{p_{2j}(1-p_{2j})}{n_{2j}-1},\\quad '
                                    'B_j=p_{1j}(1-p_{2j})+p_{2j}(1-p_{1j}),\\quad\\widehat '
                                    'F_{ST}=\\frac{\\sum_{j\\in J}A_j}{\\sum_{j\\in J}B_j}',
                           'meaning': 'n_aj counts observed allele copies (twice called diploid materials), '
                                      'not individuals. J is the eligible hardcall marker set satisfying group '
                                      'support. Aggregate by ratio of sums, retaining negative numerators and '
                                      'estimates; a zero summed denominator is undefined.',
                           'source_anchors': ['population_evolution.py:analyze_population'],
                           'units': 'F_ST is dimensionless.',
                           'assumptions': 'This allele-count sampling correction does not adjust inbreeding, '
                                          'relatedness, ascertainment or population history; no selection test '
                                          'is performed.',
                           'reference_urls': ['https://scikit-allel.readthedocs.io/en/stable/stats/fst.html',
                                              'https://doi.org/10.1101/gr.154831.113'],
                           'symbols': {'a=1,2': 'the two declared comparison groups',
                                       'p_aj,n_aj': 'ALT frequency and observed allele-copy count at marker j '
                                                    'in group a',
                                       'A_j,B_j': 'Hudson corrected between-group numerator and mismatch '
                                                  'denominator',
                                       'J': 'eligible hardcall markers with adequate group support',
                                       'F_ST': 'ratio of summed numerators to summed denominators, retaining '
                                               'negatives'}},
                          {'id': 'population.distance',
                           'latex': 'd_{ab}=\\frac{1}{2|J_{ab}|}\\sum_{j\\in J_{ab}}|g_{aj}-g_{bj}|',
                           'meaning': 'J_ab contains jointly observed markers for samples a and b. The same '
                                      'normalized dosage distance is used for hardcall IBS distance. IBS '
                                      'requires exact hardcalls; other dosage comparisons may be continuous.',
                           'source_anchors': ['population_evolution.py:analyze_population'],
                           'units': 'Distance is dimensionless in [0,1]; |J_ab| is reported separately.',
                           'assumptions': 'Pairs below min_pair_n remain unavailable. No imputation or silent '
                                          'marker thinning is used for these distances.',
                           'reference_urls': ['https://www.cog-genomics.org/plink/2.0/diff'],
                           'symbols': {'a,b': 'material pair',
                                       'J_ab': 'marker indices jointly observed for that pair',
                                       'g_aj,g_bj': 'aligned diploid ALT dosages',
                                       'd_ab': 'mean absolute dosage difference divided by two'}},
                          {'id': 'population.neighbor_joining',
                           'latex': 'Q_{ab}=(r-2)d_{ab}-\\sum_cd_{ac}-\\sum_cd_{bc},\\quad\\ell_{au}=\\frac{d_{ab}}2+\\frac{\\sum_cd_{ac}-\\sum_cd_{bc}}{2(r-2)},\\quad '
                                    'd_{uc}=\\frac{d_{ac}+d_{bc}-d_{ab}}2',
                           'meaning': 'At an NJ iteration with r active nodes, join the pair minimizing Q and '
                                      'set the other new branch length to d_ab minus l_au. Negative branch '
                                      'lengths are retained and flagged. Final three-node completion gives an '
                                      'unrooted distance representation.',
                           'source_anchors': ['population_evolution.py:neighbor_joining'],
                           'units': 'Branch lengths use the input distance scale.',
                           'assumptions': 'Requires a complete finite distance matrix. A serialization root '
                                          'does not identify an ancestor, divergence time or a species tree.',
                           'reference_urls': ['https://doi.org/10.1093/oxfordjournals.molbev.a040454',
                                              'https://scikit.bio/docs/latest/generated/skbio.tree.nj.html'],
                           'symbols': {'a,b,c': 'active node indices at one NJ iteration',
                                       'r': 'current number of active nodes',
                                       'Q_ab': 'NJ pair-selection criterion; not the CTMC generator',
                                       'u': 'new internal node joining a,b',
                                       'ell_au': 'branch from a to u; negative estimates retained and flagged',
                                       'd_uc': 'updated distance from u to active node c'}}],
 'domestication_simulation': [{'id': 'domestication.selection',
                               'latex': 'w_{aa}=1,\\quad w_{Aa}=1+hs,\\quad w_{AA}=1+s,\\quad '
                                        'p^*(p)=\\frac{p^2(1+s)+p(1-p)(1+hs)}{(1-p)^2+2p(1-p)(1+hs)+p^2(1+s)}',
                               'meaning': 'p is the frequency of allele A before viability selection, s its '
                                          'declared homozygote selection coefficient and h the dominance '
                                          'coefficient. The code evaluates this diploid selection recursion '
                                          'exactly for valid fitnesses.',
                               'source_anchors': ['population_evolution.py:selection_frequency'],
                               'units': 'Frequencies, relative fitnesses, s and h are dimensionless.',
                               'assumptions': 'One biallelic locus with random mating; s>-1 and 0<=h<=1. This '
                                              'is a scenario model rather than historical selection inference.',
                               'reference_urls': ['https://doi.org/10.1155/2008/257864'],
                               'symbols': {'p': 'frequency of allele A before viability selection',
                                           'w_aa,w_Aa,w_AA': 'relative genotype viabilities, normalized to '
                                                             'w_aa=1',
                                           's': 'declared homozygote selection coefficient, s>-1',
                                           'h': 'declared dominance coefficient in [0,1]',
                                           'p*(p)': 'post-selection gamete allele frequency before drift'}},
                              {'id': 'domestication.drift',
                               'latex': 'K_t\\mid '
                                        'p_{t-1}\\sim\\operatorname{Binomial}(2N_t,p^*(p_{t-1})),\\quad '
                                        'p_t=K_t/(2N_t),\\quad\\operatorname{Var}(p_t\\mid '
                                        'p_{t-1})=\\frac{p^*(1-p^*)}{2N_t}',
                               'meaning': 'N_t is the declared number of idealized diploid individuals at '
                                          'generation t, including a supplied bottleneck schedule. The '
                                          'selected and neutral (s=0) arms use separate seeded random streams.',
                               'source_anchors': ['population_evolution.py:simulate_domestication'],
                               'units': 'N_t counts individuals; K_t counts allele copies; t counts discrete '
                                        'generations.',
                               'assumptions': 'Nonoverlapping generations; no mutation, migration, linkage or '
                                              'selfing. N_t is not automatically a real census-size estimate.',
                               'reference_urls': ['https://doi.org/10.1155/2008/257864'],
                               'symbols': {'t': 'discrete generation index',
                                           'N_t': 'supplied idealized diploid population size at generation t',
                                           'K_t': 'new allele-A copy count in {0,...,2N_t}',
                                           'p_t': 'frequency after binomial reproductive sampling',
                                           'p*': 'exact viability-selection frequency used as binomial '
                                                 'probability'}},
                              {'id': 'domestication.neutral_variance',
                               'latex': 'p_0^{\\rm realized}=\\frac{\\lfloor 2N_0p_0+1/2\\rfloor}{2N_0},\\quad '
                                        'E_0[p_t]=p_0^{\\rm '
                                        'realized},\\quad\\operatorname{Var}_0(p_t)=p_0^{\\rm '
                                        'realized}(1-p_0^{\\rm '
                                        'realized})\\left[1-\\prod_{u=1}^{t}\\left(1-\\frac1{2N_u}\\right)\\right]',
                               'meaning': 'The initial frequency is rounded to the nearest realizable allele '
                                          'count with half ties upward. The mean and variance are exact '
                                          'neutral moments for the stated population-size schedule and fixed '
                                          'initial count, derived by total expectation and total variance of '
                                          'the binomial step.',
                               'source_anchors': ['population_evolution.py:simulate_domestication'],
                               'units': 'Mean and variance are on frequency and squared-frequency scales.',
                               'assumptions': 'These identities apply to the neutral arm. The deterministic '
                                              'selected recursion is not the mean of stochastic selected '
                                              'trajectories.',
                               'reference_urls': ['https://doi.org/10.1155/2008/257864'],
                               'symbols': {'p_0': 'requested initial allele frequency',
                                           'p_0^realized': 'frequency after rounding to a realizable initial '
                                                           'allele count, half ties upward',
                                           'N_0,N_u': 'declared initial and generation-u diploid sizes',
                                           'E_0,Var_0': 'expectation and variance under the neutral s=0 '
                                                        'simulation law',
                                           't': 'number of generations after the fixed initial count'}},
                              {'id': 'domestication.event_interval',
                               'latex': r'[p_L,p_U]=[B^{-1}_{k,R-k+1}(\alpha/2),\,B^{-1}_{k+1,R-k}(1-\alpha/2)]',
                               'meaning': 'At a fixed generation, independently simulated trajectories either reach the specified event or do not. Binomial inversion bounds its probability under the supplied scenario.',
                               'source_anchors': ['population_evolution.py:_event_limits','population_evolution.py:simulate_domestication'],
                               'units': 'Probability on [0,1].',
                               'assumptions': 'One arm, generation and event at a time. For k=0 set the lower limit to zero; for k=R set the upper limit to one. Known initial and absorbing states have deterministic limits.',
                               'reference_urls': ['https://doi.org/10.1093/biomet/26.4.404'],
                               'symbols': {'k': 'trajectories fixed or lost at this generation', 'R': 'independent trajectories', 'B⁻¹': 'beta quantile with the two displayed shape parameters', 'α': '0.05 for the two-sided pointwise interval'}},
                              {'id': 'domestication.monte_carlo',
                               'latex': '\\operatorname{MCSE}(\\bar p_t)=s_{p,t}/\\sqrt R,\\quad \\widehat '
                                        'P_{\\rm '
                                        'fix,t}=R^{-1}\\sum_{r=1}^{R}\\mathbf1(p_t^{(r)}=1),\\quad\\operatorname{MCSE}(\\widehat '
                                        'P_{\\rm fix,t})=\\sqrt{\\widehat P_{\\rm fix,t}(1-\\widehat P_{\\rm '
                                        'fix,t})/R}',
                               'meaning': 'R is the number of independent simulated trajectories and s_p,t '
                                          'their sample SD with denominator R-1. Loss uses the analogous event '
                                          'p_t=0. Displayed trajectory quantiles summarize the simulation '
                                          'distribution.',
                               'source_anchors': ['population_evolution.py:simulate_domestication'],
                               'units': 'MCSE and event proportions are dimensionless.',
                               'assumptions': 'The event MCSE is a plug-in simulation precision estimate and '
                                              'can equal zero at boundary counts; it is not a confidence '
                                              'interval or a biological certainty statement.',
                               'reference_urls': ['https://doi.org/10.1155/2008/257864'],
                               'symbols': {'r,R': 'independent simulated trajectory index and count',
                                           'p_t^(r)': 'allele frequency in trajectory r at generation t',
                                           's_p,t': 'sample SD across R independent trajectories, denominator '
                                                    'R-1',
                                           'P_hat_fix,t': 'proportion of trajectories at frequency exactly one '
                                                          'at t',
                                           'MCSE': 'Monte Carlo standard error of the simulation summary, not '
                                                   'uncertainty about historical parameters'}}],
 'sample_identity': [{'id': 'identity.exact_profile',
                      'latex': 'a\\sim b\\iff M_a=M_b,\\quad\\sum_jM_{aj}>0,\\quad g_{aj}=g_{bj}\\ \\text{for '
                               'every }j\\text{ with }M_{aj}=1',
                      'meaning': 'M_aj is the observed-call indicator on the same ordered, allele-aligned '
                                 'marker panel. Exact profile grouping requires identical masks and identical '
                                 'observed dosages, verified after hashing; wholly missing rows are not '
                                 'grouped.',
                      'source_anchors': ['sample_identity.py:analyze_sample_identity'],
                      'units': 'Dosage counts effect-allele copies in [0,2].',
                      'assumptions': 'No per-sample recoding, rounding or imputation. Identical measured '
                                     'profiles do not alone distinguish biological duplicates from genetically '
                                     'identical lines.',
                      'reference_urls': ['https://www.cog-genomics.org/plink/2.0/diff'],
                      'symbols': {'a,b': 'materials on the same ordered and allele-aligned marker panel',
                                  'M_aj': 'observed-call mask, one if a dosage is present',
                                  'g_aj': 'observed dosage; comparison is exact after candidate hashes match',
                                  'a~b': 'same observed mask with at least one call and identical observed '
                                         'dosage profile'}},
                     {'id': 'identity.discordance',
                      'latex': 'J_{ab}=\\{j:M_{aj}M_{bj}=1\\},\\quad q_{ab}(\\epsilon)=\\frac{\\sum_{j\\in '
                               'J_{ab}}\\mathbf1(|g_{aj}-g_{bj}|>\\epsilon)}{|J_{ab}|},\\quad '
                               'd_{ab}=\\frac{\\sum_{j\\in J_{ab}}|g_{aj}-g_{bj}|}{2|J_{ab}|}',
                      'meaning': 'q is the fraction of shared observations differing by more than the declared '
                                 'dosage tolerance epsilon; d is normalized mean absolute dosage difference. '
                                 'Both are undefined without shared observations. A nonzero tolerance affects '
                                 'q only, not exact profile groups.',
                      'source_anchors': ['sample_identity.py:analyze_sample_identity'],
                      'units': 'q and d are dimensionless; epsilon has dosage units.',
                      'assumptions': '0<=epsilon<0.5. Shared count and fraction, one-sided missingness and '
                                     'joint missingness are retained. There is no universal inferred identity '
                                     'threshold.',
                      'reference_urls': ['https://www.cog-genomics.org/plink/2.0/diff'],
                      'symbols': {'J_ab': 'jointly observed aligned markers',
                                  'epsilon': 'explicit dosage difference tolerance, 0<=epsilon<0.5',
                                  'q_ab': 'fraction of shared calls exceeding epsilon',
                                  'd_ab': 'normalized mean absolute dosage difference; independent of epsilon',
                                  'g_aj,g_bj': 'unaltered observed dosage values'}},
                     {'id': 'identity.work',
                      'latex': 'N_{\\rm pairs}=n(n-1)/2,\\quad W_{\\rm pair}=mN_{\\rm pairs}',
                      'meaning': 'n is the material count and m the aligned marker count. Pairwise comparison '
                                 'is skipped as a whole when either explicit work budget is exceeded; exact '
                                 'whole-profile grouping remains available.',
                      'source_anchors': ['sample_identity.py:analyze_sample_identity'],
                      'units': 'Counts of pairs and marker comparisons; not statistical sample sizes.',
                      'assumptions': 'The budget limits computation. It does not sample a convenient subset of '
                                     'markers or silently discard difficult pairs.',
                      'reference_urls': ['https://www.cog-genomics.org/plink/2.0/diff'],
                      'symbols': {'n,m': 'input material and aligned marker counts',
                                  'N_pairs': 'number of all unordered material pairs',
                                  'W_pair': 'upper work estimate m times N_pairs; used only for computational '
                                            'budgeting'}}]}


# Exact integer ordering is part of the runtime rank-grid implementation.
FORMULAS['ranking_sensitivity'].append({'id': 'preference.exact_order', 'latex': 'a_{ij}=2r_{ij}-2\\in\\mathbb Z,\\quad S_i=\\frac{\\sum_j a_{ij}k_j}{2(n-1)m},\\quad w_j=k_j/m', 'meaning': 'Average tied ranks are half-integers. For each finite weight-grid point, a common positive denominator means integer numerators determine ordering and exact ties, without decimal rounding. An added equal-weight point uses k_j=1 and m equal to criterion count. A single candidate has score 1/2.', 'symbols': {'r_ij': 'average favourable rank of candidate i on criterion j', 'a_ij': 'exact doubled rank offset', 'k_j,m': 'nonnegative integer grid coefficients and their positive sum', 'n': 'number of eligible candidates within this trait and stability stratum', 'S_i': 'dimensionless preference score'}, 'units': 'Dimensionless ranks and weights.', 'assumptions': ['The finite simplex grid is explicitly declared.', 'Integer ordering does not establish statistical superiority or probability of correct selection.', 'Fractional Top-k membership divides tied boundary positions equally.'], 'reference_urls': ['https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.rankdata.html'], 'source_anchors': ['exploration.py:ranking_sensitivity'], 'references': ['scipy_average_ranks']})

def definitions():
    """Return independent definitions without running any numerical analysis."""
    import environment_structure
    import population_evolution
    import sample_identity
    import stress_response
    formulas = copy.deepcopy(FORMULAS)
    formulas['stress_response'] = copy.deepcopy(stress_response.FORMULAS['stress'])
    formulas['measurement_sensitivity'] = copy.deepcopy(stress_response.FORMULAS['perturbation'])
    for method, anchor, units, assumptions in (
      ('stress_response', 'stress_response.py:analyze_stress',
       'Paired changes, TOL, MP, GMP, fitted means, CI and PI use the input phenotype unit; STI, SSI and SI are dimensionless; slope uses phenotype units per supplied gradient unit.',
       'Keep each original material paired. Ratio/yield indices require the declared ratio scale and valid denominators. Bootstrap repetitions are not additional materials.'),
      ('measurement_sensitivity', 'stress_response.py:analyze_perturbation',
       'X and supplied sigma_j use original trait units; lambda is dimensionless. Mathematical angles are radians; max_angle_deg is exported in degrees. Projector overlap, Procrustes distance, rank RMSE and weighted Jaccard are dimensionless.',
       'Noise SD and its independent Gaussian law are supplied sensitivity assumptions. PCA uses the same baseline trait SDs for every draw when standardize=true. The optional row bootstrap resamples complete materials after perturbation; its repeated rows are not new materials.')):
        for f in formulas[method]:
            f.setdefault('source_anchors',[anchor]); f.setdefault('units',units); f.setdefault('assumptions',assumptions)
            ids=set(f.get('references',[]))
            f['reference_urls']=[r['url'] for r in stress_response.REFERENCES if r['id'] in ids]
    formulas['measurement_sensitivity'].append(_f(
       'measurement.preprocessing',
       r'Z^{*(b)}_{ij}=(X^{*(b)}_{ij}-\bar X^{*(b)}_{\cdot j})/a_j,\quad a_j=\begin{cases}s_j^{\rm baseline},&\mathrm{standardize}\\1,&\mathrm{otherwise}\end{cases},\quad \theta_{\max,\deg}=\frac{180}{\pi}\max_l\theta_l',
       'PCA centers each perturbed or bootstrapped matrix separately and holds baseline sample SDs (denominator n-1) fixed when standardization is enabled. V_k contains its first k right singular vectors. A draw with numerical rank below k is flagged rather than assigned a zero angle. Principal angles are converted to degrees for max_angle_deg.',
       'stress_response.py:_basis',
       'Z is in original trait units without standardization and dimensionless with standardization. Exported maximum angle uses degrees.',
       'Complete baseline rows and nonconstant baseline traits define the fixed panel. k is fixed across draws; a small boundary singular-value gap can make that subspace unstable.',
       [SVD,'https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.subspace_angles.html']))
    formulas['measurement_sensitivity'][-1]['symbols'] = {'i,j,b': 'material, trait and perturbation replicate indices', 'X*': 'perturbed/bootstrapped measurement matrix before its own centering', 'a_j': 'baseline sample SD when standardizing, otherwise one', 'Z*': 'centered transformed matrix for PCA', 'V_k': 'first k right singular vectors under the fixed retained trait panel', 'theta_l': 'principal angles in radians', 'theta_max,deg': 'largest principal angle multiplied by 180/pi for the exported degree unit'}
    refs = {
      'ranking_sensitivity':[{'id':'scipy_average_ranks','title':'SciPy rankdata: average, minimum and maximum ranks for ties','url':RANK,'supports':'Rank definitions. The finite simplex and fractional Top-k arithmetic are explicit local sensitivity constructions, not a learned ranking law.'}],
      'environment_structure':copy.deepcopy(environment_structure.REFERENCES),
      'stress_response':[copy.deepcopy(r) for r in stress_response.REFERENCES if r['id'] not in ('JCGM101','SciPySubspace','SciPyProcrustes','Ioffe2010')],
      'measurement_sensitivity':[copy.deepcopy(r) for r in stress_response.REFERENCES if r['id'] in ('JCGM101','SciPySubspace','SciPyProcrustes','Efron1979','Ioffe2010')],
      'population_structure':[copy.deepcopy(r) for r in population_evolution.REFERENCES if r['id']!='wright_fisher_selection'],
      'domestication_simulation':[{'id':'Sethupathy2008','title':'A Tutorial of the Poisson Random Field Model in Population Genetics','url':WF,'doi':'10.1155/2008/257864','supports':'Binomial Wright–Fisher sampling framework. The supplied dominance fitness recursion and scheduled neutral-moment identity are stated explicitly by this implementation.'}],
      'sample_identity':copy.deepcopy(sample_identity.REFERENCES),
    }
    return {key:{'formulas':formulas[key],'references':refs[key]} for key in formulas}


def attach_definitions(catalogue):
    """Fill only the seven existing descriptive adapters with their definitions."""
    by_id=definitions()
    for method in catalogue['methods']:
        if method['id'] in by_id:
            method.update(copy.deepcopy(by_id[method['id']]))
    return catalogue
