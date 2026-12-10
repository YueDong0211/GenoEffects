"""Training-prediction geometry; no refitting, tuning, or candidate removal.

The rank calculation concerns the supplied finite OOF matrix, not population
identifiability or causal contribution. Rank deficiency on the affine hull does
not establish multiple optima on a constrained boundary of the simplex.
"""
from __future__ import annotations

import math
import numpy as np

REFERENCES = [
    {'id': 'BoydVandenberghe2004Weights',
     'title': 'Boyd S, Vandenberghe L (2004). Convex Optimization. Sections 3.1 and 4.4.',
     'url': 'https://web.stanford.edu/~boyd/cvxbook/',
     'supports': 'Strict convexity of a quadratic restricted to feasible affine directions. This diagnostic does not establish population generalization.'},
    {'id': 'NumPyRankWeights', 'title': 'NumPy: numerical matrix rank using singular values.',
     'url': 'https://numpy.org/doc/stable/reference/generated/numpy.linalg.matrix_rank.html',
     'supports': 'Floating-point rank threshold sigma_max * max(matrix dimensions) * machine epsilon; not a biological or statistical significance cutoff.'},
    {'id': 'Hill1973Weights', 'title': 'Hill MO (1973). Diversity and Evenness: A Unifying Notation and Its Consequences. Ecology 54:427–432.',
     'url': 'https://doi.org/10.2307/1934352',
     'supports': 'Order-two inverse concentration as a descriptive equivalent count. Here the categories are model weights, not species, samples, or independent genetic signals.'},
]

FORMULAS = [
    {'id': 'prediction_weights.geometry',
     'latex': r'B^TB=I,\quad\mathbf1^TB=0,\quad A=\operatorname{diag}(\sqrt{\omega})\,(Z-Z_{\cdot K}\mathbf1^T)B/s,\quad H_{\Delta}=2s^2A^TA',
     'meaning': 'Orthonormal simplex-tangent contrasts measure whether different prediction weights can be distinguished on the training OOF rows. Full column rank gives strictly convex pooled or equal-group squared loss on the affine hull. Rank deficiency alone does not determine uniqueness at a boundary solution.',
     'symbols': {'Z': 'n by K finite inner OOF prediction matrix',
                 'B': 'K by K-1 orthonormal Helmert basis of zero-sum weight changes',
                 'omega': 'positive row masses summing to one: 1/n for pooled, 1/(G*n_g) for equal-group',
                 's': 'positive common contrast scale, stored as input_prescale times contrast_scale without multiplying potentially overflowing binary64 factors; 1 when all contrasts are zero',
                 'A': 'weighted and scaled tangent prediction design',
                 'H_Delta': 'Hessian of squared prediction loss restricted to zero-sum weight changes'},
     'units': 'A and weights are dimensionless; H_Delta has squared phenotype units.',
     'assumptions': ['Only inner OOF training predictions enter; no test or calibration outcomes enter.',
                     'SVD rank is a finite-precision design diagnostic; the threshold addresses rounding, not sampling uncertainty.',
                     'For minimax, equal-group row masses define reference geometry only; no minimax uniqueness claim follows.'],
     'reference_urls': [r['url'] for r in REFERENCES[:2]]},
    {'id': 'prediction_weights.concentration',
     'latex': r'N_w=(\sum_k w_k^2)^{-1},\quad W_c=\sum_{k\in c}w_k,\quad N_{\mathrm{OOF}}=(\sum_c W_c^2)^{-1}',
     'meaning': 'Report weight concentration both over candidate slots and over groups of exactly identical OOF prediction columns. Neither count is a sample size or the number of independent biological signals. Coinciding OOF columns may differ on future inputs.',
     'symbols': {'w_k': 'fitted nonnegative candidate weight, with sum one',
                 'c': 'equivalence class of exactly identical binary64 OOF prediction columns',
                 'W_c': 'total fitted weight in that class',
                 'N_w': 'inverse squared-weight concentration over candidate slots',
                 'N_OOF': 'inverse squared-weight concentration after OOF equivalence aggregation'},
     'units': 'Dimensionless descriptive counts.',
     'assumptions': ['Aggregation is for reporting only and never deletes candidates or changes weights.',
                     'No interpretation as posterior model probability, causality, or effective sample size.'],
     'reference_urls': ['https://doi.org/10.2307/1934352']},
]


def weight_geometry(predictions, weights, groups=None, objective='pooled'):
    """Describe finite-design weight geometry without using any outcomes."""
    Z = np.asarray(predictions, dtype=float)
    w = np.asarray(weights, dtype=float)
    if Z.ndim != 2 or not Z.shape[0] or Z.shape[1] < 2 or not np.isfinite(Z).all():
        raise ValueError('Weight geometry requires finite OOF rows and at least two candidates')
    n, k = Z.shape
    if w.shape != (k,) or not np.isfinite(w).all() or np.any(w < 0) or np.any(w > 1+1e-8) or abs(math.fsum(w)-1) > 1e-8:
        raise ValueError('Weight geometry requires a feasible simplex weight vector')
    if objective not in ('pooled', 'group_equal', 'minimax'):
        raise ValueError('Unknown weight geometry objective')
    if groups is not None and (len(groups) != n or any(not isinstance(g, str) or not g.strip() for g in groups)):
        raise ValueError('Weight geometry groups must align with OOF rows')
    if objective != 'pooled' and groups is None:
        raise ValueError('Group weight geometry requires groups')
    omega = np.full(n, 1/n)
    if objective != 'pooled':
        labels, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
        omega = 1/(len(labels)*counts[inverse])
    # Subtract first where finite, to retain small represented differences on
    # a large common offset. Fall back to pre-scaling only for subtraction overflow.
    with np.errstate(over='ignore', invalid='ignore'):
        D = Z[:, :-1] - Z[:, [-1]]
    prescaled = not np.isfinite(D).all()
    input_scale = float(np.max(np.abs(Z))) if prescaled else 1.
    if prescaled:
        scaled = Z/input_scale
        D = scaled[:, :-1] - scaled[:, [-1]]
    contrast_scale = float(np.max(np.abs(D))) or 1.
    D = D/contrast_scale
    B = np.zeros((k, k-1))
    for j in range(k-1):
        denominator = math.sqrt((j+1)*(j+2))
        B[:j+1, j] = 1/denominator
        B[j+1, j] = -(j+1)/denominator
    A = np.sqrt(omega)[:, None] * (D@B[:-1])
    singular = np.linalg.svd(A, compute_uv=False)
    maximum = float(singular[0])
    threshold = maximum*max(A.shape)*np.finfo(float).eps
    rank = int(np.count_nonzero(singular > threshold))
    full = rank == k-1
    # Match the original represented columns, not rounded correlations or
    # floating-point contrasts. K is bounded by the caller's candidate budget.
    classes = []
    for column in range(k):
        for members in classes:
            if np.array_equal(Z[:, column], Z[:, members[0]]):
                members.append(column)
                break
        else:
            classes.append([column])
    mass = [math.fsum(float(w[j]) for j in members) for members in classes]
    total_mass = math.fsum(float(v) for v in w)
    return {
        'schema': 'oryvia.prediction_weight_geometry.v1',
        'training_row_n': n, 'candidate_n': k, 'simplex_tangent_dimension': k-1,
        'numerical_tangent_rank': rank, 'numerical_null_direction_n': k-1-rank,
        'singular_values': singular.tolist(), 'rank_threshold': threshold,
        'rank_threshold_basis': 'sigma_max * max(n, K-1) * binary64_epsilon',
        'tangent_condition_number': float(maximum/singular[-1]) if full else None,
        'strict_convexity_supported_at_numerical_rank': full if objective != 'minimax' else None,
        'boundary_solution_uniqueness': 'not_assessed',
        'row_measure': 'pooled' if objective == 'pooled' else 'equal_group',
        'minimax_reference_geometry_only': objective == 'minimax',
        'contrast_scale': contrast_scale, 'input_prescale': input_scale,
        'scale_representation': 's=input_prescale*contrast_scale; factors retained separately',
        'exact_oof_duplicate_groups': [{'candidate_indices': c, 'total_weight': m}
                                       for c, m in zip(classes, mass) if len(c) > 1],
        'unique_oof_prediction_column_n': len(classes),
        'candidate_weight_concentration_count': total_mass**2/math.fsum(float(v)*float(v) for v in w),
        'oof_class_weight_concentration_count': total_mass**2/math.fsum(v*v for v in mass),
        'supplied_weight_mass': total_mass,
        'concentration_normalized_by_supplied_mass': True,
        'outcomes_used': False, 'weights_changed': False, 'candidates_removed': False,
        'interpretation': 'Training OOF design and weight concentration only. Rank deficiency does not prove a nonunique constrained optimum; exact OOF agreement does not imply equal future predictions. These counts are not sample sizes, posterior probabilities, or biological contributions.',
    }
