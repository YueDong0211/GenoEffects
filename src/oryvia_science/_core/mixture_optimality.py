"""Simplex refinement and an independent log-domain optimality diagnostic.

Both routines accept optional positive row weights. A null-biased Dirichlet
penalty (lambda0 - 1) log pi_0 (Stephens 2017; ashr prior="nullbiased") is the
weighted log density of a pseudo-row whose only nonzero likelihood is the zero
component, so the penalized objective keeps the same concave form.
"""
from __future__ import annotations

import math
import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp


def _row_mean(values, row_weights):
    if row_weights is None:
        return float(np.mean(values))
    return float(row_weights @ values) / float(np.sum(row_weights))


def _segment_fraction(change, row_weights=None):
    """Argmax along a feasible segment, given relative row-density changes."""
    slope_numerator = change / max(1., change.max())
    if _row_mean(slope_numerator, row_weights) <= 0.:
        return 0.

    def slope(fraction):
        relative = 1. + fraction * change
        if np.any(relative <= 0.):
            return -math.inf
        return _row_mean(slope_numerator / relative, row_weights)

    return 1. if slope(1.) >= 0. else brentq(
        slope, 0., 1., xtol=np.finfo(float).tiny,
        rtol=4*np.finfo(float).eps, maxiter=2048)


def _refine_occupied_face(likelihood, pi, den, row_weights=None):
    """One feasible Newton update on the occupied simplex face, by weighted least squares."""
    pivot = int(np.argmax(pi))
    free = np.flatnonzero(pi > 0.)
    free = free[free != pivot]
    if len(free) == 0:
        return False
    tangent = (likelihood[:, free] - likelihood[:, pivot, None]) / den[:, None]
    # Solve the least-squares problem directly; forming a normal matrix would
    # square the condition number of neighboring component contrasts.
    if row_weights is None:
        design, target = tangent, np.ones(len(den))
    else:
        root = np.sqrt(row_weights)
        design, target = tangent * root[:, None], root
    try:
        free_step = np.linalg.lstsq(design, target, rcond=None)[0]
    except np.linalg.LinAlgError:
        return False
    direction = np.zeros_like(pi)
    direction[free] = free_step
    direction[pivot] = -np.sum(free_step)
    loss = np.flatnonzero(direction < 0.)
    if len(loss) == 0 or not np.isfinite(direction).all():
        return False
    with np.errstate(over='ignore'):
        limits = pi[loss] / -direction[loss]
    maximum = min(1., float(limits.min()))
    if maximum <= 0.:
        return False
    move = maximum * direction
    fraction = _segment_fraction(tangent @ move[free], row_weights)
    if fraction == 0.:
        return False
    updated = pi + fraction * move
    if fraction == 1.:
        updated[loss[limits == maximum]] = 0.
    if np.min(updated) < 0. or np.array_equal(updated, pi):
        return False
    pi[:] = updated / updated.sum()
    return True


def _exchange_to_improving_boundary(likelihood, pi, gradient, receiver, row_weights=None):
    """Move all donor mass only when the full segment has a positive derivative.

    Concavity makes the derivative at the *other* endpoint the smallest along
    this segment. Evaluate it per unit transferred, so its scale does not
    disappear with a tiny occupied weight. Equal columns have zero derivative.
    """
    eps = np.finfo(float).eps
    for donor in np.argsort(gradient, kind="stable"):
        if pi[donor] == 0. or donor == receiver:
            continue
        if gradient[receiver]-gradient[donor] <= 32.*eps*max(1.,gradient[receiver]):
            break
        candidate = pi.copy()
        candidate[receiver] += candidate[donor]
        candidate[donor] = 0.
        endpoint_density = likelihood @ candidate
        if np.min(endpoint_density) < np.finfo(float).tiny:
            continue
        with np.errstate(over="ignore"):
            slope = (likelihood[:,receiver]-likelihood[:,donor])/endpoint_density
        if row_weights is not None:
            slope = slope*row_weights
        scale = float(np.max(np.abs(slope)))
        if scale == 0. or not math.isfinite(scale):
            continue
        terms = slope/scale
        if math.fsum(terms) > 32.*eps*math.fsum(np.abs(terms)):
            pi[:] = candidate/candidate.sum()
            return True
    return False


def refine_weights(likelihood, weights, tolerance, max_steps, row_weights=None):
    """Maximize the same concave likelihood along feasible pair exchanges.

    With row_weights w_j > 0 the objective is sum_j w_j log(L_j pi) / sum_j w_j;
    None means equal weights and keeps the unweighted arithmetic unchanged.

    likelihood rows have a maximum of one. Move mass from the occupied
    component with the smallest gradient to the component with the largest.
    The one-dimensional derivative decreases monotonically. Use its root or
    the donor boundary if the derivative stays positive. The final numerical
    certificate is evaluated separately from the original log likelihoods.
    """
    pi = weights.copy()
    pi /= pi.sum()
    n = len(likelihood)
    if row_weights is not None:
        row_weights = np.asarray(row_weights, dtype=float)
        if (row_weights.shape != (n,) or not np.isfinite(row_weights).all()
                or np.any(row_weights <= 0.)):
            raise ValueError('Row weights must be finite, positive and aligned with likelihood rows')
        row_scale = row_weights / float(np.sum(row_weights))
    info = {'steps': 0, 'occupied_face_steps': 0, 'terminal_face_steps': 0,
            'strict_boundary_exchange_steps': 0,
            'max_steps': max_steps, 'tolerance': tolerance,
            'initial_gap': None, 'stop': 'budget'}
    for _ in range(max_steps + 1):
        den = likelihood @ pi
        if np.min(den) < np.finfo(float).tiny:
            info['stop'] = 'density_below_normal_range'
            break
        gradient = likelihood.T @ (((1. / n) / den) if row_weights is None else row_scale / den)
        receiver = int(np.argmax(gradient))
        gap = float(gradient[receiver] - pi @ gradient)
        if info['initial_gap'] is None:
            info['initial_gap'] = gap
        if gap <= tolerance:
            if (info['steps'] < max_steps and
                    _exchange_to_improving_boundary(likelihood, pi, gradient, receiver, row_weights)):
                info['steps'] += 1
                info['strict_boundary_exchange_steps'] += 1
                continue
            # The objective gap controls function value, not weight or posterior
            # sensitivity. A strictly interior optimum also equates occupied
            # scores. Recheck after each Newton/exchange update, including a
            # change of occupied face caused by a verified boundary move.
            occupied = gradient[pi > 0.]
            unresolved_face = np.ptp(occupied) > 32.*np.finfo(float).eps*max(1.,float(occupied.max()))
            if ((not info['terminal_face_steps'] or unresolved_face) and info['steps'] < max_steps
                    and _refine_occupied_face(likelihood, pi, den, row_weights)):
                info['steps'] += 1
                info['occupied_face_steps'] += 1
                info['terminal_face_steps'] += 1
                continue
            info['stop'] = 'gap'
            break
        if info['steps'] == max_steps:
            break
        # Once per complete grid sweep, resolve coupled occupied directions
        # simultaneously. Every accepted segment still uses the same objective.
        if info['steps'] and info['steps'] % len(pi) == 0 and _refine_occupied_face(likelihood, pi, den, row_weights):
            info['steps'] += 1
            info['occupied_face_steps'] += 1
            continue
        donor = int(np.argmin(np.where(pi > 0., gradient, np.inf)))
        mass = pi[donor]
        change = (mass * (likelihood[:, receiver] - likelihood[:, donor])) / den
        fraction = _segment_fraction(change, row_weights)
        gain = mass * fraction
        if gain == 0.:
            info['stop'] = 'roundoff'
            break
        pi[receiver] += gain
        pi[donor] -= gain
        info['steps'] += 1
    return pi / pi.sum(), info


def fixed_grid_optimality(log_likelihood, weights, row_weights=None):
    """Inspect f(p) = sum_j w_j log(sum_k p_k L_jk) / sum_j w_j on the simplex.

    Equal weights (row_weights=None) give the mean log likelihood. In exact
    arithmetic, concavity gives f* - f(p) <= max(d) - p @ d, with
    d_k = sum_j w_j L_jk/(L_j p) / sum_j w_j. The equality p @ d = 1 is a useful
    numerical check. Inactive components must remain in this calculation.
    Only a roundoff-sized simplex-sum discrepancy is normalized in a copy;
    the original weights are never edited. Invalid inputs raise ValueError;
    an unrepresentable numerical diagnostic returns an explicit unavailable.
    """
    ll = np.asarray(log_likelihood, dtype=float)
    supplied = np.asarray(weights, dtype=float)
    if (ll.ndim != 2 or not all(ll.shape) or supplied.shape != (ll.shape[1],)
            or np.isnan(ll).any() or np.isposinf(ll).any()
            or not np.isfinite(supplied).all() or np.any(supplied < 0)):
        raise ValueError('Fixed-grid diagnostic requires log densities and finite nonnegative aligned weights')
    total = math.fsum(map(float, supplied))
    simplex_tolerance = 8 * np.finfo(float).eps * len(supplied)
    if total <= 0 or abs(total - 1.) > simplex_tolerance:
        raise ValueError('Fixed-grid diagnostic weights must lie on the probability simplex')
    pi = supplied / total
    if row_weights is None:
        log_row_weights, row_total = None, float(ll.shape[0])
    else:
        row_weights = np.asarray(row_weights, dtype=float)
        if (row_weights.shape != (ll.shape[0],) or not np.isfinite(row_weights).all()
                or np.any(row_weights <= 0.)):
            raise ValueError('Fixed-grid diagnostic row weights must be finite, positive and aligned')
        log_row_weights, row_total = np.log(row_weights), math.fsum(map(float, row_weights))
    record = {
        'schema': 'oryvia.fixed_grid_optimality.v1', 'status': 'unavailable',
        'objective': ('mean_log_mixture_likelihood_on_the_supplied_fixed_grid' if row_weights is None
                      else 'row_weighted_mean_log_mixture_likelihood_on_the_supplied_fixed_grid'),
        'units': ('dimensionless_log_density_difference_per_observation' if row_weights is None
                  else 'dimensionless_log_density_difference_per_unit_row_weight'),
        'row_weight_total': row_total,
        'raw_gap': None, 'nonnegative_gap': None, 'weighted_gradient': None,
        'simplex_sum_input': total, 'simplex_sum_residual': total - 1.,
        'simplex_roundoff_tolerance': simplex_tolerance,
        'maximum_weight_adjustment_for_evaluation': float(np.max(np.abs(pi - supplied))),
        'minimum_weight': float(np.min(supplied)),
        'component_n': int(ll.shape[1]), 'observation_n': int(ll.shape[0]),
        'inactive_component_n': int(np.count_nonzero(pi == 0)),
        'all_components_checked': True, 'density_floor_used': False,
        'strict_machine_certificate': False,
        'scope': 'Numerical concavity residual for fixed component likelihoods only; not prior-grid, SE, LD, population, causal or biological calibration.',
    }
    logpi = np.full_like(pi, -np.inf)
    np.log(pi, out=logpi, where=pi > 0)
    log_gradient_sum = np.full_like(pi, -np.inf)
    # Bound extra temporary matrix storage; this is not a statistical setting.
    block_rows = max(1, min(4096, 524288 // len(pi)))
    for start in range(0, ll.shape[0], block_rows):
        part = ll[start:start + block_rows]
        offset = np.max(part, axis=1)
        if not np.isfinite(offset).all():
            record['reason'] = 'a_row_has_no_finite_component_log_density'
            return record
        with np.errstate(over='ignore', invalid='ignore'):
            centered = part - offset[:, None]
        # Finite subtraction outside range cannot be represented as a known
        # zero-density component; do not silently turn it into an exact zero.
        if np.any(np.isfinite(part) & ~np.isfinite(centered)):
            record['reason'] = 'log_density_difference_outside_binary64_range'
            return record
        logden = logsumexp(centered + logpi, axis=1)
        if not np.isfinite(logden).all():
            record['reason'] = 'fitted_mixture_has_no_positive_representable_density'
            return record
        with np.errstate(over='ignore', invalid='ignore'):
            ratios = centered - logden[:, None]
        if np.isnan(ratios).any() or np.isposinf(ratios).any():
            record['reason'] = 'log_gradient_ratio_outside_binary64_range'
            return record
        if log_row_weights is not None:
            ratios = ratios + log_row_weights[start:start + block_rows, None]
        log_gradient_sum = np.logaddexp(log_gradient_sum, logsumexp(ratios, axis=0))
    log_gradient = log_gradient_sum - math.log(row_total)
    maximum = float(np.max(log_gradient))
    record['maximum_log_gradient'] = maximum
    if not math.isfinite(maximum) or maximum > math.log(np.finfo(float).max):
        record['reason'] = 'gradient_outside_binary64_range'
        return record
    with np.errstate(over='ignore', under='ignore'):
        gradient = np.exp(log_gradient)
    if not np.isfinite(gradient).all():
        record['reason'] = 'gradient_outside_binary64_range'
        return record
    weighted = math.fsum(float(p) * float(d) for p, d in zip(pi, gradient))
    gap = float(np.max(gradient)) - weighted
    record.update(status='evaluated', raw_gap=gap, nonnegative_gap=max(0., gap),
                  weighted_gradient=weighted, weighted_gradient_identity_residual=weighted - 1.,
                  maximum_gradient=float(np.max(gradient)),
                  largest_ascent_component=int(np.argmax(gradient)),
                  roundoff_handling='raw gap retained; nonnegative_gap=max(raw_gap,0) is a display convention, not a rigorous rounded bound')
    return record
