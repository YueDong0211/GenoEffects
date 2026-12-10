"""Point prediction policies learned from calibration environments.

Given source centres x and replicate effects y, the empirical MSE of a*x minus
the MSE of zero in environment e is A_e*a**2 - 2*B_e*a, where A_e=mean(x*x)
and B_e=mean(x*y). Both rules constrain a to [0,1]. No predictive distribution
or interval follows from the point loss alone.
"""
from collections import defaultdict
from fractions import Fraction
from math import isfinite
from numbers import Real

_ZERO = Fraction(0)
_ONE = Fraction(1)


def _ratio(value):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("point-policy observations must be one-dimensional finite numbers")
    value = float(value)
    if not isfinite(value):
        raise ValueError("point-policy observations must be finite numbers")
    numerator, denominator = value.as_integer_ratio()
    return numerator, denominator.bit_length() - 1


def _exact_mean(buckets, count):
    # The common denominator is a power of two. Delay alignment until each
    # environment is complete, avoiding squared overflow and loss on cancellation.
    exponent = max(buckets)
    numerator = sum(value << (exponent - key) for key, value in buckets.items())
    return Fraction(numerator, count << exponent)


def _bounded(value):
    return min(_ONE, max(_ZERO, value))


def _worst_slope(moments):
    # For nonnegative a the upper envelope has the active lines A*a-2*B.
    # Equal slopes contribute only their largest intercept.
    intercepts = {}
    for energy, covariance in moments:
        intercept = -2 * covariance
        if energy not in intercepts or intercept > intercepts[energy]:
            intercepts[energy] = intercept

    hull = []
    for slope, intercept in sorted(intercepts.items()):
        starts_at = None
        while hull:
            old_slope, old_intercept, old_start = hull[-1]
            starts_at = (old_intercept - intercept) / (slope - old_slope)
            if old_start is None or starts_at > old_start:
                break
            hull.pop()
        hull.append((slope, intercept, starts_at if hull else None))

    best_loss, best_x = _ZERO, _ZERO
    for idx, (slope, intercept, start) in enumerate(hull):
        left = max(_ZERO, start) if start is not None else _ZERO
        right = min(_ONE, hull[idx + 1][2]) if idx + 1 < len(hull) else _ONE
        if left > right:
            continue
        if slope:
            x = min(right, max(left, -intercept / (2 * slope)))
        else:
            x = left if intercept >= 0 else right
        loss = x * (slope * x + intercept)
        if (loss,x) < (best_loss,best_x):
            best_loss, best_x = loss, x
    return best_x


def _binary_energy(value):
    """Return m*2**e, .5<=m<1, even when mean(x*x) exceeds binary64."""
    if not value:
        return {"mantissa": 0.0, "exponent2": 0}
    n, d = value.numerator, value.denominator
    e = n.bit_length() - d.bit_length() + 1
    m = Fraction(n, d << e) if e >= 0 else Fraction(n << -e, d)
    if m < Fraction(1,2):
        m *= 2
        e -= 1
    rounded = float(m)
    if rounded == 1.0:
        rounded, e = 0.5, e + 1
    return {"mantissa": rounded, "exponent2": e}


def fit_point_policies(source_centers, observed, environments):
    """Fit environment-balanced and worst-environment point-risk slopes.

    Input entries must match by observation, allele direction and units. Repeated
    markers in different calibration environments are expected. The caller may
    separately use ASH posterior means or unshrunk source estimates for x.
    Returns unitless 'mean' and 'worst' slopes and per-environment diagnostics.
    A zero-denominator environment has constant zero regret for every slope;
    the smallest minimizing slope is returned when the robust optimum is tied.
    """
    groups = {}
    for source, measurement, env in zip(source_centers, observed, environments, strict=True):
        if not isinstance(env, str) or not env.strip():
            raise ValueError("each point-policy observation requires an environment")
        name = env.strip()
        if name not in groups:
            groups[name] = [0, defaultdict(int), defaultdict(int)]
        xn, xe = _ratio(source)
        yn, ye = _ratio(measurement)
        cell = groups[name]
        cell[0] += 1
        cell[1][2*xe] += xn*xn
        cell[2][xe+ye] += xn*yn
    if not groups:
        raise ValueError("at least one calibration observation is required")
    moments, reports = [], {}
    for name, (count, energies, products) in sorted(groups.items()):
        energy, covariance = _exact_mean(energies,count), _exact_mean(products,count)
        moments.append((energy,covariance))
        projection = float(_bounded(covariance/energy)) if energy else None
        reports[name] = {"n":count, "source_energy":_binary_energy(energy),
                         "projected_slope":projection,
                         "denominator_status":"positive" if energy else "zero"}
    denominator = sum(a for a,b in moments)
    mean = _bounded(sum(b for a,b in moments)/denominator) if denominator else _ZERO
    return {"mean":float(mean), "worst":float(_worst_slope(moments)),
            "environments":reports, "environment_count":len(groups)}
