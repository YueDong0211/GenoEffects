"""Continuous scalar Fieller sets in the original exposure and outcome units."""
from decimal import Decimal, localcontext
from fractions import Fraction
import math

import numpy as np
from scipy import stats


def scalar_fieller(x, y, sigma, level, bounds=None):
    """Invert the scalar Gaussian residual test over every real effect."""
    def exact(value):
        return Fraction.from_float(float(value))

    def decimal(value):
        return Decimal(value.numerator) / Decimal(value.denominator)

    criterion = exact(stats.chi2.ppf(level, 1))
    g, outcome = exact(x), exact(y)
    vx, cov, vy = exact(sigma[0, 0]), exact(sigma[0, 1]), exact(sigma[1, 1])
    infinity = Decimal('Infinity')
    whole = [(-infinity, infinity)]

    def intervals_at(direct):
        # Coefficient and discriminant signs are exact for the supplied binary inputs.
        residual = outcome - direct
        a = g*g - criterion*vx
        b = 2*(criterion*cov - g*residual)
        c = residual*residual - criterion*vy
        if a == 0:
            if b == 0:
                return whole if c <= 0 else []
            root = decimal(-c/b)
            return [(-infinity, root)] if b > 0 else [(root, infinity)]
        disc = b*b - 4*a*c
        if disc < 0:
            return whole if a < 0 else []
        if disc == 0:
            root = decimal(-b/(2*a))
            return whole if a < 0 else [(root, root)]
        sqrt_disc = decimal(disc).sqrt()
        q = -(decimal(b) + (sqrt_disc if b >= 0 else -sqrt_disc))/2
        lo, hi = sorted((q/decimal(a), decimal(c)/q))
        return [(lo, hi)] if a > 0 else [(-infinity, lo), (hi, infinity)]

    def endpoint(value):
        if value.is_infinite():
            return None
        numeric = float(value)
        if not np.isfinite(numeric) or (numeric == 0 and value != 0):
            raise ValueError('Finite confidence-set endpoint exceeds binary64 range; change association units')
        return numeric

    with localcontext() as ctx:
        ctx.prec = 80
        lower, upper = (Fraction(0), Fraction(0)) if bounds is None else tuple(map(exact, bounds))
        pieces = intervals_at(lower)
        if upper != lower:
            pieces = pieces + intervals_at(upper)
            # For residuals inside the box the distance is zero, including zero variance.
            if g != 0:
                pieces.append(tuple(sorted((decimal((outcome-upper)/g), decimal((outcome-lower)/g)))))
            elif lower <= outcome <= upper:
                pieces = whole
        merged = []
        for lo, hi in sorted(pieces):
            if merged and lo <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(hi, merged[-1][1]))
            else:
                merged.append((lo, hi))
        intervals = [dict(lower=endpoint(lo), upper=endpoint(hi),
                          lower_inclusive=lo.is_finite(), upper_inclusive=hi.is_finite())
                     for lo, hi in merged]
    return {'kind': 'complete_scalar_fieller_set' if bounds is None else 'complete_scalar_bounded_direct_effect_set',
            'intervals': intervals, 'complete_continuous_set': True,
            'scope': ('Inversion under joint Gaussian errors. Known covariance gives nominal coverage for a fixed direct effect '
                      'and at least nominal coverage for a prespecified range containing the true direct effect. '
                      'Estimated covariance gives a plug-in sensitivity analysis.'),
            'endpoint_arithmetic': 'exact_rational_classification_80_digit_roots_binary64_export'}



def summarize_fieller(x, y, covariance, level=0.95):
    """Keep finite boundaries and their direction even when y/x is undefined.

    covariance is ordered (exposure, outcome). A None endpoint denotes
    infinity in the corresponding direction. Ratios that cannot be
    represented as finite binary64 values are omitted from numeric grids.
    """
    x, y = float(x), float(y)
    matrix = np.asarray(covariance, dtype=float)
    if not (math.isfinite(x) and math.isfinite(y) and 0 < level < 1):
        raise ValueError("Associations must be finite and the confidence level must lie in (0, 1)")
    if matrix.shape != (2, 2) or not np.isfinite(matrix).all() or not np.array_equal(matrix, matrix.T):
        raise ValueError("Expected a symmetric finite 2-by-2 sampling covariance")
    if min(matrix[0, 0], matrix[1, 1]) < 0:
        raise ValueError("Negative sampling variance")
    vx, cov, vy = map(Fraction.from_float, map(float, (matrix[0, 0], matrix[0, 1], matrix[1, 1])))
    if cov * cov > vx * vy:
        raise ValueError("Sampling covariance must be positive semidefinite")
    intervals = scalar_fieller(x, y, matrix, level)["intervals"]
    roots = sorted({edge for piece in intervals for edge in (piece["lower"], piece["upper"]) if edge is not None})
    if not intervals:
        shape = "empty"
    elif len(intervals) == 2:
        shape = "two_unbounded_rays"
    else:
        lo, hi = intervals[0]["lower"], intervals[0]["upper"]
        if lo is None and hi is None:
            shape = "all_real"
        elif lo is None:
            shape = "upper_bounded_ray"
        elif hi is None:
            shape = "lower_bounded_ray"
        elif lo == hi:
            shape = "singleton"
        else:
            shape = "bounded"
    ratio = y / x if x else None
    if ratio is not None and not math.isfinite(ratio):
        ratio = None
    return {"shape": shape, "roots": roots, "intervals": intervals, "ratio": ratio}
