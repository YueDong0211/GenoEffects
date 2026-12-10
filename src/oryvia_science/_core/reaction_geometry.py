"""Within-material reaction norms on the finite observations actually supplied."""
from bisect import bisect_left
from decimal import Decimal, localcontext
from fractions import Fraction
from math import isfinite


def _decimal(value):
    return Decimal(value.numerator) / Decimal(value.denominator)


def _output(record, key, value):
    """Keep the usual number when representable and retain out-of-range values explicitly."""
    try:
        number = float(value)
    except OverflowError:
        number = float('inf')
    if isfinite(number) and (number != 0 or value == 0):
        record[key] = number
    else:
        record[key] = None
        record.setdefault('outside_float_range', {})[key] = str(value)


def _bounds(record, prefix, mean, radius_squared):
    """Use a conjugate for the cancelling endpoint so its significant digits survive."""
    with localcontext() as ctx:
        ctx.prec = 50
        magnitude = _decimal(abs(mean))
        radius = _decimal(radius_squared).sqrt()
        large = magnitude + radius
        other = _decimal(mean * mean - radius_squared) / large if large else Decimal(0)
        lower, upper = (other, large) if mean >= 0 else (-large, -other)
        _output(record, prefix + '_lower', lower)
        _output(record, prefix + '_upper', upper)
        if radius_squared and record[prefix+'_lower'] == record[prefix+'_upper']:
            record[prefix + '_radius_scientific'] = str(radius)


def fit_material(x, y, requested, confidence, sid):
    """Fit in centered coordinates, evaluating products and residuals before conversion to binary64."""
    from engine import _raw_reference_critical
    n = len(x)
    df = n - 2
    ys = [Fraction.from_float(float(value)) for value in y]
    xbar, ybar = sum(x)/n, sum(ys)/n
    dx = [point-xbar for point in x]
    ss = sum(v*v for v in dx)
    slope = sum(v*(value-ybar) for v,value in zip(dx,ys))/ss
    residual_ss = sum((value-ybar-slope*v)**2 for value,v in zip(ys,dx))
    row = dict(sample_id=sid, observations=n, residual_df=df, observed_min=float(x[0]),
               observed_max=float(x[-1]), interval_status='conditional_ols' if df else 'two_points_no_residual_df')
    for key,val in [('slope',slope),('intercept',ybar-slope*xbar),('residual_ss',residual_ss),
                    ('center_intensity',xbar),('center_response',ybar)]:
        _output(row, key, val)
    critical = _raw_reference_critical(df, confidence) if df else None
    variance_factor = None
    if critical is not None and isfinite(critical):
        variance_factor = Fraction.from_float(critical)**2 * residual_ss/df
    elif df:
        row['interval_status'] = 'critical_value_unavailable'
    curves = []
    for x0 in requested:
        curve = dict(sample_id=sid, intensity=float(x0), status='within_observed_range',
                     interpolation=None, ols_mean=None, mean_lower=None, mean_upper=None,
                     prediction_lower=None, prediction_upper=None)
        if not x[0] <= x0 <= x[-1]:
            curve['status'] = 'outside_material_observed_range'
        else:
            j = bisect_left(x,x0)
            interpolated = ys[j] if x[j] == x0 else ys[j-1]+(ys[j]-ys[j-1])*(x0-x[j-1])/(x[j]-x[j-1])
            mean = ybar + slope*(x0-xbar)
            _output(curve, 'interpolation', interpolated)
            _output(curve, 'ols_mean', mean)
            if variance_factor is not None:
                leverage = Fraction(1,n) + (x0-xbar)**2/ss
                _bounds(curve, 'mean', mean, variance_factor*leverage)
                _bounds(curve, 'prediction', mean, variance_factor*(1+leverage))
        curves.append(curve)
    return row, curves

