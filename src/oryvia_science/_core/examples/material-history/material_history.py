"""Freeze material-specific historical phenotypes before any target measurements are available."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import tempfile
from collections import defaultdict
from datetime import date
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

HISTORY = {'sample_id', 'trial_id', 'season_id', 'available_date', 'trait', 'unit', 'value'}
TARGET = {'sample_id', 'group', 'trial_id', 'season_id', 'trait', 'unit'}
OBS = {'sample_id', 'trial_id', 'available_date', 'trait', 'unit', 'value'}
BASELINES = ['historical_mean', 'previous_material']
SCHEMA = 'oryvia.material_history/1'

def json_bytes(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf8')

def digest(data):
    return hashlib.sha256(data).hexdigest()

def iso_date(text):
    day = date.fromisoformat(text)
    if day.isoformat() != text:
        raise ValueError('Use ISO calendar dates YYYY-MM-DD')
    return day

def year_interval(label):
    match = re.fullmatch(r'(\d{4})(?:-(\d{4}))?', label)
    if not match:
        return None
    lo, hi = int(match[1]), int(match[2] or match[1])
    if lo > hi:
        raise ValueError('Season year range is reversed')
    return lo, hi

def check_forecast_year(cut, season):
    years = year_interval(season)
    if years and cut.year > years[0]:
        raise ValueError('Forecast date falls after the first target season year')
    return years

def number(text):
    value = float(text)
    if not math.isfinite(value) or (value == 0 and Decimal(str(text)) != 0):
        raise ValueError('Expected a finite phenotype or forecast representable at the supplied scale')
    return value

def table(path, required, optional=(), forecasts=False, allow_empty_value=False):
    data = path.read_bytes()
    reader = csv.DictReader(io.StringIO(data.decode('utf-8-sig'), newline=''), delimiter='\t')
    names = reader.fieldnames or []
    extra = set(names) - required - set(optional)
    if len(set(names)) != len(names) or not required.issubset(names):
        raise ValueError(f'{path.name}: invalid or repeated headers, required {sorted(required)}')
    if extra and not (forecasts and all(re.fullmatch(r'pred_[A-Za-z][A-Za-z0-9_]*', x) for x in extra)):
        raise ValueError(f'{path.name}: unexpected columns {sorted(extra)}')
    if {v[5:] for v in extra} & {'observed','outcome','value',*BASELINES}:
        raise ValueError('Reserved or duplicate forecast name')
    rows = list(reader)
    if not rows:
        raise ValueError(f'{path.name}: no data rows')
    for i, row in enumerate(rows, 2):
        if set(row) != set(names) or any(v is None or v.strip() != v or (not v and not (allow_empty_value and k == 'value')) for k, v in row.items()):
            raise ValueError(f'{path.name}:{i}: missing, extra, empty or padded fields')
    return rows, digest(data), sorted(extra)

def stable_mean(values):
    return math.fsum(values) / len(values)

def freeze(history, targets, forecast_date, outcome_range=None, range_source=None):
    cut = iso_date(forecast_date)
    target, ts, extras = table(targets, TARGET, forecasts=True)
    historic, hs, _ = table(history, HISTORY, optional=['source'])
    axes = {(r['trial_id'], r['season_id'], r['trait'], r['unit']) for r in target}
    if len(axes) != 1 or len({r['sample_id'] for r in target}) != len(target):
        raise ValueError('One target trial, campaign, phenotype and unit per batch, with unique material IDs')
    trial, season, trait, unit = axes.pop()
    target_years = check_forecast_year(cut, season)
    seen = {}
    trial_seasons = {}
    copies = 0
    for row in historic:
        if row['trait'] != trait or row['unit'] != unit:
            raise ValueError('Historical trait definition and unit must match the target')
        available = iso_date(row['available_date'])
        prior_years = year_interval(row['season_id'])
        if prior_years and (prior_years[1] > available.year or (target_years and prior_years[0] <= target_years[1] and prior_years[1] >= target_years[0])):
            raise ValueError('Historical seasonal windows overlap the target or end after the declared availability')
        if available >= cut or row['season_id'] == season or row['trial_id'] == trial:
            raise ValueError('History includes current campaign, target trial or data unavailable before forecast')
        campaign = trial_seasons.setdefault(row['trial_id'], row['season_id'])
        if campaign != row['season_id']:
            raise ValueError('One historical trial ID maps to different campaigns')
        key = (row['sample_id'], row['trial_id'])
        observation = (number(row['value']), row['available_date'], campaign, row.get('source'))
        if key in seen:
            if seen[key] != observation:
                raise ValueError(f'Conflicting historical rows for material and trial {key}')
            copies += 1
        seen[key] = observation
    by_material = defaultdict(list)
    for (ident, tr), record in sorted(seen.items()):
        by_material[ident].append((tr, record[0]))
    past = {k: stable_mean([v for _,v in obs]) for k,obs in by_material.items()}
    mean = stable_mean(list(past.values()))
    names = BASELINES + [x[5:] for x in extras]
    forecasts = []
    for r in sorted(target, key=lambda row:row['sample_id']):
        ident = r['sample_id']
        lookup = by_material.get(ident,[])
        preds = dict(historical_mean=mean, previous_material=past.get(ident,mean))
        preds.update({key[5:]: number(r[key]) for key in extras})
        forecasts.append(dict(sample_id=ident, group=r['group'], history_trials=[tr for tr,_ in lookup],
                              history_found=bool(lookup), predictions=preds))
    core = dict(schema=SCHEMA, forecast_date=forecast_date, trial_id=trial, season_id=season, trait=trait, unit=unit,
                input_sha256=dict(history=hs,targets=ts), method_ids=names, n_history_trials=len(trial_seasons),
                n_historical_materials=len(past), identical_duplicates_removed=copies, forecasts=forecasts)
    if (outcome_range is None) != (range_source is None):
        raise ValueError('Supply both a prespecified outcome range and its source')
    if outcome_range is not None:
        low, high = [number(v) for v in outcome_range]
        if low > high or not range_source.strip():
            raise ValueError('Use ordered finite limits and identify their source')
        core['outcome_support'] = dict(low=low, high=high, source=range_source.strip(), unit=unit)
    return {'record':core,'sha256':digest(json_bytes(core))}

def full_cohort_bounds(record, measured, coverage):
    """Attainable paired MSE gains on the original cohort under bounded missing outcomes."""
    support = record['outcome_support']
    low, high = (Fraction(str(support[key])) for key in ('low', 'high'))
    if any(value is not None and not low <= Fraction(str(value)) <= high for value in measured.values()):
        raise ValueError('A measured outcome is outside the frozen range. Review the input and its units.')
    reference = 'historical_mean'
    def display(endpoint):
        try:
            rounded = float(endpoint)
        except OverflowError:
            return None
        return rounded if rounded or not endpoint else None

    bounds = []
    for candidate in record['method_ids']:
        if candidate == reference:
            continue
        lower = upper = Fraction(0)
        for row in record['forecasts']:
            predictions = row['predictions']
            a = Fraction(str(predictions[candidate]))
            b = Fraction(str(predictions[reference]))
            value = measured.get(row['sample_id'])
            y_low, y_high = (low, high) if value is None else (Fraction(str(value)),) * 2
            # (y-b)^2 - (y-a)^2 is affine in y. Each missing outcome can
            # attain its own endpoint under the stated recordwise support.
            g1 = (a-b) * (2*y_low-a-b)
            g2 = (a-b) * (2*y_high-a-b)
            denom = len(coverage) * coverage[row['group']]['expected']
            lower += min(g1,g2) / denom
            upper += max(g1,g2) / denom
        bounds.append(dict(candidate=candidate, reference=reference,
                           lower=display(lower), upper=display(upper),
                           lower_exact=str(lower), upper_exact=str(upper)))
    return dict(population='full_frozen_cohort', weighting='equal_group',
                squared_unit=record['unit']+'^2', outcome_support=support, comparisons=bounds)

def scoring_packet(frozen, observations, allow_missing_outcomes=False):
    data = json.loads(frozen.read_bytes())
    record = data['record']
    if record.get('schema') != SCHEMA or digest(json_bytes(record)) != data['sha256']:
        raise ValueError('Forecast calibration record or hash was altered')
    obs, source_hash, _ = table(observations, OBS, optional=['season_id','source'], allow_empty_value=allow_missing_outcomes)
    measured = {}
    cut = iso_date(record['forecast_date'])
    check_forecast_year(cut, record['season_id'])
    for r in obs:
        if any(r[k]!=record[k] for k in ('trial_id','trait','unit')) or r.get('season_id',record['season_id']) != record['season_id']:
            raise ValueError('Measurement trial, season, phenotype or unit differs from the frozen request')
        if iso_date(r['available_date']) <= cut:
            raise ValueError('Target outcome must become available after forecasting')
        ident = r['sample_id']
        if ident in measured:
            raise ValueError(f'Duplicate target observation for {ident}')
        if allow_missing_outcomes and r['value'] in ('', '.', 'NA'):
            measured[ident] = None
        else:
            measured[ident] = number(r['value'])
    expected = {r['sample_id'] for r in record['forecasts']}
    if set(measured) - expected:
        raise ValueError('Observations include material IDs outside the frozen cohort')
    if not allow_missing_outcomes and set(measured) != expected:
        raise ValueError('Measured IDs must exactly match the frozen forecast cohort')
    rows = []
    missing = []
    coverage = {}
    for forecast in record['forecasts']:
        ident, group = forecast['sample_id'], forecast['group']
        counts = coverage.setdefault(group, dict(expected=0, measured=0))
        counts['expected'] += 1
        if measured.get(ident) is None:
            missing.append(dict(sample_id=ident, group=group, reason='missing_value' if ident in measured else 'no_record'))
            continue
        counts['measured'] += 1
        rows.append(dict(sample_id=ident, group=group, observed=measured[ident], predictions=forecast['predictions']))
    if not rows:
        raise ValueError('No measured outcomes in the frozen cohort')
    # The receipt holds provenance separately; the native schema accepts only documented keys.
    request = dict(method_id='multiobjective_loss',config=dict(aggregation='equal_group',reference_prediction='historical_mean'),
                   payload=dict(outcome_unit=record['unit'],evaluation_stage='heldout_test',candidate_ids=record['method_ids'],rows=rows))
    receipt = dict(forecast_sha256=data['sha256'], observations_sha256=source_hash,
                   request_sha256=digest(json_bytes(request)), n=len(rows),
                   n_frozen=len(expected), n_missing=len(missing), missing=missing,
                   coverage_by_group=coverage,
                   evaluation_population='observed_members_of_frozen_cohort' if missing else 'full_frozen_cohort')
    if missing:
        request['payload']['provenance'] = dict(evaluation_population=receipt['evaluation_population'],
                n_frozen=len(expected), n_measured=len(rows), groups_total=len(coverage),
                groups_measured=sum(c['measured']>0 for c in coverage.values()), forecast_sha256=data['sha256'])
        receipt['request_sha256'] = digest(json_bytes(request))
    if 'outcome_support' in record:
        bounds = full_cohort_bounds(record, measured, coverage)
        receipt['full_cohort_gain_bounds'] = bounds
        provenance = request['payload'].setdefault('provenance', {})
        provenance['full_cohort_gain_bounds'] = bounds
        receipt['request_sha256'] = digest(json_bytes(request))
    return request, receipt

def output_folder(path, files):
    path = path.resolve()
    if path.exists():
        raise ValueError('Use a new output directory')
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent,prefix='.oryvia-history-') as tmp:
        staging = Path(tmp).resolve()
        if staging.parent != path.parent:raise ValueError('Unexpected staging parent')
        bundle = staging/'content'
        bundle.mkdir()
        for name,content in files.items():
            (bundle/name).write_bytes(content)
        if path.exists():raise FileExistsError(path)
        os.rename(bundle,path)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    a=sub.add_parser('freeze',help='Predict before target outcomes are known')
    a.add_argument('--history',type=Path,required=True); a.add_argument('--targets',type=Path,required=True)
    a.add_argument('--forecast-date',required=True); a.add_argument('--out',type=Path,required=True)
    a.add_argument('--outcome-range',nargs=2,metavar=('LOW','HIGH'),
                   help='Plausible limits in phenotype units, fixed before harvest')
    a.add_argument('--range-source',help='Source of the prespecified limits')
    a=sub.add_parser('score',help='Open observed outcomes and generate a method-library request')
    a.add_argument('--frozen',type=Path,required=True);a.add_argument('--observations',type=Path,required=True)
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--allow-missing-outcomes',action='store_true',
                   help='Score measured rows only and record every missing material and group')
    args=parser.parse_args()
    if args.action=='freeze':
        frozen=freeze(args.history,args.targets,args.forecast_date,args.outcome_range,args.range_source)
        record=frozen['record']
        text=io.StringIO(newline='')
        writer=csv.writer(text,delimiter='\t',lineterminator='\n')
        writer.writerow(['sample_id','group','historical_trials',*record['method_ids']])
        for r in record['forecasts']:
            writer.writerow([r['sample_id'],r['group'],len(r['history_trials']),*[r['predictions'][k] for k in record['method_ids']]])
        output_folder(args.out,{'frozen.json':json_bytes(frozen),'predictions.tsv':text.getvalue().encode('utf8')})
    else:
        request,receipt=scoring_packet(args.frozen,args.observations,args.allow_missing_outcomes)
        output_folder(args.out,{'request.json':json_bytes(request),'receipt.json':json_bytes(receipt)})
def _native_entry():
    main()

