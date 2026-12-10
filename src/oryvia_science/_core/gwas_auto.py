"""genoeffects gwas -g GENOTYPE -p PHENOTYPE -o OUTPUT [options]

Two tables in, association results out. Uses the same core as ORYVIA Workstation:
format and coding recognition, sample matching, Harness settings (Tracy-Widom
structure detection, QC and memory planning) and the shared association engine.
Exit codes: 0 complete, 1 failed, 2 partial (some traits not estimable), 64 invalid arguments.
"""
from __future__ import annotations

import argparse
import hashlib
import html as _html
import json
import math
import os
import re
import shlex as _shlex
import shutil
import sys
import tempfile
import time
from pathlib import Path

from oryvia_core import CORE_VERSION, plan as planning


class _Lazy:
    """A module that loads on first use: the help text needs no numerical package, the run does."""

    def __init__(self, module):
        self._module = module

    def __getattr__(self, name):
        import importlib
        return getattr(importlib.import_module(self._module), name)


intake = _Lazy('oryvia_core.intake')
# The encoding names of oryvia_core.intake.ENCODINGS, written here so that --help does not load the reader; a test checks them.
ENCODING_NAMES = ('allele_count', 'carrier', 'centered', 'dosage', 'fraction', 'haploid', 'homozygous_count', 'nucleotide',
                  'polyploid_count')


def execute(run_dir):
    from oryvia_core.pipeline import execute as implementation
    return implementation(run_dir)


def read_json(path):
    from oryvia_core.pipeline import read_json as implementation
    return implementation(path)


def write_json(path, value):
    from oryvia_core.pipeline import write_json as implementation
    return implementation(path, value)

EPILOG = """examples:
  genoeffects gwas -g genotypes.vcf.gz -p phenotypes.tsv -o gwas_run
  genoeffects gwas -g genotypes.tsv -p phenotypes.csv -o gwas_run --plan-only
  genoeffects gwas -g part1.tsv part2.tsv -p phenotypes.tsv -o gwas_run   (several genotype files are combined)
  genoeffects gwas -g genotypes.tsv -p phenotypes.tsv -o gwas_mlm --model mlm
  genoeffects gwas --from-request gwas_run/request.json -o gwas_again   run the saved command again

choosing a model:
  glm (default) fits the covariates and principal components with no kinship term.
  Use an MLM with VanRaden kinship when the sampling design or observed relatedness supports this model.
  Review lambdaGC with the QQ plot and study design. Polygenic signal can increase inflation with sample size
  (Yang et al. 2011, doi:10.1038/ejhg.2011.39). See Yu et al. 2006 (doi:10.1038/ng1702) and
  Kang et al. 2010 (doi:10.1038/ng.548) for mixed models. The MLM uses whole-genome kinship.

other stages (run genoeffects gwas STAGE --help for its options):
  pca       fit genotype-only reference PCs
  project   project external samples onto fixed reference PCs
  ld        export signed within-window unphased dosage correlations
  scan      scan traits by per-marker regression; no structure correction unless you pass --covariates
"""

# Shared-core messages keyed by stable code: the command line names its own options, not workstation controls.
CLI_HINTS = {'duplicate_role': 'Give each file one role: -g genotype, -p phenotype, -c covariates.'}
CLI_ISSUES = {'genotype_missing': 'No genotype file: give one with -g.',
              'phenotype_missing': 'No phenotype file: give one with -p.'}


class InputError(Exception):
    """A named input file cannot be used; reported as one line with exit code 1."""


# The plan names its settings with internal keys; messages must name the flag the user typed.
FLAG_OF = {'maf_min': '--maf-min', 'missing_max': '--missing-max', 'sample_missing_max': '--sample-missing-max',
           'mac_min': '--mac-min', 'structure_pcs': '--pcs', 'block_size': '--block-size'}


def _flags_named(text):
    for key, flag in FLAG_OF.items():
        text = re.sub(r'\b' + key + r'\b', flag, text)
    return text


def population_defaults(phenotype_rows):
    """The plan's marker-filter defaults (oryvia_core.plan: maf_min 0.05, or 0.01 from 100,000 samples; missing_max 0.2).

    The plan counts matched samples, which never exceed the phenotype rows; the phenotype row count is the
    value the population scan can read before matching, so it is the count used here.
    """
    return {'maf_min': 0.01 if phenotype_rows >= 100000 else 0.05, 'missing_max': 0.2}


def table_rows(path):
    """Data rows of a delimited table (header not counted), read without decoding the file."""
    with Path(path).open(encoding='utf8', errors='replace') as stream:
        return sum(1 for line in stream if line.strip()) - 1


def _runscope():
    """The run-scope helpers live beside this module in the core, so they are importable by name in the child process."""
    import runscope
    return runscope


def _status_of(folder):
    try:
        state = json.loads((Path(folder) / 'status.json').read_text(encoding='utf-8'))
        return state if isinstance(state, dict) else {}
    except (OSError, ValueError):
        return {}


def run_space_estimate(samples, markers, traits, input_bytes):
    """Bytes a two-table run needs at most: the decoded genotype store (one byte per genotype, twice over for the
    scan), the association table (about 400 bytes per marker and trait) and the copies of the inputs."""
    if markers:
        return 2 * int(samples) * int(markers) + int(markers) * max(1, int(traits)) * 400 + 2 * int(input_bytes) + 10 * 1024 ** 2
    return 3 * int(input_bytes) + 10 * 1024 ** 2


def output_problem(output):
    """Why the output folder cannot be created, as (exit code, message); None when it can be.

    Checked before any input is read, so a bad output path is reported without a plan or a long read.
    """
    out = Path(output).resolve()
    if out.exists():
        status = _status_of(out)
        if status.get('status') == 'running' and not _runscope().pid_alive(status.get('pid')):
            return 64, (f'{out} holds an unfinished run whose process has stopped (killed?). Run again with --resume to '
                        'run it again in that folder, or choose a new output directory.')
        return 64, f'{out} already exists; choose a new output directory.'
    ancestor = next((p for p in out.parents if p.exists()), None)
    if ancestor is None or not ancestor.is_dir():
        return 1, f'cannot create {out}: {ancestor or out.parent} is not a folder'
    if not os.access(ancestor, os.W_OK):
        return 1, f'cannot create {out}: no write permission in {ancestor}'
    return None


def parser():
    p = argparse.ArgumentParser(prog='genoeffects gwas', description=__doc__.split('\n\n')[1].replace('\n', ' '),
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=EPILOG)
    p.add_argument('-g', '--genotypes', type=Path, nargs='+',
                   help='Genotype file(s): table (either orientation), HapMap, VCF, PLINK .bed+.bim+.fam, .ped+.map or .raw. '
                        'Several files for the same samples or markers are combined. Required unless --from-request is given.')
    p.add_argument('-p', '--phenotypes', type=Path, help='One row per sample: an ID column and numeric traits. Required unless '
                                                         '--from-request is given.')
    p.add_argument('--from-request', type=Path, metavar='REQUEST.JSON',
                   help='Run again the command saved in a finished run folder (its request.json), with the inputs checked '
                        'against their recorded checksums, into the new folder given by -o. Default: off.')
    p.add_argument('-c', '--covariates', type=Path, help='Optional numeric covariates, one row per sample. Default: none. The '
                                                         'genotype principal components chosen by default (Tracy-Widom test) are added to them.')
    p.add_argument('-o', '--output', type=Path, help='New output directory; must not exist. Required; no default.')
    p.add_argument('--encoding', choices=sorted(ENCODING_NAMES) + ['binary'],
                   help='Genotype coding. Default: recognised from the file. Names as in genoeffects effects: carrier (0/1 presence; '
                        'binary is accepted as its old name), dosage (0, 1, 2 allele copies), nucleotide (A/C/G/T calls). '
                        'Other names: allele_count, centered, fraction, haploid, homozygous_count, polyploid_count.')
    p.add_argument('--ploidy', type=int, help='Ploidy in copies, a whole number; only with --encoding polyploid_count. '
                                              'Default: none (the coding must be polyploid_count).')
    p.add_argument('--traits', nargs='+', help='Analyse only these phenotype columns. Default: every numeric column.')
    p.add_argument('--maf-min', type=float, help='Minimum minor allele frequency, a fraction from 0 to 0.5. Default: 0.05, or 0.01 '
                                                 'from 100,000 samples (plan rule).')
    p.add_argument('--missing-max', type=float, help='Maximum missing rate per marker, a fraction from 0 to 1. Default: 0.2.')
    p.add_argument('--pcs', type=int, help='Number of principal components, a whole number. Default: the count the Tracy-Widom test '
                                           'finds significant (p < 0.01).')
    p.add_argument('--model', default='glm', help='glm (default): fixed-effect linear model. mlm: mixed linear model with '
                                                  'VanRaden kinship; see the notes below. Case does not matter.')
    p.add_argument('--sample-missing-max', type=float, metavar='FRACTION',
                   help='Remove samples missing more than this fraction of genotype calls (default 0.2; first-pass threshold).')
    p.add_argument('--mac-min', type=int, metavar='COUNT',
                   help='Do not test markers whose minor allele count among the samples used is below this (default 10).')
    p.add_argument('--fdr-all-traits', action=argparse.BooleanOptionalAction, default=None,
                   help='Also report one Benjamini-Hochberg family over all traits x markers (q_value_all_traits). '
                        'Default: on when there is more than one trait.')
    p.add_argument('--dosage-field', choices=['GT', 'DS'], default=None,
                   help='VCF input only. GT (default): hard calls, counting ALT copies. DS: expected ALT dosage.')
    p.add_argument('--block-size', type=int, help='Override markers per computing block.')
    p.add_argument('--plan-only', action='store_true', help='Recognise inputs and print the settings without running. Default: off.')
    p.add_argument('--json', action='store_true', help='Print the results as one JSON object on standard output. Default: off.')
    p.add_argument('--threads', default='auto', metavar='auto|quiet|full|N',
                   help='Worker processes: auto (chosen from the job size and the machine), quiet (at most 2), full (all '
                        'available physical cores), or an upper limit. Results are unchanged by worker count. Default: auto.')
    p.add_argument('--resume', action='store_true',
                   help='If -o holds this same command: a complete run is left as it is; an unfinished run is run again in '
                        'that folder from the start (the scan is not resumed part way). Default: off.')
    group = p.add_mutually_exclusive_group()
    group.add_argument('--quiet', action='store_true', help='Print no plan or progress lines; results and errors still print. Default: off.')
    group.add_argument('--verbose', action='store_true', help='Also print the input checksums on standard error. Default: off.')
    return p


def _record(path, role=None):
    path = Path(path).resolve()
    if not path.is_file():
        raise InputError(f'file not found: {path}')
    return {'upload_id': hashlib.sha256(str(path).encode()).hexdigest()[:32], 'path': path, 'name': path.name,
            'sha256': intake.sha256(path), 'role': role}


def _inputs(args):
    """Check that every named file exists before any file is read in depth."""
    genotypes = []
    companions = []
    for path in args.genotypes:
        record = _record(path)
        if intake.detect_format(record['path'], record['name']) in ('plink_bim', 'plink_fam', 'plink_map'):
            companions.append(record)  # PLINK companion files take their role from the file itself
        else:
            record['role'] = 'genotype'
            genotypes.append(record)
    phenotype = _record(args.phenotypes, 'phenotype')
    covariates = _record(args.covariates, 'covariates') if args.covariates else None
    return genotypes, companions, phenotype, covariates


def _combine_genotypes(genotypes, scratch, merges):
    """Several genotype files become one file, as in the workstation (intake.merge_files)."""
    if len(genotypes) < 2:
        return genotypes
    merged = intake.merge_files(genotypes, 'genotype', scratch)
    merges.append(merged.pop('merge_report'))
    return [merged]


def _run(args, scratch):
    genotypes, companions, phenotype, covariates = _inputs(args)
    merges = []
    files = _combine_genotypes(genotypes, scratch, merges) + companions + [phenotype]
    if covariates:
        files.append(covariates)
    if args.encoding == 'binary':
        # The old name of carrier: accepted, with one notice, so that both commands use one vocabulary.
        print("note: --encoding binary is now called carrier (the same 0/1 presence coding); binary is still accepted.", file=sys.stderr)
        args.encoding = 'carrier'
    if args.encoding:
        for f in files:
            if f['role'] == 'genotype':
                f['encoding'], f['ploidy'] = args.encoding, args.ploidy
    dataset = intake.assemble(files)
    for issue in dataset['issues']:
        message = CLI_ISSUES.get(issue.get('code'), issue['message'])
        print(('warning: ' if issue.get('severity') == 'warning' else 'error: ') + message, file=sys.stderr)
    if not dataset['ready']:
        return 1
    dataset['merges'] = merges
    from oryvia_core.profile import profile  # imports numpy: only the run needs it
    dataset['profile'] = profile(dataset)
    genotype = next(c for c in dataset['files'] if c['role'] == 'genotype')
    if args.dosage_field:
        if genotype['format'] != 'vcf':
            print('genoeffects gwas: --dosage-field applies only to VCF genotype input', file=sys.stderr)
            return 64
        declared = genotype.get('declared_fields') or []
        # DS needs a ##FORMAT DS declaration. GT is the default; it is refused only when the header declares other fields.
        if (args.dosage_field == 'DS' and 'DS' not in declared) or (args.dosage_field == 'GT' and declared and 'GT' not in declared):
            print(f"genoeffects gwas: --dosage-field {args.dosage_field} needs a ##FORMAT={args.dosage_field} line in the VCF header; "
                  f"the header declares {', '.join(declared) or 'no field'}", file=sys.stderr)
            return 64
    overrides = {k: v for k, v in (('traits', args.traits), ('maf_min', args.maf_min), ('missing_max', args.missing_max),
                                   ('structure_pcs', args.pcs), ('block_size', args.block_size), ('model', args.model),
                                   ('sample_missing_max', args.sample_missing_max), ('mac_min', args.mac_min),
                                   ('fdr_all_traits', args.fdr_all_traits), ('dosage_field', args.dosage_field)) if v is not None}
    try:
        plan = planning.plan_gwas(dataset, overrides)
    except ValueError as error:
        print(f'genoeffects gwas: {_flags_named(str(error))}', file=sys.stderr)
        return 64
    coding = plan['encoding'].get('encoding')
    if not coding:
        # The shared reader recognises no coding for this file: say what to check instead of failing inside the scan.
        raise InputError(f"could not recognise the genotype coding of {genotype['name']}. Check the delimiter (comma, tab "
                         f"or spaces; semicolons are not read), that sample IDs are in the first column, or set the coding "
                         f"with --encoding.")
    if args.ploidy is not None and coding != 'polyploid_count':
        print(f'genoeffects gwas: --ploidy applies only to polyploid_count coding; {genotype["name"]} is coded {coding}. '
              f'Remove --ploidy.', file=sys.stderr)
        return 64
    def info(text):
        """The plan and progress go to standard error; with --plan-only the plan is the result, so standard output."""
        if not args.quiet:
            print(text, file=sys.stdout if args.plan_only else sys.stderr)

    for merge in merges:
        info(f"combined  {len(merge['files'])} {merge['role']} files: {', '.join(merge['files'])} ({merge['method']})")
    match = dataset['sample_match'] or {}
    info(f"genotype  {genotype['name']}: {genotype['format']}, coding {plan['encoding'].get('encoding')}, "
         f"{genotype.get('layout', {}).get('orientation', 'native')}")
    info(f"samples   {match.get('matched_n')} matched (genotype {match.get('genotype_n')}, phenotype {match.get('phenotype_n')})")
    info(f"model     {plan['model']}: {plan['model_reason']}")
    if plan.get('model_recommendation'):
        info(f"note      {plan['model_recommendation']['reason']}")
    for key, item in plan['params'].items():
        value = len(item['value']) if key == 'traits' else item['value']
        info(f"{key:<20}  {value}{'  (user setting)' if item.get('set_by_user') else ''}  {item['reason']}")
    if args.verbose:
        for name, digest in sorted((f['name'], f.get('sha256')) for f in dataset['files'] if f.get('sha256')):
            info(f"input     {name}  sha256 {digest}")
    if args.plan_only:
        return 0
    out = args.output
    if out.exists():
        print(f'genoeffects gwas: {out} already exists; choose a new output directory.', file=sys.stderr)
        return 64
    # Refuse before any work when the estimate exceeds the free space; both amounts are reported.
    runscope = _runscope()
    input_bytes = sum(Path(r['path']).stat().st_size for r in [*genotypes, *companions, phenotype, *([covariates] if covariates else [])])
    markers = planning._estimate_markers(genotype) or genotype.get('variant_n') or 0
    needed = run_space_estimate(match.get('matched_n') or 0, markers, len(plan['params']['traits']['value']), input_bytes)
    runscope.require_free(out.parent, needed, 'this run')
    out.mkdir(parents=True)
    plan['resources'] = _compute_resources(args, plan, genotype, match.get('matched_n') or 0)
    run_inputs = [{'role': r.get('role') or 'plink', 'path': str(r['path']), 'sha256': r['sha256']}
                  for r in [*genotypes, *companions, phenotype, *([covariates] if covariates else [])]]
    write_json(out / 'request.json', {'name': out.name, 'dataset': dataset, 'plan': plan, 'source': 'genoeffects',
                                      'argv': args.saved_argv, 'inputs': run_inputs,
                                      'inference_sha256': runscope.inference_identity()})
    write_json(out / 'status.json', {'status': 'queued', 'core_version': CORE_VERSION})
    info(f"running   {match.get('matched_n')} matched samples; the scan writes to {out}")
    started = time.monotonic()
    state = execute(out)
    if state.get('status') != 'complete':
        error = state.get('error') or {}
        print(f"genoeffects gwas: {error.get('message', state.get('status'))} {error.get('hint', '')}".strip(), file=sys.stderr)
        return 1
    info(f"finished  in {time.monotonic() - started:.1f} s")
    summary = read_json(out / 'summary.json')
    shutil.rmtree(out / 'inputs' / '_transpose', ignore_errors=True)
    analysis = read_json(out / 'results' / 'analysis.json')
    write_run_documents(out, plan, summary, analysis,
                        {'genotype_name': genotype['name'], 'genotype_format': genotype['format'],
                         'phenotype_name': phenotype['name'], 'covariates_name': covariates['name'] if covariates else None},
                        args.saved_argv, _versions(CORE_VERSION), read_json(out / 'status.json'))
    info(f"documents summary.txt, methods.md, reproduce.sh, figures/ and report.html are in {out}")
    changed = _input_change(run_inputs, [r['path'] for r in run_inputs])
    if changed:
        write_json(out / 'status.json', {'status': 'failed', 'error': {'message': changed}})
        raise InputError(changed)
    exit_code = 2 if any(t['tested_n'] == 0 for t in summary['traits']) or analysis.get('unestimable_traits') else 0
    runscope.save_completion(out, GWAS_RESULTS, exit_code)
    if args.json:
        _print_json_summary(out, summary, analysis, exit_code)
        return exit_code
    print(f"done      {summary['sample_n']} samples, {summary['variant_n']} markers, {len(summary['traits'])} traits")
    # Per-trait mixed-model records (h and its boundary flag) are kept in analysis.json, not in summary.json.
    mlm_by_trait = {r['trait']: r.get('mlm') or {} for r in analysis.get('summary', {}).get('traits', [])}
    mixed = analysis.get('model') == 'MLM'
    for t in sorted(summary['traits'], key=lambda t: t['min_p'] if t['min_p'] is not None else 1)[:10]:
        lam = f"{t['lambda_gc']:.3f}" if t['lambda_gc'] is not None else 'NA'
        estimate = mlm_by_trait.get(t['trait']) or {}
        h_text = ''
        if estimate.get('h') is not None:
            h_text = f"  h {estimate['h']:.3f}" + (' (at the search boundary)' if estimate.get('h_on_boundary') else '')
        min_p = f"{t['min_p']:.3g}" if t['min_p'] is not None else 'NA'
        print(f"  {t['trait']:<20} tested {t['tested_n']:>7}  lambdaGC {lam}  min p {min_p}  Bonferroni {t['bonferroni_hits']}  BH<0.05 {t['fdr_hits_0_05']}{h_text}")
    if mixed:
        hs = [m['h'] for m in mlm_by_trait.values() if m.get('h') is not None]
        span = f", h from {min(hs):.3f} to {max(hs):.3f}" if hs else ''
        print(f"model     MLM (mixed linear model, whole-genome VanRaden kinship): leave-one-chromosome-out is not applied; "
              f"h estimated for {len(hs)} of {len(summary['traits'])} traits{span}; h for every trait is in analysis.json (summary.traits[].mlm.h)")
    print(f"results   {out / 'results' / 'association.tsv'}")
    return exit_code


# ---------------------------------------------------------------- run documents
# Everything written here comes from the plan, the summary and the analysis record, never from typed text.
# No timestamps appear in these files, so a replayed run writes the same bytes for the same inputs and settings.

FIGURE_POINT_LIMIT = 20000   # ADR-012: above this many tested markers a trait's plots are binned
HIST_STEP = 0.001            # QQ values above the limit are read from a histogram of -log10 p in steps of this size
QQ_RANKS = 5000              # QQ ranks plotted above the limit
BIN_BP = 100000              # Manhattan position bin above the limit: the smallest p per 100 kb per chromosome
OUTPUT_TOKEN = '@OUTPUT@'    # stands in for the output folder in the saved command, so a replay can name a new one


def _installed(name):
    from importlib import metadata as _metadata
    try:
        return _metadata.version(name)
    except _metadata.PackageNotFoundError:
        return 'not installed'


def _chrom_order(chrom):
    text = str(chrom or '').strip()
    if text.lower().startswith('chr'):
        text = text[3:]
    if text.isdigit():
        return (0, int(text), '')
    rank = {'X': 23, 'Y': 24, 'MT': 25, 'M': 25}.get(text.upper())
    if rank is not None:
        return (0, rank, '')
    return (1, 0, text)


def read_association(path):
    """Rows of the association table as dictionaries, read one line at a time."""
    with Path(path).open(encoding='utf8', newline='') as stream:
        header = stream.readline().rstrip('\r\n').split('\t')
        for line in stream:
            yield dict(zip(header, line.rstrip('\r\n').split('\t')))


def trait_figure_data(path, trait, tested_n, threshold):
    """The points for one trait's plots, bounded for large tables (ADR-012).

    Up to FIGURE_POINT_LIMIT tested markers, every marker is plotted and the QQ uses every p value.
    Above it, each marker below the threshold is kept, the smallest p per 100 kb bin per chromosome is kept
    for the rest, and the QQ values come from a histogram of -log10 p in steps of HIST_STEP.
    """
    exact = tested_n <= FIGURE_POINT_LIMIT
    points, bins, chrom_max, hist, seen = [], {}, {}, {}, 0
    for row in read_association(path):
        if row.get('trait') != trait:
            continue
        try:
            p = float(row['p_value'])
            position = int(row['position'])
        except (KeyError, ValueError, TypeError):
            continue
        if not (p > 0 and p == p):
            continue
        seen += 1
        chrom = row.get('chromosome') or 'NA'
        order = _chrom_order(chrom)
        chrom_max[(order, chrom)] = max(chrom_max.get((order, chrom), 0), position)
        y = -math.log10(p)
        if exact:
            points.append((order, chrom, position, y))
            continue
        hist[round(y / HIST_STEP)] = hist.get(round(y / HIST_STEP), 0) + 1
        if p < threshold:
            points.append((order, chrom, position, y))
        else:
            cell = (order, chrom, position // BIN_BP)
            if cell not in bins or y > bins[cell][3]:
                bins[cell] = (order, chrom, position, y)
    if not exact:
        points = points + list(bins.values())
    if exact:
        qq = _qq_exact(points)
    else:
        qq = _qq_from_histogram(hist, seen)
    return {'points': points, 'chrom_max': chrom_max, 'qq': qq, 'tested': seen, 'exact': exact}


def _qq_exact(points):
    ys = sorted((y for *_, y in points), reverse=True)  # observed -log10 p, largest first
    n = len(ys)
    return [(-math.log10((i + 0.5) / n), ys[i]) for i in range(n)] if n else []


def _qq_from_histogram(hist, n):
    if not n:
        return []
    ranks = sorted({int(round(1 + k * (n - 1) / max(1, QQ_RANKS - 1))) for k in range(QQ_RANKS)})
    cells = sorted(hist.items(), reverse=True)          # largest -log10 p first
    out, cumulative, wanted, cell = [], 0, 0, 0
    for rank in ranks:
        while cell < len(cells) and cumulative < rank:
            cumulative += cells[cell][1]
            last = cells[cell][0] * HIST_STEP
            cell += 1
        out.append((-math.log10((rank - 0.5) / n), last if cumulative >= rank else 0.0))
    return out


def _axis_offsets(chrom_max):
    offsets, total = {}, 0
    for key in sorted(chrom_max):
        offsets[key[1]] = total
        total += chrom_max[key] + BIN_BP
    return offsets, total or 1


def manhattan_svg(data, threshold, title):
    width, height, left, bottom, top = 900, 360, 56, 40, 24
    offsets, span = _axis_offsets(data['chrom_max'])
    ymax = max([y for *_, y in data['points']] or [1]) * 1.05 or 1
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
           f'<title>{_html.escape(title)}</title>',
           f'<line x1="{left}" y1="{height - bottom}" x2="{width - 10}" y2="{height - bottom}" stroke="#333"/>',
           f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height - bottom}" stroke="#333"/>',
           f'<text x="{left}" y="{top - 8}" font-size="12">-log10 p, {_html.escape(title)}</text>']
    limit = -math.log10(threshold)
    ty = height - bottom - (limit / ymax) * (height - bottom - top)
    out.append(f'<line x1="{left}" y1="{ty:.1f}" x2="{width - 10}" y2="{ty:.1f}" stroke="#b00" stroke-dasharray="4 3"/>')
    for _, chrom, position, y in data['points']:
        x = left + ((offsets.get(chrom, 0) + position) / span) * (width - left - 10)
        yy = height - bottom - (y / ymax) * (height - bottom - top)
        out.append(f'<circle cx="{x:.1f}" cy="{yy:.1f}" r="1.6" fill="#246"/>')
    out.append('</svg>')
    return ''.join(out)


def qq_svg(data, title):
    width, height, left, bottom, top = 360, 360, 48, 40, 24
    pts = data['qq']
    xmax = max([x for x, _ in pts] or [1]) * 1.05 or 1
    ymax = max([y for _, y in pts] or [1]) * 1.05 or 1
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
           f'<title>{_html.escape(title)}</title>',
           f'<line x1="{left}" y1="{height - bottom}" x2="{width - 10}" y2="{height - bottom}" stroke="#333"/>',
           f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height - bottom}" stroke="#333"/>',
           f'<line x1="{left}" y1="{height - bottom}" x2="{width - 10}" y2="{top}" stroke="#999" stroke-dasharray="4 3"/>',
           f'<text x="{left}" y="{top - 8}" font-size="12">QQ, {_html.escape(title)}</text>']
    for x, y in pts:
        cx = left + (x / xmax) * (width - left - 10)
        cy = height - bottom - (y / ymax) * (height - bottom - top)
        out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="1.8" fill="#246"/>')
    out.append('</svg>')
    return ''.join(out)


def _matplotlib_figures(data, threshold, trait, folder):
    """PNG copies of the same points, when the optional matplotlib package is installed; otherwise None."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    offsets, _ = _axis_offsets(data['chrom_max'])
    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=110)
    ax.scatter([offsets.get(c, 0) + p for _, c, p, _ in data['points']], [y for *_, y in data['points']], s=4, color='#246')
    ax.axhline(-math.log10(threshold), color='#b00', ls='--', lw=1)
    ax.set_xlabel('position (cumulative by chromosome)')
    ax.set_ylabel('-log10 p')
    ax.set_title(trait)
    fig.tight_layout()
    fig.savefig(folder / f'manhattan_{trait}.png')
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(3.6, 3.6), dpi=110)
    ax.scatter([x for x, _ in data['qq']], [y for _, y in data['qq']], s=4, color='#246')
    top = max([x for x, _ in data['qq']] + [y for _, y in data['qq']] + [1])
    ax.plot([0, top], [0, top], color='#999', ls='--', lw=1)
    ax.set_xlabel('expected -log10 p')
    ax.set_ylabel('observed -log10 p')
    ax.set_title(trait)
    fig.tight_layout()
    fig.savefig(folder / f'qq_{trait}.png')
    plt.close(fig)
    return True


def _safe(name):
    return ''.join(ch if ch.isalnum() or ch in '-_.' else '_' for ch in name)


def _trait_rows(summary, status):
    """Per-trait counts from the run's own summary, in the order the traits were analysed."""
    by_trait = {t['trait']: t for t in status['result']['traits']} if status else {}
    rows = []
    for t in summary['traits']:
        s = by_trait.get(t['trait'], {})
        rows.append({'trait': t['trait'], 'tested': t.get('tested_n'), 'lambda_gc': t.get('lambda_gc'),
                     'min_p': t.get('min_p'), 'bonferroni_threshold': s.get('bonferroni_threshold'),
                     'bonferroni_hits': t.get('bonferroni_hits'), 'bh_hits': t.get('fdr_hits_0_05'),
                     'bonferroni_all_hits': s.get('bonferroni_all_traits_hits'),
                     'bh_all_hits': s.get('fdr_all_traits_hits_0_05')})
    return rows


def _model_words(model):
    if model == 'MLM':
        return ('a mixed linear model with a VanRaden kinship matrix estimated from the genotypes; the variance ratio was '
                'estimated by REML under the null and fixed for every marker [yu2006]. Leave-one-chromosome-out kinship was '
                'not applied, so markers on the tested chromosome also contribute to the kinship')
    return 'a fixed-effect linear model (GLM) with no kinship term'


def _structure_clause(plan, inputs):
    """What was adjusted for, as one phrase: the principal components and any covariates the user supplied."""
    structure = plan['params'].get('structure_pcs', {})
    count = structure.get('value', 0)
    if structure.get('set_by_user'):
        pcs = f'{count} genotype principal component(s), the number the user set'
    elif count:
        pcs = (f'{count} genotype principal component(s), the number of eigenvalues that the Tracy-Widom test found '
               f'significant (p < 0.01) [patterson2006]')
    else:
        pcs = None
    parts = [part for part in [pcs, f"the covariates in {inputs['covariates_name']}" if inputs.get('covariates_name') else None] if part]
    if not parts:
        return 'no covariate for population structure, because the Tracy-Widom test found no significant axis [patterson2006]'
    return ' and '.join(parts)


def methods_markdown(plan, summary, analysis, inputs, versions):
    """The methods paragraph: one sentence per recorded fact, then the settings and the references from the plan."""
    p = plan['params']
    rows = _trait_rows(summary, None)
    lam = [r['lambda_gc'] for r in rows if r['lambda_gc'] is not None]
    matched = plan.get('matched_n', summary.get('sample_n'))
    sentences = [
        f"Genotypes ({inputs['genotype_format']}; {summary['variant_n']} markers; {summary['sample_n']} samples matched by "
        f"sample ID) were read with {plan['encoding'].get('encoding')} coding.",
        f"Markers were tested when their minor allele frequency was at least {p['maf_min']['value']} and their missing rate at "
        f"most {p['missing_max']['value']}; samples missing more than {p['sample_missing_max']['value']} of genotype calls were removed "
        f"and markers with a minor allele count below {p['mac_min']['value']} were not tested.",
        f"Each of the {len(rows)} traits was tested for each marker with {_model_words(plan['model'])}; the covariates were {_structure_clause(plan, inputs)}.",
        ('P values were adjusted with the Benjamini-Hochberg procedure within each trait [bh1995]'
         + (', and once more over all traits and markers together (q_value_all_traits)' if p.get('fdr_all_traits', {}).get('value') else '')
         + '.'),
        ('Genomic inflation was summarised as lambda GC, the median chi-square divided by 0.4549 [devlin1999]; the values were '
         + ', '.join(f"{r['trait']} {r['lambda_gc']:.3f}" for r in rows if r['lambda_gc'] is not None) + '.') if lam else None,
        f"The analysis used GenoEffects {versions['genoeffects']} (shared core {versions['core']}) with Python {versions['python']}, "
        f"NumPy {versions['numpy']} and SciPy {versions['scipy']}.",
    ]
    if plan.get('model_recommendation'):
        sentences.append(plan['model_recommendation']['reason'].rstrip('.') + '.')
    diagnostic = summary.get('inflation_diagnostic')
    if diagnostic:
        sentences.append(diagnostic['reason'])
    sentences = [s for s in sentences if s]
    lines = ['# Methods', '', ' '.join(sentences), '', '## Settings', '', '| Setting | Value | Reason |', '| --- | --- | --- |']
    for key, item in p.items():
        value = len(item['value']) if key == 'traits' else item['value']
        lines.append(f"| {key} | {value} | {item['reason']} |")
    lines += ['', '## References', '']
    keys = sorted({item['source'] for item in p.values() if item.get('source')} | set(plan.get('sources', {})))
    for key in keys:
        text = plan.get('sources', {}).get(key) or SOURCE_TEXT.get(key, key)
        lines.append(f'- [{key}] {text}')
    lines.append('')
    return '\n'.join(lines)


SOURCE_TEXT = {'yu2006': 'Yu J et al. (2006) A unified mixed-model method for association mapping that accounts for multiple levels of '
                         'relatedness. Nat Genet 38:203-208. doi:10.1038/ng1702',
               'kang2010': 'Kang HM et al. (2010) Variance component model to account for sample structure in genome-wide association '
                           'studies. Nat Genet 42:348-354. doi:10.1038/ng.548'}


def summary_text(out_name, plan, summary, inputs, rows, mlm_note):
    lines = ['GenoEffects two-table association run: summary', '=' * 46, '', 'What was run']
    p = plan['params']
    lines.append(f"  Genotypes: {inputs['genotype_name']} ({inputs['genotype_format']}), coded as "
                 f"{plan['encoding'].get('encoding')}, {summary['variant_n']} markers.")
    lines.append(f"  Phenotypes: {inputs['phenotype_name']}, {len(rows)} trait(s): " + ', '.join(r['trait'] for r in rows) + '.')
    lines.append(f"  Samples: {summary['sample_n']} matched by sample ID; samples removed for missing calls are listed in "
                 f"results/excluded_samples.tsv.")
    lines.append(f"  Model: {plan['model']}" + (' (mixed linear model; see methods.md)' if plan['model'] == 'MLM' else ' (fixed-effect linear model)')
                 + '.')
    lines.append('  Covariates: ' + _structure_clause(plan, inputs) + '.')
    lines.append(f"  Marker filters: minor allele frequency at least {p['maf_min']['value']}; missing rate at most "
                 f"{p['missing_max']['value']}; minor allele count at least {p['mac_min']['value']}.")
    lines += ['', 'What the results show', f"  Tests: one per marker and trait; {sum(r['tested'] or 0 for r in rows)} tests in total."]
    lines.append('  Trait                  tested  Bonferroni threshold  passing Bonferroni  passing BH q<0.05  lambda GC')
    for r in rows:
        thr = '' if r['bonferroni_threshold'] is None else f"{r['bonferroni_threshold']:.3g}"
        lam = '' if r['lambda_gc'] is None else f"{r['lambda_gc']:.3f}"
        lines.append(f"  {r['trait']:<22} {r['tested'] or 0:>6}  {thr:>20}  {r['bonferroni_hits'] or 0:>18}  "
                     f"{r['bh_hits'] or 0:>17}  {lam:>9}")
    if any(r['bonferroni_all_hits'] is not None for r in rows):
        lines.append(f"  Over all traits and markers together: {rows[0]['bonferroni_all_hits'] or 0} passing Bonferroni; "
                     f"{rows[0]['bh_all_hits'] or 0} with q_value_all_traits < 0.05.")
    lines.append('  A passing count is a count of markers, not a claim of association; read lambda GC before the counts.')
    if mlm_note:
        lines.append('  ' + mlm_note)
    lines += ['', 'What to open next',
              '  report.html               figures, settings and methods on one page; opens in any browser',
              '  results/association.tsv   one row per marker and trait: effect, standard error, p and q values',
              '  methods.md                the methods paragraph, the settings and the references',
              '  reproduce.sh              the command that produced this folder']
    return '\n'.join(lines) + '\n'


def reproduce_script(argv_saved):
    """The exact command as text; the output folder becomes the first argument of the script."""
    parts = ['genoeffects', 'gwas']
    skip_next = False
    for token in argv_saved[:]:
        if skip_next:
            skip_next = False
            continue
        if token in ('-o', '--output'):
            skip_next = True
            continue
        if token.startswith('--output='):
            continue
        parts.append(token)
    text = ' '.join(_shlex.quote(part) for part in parts)
    return ('#!/bin/sh\n'
            '# Reproduces this two-table run with the same inputs and settings.\n'
            '# Usage: sh reproduce.sh NEW_FOLDER      (NEW_FOLDER must not exist; default gwas_repeat)\n'
            'set -eu\n'
            'out=${1:-gwas_repeat}\n'
            + text + ' -o "$out"\n')


def write_run_documents(out, plan, summary, analysis, inputs, saved_argv, versions, status):
    """summary.txt, methods.md, reproduce.sh, the figures and report.html, beside results/."""
    rows = _trait_rows(summary, status)
    mlm_note = None
    if plan['model'] == 'MLM':
        mlm_note = 'Mixed model: leave-one-chromosome-out kinship was not applied (see methods.md).'
    (out / 'summary.txt').write_text(summary_text(out.name, plan, summary, inputs, rows, mlm_note), encoding='utf8', newline='\n')
    (out / 'methods.md').write_text(methods_markdown(plan, summary, analysis, inputs, versions), encoding='utf8', newline='\n')
    reproduce = out / 'reproduce.sh'
    reproduce.write_text(reproduce_script(saved_argv), encoding='utf8', newline='\n')
    figures = out / 'figures'
    figures.mkdir(exist_ok=True)
    sections, png_written = [], None
    association = out / 'results' / 'association.tsv'
    for r in rows:
        threshold = r['bonferroni_threshold'] or 0.05 / max(1, r['tested'] or 1)
        data = trait_figure_data(association, r['trait'], r['tested'] or 0, threshold)
        name = _safe(r['trait'])
        manhattan = manhattan_svg(data, threshold, r['trait'])
        qq = qq_svg(data, r['trait'])
        (figures / f'manhattan_{name}.svg').write_text(manhattan, encoding='utf8', newline='\n')
        (figures / f'qq_{name}.svg').write_text(qq, encoding='utf8', newline='\n')
        png_written = _matplotlib_figures(data, threshold, name, figures) or png_written
        sections.append((r, manhattan, qq, data))
    rule = (f'Figures: every marker is plotted when a trait has at most {FIGURE_POINT_LIMIT} tested markers. Above that, '
            f'markers below the Bonferroni line are plotted, the smallest p per {BIN_BP // 1000} kb per chromosome stands for the '
            f'rest, and QQ values are read from a histogram of -log10 p in steps of {HIST_STEP}, at {QQ_RANKS} ranks.')
    png_note = ('PNG copies were written beside the SVG files.' if png_written
                else 'PNG copies were not written: they need the optional matplotlib package; the SVG files are complete.')
    report = _report_html(out, summary, rows, sections, rule, png_note, mlm_note, plan, versions, inputs)
    (out / 'report.html').write_text(report, encoding='utf8', newline='\n')
    (out / 'figures' / 'README.txt').write_text(rule + '\n' + png_note + '\n', encoding='utf8', newline='\n')


def _inline(svg):
    return svg.replace(' xmlns="http://www.w3.org/2000/svg"', '')


def _report_html(out, summary, rows, sections, rule, png_note, mlm_note, plan, versions, inputs):
    esc = _html.escape
    head = ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>GenoEffects GWAS run</title><style>body{font-family:system-ui,sans-serif;margin:16px;color:#111;max-width:980px}'
            'table{border-collapse:collapse;margin:8px 0}td,th{border:1px solid #ccc;padding:4px 8px;text-align:right}'
            'td:first-child,th:first-child{text-align:left}pre{background:#f6f6f6;padding:10px;overflow:auto}'
            'svg{max-width:100%;height:auto}</style></head><body>')
    body = [f'<h1>GWAS run: {esc(inputs["genotype_name"])} and {esc(inputs["phenotype_name"])}</h1>',
            '<h2>Summary</h2>', '<table><tr><th>Trait</th><th>Tested</th><th>Bonferroni threshold</th>'
            '<th>Passing Bonferroni</th><th>Passing BH q&lt;0.05</th><th>lambda GC</th></tr>']
    for r in rows:
        thr = '' if r['bonferroni_threshold'] is None else f"{r['bonferroni_threshold']:.3g}"
        lam = '' if r['lambda_gc'] is None else f"{r['lambda_gc']:.3f}"
        body.append(f"<tr><td>{esc(r['trait'])}</td><td>{r['tested'] or 0}</td><td>{thr}</td>"
                    f"<td>{r['bonferroni_hits'] or 0}</td><td>{r['bh_hits'] or 0}</td><td>{lam}</td></tr>")
    body.append('</table>')
    body.append(f'<p>{esc(rule)}</p>')
    if mlm_note:
        body.append(f'<p>{esc(mlm_note)}</p>')
    body.append('<h2>Figures</h2>')
    for r, manhattan, qq, _ in sections:
        body.append(f'<h3>{esc(r["trait"])}</h3><div>{_inline(manhattan)}</div><div>{_inline(qq)}</div>')
    body.append(f'<p>{esc(png_note)}</p>')
    body.append('<h2>Settings</h2><table><tr><th>Setting</th><th>Value</th><th>Reason</th></tr>')
    for key, item in plan['params'].items():
        value = len(item['value']) if key == 'traits' else item['value']
        body.append(f'<tr><td>{esc(key)}</td><td>{esc(str(value))}</td><td style="text-align:left">{esc(item["reason"])}</td></tr>')
    body.append('</table>')
    body.append('<h2>Summary file</h2>')
    body.append('<pre>' + esc((out / 'summary.txt').read_text(encoding='utf8')) + '</pre>')
    body.append('<h2>Software</h2><p>' + esc(f"GenoEffects {versions['genoeffects']}; shared core {versions['core']}; Python "
                                              f"{versions['python']}; NumPy {versions['numpy']}; SciPy {versions['scipy']}.") + '</p>')
    body.append('</body></html>\n')
    return head + ''.join(body)


def _saved_argv(argv):
    return _runscope().portable_argv(argv, ('-g', '--genotypes', '-p', '--phenotypes', '-c', '--covariates'),
                                     repeated=('-g', '--genotypes'))


def _versions(core_version):
    import platform
    import numpy
    import scipy
    return {'genoeffects': _installed('genoeffects'), 'core': core_version, 'python': platform.python_version(),
            'numpy': numpy.__version__, 'scipy': scipy.__version__}



def _compute_resources(args, plan, genotype, samples):
    """The worker count and memory budget for the scan, from the shared resources rule (or from --threads N)."""
    from oryvia_core import resources
    threads = str(args.threads).strip().lower()
    if threads == 'auto':
        markers = planning._estimate_markers(genotype) or genotype.get('variant_n') or 0
        traits = len(plan['params']['traits']['value'])
        compute = resources.plan('auto', job={'units': int(markers) * int(samples) * int(traits), 'model': plan['model']})
    elif threads in ('quiet', 'full'):
        compute = resources.plan(threads)
    else:
        compute = resources.plan('quiet')
        requested = int(threads)
        workers = min(requested, compute['max_workers'])
        basis = f'{requested} workers requested with --threads'
        if workers < requested:
            basis += f'; limited to {workers} by available CPUs'
        compute.update(workers=workers, mode='manual', basis=basis, requested_workers=requested)
    if sys.platform.startswith('linux') and compute['workers'] > 1:
        import errno
        import multiprocessing
        try:
            # A fork-context lock probes a POSIX semaphore without creating child processes.
            lock = multiprocessing.get_context('fork').Lock()
            del lock
        except OSError as exc:
            if exc.errno not in (errno.ENOENT, errno.EACCES, errno.EROFS, errno.ENOSPC, errno.ENOSYS):
                raise
            compute['planned_workers'] = compute['workers']
            compute['workers'] = 1
            compute['basis'] += (f'. Running in one process: Linux POSIX semaphores are unavailable '
                                 f'({errno.errorcode[exc.errno]}). Check /dev/shm for parallel execution.')
    return compute


GWAS_RESULTS = ('results/analysis.json', 'results/association.tsv', 'summary.json', 'methods.md', 'reproduce.sh', 'report.html')


def _print_json_summary(out, summary, analysis, exit_code):
    payload = {'status': 'partial' if exit_code else 'complete', 'output': str(out), 'samples': summary['sample_n'],
               'markers': summary['variant_n'], 'model': analysis.get('model'), 'traits': [
                   {'trait': t['trait'], 'tested': t['tested_n'], 'lambda_gc': t['lambda_gc'], 'min_p': t['min_p'],
                    'bonferroni_hits': t['bonferroni_hits'], 'bh_0_05_hits': t['fdr_hits_0_05']} for t in summary['traits']]}
    print(json.dumps(payload, ensure_ascii=False, allow_nan=False))


def _resume(args):
    """--resume: a complete run in the folder is left as it is; an unfinished run of this command is run again."""
    request_path = args.output / 'request.json'
    try:
        saved = read_json(request_path)
    except (OSError, ValueError):
        print(f'genoeffects gwas: {args.output} is not a run folder; choose a new output directory.', file=sys.stderr)
        return 64
    if not isinstance(saved, dict) or saved.get('source') != 'genoeffects' or saved.get('argv') != args.saved_argv:
        print(f'genoeffects gwas: {args.output} holds a different command; choose a new output directory.', file=sys.stderr)
        return 64
    expected = [*args.genotypes, args.phenotypes] + ([args.covariates] if args.covariates else [])
    error = _input_change(saved.get('inputs'), expected)
    if error:
        print(f'genoeffects gwas: {error}; choose a new output directory.', file=sys.stderr)
        return 64
    if not saved.get('inference_sha256') or saved['inference_sha256'] != _runscope().inference_identity():
        print('genoeffects gwas: the saved run has a different or unrecorded scientific runtime; choose a new output directory.', file=sys.stderr)
        return 64
    status = _status_of(args.output)
    code = _runscope().completed_code(args.output, GWAS_RESULTS) if status.get('status') == 'complete' else None
    if code is not None:
        if not args.quiet:
            print(f"{'partial' if code else 'complete'}  {args.output} already holds this run; nothing was run", file=sys.stderr)
        if args.json:
            _print_json_summary(args.output, read_json(args.output/'summary.json'), read_json(args.output/'results/analysis.json'), code)
        return code
    previous = _runscope().previous_attempt(args.output, expected)
    print(f'unfinished  retained the previous attempt at {previous}; running again.', file=sys.stderr)
    return None


def _input_change(records, expected_paths):
    """Check all declared files, including separate PLINK companions and covariates."""
    if not isinstance(records, list) or not records or any(
        not isinstance(row, dict) or not isinstance(row.get('path'), str) or not isinstance(row.get('sha256'), str)
        or len(row['sha256']) != 64 for row in records
    ):
        return 'saved input checksums are incomplete'
    if sorted(str(Path(p).resolve()) for p in expected_paths) != sorted(row['path'] for row in records):
        return 'saved input paths differ from this command'
    for row in records:
        path = Path(row['path'])
        if not path.is_file() or intake.sha256(path) != row['sha256']:
            return f'input changed since the saved run: {path}'
    return None


def replay(args):
    """Run again the command saved in a finished run folder; the inputs must still match their checksums."""
    request_path = args.from_request / 'request.json' if args.from_request.is_dir() else args.from_request
    try:
        request = read_json(request_path)
    except (OSError, ValueError) as error:
        print(f'genoeffects gwas: cannot read {request_path}: {error}', file=sys.stderr)
        return 1
    saved = request.get('argv') if isinstance(request, dict) else None
    inputs = request.get('inputs') if isinstance(request, dict) else None
    if not isinstance(saved, list) or not saved or not all(isinstance(t, str) for t in saved) or not inputs:
        print(f'genoeffects gwas: {request_path} has no saved command; the run predates replay support.', file=sys.stderr)
        return 1
    if args.output is None:
        print('genoeffects gwas: --from-request needs -o NEW_FOLDER for the replayed run.', file=sys.stderr)
        return 64
    replay_argv = []
    for i, token in enumerate(saved):
        if i and saved[i-1] in ('-o', '--output') and token == OUTPUT_TOKEN:
            replay_argv.append(str(args.output))
        elif token == '--output=' + OUTPUT_TOKEN:
            replay_argv.extend(['--output', str(args.output)])
        else:
            replay_argv.append(token)
    try:
        replay_args = parser().parse_args(replay_argv)
    except SystemExit:
        return 64
    if replay_args.from_request or not replay_args.genotypes or not replay_args.phenotypes or replay_args.output != args.output:
        print('genoeffects gwas: saved command is incomplete; cannot replay.', file=sys.stderr)
        return 1
    error = _input_change(inputs, [*replay_args.genotypes, replay_args.phenotypes] + ([replay_args.covariates] if replay_args.covariates else []))
    if error:
        print(f'genoeffects gwas: {error}; cannot replay.', file=sys.stderr)
        return 1
    status = main(replay_argv)
    if status not in (0, 2):
        return status
    original = request_path.parent / 'results' / 'association.tsv'
    replayed = args.output / 'results' / 'association.tsv'
    same = original.is_file() and replayed.is_file() and intake.sha256(original) == intake.sha256(replayed)
    print('replay    results/association.tsv is byte-identical to the original run' if same
          else 'replay    results/association.tsv DIFFERS from the original run', file=sys.stderr)
    return status if same else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        args = parser().parse_args(argv)
    except SystemExit as exit_:
        return 64 if exit_.code not in (0, None) else 0
    # The saved command names the input files by absolute path, so a replay works from any folder.
    # Options that change only how a run is reported or scheduled are not part of the saved command.
    args.saved_argv = []
    skip_value = False
    for token in _saved_argv(argv):
        if skip_value:
            skip_value = False
            continue
        if token == '--threads':
            skip_value = True
            continue
        if token in ('--resume', '--quiet', '--verbose', '--json') or token.startswith('--threads='):
            continue
        args.saved_argv.append(token)
    if args.from_request is not None:
        return replay(args)
    missing = [flag for flag, value in (('-g', args.genotypes), ('-p', args.phenotypes), ('-o', args.output)) if not value]
    if missing:
        print(f"genoeffects gwas: required: {', '.join(missing)} (or --from-request REQUEST.JSON with -o)", file=sys.stderr)
        return 64
    try:
        args.threads = str(args.threads).strip().lower()
        valid_threads = args.threads in ('auto', 'quiet', 'full') or (args.threads.isascii() and args.threads.isdecimal() and int(args.threads) >= 1)
    except ValueError:
        valid_threads = False
    if not valid_threads:
        print(f'genoeffects gwas: --threads must be auto, quiet, full or a whole number of at least 1, not {args.threads!r}', file=sys.stderr)
        return 64
    if args.model.lower() not in ('glm', 'mlm'):
        print(f'genoeffects gwas: --model must be glm (default) or mlm, not {args.model!r}', file=sys.stderr)
        return 64
    if args.plan_only:
        return _run_command(args)
    if not (args.resume and args.output.exists()):
        problem = output_problem(args.output)
        if problem:
            print(f'genoeffects gwas: {problem[1]}', file=sys.stderr)
            return problem[0]
    try:
        with _runscope().output_lock(args.output):
            return _run_command(args)
    except (OSError, ValueError, RuntimeError) as error:
        print(f'genoeffects gwas: {error}', file=sys.stderr)
        return 1


def _run_command(args):
    if not args.plan_only and args.resume and args.output.exists():
        resumed = _resume(args)
        if resumed is not None:
            return resumed
    problem = output_problem(args.output)
    if problem:
        print(f'genoeffects gwas: {problem[1]}', file=sys.stderr)
        return problem[0]
    # Merged inputs are written beside the output folder when it exists, otherwise to the system temp folder.
    base = args.output.resolve().parent
    try:
        # The merged genotype file is temporary: the run's temporary folder, removed when the command ends.
        with tempfile.TemporaryDirectory(prefix='genoeffects-merge-') as scratch:
            return _run(args, Path(scratch))
    except InputError as error:
        print(f'genoeffects gwas: {error}', file=sys.stderr)
        return 1
    except intake.IntakeError as error:
        hint = CLI_HINTS.get(error.code, error.hint)
        print(f'genoeffects gwas: {error} {hint}'.strip(), file=sys.stderr)
        return 1
    except OSError as error:
        where = f': {error.filename}' if error.filename else ''
        print(f'genoeffects gwas: {error.strerror or error}{where}', file=sys.stderr)
        return 1


def _native_entry():
    sys.exit(main())
