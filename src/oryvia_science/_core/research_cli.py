"""Noninteractive local/HPC entry point. No web server or scheduler is required."""
from pathlib import Path
from cli_exit_codes import UsageArgumentParser
import copy
import json
import shutil
import sys
import traceback
import zipfile

# A single BLAS/OpenMP thread for the effects command, set before numpy loads. OpenBLAS commits a work buffer
# per thread, which is about 0.7 GB for numpy and again for scipy on 24 cores; the effect fit is single-threaded.
import os as _os
if len(sys.argv) > 1 and sys.argv[1] == '--effects-command':
    for _key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        _os.environ[_key] = '1'
HERE = Path(__file__).resolve().parent
if sys.platform == 'win32' and sys.version_info[:2] == (3, 12) and (HERE / 'vendor').is_dir():
    sys.path.insert(0, str(HERE / 'vendor'))


def population_gwas_example():
    """The existing public synthetic VCF, run through the disk-backed GLM."""
    from research_extensions import example
    demo = example('batch_gwas')
    return {'module': 'population_gwas', 'synthetic': True, 'files': demo['source']['files'],
            'config': {'name': 'Synthetic population GWAS', 'traits': ['height']}}


def run_population_gwas(dest, payload, base):
    """Snapshot portable files, then call the same implementation as the UI."""
    import workstation_extensions as W
    from population_workflow import run_population
    files, config = payload.get('files'), payload.get('config', {})
    if not isinstance(files, list) or not files or len(files) > 4:
        raise ValueError('population_gwas requires genotype/phenotype files and optional covariates/variant_map.')
    if not isinstance(config, dict):
        raise ValueError('population_gwas config must be an object.')
    # Population structure must be stated, never assumed: covariates given, or "structure": "none" for none.
    given_roles = {item.get('role') for item in files if isinstance(item, dict)}
    structure = config.get('structure')
    if structure not in (None, 'none'):
        raise ValueError('population_gwas config.structure may only be "none"; structure comes from a covariates input.')
    if 'covariates' in given_roles and structure == 'none':
        raise ValueError('population_gwas: covariates are given, so config.structure must not be "none".')
    if 'covariates' not in given_roles and structure != 'none':
        raise ValueError('population_gwas needs an explicit choice for population structure: add a covariates input (for example '
                         'principal components from gwas pca), or set config.structure to "none" to test markers without it.')
    config = {key: value for key, value in config.items() if key != 'structure'}
    inputs = dest / 'inputs'; inputs.mkdir()
    sources, manifest, roles = [], [], set()
    for item in files:
        if not isinstance(item, dict) or item.get('role') not in ('genotype', 'phenotype', 'covariates', 'variant_map'):
            raise ValueError('Each population_gwas file requires an explicit standard input role.')
        role = item['role']
        if role in roles:
            raise ValueError('Duplicate population_gwas input role: ' + role)
        roles.add(role)
        if 'upload_id' in item or ('path' in item) == ('text' in item):
            raise ValueError('population_gwas files use exactly one local path or embedded text, not web upload IDs.')
        origin = None
        if 'path' in item:
            if not isinstance(item['path'], str) or not item['path'].strip():
                raise ValueError('Input path must be a nonempty string.')
            origin = Path(item['path']).expanduser()
            origin = (origin if origin.is_absolute() else base / origin).resolve()
            if not origin.is_file():
                raise FileNotFoundError(origin)
        elif not isinstance(item['text'], str):
            raise ValueError('Embedded population_gwas input text must be a string.')
        name = W.safe_name(item.get('name') or item.get('filename') or (origin.name if origin else role + '.tsv'))
        target = inputs / (role + '_' + name)
        if origin is not None:
            shutil.copyfile(origin, target)
        else:
            target.write_text(item['text'], encoding='utf8')
        sources.append({'role': role, 'path': target, 'name': name})
        manifest.append({'role': role, 'name': name, 'source_path': str(origin) if origin else None,
                         'file': target.relative_to(dest).as_posix(), 'bytes': target.stat().st_size,
                         'sha256': W.digest(target)})
    W.json_save(dest / 'input_manifest.json', manifest)
    W.json_save(dest / 'request.json', payload)
    from gwas_auto import population_defaults, table_rows
    phenotype = next((item for item in sources if item['role'] == 'phenotype'), None)
    if phenotype is not None:
        # Unset filters take the two-table plan's defaults, never "no filter".
        for key, value in population_defaults(table_rows(phenotype['path'])).items():
            config.setdefault(key, value)
    return run_population(sources, config, dest)


def population_gwas_bundle(dest, result):
    """Bundle the reported outputs, not another copy of the large working matrix."""
    names = {a['relative_path'] for a in result['artifacts']}
    names.update(('config.json', 'result.json', 'original_request.json', 'request.json',
                  'input_manifest.json', 'study_context.json', 'status.json', 'completion_receipt.json', 'output_index.json'))
    with zipfile.ZipFile(dest / 'bundle.zip', 'w', zipfile.ZIP_DEFLATED, compresslevel=5) as archive:
        for name in sorted(names):
            archive.write(dest / name, name)


def write_output_index(dest, result, *, bundle_requested):
    """Index declared outputs only; never sweep unrelated user-added files."""
    import workstation_extensions as W
    known = {
        'result.json': 'result', 'association_results.tsv': 'result', 'pattern_results.tsv': 'result',
        'status.json': 'execution', 'completion_receipt.json': 'execution', 'core_fit_status.json': 'diagnostic',
        'original_request.json': 'provenance', 'request.json': 'provenance', 'config.json': 'provenance',
        'study_context.json': 'provenance', 'input_manifest.json': 'provenance', 'stage_input_manifest.json': 'provenance',
        'source_hashes.json': 'provenance', 'source_provenance.json': 'provenance',
        'methods.json': 'method_definition', 'inference_contract.json': 'method_definition',
        'evidence_dimensions.json': 'diagnostic', 'input_report.json': 'diagnostic', 'quality.json': 'diagnostic',
        'posterior_components.json': 'key_intermediate', 'dataset.json.gz': 'key_intermediate',
        'input.json': 'input_snapshot', 'effect_pipeline/receipt.json': 'execution', 'analysis_plan/receipt.json': 'execution',
    }
    for name in ('summary.txt', 'methods.md', 'reproduce.sh'):
        known[name] = 'run_documentation'
    for name in result.get('files', []):
        if isinstance(name, str): known.setdefault(name, 'declared_method_output')
    for row in result.get('artifacts', []):
        if isinstance(row, dict) and isinstance(row.get('relative_path'), str):
            known.setdefault(row['relative_path'], 'declared_method_output')
    for name in result.get('moduleOutputs', {}):
        known['modules/' + W.safe_name(name) + '.json'] = 'module_result'
    for branch in ('effect_pipeline', 'analysis_plan'):
        chain = result.get(branch)
        if isinstance(chain, dict):
            known[branch + '/plan.json'] = 'provenance'
            known[branch + '/stages.json'] = 'execution'
            for stage in chain.get('stages', []):
                if isinstance(stage, dict) and isinstance(stage.get('id'), str):
                    known[branch + '/' + stage['id'] + '.json'] = 'module_result'
    entries = []
    for name, role in sorted(known.items()):
        path = Path(name)
        if path.is_absolute() or '..' in path.parts:
            raise ValueError('Declared output leaves the result directory: ' + name)
        target = dest / path
        if not target.resolve().is_relative_to(dest.resolve()) or any(p.is_symlink() or getattr(p, 'is_junction', lambda: False)() for p in (target, *target.parents) if p == dest or dest in p.parents):
            raise ValueError('Declared output must be a regular local file: ' + name)
        if target.is_file(): entries.append({'path': path.as_posix(), 'role': role, 'bytes': target.stat().st_size})
    W.json_save(dest / 'output_index.json', {
        'schema': 'oryvia.output_index.v1', 'analysis_status': result.get('execution_status', 'complete'),
        'files': entries, 'outer_bundle_requested': bundle_requested,
        'scope': 'Navigation of declared results and key intermediates; not a checksum manifest or scientific completion test.',
        'read_first': ['status.json', 'result.json'],
        'retention': 'Inputs, diagnostics and key intermediates remain available. No existing files are deleted. Nested module-specific exports retain their own contracts.'})
    return [entry['path'] for entry in entries]


def _parse_trait_options(parser,items,allowed,flag):
    """Parse repeatable TRAIT=VALUE declarations; duplicates and blanks are refused."""
    out={}
    for item in items:
        trait,sep,value=item.partition("=")
        trait=trait.strip()
        if not sep or not trait:parser.error(flag+" expects TRAIT=VALUE")
        if trait in out:parser.error(flag+" declares trait "+trait+" more than once")
        if allowed is not None:
            if value not in allowed:parser.error(flag+" value must be one of: "+", ".join(allowed))
            out[trait]=value
        else:
            from numeric_json import finite_scalar
            try:number=finite_scalar(value,flag)
            except ValueError as exc:parser.error(str(exc))
            if number<0:parser.error(flag+" must be non-negative")
            out[trait]=number
    return out


def _effect_inputs(argv):
    """Translate named shell options to the shared scientific request."""
    from effect_pipeline import DEFAULT_MODULES, POSTERIOR_MODULES
    from numeric_json import loads, finite_scalar
    p=UsageArgumentParser(prog="genoeffects effects", allow_abbrev=False,
        description="Estimate genotype effects and run selected posterior steps using tables or an editable analysis request. Exit status: 0 complete; 2 partial only when a limit is exceeded or a numerical step fails. Pattern-trait pairs that are not estimable are listed as non_estimable and never make a step partial.")
    p.add_argument("--list-steps",action="store_true",help="Print step IDs and defaults without running an analysis.")
    p.add_argument("-r", "--request",type=Path,help="Effect or haplotype request; relative paths keep their original base.")
    p.add_argument("-g", "--genotypes",type=Path,help="Sample-by-marker table, first column sample ID.")
    p.add_argument("-p", "--phenotypes",type=Path,help="Quantitative sample-by-trait table, matched by ID.")
    p.add_argument("-c","--covariates",type=Path,help="Optional labelled covariate table in direct-table mode. Default: none. Same option as genoeffects gwas -c.")
    p.add_argument("--annotation",type=Path,help="Optional per-feature table keyed by hap_id, including orthogroup labels from assembly carrier exports.")
    p.add_argument("--kinship",type=Path,help="Optional labelled sample-by-sample kinship matrix in direct-table mode.")
    p.add_argument("--encoding",choices=["carrier","dosage","categorical","binary"],help="Genotype coding. Default for direct tables: carrier (0/1 presence). "
                   "dosage: allele copies 0, 1, 2. categorical: labels such as A/C/G/T. Same names as genoeffects gwas --encoding; binary is accepted as the old name of carrier.")
    p.add_argument("--backend",choices=["single_trait_eb","mashr"],help="Direct-table default: single_trait_eb; specify multitrait assumptions in a mashr request.")
    p.add_argument("--steps",metavar="ID[,ID...]",help="Select posterior steps; names from --list-steps. Default: posterior_value,list_risk,posterior_check,posterior_resolution.")
    p.add_argument("--min-carriers",type=int,help="Minimum support count, a positive integer (default 3 for direct tables).")
    p.add_argument("--credible-mass",metavar="P",help="Mass for fitted-model posterior credible intervals (0.5 < P < 1). Use --reference-confidence-level for fixed-effect sampling intervals.")
    p.add_argument("--reference-confidence-level",metavar="P",help="Confidence level for original-scale pointwise and requested simultaneous Student intervals (0 < P < 1, default 0.95). Enter the desired family level directly.")
    p.add_argument("--reference-interval-scope", choices=["pointwise","within_trait","whole_analysis"],
                   help="Default: pointwise per contrast. within_trait adds simultaneous intervals for all planned patterns per trait. whole_analysis covers the planned patterns across all traits. The family uses a Bonferroni adjustment.")
    p.add_argument("--fixed-effect-interval-mode", choices=["off","hull","centered"],
                   help="Also enclose the shrinkage estimate and its sampling interval on the original effect scale.")
    p.add_argument("--check-seeds",metavar="N[,N...]",help="Distinct whole-number seeds for posterior_check, for example 1,17,73. Default: 1,17,73.")
    p.add_argument("--direction",metavar="TRAIT=higher|lower",action="append",default=[],
                   help="Favourable direction of one trait, repeatable. Without it the engine orients every trait as lower and prints a warning.")
    p.add_argument("--delta",metavar="TRAIT=VALUE",action="append",default=[],
                   help="Practical-effect threshold (non-negative, trait units) for one trait, repeatable; default 0.")
    p.add_argument("--eb-se-adjustment",choices=["none","t_tail_match"],
                   help="Standard errors in the EB fit. none: each first-stage standard error is treated as known. t_tail_match: the normal likelihood is matched to the t tail of each first-stage statistic (as mashr mash_set_data with df); omitting the option applies this wherever the residual df is known and finite.")
    p.add_argument("--eb-mixture-prior",choices=["nullbiased","uniform"],
                   help="Mixture-weight objective: nullbiased (default; Stephens 2017 null-biased penalty, ashr nullweight 10) or uniform (unpenalized maximum likelihood).")
    m=p.add_mutually_exclusive_group()
    m.add_argument("--validate",action="store_true",help="Read-only preflight; no output directory or fit.")
    m.add_argument("-o","--output",type=Path,help="New directory for results, the effective request and diagnostic files.")
    p.add_argument("--bundle",action="store_true",help="Also create a ZIP; off by default.")
    p.add_argument("--quiet",action="store_true",help="Print no progress lines on standard error; the result and errors still print. Default: off.")
    p.add_argument("--verbose",action="store_true",help="Print the output folder and the saved command on standard error before the run. Default: off.")
    p.add_argument("--resume",action="store_true",help="If -o holds this same command: a finished run is left as it is (exit 0, or 2 when partial); an unfinished run is run again from the start, because the fit is not resumed part way. Default: off.")
    p.add_argument("--threads",type=int,default=1,metavar="N",
                   help="Worker processes for the adjusted traits and the posterior steps (default 1). Changes speed only: the outputs are identical for any N.")
    args=p.parse_args(argv)
    import haplotype_cli
    haplotype_cli.PROGRESS["quiet"]=args.quiet
    if args.threads<1:p.error("--threads must be a whole number of at least 1")
    if args.list_steps:
        if len(argv)!=1:p.error("--list-steps is used alone")
        print("step_id"+chr(9)+"default")
        for name in POSTERIOR_MODULES:print(name+chr(9)+("yes" if name in DEFAULT_MODULES else "no"))
        return 0
    if not args.validate and args.output is None:p.error("choose --validate or --output")
    if args.bundle and not args.output:p.error("--bundle requires --output")
    tables=(("haplotype",args.genotypes),("phenotype",args.phenotypes),("covariates",args.covariates),("kinship",args.kinship),("annotation",args.annotation))
    if args.request:
        if any(v is not None for _,v in tables):p.error("--request cannot be combined with input table flags")
        req=loads(args.request.read_text(encoding="utf-8-sig"));base=args.request.resolve().parent
        if not isinstance(req,dict) or req.get("module") not in ("effect_pipeline","haplotype"):p.error("expected an effect_pipeline or haplotype request")
        req["module"]="effect_pipeline"
    else:
        if args.genotypes is None or args.phenotypes is None:p.error("supply both --genotypes and --phenotypes, or use --request")
        base=Path.cwd()
        req={"module":"effect_pipeline","files":[{"role":role,"path":str(path.expanduser().resolve())} for role,path in tables if path is not None],
             "input_options":{"hap_encoding":"binary","phenotype_orientation":"samples_rows","haplotype_orientation":"samples_rows"},
             "config":{"bayes_backend":"single_trait_eb","modules":["association"]}}
    config=req.setdefault("config",{})
    if not isinstance(config,dict):p.error("config must be an object")
    chain=config.setdefault("effect_pipeline",{"profile":"integrated"})
    if not isinstance(chain,dict):p.error("config.effect_pipeline must be an object")
    if args.encoding=="binary":
        # Old name of carrier, accepted with one notice; the engine keeps its own name, binary, for 0/1 carriers.
        print("note: --encoding binary is now called carrier (the same 0/1 presence coding); binary is still accepted.",file=sys.stderr)
    if args.encoding is not None:
        opts=req.setdefault("input_options",{})
        if not isinstance(opts,dict):p.error("input_options must be an object")
        opts["hap_encoding"]={"carrier":"binary"}.get(args.encoding,args.encoding)
    if args.backend:config["bayes_backend"]=args.backend
    if args.eb_mixture_prior is not None:config["eb_mixture_prior"]=args.eb_mixture_prior
    if args.eb_se_adjustment is not None:config["eb_se_adjustment"]=args.eb_se_adjustment
    directions=_parse_trait_options(p,args.direction,("higher","lower"),"--direction")
    deltas=_parse_trait_options(p,args.delta,None,"--delta")
    if directions:
        if not isinstance(config.get("directions",{}),dict):p.error("config.directions must be an object")
        config["directions"]={**config.get("directions",{}),**directions}
    if deltas:
        if not isinstance(config.get("delta",{}),dict):p.error("config.delta must be an object for per-trait thresholds")
        config["delta"]={**config.get("delta",{}),**deltas}
    if not config.get("directions") and not config.get("direction"):
        print("WARNING: no favourable direction declared. Every trait is oriented as lower, so benefit means, lfsr and rankings may be reversed for traits where higher is better. Declare --direction TRAIT=higher|lower for each trait.",file=sys.stderr)
    if args.min_carriers is not None:
        if args.min_carriers<1:p.error("--min-carriers must be positive")
        config["min_carriers"]=args.min_carriers
    if args.credible_mass is not None:
        mass=finite_scalar(args.credible_mass,"--credible-mass")
        if not .5<mass<1:p.error("--credible-mass must be strictly between 0.5 and 1")
        config["credible_mass"]=mass
    if args.reference_interval_scope is not None:
        config["reference_interval_scope"]=args.reference_interval_scope
    if args.fixed_effect_interval_mode is not None:
        config["fixed_effect_interval_mode"]=args.fixed_effect_interval_mode
    if args.reference_confidence_level is not None:
        level=finite_scalar(args.reference_confidence_level,"--reference-confidence-level")
        if not 0<level<1:p.error("--reference-confidence-level must be strictly between 0 and 1")
        config["reference_confidence_level"]=level
    if args.steps is not None:
        steps=[x.strip() for x in args.steps.split(",")]
        if len(steps)!=len(set(steps)) or any(x not in POSTERIOR_MODULES for x in steps):p.error("unknown or repeated posterior step; use --list-steps")
        settings=chain.get("settings",{})
        if not isinstance(settings,dict):p.error("effect_pipeline.settings must be an object")
        chain.update(profile="custom",modules=steps,settings={k:v for k,v in settings.items() if k in steps})
        if "sign_state_agreement" not in steps:chain.pop("comparison_policy",None)
    if args.check_seeds is not None:
        effective=chain.get("modules",DEFAULT_MODULES if chain.get("profile","integrated")=="integrated" else [])
        if "posterior_check" not in effective:p.error("--check-seeds requires posterior_check")
        raw=[v.strip() for v in args.check_seeds.split(",")]
        if not 1<=len(raw)<=32 or any(not x.isascii() or not x.isdecimal() or len(x)>10 for x in raw):p.error("--check-seeds needs 1 to 32 distinct unsigned 32-bit integers")
        vals=list(map(int,raw))
        if len(set(vals))!=len(vals) or max(vals)>=2**32:p.error("--check-seeds needs distinct unsigned 32-bit integers")
        chain["check_seeds"]=vals
    args.no_bundle=not args.bundle;args.write_request=None
    return args,req,base


def _method_inputs(argv):
    """Dispatch a registered scientific method via its existing input contract."""
    from effect_pipeline import composition_catalog
    from method_library_service import method_example, MAX_REQUEST_BYTES
    from numeric_json import loads
    p=UsageArgumentParser(prog="genoeffects method",allow_abbrev=False,
        description="List or run an individual method using its portable scientific request.")
    p.add_argument("method_id",nargs="?",help="Registered method ID, for example robust_loss.")
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--list",action="store_true",help="Print executable IDs and names as TSV.")
    group.add_argument("--describe",action="store_true",help="Print the method input and parameter contract as JSON.")
    group.add_argument("--example",action="store_true",help="Print an editable synthetic example request as JSON.")
    group.add_argument("--validate",action="store_true",help="Check a supplied request without fitting the model.")
    group.add_argument("-o","--output",type=Path,help="Run the method into a new output directory.")
    p.add_argument("-r", "--request",help="UTF-8 JSON file, or - for stdin (20 MiB max). The method ID must match the request.")
    p.add_argument("--set",action="append",default=[],metavar="KEY=JSON",help="Override one registered method setting; repeat for additional keys.")
    p.add_argument("--bundle",action="store_true",help="Also write an outer ZIP with the result.")
    args=p.parse_args(argv)
    if args.list and args.method_id:p.error("--list takes no method ID")
    if not args.list and not args.method_id:p.error("supply a method ID or use --list")
    if not args.validate and not args.output and (args.request or args.set or args.bundle):
        p.error("--request and --set require --validate or --output; --bundle requires --output")
    if args.bundle and not args.output:p.error("--bundle requires --output")
    catalog=composition_catalog();methods={row["id"]:row for row in catalog["methods"] if row["callable"]}
    if args.list:
        print("method_id"+chr(9)+"name")
        for key,row in methods.items():print(key+chr(9)+row["title_en"])
        return 0
    if args.method_id not in methods:p.error("unknown or non-executable method ID; use --list")
    if args.describe:
        print(json.dumps(methods[args.method_id],ensure_ascii=False,allow_nan=False,indent=2))
        return 0
    if args.example:
        if args.method_id=='bayesian_sparse':
            from bayesian_sparse import example
        elif args.method_id=='bayesian_causal_forest':
            from bayesian_causal_forest import example
        elif args.method_id=='bayesian_mr_cause':
            from cause_mr import synthetic_cli_example as example
        else:
            example=method_example
        req=example(args.method_id)
        if req.get('synthetic') is not True or req.get('input_required'):
            raise ValueError('No runnable synthetic example is registered for '+args.method_id)
        # The full CAUSE input requires 100,000 parameter markers. Keep the
        # portable JSON comfortably below the same byte limit used by stdin.
        spacing={'separators':(',',':')} if args.method_id=='bayesian_mr_cause' else {'indent':2}
        print(json.dumps({'module':'method_library','request':req},ensure_ascii=False,allow_nan=False,**spacing))
        return 0
    if not args.request:p.error("--request is required for validation or execution")
    if args.request=="-":
        body=sys.stdin.buffer.read(MAX_REQUEST_BYTES+1);base=Path.cwd()
    else:
        source=Path(args.request).expanduser().resolve();base=source.parent
        with source.open("rb") as stream:body=stream.read(MAX_REQUEST_BYTES+1)
    if len(body)>MAX_REQUEST_BYTES:p.error("method requests are limited to 20 MiB of UTF-8 JSON; provide method-specific regional inputs")
    data=loads(body.decode("utf-8-sig"))
    if isinstance(data,dict) and "method_id" in data and "module" not in data:
        data={"module":"method_library","request":data}
    if not isinstance(data,dict) or data.get("module")!="method_library" or not isinstance(data.get("request"),dict):
        p.error("expected a method_library request")
    req=data["request"]
    if req.get("method_id")!=args.method_id:p.error("the requested method does not match the method ID in the input")
    cfg=req.setdefault("config",{})
    if not isinstance(cfg,dict):p.error("method config must be an object")
    seen=set()
    for option in args.set:
        key,separator,value=option.partition("=")
        if not separator or key not in methods[args.method_id]["config_keys"] or key in seen:
            p.error("use a unique registered setting KEY=JSON; see --describe")
        try:cfg[key]=loads(value)
        except ValueError as exc:p.error("invalid JSON setting "+key+": "+str(exc))
        seen.add(key)
    args.no_bundle=not args.bundle;args.write_request=None
    return args,data,base


def _analysis_inputs():
    parser = UsageArgumentParser(prog='genoeffects analyze', description=__doc__)
    parser.add_argument('-r', '--request', type=Path, help='UTF-8 JSON request; input paths resolve relative to this file')
    parser.add_argument('--pipeline-catalog', type=Path, help='Export every registered method and its composition/input contract without computing')
    parser.add_argument('--validate', action='store_true', help='Read-only structural checks; no analysis, output folder or coordinate conversion')
    parser.add_argument('--example', choices=['haplotype', 'effect_pipeline', 'stress_response', 'perturbation', 'population', 'population_gwas', 'domestication', 'batch_gwas', 'workflow'],
                        help='population_gwas: disk-backed quantitative GLM; population: population structure/evolution')
    parser.add_argument('--write-request', type=Path, help='Write an example JSON without running')
    parser.add_argument('-o', '--output', type=Path, help='New result directory; existing result folders are never overwritten')
    parser.add_argument('--no-bundle', action='store_true', help='Keep result files and key intermediates without generating the duplicate outer bundle.zip.')
    args = parser.parse_args()
    if args.pipeline_catalog:
        if args.request or args.example or args.output or args.write_request or args.validate or args.no_bundle:
            parser.error('--pipeline-catalog is used alone')
        from effect_pipeline import composition_catalog
        args.pipeline_catalog.parent.mkdir(parents=True, exist_ok=True)
        with args.pipeline_catalog.open('x', encoding='utf8') as stream:
            json.dump(composition_catalog(), stream, ensure_ascii=False, indent=2, allow_nan=False)
        return 0
    if bool(args.request) == bool(args.example):
        parser.error('Choose --request or --example')
    if args.write_request and (not args.example or args.output):
        parser.error('--write-request requires --example and cannot be combined with --output')
    if args.validate and (args.output or args.write_request):
        parser.error('--validate does not create output; omit --output and --write-request')
    if args.no_bundle and (args.validate or args.write_request):
        parser.error('--no-bundle applies only to an executed analysis')
    if not args.validate and not args.write_request and args.output is None:
        parser.error('--output is required for execution')
    from research_extensions import example
    if args.example:
        if args.example == 'population_gwas':
            payload = population_gwas_example()
        elif args.example in ('haplotype', 'effect_pipeline'):
            from haplotype_cli import example as hap_example
            payload = hap_example()
            if args.example == 'effect_pipeline':
                payload['module'] = 'effect_pipeline'
                payload['config']['effect_pipeline'] = {'profile': 'integrated'}
        else:
            payload = example('batch_gwas' if args.example == 'workflow' else args.example)
            if args.example == 'workflow':
                payload = {'module': 'workflow', 'files': payload['source']['files'],
                           'config': {**payload['config']['base_config'], 'association_model': 'MLM', 'traits': ['height']}}
        base = Path.cwd()
    else:
        from numeric_json import loads as load_scientific_json
        payload = load_scientific_json(args.request.read_text(encoding='utf-8-sig'))
        if isinstance(payload, dict) and 'method_id' in payload and 'module' not in payload:
            fields = {'method_id', 'payload', 'config', 'synthetic'}
            if not set(payload) <= fields:
                parser.error('Unknown field in direct method request: ' + ', '.join(sorted(set(payload) - fields)))
            payload = {'module': 'method_library', 'synthetic': payload.get('synthetic') is True, 'request': payload}
        base = args.request.resolve().parent
    return args,payload,base


def _summary_effects(arguments):
    """Fit the same summary-effect likelihood used by the workstation's GWAS import."""
    import hashlib
    from gwas_adapter import MAX_BYTES, normalize_gwas, run_summary_posterior, validate_summary_se_request
    parser = UsageArgumentParser(prog='genoeffects summary-effects',
        description='Fit a single-trait normal-mixture prior within each trait and source model.')
    parser.add_argument('--table', required=True, type=Path, help='UTF-8 association summary table with beta and sampling SE.')
    parser.add_argument('-o', '--output', required=True, type=Path, help='New result directory.')
    parser.add_argument('--unit', required=True, help='Effect unit; for example cm per additional ALT copy.')
    parser.add_argument('--direction', required=True, choices=['higher', 'lower'], help='Favourable direction for the reported trait.')
    parser.add_argument('--unselected', required=True, action='store_true', help='Confirm the input contains the full prespecified test family.')
    parser.add_argument('--coding-confirmed', required=True, action='store_true', help='Confirm the orientation of the reported effects.')
    parser.add_argument('--comparable-effects', required=True, action='store_true', help='Confirm effects within each model and trait have comparable units.')
    parser.add_argument('--synthetic', action='store_true', help='Identify a simulated input in the receipt.')
    parser.add_argument('--credible-mass', type=float, default=0.9, help='Posterior interval mass (default 0.9).')
    parser.add_argument('--eb-se-adjustment', choices=['none', 't_tail_match'],
        help='Default: match t tails only for rows with reported residual_df. Use none for supplied SEs or '
             't_tail_match to require a positive finite residual_df for every fitted row.')
    parser.add_argument('--delta', type=float, default=0, help='Practical effect threshold in effect units.')
    parser.add_argument('--prior-sd-grid', nargs='+', type=float, help='Fixed prior SDs, including zero and at least one positive value.')
    args = parser.parse_args(arguments)
    source = args.table.expanduser().resolve()
    with source.open('rb') as stream:
        raw = stream.read(MAX_BYTES+1)
    if len(raw) > MAX_BYTES:
        raise ValueError(f'Summary table exceeds the adapter limit of {MAX_BYTES} bytes.')
    normalized = normalize_gwas({'text': raw.decode('utf-8-sig'), 'source_name': source.name,
        'effect_unit': args.unit, 'effect_direction': args.direction, 'full_results': args.unselected,
        'effect_coding_confirmed': args.coding_confirmed, 'comparable_effects_confirmed': args.comparable_effects})
    if not normalized['posterior']['ready']:
        raise ValueError('Effect summaries: ' + ', '.join(normalized['posterior']['blockers']))
    cfg = {'backend': 'single_trait_eb', 'credible_mass': args.credible_mass, 'delta': args.delta}
    if args.eb_se_adjustment is not None:
        cfg['eb_se_adjustment'] = args.eb_se_adjustment
    validate_summary_se_request(normalized['rows'], cfg)
    if args.prior_sd_grid is not None:
        grid_units = {(row['effect_unit'], row['effect_scale']) for row in normalized['rows']
                      if row['posterior_ready']}
        if len(grid_units) > 1:
            raise ValueError('A fixed prior SD grid requires one effect unit and scale across all fitted '
                             'trait/model groups. Convert the estimates and their sampling SEs to a common '
                             'scale, fit each group separately with its own grid, or omit --prior-sd-grid.')
        cfg['prior_sd_grid'] = args.prior_sd_grid
    dest = args.output.expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=False)
    def write_json(name, value):
        (dest / name).write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)+'\n',encoding='utf-8')
    write_json('status.json', {'status': 'running', 'entrypoint': 'summary-effects'})
    try:
        result = run_summary_posterior(normalized, dest, cfg)
        receipt = {'status': 'complete', 'entrypoint': 'summary-effects', 'backend': cfg['backend'],
            'source_name': source.name, 'input_bytes_sha256': hashlib.sha256(raw).hexdigest(),
            'input_rows': normalized['row_count'], 'posterior_rows': result['row_count'], 'synthetic': args.synthetic,
            'declarations': {'full_results': args.unselected, 'effect_coding_confirmed': args.coding_confirmed,
                             'comparable_effects_confirmed': args.comparable_effects},
            'default_effect_unit': args.unit, 'default_direction': args.direction, 'config': cfg}
        write_json('completion_receipt.json', receipt)
        write_json('status.json', {'status': 'complete', 'entrypoint': 'summary-effects'})
    except Exception as error:
        write_json('status.json', {'status': 'failed', 'entrypoint': 'summary-effects', 'error': str(error)})
        raise
    print(json.dumps({'status': 'complete', 'posterior_rows': result['row_count'], 'output': str(dest)}))
    return 0


def _effect_transfer(arguments):
    """Fit once on source and calibration data; use only the frozen fit for prediction."""
    from effect_transport import train, predict, score_replicates
    from numeric_json import loads
    parser = UsageArgumentParser(prog='genoeffects effect-transfer')
    ops = parser.add_subparsers(dest='action', required=True)
    fitting = ops.add_parser('train', help='Fit from source and calibration effect tables.')
    fitting.add_argument('--source', type=Path, required=True, help='TSV with trait, marker, beta and se.')
    fitting.add_argument('--calibration', type=Path, required=True, help='Independent replication TSV, including environment.')
    fitting.add_argument('--design', type=Path, required=True, help='JSON declarations and material identities.')
    fitting.add_argument('--pool-environments', action='store_true', help='Fit four additional marker-specific models from all training environments.')
    prediction = ops.add_parser('predict', help='Estimate new replication measurements from a frozen calibration.')
    prediction.add_argument('--model', type=Path, required=True, help='Frozen train output JSON.')
    prediction.add_argument('--targets', type=Path, required=True, help='Target TSV with trait, marker and sampling se.')
    scoring = ops.add_parser('score', help='Evaluate a frozen fit against observed independent replications.')
    scoring.add_argument('--model', type=Path, required=True)
    scoring.add_argument('--replicates', type=Path, required=True, help='TSV with trait, marker, environment, beta and se.')
    projection = ops.add_parser('project-baseline', help='Predict prospective marginal marker effects from individual training phenotypes and target genotypes.')
    projection.add_argument('--training', type=Path, required=True, help='TSV with environment, hybrid, tester and yield.')
    projection.add_argument('--genotypes', type=Path, required=True, help='Dosage TSV with hybrid followed by genome-wide marker columns.')
    projection.add_argument('--roster', type=Path, required=True, help='Preseason target TSV with environment, hybrid and tester.')
    projection.add_argument('--source-effects', type=Path, help='Optional effect table from one historical source with environment, marker and beta. Use matching units and coded alleles.')
    projection.add_argument('--historical-precision', type=Path, help='Optional historical measurement SE table with environment, marker, se and design_se.')
    projection.add_argument('--markers', type=Path, required=True, help='UTF-8 text containing one target marker ID per line.')
    for op in (fitting, prediction, scoring, projection):
        op.add_argument('-o','--output', type=Path, required=True, help='New JSON result file.')
    args = parser.parse_args(arguments)
    if args.output.exists():
        raise ValueError('Output already exists; choose a new file.')
    if args.action == 'project-baseline':
        from genotype_projection import project_baseline
        def read_tsv(path):
            return path.read_text(encoding='utf-8-sig')
        markers = [line.strip() for line in read_tsv(args.markers).splitlines() if line.strip()]
        precision = read_tsv(args.historical_precision) if args.historical_precision is not None else None
        source_effects = read_tsv(args.source_effects) if args.source_effects is not None else None
        result = project_baseline(read_tsv(args.training), read_tsv(args.genotypes),
                                  read_tsv(args.roster), markers, precision, source_effects)
    elif args.action=='train':
        study = loads(args.design.read_text(encoding='utf-8-sig'))
        if not isinstance(study,dict): raise ValueError('The study design must be a JSON object.')
        if args.pool_environments: study['pool_environments'] = True
        result = train(args.source, args.calibration, study)
    else:
        model = loads(args.model.read_text(encoding='utf-8-sig'))
        result = predict(model, args.targets) if args.action=='predict' else score_replicates(model, args.replicates)
    text = json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf8', newline='\n') as stream:
        try: stream.write(text+'\n')
        except OSError:
            stream.close()
            args.output.unlink(missing_ok=True)
            raise
    print(str(args.output.resolve()))
    return 0


def main():
    if sys.argv[1:2]==["--effect-transfer-command"]:
        return _effect_transfer(sys.argv[2:])
    if sys.argv[1:2]==["--summary-effects-command"]:
        return _summary_effects(sys.argv[2:])
    if sys.argv[1:2]==["--effects-command"]:inputs=_effect_inputs(sys.argv[2:])
    elif sys.argv[1:2]==["--method-command"]:inputs=_method_inputs(sys.argv[2:])
    else:inputs=_analysis_inputs()
    if isinstance(inputs,int):return inputs
    args,payload,base=inputs
    if sys.argv[1:2] == ['--effects-command'] and not args.validate:
        import runscope
        with runscope.output_lock(args.output):
            return _execute_inputs(args, payload, base)
    return _execute_inputs(args, payload, base)


def _execute_inputs(args, payload, base):
    import workstation_extensions as W
    from research_extensions import run
    if not isinstance(payload, dict):
        raise ValueError('Request must be a JSON object.')
    from pipeline_preflight import study_context, validate_request as validate_portable_request
    context = study_context(payload.get('study_context'))
    if args.validate:
        print(json.dumps(validate_portable_request(payload, base), ensure_ascii=False, allow_nan=False))
        return 0
    if args.write_request:
        args.write_request.parent.mkdir(parents=True, exist_ok=True)
        with args.write_request.open('x', encoding='utf8') as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
        print(str(args.write_request.resolve()))
        return 0
    # Effects resume compares the original input bytes with the captured copies.
    # Independent stages retain their own input errors and partial outcomes.
    effects = sys.argv[1:2] == ['--effects-command']
    checked = validate_portable_request(payload, base, fingerprint_files=effects, validate_stage_inputs=False)
    dest = args.output.resolve()
    if effects:
        from effect_documents import command_tokens, effect_identity, effect_results, resume_decision
        from hpc_pipeline import save
        import runscope
        identity = effect_identity(sys.argv[2:], payload, checked['files'])
        if getattr(args, 'resume', False) and dest.exists():
            # --resume: a finished run of this same command is left as it is; an unfinished one runs again from the start.
            decision, message = resume_decision(dest, identity, not args.no_bundle)
            if decision == 'refuse':
                print(f'genoeffects effects: {message}', file=sys.stderr)
                return 64
            if decision == 'complete':
                if not getattr(args, 'quiet', False):
                    print(message, file=sys.stderr)
                status = json.loads((dest / 'status.json').read_text(encoding='utf-8')).get('status')
                return 0 if status == 'complete' else 2
            if not getattr(args, 'quiet', False):
                print(message, file=sys.stderr)
            input_paths = [r['path'] for r in checked['files'] if 'path' in r]
            if args.request:
                input_paths.append(args.request)
            previous = runscope.previous_attempt(dest, input_paths)
            print(f'previous attempt retained at {previous}', file=sys.stderr)
        if getattr(args, 'verbose', False):
            print('effects: writing ' + str(dest) + '; command: ' + ' '.join(command_tokens(sys.argv[2:])), file=sys.stderr)
    if effects:
        # Refuse before any work when the input tables alone suggest more space than is free; both amounts are reported.
        import runscope
        input_bytes = sum(Path(p).stat().st_size for p in [args.genotypes, args.phenotypes, args.covariates, args.annotation, args.kinship]
                          if p and Path(p).is_file())
        runscope.require_free(dest.parent, 4 * input_bytes + 10 * 1024 ** 2, 'this effects run')
    dest.mkdir(parents=True, exist_ok=False)
    if effects:
        save(dest / 'command.json', identity)
    W.ROOT = dest / 'workspace_data'
    W.json_save(dest / 'original_request.json', copy.deepcopy(payload))
    W.json_save(dest / 'study_context.json', context)
    W.json_save(dest / 'status.json', {'status': 'running', 'entrypoint': 'CLI', 'pid': _os.getpid()})

    def register(path, role=None, kind=None):
        source = Path(path).expanduser()
        source = source if source.is_absolute() else base / source
        if not source.is_file():
            raise FileNotFoundError(source)
        key = W.ident()
        target = W.folder('uploads', key)
        target.mkdir(parents=True)
        name = W.safe_name(source.name)
        shutil.copyfile(source, target / name)
        W.json_save(target / 'meta.json', {'name': name, 'size': source.stat().st_size,
                                          'sha256': W.digest(target / name), 'status': 'complete'})
        return {'upload_id': key, 'name': name, 'role': role, 'kind': kind}

    try:
        if payload.get('module') == 'population_gwas':
            result = run_population_gwas(dest, payload, base)
        elif payload.get('module') == 'analysis_plan':
            from analysis_plan import run as run_analysis_plan
            result = run_analysis_plan(dest, payload, base)
        elif payload.get('module') == 'method_library':
            from method_library_service import execute_method
            from pipeline_preflight import normalize_method_request
            request = normalize_method_request(payload)
            if not isinstance(request, dict):
                raise ValueError('method_library requires an explicit method-library request object')
            if any(key in request for key in ('dataset_id', 'run_id', 'matrix_run_id')):
                raise ValueError('CLI method_library uses supplied input contents; resolve aligned datasets or saved runs in the application first')
            result = execute_method(dest, request, HERE)
        elif payload.get('module') in ('haplotype', 'effect_pipeline'):
            from haplotype_cli import run as run_haplotype
            if payload.get('module') == 'effect_pipeline' and payload.get('config', {}).get('effect_pipeline') is None:
                payload.setdefault('config', {})['effect_pipeline'] = {'profile': 'integrated'}
            W.json_save(dest / 'request.json', payload)
            result = run_haplotype(dest, payload, base, workers=getattr(args, 'threads', 1))
        else:
            # Local paths are a CLI feature; the HTTP API accepts uploaded contents.
            for files in [payload.get('files', []), payload.get('source', {}).get('files', [])]:
                for index, item in enumerate(files):
                    if 'path' in item:
                        files[index] = register(item['path'], item.get('role'), item.get('kind'))
            source = payload.get('source', {})
            if source.get('kind') == 'file':
                payload['source'] = {'kind': 'upload', 'upload_id': register(source['path'])['upload_id']}
            if payload.get('groups_path'):
                payload['groups_upload_id'] = register(payload.pop('groups_path'), 'groups')['upload_id']
            W.json_save(dest / 'request.json', payload)
            result = W.run_pipeline(dest, payload) if payload.get('module') == 'workflow' else run(dest, payload)
        result['study_context'] = context
        outcome = result.get('execution_status', 'complete')
        if outcome not in ('complete', 'partial', 'failed'):
            raise ValueError('Invalid final execution status')
        # Long per-row lists go to tables/*.tsv.gz once; result.json keeps a preview and a tables index.
        from result_tables import externalize
        summary, _tables = externalize(dest, result)
        W.json_save(dest / 'result.json', summary)
        W.json_save(dest / 'completion_receipt.json', {'analysis_status': outcome, 'entrypoint': 'CLI'})
        W.json_save(dest / 'status.json', {'status': outcome, 'entrypoint': 'CLI', 'result_available': True})
        if sys.argv[1:2] == ['--effects-command']:
            captured = json.loads((dest / 'input_manifest.json').read_text(encoding='utf8'))
            if {r['role']:r['sha256'] for r in captured} != {r['role']:r['sha256'] for r in checked['files']}:
                raise ValueError('Input changed while the effects run was capturing its files; run again in a new output directory.')
            from effect_documents import write_effect_documents
            write_effect_documents(dest, sys.argv[2:])
        indexed_outputs = write_output_index(dest, result, bundle_requested=not args.no_bundle)
        if not args.no_bundle:
            if payload.get('module') == 'population_gwas':
                population_gwas_bundle(dest, result)
            else:
                W.bundle(dest)
        if effects and outcome in ('complete', 'partial'):
            table_paths = [item['path'] for item in _tables.values()]
            recorded_outputs = dict.fromkeys([*effect_results(not args.no_bundle), *indexed_outputs, *table_paths])
            runscope.save_completion(dest, recorded_outputs, 0 if outcome == 'complete' else 2)
        print(json.dumps({'status': outcome, 'output': str(dest), 'result': str(dest / 'result.json'),
                          'zip': None if args.no_bundle else str(dest / 'bundle.zip'),
                          'output_index': str(dest / 'output_index.json')}, ensure_ascii=False))
        return {'complete': 0, 'partial': 2, 'failed': 1}[outcome]
    except BaseException as error:
        failure = {'entrypoint': 'CLI', 'error': str(error)}
        W.json_save(dest / 'status.json', {'status': 'failed', **failure})
        W.json_save(dest / 'completion_receipt.json', {'analysis_status': 'failed', **failure})
        (dest / 'error.log').write_text(traceback.format_exc(), encoding='utf8')
        raise


def _native_entry():
    try:
        sys.exit(main() or 0)
    except Exception as error:
        print('ANALYSIS_ERROR: ' + str(error), file=sys.stderr)
        sys.exit(1)
