"""Bounded, non-eval arithmetic for explicitly user-defined auxiliary columns.

No Python code execution, attribute access, indexing, imports or user functions.
Rows remain in source order; failures are isolated and never imputed implicitly.
The original statistical estimands, posterior summaries and ranks are retained.
"""
from __future__ import annotations
import ast
import copy
import hashlib
import json
import keyword
import math
import re
from collections import Counter, defaultdict
from urllib.parse import urlparse

STAGES = ("main", "joint_contrasts", "subgroup_support", "annotation_discrimination")
MAX_EXPRESSION = 2048
MAX_NODES = 256
MAX_DEPTH = 32
FUNCTIONS = {"abs", "sqrt", "log", "log1p", "exp", "min", "max", "clip", "if_else", "isfinite"}
RESERVED_OUTPUTS = {"rank", "p", "p_value", "q", "q_value", "pip", "lfsr", "lfdr", "risk", "beta", "se", "benefit_mean", "benefit_q05", "benefit_q95", "prob_benefit_gt_delta", "formula_value", "formula_status", "formula_reason", "formula_missing_fields", "auxiliary_rank", "auxiliary_rank_group", "user_formula_id"}
ALLOWED_NODES = {ast.Expression, ast.Constant, ast.Name, ast.Load, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.Call,
                 ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd, ast.Not, ast.And, ast.Or,
                 ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE}


def _number(v):
    return isinstance(v, (int, float, bool)) and not isinstance(v, complex)


def _missing(v):
    return v is None or (isinstance(v, float) and math.isnan(v))


def _finite(v):
    if not _number(v): return False
    try: return math.isfinite(float(v))
    except (OverflowError, ValueError): return False


def _plain(v):
    if isinstance(v, dict): return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (tuple, list)): return [_plain(x) for x in v]
    if isinstance(v, float) and not math.isfinite(v): return None
    return v


def _json_hash(v):
    # Source datasets may contain NaN in an in-memory scientific object. The
    # hash consistently serializes non-finite values as missing, not as zero.
    return hashlib.sha256(json.dumps(_plain(v), sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def _identifier(s):
    return isinstance(s, str) and bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}", s)) and not keyword.iskeyword(s)


def field_schema(rows):
    if not isinstance(rows, list) or any(not isinstance(r, dict) for r in rows): raise ValueError("rows must be a list of records")
    fields = list(dict.fromkeys(k for r in rows for k in r))
    used = set(FUNCTIONS); result = []
    for name in fields:
        if not isinstance(name, str): raise ValueError("Field names must be strings")
        values = [r.get(name) for r in rows]
        missing = sum(_missing(v) for v in values)
        numeric = sum(_finite(v) for v in values)
        present = [v for v in values if not _missing(v)]
        scalar_numeric = bool(present) and all(_number(v) for v in present)
        mixed_numeric = any(_number(v) for v in present)
        usable = scalar_numeric or mixed_numeric or not present
        candidate = name if _identifier(name) and name not in used else "field_" + re.sub(r"[^A-Za-z0-9_]", "_", name).strip("_")[:48]
        if not _identifier(candidate): candidate = "field_column"
        base = candidate; j = 2
        while candidate in used: candidate = f"{base}_{j}"; j += 1
        used.add(candidate)
        kind = "number" if scalar_numeric else "mixed_numeric" if mixed_numeric else "missing" if not present else "text_or_structure"
        result.append({"name": name, "safe_name": candidate, "type": kind, "usable": usable,
                       "numeric_count": numeric, "missing_count": missing, "invalid_count": len(rows) - missing - numeric})
    return {"schema": "ORYVIA_FORMULA_FIELDS_V1", "fields": result, "row_count": len(rows),
            "functions": sorted(FUNCTIONS), "limits": {"expression_chars": MAX_EXPRESSION, "AST_nodes": MAX_NODES, "AST_depth": MAX_DEPTH},
            "scope": "Numeric source columns only; safe_name is the expression identifier; missing values remain missing"}


class RowFailure(Exception):
    def __init__(self, status, reason, fields=()):
        super().__init__(reason); self.status = status; self.reason = reason; self.fields = list(fields)


def _checked(v):
    if _missing(v): raise RowFailure("missing", "missing_value")
    if not _number(v): raise RowFailure("invalid", "invalid_input_type")
    try: out = float(v)
    except OverflowError: raise RowFailure("invalid", "overflow") from None
    if not math.isfinite(out): raise RowFailure("invalid", "nonfinite_value")
    return out


def _depth(node):
    return 1 + max((_depth(child) for child in ast.iter_child_nodes(node)), default=0)


def _compile(expression, names):
    if not isinstance(expression, str) or not expression.strip() or len(expression) > MAX_EXPRESSION: raise ValueError("Expression must contain 1–2048 characters")
    try: tree = ast.parse(expression.strip(), mode="eval")
    except (SyntaxError, RecursionError, MemoryError): raise ValueError("Expression syntax is invalid or too deeply nested") from None
    nodes = list(ast.walk(tree))
    if len(nodes) > MAX_NODES: raise ValueError("Expression exceeds 256 AST nodes")
    if _depth(tree) > MAX_DEPTH: raise ValueError("Expression exceeds AST depth 32")
    function_names = {id(node.func) for node in nodes if isinstance(node, ast.Call)}
    for node in nodes:
        if type(node) not in ALLOWED_NODES: raise ValueError(f"Unsupported expression element: {type(node).__name__}")
        if isinstance(node, ast.Constant):
            if node.value is not None and (not _number(node.value) or not _finite(node.value)): raise ValueError("Only finite numeric, boolean or None constants are allowed")
        if isinstance(node, ast.Name) and node.id not in names and node.id not in FUNCTIONS: raise ValueError(f"Unknown variable: {node.id}")
        if isinstance(node, ast.Name) and node.id in FUNCTIONS and id(node) not in function_names: raise ValueError("Function names must be used in direct calls")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in FUNCTIONS or node.keywords: raise ValueError("Only whitelisted direct math calls without keyword arguments are allowed")
            count = len(node.args); fn = node.func.id
            if fn in {"min", "max"} and not 1 <= count <= 16: raise ValueError("min/max require 1–16 scalar arguments")
            if fn in {"clip", "if_else"} and count != 3: raise ValueError(f"{fn} requires exactly three arguments")
            if fn not in {"min", "max", "clip", "if_else"} and count != 1: raise ValueError(f"{fn} requires exactly one argument")
    used = sorted({n.id for n in nodes if isinstance(n, ast.Name) and n.id not in FUNCTIONS})
    return tree, used, len(nodes), _depth(tree)


def _evaluate(node, row, parameters, aliases, raw=False):
    if isinstance(node, ast.Expression): return _evaluate(node.body, row, parameters, aliases, raw)
    if isinstance(node, ast.Constant): return node.value if raw else _checked(node.value)
    if isinstance(node, ast.Name):
        if node.id in parameters: value = parameters[node.id]
        elif node.id in aliases: value = row.get(aliases[node.id])
        else: raise RowFailure("invalid", "function_name_used_as_value")
        if raw: return value
        if _missing(value): raise RowFailure("missing", "missing_input", [aliases.get(node.id, node.id)])
        if not _number(value): raise RowFailure("invalid", "invalid_input_type", [aliases.get(node.id, node.id)])
        return _checked(value)
    if isinstance(node, ast.Call):
        fn = node.func.id
        if fn == "isfinite":
            # A user explicitly chooses a guard; no implicit replacement is
            # performed. Unselected if_else/Boolean branches remain unevaluated.
            try: return _finite(_evaluate(node.args[0], row, parameters, aliases, raw=True))
            except RowFailure: return False
        if fn == "if_else":
            condition = bool(_evaluate(node.args[0], row, parameters, aliases))
            return _evaluate(node.args[1 if condition else 2], row, parameters, aliases, raw)
        args = [_checked(_evaluate(a, row, parameters, aliases)) for a in node.args]
        try:
            if fn == "abs": value = abs(args[0])
            elif fn == "sqrt": value = math.sqrt(args[0])
            elif fn == "log": value = math.log(args[0])
            elif fn == "log1p": value = math.log1p(args[0])
            elif fn == "exp": value = math.exp(args[0])
            elif fn == "min": value = min(args)
            elif fn == "max": value = max(args)
            elif fn == "clip":
                if args[1] > args[2]: raise RowFailure("invalid", "clip_bounds_reversed")
                value = max(args[1], min(args[0], args[2]))
            else: raise RowFailure("invalid", "unknown_function")
        except OverflowError: raise RowFailure("invalid", "overflow") from None
        except ValueError: raise RowFailure("invalid", "domain_error") from None
        return _checked(value)
    if isinstance(node, ast.BinOp):
        a = _checked(_evaluate(node.left, row, parameters, aliases)); b = _checked(_evaluate(node.right, row, parameters, aliases))
        try:
            if isinstance(node.op, ast.Add): value = a + b
            elif isinstance(node.op, ast.Sub): value = a - b
            elif isinstance(node.op, ast.Mult): value = a * b
            elif isinstance(node.op, ast.Div): value = a / b
            elif isinstance(node.op, ast.Pow):
                if abs(b) > 1024: raise RowFailure("invalid", "exponent_out_of_bounds")
                value = math.pow(a, b)
            else: raise RowFailure("invalid", "unsupported_operator")
        except ZeroDivisionError: raise RowFailure("invalid", "division_by_zero") from None
        except OverflowError: raise RowFailure("invalid", "overflow") from None
        except ValueError: raise RowFailure("invalid", "domain_error") from None
        return _checked(value)
    if isinstance(node, ast.UnaryOp):
        value = _evaluate(node.operand, row, parameters, aliases)
        if isinstance(node.op, ast.Not): return not bool(value)
        return _checked(-_checked(value) if isinstance(node.op, ast.USub) else _checked(value))
    if isinstance(node, ast.BoolOp):
        for child in node.values:
            value = bool(_evaluate(child, row, parameters, aliases))
            if isinstance(node.op, ast.And) and not value: return False
            if isinstance(node.op, ast.Or) and value: return True
        return isinstance(node.op, ast.And)
    if isinstance(node, ast.Compare):
        left = _checked(_evaluate(node.left, row, parameters, aliases))
        for op, other in zip(node.ops, node.comparators):
            right = _checked(_evaluate(other, row, parameters, aliases))
            if isinstance(op, ast.Eq): yes = left == right
            elif isinstance(op, ast.NotEq): yes = left != right
            elif isinstance(op, ast.Lt): yes = left < right
            elif isinstance(op, ast.LtE): yes = left <= right
            elif isinstance(op, ast.Gt): yes = left > right
            elif isinstance(op, ast.GtE): yes = left >= right
            else: raise RowFailure("invalid", "unsupported_comparison")
            if not yes: return False
            left = right
        return True
    raise RowFailure("invalid", "unsupported_expression")


def evaluate_formula(rows, formula_def, stage="main", source_receipt=None):
    if stage not in STAGES: raise ValueError("Unknown formula stage")
    if not isinstance(formula_def, dict): raise ValueError("Formula definition must be an object")
    if stage == "main" and rows and all("pattern" in r and "trait" in r for r in rows):
        units = [(r["pattern"], r["trait"]) for r in rows]
        if len(set(units)) != len(units): raise ValueError("Main stage requires unique Pattern × trait records, not expanded Hap aliases")
    schema = field_schema(rows); aliases = {f["safe_name"]: f["name"] for f in schema["fields"] if f["usable"]}
    source_names = {f["name"] for f in schema["fields"]}
    parameters = formula_def.get("parameters", {})
    if not isinstance(parameters, dict) or len(parameters) > 64: raise ValueError("parameters must contain at most 64 named finite scalar values")
    for key, value in parameters.items():
        if not _identifier(key) or key in FUNCTIONS or key in aliases or key in source_names: raise ValueError(f"Invalid or colliding parameter name: {key}")
        if not _finite(value): raise ValueError(f"Parameter {key} must be a finite numeric or boolean scalar")
    output_name = formula_def.get("output_name", "diy_value")
    if not _identifier(output_name) or output_name in source_names or output_name.lower() in RESERVED_OUTPUTS or output_name.lower().startswith("posterior"):
        raise ValueError("output_name must be a new auxiliary identifier and cannot replace a source or posterior/P-value field")
    direction = formula_def.get("ranking_direction", "higher")
    if direction not in {"higher", "lower"}: raise ValueError("ranking_direction must be higher or lower")
    identifier = str(formula_def.get("id", "user_formula")).strip(); name = str(formula_def.get("name", identifier)).strip()
    if not identifier or len(identifier) > 128 or not name or len(name) > 200: raise ValueError("Formula id/name is empty or too long")
    version = formula_def.get("version", 1)
    if isinstance(version, bool) or not isinstance(version, int) or not 1 <= version <= 1000000: raise ValueError("version must be a positive integer")
    description = str(formula_def.get("description", "")); latex = str(formula_def.get("latex", "")); citation = str(formula_def.get("citationURL", "")).strip()
    if len(description) > 4000 or len(latex) > 4096 or len(citation) > 2048: raise ValueError("Formula metadata is too long")
    if citation:
        parsed = urlparse(citation)
        if parsed.scheme not in {"https", "http"} or not parsed.netloc: raise ValueError("citationURL must be an HTTP(S) reference URL")
    tree, variables, nodes, depth = _compile(formula_def.get("expression"), set(aliases) | set(parameters))
    definition = {"schema": "ORYVIA_FORMULA_DEFINITION_V1", "id": identifier, "name": name, "version": version,
                  "expression": formula_def["expression"].strip(), "parameters": copy.deepcopy(parameters), "output_name": output_name,
                  "description": description, "citationURL": citation, "citation_status": "user_supplied_unverified" if citation else "not_supplied",
                  "latex": latex, "latex_role": "user_supplied_display_only_not_executed", "ranking_direction": direction,
                  "stage": stage, "interpretation": "User-defined auxiliary calculation; not a posterior probability, P-value or causal effect"}
    definition["definition_sha256"] = _json_hash(definition)
    before = _json_hash(rows); results = []; reasons = Counter()
    rank_fields = ("trait",) if stage == "main" else ("contrast_id", "model", "unit") if stage == "joint_contrasts" else ("trait", "group") if stage == "subgroup_support" else ()
    for source in rows:
        item = copy.deepcopy(source)
        try:
            value = _checked(_evaluate(tree, source, parameters, aliases))
            status, reason, missing = "ok", "", []
        except RowFailure as error:
            value, status, reason, missing = None, error.status, error.reason, error.fields
            reasons[reason] += 1
        except (OverflowError, ValueError, ZeroDivisionError) as error:
            value, status, reason, missing = None, "invalid", "arithmetic_error", []
            reasons[reason] += 1
        item.update({output_name: value, "formula_value": value, "formula_status": status, "formula_reason": reason,
                     "formula_missing_fields": missing, "auxiliary_rank": None,
                     "auxiliary_rank_group": {key: source.get(key) for key in rank_fields}, "user_formula_id": identifier})
        results.append(item)
    bygroup = defaultdict(list)
    for i, row in enumerate(results):
        if row["formula_status"] == "ok": bygroup[tuple(str(row.get(key, "")) for key in rank_fields)].append(i)
    for indexes in bygroup.values():
        # Stable source order resolves display ordering without splitting ties.
        ordered = sorted(indexes, key=lambda i: (-1 if direction == "higher" else 1) * results[i]["formula_value"])
        last = None; rank = 0
        for position, i in enumerate(ordered, 1):
            value = results[i]["formula_value"]
            if last is None or value != last: rank = position
            results[i]["auxiliary_rank"] = rank; last = value
    if _json_hash(rows) != before: raise AssertionError("Formula calculation altered source records")
    counts = Counter(r["formula_status"] for r in results)
    receipt = {"schema": "ORYVIA_FORMULA_EVALUATION_V1", "stage": stage, "source": _plain(copy.deepcopy(source_receipt or {})),
               "source_rows_sha256": before, "source_rows_unchanged": True, "definition_sha256": definition["definition_sha256"],
               "variables_used": variables, "field_aliases": {k: aliases[k] for k in variables if k in aliases}, "parameters": copy.deepcopy(parameters),
               "AST_nodes": nodes, "AST_depth": depth, "max_exponent_absolute_value": 1024,
               "ranking_group_fields": list(rank_fields), "ranking_ties": "stable_source_order_competition_ranks_1_1_3",
               "primary_ranks_changed": False, "core_posterior_changed": False, "user_formula_is_not_posterior_or_P_value": True,
               "citation_verified": False, "missing_policy": "rowwise_missing_invalid_retained; lazy guards require explicit user choice"}
    return _plain({"rows": results, "definition": definition, "receipt": receipt,
                   "summary": {"row_count": len(rows), "ok": counts["ok"], "missing": counts["missing"], "invalid": counts["invalid"],
                               "reason_counts": dict(reasons), "auxiliary_rank_group_n": len(bygroup), "output_name": output_name}})
