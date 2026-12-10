"""Gene-set over-representation from explicit tested genes and frozen annotations.

No network calls, implicit ID conversion, ontology propagation, phenotype
re-ranking or cell-phase inference are performed by this module.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from collections import defaultdict

import scipy
from scipy.stats import hypergeom

VERSION = "1.0.0"
MAX_GENES = 1_000_000
MAX_TERMS = 100_000
MAX_EDGES = 2_000_000
MAX_GMT_BYTES = 64 * 1024 * 1024
REFERENCES = [
    {"id": "GO-background", "title": "Gene Ontology enrichment analysis",
     "url": "https://geneontology.org/docs/go-enrichment-analysis/"},
    {"id": "BH1995", "title": "Controlling the false discovery rate: a practical and powerful approach to multiple testing",
     "authors": "Benjamini Y; Hochberg Y", "year": 1995,
     "doi": "10.1111/j.2517-6161.1995.tb02031.x",
     "url": "https://doi.org/10.1111/j.2517-6161.1995.tb02031.x"},
    {"id": "BY2001", "title": "The control of the false discovery rate in multiple testing under dependency",
     "authors": "Benjamini Y; Yekutieli D", "year": 2001,
     "doi": "10.1214/aos/1013699998", "url": "https://doi.org/10.1214/aos/1013699998"},
    {"id": "gProfiler2023", "title": "g:Profiler—interoperable web service for functional enrichment analysis and gene identifier mapping (2023 update)",
     "authors": "Kolberg L et al.", "year": 2023, "doi": "10.1093/nar/gkad347",
     "url": "https://doi.org/10.1093/nar/gkad347"},
    {"id": "PlantReactome2024", "title": "Plant Reactome Knowledgebase: empowering plant pathway exploration and OMICS data analysis",
     "year": 2024, "doi": "10.1093/nar/gkad1052", "url": "https://doi.org/10.1093/nar/gkad1052"},
    {"id": "GAF2.2", "title": "Gene Association File 2.2 specification",
     "url": "https://geneontology.org/docs/go-annotation-file-gaf-format-2.2/"},
    {"id": "GMT", "title": "GSEA gene-set data formats",
     "url": "https://docs.gsea-msigdb.org/GSEA/Data_Formats/#gmt-gene-matrix-transposed-file-format-gmt"},
    {"id": "SciPy-hypergeom", "title": "SciPy hypergeometric distribution",
     "url": "https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.hypergeom.html"},
]
FORMULAS = {
    "counts": "N=|U|; n=|C|; K_t=|G_t intersect U|; k_t=|G_t intersect C|; C subset U",
    "upper_tail": "p_t=sum[x=k_t..min(n,K_t)] choose(K_t,x)*choose(N-K_t,n-x)/choose(N,n)",
    "table": "[[k_t,n-k_t],[K_t-k_t,N-K_t-n+k_t]]; Fisher alternative='greater'",
    "expected_overlap": "E[X_t]=n*K_t/N",
    "fold_enrichment": "FE_t=(k_t/n)/(K_t/N)",
    "adjustment": "q_(i)=min(1,min[j>=i](M*c_M/j)*p_(j)); c_M=1 (BH), sum[j=1..M]1/j (BY)",
}


def input_digest(value):
    """SHA256 of canonical JSON; reject values that cannot be replayed as JSON."""
    try:
        raw = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError("Input must contain finite, plain JSON values.") from exc
    return hashlib.sha256(raw).hexdigest()


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(name + " must be a nonempty string.")
    value = value.strip()
    if any(ord(x) < 32 for x in value):
        raise ValueError(name + " must not contain control characters.")
    return value


def _identifier(value, name):
    if isinstance(value, int) and not isinstance(value, bool):
        value = str(value)
    return _text(value, name)


def _ids(values, name, limit=MAX_GENES):
    if not isinstance(values, list):
        raise ValueError(name + " must be a JSON list of identifiers.")
    if len(values) > limit:
        raise ValueError(name + f" exceeds the {limit} input-identifier limit.")
    normalized = [_identifier(v, name) for v in values]
    return set(normalized), len(normalized) - len(set(normalized))


def _integer(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(name + f" must be an integer >= {minimum}.")
    return value


def _taxon(value):
    if isinstance(value, bool):
        raise ValueError("taxon_id must identify one NCBI taxon.")
    text = str(value).strip()
    if text.startswith("taxon:"):
        text = text[6:]
    if not text.isdigit() or int(text) < 1:
        raise ValueError("taxon_id must identify one positive NCBI taxon.")
    return int(text)


def _metadata(payload):
    original = payload.get("annotation_metadata")
    if not isinstance(original, dict):
        raise ValueError("annotation_metadata is required.")
    meta = copy.deepcopy(original)
    for key in ("species", "id_namespace", "source", "version"):
        meta[key] = _text(meta.get(key), "annotation_metadata." + key)
    meta["taxon_id"] = _taxon(meta.get("taxon_id"))
    if meta.get("entity_type") != "gene":
        raise ValueError("annotation_metadata.entity_type must be 'gene'; map gene products to genes explicitly.")
    meta["ontology"] = _text(meta.get("ontology", "custom"), "annotation_metadata.ontology")
    meta["propagation"] = _text(meta.get("propagation", "as_supplied"), "annotation_metadata.propagation")
    provenance = payload.get("background_provenance")
    if not isinstance(provenance, dict):
        raise ValueError("background_provenance with source and selection_rule is required.")
    provenance = copy.deepcopy(provenance)
    for key in ("source", "selection_rule"):
        provenance[key] = _text(provenance.get(key), "background_provenance." + key)
    for key in ("species", "entity_type"):
        if key in provenance and provenance[key] != meta[key]:
            raise ValueError("background_provenance." + key + " differs from the annotation metadata.")
    if "taxon_id" in provenance and _taxon(provenance["taxon_id"]) != meta["taxon_id"]:
        raise ValueError("background_provenance.taxon_id differs from the annotation metadata.")
    namespace = payload.get("input_id_namespace", meta["id_namespace"])
    if "id_namespace" in provenance and provenance["id_namespace"] != namespace:
        raise ValueError("background_provenance.id_namespace differs from input_id_namespace.")
    if "candidate_provenance" in payload:
        candidate = payload["candidate_provenance"]
        if not isinstance(candidate, dict):
            raise ValueError("candidate_provenance must be an object.")
        for key in ("source", "selection_rule"):
            _text(candidate.get(key), "candidate_provenance." + key)
        for key in ("species", "entity_type"):
            if key in candidate and candidate[key] != meta[key]:
                raise ValueError("candidate_provenance." + key + " differs from the annotation metadata.")
        if "taxon_id" in candidate and _taxon(candidate["taxon_id"]) != meta["taxon_id"]:
            raise ValueError("candidate_provenance.taxon_id differs from the annotation metadata.")
        if "id_namespace" in candidate and candidate["id_namespace"] != namespace:
            raise ValueError("candidate_provenance.id_namespace differs from input_id_namespace.")
    return meta, provenance


def _parameters(config):
    allowed = {"alpha", "adjustment", "background_scope", "ambiguous_mapping",
               "min_term_size", "max_term_size", "ontologies", "evidence_codes"}
    if config is None:
        config = {}
    if not isinstance(config, dict):
        raise ValueError("config must be a JSON object.")
    unknown = set(config) - allowed
    if unknown:
        raise ValueError("Unknown functional-evidence configuration: " + ", ".join(sorted(unknown)))
    params = {"alpha": .05, "adjustment": "BH", "background_scope": "tested",
              "ambiguous_mapping": "exclude", "min_term_size": 1,
              "max_term_size": None, "ontologies": None, "evidence_codes": None}
    params.update(copy.deepcopy(config))
    alpha = params["alpha"]
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must be finite and strictly between 0 and 1.")
    if params["adjustment"] not in ("BH", "BY"):
        raise ValueError("adjustment must be BH or BY.")
    if params["background_scope"] not in ("tested", "annotated_tested"):
        raise ValueError("background_scope must be tested or annotated_tested.")
    if params["ambiguous_mapping"] not in ("exclude", "expand"):
        raise ValueError("ambiguous_mapping must be exclude or expand.")
    _integer(params["min_term_size"], "min_term_size")
    if params["max_term_size"] is not None:
        _integer(params["max_term_size"], "max_term_size")
        if params["max_term_size"] < params["min_term_size"]:
            raise ValueError("max_term_size must be >= min_term_size.")
    for key in ("ontologies", "evidence_codes"):
        if params[key] is not None:
            values, _ = _ids(params[key], key, MAX_TERMS)
            if not values:
                raise ValueError(key + " must be nonempty when specified.")
            params[key] = sorted(values)
    return params


def _annotations(payload, meta, params):
    modes = [key for key in ("gene_sets", "gmt_text", "annotation_rows") if key in payload]
    if len(modes) != 1:
        raise ValueError("Supply exactly one of gene_sets, gmt_text or annotation_rows.")
    mode = modes[0]
    if params["evidence_codes"] is not None and mode != "annotation_rows":
        raise ValueError("evidence_codes filtering requires annotation_rows.")
    terms, excluded_rows = {}, []
    audit = {"format": mode, "input_rows": 0, "input_memberships": 0,
             "duplicate_memberships": 0, "negative_rows": 0, "evidence_filtered_rows": 0}
    edge_evidence = defaultdict(set)

    def add(row, genes, row_number):
        if not isinstance(row, dict):
            raise ValueError(f"Annotation row {row_number} must be an object.")
        if "taxon_id" in row and _taxon(row["taxon_id"]) != meta["taxon_id"]:
            raise ValueError(f"Annotation row {row_number} has a different taxon_id.")
        if "id_namespace" in row and row["id_namespace"] != meta["id_namespace"]:
            raise ValueError(f"Annotation row {row_number} has a different id_namespace.")
        for field in ("version", "species", "entity_type"):
            if field in row and row[field] != meta[field]:
                raise ValueError(f"Annotation row {row_number} has a different {field}.")
        ontology = _text(row.get("ontology", meta["ontology"]), "ontology")
        term_id = _identifier(row.get("term_id"), "term_id")
        key = (ontology, term_id)
        name = _text(row.get("term_name", term_id), "term_name")
        description = row.get("description", "")
        if not isinstance(description, str):
            raise ValueError("Annotation description must be a string.")
        if key in terms:
            term = terms[key]
            if term["term_name"] != name:
                raise ValueError(f"Conflicting term names for {ontology}:{term_id}.")
            if description and term["description"] and description != term["description"]:
                raise ValueError(f"Conflicting descriptions for {ontology}:{term_id}.")
            if description:
                term["description"] = description
        else:
            if len(terms) >= MAX_TERMS:
                raise ValueError(f"Annotation exceeds {MAX_TERMS} terms.")
            term = terms[key] = {"term_id": term_id, "term_name": name, "ontology": ontology,
                                 "description": description, "genes": set(), "source_urls": set()}
        if row.get("source_url"):
            term["source_urls"].add(_text(row["source_url"], "source_url"))
        if not isinstance(genes, list):
            raise ValueError("Term genes must be a JSON list.")
        audit["input_memberships"] += len(genes)
        if audit["input_memberships"] > MAX_EDGES:
            raise ValueError(f"Annotation exceeds {MAX_EDGES} input memberships.")
        normalized = [_identifier(gene, "annotation gene_id") for gene in genes]
        code = row.get("evidence_code")
        if code is not None:
            code = _text(code, "evidence_code")
        qualifiers = (row.get("qualifier", ""), row.get("relation", ""))
        if any(not isinstance(value, str) for value in qualifiers):
            raise ValueError("qualifier/relation must be pipe-separated strings.")
        tokens = {token.strip().upper() for value in qualifiers for token in value.split("|")}
        if "NOT" in tokens:
            audit["negative_rows"] += 1
            excluded_rows.append({"row": row_number, "term_id": term_id, "ontology": ontology,
                                  "gene_ids": normalized, "reason": "NEGATED_ANNOTATION"})
            return
        if params["evidence_codes"] is not None and code not in params["evidence_codes"]:
            audit["evidence_filtered_rows"] += 1
            excluded_rows.append({"row": row_number, "term_id": term_id, "ontology": ontology,
                                  "gene_ids": normalized, "reason": "EVIDENCE_CODE_FILTER"})
            return
        for gene in normalized:
            if gene in term["genes"]:
                audit["duplicate_memberships"] += 1
            term["genes"].add(gene)
            if code:
                edge_evidence[(key, gene)].add(code)

    if mode == "gmt_text":
        text = payload[mode]
        if not isinstance(text, str) or len(text.encode("utf-8")) > MAX_GMT_BYTES:
            raise ValueError("gmt_text must be a string no larger than 64 MiB.")
        for row_number, line in enumerate(text.lstrip("\ufeff").splitlines(), 1):
            if not line.strip():
                continue
            fields = line.split("\t")
            if len(fields) < 3:
                raise ValueError(f"GMT line {row_number} requires term, description and at least one gene.")
            audit["input_rows"] += 1
            row = {"term_id": fields[0], "description": fields[1]}
            if fields[1].startswith(("https://", "http://")):
                row["source_url"] = fields[1]
            add(row, fields[2:], row_number)
    else:
        rows = payload[mode]
        if not isinstance(rows, list) or len(rows) > MAX_EDGES:
            raise ValueError(f"{mode} must be a JSON list of at most {MAX_EDGES} rows.")
        for row_number, row in enumerate(rows, 1):
            if not isinstance(row, dict):
                raise ValueError(f"Annotation row {row_number} must be an object.")
            audit["input_rows"] += 1
            add(row, row.get("genes") if mode == "gene_sets" else [row.get("gene_id")], row_number)
    if not terms:
        raise ValueError("No annotation terms were supplied.")
    actual = {key[0] for key in terms}
    if params["ontologies"] is not None and set(params["ontologies"]) - actual:
        raise ValueError("Selected ontologies are absent from the annotations: " +
                         ", ".join(sorted(set(params["ontologies"]) - actual)))
    selected = {key: term for key, term in terms.items()
                if params["ontologies"] is None or key[0] in params["ontologies"]}
    audit["selected_term_count"] = len(selected)
    audit["unique_positive_memberships"] = sum(len(t["genes"]) for t in terms.values())
    audit["selected_positive_memberships"] = sum(len(t["genes"]) for t in selected.values())
    audit["propagation_performed"] = False
    audit["excluded_rows"] = excluded_rows
    return terms, selected, edge_evidence, audit


def _mapped_sets(payload, meta, candidates, background, params):
    namespace = _text(payload.get("input_id_namespace", meta["id_namespace"]), "input_id_namespace")
    supplied_mapping = payload.get("id_mapping")
    mapping = defaultdict(set)
    if supplied_mapping is None and namespace != meta["id_namespace"]:
        raise ValueError("Different input and annotation namespaces require an explicit id_mapping.")
    if supplied_mapping is not None:
        if not isinstance(supplied_mapping, list) or len(supplied_mapping) > MAX_EDGES:
            raise ValueError("id_mapping must be a list of source_id/target_id rows.")
        for row in supplied_mapping:
            if not isinstance(row, dict):
                raise ValueError("id_mapping rows must be objects.")
            source = _identifier(row.get("source_id"), "mapping source_id")
            target = _identifier(row.get("target_id"), "mapping target_id")
            if "taxon_id" in row and _taxon(row["taxon_id"]) != meta["taxon_id"]:
                raise ValueError("Mapping taxon_id differs from annotation taxon_id.")
            identities = {"source_namespace": namespace, "target_namespace": meta["id_namespace"],
                          "target_entity_type": "gene", "target_version": meta["version"]}
            for field, expected in identities.items():
                if field in row and row[field] != expected:
                    raise ValueError("Mapping " + field + " differs from its declared identity.")
            mapping[source].add(target)
    resolved = {}
    audit = {"input_namespace": namespace, "annotation_namespace": meta["id_namespace"],
             "unmapped_ids": [], "ambiguous_ids": [], "identity_ids": [], "mapped_ids": [],
             "multiple_source_ids_per_gene": []}
    for gene in sorted(background | candidates):
        targets = mapping.get(gene)
        if targets is None and namespace == meta["id_namespace"]:
            targets = {gene}
            audit["identity_ids"].append(gene)
        elif targets is None:
            audit["unmapped_ids"].append(gene)
            targets = set()
        else:
            audit["mapped_ids"].append({"source_id": gene, "target_ids": sorted(targets)})
        if len(targets) > 1:
            audit["ambiguous_ids"].append({"source_id": gene, "target_ids": sorted(targets),
                                           "action": params["ambiguous_mapping"]})
            if params["ambiguous_mapping"] == "exclude":
                targets = set()
        resolved[gene] = targets
    mapped_background = set().union(*(resolved[g] for g in background)) if background else set()
    mapped_candidates = set().union(*(resolved[g] for g in candidates)) if candidates else set()
    if len(mapped_background | mapped_candidates) > MAX_GENES:
        raise ValueError(f"Mapped genes exceed {MAX_GENES}.")
    outside = sorted(mapped_candidates - mapped_background)
    if outside:
        raise ValueError("Candidate genes are outside the supplied tested background: " + ", ".join(outside[:20]))
    reverse = defaultdict(set)
    for source, targets in resolved.items():
        for target in targets:
            reverse[target].add(source)
    audit["multiple_source_ids_per_gene"] = [
        {"gene_id": gene, "source_ids": sorted(sources)}
        for gene, sources in sorted(reverse.items()) if len(sources) > 1]
    audit["candidate_source_outside_raw_background"] = sorted(candidates - background)
    audit["candidate_ids_removed_by_mapping"] = sorted(g for g in candidates if not resolved[g])
    audit["background_ids_removed_by_mapping"] = sorted(g for g in background if not resolved[g])
    return mapped_candidates, mapped_background, audit


def adjust_log_pvalues(log_pvalues, method="BH"):
    """BH/BY adjustment without underflow; tests with no overlap remain p=1."""
    if method not in ("BH", "BY"):
        raise ValueError("method must be BH or BY.")
    if any(not math.isfinite(p) or p > 1e-12 for p in log_pvalues):
        raise ValueError("Log p-values must be finite and <= 0.")
    count = len(log_pvalues)
    if not count:
        return []
    correction = math.fsum(1. / i for i in range(1, count + 1)) if method == "BY" else 1.
    order = sorted(range(count), key=lambda index: log_pvalues[index])
    adjusted, running = [0.] * count, 0.
    for rank in range(count, 0, -1):
        index = order[rank - 1]
        running = min(running, log_pvalues[index] + math.log(count) + math.log(correction) - math.log(rank))
        adjusted[index] = running
    return adjusted


def analyze_functional_evidence(payload, config=None):
    """Return reproducible over-representation results as finite plain JSON.

    Required: candidate_genes, background_genes, background_provenance,
    annotation_metadata and exactly one annotation representation. All gene
    identifiers are resolved in the declared namespace before counting.
    """
    if not isinstance(payload, dict):
        raise ValueError("payload must be a JSON object.")
    source_sha = input_digest(payload)
    params = _parameters(config)
    meta, background_provenance = _metadata(payload)
    raw_candidates, candidate_duplicates = _ids(payload.get("candidate_genes"), "candidate_genes")
    raw_background, background_duplicates = _ids(payload.get("background_genes"), "background_genes")
    if not raw_background:
        raise ValueError("background_genes must list the actual tested genes.")
    all_terms, terms, edge_evidence, annotation_audit = _annotations(payload, meta, params)
    candidates, background, mapping_audit = _mapped_sets(payload, meta, raw_candidates, raw_background, params)
    mapped_candidates, mapped_background = set(candidates), set(background)
    annotated = set().union(*(term["genes"] for term in terms.values()))
    unannotated_candidates = sorted(candidates - annotated)
    unannotated_background = sorted(background - annotated)
    if params["background_scope"] == "annotated_tested":
        candidates &= annotated
        background &= annotated
    if not background:
        raise ValueError("No eligible tested-background genes remain after mapping and scope selection.")
    N, n = len(background), len(candidates)
    rows, excluded_terms = [], []
    memberships = defaultdict(list)
    for key, term in sorted(all_terms.items()):
        base = {k: term[k] for k in ("term_id", "term_name", "ontology", "description")}
        base["source_urls"] = sorted(term["source_urls"])
        gene_set = term["genes"] & background
        K = len(gene_set)
        if key not in terms:
            excluded_terms.append({**base, "reason": "ONTOLOGY_FILTER", "background_term_size": K})
            continue
        for gene in sorted(term["genes"] & mapped_candidates):
            memberships[gene].append({"term_id": term["term_id"], "term_name": term["term_name"],
                                     "ontology": term["ontology"],
                                     "evidence_codes": sorted(edge_evidence.get((key, gene), set()))})
        if K < params["min_term_size"]:
            excluded_terms.append({**base, "reason": "BELOW_MIN_TERM_SIZE", "background_term_size": K})
            continue
        if params["max_term_size"] is not None and K > params["max_term_size"]:
            excluded_terms.append({**base, "reason": "ABOVE_MAX_TERM_SIZE", "background_term_size": K})
            continue
        if n == 0:
            excluded_terms.append({**base, "reason": "NO_ELIGIBLE_CANDIDATES", "background_term_size": K})
            continue
        hits = sorted(gene_set & candidates)
        k = len(hits)
        log_p = min(0., float(hypergeom.logsf(k - 1, N, K, n)))
        if not math.isfinite(log_p):
            raise ArithmeticError("Hypergeometric tail computation did not produce a finite log probability.")
        a, b, c, d = k, n - k, K - k, N - K - n + k
        denominator = b * c
        odds = (a * d) / denominator if denominator else None
        odds_status = "finite" if denominator else "infinite" if a * d else "undefined"
        rows.append({**base, "N": N, "n": n, "K": K, "k": k,
                     "background_genes": sorted(gene_set), "candidate_genes": hits,
                     "expected_overlap": n * K / N, "fold_enrichment": (k * N) / (n * K),
                     "odds_ratio": odds, "odds_ratio_status": odds_status,
                     "table": [[a, b], [c, d]], "p_value": math.exp(log_p),
                     "log_p_value": log_p, "minus_log10_p": -log_p / math.log(10)})
    log_q = adjust_log_pvalues([row["log_p_value"] for row in rows], params["adjustment"])
    for row, value in zip(rows, log_q):
        row.update({"q_value": math.exp(value), "log_q_value": value,
                    "minus_log10_q": -value / math.log(10),
                    "passes_fdr": value <= math.log(params["alpha"]),
                    "family_size": len(rows)})
    rows.sort(key=lambda row: (row["log_q_value"], row["log_p_value"], row["ontology"], row["term_id"]))
    candidate_rows = [
        {"gene_id": gene, "in_analysis": gene in candidates,
         "annotation_status": "ANNOTATED" if gene in annotated else "UNANNOTATED_IN_SELECTED_SOURCE",
         "annotations": memberships[gene]} for gene in sorted(mapped_candidates)]
    mapping_audit.update({
        "candidate_input_count": len(payload["candidate_genes"]),
        "background_input_count": len(payload["background_genes"]),
        "candidate_unique_input_count": len(raw_candidates), "background_unique_input_count": len(raw_background),
        "candidate_duplicate_count": candidate_duplicates, "background_duplicate_count": background_duplicates,
        "mapped_candidate_count": len(mapped_candidates), "mapped_background_count": len(mapped_background),
        "unannotated_candidate_genes": unannotated_candidates,
        "unannotated_background_genes": unannotated_background,
        "annotation_genes_outside_tested_background": sorted(annotated - mapped_background),
    })
    result = {
        "schema": "oryvia.functional_evidence.v1", "version": VERSION,
        "status": "COMPLETE" if rows else "NO_ELIGIBLE_CANDIDATES" if not n else "NO_ELIGIBLE_TERMS",
        "term_rows": rows, "candidate_annotation_rows": candidate_rows,
        "excluded_terms": excluded_terms, "mapping_audit": mapping_audit,
        "annotation_audit": annotation_audit, "annotation_metadata": meta,
        "candidate_provenance": copy.deepcopy(payload.get("candidate_provenance")),
        "background": {"scope": params["background_scope"], "N": N, "n": n,
                       "genes": sorted(background), "candidate_genes": sorted(candidates),
                       "provenance": background_provenance},
        "parameters": {**params, "family_size": len(rows),
                       "family_definition": "All eligible supplied terms across selected ontologies, including zero-overlap terms.",
                       "alternative": "greater", "test": "hypergeometric_overrepresentation",
                       "counting_unit": "unique_gene",
                       "parameter_sources": {
                           "alpha": "User reporting level; default 0.05. It does not select genes or tune the model.",
                           "term_size_limits": "Fixed before testing; sizes measured within the chosen background.",
                           "background": "User-supplied tested genes, resolved with the same mapping as candidates.",
                           "adjustment": "BH (1995) or BY (2001); no fit to observed significance.",
                           "annotated_tested": "Explicit optional restriction to genes annotated in selected source/ontologies.",
                       }},
        "interpretation": {
            "evidence_type": "Functional over-representation conditional on the supplied selection and annotation.",
            "null": "All sets of n genes from the eligible background are equally likely under the membership null.",
            "multiplicity": "BH assumes independent or PRDS-compatible tests; BY supports arbitrary dependence with valid marginal p-values.",
            "gwas_context": "LD-linked interval genes and unequal gene selection probabilities can violate the gene-sampling null; interval-aware or matched-background validation is separate.",
            "unannotated_genes": "No positive membership in the selected annotation source; this is not evidence that a gene lacks the biological function.",
            "annotation_scope": "Membership is used as supplied; GO ancestor propagation and cross-species inference are not performed.",
            "posterior_effect_ranking_changed": False, "causal_inference": False,
            "cell_cycle_phase_inference": False, "cell_cycle_interpretation": "A supplied cell-cycle pathway is a functional label, not a measured cell phase.",
        },
        "formulas": copy.deepcopy(FORMULAS), "references": copy.deepcopy(REFERENCES),
        "source_summary": {"input_sha256": source_sha, "input_unchanged": True,
                           "annotation_sha256": input_digest({k: payload[k] for k in
                               ("gene_sets", "gmt_text", "annotation_rows", "annotation_metadata") if k in payload}),
                           "background_sha256": input_digest(payload["background_genes"]),
                           "candidate_sha256": input_digest(payload["candidate_genes"]),
                           "mapping_sha256": input_digest(payload.get("id_mapping")),
                           "config_sha256": input_digest(params), "scipy_version": scipy.__version__,
                           "network_used": False},
    }
    if input_digest(payload) != source_sha:
        raise RuntimeError("Input was unexpectedly modified.")
    input_digest(result)
    return result
