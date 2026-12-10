# Functional-evidence inputs

These files contain synthetic identifiers and memberships. They demonstrate file layout and do not represent a biological enrichment result.

1. Replace candidate_genes.tsv with one candidate gene identifier per row.
2. Replace tested_background.tsv with all genes that were eligible for the same selection procedure, including the candidate genes.
3. Supply either gene_sets.gmt or annotation_rows.tsv. GMT contains one term per line: term identifier, description, then tab-separated member genes. The table contains gene_id and term_id, with optional term_name, ontology, evidence_code, qualifier, taxon_id and source_url.
4. Record the organism, taxon, gene identifier namespace, annotation source and release in metadata.json. Record candidate_provenance.source and candidate_provenance.selection_rule for the candidate list, as well as the tested-background source and eligibility rule.
5. Use request_example.json for a complete replayable method-library request.

For identifiers in another namespace, add input_id_namespace and an id_mapping array of source_id/target_id objects to the request payload. Map proteins or isoforms to genes before declaring entity_type as gene. Repeated genes count once. Ambiguous mappings are excluded by default and shown in the audit.

The default background is the full supplied tested-gene set. The optional annotated_tested scope restricts both candidates and background to genes with positive memberships in the selected annotations. No species conversion or GO ancestor propagation occurs automatically.

BH/BY adjustment includes every eligible term, including terms with no candidate overlap. Functional terms support biological interpretation; the analysis leaves phenotype-effect rankings unchanged.




The CLI reads identifier mappings and evidence filters from the JSON payload. The statistical unit is a gene; genes from one LD interval do not represent independent loci.


## Standalone scientific command

The [CLI request](cli_request.json) wraps the same synthetic example in the independent `method_library` request envelope. `request_example.json` remains the inner method-library/API object; the two JSON structures are not interchangeable.

Run the following in the directory containing this README and `cli_request.json`. This works both in the source archive and in a directory written by `genoeffects example --profile full`. Choose a writable destination that does not already exist.

```bash
genoeffects analyze --request cli_request.json --validate
genoeffects analyze --request cli_request.json --output functional-example-result
```

The other TSV/GMT/metadata files are editable format examples. The CLI request currently embeds the same synthetic identifiers and memberships; editing a neighbouring TSV does not silently change the JSON payload. Replace that payload explicitly, preserving candidate/background provenance and annotation version.
