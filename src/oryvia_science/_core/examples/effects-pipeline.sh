#!/usr/bin/env bash
# Pass the same analysis options to validation and fitting.
set -euo pipefail

usage() {
    cat <<'USAGE'
Usage: bash effects-pipeline.sh NEW_RESULT_DIR [effects input and analysis options]
  bash effects-pipeline.sh result --request study/scientific_minimal.json
  bash effects-pipeline.sh result --genotypes genotypes.tsv --phenotypes traits.tsv \
    --encoding binary --steps posterior_value,list_risk --min-carriers 3

For a genotyped target trial:
  bash effects-pipeline.sh --project-roster INPUT_DIRECTORY NEW_RESULT.json [--precision] [--direction]
The input directory contains training.tsv, genotypes.tsv, roster.tsv and markers.txt.
--precision reads precision.tsv; --direction reads source_effects.tsv.

Inspect the options with: genoeffects effects --help
Scientific settings go unchanged to both preflight and fit. Use --bundle for a ZIP.
For resumable batches, use genoeffects pipeline run --manifest ... --resume.
USAGE
}
case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    '') usage >&2; exit 64 ;;
esac
if [[ $1 == --project-roster ]]; then
    if (( $# < 3 )); then usage >&2; exit 64; fi
    inputs=$2
    output=$3
    shift 3
    optional=()
    for option in "$@"; do
        case "$option" in
            --precision) optional+=(--historical-precision "$inputs/precision.tsv") ;;
            --direction) optional+=(--source-effects "$inputs/source_effects.tsv") ;;
            *) printf 'Unknown roster option: %s\n' "$option" >&2; exit 64 ;;
        esac
    done
    exec genoeffects effect-transfer project-baseline --training "$inputs/training.tsv" \
        --genotypes "$inputs/genotypes.tsv" --roster "$inputs/roster.tsv" \
        --markers "$inputs/markers.txt" "${optional[@]}" --output "$output"
fi

out=$1
shift
if [[ $# == 0 ]]; then usage >&2; exit 64; fi
if [[ -e "$out" || -L "$out" ]]; then
    printf 'Choose a new result directory: %s\n' "$out" >&2
    exit 1
fi

options=()
archive=()
for option in "$@"; do
    case "$option" in
        --bundle) archive=(--bundle) ;;
        --validate|--list-steps|--output|--output=*|-o|-o?*|-h|--help)
            printf 'Pass the new result directory first; inspect options with genoeffects effects --help.\n' >&2
            exit 64 ;;
        *) options+=("$option") ;;
    esac
done

genoeffects effects "${options[@]}" --validate
status=0
genoeffects effects "${options[@]}" "${archive[@]}" --output "$out" || status=$?
if [[ -f "$out/completion_receipt.json" && -f "$out/output_index.json" ]]; then
    printf 'Status: %s/completion_receipt.json\nFile map: %s/output_index.json\n' "$out" "$out"
fi
exit "$status"
