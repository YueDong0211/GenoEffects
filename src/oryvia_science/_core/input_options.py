"""Validation of matrix input options (missing tokens, orientations, encodings).

Lowest layer: imported by io_tables and pipeline_preflight; imports nothing from the project.
"""

INPUT_OPTION_KEYS = frozenset({'missing_tokens', 'phenotype_orientation',
    'haplotype_orientation', 'hap_encoding', 'categorical_covariates'})


def input_options(value, *, file_roles=None):
    """Check explicit IO declarations without guessing/transposing the data."""
    if not isinstance(value, dict) or set(value) - INPUT_OPTION_KEYS:
        raise ValueError('Unknown input_options fields; accepted: ' + ', '.join(sorted(INPUT_OPTION_KEYS)))
    for key in ('phenotype_orientation', 'haplotype_orientation'):
        if key in value and value[key] not in ('samples_rows', 'samples_columns'):
            raise ValueError(key + ' must be samples_rows or samples_columns')
    if value.get('hap_encoding', 'binary') not in ('binary', 'dosage', 'categorical'):
        raise ValueError('hap_encoding must be binary, dosage, or categorical')
    for key in ('missing_tokens', 'categorical_covariates'):
        if key in value:
            entries = value[key]
            if (not isinstance(entries, list) or any(not isinstance(item, str) for item in entries)
                    or len(set(entries)) != len(entries)):
                raise ValueError(key + ' must be a list of distinct text values')
            if key == 'categorical_covariates' and any(not item.strip() for item in entries):
                raise ValueError('categorical_covariates requires nonempty column names')
    if value.get('categorical_covariates') and file_roles is not None and 'covariates' not in file_roles:
        raise ValueError('categorical_covariates requires a covariates input table')
