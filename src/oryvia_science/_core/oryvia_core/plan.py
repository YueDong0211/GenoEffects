"""Harness parameter plans: recommended settings with reasons and sources; user values win."""
from __future__ import annotations

import math
from pathlib import Path

SOURCES = {
    'marees2018': 'Marees AT et al. (2018) A tutorial on conducting genome-wide association studies: '
                  'quality control and statistical analysis. Int J Methods Psychiatr Res 27:e1608. doi:10.1002/mpr.1608',
    'price2006': 'Price AL et al. (2006) Principal components analysis corrects for stratification in '
                 'genome-wide association studies. Nat Genet 38:904-909. doi:10.1038/ng1847',
    'bh1995': 'Benjamini Y, Hochberg Y (1995) Controlling the false discovery rate. J R Stat Soc B 57:289-300',
    'patterson2006': 'Patterson N, Price AL, Reich D (2006) Population structure and eigenanalysis. PLoS Genet 2:e190. '
                     'doi:10.1371/journal.pgen.0020190',
    'yang2011': 'Yang J et al. (2011) Genomic inflation factors under polygenic inheritance. Eur J Hum Genet 19:807-812. '
                'doi:10.1038/ejhg.2011.39',
    'devlin1999':'Devlin B, Roeder K (1999) Genomic control for association studies. Biometrics 55:997-1004. '
                  'doi:10.1111/j.0006-341x.1999.00997.x',
    'oryvia_default': 'ORYVIA software default: an empirical setting of this software, not a value taken from a publication.',
    'yu2006': 'Yu J et al. (2006) A unified mixed-model method for association mapping that accounts for multiple levels of '
              'relatedness. Nat Genet 38:203-208. doi:10.1038/ng1702',
}

KINSHIP_PAIR_THRESHOLD = 0.125   # software threshold on mean-diagonal-normalised kinship (not a validated cut-off)
LAMBDA_DIAGNOSTIC_THRESHOLD = 1.1  # Application threshold for reviewing a GLM QQ plot.

LIMITS = {'maf_min': (0.0, 0.5), 'missing_max': (0.0, 1.0), 'sample_missing_max': (0.0, 1.0), 'mac_min': (0, 100000),
          'structure_pcs': (0, 10), 'block_size': (64, 8192)}
WHOLE_NUMBERS = ('structure_pcs', 'block_size', 'mac_min')
DEFAULT_PCS = 3        # used only when no Tracy-Widom profile is available; a software default
MAC_DEFAULT = 10       # minor allele copies; a software default
QC_NOTES = [
    {'id': 'hwe',
     'text': 'No Hardy-Weinberg filter. Inbred lines and selfing crops are far from Hardy-Weinberg proportions by design, '
             'so a deviation there does not indicate a genotyping error; Marees et al. (2018) apply the filter to random-mating samples.',
     'text_zh': '不做 Hardy-Weinberg 平衡过滤。自交系和自花授粉作物本来就偏离 Hardy-Weinberg 比例，偏离不代表分型错误；'
                'Marees 等（2018）只对随机交配群体使用该过滤。',
     'source': 'marees2018'},
    {'id': 'second_pass',
     'text': 'Marees et al. (2018) follow the first-pass 0.2 missing-rate limits with a stricter 0.02 pass. '
             'Set missing_max and sample_missing_max to 0.02 to apply it.',
     'text_zh': 'Marees 等（2018）在第一轮 0.2 缺失率阈值之后再用更严的 0.02 做第二轮；'
                '如需第二轮，把 missing_max 和 sample_missing_max 设为 0.02。',
     'source': 'marees2018'},
]
BLOCK_BUDGET = 256 * 1024 ** 2


def _estimate_markers(card):
    layout = card.get('layout', {})
    if card['format'] in ('vcf', 'plink_bed', 'plink_ped'):
        return None
    if layout.get('orientation') == 'markers_by_samples':
        preview = card.get('preview') or []
        if not preview:
            return None
        row_bytes = sum(len('\t'.join(r)) for r in preview) / len(preview)
        scale = max(1.0, card.get('columns', 1) / max(1, len(preview[0])))
        return int(card['bytes'] / max(1.0, row_bytes * scale))
    return max(0, card.get('columns', 1) - 1)


def _dosage_field_setting(declared, field, user_set):
    """The VCF genotype field the plan uses, with a reason (en, zh) written for that field.

    The reason follows the value after any user choice, so it cannot name a field that is not used.
    """
    en, zh = [], []
    if field == 'DS':
        if user_set:
            en.append('Expected ALT dosages (DS) are used, as chosen by the user.')
            zh.append('使用期望 ALT 剂量（DS），由用户选择。')
        else:
            en.append('The VCF declares only DS, so expected ALT dosages are used.')
            zh.append('该 VCF 只声明了 DS，使用期望 ALT 剂量。')
    elif user_set:
        en.append('Hard-called genotypes (GT, ALT allele copies) are used, as chosen by the user.')
        zh.append('使用硬判型基因型（GT，ALT 等位基因拷贝数），由用户选择。')
    else:
        en.append('Hard-called genotypes (GT, ALT allele copies) are used'
                  + ('; the VCF also declares DS, which can be chosen instead.' if 'DS' in declared else '.'))
        zh.append('使用硬判型基因型（GT，ALT 等位基因拷贝数）' + ('；该 VCF 也声明了 DS，可改用。' if 'DS' in declared else '。'))
    if user_set and field not in declared:
        en.append(f'The VCF header does not declare {field}.')
        zh.append(f'该 VCF 的表头未声明 {field}。')
    return {'value': field, 'reason': ' '.join(en), 'reason_zh': ''.join(zh)}


def plan_gwas(dataset, overrides=None):
    """Return the parameter plan for a two-table GWAS run."""
    overrides = dict(overrides or {})
    model = str(overrides.pop('model', 'GLM')).upper()
    if model not in ('GLM', 'MLM'):
        raise ValueError('model must be GLM (the default) or the mixed linear model (MLM) with kinship.')
    files = {c['role']: c for c in dataset['files']}
    genotype, phenotype = files['genotype'], files['phenotype']
    matched = (dataset.get('sample_match') or {}).get('matched_n') or genotype.get('sample_n') or 0
    if (dataset.get('sample_match') or {}).get('case_folding'):
        matched = dataset['sample_match']['case_insensitive_matched_n']
    markers = _estimate_markers(genotype)
    traits = [t['name'] for t in phenotype.get('traits', [])]
    encoding = genotype.get('encoding') or {}
    block = 2 ** int(math.log2(max(64, BLOCK_BUDGET / max(1, matched * 8 * 6))))
    params = {
        'traits': {'value': traits, 'reason': f'All {len(traits)} numeric phenotype columns.',
                   'reason_zh': f'表型表中全部 {len(traits)} 个数值性状列。', 'source': None},
        'maf_min': {'value': 0.01 if matched >= 100000 else 0.05,
                    'reason': f'{matched} matched samples. Preset for common-variant screening: 0.05 below 100,000 '
                              'samples, 0.01 at or above 100,000. For a low-frequency target, choose a threshold '
                              'with --maf-min and review the observed minor allele count.',
                    'reason_zh': f'匹配样本 {matched} 个。常见变异筛查的预设值为：少于 10 万个样本取 0.05，'
                                 '10 万个及以上取 0.01。研究低频变异时，可自定次要等位基因频率（MAF）阈值，并核对实际计数。',
                    'source': 'marees2018'},
        'missing_max': {'value': 0.2,
                        'reason': 'Markers missing in more than 20% of samples are removed (first-pass threshold).',
                        'reason_zh': '缺失率超过 20% 的标记被剔除（第一轮质控阈值）。', 'source': 'marees2018'},
        'sample_missing_max': {'value': 0.2,
                               'reason': 'Samples missing more than 20% of genotype calls (counted over the markers that pass the '
                                         'marker missing-rate limit) are removed and listed in excluded_samples.tsv (first-pass threshold).',
                               'reason_zh': '基因型缺失率超过 20% 的样本（按通过标记缺失率阈值的标记计算）被剔除，'
                                            '名单写入 excluded_samples.tsv（第一轮质控阈值）。', 'source': 'marees2018'},
        'mac_min': {'value': MAC_DEFAULT,
                    'reason': f'Markers whose minor allele count (MAC) among the samples used is below {MAC_DEFAULT} are not tested: '
                              f'with so few copies (for example fewer than {MAC_DEFAULT // 2} diploid inbred lines homozygous for the minor allele) '
                              'the t test rests on very few observations. Software default, not a published value.',
                    'reason_zh': f'在所用样本中次要等位基因计数（MAC）低于 {MAC_DEFAULT} 的标记不检验：拷贝这么少时'
                                 f'（例如次要等位基因纯合的二倍体自交系少于 {MAC_DEFAULT // 2} 个），t 检验只依赖极少数观测。'
                                 '这是本软件的经验默认值，不是文献值。',
                    'source': 'oryvia_default'},
        'structure_pcs': _structure_setting(dataset, matched) or _default_structure(dataset, matched),
        'block_size': {'value': int(min(8192, block)),
                       'reason': f'Markers per block so one block stays under {BLOCK_BUDGET // 1024 ** 2} MiB for {matched} samples.',
                       'reason_zh': f'按 {matched} 个样本计算，每块标记数使单块内存低于 {BLOCK_BUDGET // 1024 ** 2} MiB。',
                       'source': None},
        'fdr_all_traits': {'value': len(traits) > 1,
                           'reason': (f'{len(traits)} traits: besides the false discovery rate (FDR) within each trait, one Benjamini–Hochberg procedure (BH) '
                                      'family over all traits x markers is reported (q_value_all_traits), for results reported together.')
                                     if len(traits) > 1 else 'One trait: the within-trait family is the whole analysis.',
                           'reason_zh': (f'{len(traits)} 个性状：除每个性状内的错误发现率外，另把全部性状 × 标记作为一个 '
                                         'Benjamini–Hochberg 法（BH）检验族（q_value_all_traits），用于合并汇报的结果。')
                                        if len(traits) > 1 else '只有 1 个性状：性状内的检验族就是整个分析。',
                           'source': 'bh1995'},
    }
    if genotype['format'] == 'vcf':
        # The reason is written after any user choice (below), so it names the field that runs.
        params['dosage_field'] = {'value': 'DS' if (genotype.get('declared_fields') or []) == ['DS'] else 'GT',
                                  'source': None}
    for key, value in overrides.items():
        if key not in params:
            raise ValueError(f'Unknown setting {key!r}.')
        params[key]['default'] = params[key]['value']
        params[key]['value'] = _validated(key, value, traits)
        params[key]['set_by_user'] = True
    if genotype['format'] == 'vcf':
        params['dosage_field'].update(_dosage_field_setting(
            genotype.get('declared_fields') or [], params['dosage_field']['value'],
            bool(params['dosage_field'].get('set_by_user'))))
    recommendation = _model_recommendation(dataset, model)
    plan = {'goal': 'gwas', 'model': model, 'model_reason': _model_reason(model),
            'model_recommendation': recommendation, 'params': params,
            'encoding': {k: encoding.get(k) for k in ('encoding', 'engine_encoding', 'ploidy', 'label', 'label_zh')},
            'input_shape': {'matched_samples': matched, 'markers_estimate': markers, 'traits': len(traits)},
            'sources': {k: SOURCES[k] for k in {p['source'] for p in params.values() if p.get('source')}},
            'multiple_testing': {'method': 'Benjamini–Hochberg procedure (BH) within each trait' + (
                                     '; also over all traits x markers as one family' if params['fdr_all_traits']['value'] else ''),
                                 'family': 'markers of one trait that pass marker QC and give a P value; the family size is '
                                           'recorded in analysis.json',
                                 'all_traits_family': bool(params['fdr_all_traits']['value']),
                                 'source': SOURCES['bh1995']},
            'qc_notes': QC_NOTES,
            'inflation': {'method': 'Genomic inflation factor (median chi-square / 0.4549)', 'source': SOURCES['devlin1999'],
                          'caveat': 'Polygenic signal also raises lambda as sample size grows.', 'caveat_source': SOURCES['yang2011']}}
    if recommendation:
        plan['sources']['yu2006'] = SOURCES['yu2006']
    return plan


def _model_reason(model):
    if model == 'MLM':
        return ('Mixed linear model (MLM): kinship from the genotypes (VanRaden 2008), variance ratio by REML under the null '
                'and fixed for all markers (EMMAX, P3D). Principal components can be used with it.')
    return ('Fixed-effect GLM with the covariates and principal components below and no kinship term. Choose MLM for a '
            'mixed linear model that includes kinship.')


def _model_recommendation(dataset, model):
    """Recommend the mixed model when the profile shows cryptic relatedness. It is never applied silently."""
    kinship = (dataset.get('profile') or {}).get('kinship') or {}
    pairs = kinship.get('pairs_at_or_above_threshold', 0)
    if model != 'GLM' or not pairs:
        return None
    return {'model': 'MLM', 'applied': False, 'source': 'yu2006',
            'reason': (f"{pairs} sample pairs have kinship at or above {KINSHIP_PAIR_THRESHOLD} "
                       '(VanRaden kinship normalised to mean diagonal 1). A fixed-effect model does not absorb this '
                       'relatedness, so test statistics can be inflated; the mixed linear model (MLM) with kinship (Yu et al. 2006) '
                       'accounts for it. The GLM stays the setting until you choose MLM.'),
            'threshold': KINSHIP_PAIR_THRESHOLD, 'threshold_source': 'oryvia_default'}


def inflation_diagnostic(model, traits):
    """Report GLM inflation for review using the prespecified application threshold."""
    if model != 'GLM':
        return None
    high = [r['trait'] for r in traits if r.get('lambda_gc') is not None
            and r['lambda_gc'] > LAMBDA_DIAGNOSTIC_THRESHOLD]
    if not high:
        return None
    return {'statistic': 'lambda_gc', 'traits': high, 'threshold': LAMBDA_DIAGNOSTIC_THRESHOLD,
            'threshold_source': 'oryvia_default', 'doi': '10.1038/ejhg.2011.39',
            'reason': (f"Genomic inflation factor exceeds {LAMBDA_DIAGNOSTIC_THRESHOLD} for: {', '.join(high[:6])}. "
                       'Review the QQ plot, sampling design and observed relatedness. Polygenic effects can '
                       'increase genomic inflation with sample size (Yang et al. 2011).')}


def _structure_setting(dataset, matched):
    """Number of principal components from the Tracy-Widom test, when a profile exists."""
    structure = (dataset.get('profile') or {}).get('structure')
    if not structure:
        return None
    k = int(structure['recommended_components'])
    stats = ', '.join(f"PC{t['component']} TW={t['statistic']:.2f}" for t in structure['tests'][:max(1, k + 1)])
    return {'value': k,
            'reason': (f'{k} eigenvalue(s) of the genotype relationship matrix are significant (Tracy-Widom test, p < 0.01; {stats}). '
                       'Each significant axis of population structure is added as a covariate.') if k else
                      f'No significant axis of population structure (Tracy-Widom test, p < 0.01; {stats}), so no principal components are added.',
            'reason_zh': (f'基因型关系矩阵有 {k} 个特征值显著（Tracy-Widom 检验，p < 0.01；{stats}）。每个显著的群体结构轴作为协变量加入。') if k else
                         f'未检测到显著的群体结构轴（Tracy-Widom 检验，p < 0.01；{stats}），不加入主成分。',
            'source': 'patterson2006', 'evidence': structure}


def _default_structure(dataset, matched):
    """Components when no Tracy-Widom profile could be computed (too few samples or markers, or unreadable)."""
    reason = ((dataset.get('profile') or {}).get('error') or 'no genotype profile was available')
    if matched < 50:
        return {'value': 0,
                'reason': 'Fewer than 50 matched samples: principal components would be unstable, so none are added.',
                'reason_zh': '匹配样本少于 50 个，主成分不稳定，不加入。', 'source': 'oryvia_default'}
    return {'value': DEFAULT_PCS,
            'reason': f'The Tracy-Widom test could not be run ({reason}), so {DEFAULT_PCS} genotype principal components are '
                      'added as covariates. This number is a software default, not a published value; check the '
                      'genomic inflation factor and change it if needed.',
            'reason_zh': f'无法进行 Tracy-Widom 检验（{reason}），因此加入 {DEFAULT_PCS} 个基因型主成分作为协变量。'
                         '该数目是本软件的经验默认值，不是文献值；请查看基因组膨胀系数并按需修改。',
            'source': 'oryvia_default'}


def _validated(key, value, traits):
    if key == 'traits':
        if not isinstance(value, list) or not value or any(v not in traits for v in value):
            raise ValueError('Choose one or more traits from the phenotype file.')
        return value
    if key == 'fdr_all_traits':
        if not isinstance(value, bool):
            raise ValueError('fdr_all_traits must be true or false.')
        return value
    if key == 'dosage_field':
        if value not in ('GT', 'DS'):
            raise ValueError('dosage_field must be GT or DS.')
        return value
    lo, hi = LIMITS[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not lo <= value <= hi:
        raise ValueError(f'{key} must be between {lo} and {hi}.')
    if key in WHOLE_NUMBERS:
        if int(value) != value:
            raise ValueError(f'{key} must be a whole number.')
        return int(value)
    return float(value)


def engine_config(plan, name):
    """Translate a plan into the association engine's settings.

    Settings added after the first release fall back to the engine's neutral values, so a
    saved plan from an earlier version runs exactly as it did then.
    """
    p = {k: v['value'] for k, v in plan['params'].items()}
    encoding = plan.get('encoding') or {}
    return {'name': name, 'model': str(plan.get('model') or 'GLM').upper(), 'mlm_fixed_h': None,
            'encoding': encoding.get('engine_encoding') or 'dosage',
            'ploidy': int(encoding.get('ploidy') or 2), 'maf_min': p['maf_min'], 'missing_max': p['missing_max'],
            'sample_missing_max': p.get('sample_missing_max', 1.0), 'mac_min': p.get('mac_min', 0),
            'fdr_all_traits': bool(p.get('fdr_all_traits', False)), 'dosage_field': p.get('dosage_field', 'GT'),
            'block_size': p['block_size'], 'traits': p['traits'], 'reference_label': 'no_coordinates'}
