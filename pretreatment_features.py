"""前处理和活化还原的镀前特征。保留原始未知值和结构化零值。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import re

from ni_experiments import FoldPreprocessor, base

ACTIVATION = 'activation'
BATH = 'bath'
BOTH = 'both'
TARGET_RECORDS = ((131, 170), (178, 172), (178, 175), (178, 177))


def chemistry_features(data, original):
    """仅按逐行明确披露的工艺信息生成数值列。"""
    data = data.reset_index(drop=True)

    def text(column):
        return base.series(data, column).astype('string').fillna('').str.strip()

    def number(column):
        value = base.exact_number(text(column)).astype(float)
        return value.where(np.isfinite(value) & value.ge(0))

    recipe = text('活化还原剂名称')
    ascorbate = recipe.str.contains(r'抗坏血酸|ascorbat', case=False, regex=True)
    electrolyzed = recipe.str.contains(r'电解水|electroly[sz]ed water', case=False, regex=True)
    sulfate = recipe.str.contains(r'Na2SO4|硫酸钠|sodium sulfate', case=False, regex=True)
    dmab = recipe.str.contains(r'DMAB|dimethylamine borane|二甲胺硼烷', case=False, regex=True)
    borohydride = recipe.str.contains(r'NaBH4|KBH4|硼氢化|氢化硼|borohydride', case=False, regex=True)
    disclosed = ascorbate | electrolyzed | sulfate | dmab | borohydride
    # 这些列描述所列明的配方，不把未披露的商业浴当成不含某化学品。
    # 已有特征对部分硼氢化物和DMAB做了编码，此处补缺失的配方区别。
    activation = pd.DataFrame({
        '活化配方__列明抗坏血酸盐': ascorbate.astype(float).where(disclosed),
        '活化配方__列明碱性电解水': electrolyzed.astype(float).where(disclosed),
        '活化配方__列明硫酸钠': sulfate.astype(float).where(disclosed),
        '活化配方__列明硫酸钠_molL': base.exact_number(
            recipe.str.extract(r'Na2SO4\s*(\d+(?:\.\d+)?)\s*mol\s*/\s*L',
                               flags=re.IGNORECASE, expand=False)).astype(float).where(sulfate),
    })
    alkali = text('粗化碱名称')
    hydroxide = number('粗化碱_gL')
    naoh = alkali.str.fullmatch(r'(?i:NaOH|氢氧化钠)')
    koh = alkali.str.fullmatch(r'(?i:KOH|氢氧化钾)')
    # 仅提取明确标为前处理浴的点值，禁止拿镀浴或活化浴pH过来填。
    ph_text = text('前处理').str.findall(r'(?i:前处理(?:浴|液)\s*pH\s*[:：=]?\s*(\d+(?:\.\d+)?)(?![\d.])(?!(?:\s*)[~～—–\-至]))')
    ph = pd.to_numeric(ph_text.map(lambda values: values[0] if len(values) == 1 else np.nan),
                       errors='coerce')
    bath = pd.DataFrame({
        '前处理浴__NaOH_gL': hydroxide.where(naoh),
        '前处理浴__KOH_gL': hydroxide.where(koh),
        '前处理浴__pH': ph.where(ph.between(0, 14)),
    })
    activation.index = bath.index = original.index
    return {
        ACTIVATION: original.join(activation),
        BATH: original.join(bath),
        BOTH: original.join(activation).join(bath),
    }


def chemistry_audit(original, corrected, groups):
    """报告字段覆盖和对照输入差异。训练覆盖不足时明确标识。"""
    coverage = []
    for col in corrected.columns.difference(original.columns, sort=False):
        mask = corrected[col].notna()
        coverage.append({'新增特征': col, '已知值记录数': int(mask.sum()),
                         '覆盖来源数': len(set(groups[mask])),
                         '独立来源': ' | '.join(sorted(set(groups[mask])))})
    pairs = []
    for first, second in TARGET_RECORDS:
        a, b = str(first), str(second)
        if a not in original.index or b not in original.index:
            continue
        ia, ib = original.index.get_loc(a), original.index.get_loc(b)
        held = groups[ia]
        if groups[ib] != held:
            raise ValueError('核查记录已变更来源分组')
        train = corrected.iloc[groups != held]
        active = train.notna().any()
        left, right = corrected.loc[a], corrected.loc[b]
        unequal = left.ne(right) & ~(left.isna() & right.isna())
        new_fields = corrected.columns.difference(original.columns)
        changed = new_fields[unequal.reindex(new_fields).to_numpy()]
        left0, right0 = original.loc[a], original.loc[b]
        original_equal = bool((left0.eq(right0) | (left0.isna() & right0.isna())).all())
        pre = FoldPreprocessor('legacy').fit(train.to_numpy(float))
        prepared_left, prepared_right = pre.transform(corrected.loc[[a, b]].to_numpy(float))
        pairs.append({'记录A': a, '记录B': b, '留出来源': held,
                      '基线原始输入相同': original_equal,
                      '新增不同字段和值': ' | '.join(f'{c}: {left[c]} / {right[c]}' for c in changed),
                      '实际折预处理后输入相同': bool(np.array_equal(prepared_left, prepared_right)),
                      '不同字段训练折取值范围': ' | '.join(
                          f'{c}: {train[c].min():g}..{train[c].max():g}' for c in changed if active[c]),
                      '留出来源后训练折仍有观测的不同字段': ' | '.join(c for c in changed if active[c]),
                      '留出来源后训练折全缺失的不同字段': ' | '.join(c for c in changed if not active[c])})
    return coverage, pairs

def pretreatment_features(data, original):
    """Add pretreatment bath fields and explicitly documented substrate/route values."""
    result = chemistry_features(data, original)[BATH]
    pretreatment = base.series(data, '前处理').astype('string').fillna('')
    substrate = base.series(data, '基底').astype('string').fillna('')
    explicit_count = pretreatment.str.extract(r'([0-9]+|单|双|一|两|二|三)次锌置换', expand=False)
    count = pd.to_numeric(explicit_count.replace(
        {'单': '1', '双': '2', '一': '1', '两': '2', '二': '2', '三': '3'},
    ), errors='coerce')
    count = count.mask(pretreatment.str.contains(r'未(?:进行)?锌置换|无锌置换', regex=True), 0)
    coated_wafer = substrate.str.contains(r'(?:硅|Si).*?(?:涂层|膜)|(?:涂层).*?晶圆', case=False, regex=True)
    film = substrate.str.contains(r'薄膜|Kapton|Upilex', case=False, regex=True)
    result['前处理工艺__锌置换次数'] = count.to_numpy(dtype=float, na_value=np.nan)
    result['前处理工艺__晶圆PI涂层'] = np.where(coated_wafer, 1., np.where(film, 0., np.nan))
    return result
