"""Step-specific chemical descriptors. Input values are observed before plating."""
import re

import numpy as np
import pandas as pd


CLASSES = {
    '无溶剂预处理': '无', '丙酮': '酮', '甲乙酮（2-丁酮）': '酮',
    '甲苯': '芳烃', '苯': '芳烃', 'N,N-二甲基甲酰胺': '酰胺', '异丙醇': '醇',
}
NUMBER = r'(\d+(?:\.\d+)?)\s*'


def quantity(clause, unit):
    match = re.search(NUMBER + unit, clause, re.I)
    return float(match.group(1)) if match else np.nan


def extract_solvent_koh(data, index):
    if list(data['记录ID'].astype(str)) != list(index):
        raise ValueError('输入记录和模型索引未对齐')
    features, evidence = [], []
    for _, row in data.iterrows():
        text = str(row.get('前处理', ''))
        name = row.get('溶剂预处理名称')
        family = CLASSES.get(name)
        duration = row.get('溶剂预处理时间_min', np.nan) if pd.notna(name) else np.nan
        clause = next((s for s in re.split('[;；。]', text)
                       if 'KOH' in s and '潜像' not in s
                       and ('mol/L' in s or '开环' in s)), '')
        concentration = quantity(clause, 'mol/L') if clause else np.nan
        if clause and pd.isna(concentration):
            concentration = row.get('前处理KOH_molL', np.nan)
        temp = quantity(clause, '(?:℃|°C)')
        minutes = quantity(clause, 'min')
        # The bundled data identify these two KOH steps by concentration only;
        # their structured bounds describe this same step, even without a point value.
        bounded = clause.strip() in {'KOH开环', '5mol/L KOH'}
        def bounds(point, lower_key, upper_key):
            if pd.notna(point):
                return point, 0.
            lo = row.get(lower_key, np.nan) if bounded else np.nan
            hi = row.get(upper_key, np.nan) if bounded else np.nan
            return lo, hi - lo if pd.notna(hi) and pd.notna(lo) and hi >= lo else np.nan
        temp_lo, temp_span = bounds(temp, '前处理温度下限_C', '前处理温度上限_C')
        time_lo, time_span = bounds(minutes, '前处理时间下限_min', '前处理时间上限_min')
        feat = {'溶剂浸渍_min': duration, '碱浴KOH_molL': concentration,
                '碱浴温度下界_C': temp_lo, '碱浴温度区间宽_C': temp_span,
                '碱浴时间下界_min': time_lo, '碱浴时间区间宽_min': time_span}
        for cat in ('酮', '芳烃', '酰胺', '醇'):
            feat['浸渍溶剂_' + cat] = float(family == cat) if family else np.nan
        features.append(feat)
        evidence.append({'记录ID': row['记录ID'], '来源组': row['分组ID'],
                         '溶剂记录': name, '化学类别': family, '碱浴步骤摘录': clause,
                         '镀前步骤原记录': text, '来源URL': row.get('来源URL'), **feat})
    return pd.DataFrame(features, index=index).astype(float), pd.DataFrame(evidence)
