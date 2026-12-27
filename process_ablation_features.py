"""只读取镀前结构化字段；未知保留NaN，不使用标签、来源或结果文本。"""
import numpy as np
import pandas as pd
import ni_predict_bc as bc

GROUPS = {
    'A1': ['消融__UV已照射'],
    'A2': ['消融__催化Pd_mmolL', '消融__催化Pd明确零'],
    'A3': ['消融__潜像时间_min', '消融__潜像已执行', '消融__刻蚀时间_min', '消融__刻蚀已执行'],
}

def process_features(d):
    def number(c):
        s = bc.base.exact_number(bc.base.series(d, c)).astype(float)
        if (s.notna() & (~np.isfinite(s) | (s < 0))).any():
            raise ValueError(c + ' 包含负值或无穷值，请核对原始数据')
        return s
    def status(s):
        return (s > 0).astype(float).where(s.notna())
    uv = number('核查_UV照射')
    if (~uv.dropna().isin([0, 1])).any():
        raise ValueError('核查_UV照射仅允许0、1、空值')
    dose = number('UV剂量_mJ_cm2')
    conflict = uv.notna() & dose.notna() & uv.ne(status(dose))
    if conflict.any():
        raise ValueError('UV明确状态与剂量矛盾，数据行索引：' + str(d.index[conflict].tolist()))
    uv = uv.combine_first(status(dose))
    pd_conc = number('催化浴Pd_mmolL')
    latent = number('补充__潜像处理时间_min')
    # 普通前处理时间不能自动冒充潜像时间；仅接纳明确的步骤专用列。
    latent = latent.combine_first(number('潜像处理时间_min'))
    etch = number('PI刻蚀时间_min')
    return pd.DataFrame({
        '消融__UV已照射': uv,
        '消融__催化Pd_mmolL': pd_conc,
        '消融__催化Pd明确零': (pd_conc == 0).astype(float).where(pd_conc.notna()),
        '消融__潜像时间_min': latent,
        '消融__潜像已执行': status(latent),
        '消融__刻蚀时间_min': etch,
        '消融__刻蚀已执行': status(etch),
    }, index=d.index)

def feature_sets():
    legacy = ['原始__' + c for c in bc.base._original_features(pd.DataFrame()).columns]
    return {'A0': legacy, **{k: legacy + v for k, v in GROUPS.items()},
            'A4': legacy + sum(GROUPS.values(), [])}
