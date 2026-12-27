import numpy as np
import pandas as pd
import re
import base_inputs as base

def process_features(d):
    def number(c):
        s = base.exact_number(base.series(d, c)).astype(float)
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
def prediction_inputs(d):
    rawx=base.features(d)
    cols=[c for c in rawx if c.startswith(('原始__','工艺__','扩充__')) or c in ('路线_NiB','路线_NiP','路线_CNT')]
    x=rawx[cols].copy()
    x=pd.concat([x,process_features(d)],axis=1)
    for c in ['激光聚焦','未活化明确','有机胺表面处理_明确','基底厚度_um']:
        x['补充__'+c]=base.exact_number(base.series(d,c)).astype(float)
    substrate=base.series(d,'基底').fillna('').astype(str)
    no_derivative=substrate.str.contains('不含羧基衍生基|无羧基衍生基',regex=True)
    yes_derivative=substrate.str.contains('羧基衍生基',regex=False)&~no_derivative
    x['补充__PI含羧基衍生基']=np.where(no_derivative,0.,np.where(yes_derivative,1.,np.nan))
    # Features/IDs never include source, record id, labels, summaries, post-plating measurements or OOF scores.
    if x.columns.duplicated().any():raise ValueError('重复特征列')
    x=x.replace([np.inf,-np.inf],np.nan).astype(float)
    x.index=d['记录ID'].astype(str).to_numpy()
    return x
ACTIVATION = 'activation'

BATH = 'bath'

BOTH = 'both'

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
