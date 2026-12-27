"""沿用 114 条版本的镀前字段与标签口径。"""
import numpy as np
import pandas as pd

TARGET = '镀上标签_任意镍沉积'

NUMERIC = [
    '镍源_gL原文', '次磷酸盐_gL', '络合剂_gL原文', '镍源_molL原文', '次磷酸盐_molL原文', '络合剂_molL原文',
    'pH下限', 'pH上限', '镀浴温度下限_C', '镀浴温度上限_C', '镀覆时间下限_min', '镀覆时间上限_min',
    '前处理温度_C', '前处理时间_min', '催化剂浓度_pct原文', 'UV剂量_mJ_cm2', '活化浴pH原文',
    '活化热处理温度_C', '活化热处理时间_min'
]

def read_csv(path):
    for enc in ['utf-8-sig', 'gb18030', 'utf-8']:
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            pass
    raise ValueError('CSV编码应为UTF-8或GB18030')

def series(d, c):
    return d[c] if c in d else pd.Series(np.nan, index=d.index)

def exact_number(s):
    # 不从范围、带单位字符串或混合盐浓度中偷偷取第一个数；缺失也不置零。
    t = s.astype('string').str.strip()
    return pd.to_numeric(
        t.where(t.str.fullmatch(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?', na=False)),
        errors='coerce'
    )

def features(d):
    x = pd.DataFrame({c: exact_number(series(d, c)) for c in NUMERIC}, index=d.index)

    # 从镀前描述提取可审核的工艺指示。未写明=未知，不等于没有。
    pret = series(d, '前处理').fillna('').astype(str)
    act = series(d, '活化参数').fillna('').astype(str)
    cat = series(d, '催化剂原文').fillna('').astype(str)
    text = pret + '；' + act + '；' + cat

    patterns = [
        ('KOH处理', r'KOH|氢氧化钾'), ('NaOH处理', r'NaOH|氢氧化钠'),
        ('等离子处理', r'等离子|电浆'), ('Sn敏化', r'SnCl2|Pd/Sn'), ('DMAB还原', r'DMAB|二甲胺硼烷'),
        ('乙二胺活化', r'乙二胺|EDA'), ('Pd_Lys', r'Pd\(Lys'), ('Pd_Arg', r'Pd\(Arg'),
        ('Pd_Ala', r'Pd\(Ala'), ('Pd_Ser', r'Pd\(Ser'), ('Pd_Glu', r'Pd\(Glu'),
        ('Pd乙酰丙酮', r'乙酰丙酮钯'), ('Pd乙酸', r'乙酸钯'), ('Pd氯化物', r'PdCl|氯化钯')
    ]
    for name, pattern in patterns:
        x[name] = np.where(text.str.strip('；').ne(''), text.str.contains(pattern, regex=True).astype(float), np.nan)

    koh = (pret + '；' + act).str.extract(
        r'(?:KOH\s*=\s*|)([0-9]+(?:\.[0-9]+)?)\s*mol\s*/\s*L\s*KOH|KOH\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*mol\s*/\s*L',
        expand=True
    )
    x['KOH_molL明确值'] = pd.to_numeric(koh[0].astype('string').fillna(koh[1].astype('string')), errors='coerce')

    # 镍盐物种必须与浓度一起解释，mol/L和g/L不混用，不进行结晶水未知的换算。
    ni = series(d, '镍源名称原文').fillna('').astype(str)
    for name, pat in [('镍源_硫酸盐', r'硫酸|NiSO4'), ('镍源_氯化物', r'氯|NiCl'), ('镍源_乙酸盐', r'乙酸|醋酸')]:
        x[name] = np.where(ni.ne(''), ni.str.contains(pat, regex=True).astype(float), np.nan)

    # 盐身份冲突的记录不作为已知镍源浓度输入。
    notes = series(d, '参数缺失及口径说明').fillna('').astype(str)
    conflict = notes.str.contains('冲突|矛盾') & notes.str.contains('镍|Ni')
    x.loc[conflict, ['镍源_gL原文', '镍源_molL原文', '镍源_硫酸盐', '镍源_氯化物', '镍源_乙酸盐']] = np.nan

    return x.replace([np.inf, -np.inf], np.nan).astype(float)

_original_features = features

EXTRA_NUMERIC = [
'催化浴Pd_mmolL','催化浴温度_C','催化浴时间_min','PI刻蚀时间_min',
'催化浴温度下限_C','催化浴温度上限_C','催化浴时间下限_min','催化浴时间上限_min',
'前处理时间下限_min','前处理时间上限_min','活化浴NiCl2_molL','活化还原剂_molL',
'活化还原时间_min','前处理KOH_molL','活化涂层干燥温度_C','商业催化液配制_pct',
'前处理温度下限_C','前处理温度上限_C','活化还原温度_C','活化还原浴pH',
'改性温度_C','改性时间_min','粗化NaOH质量_pct','粗化KOH质量_pct',
'粗化EDA质量_pct','粗化甲醇质量_pct','粗化碱_gL','粗化水合肼_gL',
'PI刻蚀温度_C','PI刻蚀浴pH','PI刻蚀浴Mn质量_pct','CNT_gL',
'激光波长_nm','激光功率_W','激光光斑_um','激光功率密度_Wcm2',
'激光扫描速度_ums','附着促进剂_gL','第二镍源_gL原文','活化浴pH原文']

def features(d):
    x = _original_features(d)
    original = x.add_prefix('原始__')
    for c in EXTRA_NUMERIC:
        x[c] = exact_number(series(d,c))
    text = (series(d,'前处理').fillna('').astype(str)+'；'+
            series(d,'活化参数').fillna('').astype(str)+'；'+
            series(d,'催化剂原文').fillna('').astype(str))
    # 明确省略步骤属于镀前输入；绝不读取失败摘要/证据/对照角色。
    for name,pat in [('省略刻蚀',r'省略PI刻蚀|未刻蚀|未经刻蚀'),
                     ('省略活化',r'未活化|未经活化|不活化'),
                     ('省略UV',r'未作UV|未照射UV|UV未照射|不作UV')]:
        x[name] = np.where(text.str.strip('；').ne(''),text.str.contains(pat).astype(float),np.nan)
    # 化学名称的不同排版归一，避免 Pd(II)-Ala2 被当成未知。
    cat=series(d,'催化剂原文').fillna('').astype(str)
    for ligand in ['Lys','Arg','Ala','Ser','Glu','Gly','Cys','His']:
        x['Pd_'+ligand]=np.where(cat.ne(''),cat.str.contains(ligand,case=False,regex=False).astype(float),np.nan)
    # 三态步骤编码：只有明确描述或剂量才判断有/无，其他情况保持未知。
    uv=exact_number(series(d,'UV剂量_mJ_cm2'))
    uv_no=text.str.contains(r'未作UV|未照射UV|UV未照射|不作UV|省略UV',case=False)
    uv_yes=text.str.contains(r'UV照射|UV irradiation|紫外照射',case=False) & ~uv_no
    x['UV步骤明确']=np.where(uv_no,0,np.where(uv.notna(),(uv>0).astype(float),np.where(uv_yes,1,np.nan)))
    act_no=text.str.contains(r'未活化|未经活化|不活化|未进行钯活化|活化剂省略|省略第二活性')
    act_yes=text.str.contains(r'PdCl2|钯络合物|钯活化|DMAB|SnCl2',case=False) & ~act_no
    x['活化步骤明确']=np.where(act_no,0,np.where(act_yes,1,np.nan))
    route=series(d,'沉积体系').fillna('').astype(str)
    for name,pat in [('路线_CNT',r'CNT'),('路线_NiB',r'Ni[-–]?B|镍硼'),('路线_NiP',r'Ni[-–]?P|镍磷')]:
        x[name]=np.where(route.ne(''),route.str.contains(pat,case=False).astype(float),np.nan)
    reducer=series(d,'活化还原剂名称').fillna('').astype(str)
    for name,pat in [('活化还原_DMAB',r'DMAB|二甲胺硼烷'),('活化还原_肼',r'水合肼|hydrazine')]:
        x[name]=np.where(reducer.ne(''),reducer.str.contains(pat,case=False).astype(float),np.nan)
    return pd.concat([x, original, process_features(d), expanded_features(d)],axis=1).replace([np.inf,-np.inf],np.nan).astype(float)

PROCESS_FEATURE_GROUPS = {
    'UV': ['工艺__UV步骤','工艺__UV路线','工艺__UV路线且未照射'],
    'Activation': ['工艺__活化步骤','工艺__SnPd类别','工艺__Pd络合物类别','工艺__Pd盐类别',
        '工艺__Ni活化类别','工艺__商业活化类别','工艺__催化剂净电荷',
        '工艺__催化Pd_mmolL','工艺__活化浴pH'],
    'Route': ['工艺__路线常规描述','工艺__路线图案','工艺__路线激光',
        '工艺__激光波长_nm','工艺__激光功率_W','工艺__激光光斑_um',
        '工艺__激光功率密度_Wcm2','工艺__激光扫描速度_ums','工艺__CNT_gL']}

def process_features(d):
    def text(c): return series(d,c).fillna('').astype(str)
    pret,act,cat,route=(text(c) for c in ['前处理','活化参数','催化剂原文','沉积体系'])
    pre=pret+'；'+act+'；'+cat
    out=pd.DataFrame(index=d.index)
    def binary_column(c): return exact_number(series(d,c)).where(lambda z:z.isin([0,1]))
    def prefer(primary,fallback): return primary.where(primary.notna(),fallback)
    uv_dose=exact_number(series(d,'UV剂量_mJ_cm2'))
    uv_no=pre.str.contains(r'未作UV|未照射UV|UV未照射|不作UV|省略UV|无UV照射|未(?:进行|作|做|经)?紫外照射',case=False)
    uv_yes=pre.str.contains(r'UV照射|紫外照射|UV irradiation',case=False)&~uv_no
    uv_step=pd.Series(np.where(uv_no,0,np.where(uv_dose.notna(),(uv_dose>0).astype(float),np.where(uv_yes,1,np.nan))),index=d.index)
    # 明确字段优先，未报告不当作未执行。
    out['工艺__UV步骤']=prefer(binary_column('UV步骤_明确'),uv_step)
    has_uv=(pre+'；'+route).str.contains(r'UV|紫外',case=False)|uv_dose.notna()
    out['工艺__UV路线']=prefer(binary_column('UV活化路线_明确'),pd.Series(np.where(has_uv,1,np.nan),index=d.index))
    out['工艺__UV路线且未照射']=out['工艺__UV路线']*(1-out['工艺__UV步骤'])
    atext=act+'；'+cat+'；'+text('活化路线_明确')
    no=pre.str.contains(r'未活化|未经活化|不活化|未进行钯活化|活化剂省略|省略活化')
    pats=[r'SnCl|Sn/Pd|Pd/Sn|SnPd',r'Pd\(|\[Pd|Pd络合物|钯络合物|Lys|Arg|Ala|Ser|Glu|Gly|Cys|His|乙酰丙酮钯|乙酸钯',
          r'PdCl|氯化钯|Pd盐',r'Ni纳米|NiCl2离子交换|镍活化|非Pd',r'商业.*活化|商业.*催化|Cataposit|Cerabond|PC-65H|PC-66H']
    hits=[atext.str.contains(v,case=False,regex=True) for v in pats]
    known=pd.concat(hits,axis=1).any(axis=1)
    inferred=pd.Series(np.where(no,0,np.where(known,1,np.nan)),index=d.index)
    out['工艺__活化步骤']=prefer(binary_column('活化步骤_明确'),inferred)
    for name,h in zip(['SnPd','Pd络合物','Pd盐','Ni活化','商业活化'],hits):
        out['工艺__'+name+'类别']=np.where(known,h.astype(float),np.nan)
    # Only parse an explicitly written net charge outside a bracketed complex.
    clean=cat.str.replace('−','-',regex=False).str.replace('＋','+',regex=False)
    charge=clean.str.extract(r'\]\s*([0-9]+)\s*([+-])',expand=True)
    explicit=pd.to_numeric(charge[0],errors='coerce')*charge[1].map({'+':1,'-':-1})
    out['工艺__催化剂净电荷']=prefer(exact_number(series(d,'催化络合物净电荷_明确')),explicit)
    out['工艺__催化Pd_mmolL']=exact_number(series(d,'催化浴Pd_mmolL'))
    out['工艺__活化浴pH']=exact_number(series(d,'活化浴pH原文'))
    rtext=route+'；'+text('沉积路线_明确')
    laser=rtext.str.contains(r'激光|laser',case=False)
    patterned=rtext.str.contains(r'选择性|图案|pattern|selective',case=False)
    generic=rtext.str.contains(r'化学镀|商业浴|electroless|Ni-P',case=False)
    recognized=laser|patterned|generic
    for name,h in [('激光',laser),('图案',patterned),('常规描述',generic&~laser&~patterned)]:
        out['工艺__路线'+name]=np.where(recognized,h.astype(float),np.nan)
    for c in ['激光波长_nm','激光功率_W','激光光斑_um','激光功率密度_Wcm2','激光扫描速度_ums','CNT_gL']:
        out['工艺__'+c]=exact_number(series(d,c))
    expected=sum(PROCESS_FEATURE_GROUPS.values(),[])
    return out.reindex(columns=expected).replace([np.inf,-np.inf],np.nan).astype(float)

EXPANDED_NUMERIC = [
    '催化浴Pd_mmolL','催化浴温度_C','催化浴时间_min','前处理KOH_molL',
    '活化浴NiCl2_molL','活化浴NiSO4_molL','活化还原剂_molL','活化还原剂_gL',
    '活化还原时间_min','活化还原温度_C','基底厚度_um',
    '溶剂预处理时间_min','镀浴CoSO4_molL','镀浴氨水_molL',
    '粗化HNO3_molL','粗化H2SO4_molL','改性PEI_gL','改性多巴胺盐酸盐_gL',
    '改性TrisHCl_molL','改性浴pH','改性时间_min',
]

def expanded_features(d):
    out = pd.DataFrame(index=d.index)
    for c in EXPANDED_NUMERIC:
        out['扩充__'+c] = exact_number(series(d,c))
    # Prefer an explicit Ni ion value only when supplied; never infer hydrate state.
    out['扩充__镍离子_molL'] = exact_number(series(d,'镍离子_molL_标准'))
    pd_flag = exact_number(series(d,'钯活化_本次'))
    out['扩充__Pd活化'] = pd_flag.where(pd_flag.isin([0,1]))
    solvent=series(d,'溶剂预处理名称').fillna('').astype(str).str.strip()
    # Parse only pre-treatment text. No result, source, evidence or target fields.
    pret=series(d,'前处理').fillna('').astype(str)
    solvent_patterns={
        '无溶剂':r'无溶剂预处理|省略溶剂', '丙酮':r'丙酮|acetone',
        '甲乙酮':r'甲乙酮|2-丁酮|methyl ethyl ketone', '甲苯':r'甲苯|toluene',
        '苯':r'^苯$|benzene', 'DMF':r'二甲基甲酰胺|DMF|dimethylformamide',
        '异丙醇':r'异丙醇|isoprop|\bIPA\b', '乙醇':r'乙醇|\bethanol\b',
    }
    recognized=pd.Series(False,index=d.index)
    hits={}
    for name,pat in solvent_patterns.items():
        # Exact solvent column avoids interpreting 苯 inside 甲苯 as a second solvent.
        h=solvent.str.contains(pat,case=False,regex=True)
        if name != '苯':
            h=h | (solvent.eq('') & pret.str.contains(pat,case=False,regex=True))
        hits[name]=h
        recognized=recognized|h
    for name,h in hits.items():
        out['扩充__溶剂_'+name]=np.where(recognized,h.astype(float),np.nan)
    reducer=series(d,'活化还原剂名称').fillna('').astype(str)
    for name,pat in [('KBH4',r'KBH4|硼氢化钾|水素化ホウ素カリウム'),
                     ('NaBH4',r'NaBH4|硼氢化钠'),('DMAB',r'DMAB|二甲胺硼烷')]:
        out['扩充__活化还原_'+name]=np.where(reducer.ne(''),reducer.str.contains(pat,case=False,regex=True).astype(float),np.nan)
    return out.replace([np.inf,-np.inf],np.nan).astype(float)

def apply_label_policy(d, policy='recommended'):
    """Return accepted records plus a complete row-level label/exclusion audit."""
    audit=d.copy()
    raw=pd.to_numeric(series(d,TARGET),errors='coerce')
    selected=raw.copy()
    reason=pd.Series('',index=d.index,dtype=object)
    if policy=='recommended':
        if '本轮建议标签_任意镍沉积' in d:
            # Blank recommendation means unresolved, never silently restore the old label.
            selected=pd.to_numeric(d['本轮建议标签_任意镍沉积'],errors='coerce')
        if '本轮建议纳入训练' in d:
            include=exact_number(d['本轮建议纳入训练'])
            reason.loc[~include.eq(1)]='建议纳入标记非1（0或未知）'
    elif policy!='raw':raise ValueError('label-policy须为recommended或raw')
    invalid=~selected.isin([0,1])
    reason.loc[invalid & reason.eq('')]='所选标签缺失或非0/1'
    audit['原始目标标签']=raw
    audit['训练采用标签']=selected
    audit['标签是否修订']=raw.ne(selected)&raw.notna()&selected.notna()
    audit['标签审核排除原因']=reason
    keep=reason.eq('')
    result=d.loc[keep].copy()
    result[TARGET]=selected.loc[keep].astype(int)
    return result.reset_index(drop=True),audit
