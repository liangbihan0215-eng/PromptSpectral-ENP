r"""
PI镀镍优化实验：新增optimize102固定候选组，保留45/55和25/75基线，比较权重及两种阈值策略。
默认模型集合 modules45；全部候选使用相同样本和外层留来源折。任何增强均不保证性能提升。
数据文件默认使用同目录下的 PI基底镀镍数据(4).csv；按来源分组进行嵌套验证。
运行：python ni_predict_45_55_gated_bayes_modules.py train --data "PI基底镀镍数据(4).csv" --model-set modules45 --device auto
复现旧样本口径使用 --cohort original；扩充口径使用 --cohort expanded。默认输出 results_modules45。
说明：TabICLv2使用冻结官方模型，不在外层测试数据上微调；小型神经网络从头训练。
"""
import os
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")

from pathlib import Path
import argparse, json, re, warnings, inspect, platform
import numpy as np
import pandas as pd
import joblib
from sklearn.base import clone, BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted
from importlib.metadata import version, PackageNotFoundError
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.exceptions import ConvergenceWarning
import sklearn
from sklearn.svm import SVC
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix, precision_score, brier_score_loss, log_loss
)

# 最低召回率是内层选择目标，不是对新实验的保证。
MIN_FAILURE_RECALL = 0.60
MIN_SUCCESS_RECALL = 0.60

# ===== 直接点击 PyCharm 运行时使用的默认配置 =====
# 修改下面的 CSV 文件名，使其与你电脑上的真实文件名一致。
DEFAULT_DATA_PATH = Path(__file__).resolve().parent / 'PI基底镀镍数据.csv'
DEFAULT_OUTPUT_PATH = Path(__file__).resolve().parent / 'results_modules45'
# =================================================

TARGET = '镀上标签_任意镍沉积'
NUMERIC = [
    '镍源_gL原文', '次磷酸盐_gL', '络合剂_gL原文', '镍源_molL原文', '次磷酸盐_molL原文', '络合剂_molL原文',
    'pH下限', 'pH上限', '镀浴温度下限_C', '镀浴温度上限_C', '镀覆时间下限_min', '镀覆时间上限_min',
    '前处理温度_C', '前处理时间_min', '催化剂浓度_pct原文', 'UV剂量_mJ_cm2', '活化浴pH原文',
    '活化热处理温度_C', '活化热处理时间_min'
]
# 不输入：来源/ID、结果摘要、膜厚/电阻/剥离强度、完整成膜/选择性标签、钯吸附测量。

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


PROCESS_INPUT_COLUMNS = ['UV活化路线_明确','UV步骤_明确','活化步骤_明确','活化路线_明确',
                         '催化络合物净电荷_明确','沉积路线_明确']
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


COHORT = 'original'
MODEL_NAMES = None
MODEL_SET = 'new_networks'
BOOTSTRAP_REPEATS = 2000
BOOTSTRAP_SEED = 42
FOUNDATION_DEVICE = 'auto'
FOUNDATION_PATHS = {}
FIT_DIAGNOSTICS = []
OOF_CACHE = {}
FULL_X = None


# Expanded inputs are explicit pre-plating fields only. Unknown is kept as NaN.
EXPANDED_NUMERIC = [
    '催化浴Pd_mmolL','催化浴温度_C','催化浴时间_min','前处理KOH_molL',
    '活化浴NiCl2_molL','活化浴NiSO4_molL','活化还原剂_molL','活化还原剂_gL',
    '活化还原时间_min','活化还原温度_C','基底厚度_um',
    '溶剂预处理时间_min','镀浴CoSO4_molL','镀浴氨水_molL',
    '粗化HNO3_molL','粗化H2SO4_molL','改性PEI_gL','改性多巴胺盐酸盐_gL',
    '改性TrisHCl_molL','改性浴pH','改性时间_min',
]
EXPANDED_TEXT_INPUTS = ['溶剂预处理名称','活化还原剂名称','钯活化_本次','基底形态_本次']
LABEL_POLICY = 'recommended'
SMALL_NETWORK_DIAGNOSTICS = []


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


def expanded_feature_columns():
    return (['原始__'+c for c in _original_features(pd.DataFrame()).columns]
            + list(expanded_features(pd.DataFrame()).columns))


class SmallProcessNetwork(ClassifierMixin, BaseEstimator):
    """Custom small MLP / residual MLP / feature-gated MLP; not an official pretrained model.

    All transforms and class weights are fitted on this training fold only.
    Fixed epochs; no validation/test access or random row-wise early stopping.
    CPU NumPy state_dict storage makes saved models independent of a live GPU.
    """
    def __init__(self, architecture='mlp', width=16, epochs=120, lr=0.003,
                 weight_decay=0.03, dropout=0.15, device='auto', seed=42, input_columns=None):
        self.architecture=architecture
        self.width=width
        self.epochs=epochs
        self.lr=lr
        self.weight_decay=weight_decay
        self.dropout=dropout
        self.device=device
        self.seed=seed
        self.input_columns=input_columns

    def _make_net(self, dim):
        import torch
        nn=torch.nn
        width=self.width
        dropout=self.dropout
        arch=self.architecture
        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                if arch=='cross':
                    self.cross=nn.ModuleList([nn.Linear(dim,1,bias=False) for _ in range(2)])
                    self.cross_bias=nn.ParameterList([nn.Parameter(torch.zeros(dim)) for _ in range(2)])
                if arch=='rbf':
                    self.centers=nn.Parameter(torch.randn(8,dim)*0.1)
                    self.log_scale=nn.Parameter(torch.zeros(8))
                    self.rbf_head=nn.Linear(8,1)
                if arch=='gated':
                    self.gate=nn.Sequential(nn.Linear(dim,8),nn.Tanh(),nn.Linear(8,dim),nn.Sigmoid())
                self.stem=nn.Sequential(nn.Linear(dim,width),nn.ReLU(),nn.Dropout(dropout))
                if arch=='residual':
                    self.blocks=nn.ModuleList([
                        nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width),nn.ReLU(),
                                      nn.Dropout(dropout),nn.Linear(width,width)) for _ in range(2)])
                self.head=nn.Sequential(nn.Linear(width,8),nn.ReLU(),nn.Dropout(dropout),nn.Linear(8,1))
            def forward(self,z):
                if arch=='rbf':
                    dist=(z[:,None,:]-self.centers[None,:,:]).square().mean(dim=2)
                    return self.rbf_head(torch.exp(-dist*torch.exp(self.log_scale.clamp(-4,4)))).flatten()
                if arch=='cross':
                    z0=z
                    for layer,bias in zip(self.cross,self.cross_bias):
                        z=z+z0*layer(z)+bias
                if arch=='gated':
                    z=z*self.gate(z)
                h=self.stem(z)
                if arch=='residual':
                    for block in self.blocks:
                        h=h+0.5*block(h)
                return self.head(h).flatten()
        return Net()

    def fit(self, X, y):
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError('新增小型网络需要PyTorch；安装后重试，或选expanded_classic。') from exc
        if self.architecture not in ('mlp','residual','gated','cross','rbf'):
            raise ValueError('architecture须为mlp/residual/gated')
        if self.epochs<1 or self.width<1 or not 0<=self.dropout<1:
            raise ValueError('epochs/width必须为正，dropout须在[0,1)')
        yy=np.asarray(y,dtype=int)
        if set(np.unique(yy))!={0,1}:
            raise ValueError('SmallProcessNetwork需要0和1两类；单类折由fit_safe处理')
        columns=expanded_feature_columns() if self.input_columns is None else list(self.input_columns)
        missing=set(columns)-set(X.columns)
        if missing:raise ValueError('缺少生成后的扩充特征列: '+','.join(sorted(missing)))
        self.input_columns_=columns
        self.preprocess_=Pipeline([
            ('impute',SimpleImputer(strategy='median',keep_empty_features=True,add_indicator=True)),
            ('scale',StandardScaler())])
        z=self.preprocess_.fit_transform(X[columns])
        # Selection is unsupervised and training-fold-only; constant/all-empty columns drop.
        self.variable_mask_=np.std(z,axis=0)>1e-8
        if not self.variable_mask_.any():
            raise ValueError('当前训练折所有候选输入均为常量或缺失，无法训练网络')
        z=np.clip(z[:,self.variable_mask_],-10,10).astype(np.float32)
        dev='cuda' if self.device=='auto' and torch.cuda.is_available() else ('cpu' if self.device=='auto' else self.device)
        if dev=='cuda' and not torch.cuda.is_available():
            raise RuntimeError('请求CUDA但不可用；可使用--device cpu')
        if dev not in ('cpu','cuda'):raise ValueError('不支持的设备')
        counts=np.bincount(yy,minlength=2)
        self.class_weights_=len(yy)/(2*counts)
        old_threads=torch.get_num_threads()
        try:
            if dev=='cpu':torch.set_num_threads(1)
            devices=[torch.cuda.current_device()] if dev=='cuda' else []
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(self.seed)
                net=self._make_net(z.shape[1]).to(dev)
                self.parameter_count_=sum(p.numel() for p in net.parameters())
                opt=torch.optim.AdamW(net.parameters(),lr=self.lr,weight_decay=self.weight_decay)
                tensor=torch.as_tensor(z,device=dev)
                target=torch.as_tensor(yy,dtype=torch.float32,device=dev)
                weights=torch.as_tensor(self.class_weights_[yy],dtype=torch.float32,device=dev)
                self.training_loss_=[]
                for _ in range(self.epochs):
                    net.train();opt.zero_grad(set_to_none=True)
                    logits=net(tensor)
                    loss=(weights*torch.nn.functional.binary_cross_entropy_with_logits(logits,target,reduction='none')).mean()
                    if not torch.isfinite(loss):raise RuntimeError('小型网络损失出现非有限值')
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(),1.0)
                    opt.step()
                    self.training_loss_.append(float(loss.detach().cpu()))
                self.weights_={k:v.detach().cpu().numpy().copy() for k,v in net.state_dict().items()}
                self.device_used_=dev
        finally:
            if dev=='cpu':torch.set_num_threads(old_threads)
        self.classes_=np.array([0,1])
        self.n_features_in_=len(X.columns)
        self.effective_features_=int(z.shape[1])
        return self

    def predict_proba(self,X):
        import torch
        check_is_fitted(self,'weights_')
        if len(X)==0:return np.empty((0,2))
        z=self.preprocess_.transform(X[self.input_columns_])[:,self.variable_mask_]
        z=np.clip(z,-10,10).astype(np.float32)
        old_threads=torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            # Inference on CPU permits loading a GPU-trained artifact on a CPU-only PC.
            with torch.random.fork_rng(devices=[]):
                net=self._make_net(z.shape[1])
                net.load_state_dict({k:torch.from_numpy(v.copy()) for k,v in self.weights_.items()})
                net.eval()
                with torch.no_grad():
                    p=torch.sigmoid(net(torch.from_numpy(z))).numpy()
        finally:
            torch.set_num_threads(old_threads)
        return np.column_stack([1-p,p])

    def predict(self,X):
        return (self.predict_proba(X)[:,1]>=0.5).astype(int)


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


class FrozenFoundationClassifier(ClassifierMixin, BaseEstimator):
    """官方预训练权重 + 当前训练折上下文；从不执行梯度训练。

    序列化仅保存训练上下文/配置，重新加载时重建官方模型，避免GPU对象pickle。
    权重需保留在官方缓存或指定路径；不会将权重嵌入joblib。
    """
    def __init__(self, backend='tabicl', device='auto', model_path=None):
        self.backend = backend
        self.device = device
        self.model_path = model_path

    def _make_backend(self):
        path = self.model_path
        if path and not Path(path).is_file():
            raise FileNotFoundError('预训练权重文件不存在: '+str(path))
        try:
            if self.backend == 'tabicl':
                from tabicl import TabICLClassifier
                return TabICLClassifier(
                    checkpoint_version='tabicl-classifier-v2-20260212.ckpt',
                    device=None if self.device == 'auto' else self.device,
                    model_path=path, random_state=42)
            if self.backend in ('tabpfn2', 'tabpfn25', 'tabpfn3', 'tabpfn35'):
                from tabpfn import TabPFNClassifier
                from tabpfn.constants import ModelVersion
                attr = {'tabpfn2':'V2','tabpfn25':'V2_5','tabpfn3':'V3','tabpfn35':'V3_5'}[self.backend]
                if not hasattr(ModelVersion, attr):
                    raise RuntimeError('已安装TabPFN不支持'+attr+'，请 pip install -U tabpfn')
                kwargs = dict(device=self.device, random_state=42)
                if path:
                    kwargs['model_path'] = path
                return TabPFNClassifier.create_default_for_version(getattr(ModelVersion, attr), **kwargs)
            if self.backend == 'tabfm':
                from tabfm import TabFMClassifier, tabfm_v1_0_0_pytorch
                if path:
                    raise ValueError('TabFM使用官方缓存加载；不支持--tabfm-path')
                return TabFMClassifier(model=tabfm_v1_0_0_pytorch.load())
            if self.backend in ('tabdpt', 'tabdpt13'):
                if self.backend == 'tabdpt13' and not version('tabdpt').startswith('1.3.'):
                    raise RuntimeError('TabDPT v1.3必须安装 tabdpt==1.3.*，不自动替换版本')
                from tabdpt import TabDPTClassifier
                return TabDPTClassifier(
                    device=None if self.device == 'auto' else self.device,
                    model_weight_path=path, compile=False)
        except ImportError as exc:
            raise RuntimeError('缺少基础模型依赖；运行 pip install -U tabicl tabpfn tabfm[pytorch] "tabdpt==1.3.*" torch') from exc
        raise ValueError('未知基础模型: '+self.backend)

    def fit(self, X, y):
        raw_X = np.asarray(X, dtype=float)
        if raw_X.ndim != 2:
            raise ValueError('基础模型输入须为二维表格')
        self.n_features_in_ = raw_X.shape[1]
        # 仅按当前训练折确定可用列；不查看外层测试值。
        # 后端的mean填补无法处理全空列，预测时沿用同一列掩码。
        self.observed_columns_ = ~np.isnan(raw_X).all(axis=0)
        self.dropped_empty_columns_ = np.flatnonzero(~self.observed_columns_).tolist()
        if not self.observed_columns_.any():
            raise ValueError('当前训练折所有输入列均缺失，无法训练基础模型')
        self.context_X_ = raw_X[:, self.observed_columns_].copy()
        # TabFM 1.0.1入口拒绝NaN：仅以当前训练折拟合中位数。
        self.imputer_ = None
        if self.backend == 'tabfm':
            self.imputer_ = SimpleImputer(strategy='median', keep_empty_features=True)
            self.context_X_ = self.imputer_.fit_transform(self.context_X_)
        self.context_y_ = np.asarray(y, dtype=int).copy()
        self.classes_ = np.unique(self.context_y_)
        if len(self.classes_) != 2:
            raise ValueError('基础模型训练上下文须包含两类；单类折由fit_safe处理')
        self.backend_ = self._make_backend()
        # TabDPT.fit可能返回None，不能把返回值赋给backend_。
        self.backend_.fit(self.context_X_, self.context_y_)
        return self

    def predict_proba(self, X):
        check_is_fitted(self, 'context_X_')
        if not hasattr(self, 'backend_'):
            self.backend_ = self._make_backend()
            self.backend_.fit(self.context_X_, self.context_y_)
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError('预测特征数与训练特征数不一致')
        # 兼容修复前保存的基础模型bundle。
        mask = getattr(self, 'observed_columns_', np.ones(self.n_features_in_, dtype=bool))
        X = X[:, mask]
        if getattr(self, "imputer_", None) is not None:
            X = self.imputer_.transform(X)
        if self.backend in ('tabdpt', 'tabdpt13'):
            p = self.backend_.ensemble_predict_proba(X, seed=42)
            backend_classes = self.classes_
        else:
            p = self.backend_.predict_proba(X)
            backend_classes = np.asarray(self.backend_.classes_)
        p = np.asarray(p, dtype=float)
        p = p[:, [list(backend_classes).index(c) for c in self.classes_]]
        if p.shape != (len(X), len(self.classes_)) or not np.isfinite(p).all():
            raise ValueError('基础模型返回了无效分数')
        return p

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop('backend_', None)
        return state


class WeightedFusionClassifier(ClassifierMixin, BaseEstimator):
    """两个已定义管线的未校准分数加权；权重由外部内层验证选择。"""
    def __init__(self, svc, tabicl, svc_weight=0.5):
        self.svc = svc
        self.tabicl = tabicl
        self.svc_weight = svc_weight

    def fit(self, X, y):
        if not 0 <= self.svc_weight <= 1:
            raise ValueError('融合权重须在0到1之间')
        self.svc_ = fit_safe(self.svc, X, y)
        self.tabicl_ = fit_safe(self.tabicl, X, y)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        check_is_fitted(self, ['svc_', 'tabicl_'])
        s = self.svc_weight * score1(self.svc_, X) + (1-self.svc_weight) * score1(self.tabicl_, X)
        return np.column_stack([1-s, s])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# 仅允许镀前字段；禁止来源URL、结果摘要、证据、ID或标签进入特征。
TEXT_COLUMNS = ('基底','沉积体系','前处理','活化参数','催化剂原文','商业镀液')
TEXT_MODEL = 'BAAI/bge-m3'
NETWORK_EPOCHS = 120
TEXT_ENCODER_CACHE = {}
TEXT_VECTOR_CACHE = {}
ARCHITECTURE_DIAGNOSTICS = []


def add_model_context(x, d):
    x=x.copy()
    for c in TEXT_COLUMNS:
        x['文本__'+c]=series(d,c).fillna('').astype(str).str.replace(r'\s+',' ',regex=True).str.strip()
    # 只用于训练时组内配对，不是输入特征。
    x['配对__来源']=series(d,'分组ID').fillna('').astype(str)
    return x


def numeric_ranges(x):
    return {c:(float(x[c].min()),float(x[c].max())) for c in x
            if pd.api.types.is_numeric_dtype(x[c]) and x[c].notna().any()}


class CatBoostMixedClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, depth=2, iterations=150, l2_leaf_reg=10):
        self.depth=depth
        self.iterations=iterations
        self.l2_leaf_reg=l2_leaf_reg

    def _table(self, X):
        frame=X.reindex(columns=self.columns_).copy()
        for c in self.cat_columns_:
            frame[c]=frame[c].fillna('__UNKNOWN__').astype(str).replace('', '__UNKNOWN__')
        for c in frame.columns:
            if c not in self.cat_columns_:
                frame[c]=pd.to_numeric(frame[c],errors='coerce').astype(float)
        return frame

    def fit(self, X, y):
        try:
            from catboost import CatBoostClassifier
        except ImportError as e:
            raise RuntimeError('CatBoost候选需要 pip install catboost') from e
        self.columns_=[c for c in X if c.startswith('原始__') or c.startswith('文本__')]
        self.cat_columns_=[c for c in self.columns_ if c.startswith('文本__')]
        self.model_=CatBoostClassifier(depth=self.depth,iterations=self.iterations,
            learning_rate=0.03,l2_leaf_reg=self.l2_leaf_reg,auto_class_weights='Balanced',
            loss_function='Logloss',nan_mode='Min',random_seed=42,
            thread_count=1,verbose=False,allow_writing_files=False,task_type='CPU')
        self.model_.fit(self._table(X),np.asarray(y),cat_features=self.cat_columns_)
        self.classes_=np.asarray(self.model_.classes_)
        return self

    def predict_proba(self, X):
        check_is_fitted(self,'model_')
        return self.model_.predict_proba(self._table(X))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X),axis=1)]


class FrozenTextFeatures(BaseEstimator):
    """冻结多语言编码；只在本训练折拟合PCA、插补和缩放。"""
    def __init__(self, model_name='BAAI/bge-m3', n_components=8, device='cpu'):
        self.model_name=model_name
        self.n_components=n_components
        self.device=device

    def _encode(self, X):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise RuntimeError('文本路线需要 pip install sentence-transformers') from e
        key=(self.model_name,self.device)
        if key not in TEXT_ENCODER_CACHE:
            encoder=SentenceTransformer(self.model_name,device=self.device)
            encoder.eval()
            for parameter in encoder.parameters():
                parameter.requires_grad_(False)
            TEXT_ENCODER_CACHE[key]=encoder
        texts=['；'.join(c+'='+str(row.get('文本__'+c,'')) for c in TEXT_COLUMNS)
               for _,row in X.iterrows()]
        missing=list(dict.fromkeys(t for t in texts if (key,t) not in TEXT_VECTOR_CACHE))
        if missing:
            vectors=TEXT_ENCODER_CACHE[key].encode(missing,batch_size=8,
                normalize_embeddings=True,show_progress_bar=False,convert_to_numpy=True)
            for t,v in zip(missing,vectors):
                TEXT_VECTOR_CACHE[(key,t)]=np.asarray(v,dtype=float)
        return np.stack([TEXT_VECTOR_CACHE[(key,t)] for t in texts])

    def fit(self, X, y=None):
        from sklearn.decomposition import PCA
        self.numeric_columns_=[c for c in X if c.startswith('原始__')]
        self.numeric_=Pipeline([('impute',SimpleImputer(strategy='median',keep_empty_features=True,add_indicator=True)),('scale',StandardScaler())])
        self.numeric_.fit(X[self.numeric_columns_])
        vectors=self._encode(X)
        k=max(1,min(self.n_components,len(X)-1,vectors.shape[1]))
        self.pca_=PCA(n_components=k,svd_solver='full',random_state=42).fit(vectors)
        self.text_scale_=StandardScaler().fit(self.pca_.transform(vectors))
        return self

    def transform(self, X):
        check_is_fitted(self,'pca_')
        a=self.numeric_.transform(X[self.numeric_columns_])
        b=self.text_scale_.transform(self.pca_.transform(self._encode(X)))
        return np.column_stack([a,b])

    def fit_transform(self, X, y=None, **kwargs):
        return self.fit(X,y).transform(X)


class TinyFocalPairClassifier(ClassifierMixin, BaseEstimator):
    """数值->训练折PCA(最多8维)->16->8共享Tanh->单条分类logit。

    加权Focal/BCE分类 + 同来源异类Margin Ranking损失；不跨测试折配对。
    仅保存CPU numpy权重，预测/序列化不携带GPU网络对象。
    """
    def __init__(self, epochs=120, gamma=2.0, pair_weight=0.0, device='cpu', seed=42):
        self.epochs=epochs
        self.gamma=gamma
        self.pair_weight=pair_weight
        self.device=device
        self.seed=seed

    def fit(self, X, y):
        try:
            import torch
        except ImportError as e:
            raise RuntimeError('Focal/成对网络需要 pip install torch') from e
        from sklearn.decomposition import PCA
        torch.manual_seed(self.seed)
        self.numeric_columns_=[c for c in X if c.startswith('原始__')]
        self.preprocess_=Pipeline([('impute',SimpleImputer(strategy='median',keep_empty_features=True,add_indicator=True)),('scale',StandardScaler())])
        z=self.preprocess_.fit_transform(X[self.numeric_columns_])
        self.pca_=PCA(n_components=max(1,min(8,len(X)-1,z.shape[1])),svd_solver='full').fit(z)
        z=self.pca_.transform(z).astype(np.float32)
        device='cuda' if self.device=='auto' and torch.cuda.is_available() else ('cpu' if self.device=='auto' else self.device)
        if device=='cuda' and not torch.cuda.is_available():
            raise RuntimeError('指定cuda但当前PyTorch没有可用CUDA设备')
        net=torch.nn.Sequential(torch.nn.Linear(z.shape[1],16),torch.nn.Tanh(),
             torch.nn.Linear(16,8),torch.nn.Tanh(),torch.nn.Linear(8,1)).to(device)
        optimizer=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.03)
        labels=np.asarray(y,dtype=int)
        groups=X['配对__来源'].astype(str).to_numpy()
        positive=[];negative=[];pair_weights=[]
        if self.pair_weight>0:
            for group in np.unique(groups):
                pos=np.flatnonzero((groups==group)&(labels==1))
                neg=np.flatnonzero((groups==group)&(labels==0))
                for a in pos:
                    for b in neg:
                        positive.append(a);negative.append(b);pair_weights.append(1.0/(len(pos)*len(neg)))
        self.pair_count_=len(positive)
        self.training_group_count_=len(np.unique(groups))
        self.ranking_used_=self.pair_count_>0 and self.pair_weight>0
        tensor=torch.as_tensor(z,device=device)
        target=torch.as_tensor(labels,dtype=torch.float32,device=device)
        counts=np.bincount(labels,minlength=2)
        alpha=torch.as_tensor(len(labels)/(2*np.maximum(counts,1)),dtype=torch.float32,device=device)
        pos_idx=torch.as_tensor(positive,dtype=torch.long,device=device)
        neg_idx=torch.as_tensor(negative,dtype=torch.long,device=device)
        pair_weights=torch.as_tensor(pair_weights,dtype=torch.float32,device=device)
        self.training_loss_=[]
        # 固定epoch，不按测试集早停；结构/候选选择在外部内层验证。
        for _ in range(self.epochs):
            net.train();optimizer.zero_grad()
            logits=net(tensor).flatten()
            bce=torch.nn.functional.binary_cross_entropy_with_logits(logits,target,reduction='none')
            pt=torch.exp(-bce)
            loss=(alpha[target.long()]*(1-pt).pow(self.gamma)*bce).mean()
            if self.ranking_used_:
                ranking=(torch.relu(.5-(logits[pos_idx]-logits[neg_idx]))*pair_weights).sum()/pair_weights.sum()
                loss=loss+self.pair_weight*ranking
            if not torch.isfinite(loss):
                raise RuntimeError('网络损失非有限值')
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.0);optimizer.step()
            self.training_loss_.append(float(loss.detach().cpu()))
        self.layer_weights_=[(net[i].weight.detach().cpu().numpy().copy(),net[i].bias.detach().cpu().numpy().copy()) for i in (0,2,4)]
        self.classes_=np.array([0,1]);self.n_features_in_=X.shape[1]
        return self

    def predict_proba(self, X):
        check_is_fitted(self,'layer_weights_')
        z=self.pca_.transform(self.preprocess_.transform(X[self.numeric_columns_]))
        for i,(weight,bias) in enumerate(self.layer_weights_):
            z=z@weight.T+bias
            if i<2:z=np.tanh(z)
        p=1/(1+np.exp(-np.clip(z.ravel(),-30,30)))
        return np.column_stack([1-p,p])

    def predict(self, X):
        return (self.predict_proba(X)[:,1]>=.5).astype(int)


class SmallTabNetClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, epochs=120, device='cpu'):
        self.epochs=epochs
        self.device=device

    def fit(self, X, y):
        try:
            from pytorch_tabnet.tab_model import TabNetClassifier
            import torch
        except ImportError as e:
            raise RuntimeError('TabNet候选需要 pip install pytorch-tabnet torch') from e
        self.columns_=[c for c in X if c.startswith('原始__')]
        self.preprocess_=Pipeline([('impute',SimpleImputer(strategy='median',keep_empty_features=True,add_indicator=True)),('scale',StandardScaler())])
        z=self.preprocess_.fit_transform(X[self.columns_]).astype(np.float32)
        device='cuda' if self.device=='auto' and torch.cuda.is_available() else ('cpu' if self.device=='auto' else self.device)
        self.model_=TabNetClassifier(n_d=4,n_a=4,n_steps=2,gamma=1.3,lambda_sparse=.01,
             optimizer_params={'lr':.01,'weight_decay':.03},seed=42,verbose=0,device_name=device)
        self.model_.fit(z,np.asarray(y,dtype=int),weights=1,max_epochs=self.epochs,
             patience=0,batch_size=max(2,len(z)),virtual_batch_size=8,drop_last=False,num_workers=0)
        self.classes_=np.array([0,1]);return self

    def predict_proba(self, X):
        check_is_fitted(self,'model_')
        return self.model_.predict_proba(self.preprocess_.transform(X[self.columns_]).astype(np.float32))

    def predict(self, X):
        return (self.predict_proba(X)[:,1]>=.5).astype(int)


class GroupPlattClassifier(ClassifierMixin, BaseEstimator):
    """校准器仅使用本训练集留来源OOF分数；外层测试来源从不参与。"""
    def __init__(self, estimator, C=1.0):
        self.estimator=estimator
        self.C=C

    def fit(self, X, y):
        groups=X['配对__来源'].to_numpy()
        if len(np.unique(groups))<2 or len(np.unique(y))<2:
            raise ValueError('来源折外校准需要至少两个训练来源和两种标签')
        _, scores=group_oof(self.estimator,X,np.asarray(y),groups)
        self.calibrator_=LogisticRegression(C=self.C,max_iter=1000,random_state=42)
        self.calibrator_.fit(self._logits(scores),y)
        self.model_=fit_safe(self.estimator,X,y)
        self.classes_=np.array([0,1])
        return self

    @staticmethod
    def _logits(scores):
        p=np.clip(np.asarray(scores),1e-6,1-1e-6)
        return np.log(p/(1-p)).reshape(-1,1)

    def predict_proba(self, X):
        check_is_fitted(self,'model_')
        return self.calibrator_.predict_proba(self._logits(score1(self.model_,X)))

    def predict(self, X):
        return (self.predict_proba(X)[:,1]>=.5).astype(int)



def training_weight_vector(X, y, mode='none', failure_multiplier=1.5):
    """Create weights from the current training fold only; source IDs are never features."""
    y=np.asarray(y, dtype=int)
    if mode not in ('none','source','cost','source_cost'):
        raise ValueError('weight mode must be none/source/cost/source_cost')
    if failure_multiplier < 1:
        raise ValueError('failure_multiplier must be >= 1')
    if mode == 'none':
        return np.ones(len(y), dtype=float)
    w=np.ones(len(y),dtype=float)
    if mode in ('source','source_cost'):
        if '配对__来源' not in X:
            raise ValueError('来源均衡需要训练折中的配对__来源列')
        groups=X['配对__来源'].astype(str)
        if groups.isna().any() or groups.str.strip().eq('').any():
            raise ValueError('来源分组含空值，不能执行来源均衡')
        w=1/groups.map(groups.value_counts()).to_numpy(dtype=float)
    # Preserve the original weighting convention: equal total mass per class,
    # then optionally multiply the failed-plating (label 0) class by its cost.
    for label in (0,1):
        mask=y==label
        if not mask.any():
            raise ValueError('Training weight module needs both classes')
        w[mask]/=w[mask].sum()
    if mode in ('cost','source_cost'):
        w[y==0]*=failure_multiplier
    w*=len(y)/w.sum()
    return w


class TrainingWeight45Classifier(ClassifierMixin, BaseEstimator):
    """Fold-local source/class weighting; source ID is used for weights, never as a feature."""
    def __init__(self, estimator, mode='source', failure_multiplier=1.5):
        self.estimator=estimator
        self.mode=mode
        self.failure_multiplier=failure_multiplier

    def fit(self, X, y):
        y=np.asarray(y, dtype=int)
        if self.mode not in ('source','cost','source_cost'):
            raise ValueError('Unknown training-weight mode')
        if self.failure_multiplier<1:
            raise ValueError('failure_multiplier must be >= 1')
        w=training_weight_vector(X,y,self.mode,self.failure_multiplier)
        self.training_weights_=w.copy()
        self.model_=clone(self.estimator)
        self.model_.set_params(model__class_weight=None)
        self.model_.fit(X,y,model__sample_weight=w)
        self.classes_=np.array([0,1]);return self

    def predict_proba(self,X):
        check_is_fitted(self,'model_')
        return self.model_.predict_proba(X)

    def predict(self,X):
        return (self.predict_proba(X)[:,1]>=.5).astype(int)


class ShrinkCalibration45Classifier(GroupPlattClassifier):
    """Group-cross-fitted scalar Platt; fixed 50% shrink toward original fusion."""
    def __init__(self,estimator,C=1.0,shrink=.5,threshold_objective='macro_f1'):
        self.estimator=estimator
        self.C=C
        self.shrink=shrink
        self.threshold_objective=threshold_objective

    def fit(self,X,y):
        if not 0<=self.shrink<=1:raise ValueError('shrink must be in [0,1]')
        if X['配对__来源'].nunique()<2:
            self.model_=fit_safe(self.estimator,X,y)
            self.classes_=np.array([0,1]);self.use_calibration_=False
            return self
        super().fit(X,y)
        self.use_calibration_=bool(self.calibrator_.coef_[0,0]>0)
        return self

    def predict_proba(self,X):
        check_is_fitted(self,'model_')
        raw=score1(self.model_,X)
        if self.use_calibration_:
            calibrated=self.calibrator_.predict_proba(self._logits(raw))[:,1]
            score=(1-self.shrink)*raw+self.shrink*calibrated
        else:score=raw
        return np.column_stack([1-score,score])


class MultiScoreFusionClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, estimators, weights, fusion_space='score', threshold_objective='legacy'):
        self.estimators=estimators
        self.weights=weights
        self.fusion_space=fusion_space
        self.threshold_objective=threshold_objective

    def fit(self, X, y):
        weights=np.asarray(self.weights,float)
        if len(weights)!=len(self.estimators) or (weights<0).any() or not np.isclose(weights.sum(),1):
            raise ValueError('融合权重须非负且总和为1')
        if self.fusion_space not in ('score','logit'):
            raise ValueError('融合空间必须为score或logit')
        if self.threshold_objective not in ('legacy','macro_f1','recall60_macro_f1'):
            raise ValueError('未知阈值目标')
        self.models_=[fit_safe(est,X,y) for est in self.estimators]
        self.classes_=np.array([0,1]);return self

    def combine_scores(self, scores):
        if self.fusion_space=='logit':
            from scipy.special import expit
            # Clip before log: protects exact 0/1 and avoids infinite logits.
            logits=[np.log(np.clip(np.asarray(p,float),1e-6,1-1e-6))-
                    np.log1p(-np.clip(np.asarray(p,float),1e-6,1-1e-6)) for p in scores]
            return expit(sum(w*z for w,z in zip(self.weights,logits)))
        return sum(w*np.asarray(p,float) for w,p in zip(self.weights,scores))

    def predict_proba(self, X):
        check_is_fitted(self,'models_')
        s=self.combine_scores([score1(est,X) for est in self.models_])
        return np.column_stack([1-s,s])

    def predict(self, X):
        return (self.predict_proba(X)[:,1]>=.5).astype(int)




class AnchoredResidual45Classifier(ClassifierMixin, BaseEstimator):
    """训练来源OOF残差修正；强L2约束使模型接近原45/55 logit融合。"""
    def __init__(self, logistic, tabicl, l2=1.0,
                 threshold_objective='macro_f1'):
        self.logistic=logistic
        self.tabicl=tabicl
        self.l2=l2
        self.threshold_objective=threshold_objective

    @staticmethod
    def inputs(a,b):
        a=np.clip(np.asarray(a,float),1e-6,1-1e-6)
        b=np.clip(np.asarray(b,float),1e-6,1-1e-6)
        za=np.log(a)-np.log1p(-a)
        zb=np.log(b)-np.log1p(-b)
        anchor=.45*za+.55*zb
        # 有界分歧特征；不读取来源ID、真实标签或镀后字段作为输入。
        z=np.column_stack([np.ones(len(a)),a-b,np.abs(a-b)])
        return anchor,z

    def fit(self,X,y):
        from scipy.optimize import minimize
        from scipy.special import expit
        y=np.asarray(y,int)
        if self.l2<=0: raise ValueError('l2须为正数')
        groups=X['配对__来源'].to_numpy()
        a=group_oof(self.logistic,X,y,groups)[1]
        b=group_oof(self.tabicl,X,y,groups)[1]
        anchor,z=self.inputs(a,b)
        def objective(beta):
            logits=anchor+z@beta
            loss=np.mean(np.logaddexp(0,logits)-y*logits)
            grad=z.T@(expit(logits)-y)/len(y)
            return loss+.5*self.l2*np.dot(beta,beta),grad+self.l2*beta
        result=minimize(objective,np.zeros(z.shape[1]),jac=True,method='L-BFGS-B')
        if not result.success: raise RuntimeError('残差修正未收敛: '+str(result.message))
        self.correction_=result.x
        self.models_=[fit_safe(self.logistic,X,y),fit_safe(self.tabicl,X,y)]
        self.classes_=np.array([0,1])
        return self

    def predict_proba(self,X):
        from scipy.special import expit
        check_is_fitted(self,'models_')
        anchor,z=self.inputs(*[score1(m,X) for m in self.models_])
        p=expit(anchor+z@self.correction_)
        return np.column_stack([1-p,p])

    def predict(self,X):
        return (self.predict_proba(X)[:,1]>=.5).astype(int)


class BayesianShrinkage45Classifier(ClassifierMixin, BaseEstimator):
    """Shrink a source-OOF calibrated correction toward the untouched 45/55 score.

    The shrink factor is n_sources / (n_sources + prior_strength), where n_sources
    counts independent source groups rather than rows. This is an empirical-Bayes-
    inspired regularizer, not a fully specified Bayesian posterior or a guarantee of
    calibrated probabilities. Calibration is fitted only on training-fold source-OOF
    predictions; the held-out outer source never enters the calibrator.
    """
    def __init__(self, estimator, prior_strength=8.0, calibrator_C=0.1,
                 threshold_objective='recall60_macro_f1'):
        self.estimator=estimator
        self.prior_strength=prior_strength
        self.calibrator_C=calibrator_C
        self.threshold_objective=threshold_objective

    @staticmethod
    def _logits(scores):
        p=np.clip(np.asarray(scores,dtype=float),1e-6,1-1e-6)
        return (np.log(p)-np.log1p(-p)).reshape(-1,1)

    def fit(self, X, y):
        y=np.asarray(y,dtype=int)
        if self.prior_strength<0:
            raise ValueError('prior_strength must be non-negative')
        groups=X['配对__来源'].astype(str).to_numpy()
        self.n_sources_=int(len(np.unique(groups)))
        self.model_=fit_safe(self.estimator,X,y)
        self.classes_=np.array([0,1])
        self.use_calibration_=False
        self.shrinkage_=0.0
        if self.n_sources_<2 or len(np.unique(y))<2:
            return self
        _, oof_scores=group_oof(self.estimator,X,y,groups)
        self.calibrator_=LogisticRegression(C=self.calibrator_C,max_iter=1500,random_state=42)
        self.calibrator_.fit(self._logits(oof_scores),y)
        # A reversed calibration slope is not trusted; fall back to the raw baseline.
        self.use_calibration_=bool(self.calibrator_.coef_[0,0]>0)
        self.shrinkage_=float(self.n_sources_/(self.n_sources_+self.prior_strength)) if self.use_calibration_ else 0.0
        self.oof_training_rows_=tuple(X.index)
        self.oof_training_groups_=tuple(np.unique(groups))
        return self

    def predict_proba(self, X):
        check_is_fitted(self,'model_')
        raw=np.clip(score1(self.model_,X),1e-6,1-1e-6)
        if self.use_calibration_:
            calibrated=self.calibrator_.predict_proba(self._logits(raw))[:,1]
            score=raw+self.shrinkage_*(calibrated-raw)
        else:
            score=raw
        score=np.clip(score,1e-6,1-1e-6)
        return np.column_stack([1-score,score])

    def predict(self, X):
        return (self.predict_proba(X)[:,1]>=.5).astype(int)


class ConfidenceGatedResidual45Classifier(ClassifierMixin, BaseEstimator):
    """45/55 anchor + confidence/disagreement-gated residual with optional shrinkage.

    Both base scores used to learn the residual are leave-one-source-out OOF scores
    within the current training fold. The residual prior is centered at zero, so a
    zero correction exactly recovers the 45/55 logit anchor. When enabled, source-count
    shrinkage multiplies the correction by G/(G+prior_strength). The source column is
    used only for cross-fitting/weights and is never a predictive input.
    """
    def __init__(self, logistic, tabicl, residual_l2=2.0, gate_l2=1.0,
                 gate_prior=0.25, shrinkage=True, prior_strength=8.0,
                 weight_mode='none', failure_multiplier=1.5, use_gate=True,
                 threshold_objective='recall60_macro_f1'):
        self.logistic=logistic
        self.tabicl=tabicl
        self.residual_l2=residual_l2
        self.gate_l2=gate_l2
        self.gate_prior=gate_prior
        self.shrinkage=shrinkage
        self.prior_strength=prior_strength
        self.weight_mode=weight_mode
        self.failure_multiplier=failure_multiplier
        self.use_gate=use_gate
        self.threshold_objective=threshold_objective

    @staticmethod
    def _logits(p):
        p=np.clip(np.asarray(p,dtype=float),1e-6,1-1e-6)
        return np.log(p)-np.log1p(-p)

    @classmethod
    def _design(cls, a, b):
        a=np.clip(np.asarray(a,dtype=float),1e-6,1-1e-6)
        b=np.clip(np.asarray(b,dtype=float),1e-6,1-1e-6)
        za=cls._logits(a); zb=cls._logits(b)
        anchor=.45*za+.55*zb
        p_anchor=1/(1+np.exp(-np.clip(anchor,-30,30)))
        confidence=np.abs(2*p_anchor-1)
        disagreement=np.abs(a-b)
        # Bounded residual basis. Regularization keeps this low-dimensional correction
        # close to zero when the small number of failed examples provides weak evidence.
        z_res=np.column_stack([np.ones(len(a)),a-b,disagreement])
        # Gate explicitly sees confidence and model disagreement, but not labels/IDs.
        z_gate=np.column_stack([np.ones(len(a)),confidence,disagreement,confidence*disagreement])
        return anchor,z_res,z_gate

    def fit(self, X, y):
        from scipy.optimize import minimize
        from scipy.special import expit
        y=np.asarray(y,dtype=int)
        if self.residual_l2<=0 or self.gate_l2<=0:
            raise ValueError('residual_l2 and gate_l2 must be positive')
        if not 0<self.gate_prior<1:
            raise ValueError('gate_prior must be strictly between 0 and 1')
        if self.prior_strength<0:
            raise ValueError('prior_strength must be non-negative')
        if self.weight_mode not in ('none','source','cost','source_cost'):
            raise ValueError('weight_mode must be none/source/cost/source_cost')
        groups=X['配对__来源'].astype(str).to_numpy()
        if len(np.unique(groups))<2:
            raise ValueError('confidence-gated residual needs at least two training sources')
        if len(np.unique(y))<2:
            self.models_=[fit_safe(self.logistic,X,y),fit_safe(self.tabicl,X,y)]
            self.residual_coef_=np.zeros(3,dtype=float)
            self.gate_coef_=np.zeros(4,dtype=float)
            self.shrinkage_=0.0
            self.n_sources_=int(len(np.unique(groups)))
            self.meta_training_rows_=tuple(X.index)
            self.meta_training_groups_=tuple(np.unique(groups))
            self.oof_base_scores_=np.zeros((len(y),2),dtype=float)
            self.optimization_success_=False
            self.classes_=np.array([0,1])
            return self
        # OOF base scores ensure no row's own label was used to create its meta-features.
        a=group_oof(self.logistic,X,y,groups)[1]
        b=group_oof(self.tabicl,X,y,groups)[1]
        anchor,z_res,z_gate=self._design(a,b)
        if self.shrinkage:
            self.shrinkage_=float(len(np.unique(groups))/(len(np.unique(groups))+self.prior_strength))
        else:
            self.shrinkage_=1.0
        if self.weight_mode=='none':
            sample_weight=np.ones(len(y),dtype=float)
        else:
            sample_weight=training_weight_vector(X,y,self.weight_mode,self.failure_multiplier)
        sample_weight=sample_weight/np.sum(sample_weight)
        prior_logit=float(np.log(self.gate_prior/(1-self.gate_prior)))
        n_res=z_res.shape[1]; n_gate=z_gate.shape[1]

        def objective(theta):
            beta=theta[:n_res]
            gamma=theta[n_res:]
            if self.use_gate:
                gate=expit(prior_logit+z_gate@gamma)
            else:
                gate=np.ones(len(y),dtype=float)
            delta=z_res@beta
            logits=anchor+self.shrinkage_*gate*delta
            prob=expit(np.clip(logits,-30,30))
            loss=np.sum(sample_weight*(np.logaddexp(0,logits)-y*logits))
            loss+=.5*self.residual_l2*np.dot(beta,beta)
            if self.use_gate:
                loss+=.5*self.gate_l2*np.dot(gamma,gamma)
            dlogit=sample_weight*(prob-y)
            grad_beta=self.shrinkage_*z_res.T@(dlogit*gate)+self.residual_l2*beta
            if self.use_gate:
                grad_gate=dlogit*self.shrinkage_*delta*gate*(1-gate)
                grad_gamma=z_gate.T@grad_gate+self.gate_l2*gamma
                grad=np.concatenate([grad_beta,grad_gamma])
            else:
                grad=np.concatenate([grad_beta,np.zeros(n_gate,dtype=float)])
            return float(loss),grad

        initial=np.zeros(n_res+n_gate,dtype=float)
        result=minimize(objective,initial,jac=True,method='L-BFGS-B',options={'maxiter':500,'ftol':1e-10})
        if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
            raise RuntimeError('confidence-gated residual optimization produced non-finite parameters: '+str(result.message))
        self.residual_coef_=result.x[:n_res]
        self.gate_coef_=result.x[n_res:]
        self.optimization_success_=bool(result.success)
        self.n_sources_=int(len(np.unique(groups)))
        self.meta_training_rows_=tuple(X.index)
        self.meta_training_groups_=tuple(np.unique(groups))
        self.oof_base_scores_=np.column_stack([a,b])
        self.models_=[fit_safe(self.logistic,X,y),fit_safe(self.tabicl,X,y)]
        self.classes_=np.array([0,1])
        return self

    def predict_proba(self, X):
        from scipy.special import expit
        check_is_fitted(self,'models_')
        a,b=[score1(m,X) for m in self.models_]
        anchor,z_res,z_gate=self._design(a,b)
        if self.use_gate:
            prior_logit=float(np.log(self.gate_prior/(1-self.gate_prior)))
            gate=expit(prior_logit+z_gate@self.gate_coef_)
        else:
            gate=np.ones(len(X),dtype=float)
        logits=anchor+self.shrinkage_*gate*(z_res@self.residual_coef_)
        score=expit(np.clip(logits,-30,30))
        return np.column_stack([1-score,score])

    def predict(self, X):
        return (self.predict_proba(X)[:,1]>=.5).astype(int)


class HardLabelStudentCore(ClassifierMixin, BaseEstimator):
    """The original distillation experiment's linear or 8-unit tanh student core.

    Only columns prefixed 原始__ are used. `soft` is supplied only by the nested
    distillation wrapper; hard-label models use y alone. Preprocessing is fit per fold.
    """
    def __init__(self, kind='logistic', reg=0.1, balanced=False):
        self.kind=kind
        self.reg=reg
        self.balanced=balanced

    def fit(self, X, y, soft=None, alpha=1.0):
        from scipy.optimize import minimize
        from scipy.special import expit
        y=np.asarray(y,dtype=float)
        if self.kind not in ('logistic','mlp'):
            raise ValueError('student kind must be logistic or mlp')
        if self.reg<=0 or not 0<=alpha<=1:
            raise ValueError('student reg must be positive and alpha in [0,1]')
        self.columns_=[c for c in X.columns if c.startswith('原始__')]
        if not self.columns_:
            raise ValueError('student requires original feature columns prefixed 原始__')
        self.imputer_=SimpleImputer(strategy='median',keep_empty_features=True,add_indicator=True)
        self.scaler_=StandardScaler()
        z=self.scaler_.fit_transform(self.imputer_.fit_transform(X[self.columns_]))
        self.classes_=np.array([0,1])
        if len(np.unique(y))<2:
            self.constant_=float(y[0])
            self.coef_=None
            self.n_parameters_=0
            self.converged_=True
            return self
        y_soft=y if soft is None else np.clip(np.asarray(soft,dtype=float),0,1)
        if len(y_soft)!=len(y):
            raise ValueError('soft target length does not match training rows')
        w=np.ones(len(y),dtype=float)
        if self.balanced:
            counts=np.bincount(y.astype(int),minlength=2)
            w=len(y)/(2*np.maximum(counts[y.astype(int)],1))
        a=alpha*w+1-alpha
        b=alpha*w*y+(1-alpha)*y_soft
        d=z.shape[1]
        if self.kind=='logistic':
            init=np.zeros(d+1,dtype=float)
            def objective(v):
                logits=z@v[:d]+v[d]
                r=(a*expit(logits)-b)/len(y)
                loss=np.mean(a*np.logaddexp(0,logits)-b*logits)+self.reg/2*np.dot(v[:d],v[:d])
                return float(loss),np.r_[z.T@r+self.reg*v[:d],r.sum()]
        else:
            h=8
            rng=np.random.default_rng(42)
            init=np.r_[rng.normal(0,1/np.sqrt(max(d,1)),d*h),np.zeros(h),
                       rng.normal(0,1/np.sqrt(h),h),0.]
            def objective(v):
                W=v[:d*h].reshape(d,h)
                c=v[d*h:d*h+h]
                u=v[d*h+h:-1]
                H=np.tanh(z@W+c)
                logits=H@u+v[-1]
                r=(a*expit(logits)-b)/len(y)
                delta=r[:,None]*u*(1-H*H)
                loss=np.mean(a*np.logaddexp(0,logits)-b*logits)+self.reg/2*((W*W).sum()+(u*u).sum())
                grad=np.r_[(z.T@delta+self.reg*W).ravel(),delta.sum(axis=0),H.T@r+self.reg*u,r.sum()]
                return float(loss),grad
        result=minimize(objective,init,jac=True,method='L-BFGS-B',options={'maxiter':1500,'gtol':1e-6,'ftol':1e-10})
        if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
            raise RuntimeError('student optimizer returned non-finite parameters: '+str(result.message))
        self.coef_=result.x
        self.n_parameters_=len(init)
        self.converged_=bool(result.success)
        self.optimization_message_=str(result.message)
        return self

    def predict_proba(self, X):
        from scipy.special import expit
        check_is_fitted(self,'classes_')
        if getattr(self,'constant_',None) is not None:
            p=np.full(len(X),self.constant_,dtype=float)
            return np.column_stack([1-p,p])
        z=self.scaler_.transform(self.imputer_.transform(X[self.columns_]))
        d=z.shape[1]; v=self.coef_
        if self.kind=='logistic':
            logits=z@v[:d]+v[d]
        else:
            h=8
            W=v[:d*h].reshape(d,h)
            c=v[d*h:d*h+h]
            u=v[d*h+h:-1]
            logits=np.tanh(z@W+c)@u+v[-1]
        p=expit(np.clip(logits,-30,30))
        return np.column_stack([1-p,p])

    def predict(self, X):
        return (self.predict_proba(X)[:,1]>=.5).astype(int)


class NestedStudentClassifier(ClassifierMixin, BaseEstimator):
    """Nested source-CV student tuning; optional soft labels are teacher source-OOF scores.

    For each inner validation source, teacher soft targets for student training rows are
    regenerated using only that inner training subset. This mirrors the prior distillation
    experiment's no-leakage protocol. It is intentionally computationally expensive.
    """
    def __init__(self, kind='logistic', distilled=False, teacher=None,
                 reg_grid=(0.01,0.1,1.0), balanced_grid=(False,True),
                 alpha_grid=(0.25,0.5,0.75), threshold_objective='recall60_macro_f1'):
        self.kind=kind
        self.distilled=distilled
        self.teacher=teacher
        self.reg_grid=reg_grid
        self.balanced_grid=balanced_grid
        self.alpha_grid=alpha_grid
        self.threshold_objective=threshold_objective

    @staticmethod
    def _macro_threshold(y, scores):
        table=threshold_table(y,scores)
        rows=table.to_dict('records')
        if not rows:return 0.5
        return float(max((r['宏平均F1'],r['平衡准确率'],-r['LogLoss'],r['准确率'],
                          -abs(r['阈值']-.5),r['阈值']) for r in rows)[-1])

    def fit(self, X, y):
        from sklearn.model_selection import LeaveOneGroupOut
        y=np.asarray(y,dtype=int)
        groups=X['配对__来源'].astype(str).to_numpy()
        if self.kind not in ('logistic','mlp'):
            raise ValueError('student kind must be logistic or mlp')
        if self.distilled and self.teacher is None:
            raise ValueError('distilled student requires a teacher estimator')
        if len(np.unique(groups))<2 or len(np.unique(y))<2:
            reg=float(self.reg_grid[1] if len(self.reg_grid)>1 else self.reg_grid[0])
            balanced=True if True in self.balanced_grid else bool(self.balanced_grid[0])
            alpha=float(self.alpha_grid[1] if self.distilled and len(self.alpha_grid)>1 else (self.alpha_grid[0] if self.distilled else 1.0))
            soft=group_oof(self.teacher,X,y,groups)[1] if self.distilled and len(np.unique(groups))>=2 and len(np.unique(y))>=2 else None
            self.model_=HardLabelStudentCore(self.kind,reg,balanced).fit(X,y,soft=soft,alpha=alpha)
            self.best_params_={'reg':reg,'balanced':balanced,'alpha':alpha}
            self.inner_threshold_=0.5
            self.inner_rank_=None
            self.classes_=np.array([0,1])
            return self
        inner=list(LeaveOneGroupOut().split(X,y,groups))
        soft_cache={}
        if self.distilled:
            # The teacher for each inner student's training subset excludes the validation source.
            for itr,iva in inner:
                key=tuple(itr)
                soft_cache[key]=group_oof(self.teacher,X.iloc[itr],y[itr],groups[itr])[1]
        alphas=tuple(self.alpha_grid) if self.distilled else (1.0,)
        trials=[]; failures=[]
        for reg in self.reg_grid:
            for balanced in self.balanced_grid:
                for alpha in alphas:
                    oof=np.zeros(len(y),dtype=float)
                    try:
                        for itr,iva in inner:
                            soft=soft_cache[tuple(itr)] if self.distilled else None
                            core=HardLabelStudentCore(self.kind,float(reg),bool(balanced))
                            core.fit(X.iloc[itr],y[itr],soft=soft,alpha=float(alpha))
                            oof[iva]=core.predict_proba(X.iloc[iva])[:,1]
                        cut=self._macro_threshold(y,oof)
                        m=metrics(y,(oof>=cut).astype(int),oof)
                        rank=(m['宏平均F1'],m['平衡准确率'],-m['LogLoss'])
                        trials.append((rank,float(reg),bool(balanced),float(alpha),float(cut)))
                    except (RuntimeError,ValueError,FloatingPointError) as exc:
                        failures.append({'reg':float(reg),'balanced':bool(balanced),'alpha':float(alpha),'error':str(exc)})
        if not trials:
            raise RuntimeError('all nested student hyperparameter trials failed: '+str(failures[:3]))
        rank,reg,balanced,alpha,cut=max(trials,key=lambda q:(q[0],q[1],q[2],q[3],q[4]))
        soft_all=group_oof(self.teacher,X,y,groups)[1] if self.distilled else None
        self.model_=HardLabelStudentCore(self.kind,reg,balanced).fit(X,y,soft=soft_all,alpha=alpha)
        self.best_params_={'reg':reg,'balanced':balanced,'alpha':alpha}
        self.inner_threshold_=cut
        self.inner_rank_=rank
        self.tuning_failures_=failures
        self.n_sources_=int(len(np.unique(groups)))
        self.meta_training_rows_=tuple(X.index)
        self.meta_training_groups_=tuple(np.unique(groups))
        self.classes_=np.array([0,1])
        return self

    def predict_proba(self, X):
        check_is_fitted(self,'model_')
        return self.model_.predict_proba(X)

    def predict(self, X):
        return (self.predict_proba(X)[:,1]>=.5).astype(int)


class GroupAdaptiveFusionClassifier(ClassifierMixin, BaseEstimator):
    """在本训练折的留来源OOF上学习门控或Stacking；来源列仅用于切折。

    Gating: w(x)=sigmoid(logit(.25)+z(x)@beta)，L2惩罚使其收缩至25/75。
    Stacking: 两基模型logit分数送入强正则Logistic(C=.1)。
    两种方法均重训全训练折基模型后预测新来源；不使用拟合内预测训练元模型。
    """
    def __init__(self, svc, tabicl, mode='gating', C=.1, gate_l2=.1,
                 failure_multiplier=1.0):
        self.svc=svc
        self.tabicl=tabicl
        self.mode=mode
        self.C=C
        self.gate_l2=gate_l2
        self.failure_multiplier=failure_multiplier

    @staticmethod
    def _logits(p):
        p=np.clip(p,1e-5,1-1e-5)
        return np.log(p/(1-p))

    def fit(self, X, y):
        from scipy.optimize import minimize
        from scipy.special import expit
        y=np.asarray(y,int)
        if self.mode not in ('gating','stacking'):
            raise ValueError('未知元学习模式')
        if self.failure_multiplier<1 or self.gate_l2<=0:
            raise ValueError('代价倍率须>=1，门控正则须>0')
        groups=X['配对__来源'].to_numpy()
        if len(np.unique(groups))<2:
            raise ValueError('门控/Stacking需要至少两个训练来源')
        a=group_oof(self.svc,X,y,groups)[1]
        b=group_oof(self.tabicl,X,y,groups)[1]
        self.meta_training_groups_=tuple(np.unique(groups))
        self.meta_training_rows_=tuple(X.index)
        self.oof_features_=np.column_stack([a,b])
        z=self._logits(self.oof_features_)
        self.scaler_=StandardScaler().fit(z)
        z=self.scaler_.transform(z)
        # 固定额外代价；不使用全数据类别频数，避免外层信息进入拟合。
        sample_weight=np.where(y==0,self.failure_multiplier,1.0)
        if self.mode=='stacking':
            self.meta_=LogisticRegression(C=self.C,max_iter=2000,random_state=42)
            self.meta_.fit(z,y,sample_weight=sample_weight)
        else:
            z=np.column_stack([np.ones(len(z)),z])
            anchor=np.log(.25/.75)
            def objective(beta):
                w=expit(anchor+z@beta)
                raw=w*a+(1-w)*b
                prob=np.clip(raw,1e-7,1-1e-7)
                loss=np.average(-(y*np.log(prob)+(1-y)*np.log1p(-prob)),weights=sample_weight)
                dp=(prob-y)/(prob*(1-prob))
                dp*=((raw>1e-7)&(raw<1-1e-7))
                grad=z.T@(sample_weight*dp*(a-b)*w*(1-w))/sample_weight.sum()
                return loss+.5*self.gate_l2*np.dot(beta,beta),grad+self.gate_l2*beta
            result=minimize(objective,np.zeros(z.shape[1]),jac=True,method='L-BFGS-B',
                            options={'maxiter':300,'ftol':1e-10})
            if not result.success:
                raise RuntimeError('门控优化未收敛: '+str(result.message))
            self.gate_coef_=result.x
        self.svc_=fit_safe(self.svc,X,y)
        self.tabicl_=fit_safe(self.tabicl,X,y)
        self.classes_=np.array([0,1])
        return self

    def _inputs(self,X):
        check_is_fitted(self,['svc_','tabicl_'])
        p=np.column_stack([score1(self.svc_,X),score1(self.tabicl_,X)])
        return p,self.scaler_.transform(self._logits(p))

    def gating_weights(self,X):
        from scipy.special import expit
        if self.mode!='gating':
            raise ValueError('Stacking没有固定的凸组合权重')
        _,z=self._inputs(X)
        w=expit(np.log(.25/.75)+np.column_stack([np.ones(len(z)),z])@self.gate_coef_)
        return np.column_stack([w,1-w])

    def predict_proba(self,X):
        p,z=self._inputs(X)
        if self.mode=='stacking':
            return self.meta_.predict_proba(z)
        from scipy.special import expit
        w=expit(np.log(.25/.75)+np.column_stack([np.ones(len(z)),z])@self.gate_coef_)
        score=w*p[:,0]+(1-w)*p[:,1]
        return np.column_stack([1-score,score])

    def predict(self,X):
        return (self.predict_proba(X)[:,1]>=.5).astype(int)


class FoldCostSVCClassifier(ClassifierMixin, BaseEstimator):
    """当前训练折balanced权重基础上，将失败类额外乘以固定倍率。"""
    def __init__(self, estimator, failure_multiplier=2.0):
        self.estimator=estimator
        self.failure_multiplier=failure_multiplier

    def fit(self,X,y):
        y=np.asarray(y,int)
        if self.failure_multiplier<1:
            raise ValueError('失败代价倍率须>=1')
        counts=np.bincount(y,minlength=2)
        if np.any(counts==0):
            raise ValueError('代价学习需要两类；单类折由fit_safe处理')
        weights={0:len(y)/(2*counts[0])*self.failure_multiplier,
                 1:len(y)/(2*counts[1])}
        base=clone(self.estimator).set_params(model__class_weight=weights)
        self.model_=fit_safe(base,X,y)
        self.classes_=np.array([0,1])
        self.training_class_weights_=weights
        return self

    def predict_proba(self,X):
        check_is_fitted(self,'model_')
        s=score1(self.model_,X)
        return np.column_stack([1-s,s])

    def predict(self,X):
        return (self.predict_proba(X)[:,1]>=.5).astype(int)


def add_module_candidates(models):
    """预先固定候选；选模型及阈值仍由原嵌套留来源框架完成。"""
    svc=models['original_SVC_RBF']
    icl=models['original_TabICLv2']
    lr=models['original_Logistic_C0.1']
    def wrap(est): return Pipeline([('model',est)])
    cs=wrap(GroupPlattClassifier(svc))
    ci=wrap(GroupPlattClassifier(icl))
    cl=wrap(GroupPlattClassifier(lr))
    additions={
        'original_Ensemble_Calibrated_SVC25_ICL75':wrap(MultiScoreFusionClassifier((cs,ci),(.25,.75))),
        'original_Ensemble_Gating_SVC_ICL':wrap(GroupAdaptiveFusionClassifier(svc,icl,mode='gating')),
        'original_Ensemble_OOFStacking_SVC_ICL':wrap(GroupAdaptiveFusionClassifier(svc,icl,mode='stacking')),
        'original_Ensemble_Logistic10_SVC22p5_ICL67p5':wrap(MultiScoreFusionClassifier((lr,svc,icl),(.10,.225,.675))),
        'original_Ensemble_Calibrated_Logistic10_SVC22p5_ICL67p5':wrap(MultiScoreFusionClassifier((cl,cs,ci),(.10,.225,.675))),
    }
    for multiplier in (1.5,2.0):
        cost=wrap(FoldCostSVCClassifier(svc,multiplier))
        additions[f'original_Ensemble_Cost{multiplier:g}_SVC25_ICL75']=wrap(MultiScoreFusionClassifier((cost,icl),(.25,.75)))
    cost=wrap(FoldCostSVCClassifier(svc,2.0))
    cost_calibrated=wrap(GroupPlattClassifier(cost))
    for mode in ('gating','stacking'):
        additions['original_Ensemble_Calibrated_Cost2_'+mode]=wrap(
            GroupAdaptiveFusionClassifier(cost_calibrated,ci,mode=mode,failure_multiplier=2.0))
    models.update(additions)
    return set(additions)|{'original_Logistic_C0.1','original_SVC_RBF',
                          'original_TabICLv2','original_Fusion_SVC25_TabICL75'}


def model_family(name):
    if name in ('Fusion_Logistic45_TabICL55','Fusion_Logistic40_SVC10_TabICL50') or '_Ensemble_' in name:
        return 'ensemble'
    if '_Text' in name:
        return 'embedding'
    if any(token in name for token in ('_Focal','_Pairwise','_TabNet','_SmallMLP','_SmallResNet','_FeatureGatedMLP')):
        return 'network'
    if '_Fusion_' in name:
        return 'fusion'
    if any(token in name for token in ('_TabICLv2', '_TabPFN2', '_TabPFN25', '_TabPFN3', '_TabFM', '_TabDPT')):
        return 'foundation'
    return 'network' if '_MLP' in name else 'classic'


def package_versions():
    result = {}
    for name in ['tabicl', 'tabpfn', 'tabfm', 'tabdpt', 'torch', 'scikit-learn','catboost','sentence-transformers','pytorch-tabnet']:
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = '未安装'
    return result


def candidates():
    legacy = ['原始__'+c for c in _original_features(pd.DataFrame()).columns]
    full = [c for c in features(pd.DataFrame()).columns if not c.startswith('原始__')]
    estimators = {
        'Logistic_C0.1': LogisticRegression(C=0.1,class_weight='balanced',max_iter=3000,random_state=42),
        'Logistic_C1': LogisticRegression(C=1,class_weight='balanced',max_iter=3000,random_state=42),
        'ExtraTrees': ExtraTreesClassifier(n_estimators=100,max_depth=4,min_samples_leaf=2,max_features=0.7,class_weight='balanced',random_state=42,n_jobs=1),
        'RandomForest': RandomForestClassifier(n_estimators=100,max_depth=4,min_samples_leaf=2,max_features=0.7,class_weight='balanced',random_state=42,n_jobs=1),
        'GBDT': GradientBoostingClassifier(n_estimators=60,max_depth=2,learning_rate=0.05,random_state=42),
        'SVC_RBF': SVC(C=1,kernel='rbf',class_weight='balanced',random_state=42),
        'SVC_linear': SVC(C=0.3,kernel='linear',class_weight='balanced',random_state=42)
    }
    # 固定小型网络候选；结构/正则化参数选择严格在内层来源验证进行。
    # early_stopping关闭，避免少数失败样本被额外随机按行切走。
    def small_mlp(layers, activation, alpha, seed=42):
        return MLPClassifier(hidden_layer_sizes=layers, activation=activation,
            solver='lbfgs', alpha=alpha, max_iter=500, max_fun=5000,
            tol=1e-3, early_stopping=False, random_state=seed)
    neural = {
        'MLP8_Tanh_A1': small_mlp((8,), 'tanh', 1.0),
        'MLP16_ReLU_A1': small_mlp((16,), 'relu', 1.0),
        'MLP16x8_ReLU_A5': small_mlp((16,8), 'relu', 5.0),
        'MLP16_SeedEnsemble_A1': VotingClassifier(
            estimators=[('seed'+str(seed),small_mlp((16,), 'relu', 1.0,seed))
                        for seed in [42,1042,2042]], voting='soft', n_jobs=1),
        'MLP8_Tanh_A5': small_mlp((8,), 'tanh', 5.0),
        'MLP16_ReLU_A5': small_mlp((16,), 'relu', 5.0)
    }
    estimators.update(neural)

    # 原始候选保留；补字段候选由内层选择，避免强制使用高维输入。
    models = {}
    for profile, cols in [('original',legacy),('process',full)]:
        for name, model in estimators.items():
            if profile=='process' and name not in ['Logistic_C0.1','ExtraTrees','RandomForest','SVC_RBF','MLP8_Tanh_A5','MLP16_ReLU_A5']:
                continue
            if profile=='original' and name in ['MLP8_Tanh_A5','MLP16_ReLU_A5']:
                continue
            key=profile+'_'+name
            models[key]=Pipeline([
                ('columns',ColumnTransformer([('selected','passthrough',cols)],remainder='drop')),
                ('impute',SimpleImputer(strategy='median',add_indicator=profile=='original',keep_empty_features=True)),
                ('scale',StandardScaler()),('model',model)])
    for name, backend in [('TabICLv2','tabicl'), ('TabPFN2','tabpfn2'), ('TabPFN25','tabpfn25'),
                          ('TabPFN3','tabpfn3'), ('TabDPT','tabdpt'), ('TabPFN35','tabpfn35'), ('TabFM','tabfm'), ('TabDPT13','tabdpt13')]:
        # 基础模型自己处理缺失和归一化；只选择列，不外加中位数填补/缩放。
        models['original_'+name] = Pipeline([
            ('columns', ColumnTransformer([('selected','passthrough',legacy)], remainder='drop')),
            ('model', FrozenFoundationClassifier(backend, FOUNDATION_DEVICE, FOUNDATION_PATHS.get(backend)))])
    # 研究集合预先指定四个候选，工艺方案只在内层比较；不按外层成绩选特征。
    models['process_TabICLv2'] = Pipeline([
        ('columns',ColumnTransformer([('selected','passthrough',full)],remainder='drop')),
        ('model',FrozenFoundationClassifier('tabicl',FOUNDATION_DEVICE,FOUNDATION_PATHS.get('tabicl')))])
    # 固定三个权重候选；权重/阈值只在各外层训练集的内层选择。
    for profile in ('original','process'):
        for weight in (0.25, 0.50, 0.75):
            models[f'{profile}_Fusion_SVC{int(weight*100):02d}_TabICL{int((1-weight)*100):02d}'] = Pipeline([
                ('model', WeightedFusionClassifier(models[profile+'_SVC_RBF'],
                           models[profile+'_TabICLv2'], svc_weight=weight))])
    for depth in (2,3):
        models[f'original_CatBoost_D{depth}']=Pipeline([('model',CatBoostMixedClassifier(depth=depth))])
    models['original_Focal_MLP']=Pipeline([('model',TinyFocalPairClassifier(epochs=NETWORK_EPOCHS,gamma=2,pair_weight=0,device=FOUNDATION_DEVICE))])
    models['original_Pairwise_Focal']=Pipeline([('model',TinyFocalPairClassifier(epochs=NETWORK_EPOCHS,gamma=2,pair_weight=.2,device=FOUNDATION_DEVICE))])
    models['original_Pairwise_BCE']=Pipeline([('model',TinyFocalPairClassifier(epochs=NETWORK_EPOCHS,gamma=0,pair_weight=.2,device=FOUNDATION_DEVICE))])
    models['original_Pairwise_Focal_Platt']=Pipeline([('model',GroupPlattClassifier(models['original_Pairwise_Focal']))])
    models['process_Ensemble_SVC25_TabICL75']=Pipeline([('model',MultiScoreFusionClassifier(
        (models['process_SVC_RBF'],models['process_TabICLv2']),(.25,.75)))])
    models['original_Ensemble_ICL70_PairPlatt30']=Pipeline([('model',MultiScoreFusionClassifier(
        (models['original_TabICLv2'],models['original_Pairwise_Focal_Platt']),(.7,.3)))])
    models['original_TabNet4']=Pipeline([('model',SmallTabNetClassifier(epochs=NETWORK_EPOCHS,device=FOUNDATION_DEVICE))])
    for name, est in [('SVC',SVC(C=.3,kernel='rbf',class_weight='balanced',random_state=42)),
                      ('Logistic',LogisticRegression(C=.1,class_weight='balanced',max_iter=3000)),
                      ('TabICL',FrozenFoundationClassifier('tabicl',FOUNDATION_DEVICE,FOUNDATION_PATHS.get('tabicl')))]:
        models['original_Text'+name]=Pipeline([('encode',FrozenTextFeatures(TEXT_MODEL,8,
            'cpu' if FOUNDATION_DEVICE=='auto' else FOUNDATION_DEVICE)),('model',est)])
    for weight in (.25,.5,.75):
        models[f'original_Ensemble_SVC_PFN2_W{int(weight*100)}']=Pipeline([('model',MultiScoreFusionClassifier(
            (models['original_SVC_RBF'],models['original_TabPFN2']),(weight,1-weight)))])
    for weights in ((.5,.25,.25),(.25,.5,.25),(.25,.25,.5)):
        tag='_'.join(str(int(w*100)) for w in weights)
        models['original_Ensemble_SVC_ICL_PFN2_'+tag]=Pipeline([('model',MultiScoreFusionClassifier(
            (models['original_SVC_RBF'],models['original_TabICLv2'],models['original_TabPFN2']),weights))])
    # 预先固定权重，单模型与组合均独立做嵌套留来源验证。
    models['original_Ensemble_PFN35_SVC_75_25']=Pipeline([('model',MultiScoreFusionClassifier(
        (models['original_TabPFN35'],models['original_SVC_RBF']),(.75,.25)))])
    models['original_Ensemble_PFN35_ICL_SVC_40_40_20']=Pipeline([('model',MultiScoreFusionClassifier(
        (models['original_TabPFN35'],models['original_TabICLv2'],models['original_SVC_RBF']),(.4,.4,.2)))])
    original_baseline={'original_SVC_RBF','original_TabICLv2'} | {k for k in models if k.startswith('original_Fusion_')}
    # 严格加法对照：基础列与原模型完全相同，仅增加指定的一组字段。
    ablation_groups={'UV':['UV步骤明确'], 'Activation':['活化步骤明确'],
                     'Ligand':['Pd_'+v for v in ['Lys','Arg','Ala','Ser','Glu','Gly','Cys','His']]}
    for tag,extra in ablation_groups.items():
        cols=legacy+extra
        svc=Pipeline([('columns',ColumnTransformer([('selected','passthrough',cols)],remainder='drop')),
            ('impute',SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)),
            ('scale',StandardScaler()),('model',SVC(C=1,kernel='rbf',class_weight='balanced',random_state=42))])
        icl=Pipeline([('columns',ColumnTransformer([('selected','passthrough',cols)],remainder='drop')),
            ('model',FrozenFoundationClassifier('tabicl',FOUNDATION_DEVICE,FOUNDATION_PATHS.get('tabicl')))])
        models['ablation_Ensemble_'+tag+'_SVC25_TabICL75']=Pipeline([
            ('model',MultiScoreFusionClassifier((svc,icl),(.25,.75)))])
    module_names=add_module_candidates(models)
    lr=models['original_Logistic_C0.1']
    svc=models['original_SVC_RBF']
    icl=models['original_TabICLv2']
    gpu_names={'original_Logistic_C0.1','original_Fusion_SVC25_TabICL75'}
    for alpha in (.25,.50,.75):
        name=f'original_Ensemble_Logistic{int(alpha*100)}_SVC_ICL'
        models[name]=Pipeline([('model',MultiScoreFusionClassifier(
            (lr,svc,icl),(alpha,(1-alpha)*.25,(1-alpha)*.75)))])
        gpu_names.add(name)
    additions={
        'Fusion_Logistic45_TabICL55':Pipeline([('model',MultiScoreFusionClassifier(
            (lr,icl),(.45,.55),fusion_space='logit',threshold_objective='macro_f1'))]),
        'Fusion_Logistic40_SVC10_TabICL50':Pipeline([('model',MultiScoreFusionClassifier(
            (lr,svc,icl),(.40,.10,.50),fusion_space='score',threshold_objective='macro_f1'))])}
    models.update(additions)
    gpu_names.update(additions)
    process_names={'original_Logistic_C0.1','Fusion_Logistic45_TabICL55'}
    for tag,extra in PROCESS_FEATURE_GROUPS.items():
        cols=legacy+extra
        lr_process=Pipeline([
            ('columns',ColumnTransformer([('selected','passthrough',cols)],remainder='drop')),
            ('impute',SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)),
            ('scale',StandardScaler()),
            ('model',LogisticRegression(C=.1,class_weight='balanced',max_iter=3000,random_state=42))])
        icl_process=Pipeline([
            ('columns',ColumnTransformer([('selected','passthrough',cols)],remainder='drop')),
            ('model',FrozenFoundationClassifier('tabicl',FOUNDATION_DEVICE,FOUNDATION_PATHS.get('tabicl')))])
        name=f'Ablation45_Ensemble_{tag}'
        models[name]=Pipeline([('model',MultiScoreFusionClassifier(
            (lr_process,icl_process),(.45,.55),fusion_space='logit',threshold_objective='macro_f1'))])
        process_names.add(name)
    module45_names={'original_Logistic_C0.1','Fusion_Logistic45_TabICL55'}
    for tag,mode in [('SourceBalance','source'),('FailureCost15','cost')]:
        weighted_lr=Pipeline([('model',TrainingWeight45Classifier(lr,mode=mode,failure_multiplier=1.5))])
        name='Fusion45_Ensemble_'+tag
        models[name]=Pipeline([('model',MultiScoreFusionClassifier(
            (weighted_lr,icl),(.45,.55),fusion_space='logit',threshold_objective='macro_f1'))])
        module45_names.add(name)
    name='Fusion45_Ensemble_ProbabilityMean'
    models[name]=Pipeline([('model',MultiScoreFusionClassifier(
        (lr,icl),(.45,.55),fusion_space='score',threshold_objective='macro_f1'))])
    module45_names.add(name)
    name='Fusion45_Ensemble_ShrinkCalibration'
    models[name]=Pipeline([('model',ShrinkCalibration45Classifier(models['Fusion_Logistic45_TabICL55']))])
    module45_names.add(name)
    threshold45_names={'Fusion_Logistic45_TabICL55','Fusion45_Ensemble_FailureCost15'}
    for base_name,new_name in [
        ('Fusion_Logistic45_TabICL55','Fusion45_Ensemble_Recall60'),
        ('Fusion45_Ensemble_FailureCost15','Fusion45_Ensemble_FailureCost15_Recall60')]:
        models[new_name]=clone(models[base_name]).set_params(model__threshold_objective='recall60_macro_f1')
        threshold45_names.add(new_name)
    # Same fixed expanded feature list for new networks and their direct baselines.
    expanded_cols=expanded_feature_columns()
    expanded_names=set()
    for tag,arch in [('SmallMLP','mlp'),('SmallResNet','residual'),('FeatureGatedMLP','gated'),('CrossNet','cross'),('RBFNet','rbf')]:
        name='expanded_'+tag
        models[name]=Pipeline([('model',SmallProcessNetwork(architecture=arch,
            epochs=NETWORK_EPOCHS,device=FOUNDATION_DEVICE))])
        expanded_names.add(name)
    expanded_classic=set()
    for tag in ('Logistic_C0.1','SVC_RBF','ExtraTrees'):
        name='expanded_'+tag
        models[name]=Pipeline([
            ('columns',ColumnTransformer([('selected','passthrough',expanded_cols)],remainder='drop')),
            ('impute',SimpleImputer(strategy='median',keep_empty_features=True,add_indicator=True)),
            ('scale',StandardScaler()),('model',clone(estimators[tag]))])
        expanded_classic.add(name)
    models['expanded_TabICLv2']=Pipeline([
        ('columns',ColumnTransformer([('selected','passthrough',expanded_cols)],remainder='drop')),
        ('model',FrozenFoundationClassifier('tabicl',FOUNDATION_DEVICE,FOUNDATION_PATHS.get('tabicl')))])
    models['expanded_Ensemble_Logistic45_TabICL55']=Pipeline([('model',MultiScoreFusionClassifier(
        (models['expanded_Logistic_C0.1'],models['expanded_TabICLv2']),(.45,.55),
        fusion_space='logit',threshold_objective='macro_f1'))])
    enhanced45_names={'original_Logistic_C0.1','Fusion_Logistic45_TabICL55',
                      'Fusion45_Ensemble_Recall60'}
    for strength in (1.0, .1):
        name='Enhanced45_Ensemble_Residual_L2_'+str(strength)
        models[name]=Pipeline([('model',AnchoredResidual45Classifier(lr,icl,l2=strength))])
        enhanced45_names.add(name)
        constrained=name+'_Recall60'
        models[constrained]=clone(models[name]).set_params(model__threshold_objective='recall60_macro_f1')
        enhanced45_names.add(constrained)
    # Focused, predeclared 45/55 module ablation set. The untouched baseline remains
    # Fusion_Logistic45_TabICL55; all module variants share the same nested LOGO folds.
    base45=models['Fusion_Logistic45_TabICL55']
    def make_weighted_lr(mode, multiplier=1.5):
        return Pipeline([('model',TrainingWeight45Classifier(lr,mode=mode,failure_multiplier=multiplier))])
    modules45_names={
        'original_Logistic_C0.1','original_TabICLv2','original_Fusion_SVC25_TabICL75',
        'Fusion_Logistic45_TabICL55','Fusion45_Ensemble_Recall60',
        'Fusion45_Ensemble_ConfidenceGate','Fusion45_Ensemble_BayesShrink',
        'Fusion45_Ensemble_SourceBalance','Fusion45_Ensemble_FailureCost15',
        'Fusion45_Ensemble_SourceBalance_FailureCost15',
        'Fusion45_Ensemble_ConfidenceGate_BayesShrink',
        'Fusion45_Ensemble_BayesShrink_SourceBalance_FailureCost15',
        'Fusion45_Ensemble_ConfidenceGate_SourceBalance_FailureCost15',
        'Fusion45_Ensemble_AllModules'
    }
    models['Fusion45_Ensemble_ConfidenceGate']=Pipeline([('model',ConfidenceGatedResidual45Classifier(
        lr,icl,shrinkage=False,weight_mode='none',failure_multiplier=1.0,use_gate=True))])
    models['Fusion45_Ensemble_BayesShrink']=Pipeline([('model',BayesianShrinkage45Classifier(
        base45,prior_strength=8.0,threshold_objective='recall60_macro_f1'))])
    for tag,mode in [('SourceBalance','source'),('FailureCost15','cost'),
                     ('SourceBalance_FailureCost15','source_cost')]:
        weighted_lr=make_weighted_lr(mode,1.5)
        models['Fusion45_Ensemble_'+tag]=Pipeline([('model',MultiScoreFusionClassifier(
            (weighted_lr,icl),(.45,.55),fusion_space='logit',threshold_objective='recall60_macro_f1'))])
    models['Fusion45_Ensemble_ConfidenceGate_BayesShrink']=Pipeline([('model',ConfidenceGatedResidual45Classifier(
        lr,icl,shrinkage=True,prior_strength=8.0,weight_mode='none',failure_multiplier=1.0,use_gate=True))])
    weighted_lr=make_weighted_lr('source_cost',1.5)
    models['Fusion45_Ensemble_BayesShrink_SourceBalance_FailureCost15']=Pipeline([('model',ConfidenceGatedResidual45Classifier(
        weighted_lr,icl,shrinkage=True,prior_strength=8.0,weight_mode='source_cost',failure_multiplier=1.5,use_gate=False))])
    models['Fusion45_Ensemble_ConfidenceGate_SourceBalance_FailureCost15']=Pipeline([('model',ConfidenceGatedResidual45Classifier(
        weighted_lr,icl,shrinkage=False,weight_mode='source_cost',failure_multiplier=1.5,use_gate=True))])
    models['Fusion45_Ensemble_AllModules']=Pipeline([('model',ConfidenceGatedResidual45Classifier(
        weighted_lr,icl,shrinkage=True,prior_strength=8.0,weight_mode='source_cost',failure_multiplier=1.5,use_gate=True))])

    # Re-evaluate the prior distillation experiment's teacher and students under these
    # same outer source folds. Historical CSV metrics are not copied into the new results.
    teacher=models['Enhanced45_Ensemble_Residual_L2_1.0']
    models['Teacher_Enhanced45_Ensemble_Residual_L2_1.0_Recall60']=clone(teacher).set_params(
        model__threshold_objective='recall60_macro_f1')
    student_grid_hard={'reg_grid':(0.1,), 'balanced_grid':(False,True), 'alpha_grid':(1.0,)}
    student_grid_distilled={'reg_grid':(0.1,), 'balanced_grid':(False,True), 'alpha_grid':(0.25,0.5,0.75)}
    models['original_Logistic_hard']=Pipeline([('model',NestedStudentClassifier(kind='logistic',distilled=False,**student_grid_hard))])
    models['original_MLP8_hard']=Pipeline([('model',NestedStudentClassifier(kind='mlp',distilled=False,**student_grid_hard))])
    models['original_Logistic_distilled']=Pipeline([('model',NestedStudentClassifier(
        kind='logistic',distilled=True,teacher=teacher,**student_grid_distilled))])
    models['original_MLP8_distilled']=Pipeline([('model',NestedStudentClassifier(
        kind='mlp',distilled=True,teacher=teacher,**student_grid_distilled))])
    modules45_names.update({
        'Teacher_Enhanced45_Ensemble_Residual_L2_1.0_Recall60',
        'original_Logistic_hard','original_MLP8_hard',
        'original_Logistic_distilled','original_MLP8_distilled'
    })

    # 结合102条结果提出的探索性候选；权重预先给定，不读取外层标签。
    # 仅在本轮内层留来源验证中选择模型和阈值，外层按来源评估整个选择流程。
    optimize_names={'original_SVC_RBF','original_TabICLv2',
                    'original_Fusion_SVC25_TabICL75','Fusion_Logistic45_TabICL55',
                    'Fusion_Logistic40_SVC10_TabICL50'}
    for pct in (15, 25, 35):
        for objective, suffix in (('macro_f1','MacroF1'),
                                  ('recall60_macro_f1','FailureRecall')):
            name=f'Optim_Ensemble_SVC{pct:02d}_TabICL{100-pct:02d}_{suffix}'
            w=pct/100.0
            models[name]=Pipeline([('model',MultiScoreFusionClassifier(
                (svc,icl),(w,1-w),fusion_space='score',threshold_objective=objective))])
            optimize_names.add(name)
    if MODEL_SET=='internal_adapter':
        from tabicl_adapter_estimator import TabICLInternalAdapter
        selected={'original_TabICLv2','Fusion_Logistic45_TabICL55','original_Fusion_SVC25_TabICL75'}
        models={k:v for k,v in models.items() if k in selected}
        for mode in ('adapter','gate','combined'):
            models['internal_TabICLv2_'+mode]=Pipeline([('columns',ColumnTransformer([('selected','passthrough',legacy)],remainder='drop')),('model',TabICLInternalAdapter(mode=mode,device=FOUNDATION_DEVICE,model_path=FOUNDATION_PATHS.get('tabicl')))])
        # 固定权重融合：各组件仅在当前训练折拟合，阈值沿用独立嵌套留来源流程。
        internal = models['internal_TabICLv2_combined']
        for short, base_name in (('Logistic45', 'Fusion_Logistic45_TabICL55'),
                                 ('SVC25', 'original_Fusion_SVC25_TabICL75')):
            for percent in (10, 20, 30):
                alpha = percent / 100.0
                name = f'Fusion_{short}_AdapterGate{percent:02d}'
                models[name] = Pipeline([('model', MultiScoreFusionClassifier(
                    (models[base_name], internal), (1.0-alpha, alpha)))])
        # 对同一组折外分数单独考察阈值目标；包装器只包含一个模型，权重为1，
        # 不改变底层模型分数，也不使用外层标签。group_oof递归复用组件缓存。
        threshold_bases = (
            ('TabICL', 'original_TabICLv2'),
            ('SVC25', 'original_Fusion_SVC25_TabICL75'),
            ('Logistic45_AdapterGate10', 'Fusion_Logistic45_AdapterGate10'),
        )
        for short, base_name in threshold_bases:
            for suffix, objective in (('MacroF1', 'macro_f1'),
                                      ('FailurePriority', 'recall60_macro_f1')):
                models[f'Threshold_{short}_{suffix}'] = Pipeline([('model',
                    MultiScoreFusionClassifier((models[base_name],), (1.0,),
                                               threshold_objective=objective))])
    elif MODEL_SET=='new_networks':
        selected={'expanded_CrossNet','expanded_RBFNet','expanded_SmallMLP','expanded_Logistic_C0.1','Fusion_Logistic45_TabICL55','original_Fusion_SVC25_TabICL75','original_TabICLv2'}
        models={k:v for k,v in models.items() if k in selected}
    elif MODEL_SET=='optimize102':
        models={k:v for k,v in models.items() if k in optimize_names}
    elif MODEL_SET=='enhanced45':
        models={k:v for k,v in models.items() if k in enhanced45_names}
    elif MODEL_SET=='modules45':
        models={k:v for k,v in models.items() if k in modules45_names}
    elif MODEL_SET in ('expanded_networks','expanded_full','expanded_classic'):
        keep=expanded_classic if MODEL_SET=='expanded_classic' else expanded_names|expanded_classic
        if MODEL_SET=='expanded_full':
            # Advantage-model comparison pack: retain the best small-network candidates,
            # threshold-aware SVC baseline, both main fusion families, and the 45/55
            # failure-cost / recall-constrained ablations in the same nested LOGO run.
            keep=keep|{
                'expanded_TabICLv2',
                'expanded_Ensemble_Logistic45_TabICL55',
                'Fusion_Logistic45_TabICL55',
                'Fusion_Logistic40_SVC10_TabICL50',
                'Fusion45_Ensemble_FailureCost15',
                'Fusion45_Ensemble_Recall60',
                'Fusion45_Ensemble_FailureCost15_Recall60',
                'Fusion45_Ensemble_SourceBalance',
                'Fusion45_Ensemble_ProbabilityMean',
                'Fusion45_Ensemble_ShrinkCalibration',
                'Fusion45_Ensemble_ConfidenceGate',
                'Fusion45_Ensemble_BayesShrink',
                'Fusion45_Ensemble_ConfidenceGate_BayesShrink',
                'Fusion45_Ensemble_AllModules',
                'original_Fusion_SVC25_TabICL75',
                'original_SVC_RBF',
                'original_ExtraTrees',
            }
        models={k:v for k,v in models.items() if k in keep}
    elif MODEL_SET=='gpu_modules45':
        models={k:v for k,v in models.items() if k in threshold45_names}
    elif MODEL_SET=='gpu_process':
        models={k:v for k,v in models.items() if k in process_names}
    elif MODEL_SET in ('gpu_fusion','gpu_process','gpu_modules45'):
        models={k:v for k,v in models.items() if k in gpu_names}
    elif MODEL_SET=='modules':
        models={k:v for k,v in models.items() if k in module_names}
    elif MODEL_SET=='nextgen':
        keep={'original_TabPFN35','original_TabFM','original_TabDPT13',
              'original_Ensemble_PFN35_SVC_75_25',
              'original_Ensemble_PFN35_ICL_SVC_40_40_20',
              'original_SVC_RBF','original_TabICLv2','original_Fusion_SVC25_TabICL75'}
        models={k:v for k,v in models.items() if k in keep}
    elif MODEL_SET=='focused':
        # 在既往结果后冻结的精简方案。融合权重不再作为候选超参数搜索；
        # Pairwise Focal只作独立神经网络对照，不参与主模型动态选择。
        keep={'original_SVC_RBF','original_TabICLv2',
              'original_Fusion_SVC25_TabICL75','original_Pairwise_Focal',
              'ablation_Ensemble_UV_SVC25_TabICL75','ablation_Ensemble_Activation_SVC25_TabICL75',
              'ablation_Ensemble_Ligand_SVC25_TabICL75'}
        models={k:v for k,v in models.items() if k in keep}
    elif MODEL_SET=='advanced':
        keep=original_baseline | {'original_TabPFN2','original_CatBoost_D2','original_CatBoost_D3',
             'original_Focal_MLP','original_Pairwise_Focal','original_Pairwise_BCE'} | {k for k in models if '_Ensemble_' in k}
        models={k:v for k,v in models.items() if k in keep}
    elif MODEL_SET=='embeddings':
        models={k:v for k,v in models.items() if k in original_baseline or '_Text' in k}
    elif MODEL_SET=='deep':
        keep=original_baseline | {'original_Focal_MLP','original_Pairwise_Focal','original_Pairwise_BCE','original_TabNet4'}
        models={k:v for k,v in models.items() if k in keep}
    elif MODEL_SET == 'fusion':
        models = {k:v for k,v in models.items()
                  if model_family(k)=='fusion' or k in ('original_SVC_RBF','original_TabICLv2','process_SVC_RBF','process_TabICLv2')}
    elif MODEL_SET == 'research':
        keep={'original_TabICLv2','process_TabICLv2','original_SVC_RBF','process_SVC_RBF'} | {k for k in models if model_family(k)=='fusion'}
        models={k:v for k,v in models.items() if k in keep}
    elif MODEL_SET == 'benchmark':
        keep = {'original_'+n for n in ['TabICLv2','TabPFN25','TabPFN3','TabDPT','SVC_RBF','ExtraTrees']} | {k for k in models if model_family(k)=='fusion'}
        models = {k:v for k,v in models.items() if k in keep}
    elif MODEL_SET != 'all':
        models = {k:v for k,v in models.items() if model_family(k) == MODEL_SET}
    if MODEL_NAMES:
        unknown=set(MODEL_NAMES)-set(models)
        if unknown: raise ValueError('未知模型: '+','.join(sorted(unknown)))
        keep_names=set(MODEL_NAMES)
        if MODEL_SET=='gpu_modules45': keep_names.add('Fusion_Logistic45_TabICL55')
        models={k:v for k,v in models.items() if k in keep_names}
    if not models: raise ValueError('没有可用候选模型')
    return models

def fit_safe(model, x, y):
    if len(np.unique(y)) < 2:
        model = Pipeline([
            ('columns',ColumnTransformer([('numeric','passthrough',[c for c in x if pd.api.types.is_numeric_dtype(x[c])])])),
            ('impute', SimpleImputer(strategy='constant', fill_value=0, keep_empty_features=True)),
            ('model', DummyClassifier(strategy='most_frequent'))
        ])
    fitted = clone(model)
    est = fitted.named_steps['model']
    weights = None
    if isinstance(est, (GradientBoostingClassifier, MLPClassifier, VotingClassifier)):
        from sklearn.utils.class_weight import compute_sample_weight
        # 类别平衡权重仅由当前训练折计算；不重复或合成测试样本。
        weights = compute_sample_weight('balanced', y)
    if isinstance(est, (MLPClassifier, VotingClassifier)):
        if 'sample_weight' not in inspect.signature(MLPClassifier.fit).parameters:
            raise RuntimeError('加权MLP需要scikit-learn>=1.7，请运行 pip install -U scikit-learn')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', ConvergenceWarning)
        kwargs={} if weights is None else {'model__sample_weight':weights}
        fitted.fit(x, y, **kwargs)
    for w in caught:
        if issubclass(w.category,ConvergenceWarning):
            FIT_DIAGNOSTICS.append({'训练行索引':','.join(map(str,x.index)),
                '模型参数摘要':str(est.get_params(deep=False)), '警告':str(w.message)})
        else:
            warnings.warn(str(w.message), w.category)
    if isinstance(est,TinyFocalPairClassifier):
        ARCHITECTURE_DIAGNOSTICS.append(dict(训练行索引=','.join(map(str,x.index)),
            网络='Pairwise' if est.pair_weight else 'FocalMLP',gamma=est.gamma,
            排序权重=est.pair_weight,组内异类对数=est.pair_count_,
            实际使用排序=est.ranking_used_,训练记录数=len(y),训练来源数=est.training_group_count_))
    if isinstance(est,SmallProcessNetwork):
        SMALL_NETWORK_DIAGNOSTICS.append(dict(网络=est.architecture,训练样本数=len(y),
            参数量=est.parameter_count_,有效输入维数=est.effective_features_,训练设备=est.device_used_,
            轮数=est.epochs,初始损失=est.training_loss_[0],最终损失=est.training_loss_[-1],
            失败类权重=float(est.class_weights_[0]),成功类权重=float(est.class_weights_[1])))
    return fitted


def score1(model, x):
    if hasattr(model, 'predict_proba'):
        p = model.predict_proba(x)
        # 获取最终 estimator 的 classes_
        est = model.named_steps['model'] if hasattr(model, 'named_steps') else model
        cs = list(getattr(est, 'classes_', []))
        if 1 in cs:
            return p[:, cs.index(1)]
        return np.zeros(len(x))
    if hasattr(model, 'decision_function'):
        z = np.clip(model.decision_function(x), -30, 30)
        return 1.0 / (1.0 + np.exp(-z))  # SVM单调压缩决策分数，不是校准概率
    # 如果两者都没有，则退化使用 predict
    return model.predict(x).astype(float)

def metrics(y, p, s):
    cm = confusion_matrix(y, p, labels=[0, 1])
    has_two_classes = (len(np.unique(y)) == 2)
    roc_auc = float(roc_auc_score(y, s)) if has_two_classes else None
    pr_auc = float(average_precision_score(1 - y, 1 - s)) if has_two_classes else None

    y = np.asarray(y)
    return dict(
        准确率=float(accuracy_score(y, p)),
        平衡准确率=float(balanced_accuracy_score(y, p)) if has_two_classes else None,
        未镀上召回率=float(recall_score(y, p, pos_label=0, zero_division=0)) if np.any(y == 0) else None,
        镀上召回率=float(recall_score(y, p, pos_label=1, zero_division=0)) if np.any(y == 1) else None,
        未镀上精确率=float(precision_score(y, p, pos_label=0, zero_division=0)),
        镀上精确率=float(precision_score(y, p, pos_label=1, zero_division=0)),
        双类召回几何均值=float(np.sqrt(recall_score(y, p, pos_label=0, zero_division=0) * recall_score(y, p, pos_label=1, zero_division=0))) if has_two_classes else None,
        宏平均F1=float(f1_score(y, p, average='macro', zero_division=0)),
        ROC_AUC=roc_auc,
        失败PR_AUC=pr_auc,
        Brier分数=float(brier_score_loss(y,np.clip(s,0,1))),
        LogLoss=float(log_loss(y,np.column_stack([1-np.clip(s,1e-7,1-1e-7),np.clip(s,1e-7,1-1e-7)]),labels=[0,1])),
        TN=int(cm[0, 0]), FP=int(cm[0, 1]), FN=int(cm[1, 0]), TP=int(cm[1, 1])
    )

def release_foundation_backends(model):
    """保留训练上下文，释放不再使用的后端对象；预测时可按原逻辑重建。"""
    def drop(est):
        removed=0
        if isinstance(est,FrozenFoundationClassifier):
            if hasattr(est,'backend_'):
                del est.backend_
                removed+=1
        elif isinstance(est,Pipeline):
            for _,step in est.steps: removed+=drop(step)
        else:
            for attr in ('models_','svc_','tabicl_','model_'):
                child=getattr(est,attr,None)
                if isinstance(child,(list,tuple)):
                    for item in child: removed+=drop(item)
                elif child is not None: removed+=drop(child)
        return removed
    count=drop(model)
    if count and FOUNDATION_DEVICE!='cpu':
        import gc
        gc.collect()
        import torch
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    return model


def group_oof(model, x, y, g):
    if len(np.unique(g)) < 2:
        raise ValueError('分组验证至少需要两个来源')
    est = model.named_steps['model']
    if isinstance(est, MultiScoreFusionClassifier):
        s=est.combine_scores([group_oof(component,x,y,g)[1] for component in est.estimators])
        return (s>=.5).astype(int),s
    if isinstance(est, WeightedFusionClassifier):
        # 同训练折共享组件OOF缓存，避免三个权重重复训练基础模型。
        _, a = group_oof(est.svc, x, y, g)
        _, b = group_oof(est.tabicl, x, y, g)
        s = est.svc_weight*a + (1-est.svc_weight)*b
        return (s >= 0.5).astype(int), s
    p=np.zeros(len(y),int);s=np.zeros(len(y),float)
    for tr,te in LeaveOneGroupOut().split(x,y,g):
        # 只缓存训练折拟合后的分数；同一训练集在留两来源时可复用。
        # 缓存键含候选和原始行索引，缓存每次 train 都清空。
        key=(joblib.hash(model.get_params(deep=True)),tuple(x.iloc[tr].index))
        test_key = tuple(x.iloc[te].index)
        cached = OOF_CACHE.get(key, {})
        if test_key in cached:
            fold_s = cached[test_key]
        else:
            fitted=fit_safe(model,x.iloc[tr],y[tr])
            fold_s=score1(fitted,x.iloc[te])
            release_foundation_backends(fitted)
            OOF_CACHE.setdefault(key, {})[test_key] = fold_s
        s[te]=fold_s
        p[te]=(fold_s>=.5).astype(int)
    return p,s

def recognition_rank(y, pred):
    """Prefer both-class recall feasibility; the 45/55 ablation set prioritizes label-0 recall."""
    v = metrics(y, pred, pred.astype(float))
    rf, rs = v['未镀上召回率'], v['镀上召回率']
    feasible = rf >= MIN_FAILURE_RECALL and rs >= MIN_SUCCESS_RECALL
    if MODEL_SET=='modules45':
        if feasible:
            return (1,rf,v['宏平均F1'],v['平衡准确率'],v['准确率'],v['双类召回几何均值'])
        return (0,v['双类召回几何均值'],rf,v['宏平均F1'],v['平衡准确率'])
    if MODEL_SET in ('gpu_fusion','gpu_process','gpu_modules45') and feasible:
        return (1,v['准确率'],v['平衡准确率'],v['宏平均F1'],v['双类召回几何均值'])
    return (int(feasible), v['双类召回几何均值'],
            v['平衡准确率'], v['宏平均F1'])


def threshold_table(y, s):
    # 使用固定0.30–0.85网格，避免阈值紧贴单个样本分数。
    # 只使用内层OOF分数和标签；不会看外层测试结果。
    scores = np.asarray(s, dtype=float)
    if len(scores)==0 or not np.isfinite(scores).all():
        raise ValueError('阈值搜索需要非空、有限分数')
    # 固定粗网格减少用少数失败样本追逐极端阈值。
    thresholds = np.round(np.arange(0.30, 0.851, 0.05), 2)
    rows = []
    for t in thresholds:
        v = metrics(y, (s >= t).astype(int), s)
        rows.append(dict(阈值=float(t),
                         达到双类召回目标=bool(v['未镀上召回率'] >= MIN_FAILURE_RECALL and
                                           v['镀上召回率'] >= MIN_SUCCESS_RECALL), **v))
    return pd.DataFrame(rows)


def constrained_threshold_row(table):
    rows=table.to_dict('records')
    feasible=[r for r in rows if r['达到双类召回目标']]
    # When both class-recall floors can be met, prioritize recall for label 0
    # (failed plating), then macro-F1 and balanced accuracy. If no threshold is
    # feasible, maximize the two-class geometric mean before using failure recall
    # as a tie-breaker, avoiding a degenerate all-failure prediction rule.
    def tie(r):
        return (r['未镀上召回率'],r['宏平均F1'],r['平衡准确率'],r['准确率'],
                -abs(r['阈值']-.5),r['阈值'])
    if feasible:return max(feasible,key=tie)
    return max(rows,key=lambda r:(r['双类召回几何均值'],r['未镀上召回率'],
                                  r['宏平均F1'],r['平衡准确率'],r['准确率'],
                                  -abs(r['阈值']-.5),r['阈值']))


def threshold_audit(y,s,model,t):
    objective=getattr(model.named_steps['model'],'threshold_objective','legacy')
    if len(np.unique(y))<2:
        return dict(阈值准则=objective,内层可评价=False,内层存在达标阈值=False,
                    内层所选阈值达标=False,阈值选择状态='单类内层，回退0.5',
                    内层未镀上召回率=np.nan,内层镀上召回率=np.nan,内层宏平均F1=np.nan)
    table=threshold_table(y,np.asarray(s));row=table.loc[np.isclose(table['阈值'],t)].iloc[0]
    feasible=bool(table['达到双类召回目标'].any());passed=bool(row['达到双类召回目标'])
    state=('约束满足' if feasible else '无可行阈值，最大化双类召回几何均值') if objective=='recall60_macro_f1' else '按原目标选择'
    return dict(阈值准则=objective,内层可评价=True,内层存在达标阈值=feasible,
                内层所选阈值达标=passed,阈值选择状态=state,
                内层未镀上召回率=float(row['未镀上召回率']),内层镀上召回率=float(row['镀上召回率']),
                内层宏平均F1=float(row['宏平均F1']))


def threshold_pair_base(name):
    return {'Fusion45_Ensemble_Recall60':'Fusion_Logistic45_TabICL55',
            'Fusion45_Ensemble_FailureCost15_Recall60':'Fusion45_Ensemble_FailureCost15'}.get(name,name)


def choose_threshold(y, s, model=None):
    if len(np.unique(y)) < 2:
        return 0.5
    table = threshold_table(y, s)
    est=model.named_steps['model'] if model is not None else None
    if getattr(est,'threshold_objective','legacy')=='recall60_macro_f1':
        return float(constrained_threshold_row(table)['阈值'])
    if getattr(est,'threshold_objective','legacy')=='macro_f1':
        # No outer labels or failure-count targets enter this ranking.
        return float(max((row['宏平均F1'],row['平衡准确率'],row['准确率'],
                          -abs(row['阈值']-.5),row['阈值'])
                         for row in table.to_dict('records'))[-1])
    if MODEL_SET in ('gpu_fusion','gpu_process','gpu_modules45'):
        return float(max((recognition_rank(y,(np.asarray(s)>=t).astype(int)),
                          -abs(t-.5),t) for t in table['阈值'])[2])
    ranks = [((int(row['达到双类召回目标']), row['双类召回几何均值'],
               row['平衡准确率'], row['宏平均F1']), -abs(row['阈值'] - 0.5), row['阈值'])
             for row in table.to_dict('records')]
    return float(max(ranks)[2])


def primary_validation_pool(model_set):
    # 模型集合名与模型族名不同；自定义候选集合统一选择mixed结果。
    if model_set=='focused': return 'fusion'
    if model_set in ('classic','network','foundation'): return model_set
    return 'mixed'


def select_inner(models, x, y, g, return_choices=False):
    if len(np.unique(g)) < 2 or len(np.unique(y)) < 2:
        first=(list(models.keys())[0],0.5)
        if not return_choices:
            return first
        pools={'mixed':list(models),
               **{family:[name for name in models if model_family(name)==family]
                  for family in ['classic','network','foundation','fusion','ensemble','embedding']}}
        pools.update({profile+'_fusion':[name for name in models if name.startswith(profile+'_Fusion_')]
                      for profile in ('original','process')})
        return {family:(names[0],0.5) for family,names in pools.items() if names}
    ranks = []
    for name, m in models.items():
        _, s = group_oof(m, x, y, g)
        threshold = choose_threshold(y, s, m)
        ranks.append((recognition_rank(y, (s >= threshold).astype(int)),
                      -abs(threshold - 0.5), name, threshold))
    if return_choices:
        pools={'mixed':ranks,
               **{family:[r for r in ranks if model_family(r[2])==family]
                  for family in ['classic','network','foundation','fusion','ensemble','embedding']}}
        pools.update({profile+'_fusion':[r for r in ranks if r[2].startswith(profile+'_Fusion_')]
                      for profile in ('original','process')})
        return {k:(max(v)[2],max(v)[3]) for k,v in pools.items() if v}
    best = max(ranks)
    return best[2], best[3]


def save_plots(out, y, p, s):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from sklearn.metrics import RocCurveDisplay, PrecisionRecallDisplay, ConfusionMatrixDisplay

        plots = [
            ('混淆矩阵', lambda ax: ConfusionMatrixDisplay.from_predictions(y, p, labels=[0, 1], ax=ax, cmap='Blues', colorbar=False)),
            ('ROC曲线', lambda ax: RocCurveDisplay.from_predictions(y, s, ax=ax) if len(np.unique(y)) == 2 else None),
            ('失败PR曲线', lambda ax: PrecisionRecallDisplay.from_predictions(1 - y, 1 - s, ax=ax) if len(np.unique(y)) == 2 else None)
        ]
        titles_map = {
            '混淆矩阵': 'Nested group CV confusion matrix',
            'ROC曲线': 'Nested group CV ROC',
            '失败PR曲线': 'Failure detection precision-recall'
        }
        for title, display in plots:
            fig, ax = plt.subplots(figsize=(6, 5))
            res = display(ax)
            if res is None:
                plt.close(fig)
                continue
            if title == '混淆矩阵':
                ax.set_xlabel('Predicted label (0=fail, 1=success)')
                ax.set_ylabel('True label')
            ax.set_title(titles_map[title])
            fig.tight_layout()
            fig.savefig(out / f'{title}.png', dpi=200)
            plt.close(fig)
    except ImportError:
        print('未安装matplotlib，跳过绘图')
    except Exception as e:
        print(f'绘制图表时发生异常：{e}，跳过绘图')

def write_quality(out, x, y, g, audit):
    q=out/'quality';q.mkdir(parents=True,exist_ok=True)
    audit.to_csv(q/'数据审核.csv',index=False,encoding='utf-8-sig')
    rows=[]
    for c in x:
        if c.startswith('原始__'): continue
        known=x[c].notna().to_numpy()
        rows.append(dict(字段=c,已知数=int(known.sum()),覆盖率=float(known.mean()),
                         失败覆盖率=float(known[y==0].mean()),成功覆盖率=float(known[y==1].mean())))
    pd.DataFrame(rows).to_csv(q/'字段质量.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame([dict(来源=k,记录数=int(np.sum(g==k)),失败数=int(np.sum((g==k)&(y==0))),
                        成功数=int(np.sum((g==k)&(y==1)))) for k in np.unique(g)]).to_csv(q/'来源分布.csv',index=False,encoding='utf-8-sig')


def optimization_audit(d, out):
    """仅核查；不按结果改标签，不虚构浓度，不把未知改成0。"""
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    groups={
        '镍源浓度':['镍源_gL原文','镍源_molL原文'],
        '次磷酸盐浓度':['次磷酸盐_gL','次磷酸盐_molL原文'],
        '络合剂浓度':['络合剂_gL原文','络合剂_molL原文'],
        '镀浴pH':['pH下限','pH上限'],
        '镀浴温度':['镀浴温度下限_C','镀浴温度上限_C'],
        '镀覆时间':['镀覆时间下限_min','镀覆时间上限_min'],
        'Pd催化浴浓度':['催化浴Pd_mmolL','催化剂浓度_pct原文'],
        '活化浴pH':['活化浴pH原文'],
        '催化浴时间':['催化浴时间_min','催化浴时间下限_min','催化浴时间上限_min'],
        'PI刻蚀时间':['PI刻蚀时间_min']}
    label=pd.to_numeric(series(d,TARGET),errors='coerce')
    known={k:pd.concat([exact_number(series(d,c)) for c in cols],axis=1).notna().any(axis=1)
           for k,cols in groups.items()}
    rows=[]
    for k, mask in known.items():
        rows.append(dict(关键字段=k,明确数=int(mask.sum()),覆盖率=float(mask.mean()),
            成功覆盖率=float(mask[label.eq(1)].mean()),失败覆盖率=float(mask[label.eq(0)].mean())))
    pd.DataFrame(rows).to_csv(out/'优化_关键字段覆盖率.csv',index=False,encoding='utf-8-sig')
    review_cols=[c for c in ['记录ID','分组ID',TARGET,'真实标签','预测标签','误判类型',
         '来源URL','证据位置','前处理','活化参数','催化剂原文','参数缺失及口径说明'] if c in d]
    review=d[review_cols].copy()
    review['待补齐字段']=['；'.join(k for k,mask in known.items() if not mask.iloc[i]) for i in range(len(d))]
    review['核查状态']='待原文或实验记录核查；不自动修改'
    review.to_csv(out/'优化_逐条字段核查.csv',index=False,encoding='utf-8-sig')
    if '误判类型' in review:
        review.loc[review['误判类型'].ne('正确')].to_csv(out/'优化_误判核查清单.csv',index=False,encoding='utf-8-sig')
    zeros=[]
    for c in NUMERIC+EXTRA_NUMERIC:
        for i in np.flatnonzero(exact_number(series(d,c)).eq(0).fillna(False).to_numpy(dtype=bool)):
            zeros.append(dict(记录ID=series(d,'记录ID').iloc[i],分组ID=series(d,'分组ID').iloc[i],
                字段=c,原值=series(d,c).iloc[i],核查要求='确认原文明确为0或未添加；未披露须保留缺失，不自动改写'))
    pd.DataFrame(zeros,columns=['记录ID','分组ID','字段','原值','核查要求']).to_csv(out/'优化_零值核查.csv',index=False,encoding='utf-8-sig')


def audit_nickel_fields(out, d, x):
    """分别审计原文非空、严格解析、冲突清理和最终输入；绝不补写浓度。"""
    rows = []
    for c in ['镍源_gL原文', '镍源_molL原文']:
        raw = series(d, c)
        nonempty = raw.notna() & raw.astype('string').str.strip().ne('').fillna(False)
        parsed = exact_number(raw)
        notes = series(d, '参数缺失及口径说明').fillna('').astype(str)
        conflict = notes.str.contains('冲突|矛盾') & notes.str.contains('镍|Ni')
        for i in range(len(d)):
            reason = ('原文缺失' if not nonempty.iloc[i] else
                      '非严格单一数字，保留原文待核查' if pd.isna(parsed.iloc[i]) else
                      '非有限数值' if not np.isfinite(float(parsed.iloc[i])) else
                      '镍源身份或口径冲突，隔离' if conflict.iloc[i] else '进入模型输入')
            rows.append(dict(有效记录序号=i+1, 记录ID=series(d,'记录ID').iloc[i],
                分组ID=d['分组ID'].iloc[i], 字段=c, 原文=raw.iloc[i],
                原文非空=bool(nonempty.iloc[i]), 严格解析值=parsed.iloc[i],
                模型输入值=x[c].iloc[i], 处理原因=reason))
    detail = pd.DataFrame(rows)
    detail.to_csv(out/'quality'/'镍源浓度逐条审计.csv',index=False,encoding='utf-8-sig')
    summary=[]
    for c, part in detail.groupby('字段',sort=False):
        summary.append(dict(字段=c,原文非空数=int(part['原文非空'].sum()),
            严格解析非空数=int(part['严格解析值'].notna().sum()),
            模型输入非空数=int(part['模型输入值'].notna().sum()),
            冲突隔离数=int(part['处理原因'].eq('镍源身份或口径冲突，隔离').sum())))
    raw_any = pd.concat([series(d,c).notna() & series(d,c).astype('string').str.strip().ne('').fillna(False)
                        for c in ['镍源_gL原文','镍源_molL原文']],axis=1).any(axis=1)
    summary.append(dict(字段='任一镍源浓度列（按记录合计）',原文非空数=int(raw_any.sum()),
        模型输入非空数=int(x[['镍源_gL原文','镍源_molL原文']].notna().any(axis=1).sum())))
    pd.DataFrame(summary).to_csv(out/'quality'/'镍源浓度审计汇总.csv',index=False,encoding='utf-8-sig')
    return summary


# 新增：基于留来源距离的工艺适用域，仅用于提示，不参与训练或改写模型分数。
DOMAIN_COLUMNS = ['镍源_gL原文','镍源_molL原文','次磷酸盐_gL','次磷酸盐_molL',
                  'pH下限','pH上限','镀浴温度下限_C','镀浴温度上限_C',
                  '镀覆时间下限_min','镀覆时间上限_min']

def domain_fit(x, groups):
    cols = [c for c in DOMAIN_COLUMNS if c in x.columns and x[c].notna().sum() >= 3 and x[c].nunique() >= 2]
    a = x[cols].to_numpy(dtype=float)
    if not cols:
        return dict(columns=[], values=[], scales=[], cutoff=None)
    scales = []
    for j in range(len(cols)):
        v = a[np.isfinite(a[:, j]), j]
        q = np.percentile(v, 75) - np.percentile(v, 25)
        scales.append(float(q if q > 1e-12 else max(np.std(v), 1e-12)))
    state = dict(columns=cols, values=a.tolist(), scales=scales, cutoff=None)
    dist, _ = domain_distance(state, x, np.asarray(groups), np.asarray(groups))
    valid = dist[np.isfinite(dist)]
    # 该分位数为经验提示阈值，不提供统计覆盖率保证。
    state['cutoff'] = float(np.quantile(valid, .90)) if len(valid) >= 5 else None
    return state

def domain_distance(state, x, reference_groups=None, query_groups=None):
    cols = state['columns']
    n = len(x)
    if not cols or not state['values']:
        return np.full(n, np.nan), np.zeros(n, dtype=int)
    ref = np.asarray(state['values'], dtype=float)
    query = x.reindex(columns=cols).to_numpy(dtype=float)
    scale = np.asarray(state['scales'], dtype=float)
    dist = np.full(n, np.nan)
    common_count = np.zeros(n, dtype=int)
    for i, row in enumerate(query):
        common = np.isfinite(ref) & np.isfinite(row)[None, :]
        count = common.sum(axis=1)
        delta = np.where(common, (ref-row)/scale, 0.)
        dd = np.sqrt((delta**2).sum(axis=1) / np.maximum(count, 1))
        dd[count < 2] = np.inf
        if reference_groups is not None and query_groups is not None:
            dd[np.asarray(reference_groups) == query_groups[i]] = np.inf
        if np.isfinite(dd).any():
            k = int(np.argmin(dd)); dist[i] = dd[k]; common_count[i] = count[k]
    return dist, common_count

def domain_status(distance, cutoff):
    if not np.isfinite(distance) or cutoff is None:
        return '信息不足，无法评估'
    return '偏离训练来源，建议复核' if distance > cutoff else '训练来源相近，仍需实验验证'

def domain_oof_report(x, y, g, pred, scores, out):
    records = []
    for group in np.unique(g):
        tr = g != group; te = ~tr
        state = domain_fit(x.loc[tr], g[tr])
        distances, counts = domain_distance(state, x.loc[te])
        for idx, dist, count in zip(np.flatnonzero(te), distances, counts):
            records.append(dict(有效记录序号=int(idx+1), 来源=str(group), 真实标签=int(y[idx]),
                预测标签=int(pred[idx]), 模型分数=float(scores[idx]), 工艺距离=dist,
                可比较字段数=int(count), 训练折距离阈值=state['cutoff'],
                适用域提示=domain_status(dist, state['cutoff'])))
    detail = pd.DataFrame(records).sort_values('有效记录序号')
    detail.to_csv(out/'适用域_留来源逐条评估.csv', index=False, encoding='utf-8-sig')
    rows = []
    for label, part in detail.groupby('适用域提示'):
        rows.append(dict(适用域提示=label, 样本数=len(part), 失败样本数=int((part['真实标签']==0).sum()),
            错误数=int((part['真实标签']!=part['预测标签']).sum()),
            准确率=float((part['真实标签']==part['预测标签']).mean()),
            未镀上召回率=(float((part.loc[part['真实标签']==0,'预测标签']==0).mean()) if (part['真实标签']==0).any() else np.nan)))
    pd.DataFrame(rows).to_csv(out/'适用域_分层表现.csv', index=False, encoding='utf-8-sig')

def source_bootstrap(y, p, s, g, repeats=2000, seed=42):
    """对既有外层OOF预测做来源簇bootstrap；不重训，不用于选模型/阈值。"""
    groups=np.unique(g)
    members=[np.flatnonzero(g==v) for v in groups]
    rng=np.random.default_rng(seed)
    keys=['准确率','平衡准确率','未镀上召回率','镀上召回率','宏平均F1','ROC_AUC','失败PR_AUC']
    draws={k:[] for k in keys}
    for _ in range(repeats):
        idx=np.concatenate([members[j] for j in rng.integers(0,len(groups),len(groups))])
        v=metrics(y[idx],p[idx],s[idx])
        for k in keys:
            if v[k] is not None and np.isfinite(v[k]): draws[k].append(v[k])
    point=metrics(y,p,s)
    return [dict(指标=k,点估计=point[k],CI95下限=float(np.percentile(draws[k],2.5)) if draws[k] else None,
        CI95上限=float(np.percentile(draws[k],97.5)) if draws[k] else None,
        有效重采样次数=len(draws[k]),请求重采样次数=repeats,来源数=len(groups),随机种子=seed,
        方法='来源簇百分位bootstrap；固定OOF预测，未重训；单类重采样的不可定义指标跳过') for k in keys]


def prediction_detail(d,y,p,s,thresholds):
    q=d.copy()
    q['有效记录序号']=np.arange(1,len(d)+1)
    q['真实标签']=y
    q['预测标签']=p
    q['镀上模型分数']=s
    q['分数说明']='未校准模型分数，不是真实成功概率'
    q['判定阈值']=thresholds
    q['误判类型']=np.select([(y==0)&(p==1),(y==1)&(p==0)],
        ['未镀上误判为镀上','镀上误判为未镀上'],default='正确')
    return q


def check_compute_device(device):
    """实际CUDA矩阵运算检查，防止只有可用标记但架构不兼容。"""
    info={'请求设备':device,'Logistic/SVC':'CPU','TabICLv2':'CPU','新增小型网络':'CPU'}
    if device=='cpu':
        print('显式CPU模式。',flush=True)
        return info
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError('缺少PyTorch，请在当前conda环境安装支持RTX 5060的CUDA版PyTorch。') from exc
    info.update(torch版本=torch.__version__,编译CUDA版本=torch.version.cuda,CUDA可用=torch.cuda.is_available())
    if not torch.cuda.is_available():
        if device=='cuda':
            raise RuntimeError('指定GPU但CUDA不可用。检查NVIDIA驱动和当前环境的CUDA版PyTorch；也可显式--device cpu。')
        print('auto未发现CUDA，使用CPU。',flush=True)
        return info
    try:
        prop=torch.cuda.get_device_properties(0)
        with torch.no_grad():
            test=torch.ones((32,32),device='cuda')
            value=float((test@test)[0,0].item())
            torch.cuda.synchronize()
        if value!=32.0: raise RuntimeError('CUDA矩阵检查值异常')
        info.update(TabICLv2='cuda',新增小型网络='cuda训练/CPU预测',设备名称=prop.name,显存GB=round(prop.total_memory/1024**3,2),
                    计算能力=list(torch.cuda.get_device_capability(0)),CUDA矩阵检查='通过')
    except Exception as exc:
        raise RuntimeError('CUDA实际运算失败，可能是驱动或PyTorch构建与显卡架构不兼容。'+str(exc)) from exc
    print('GPU检查通过：'+str(info['设备名称'])+'；选中的基础模型/小型网络可用CUDA训练，Logistic/SVC使用CPU。',flush=True)
    return info


def train(data, out):
    global FULL_X
    FULL_X=None
    OOF_CACHE.clear()
    FIT_DIAGNOSTICS.clear()
    ARCHITECTURE_DIAGNOSTICS.clear()
    SMALL_NETWORK_DIAGNOSTICS.clear()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    gpu_info=check_compute_device(FOUNDATION_DEVICE)
    (out/'GPU环境检查.json').write_text(json.dumps(gpu_info,ensure_ascii=False,indent=2),encoding='utf-8')
    d = read_csv(data)
    if TARGET not in d:
        raise ValueError('缺少目标列：' + TARGET)
    raw_count=len(d)
    d,label_audit=apply_label_policy(d,LABEL_POLICY)
    label_audit.to_csv(out/'标签与纳入审核.csv',index=False,encoding='utf-8-sig')
    y0 = pd.to_numeric(d[TARGET], errors='coerce')
    valid = y0.isin([0, 1])
    d = d.loc[valid].reset_index(drop=True)
    y = y0.loc[valid].astype(int).to_numpy()

    if '分组ID' not in d or (d['分组ID'].isna() | d['分组ID'].astype(str).str.strip().eq('')).any():
        raise ValueError('必须提供每条记录的分组ID（文献同族或实验批次），不能随机按行划分。')

    d['分组ID'] = d['分组ID'].astype(str).str.strip()
    g = d['分组ID'].to_numpy()
    x = features(d)

    # 同来源、同输入、同标签的条件去重；不可区分的冲突标签全部隔离，避免选择性保留。
    audit_x = (_original_features(d) if COHORT == 'original' else
               x[expanded_feature_columns()] if COHORT == 'expanded' else x)
    str_repr = audit_x.fillna('__NA__').astype(str).agg('|'.join, axis=1)
    key = str_repr + '|' + pd.Series(g, index=x.index)
    conflict = key.map(pd.DataFrame({'key': key, 'y': y}).groupby('key')['y'].nunique()).gt(1)
    dup = pd.DataFrame({'key': key, 'y': y}).duplicated()
    remove = conflict | dup

    audit = d.copy()
    audit['排除原因'] = np.where(conflict, '相同可用输入标签冲突', np.where(dup, '同来源相同可用输入和标签重复', ''))
    audit.to_csv(out / '数据审核.csv', index=False, encoding='utf-8-sig')

    d = d.loc[~remove].reset_index(drop=True)
    x = x.loc[~remove].reset_index(drop=True)
    y = y[~remove]
    g = g[~remove]

    if len(np.unique(y)) < 2 or len(np.unique(g)) < 3:
        raise ValueError('有效数据需要两种标签且至少3个来源分组。')

    x.to_csv(out / '模型输入特征.csv', index=False, encoding='utf-8-sig')
    d.to_csv(out / '有效训练记录.csv', index=False, encoding='utf-8-sig')

    write_quality(out, x, y, g, audit)
    nickel_audit = audit_nickel_fields(out, d, x)
    optimization_audit(d, out/'quality')
    if MODEL_SET=='gpu_process':
        encoded=process_features(d)
        audit_columns=[c for c in ['记录ID','分组ID','沉积体系','前处理','活化参数','催化剂原文']+PROCESS_INPUT_COLUMNS if c in d]
        pd.concat([d[audit_columns].reset_index(drop=True),encoded.reset_index(drop=True)],axis=1).to_csv(
            out/'quality'/'工艺特征编码审计.csv',index=False,encoding='utf-8-sig')
        pd.DataFrame([dict(特征=c,已知数=int(encoded[c].notna().sum()),缺失数=int(encoded[c].isna().sum()),
            非空唯一值数=int(encoded[c].nunique())) for c in encoded]).to_csv(
            out/'quality'/'工艺特征覆盖率.csv',index=False,encoding='utf-8-sig')
        (out/'quality'/'工艺特征定义.json').write_text(json.dumps(dict(
            特征分组=PROCESS_FEATURE_GROUPS,可选明确输入字段=PROCESS_INPUT_COLUMNS,
            三态规则='0=明确无、1=明确有、NaN=未知；类别检测0仅表示未命中其他已识别类别，不证明化学步骤不存在',
            净电荷规则='仅显式数值字段或催化剂括号外的2+、2-写法；不据配体名称/结果推断',
            路线规则='按沉积体系描述识别激光/图案/常规描述，不根据结果或来源推断',
            审计说明='ID/来源仅供审计，不进入模型；本批误判已用于提出特征假设，需要新来源确认'),ensure_ascii=False,indent=2),encoding='utf-8')
    x=add_model_context(x,d)
    x.to_csv(out/'模型输入特征.csv',index=False,encoding='utf-8-sig')
    FULL_X=x.copy()
    models = candidates()
    if MODEL_SET == 'expanded_full':
        required_fusions = {'Fusion_Logistic45_TabICL55', 'expanded_Ensemble_Logistic45_TabICL55', 'original_Fusion_SVC25_TabICL75'}
        missing_fusions = required_fusions - set(models)
        if missing_fusions:
            raise RuntimeError('expanded_full 候选集合缺少必要融合模型：' + ', '.join(sorted(missing_fusions)))
        print('已纳入关键融合对照：' + '；'.join(sorted(required_fusions)), flush=True)
    if any(isinstance(v,GroupAdaptiveFusionClassifier) for m in models.values() for v in m.get_params(deep=True).values()) and len(np.unique(g))<5:
        raise ValueError('含校准的嵌套门控/Stacking比较至少需要5个来源；请增加来源或用--models缩小候选。')
    # 先明确检查选中路线依赖；不能静默删除候选或换模型。
    import importlib.util
    required=set()
    for m in models.values():
        est=m.named_steps['model']
        if isinstance(est,CatBoostMixedClassifier):required.add('catboost')
        if isinstance(est,(TinyFocalPairClassifier,SmallProcessNetwork)):required.add('torch')
        if isinstance(est,SmallTabNetClassifier):required.update(['torch','pytorch_tabnet'])
        if 'encode' in m.named_steps:required.add('sentence_transformers')
    def foundation_dependencies(model):
        if isinstance(model, FrozenFoundationClassifier):
            required.update(['torch', {'tabpfn35':'tabpfn','tabpfn2':'tabpfn','tabpfn25':'tabpfn',
                'tabpfn3':'tabpfn','tabdpt13':'tabdpt','tabdpt':'tabdpt'}.get(model.backend,model.backend)])
        elif isinstance(model, Pipeline):
            for _, step in model.steps: foundation_dependencies(step)
        elif isinstance(model, MultiScoreFusionClassifier):
            for step in model.estimators: foundation_dependencies(step)
        elif isinstance(model, NestedStudentClassifier):
            if model.teacher is not None: foundation_dependencies(model.teacher)
        elif isinstance(model, (GroupPlattClassifier,FoldCostSVCClassifier,TrainingWeight45Classifier,BayesianShrinkage45Classifier)):
            foundation_dependencies(model.estimator)
        elif isinstance(model, (AnchoredResidual45Classifier,ConfidenceGatedResidual45Classifier)):
            foundation_dependencies(model.logistic); foundation_dependencies(model.tabicl)
        elif isinstance(model, (WeightedFusionClassifier,GroupAdaptiveFusionClassifier)):
            foundation_dependencies(model.svc); foundation_dependencies(model.tabicl)
    for model in models.values(): foundation_dependencies(model)
    missing=[name for name in sorted(required) if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError('选中候选缺少依赖: '+','.join(missing)+'；请按随附运行说明安装所选模型依赖，或缩小 --models')
    (out/'网络结构与验证说明.json').write_text(json.dumps(dict(
        候选列表=list(models),预训练版本='TabPFN35=ModelVersion.V3_5；TabFM=v1.0.0 PyTorch；TabDPT13=包1.3.*；官方冻结权重',
        文本字段=list(TEXT_COLUMNS),文本编码器=TEXT_MODEL,文本PCA维数上限=8,
        成对网络='训练折原始数值→插补/缩放/PCA≤8→16 Tanh→8 Tanh→1 logit',
        成对规则='仅本训练折同来源成功/失败配对；各来源排序损失等权；不增加独立样本数',
        损失='类别加权Focal或BCE + 0.2 Margin Ranking；无有效对时仅分类',
        TabNet='n_d=n_a=4，n_steps=2，类别平衡；实验候选，不保证小样本优势',
        新增网络='SmallMLP 16→8；SmallResNet 16宽×2残差块→8；FeatureGatedMLP 输入门控8维瓶颈→16→8；自定义轻量实现非官方复现',
        新增网络输入=expanded_feature_columns(),新增优化器='AdamW lr=0.003 weight_decay=0.03 dropout=0.15；按训练折类别计数加权BCE；梯度裁剪1.0',
        模块设计_45_55={
            '原始基线':'Logistic C=0.1与冻结TabICLv2，固定Logit权重0.45/0.55；原模型阈值目标保持Macro-F1',
            '置信度门控残差':'仅用训练折来源OOF基础模型分数学习低维残差；门控输入为锚点置信度、模型分歧及其交互；L2收缩残差',
            '贝叶斯式收缩':'训练来源数G/(G+8)收缩校准修正/残差；属于经验贝叶斯式正则，不宣称完整贝叶斯后验',
            '来源均衡':'只用当前训练折的来源样本数生成权重；来源ID不作为预测特征',
            '失败代价':'只对标签0（未镀上）施加1.5倍代价；仅在当前训练折计算权重',
            '既有实验对照':'Teacher残差模型、Logistic_hard、Logistic_distilled、MLP8_hard、MLP8_distilled重新放入相同外层留来源折；蒸馏软标签在每个内层训练子集内重新交叉拟合；为控制计算量，学生reg固定0.1，hard仅比较是否类别平衡，distilled另比较alpha=0.25/0.5/0.75',
            '阈值目标':'新增模块在内层留来源OOF上选择阈值；优先满足双类召回下限，并优先未镀上召回率'
        },
        验证='外层LeaveOneGroupOut评估；每个外层训练集内再做留来源OOF选阈值/拟合元模块；外层留出来源不参与拟合。插补/缩放仅在各训练折拟合；最终提升仍需新来源确认'),ensure_ascii=False,indent=2),encoding='utf-8')
    if MODEL_SET in ('modules','modules45'):
        print('模块对比共%d个候选；新增门控残差/收缩包含额外留来源交叉拟合，运行时间会增加。'%len(models),flush=True)
    # 在比较开始前检查依赖/API；下载或认证失败会明确停止，绝不静默换成其他模型。
    for name, m in models.items():
        est = m.named_steps['model']
        if isinstance(est, FrozenFoundationClassifier):
            print('检查官方模型接口: '+name, flush=True)
            est._make_backend()
    table = []
    for name, m in models.items():
        print(f'候选模型比较: {name}', flush=True)
        p, s = group_oof(m, x, y, g)
        threshold = choose_threshold(y, s, m)
        table.append(dict(
            模型=name,
            内层探索阈值=threshold,
            评价用途='探索比较；参与模型选择，非独立最终成绩',
            **metrics(y, (s >= threshold).astype(int), s)
        ))
    baseline = np.ones(len(y), int)
    table.append(dict(模型='全部预测镀上', 评价用途='朴素基线', **metrics(y, baseline, baseline.astype(float))))
    pd.DataFrame(table).to_csv(out / '模型比较.csv', index=False, encoding='utf-8-sig')

    pred = np.zeros(len(y), int)
    scores = np.zeros(len(y))
    fold_thresholds = np.zeros(len(y))
    chosen = []
    family_predictions={}
    family_scores={}
    family_choices=[]
    individual_predictions = {name: np.zeros(len(y),int) for name in models}
    individual_scores = {name: np.zeros(len(y),float) for name in models}
    individual_choices = []
    individual_thresholds = {name: np.zeros(len(y),float) for name in models}
    logo = LeaveOneGroupOut()
    for i, (tr, te) in enumerate(logo.split(x, y, g), 1):
        test_group = g[te][0]
        print(f'外层验证 {i}/{len(np.unique(g))}: 留出 {test_group}', flush=True)
        choices=select_inner(models,x.iloc[tr],y[tr],g[tr],return_choices=True)
        # focused的主流程属于fusion族，且该集合中只有预先冻结的25/75权重。
        primary=primary_validation_pool(MODEL_SET)
        name,threshold=choices[primary]
        score_cache={}
        base_score_cache={}
        for family,(selected,t) in choices.items():
            if selected not in score_cache:
                key=threshold_pair_base(selected)
                if key not in base_score_cache:
                    fitted=fit_safe(models[selected],x.iloc[tr],y[tr])
                    base_score_cache[key]=score1(fitted,x.iloc[te])
                    release_foundation_backends(fitted)
                score_cache[selected]=base_score_cache[key]
            family_predictions.setdefault(family,np.zeros(len(y),int))[te]=(score_cache[selected]>=t).astype(int)
            family_scores.setdefault(family,np.zeros(len(y),float))[te]=score_cache[selected]
            family_choices.append(dict(候选集合=family,留出来源=test_group,
                内层选择模型=selected,内层选择阈值=t,
                训练失败数=int(np.sum(y[tr]==0)),测试失败数=int(np.sum(y[te]==0))))
        # 每个固定候选独立评估，阈值仅由该外层训练集的内层OOF确定。
        for candidate, m in models.items():
            _, inner_s = group_oof(m, x.iloc[tr], y[tr], g[tr])
            t = choose_threshold(y[tr], inner_s, models[candidate])
            if candidate not in score_cache:
                key=threshold_pair_base(candidate)
                if key not in base_score_cache:
                    fitted=fit_safe(m,x.iloc[tr],y[tr])
                    base_score_cache[key]=score1(fitted,x.iloc[te])
                    release_foundation_backends(fitted)
                score_cache[candidate]=base_score_cache[key]
            individual_thresholds[candidate][te] = t
            individual_scores[candidate][te] = score_cache[candidate]
            individual_predictions[candidate][te] = (score_cache[candidate] >= t).astype(int)
            individual_choices.append(dict(模型=candidate, 留出来源=test_group, 内层阈值=t,
                **threshold_audit(y[tr],inner_s,m,t)))
        scores[te]=score_cache[name]
        pred[te]=(scores[te]>=threshold).astype(int)
        fold_thresholds[te]=threshold
        chosen.append(dict(留出来源=test_group,内层选择模型=name,
            内层选择阈值=threshold,训练失败数=int(np.sum(y[tr]==0)),
            测试失败数=int(np.sum(y[te]==0))))

    individual_rows = []
    for candidate in models:
        ss = individual_scores[candidate]
        for mode, pp in [('默认阈值0.5', (ss >= .5).astype(int)),
                         ('内层选择阈值', individual_predictions[candidate])]:
            individual_rows.append(dict(模型=candidate, 模型族=model_family(candidate),
                阈值方案=mode, 评价用途='固定候选外层留来源验证；事后选最佳仍有选择偏差', **metrics(y,pp,ss)))
    pd.DataFrame(individual_rows).to_csv(out/'各模型独立嵌套验证对比.csv',index=False,encoding='utf-8-sig')
    if MODEL_SET in ('gpu_fusion','gpu_process','gpu_modules45','modules45'):
        comparison=pd.DataFrame(individual_rows)
        def weights_for(name):
            est=models[name].named_steps['model']
            if isinstance(est,(ShrinkCalibration45Classifier,BayesianShrinkage45Classifier,ConfidenceGatedResidual45Classifier,AnchoredResidual45Classifier)):
                return (.45,0.,.55)
            if isinstance(est,MultiScoreFusionClassifier):
                return (est.weights[0],0.,est.weights[1]) if len(est.weights)==2 else tuple(est.weights)
            if isinstance(est,WeightedFusionClassifier):
                return (0.,float(est.svc_weight),float(1-est.svc_weight))
            if name=='original_Logistic_C0.1': return (1.,0.,0.)
            if name=='original_TabICLv2': return (0.,0.,1.)
            if name=='original_Fusion_SVC25_TabICL75': return (0.,.25,.75)
            return (np.nan,np.nan,np.nan)
        for i,col in enumerate(['Logistic权重','SVC权重','TabICLv2权重']):
            comparison[col]=comparison['模型'].map(lambda n:weights_for(n)[i])
        def fusion_space_label(name):
            est=models[name].named_steps['model']
            if isinstance(est,ShrinkCalibration45Classifier): return 'logit+收缩校准'
            if isinstance(est,BayesianShrinkage45Classifier): return '45/55基线+来源OOF校准收缩'
            if isinstance(est,ConfidenceGatedResidual45Classifier): return '45/55 logit锚点+置信度门控残差'
            if isinstance(est,AnchoredResidual45Classifier): return '45/55锚点+训练来源OOF残差（既有教师结构）'
            if isinstance(est,NestedStudentClassifier): return '交叉拟合软标签蒸馏' if est.distilled else '硬标签学生网络/逻辑模型'
            return getattr(est,'fusion_space','score')
        comparison['融合空间']=comparison['模型'].map(fusion_space_label)
        comparison['内层阈值准则']=comparison['模型'].map(lambda n:getattr(models[n].named_steps['model'],'threshold_objective','legacy'))
        comparison['达到双类召回目标']=(comparison['未镀上召回率']>=MIN_FAILURE_RECALL)&(comparison['镀上召回率']>=MIN_SUCCESS_RECALL)
        for reference_name in ['original_Logistic_C0.1','original_Fusion_SVC25_TabICL75']:
            ref=comparison[comparison['模型']==reference_name].set_index('阈值方案')
            if len(ref):
                for metric in ['FN','FP','宏平均F1']:
                    comparison[metric+'_相对'+reference_name]=comparison.apply(
                        lambda row:row[metric]-ref.loc[row['阈值方案'],metric],axis=1)
        comparison.to_csv(out/'融合权重实验对比.csv',index=False,encoding='utf-8-sig')
        if MODEL_SET in ('gpu_process','gpu_modules45','modules45'):
            ref_name='Fusion45_Ensemble_Recall60' if MODEL_SET=='modules45' else 'Fusion_Logistic45_TabICL55'
            ref=comparison[comparison['模型']==ref_name].set_index('阈值方案')
            comparison['模块']=comparison['模型'].map(lambda n:n.removeprefix('Fusion45_Ensemble_') if n.startswith('Fusion45_Ensemble_') else ('蒸馏实验对照' if ('_hard' in n or '_distilled' in n) else ('既有教师模型' if n.startswith('Teacher_') else '基线模型')))
            comparison['特征组']=comparison['模型'].map(lambda n:n.split('_')[-1] if n.startswith('Ablation45_') else '原始基线')
            for metric in ['准确率','平衡准确率','未镀上召回率','镀上召回率','宏平均F1','FN','FP']:
                comparison[metric+'_相对45_55变化']=comparison.apply(
                    lambda row:row[metric]-ref.loc[row['阈值方案'],metric],axis=1)
            comparison.to_csv(out/('45融合模块消融对比.csv' if MODEL_SET=='modules45' else '45融合阈值策略对比.csv' if MODEL_SET=='gpu_modules45' else '工艺特征消融对比.csv'),index=False,encoding='utf-8-sig')
            reference_pred=individual_predictions[ref_name]
            reference_wrong=reference_pred!=y
            changes=[];source_rows=[]
            for candidate in models:
                pp=individual_predictions[candidate];wrong=pp!=y
                for j in range(len(y)):
                    changes.append(dict(模型=candidate,记录ID=d.iloc[j].get('记录ID',j+1),分组ID=g[j],
                        真实标签=int(y[j]),原45_55预测=int(reference_pred[j]),本模型预测=int(pp[j]),
                        镀上分数=float(individual_scores[candidate][j]),内层阈值=float(individual_thresholds[candidate][j]),
                        变化=('纠正原误判' if reference_wrong[j] and not wrong[j] else
                              '新增误判' if not reference_wrong[j] and wrong[j] else
                              '仍然误判' if wrong[j] else '保持正确')))
                for group in np.unique(g):
                    sel=g==group
                    source_rows.append(dict(模型=candidate,留出来源=group,样本数=int(sel.sum()),
                        原45_55误判数=int(reference_wrong[sel].sum()),本模型误判数=int(wrong[sel].sum()),
                        纠正数=int((reference_wrong[sel]&~wrong[sel]).sum()),
                        新增误判数=int((~reference_wrong[sel]&wrong[sel]).sum())))
            pd.DataFrame(changes).to_csv(out/('45融合模块误判变化.csv' if MODEL_SET=='modules45' else '45融合阈值误判变化.csv' if MODEL_SET=='gpu_modules45' else '工艺消融误判变化.csv'),index=False,encoding='utf-8-sig')
            pd.DataFrame(source_rows).to_csv(out/('45融合模块来源表现.csv' if MODEL_SET=='modules45' else '45融合阈值来源表现.csv' if MODEL_SET=='gpu_modules45' else '工艺消融来源表现.csv'),index=False,encoding='utf-8-sig')
    if MODEL_SET=='modules':
        comparison=pd.DataFrame(individual_rows)
        baseline_name='original_Fusion_SVC25_TabICL75'
        baseline_rows=comparison[comparison['模型'].eq(baseline_name)].set_index('阈值方案')
        # 与同一外层折、同一阈值策略的固定25/75基线比较；不自动宣称胜出。
        for metric in ['准确率','平衡准确率','未镀上召回率','镀上召回率','Brier分数','LogLoss']:
            if len(baseline_rows):
                comparison[metric+'_相对25_75变化']=comparison.apply(
                    lambda row:row[metric]-baseline_rows.loc[row['阈值方案'],metric],axis=1)
        comparison['校准指标解读']='Brier/LogLoss越小越好；加权/融合后仍需检查校准'
        comparison.to_csv(out/'模块消融对比.csv',index=False,encoding='utf-8-sig')
        (out/'模块运行说明.txt').write_text(
            '主要查看模块消融对比.csv和各模型独立嵌套验证对比.csv。\n'
            '每个候选包含默认0.5与内层选阈值两行；只在相同阈值策略间比较。\n'
            '相对25_75变化为比例差，乘100是百分点；Brier/LogLoss负差表示改善。\n'
            'Calibrated为各组件分别做来源OOF Platt校准；Gating为样本自适应权重；\n'
            'OOFStacking为C=.1强正则Logistic元学习器。二者权重均不固定25/75。\n'
            'Cost1.5/Cost2在SVC的训练折balanced权重上提高失败代价；组合元模型也用失败代价2。\n'
            'Logistic10_SVC22p5_ICL67p5严格采用10%/22.5%/67.5%。\n'
            'model.joblib是全数据内层选择的最终模型，candidate_models.joblib包含全部候选。\n'
            '评估摘要的嵌套留来源验证评估整个选模流程；事后按外层表格挑最高者会有选择偏差。\n'
            '未校准分数与校准估计统称模型分数，不应把一次高分当作保证成功的概率。\n'
            '注意：提高未镀上召回需提高成功分数判定阈值，降低阈值通常会增加预测镀上。\n',encoding='utf-8')

    pd.DataFrame(individual_choices).to_csv(out/'各模型内层阈值.csv',index=False,encoding='utf-8-sig')
    audit_df=pd.DataFrame(individual_choices)
    audit_df.groupby('模型').agg(外层折数=('留出来源','size'),
        内层可评价折数=('内层可评价','sum'),内层存在达标阈值折数=('内层存在达标阈值','sum'),
        内层所选阈值达标折数=('内层所选阈值达标','sum')).reset_index().to_csv(
            out/'阈值策略内层达标汇总.csv',index=False,encoding='utf-8-sig')

    fixed_metrics = {name: metrics(y,individual_predictions[name],individual_scores[name]) for name in models}
    if MODEL_SET == 'focused':
        focused_order=['original_Fusion_SVC25_TabICL75','original_Pairwise_Focal',
                       'original_SVC_RBF','original_TabICLv2','ablation_Ensemble_UV_SVC25_TabICL75',
                       'ablation_Ensemble_Activation_SVC25_TabICL75','ablation_Ensemble_Ligand_SVC25_TabICL75']
        pd.DataFrame([dict(角色=('主模型' if name==focused_order[0] else
                                     '神经网络对照' if name==focused_order[1] else
                                     '诊断基线' if name in focused_order[2:4] else '优化实验对照'),
                                模型=name,**fixed_metrics[name])
                      for name in focused_order]).to_csv(
            out/'精简候选外层对比.csv',index=False,encoding='utf-8-sig')
        baseline_metrics=fixed_metrics[focused_order[0]]
        pd.DataFrame([dict(特征组=tag,模型=name,
            平衡准确率变化=fixed_metrics[name]['平衡准确率']-baseline_metrics['平衡准确率'],
            未镀上召回率变化=fixed_metrics[name]['未镀上召回率']-baseline_metrics['未镀上召回率'],
            镀上召回率变化=fixed_metrics[name]['镀上召回率']-baseline_metrics['镀上召回率'],
            **fixed_metrics[name]) for tag,name in zip(['UV三态','活化三态','Pd配体'],focused_order[4:])
        ]).to_csv(out/'单组特征增量对比.csv',index=False,encoding='utf-8-sig')
    source_rows=[]
    ci_rows=[]
    report_runs = {'动态_'+k:(family_predictions[k],family_scores[k]) for k in family_predictions}
    report_runs.update({'固定_'+k:(individual_predictions[k],individual_scores[k]) for k in models})
    for label,(pp,ss) in report_runs.items():
        for group in np.unique(g):
            mask=g==group
            source_rows.append(dict(评估方案=label,来源=group,记录数=int(mask.sum()),
                失败数=int(np.sum(y[mask]==0)),成功数=int(np.sum(y[mask]==1)),**metrics(y[mask],pp[mask],ss[mask])))
        print('来源bootstrap: '+label,flush=True)
        ci_rows.extend([dict(评估方案=label,**v) for v in source_bootstrap(y,pp,ss,g,BOOTSTRAP_REPEATS,BOOTSTRAP_SEED)])
    pd.DataFrame(source_rows).to_csv(out/'固定与动态_各来源识别指标.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(ci_rows).to_csv(out/'按来源bootstrap置信区间.csv',index=False,encoding='utf-8-sig')
    for candidate in models:
        detail=prediction_detail(d,y,individual_predictions[candidate],individual_scores[candidate],individual_thresholds[candidate])
        detail.to_csv(out/(candidate+'_固定模型外层逐条预测.csv'),index=False,encoding='utf-8-sig')
        detail.loc[detail['误判类型'].ne('正确')].to_csv(out/(candidate+'_固定模型误判明细.csv'),index=False,encoding='utf-8-sig')
    domain_oof_report(x, y, g, pred, scores, out)
    final_domain = domain_fit(x, g)
    result = metrics(y, pred, scores)
    q = d[['记录ID', '分组ID']].copy() if '记录ID' in d else pd.DataFrame({'分组ID': d['分组ID']})
    q['真实标签'] = y
    q['嵌套验证预测'] = pred
    q['镀上模型分数'] = scores
    q['判定阈值'] = fold_thresholds
    q['误判类型'] = np.select([(y == 0) & (pred == 1), (y == 1) & (pred == 0)],
                             ['未镀上误判为镀上', '镀上误判为未镀上'], default='正确')
    q.to_csv(out / '嵌套验证逐条预测.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(chosen).to_csv(out / '验证分组.csv', index=False, encoding='utf-8-sig')

    if MODEL_SET == 'focused':
        winner='original_Fusion_SVC25_TabICL75'
        _, focused_oof=group_oof(models[winner],x,y,g)
        final_threshold=choose_threshold(y,focused_oof,models[winner])
    else:
        winner, final_threshold = select_inner(models, x, y, g)
    model = release_foundation_backends(fit_safe(models[winner], x, y))
    _, final_oof = group_oof(models[winner], x, y, g)
    pd.DataFrame([dict(模型=winner,内层阈值=final_threshold,**threshold_audit(y,final_oof,models[winner],final_threshold))]).to_csv(out/'最终阈值选择说明.csv',index=False,encoding='utf-8-sig')
    threshold_table(y, final_oof).to_csv(out / '最终模型内层阈值扫描.csv', index=False, encoding='utf-8-sig')
    fusion_models={k:v for k,v in models.items() if model_family(k)=='fusion'}
    if fusion_models:
        fusion_name, fusion_threshold = select_inner(fusion_models, x, y, g)
        fusion_weight = fusion_models[fusion_name].named_steps['model'].svc_weight
        fusion_fitted = fit_safe(fusion_models[fusion_name], x, y)
        _, fusion_oof = group_oof(fusion_models[fusion_name], x, y, g)
        fusion_scan=[]
        for key, candidate in fusion_models.items():
            _, ss=group_oof(candidate,x,y,g)
            scan=threshold_table(y,ss)
            scan.insert(0,'SVC权重',candidate.named_steps['model'].svc_weight)
            scan.insert(0,'模型',key)
            fusion_scan.append(scan)
        pd.concat(fusion_scan,ignore_index=True).to_csv(out/'融合模型内层权重阈值扫描.csv',index=False,encoding='utf-8-sig')
        joblib.dump(dict(schema_version=4,model=fusion_fitted,features=list(x.columns),
            ranges=numeric_ranges(x),
            threshold=fusion_threshold,summary={'模型':fusion_name,'SVC权重':fusion_weight,
            'TabICLv2权重':1-fusion_weight,'融合流程外层验证':metrics(y,family_predictions['fusion'],family_scores['fusion']),
            '分数说明':'未校准融合分数，不能解释为成功概率'}),out/'fusion_model.joblib')
        if MODEL_SET == 'focused':
            focused_bundle=dict(schema_version=4,model=fusion_fitted,features=list(x.columns),
                ranges=numeric_ranges(x),threshold=fusion_threshold,
                summary={'模型':fusion_name,'角色':'精简方案固定主模型',
                'SVC权重':fusion_weight,'TabICLv2权重':1-fusion_weight,
                '外层留来源验证':metrics(y,family_predictions['fusion'],family_scores['fusion']),
                '说明':'权重依据既往探索冻结；当前数据重复评估不构成独立确认，需用新来源验证。',
                '分数说明':'未校准融合分数，不能解释为成功概率'})
            joblib.dump(focused_bundle,out/'focused_primary_model.joblib')
            (out/'精简方案说明.json').write_text(json.dumps({
                '主模型':fusion_name,'固定权重':{'SVC':fusion_weight,'TabICLv2':1-fusion_weight},
                '神经网络对照':'original_Pairwise_Focal','诊断基线':['original_SVC_RBF','original_TabICLv2'],
                '优化实验对照':['ablation_Ensemble_UV_SVC25_TabICL75','ablation_Ensemble_Activation_SVC25_TabICL75','ablation_Ensemble_Ligand_SVC25_TabICL75'],
                '实验规则':'原始特征分别仅加UV三态、活化三态或Pd配体；固定相同25/75权重、同样本及同来源划分',
                '校准规则':'仅使用当前训练来源的留来源OOF分数拟合正则化逻辑回归；不得使用外层测试标签',
                '选择规则':'主模型固定，不在外层验证中从四个模型动态挑选',
                '验证限制':'方案由既往同一数据结果确定，性能提升必须由未参与选择的新来源确认'
            },ensure_ascii=False,indent=2),encoding='utf-8')
        comparison=[dict(方案='融合_内层选择权重及阈值',**metrics(y,family_predictions['fusion'],family_scores['fusion']))]
        comparison.extend(dict(方案=k,**fixed_metrics[k]) for k in ('original_SVC_RBF','original_TabICLv2','process_SVC_RBF','process_TabICLv2') if k in fixed_metrics)
        comparison.extend(dict(方案=profile+'_fusion_内层选择权重阈值',**metrics(y,family_predictions[profile+'_fusion'],family_scores[profile+'_fusion'])) for profile in ('original','process') if profile+'_fusion' in family_predictions)
        pd.DataFrame(comparison).to_csv(out/'融合与单模型外层对比.csv',index=False,encoding='utf-8-sig')
        fusion_detail=prediction_detail(d,y,family_predictions['fusion'],family_scores['fusion'],np.zeros(len(y)))
        fusion_choices={r['留出来源']:r for r in family_choices if r['候选集合']=='fusion'}
        fusion_detail['判定阈值']=[fusion_choices[group]['内层选择阈值'] for group in g]
        fusion_detail['内层选择模型']=[fusion_choices[group]['内层选择模型'] for group in g]
        fusion_detail['SVC权重']=[models[fusion_choices[group]['内层选择模型']].named_steps['model'].svc_weight for group in g]
        fusion_detail.to_csv(out/'融合模型外层逐条预测.csv',index=False,encoding='utf-8-sig')
        optimization_audit(fusion_detail, out/'quality')
    selected_inner = metrics(y, (final_oof >= final_threshold).astype(int), final_oof)
    # 外层各折模型可能不同，跨折拼接分数的AUC只作辅助诊断。
    pd.DataFrame([dict(来源=group, **metrics(y[g == group], pred[g == group], scores[g == group]))
                  for group in np.unique(g)]).to_csv(out / '各来源识别指标.csv', index=False, encoding='utf-8-sig')
    family_metrics={family:metrics(y,family_predictions[family],family_scores[family]) for family in family_predictions}
    pd.DataFrame([dict(候选集合=family,**v) for family,v in family_metrics.items()]).to_csv(out/'候选集合嵌套验证对比.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(family_choices).to_csv(out/'候选集合验证分组.csv',index=False,encoding='utf-8-sig')
    for family in family_predictions:
        fq=q[['记录ID','分组ID','真实标签']].copy() if '记录ID' in q else q[['分组ID','真实标签']].copy()
        fq['预测标签']=family_predictions[family]
        fq['镀上模型分数']=family_scores[family]
        fq.to_csv(out/(family+'_嵌套验证逐条预测.csv'),index=False,encoding='utf-8-sig')
    negative_groups = len(np.unique(g[y == 0]))
    bath_known = x[['镍源_gL原文', '镍源_molL原文']].notna().any(axis=1)

    summary = dict(
        固定TabICLv2嵌套验证={k:v for k,v in fixed_metrics.items() if '_TabICLv2' in k},
        固定候选嵌套验证=fixed_metrics,
        主研究模型说明=('45/55基线与置信度门控残差、来源级收缩、来源均衡和失败代价的预先固定消融；所有模块均嵌套留来源验证，仍需新来源确认。' if MODEL_SET=='modules45' else '两个45/55模型×Macro-F1/双类召回约束两种阈值策略，需新来源验证。' if MODEL_SET=='gpu_modules45' else '45/55固定Logit权重；三组工艺特征独立消融，原45/55为主比较基线；新来源仍需独立验证。' if MODEL_SET=='gpu_process' else '预先固定七个候选（含两个Macro-F1阈值方案）；仅内层选择权重和阈值；外层评价选择流程，新来源仍需独立验证。' if MODEL_SET in ('gpu_fusion','gpu_process','gpu_modules45') else '固定original_TabICLv2与process_TabICLv2分别报告；foundation为TabICLv2特征方案内层选择流程（research集合）；若候选未包含则不报告；本轮为查看既往结果后指定的再次验证，仍需新来源独立验证。'),
        内层阈值网格=[float(v) for v in np.round(np.arange(.30,.851,.05),2)],
        镍源浓度审计=nickel_audit,
        来源bootstrap置信区间=ci_rows,
        基础模型说明='选中预训练基础模型时官方权重冻结；新增SmallMLP/SmallResNet/FeatureGatedMLP为从头训练的自定义小网络。',
        基础模型候选数=sum(model_family(name)=='foundation' for name in models),
        基础模型设备=FOUNDATION_DEVICE,
        包版本=package_versions(),
        预训练配置={name:m.named_steps['model'].get_params(deep=False) for name,m in models.items()
                    if isinstance(m.named_steps['model'],FrozenFoundationClassifier)},
        样本去重口径=COHORT,
        候选集合=MODEL_SET,
        神经网络候选数=sum(model_family(name)=='network' for name in models),
        输入原始行数=raw_count,标签策略=LABEL_POLICY,标签审核排除数=raw_count-len(d)-int(np.sum(remove)),
        候选集合嵌套验证=family_metrics,
        运行环境={'Python':platform.python_version(),'scikit-learn':sklearn.__version__},
        原始有标签记录=int(np.sum(valid)),
        有效记录=len(y),
        去重或冲突隔离=int(np.sum(remove)),
        有效镀上数=int(np.sum(y == 1)),
        有效失败数=int(np.sum(y == 0)),
        失败来源数=negative_groups,
        来源总数=len(np.unique(g)),
        明确镍源浓度记录=int(np.sum(bath_known)),
        明确镍源浓度失败数=int(np.sum(bath_known & (y == 0))),
        最终全数据模型=winner,
        最终决策阈值=final_threshold,
        嵌套留来源验证=result,
        内层召回目标={'未镀上': MIN_FAILURE_RECALL, '镀上': MIN_SUCCESS_RECALL},
        最终融合权重=(list(models[winner].named_steps['model'].weights) if isinstance(models[winner].named_steps['model'],MultiScoreFusionClassifier) else ([1.,0.,0.] if winner=='original_Logistic_C0.1' else ([0.,.25,.75] if winner=='original_Fusion_SVC25_TabICL75' else None))),
        最终内层是否达到目标=bool(selected_inner['未镀上召回率'] >= MIN_FAILURE_RECALL and selected_inner['镀上召回率'] >= MIN_SUCCESS_RECALL),
        外层是否达到目标=bool(result['未镀上召回率'] >= MIN_FAILURE_RECALL and result['镀上召回率'] >= MIN_SUCCESS_RECALL),
        选择规则=('双类召回达标后优先未镀上召回率，再看宏F1；未达标回退双类召回几何均值' if MODEL_SET=='modules45' else '双类召回达标后优先准确率；未达标回退几何均值' if MODEL_SET in ('gpu_fusion','gpu_process','gpu_modules45') else '双类召回达标后优先几何均值'),
        各候选阈值准则={name:getattr(m.named_steps['model'],'threshold_objective','legacy') for name,m in models.items()},
        最终融合空间=getattr(models[winner].named_steps['model'],'fusion_space','score'),
        最终阈值准则=getattr(models[winner].named_steps['model'],'threshold_objective','legacy'),
        GPU环境=gpu_info,
        分数说明='含Calibrated名称的候选使用训练来源OOF Platt校准；其他为模型分数。代价加权或再次融合后的输出不保证概率校准，须检查外层Brier/LogLoss。外层拼接AUC仅作辅助；未达召回目标时退回几何均值最高候选。',
        有效数据全部预测镀上基线=metrics(y, baseline, baseline.astype(float)),
        结论='是否增强识别能力应比较相同数据上的嵌套验证双类召回率、精确率与几何均值；最低召回目标不是保证；校准是否有效须看外层Brier/LogLoss，新来源实验才是最终验证。'
    )
    (out / '评估摘要.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    joblib.dump(dict(
        schema_version=4,
        applicability_domain=final_domain,
        model=model,
        features=list(x.columns),
        ranges=numeric_ranges(x),
        summary=summary,
        threshold=final_threshold
    ), out / 'model.joblib')

    pd.DataFrame(columns=list(dict.fromkeys(NUMERIC + EXTRA_NUMERIC + EXPANDED_NUMERIC + EXPANDED_TEXT_INPUTS + ['镍离子_molL_标准'] + list(TEXT_COLUMNS) + PROCESS_INPUT_COLUMNS + ['镍源名称原文', '参数缺失及口径说明']))).to_csv(
        out / '新实验输入模板.csv', index=False, encoding='utf-8-sig'
    )
    ensemble_pool={k:v for k,v in models.items() if model_family(k)=='ensemble'}
    if ensemble_pool:
        selected_ensemble, ensemble_t=select_inner(ensemble_pool,x,y,g)
        est=ensemble_pool[selected_ensemble].named_steps['model']
        joblib.dump(dict(schema_version=5,model=fit_safe(ensemble_pool[selected_ensemble],x,y),
            features=list(x.columns),ranges=numeric_ranges(x),threshold=ensemble_t,
            summary={'模型':selected_ensemble,'融合权重':list(est.weights) if hasattr(est,'weights') else '见固定候选名称与模块定义',
            '外层流程成绩':family_metrics['ensemble'],'分数说明':'未校准分数'}),out/'ensemble_model.joblib')
    fitted_candidates={}
    for name,m in models.items():
        fitted_candidates[name]=release_foundation_backends(fit_safe(m,x,y))
    joblib.dump(fitted_candidates, out / 'candidate_models.joblib')
    for name in models:
        if MODEL_SET in ('gpu_fusion','gpu_process','gpu_modules45','modules45') or model_family(name) in ('network','embedding','ensemble') or '_TabICLv2' in name or model_family(name)=='foundation' or 'CatBoost' in name:
            _, fixed_oof=group_oof(models[name],x,y,g)
            fixed_t=choose_threshold(y,fixed_oof,models[name])
            joblib.dump(dict(schema_version=3,model=fitted_candidates[name],features=list(x.columns),
                ranges=numeric_ranges(x),
                summary={'模型':name,'固定候选嵌套验证':fixed_metrics[name],
                         '分数说明':'未校准分数，不是真实成功概率'},threshold=fixed_t),out/(name+'_model.joblib'))
            fixed_figures=out/'figures'/name
            fixed_figures.mkdir(parents=True,exist_ok=True)
            save_plots(fixed_figures,y,individual_predictions[name],individual_scores[name])
    pd.DataFrame(SMALL_NETWORK_DIAGNOSTICS).to_csv(out/'小型网络训练诊断.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(ARCHITECTURE_DIAGNOSTICS).to_csv(out/'成对网络训练诊断.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(FIT_DIAGNOSTICS,columns=['训练行索引','模型参数摘要','警告']).to_csv(out/'训练收敛诊断.csv',index=False,encoding='utf-8-sig')
    figures=out/'figures';figures.mkdir(parents=True,exist_ok=True)
    save_plots(figures, y, pred, scores)
    print('数据质量报告：',out/'quality')
    print('图表及误判报告：',figures)

    print(json.dumps(summary, ensure_ascii=False, indent=2))

def predict(model_path, data, out, review_margin=0.05):
    # 新bundle含自定义类，支持命令行和import后调用两种加载方式。
    import sys
    if __name__ != '__main__':
        setattr(sys.modules['__main__'], 'FrozenFoundationClassifier', FrozenFoundationClassifier)
        for cls in (WeightedFusionClassifier,MultiScoreFusionClassifier,GroupPlattClassifier,CatBoostMixedClassifier,FrozenTextFeatures,TinyFocalPairClassifier,SmallTabNetClassifier,SmallProcessNetwork):
            setattr(sys.modules['__main__'],cls.__name__,cls)
    bundle = joblib.load(model_path)
    d = read_csv(data)
    x = add_model_context(features(d),d).reindex(columns=bundle['features'])
    if len(x) == 0:
        raise ValueError('模板为空，请先填写至少一条新实验。')

    bath = x[['镍源_gL原文', '镍源_molL原文']].notna().any(axis=1)
    evidence = x[['镀浴温度下限_C', 'pH下限', '镀覆时间下限_min']].notna().sum(axis=1)
    flags = []
    for i in range(len(x)):
        outside = [
            c for c, (lo, hi) in bundle['ranges'].items()
            if pd.notna(x.iloc[i][c]) and (x.iloc[i][c] < lo or x.iloc[i][c] > hi)
        ]
        flags.append('超出训练范围:' + ','.join(outside) if outside else '仍需实验验证；失败数据只有少数来源')

    s = score1(bundle['model'], x)
    threshold = bundle.get('threshold', 0.5)
    p = (s >= threshold).astype(int)
    near_threshold = np.abs(s - threshold) <= review_margin
    d['预测标签'] = p
    d['镀上模型分数'] = s
    domain = bundle.get('applicability_domain')
    if domain is not None:
        distances, counts = domain_distance(domain, x)
        d['工艺距离'] = distances
        d['工艺距离可比较字段数'] = counts
        d['工艺相似性提示'] = [domain_status(v, domain['cutoff']) for v in distances]
    else:
        d['工艺相似性提示'] = '旧模型未包含适用域信息，请重新训练'
    d['适用性提示'] = flags
    abstain = (evidence < 2) | (~bath)
    d.loc[abstain, '适用性提示'] = '关键工艺或明确镍源浓度不足；不输出建议结论'
    outside_range = np.array([flag.startswith('超出训练范围:') for flag in flags])
    d['判定阈值'] = threshold
    d['分数距阈值'] = s - threshold
    d['建议结论'] = np.where(abstain, '信息不足',
                      np.where(outside_range, '超出训练范围，需实验复核',
                      np.where(near_threshold, '接近阈值，需实验复核',
                      np.where(p == 1, '探索预测：可能镀上', '探索预测：可能未镀上'))))
    if domain is not None:
        needs_review = d['工艺相似性提示'].ne('训练来源相近，仍需实验验证')
        d.loc[needs_review & ~abstain, '建议结论'] = '工艺相似性不足或偏离训练来源，需实验复核'
    # review_margin为未校准分数距离，不代表置信区间或错误概率。
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(out, index=False, encoding='utf-8-sig')
    print('已输出', out)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=False)

    t = sub.add_parser('train')
    t.add_argument('--data', default=str(DEFAULT_DATA_PATH), help='训练CSV路径；不传时使用代码顶部DEFAULT_DATA_PATH')
    t.add_argument('--cohort', choices=['original','enhanced','expanded'], default=None,help='扩充集合默认expanded去重；旧集合默认original；所有候选使用相同有效样本')
    t.add_argument('--label-policy',choices=['recommended','raw'],default='recommended',help='默认采用建议标签并排除建议纳入非1记录；raw仅用于复现历史口径')
    t.add_argument('--model-set', choices=['internal_adapter','new_networks','optimize102','modules45','enhanced45','expanded_networks','expanded_full','expanded_classic','gpu_modules45','gpu_process','gpu_fusion','modules','nextgen','focused','advanced','embeddings','deep','fusion','research','benchmark','foundation','classic','network','all'], default='internal_adapter',help='new_networks=交叉网络/RBF网络及基线；modules45=45/55基线+置信度门控残差/贝叶斯式收缩/来源均衡/失败代价消融，并重跑Teacher/硬标签与蒸馏学生；enhanced45=原45/55基线+折外残差修正及双召回约束；'+'expanded_networks=3小网络+3同输入传统基线；expanded_full（扩展对比）加入原始特征45/55、扩展特征45/55、TabICLv2、原25/75融合、代价敏感/阈值方案及小网络；expanded_classic仅3传统模型。'+'gpu_modules45为两个45/55模型与两种阈值策略，共四个候选；gpu_process为45/55三组工艺特征独立消融与两个基线；'+'gpu_fusion比较Logistic权重0/25/50/75/100，双类召回约束后优先准确率；'+'modules比较25/75基线、校准、Gating、OOF Stacking、代价敏感及10/22.5/67.5融合；nextgen新增PFN3.5/TabFM/DPT1.3与双三模型固定融合；focused固定25%% SVC+75%% TabICLv2主模型，并以Pairwise Focal作神经网络对照；advanced扩展PFN2/CatBoost/Focal/成对；embeddings冻结BGE-M3；deep增加TabNet；fusion比较原始/工艺特征的SVC、TabICLv2及各三个融合权重；research比较原始/工艺TabICLv2与SVC；benchmark六模型；foundation仅基础模型；classic传统；network小型网络；all全部')
    t.add_argument('--device', choices=['auto','cpu','cuda'], default='auto')
    t.add_argument('--text-model',default='BAAI/bge-m3',help='冻结多语言编码器名称或本地模型目录，仅embeddings/all使用')
    t.add_argument('--network-epochs',type=int,default=120,help='固定网络训练轮数，不以外层测试早停')
    t.add_argument('--tabpfn2-path',default=None,help='明确V2分类权重本地路径')
    t.add_argument('--tabicl-path', default=None)
    t.add_argument('--tabpfn25-path', default=None)
    t.add_argument('--tabpfn3-path', default=None)
    t.add_argument('--tabpfn35-path', default=None)
    t.add_argument('--tabdpt13-path', default=None)
    t.add_argument('--tabdpt-path', default=None)
    t.add_argument('--models', default=None,help='可选候选模型名称，用英文逗号分隔')
    t.add_argument('--min-failure-recall', type=float, default=0.60)
    t.add_argument('--min-success-recall', type=float, default=0.60)
    t.add_argument('--bootstrap-repeats',type=int,default=2000,help='来源簇bootstrap次数；仅评估OOF不重训')
    t.add_argument('--bootstrap-seed',type=int,default=42)
    t.add_argument('--out', default=str(DEFAULT_OUTPUT_PATH))

    p = sub.add_parser('predict')
    p.add_argument('--review-margin', type=float, default=0.05, help='阈值附近分数距离，输出需复核提示')
    p.add_argument('--model', required=True)
    p.add_argument('--data', required=True)
    p.add_argument('--out', default='预测结果.csv')

    import sys
    # 无命令行参数时，直接执行训练；显式 train/predict 参数仍按原逻辑处理。
    a = parser.parse_args(['train'] if len(sys.argv) == 1 else None)
    if a.command is None:
        parser.print_help()
        parser.exit(0)
    if a.command == 'train' and not Path(a.data).is_file():
        parser.error(f'训练数据文件不存在：{a.data}。请修改代码顶部 DEFAULT_DATA_PATH，或使用 --data 指定实际 CSV 文件。')

    if a.command == 'train':
        if not (0 <= a.min_failure_recall <= 1 and 0 <= a.min_success_recall <= 1):
            parser.error('召回目标须在0到1之间')
        if a.bootstrap_repeats < 1:
            parser.error('bootstrap-repeats须为正整数')
        if a.network_epochs < 1:
            parser.error('network-epochs须为正整数')
        TEXT_MODEL=a.text_model
        NETWORK_EPOCHS=a.network_epochs
        BOOTSTRAP_REPEATS=a.bootstrap_repeats
        BOOTSTRAP_SEED=a.bootstrap_seed
        MIN_FAILURE_RECALL = a.min_failure_recall
        MIN_SUCCESS_RECALL = a.min_success_recall
        COHORT=a.cohort or ('expanded' if a.model_set.startswith('expanded_') or a.model_set=='internal_adapter' else 'original')
        LABEL_POLICY=a.label_policy
        FOUNDATION_DEVICE=a.device
        FOUNDATION_PATHS={k:v for k,v in [('tabpfn2',a.tabpfn2_path),('tabicl',a.tabicl_path),('tabpfn25',a.tabpfn25_path),
                           ('tabpfn35',a.tabpfn35_path),('tabdpt13',a.tabdpt13_path),('tabpfn3',a.tabpfn3_path),('tabdpt',a.tabdpt_path)] if v}
        MODEL_SET=a.model_set
        MODEL_NAMES=[v.strip() for v in a.models.split(',') if v.strip()] if a.models else None
        if a.model_set.startswith('expanded_') and COHORT!='expanded':
            warnings.warn('扩充模型建议--cohort expanded，否则新增工艺差异可能在去重时被忽略。')
        train(a.data, a.out)
    else:
        if a.review_margin < 0:
            parser.error('review-margin不能为负')
        predict(a.model, a.data, a.out, a.review_margin)

