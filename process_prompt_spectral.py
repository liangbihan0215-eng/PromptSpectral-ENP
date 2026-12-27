"""Text prompts and graph spectral features derived from pre-plating inputs."""

import re
import unicodedata

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import Ridge


STAGES = ('基底', '前处理', '活化', '镀浴配方', '镀覆条件')
CHANNELS = ('平均偏离', '偏离幅度')
MODES = {
    'modalprompt': (True, False),
    'freqsplit': (False, True),
    'modalfreq': (True, True),
    'uvprompt': (True, False),
    'uvjoint': (True, True),
}
EDGES = ((0, 1), (1, 2), (2, 4), (3, 4))

# A tuple of two columns is a measured range, represented by its midpoint.
NUMERIC_FIELDS = (
    ('扩充__基底厚度_um',),
    ('原始__前处理温度_C', '原始__前处理时间_min', '扩充__前处理KOH_molL',
     '扩充__溶剂预处理时间_min', '扩充__粗化HNO3_molL', '扩充__粗化H2SO4_molL',
     '消融__刻蚀时间_min', '前处理浴__NaOH_gL', '前处理浴__KOH_gL', '前处理浴__pH'),
    ('扩充__催化浴Pd_mmolL', '扩充__催化浴温度_C', '扩充__催化浴时间_min',
     '原始__UV剂量_mJ_cm2', '原始__活化浴pH原文', '扩充__活化还原剂_molL',
     '扩充__活化还原时间_min', '扩充__活化还原温度_C', '消融__潜像时间_min'),
    ('扩充__镍离子_molL', '原始__次磷酸盐_molL原文', '原始__络合剂_molL原文',
     '扩充__镀浴CoSO4_molL', '扩充__镀浴氨水_molL'),
    (('原始__pH下限', '原始__pH上限'), ('原始__镀浴温度下限_C', '原始__镀浴温度上限_C'),
     ('原始__镀覆时间下限_min', '原始__镀覆时间上限_min'),
     '工艺__激光功率_W', '工艺__激光扫描速度_ums'),
)

# Retain named process terms from these fields, discarding the remaining text.
# Cue counts denote mentions. They do not establish a step's execution.
TEXT_CUES = (
    (('基底', '基底形态_本次'), {
        '薄膜': r'薄膜|\bfilm\b|kapton|upilex',
        '晶圆': r'晶圆|\bwafer\b|硅片',
        '涂层': r'涂层|\bcoating\b|\bcoated\b',
        '片材': r'片材|\bsheet\b',
    }),
    (('前处理', '溶剂预处理名称', '粗化碱名称'), {
        '碱': r'naoh|koh|碱处理|碱性|氢氧化[钾钠]',
        '酸': r'(?<![a-z])(?:hno3|h2so4|hcl|cro3)(?![a-z])|酸洗|硝酸|硫酸|盐酸',
        '粗化': r'粗化|刻蚀|蚀刻|开环|织构|etching',
        '等离子': r'plasma|等离子',
        '溶剂': r'丙酮|甲乙酮|甲苯|乙醇|甲醇|异丙醇|acetone|ethanol|methanol|\bdmf\b|\bnmp\b',
        '清洗': r'清洗|水洗|脱脂|rinse|cleaning|degreas',
        '偶联': r'硅烷|偶联|silane|多巴胺|\bpei\b',
        '锌置换': r'锌置换|zincate',
    }),
    (('前处理', '活化参数', '催化剂原文', '活化还原剂名称'), {
        '钯': r'pdcl2|pd[\s(]|\bpd\b|钯',
        '锡': r'sncl2|pd/sn|sn/pd|锡|锡敏化',
        '镍催化': r'镍催化|镍离子|nickel catalyst|ni纳米|催化ni|nicl2',
        '光活化': r'\buv\b|紫外|光活化',
        '未照射': r'未(?:作|做|经|进行)?\s*(?:uv|紫外)\s*照射|无\s*(?:uv|紫外)\s*照射',
        '硼氢还原': r'nabh4|kbh4|硼氢化|borohydride',
        '胺硼烷': r'dmab|胺硼烷|amine borane',
        '抗坏血酸': r'抗坏血酸|ascorb',
    }),
    (('镍源名称原文', '次磷酸盐名称原文', '还原剂名称_标准',
      '镀浴还原剂名称_补充', '络合剂名称原文', '其他镀浴组分'), {
        '硫酸镍': r'niso4|硫酸镍|nickel sulfate',
        '氯化镍': r'nicl2|氯化镍|nickel chloride',
        '乙酸镍': r'ni\s*\(oac\)|乙酸镍|醋酸镍|nickel acetate',
        '次磷酸盐': r'nah2po2|次磷酸|次亚磷酸|hypophosphite',
        '胺硼烷': r'\bdmab\b|胺硼烷|amine borane',
        '柠檬酸': r'柠檬酸|citrat',
        '乙酸盐': r'乙酸盐|乙酸钠|醋酸钠|acetate',
        '氨': r'氨水|氯化铵|nh4cl|nh4oh|ammoni',
    }),
    (('沉积体系', '镀浴温度文字原文'), {
        '镍磷': r'ni\s*[-–]\s*p\b|镍磷',
        '镍硼': r'ni\s*[-–]\s*b\b|镍硼',
        '激光': r'激光|laser',
        '图案': r'选择性|图案|pattern',
        '室温': r'室温|room temperature',
    }),
)


# Trials with this option replace only the two UV indicators in the activation cues.
UV_MODES = {'uvprompt', 'uvjoint'}
_UV = r'(?:\buv(?:[- ]?[abc])?\b|紫外(?:线|光)?)'
_ACT = r'(?:照射|辐照|曝光|活化|处理)'
_NEG_UV = re.compile(
    rf'(?:未(?:作|做|经|进行|采用|使用)?|无|不经|省略|取消|跳过)\s*{_UV}(?:\s*{_ACT})?'
    rf'|{_UV}\s*{_ACT}\s*(?:省略|取消|未进行|未实施)'
    rf'|\b(?:no|without)\s+{_UV}(?:\s+(?:irradiation|exposure|treatment|activation))?',
    re.ASCII,
)
_POS_UV = re.compile(
    rf'{_UV}\s*{_ACT}|经\s*{_UV}|\buv[- ](?:irradiat(?:ed|ion)|expos(?:ed|ure)|activat(?:ed|ion))\b',
    re.ASCII,
)
_UNCERTAIN_UV = re.compile(r'(?:未说明|不详|未记录|未报告|未知|未披露|不确定|是否|unknown|not reported)', re.ASCII)


def verified_uv_status(data, record_index):
    """0=no irradiation, 1=irradiated, NaN=unreported; use only pre-plating fields."""
    if not np.array_equal(data['记录ID'].astype(str).to_numpy(), np.asarray(record_index)):
        raise ValueError('UV状态与数值记录ID不一致')
    def numeric(column):
        raw = data.get(column, pd.Series(np.nan, index=data.index))
        return pd.to_numeric(raw, errors='coerce').to_numpy(dtype=float, na_value=np.nan)
    flag, dose = numeric('核查_UV照射'), numeric('UV剂量_mJ_cm2')
    measured = np.isfinite(dose) & (dose >= 0)
    known = np.isin(flag, [0., 1.])
    contradictory = known & measured & (flag != (dose > 0))
    if contradictory.any():
        ids = data['记录ID'].iloc[np.flatnonzero(contradictory)].astype(str)
        raise ValueError('镀前UV照射标记与剂量矛盾：' + ', '.join(ids))
    state = np.where(known, flag, np.where(measured, (dose > 0).astype(float), np.nan))
    for i in np.flatnonzero(np.isnan(state)):
        positive, negative = False, False
        for column in TEXT_CUES[2][0]:
            if column not in data or pd.isna(data[column].iloc[i]):
                continue
            text = unicodedata.normalize('NFKC', str(data[column].iloc[i])).lower()
            for clause in re.split(r'[。；;,，|\n]', text):
                if _UNCERTAIN_UV.search(clause):
                    continue
                negative |= bool(_NEG_UV.search(clause))
                positive |= bool(_POS_UV.search(_NEG_UV.sub(' ', clause)))
        if positive != negative:
            state[i] = float(positive)
    return pd.Series(state, index=record_index, name='UV照射核实状态')


def process_text_cues(data, record_index, *, include_verified_uv=False):
    """Return per-stage term indicators indexed like the numerical frame."""
    source_ids = data['记录ID'].astype(str).to_numpy()
    if not np.array_equal(source_ids, np.asarray(record_index)):
        raise ValueError('工艺文本与数值记录 ID 不一致')
    frames = {}
    for stage, (fields, patterns) in zip(STAGES, TEXT_CUES):
        parts = [data[field].astype('string').fillna('').tolist()
                 if field in data else [''] * len(data) for field in fields]
        descriptions = [unicodedata.normalize('NFKC', ' | '.join(p)).lower()
                        for p in zip(*parts)]
        frames[stage] = pd.DataFrame(
            {name: [bool(re.search(pattern, row, re.ASCII)) for row in descriptions]
             for name, pattern in patterns.items()},
            index=record_index, dtype=float,
        )
    if include_verified_uv:
        state = verified_uv_status(data, record_index)
        frames['活化UV核实'] = frames['活化'].copy()
        frames['活化UV核实']['光活化'] = state.eq(1).astype(float)
        frames['活化UV核实']['未照射'] = state.eq(0).astype(float)
    return pd.concat(frames, axis=1)


def _numeric_matrix(frame, fields):
    names = [name for field in fields for name in (field if isinstance(field, tuple) else (field,))]
    values = frame.reindex(columns=names).to_numpy(float)
    values = np.where(np.isfinite(values), values, np.nan)
    columns = []
    index = 0
    for field in fields:
        if isinstance(field, tuple):
            lo, hi = values[:, index:index + 2].T
            columns.append(np.where(hi >= lo, lo / 2 + hi / 2, np.nan))
            index += 2
        else:
            columns.append(values[:, index])
            index += 1
    return np.column_stack(columns)


class StageValues:
    """Fold-fitted scale of measured values and two descriptors per stage."""
    def fit(self, frame):
        self.scales_ = []
        for fields in NUMERIC_FIELDS:
            values = _numeric_matrix(frame, fields)
            keep = np.isfinite(values).sum(axis=0) >= 3
            observed = values[:, keep]
            center, spread = np.nanmean(observed, axis=0), np.nanstd(observed, axis=0)
            variable = spread > 1e-10
            keep[keep] = variable
            self.scales_.append((keep, center[variable], spread[variable]))
        return self

    def transform(self, frame):
        signals, masks = [], []
        for fields, (keep, center, spread) in zip(NUMERIC_FIELDS, self.scales_):
            values = _numeric_matrix(frame, fields)[:, keep]
            seen = np.isfinite(values)
            z = np.where(seen, np.clip((values - center) / spread, -4, 4), 0.)
            count = seen.sum(axis=1)
            safe_count = np.maximum(count, 1)
            signals.append(np.column_stack((z.sum(axis=1) / safe_count,
                                            np.sqrt((z ** 2).sum(axis=1) / safe_count))))
            masks.append(count > 0)
        return np.stack(signals, axis=1), np.stack(masks, axis=1)


class CrossModalPrompt:
    """Project terms into the numeric stage space using observed train rows."""
    def __init__(self, verified_uv=False):
        self.verified_uv = verified_uv

    def _tokens(self, cues, stage):
        column = '活化UV核实' if self.verified_uv and stage == '活化' else stage
        return cues[column].to_numpy(float)

    def fit(self, cues, signals, observed):
        self.aligners_ = []
        for j, stage in enumerate(STAGES):
            tokens = self._tokens(cues, stage)
            known = observed[:, j] & (tokens.sum(axis=1) > 0)
            # Require repeated training evidence for each cue in the projection.
            keep = (tokens[known] > 0).sum(axis=0) >= 2
            model = None
            if known.sum() >= 4 and keep.any():
                selected = tokens[known][:, keep]
                usable = selected.any(axis=1)
                if usable.sum() >= 4:
                    model = Ridge(alpha=4.)
                    model.fit(selected[usable], signals[known, j][usable])
            self.aligners_.append((keep, model))
        return self

    def transform(self, cues, signals):
        prompt = np.zeros_like(signals)
        for j, (stage, (keep, model)) in enumerate(zip(STAGES, self.aligners_)):
            if model is None:
                continue
            tokens = self._tokens(cues, stage)[:, keep]
            has_prompt = tokens.any(axis=1)
            if has_prompt.any():
                aligned = model.predict(tokens[has_prompt])
                # Bound text influence, conditioning its gain on observed numeric descriptors.
                gain = .5 * (1. + .5 * np.tanh(signals[has_prompt, j]))
                prompt[has_prompt, j] = gain * np.tanh(aligned)
        return prompt


class ProcessGraphBands:
    """Harmonic completion and complementary filters on a fixed process graph."""
    def __init__(self):
        adjacency = np.zeros((len(STAGES), len(STAGES)))
        for a, b in EDGES:
            adjacency[a, b] = adjacency[b, a] = 1.
        laplacian = np.diag(adjacency.sum(axis=1)) - adjacency
        frequencies, self.basis_ = np.linalg.eigh(laplacian)
        self.frequencies_ = np.maximum(frequencies, 0.) / frequencies[-1]
        self.frequencies_[0] = 0.
        self.fillers_ = []
        for flags in range(1, 2 ** len(STAGES) - 1):
            known = (flags & (1 << np.arange(len(STAGES)))) > 0
            missing = ~known
            weights = np.linalg.solve(laplacian[np.ix_(missing, missing)],
                                      -laplacian[np.ix_(missing, known)])
            self.fillers_.append((known, missing, weights))

    def complete(self, signals, observed):
        filled = np.where(observed[..., None], signals, 0.)
        for known, missing, weights in self.fillers_:
            rows = np.all(observed == known, axis=1)
            if rows.any():
                filled[np.ix_(rows, missing)] = weights @ signals[np.ix_(rows, known)]
        return filled

    def fit(self, signals, observed):
        filled = self.complete(signals, observed)
        coeff = np.einsum('ij,nic->njc', self.basis_, filled)
        # Exclude the constant graph mode. Pick a cutoff from the training energy
        # distribution, leaving at least one nonconstant frequency above it.
        energy = np.sum(coeff[:, 1:] ** 2, axis=0)
        middle = (self.frequencies_[1:-1] + self.frequencies_[2:]) / 2
        median_index = (np.cumsum(energy, axis=0) < (energy.sum(axis=0) / 2)).sum(axis=0)
        self.cutoff_ = middle[np.minimum(median_index, len(middle) - 1)]
        self.cutoff_ = np.where(energy.sum(axis=0) > 1e-12, self.cutoff_, middle[len(middle) // 2])
        self.low_gain_ = expit((self.cutoff_ - self.frequencies_[:, None]) / .07)
        self.low_gain_[0] = 1.
        return self

    def transform(self, signals, observed):
        filled = self.complete(signals, observed)
        coeff = np.einsum('ij,nic->njc', self.basis_, filled)
        low = np.einsum('ij,njc->nic', self.basis_, coeff * self.low_gain_)
        return low, filled - low


class FoldFeatureExtractor:
    """Fit only on real training rows, then append each requested representation."""
    def __init__(self, modes):
        self.modes = tuple(mode for mode in MODES if mode in modes)

    @property
    def needs_text(self):
        return any(MODES[mode][0] for mode in self.modes)

    def fit(self, frame, cues):
        self._check_alignment(frame, cues)
        self.stage_encoder_ = StageValues().fit(frame)
        signals, observed = self.stage_encoder_.transform(frame)
        uv_policies = {m in UV_MODES for m in self.modes if MODES[m][0]}
        self.aligners_ = {uv: CrossModalPrompt(uv).fit(cues, signals, observed) for uv in uv_policies}
        training_prompts = {uv: model.transform(cues, signals) for uv, model in self.aligners_.items()}
        self.bands_, self.features_ = {}, {}
        diagnostics = []
        for mode in self.modes:
            use_prompt, use_bands = MODES[mode]
            prompts = training_prompts.get(mode in UV_MODES) if use_prompt else None
            if use_bands:
                current = signals + prompts if use_prompt else signals
                self.bands_[mode] = ProcessGraphBands().fit(current, observed)
            arrays = self._features(mode, signals, observed, prompts)
            keep = np.ptp(arrays.to_numpy(), axis=0) > 1e-8
            self.features_[mode] = arrays.columns[keep]
            bands = self.bands_.get(mode)
            diagnostics.append({
                '特征模块': mode,
                '拟合真实训练条数': len(frame),
                '训练双阶段及以上有数值的记录数': int((observed.sum(axis=1) >= 2).sum()),
                '训练文本投影阶段': ' | '.join(s for s, (_, m) in zip(STAGES, self.aligners_[mode in UV_MODES].aligners_)
                                          if m is not None) if use_prompt else '',
                '平均偏离图频阈': float(bands.cutoff_[0]) if bands else None,
                '偏离幅度图频阈': float(bands.cutoff_[1]) if bands else None,
                '新增特征数': int(keep.sum()),
                '新增特征': ' | '.join(self.features_[mode]),
            })
        self.diagnostics_ = diagnostics
        return self

    @staticmethod
    def _check_alignment(frame, cues):
        if cues is not None and not frame.index.equals(cues.index):
            raise ValueError('工艺文本与数值记录行未对齐')

    def _features(self, mode, signals, observed, prompts):
        use_prompt, use_bands = MODES[mode]
        descriptors = {}
        if use_prompt:
            descriptors['跨模态提示'] = prompts
        if use_bands:
            current = signals + prompts if use_prompt else signals
            low, high = self.bands_[mode].transform(current, observed)
            descriptors.update(低图频=low, 高图频=high)
        return pd.DataFrame({
            f'{prefix}__{stage}__{channel}': values[:, j, k]
            for prefix, values in descriptors.items()
            for j, stage in enumerate(STAGES)
            for k, channel in enumerate(CHANNELS)
        })

    def transform(self, mode, frame, cues=None):
        self._check_alignment(frame, cues)
        signals, observed = self.stage_encoder_.transform(frame)
        prompts = self.aligners_[mode in UV_MODES].transform(cues, signals) if MODES[mode][0] else None
        added = self._features(mode, signals, observed, prompts)[self.features_[mode]]
        added.index = frame.index
        return pd.concat([frame, added], axis=1)
