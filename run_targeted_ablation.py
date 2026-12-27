"""对 PI 镀镍二分类做按来源分组的嵌套验证。"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

import ni_experiments as exp
from solvent_koh_features import extract_solvent_koh
from linear_head import HEAD_C, HEAD_GROUP_FOLDS, LinearHeadScores, plan_linear_head
from process_prompt_spectral import FoldFeatureExtractor, MODES as FEATURE_MODES, UV_MODES, process_text_cues
from pretreatment_features import (
    ACTIVATION, BATH, BOTH, chemistry_features, chemistry_audit, pretreatment_features,
)


BASELINE = 'SVC25_TabICL75'
PROCESS = 'SVC25_TabICL75_Process'
IDENTITY = 'SVC25_TabICL75_Identity10'
GATE = 'SVC25_TabICL75_AdapterGate10'
TABICL = 'TabICLv2'
ADAPTER = 'AdapterTabICLv2'
PFN = 'TabPFN'
PFN_FUSION = 'SVC25_TabPFN75'
TRIPLE = 'SVC20_TabICL60_CatBoost20'
CTGAN_TRIPLE = 'CTGAN_SVC20_TabICL60_CatBoost20'
RANDOM_TRIPLE = 'Random25_SVC20_TabICL60_CatBoost20'
PRETREATMENT = 'preplate'
RANDOM_PRETREATMENT = RANDOM_TRIPLE + '_Pretreatment'
FEATURE_VARIANTS = {
    RANDOM_PRETREATMENT + '_CrossModalPrompt': 'modalprompt',
    RANDOM_PRETREATMENT + '_SpectralSplit': 'freqsplit',
    RANDOM_PRETREATMENT + '_PromptSpectral': 'modalfreq',
    RANDOM_PRETREATMENT + '_CrossModalPrompt_UVChecked': 'uvprompt',
    RANDOM_PRETREATMENT + '_PromptSpectral_UVChecked': 'uvjoint',
}
LINEAR_HEADS = {
    'SVC50_TabICL50_LinearHead': 'SVC50_TabICL50',
    'Random25_SVC20_TabICL60_CatBoost20_LinearHead': RANDOM_TRIPLE,
}
WEIGHTS = {'svc_1p5': 1.5, 'svc_2': 2.0}
CHEMISTRY_GROUPS = {
    ACTIVATION: ('SVC25_TabICL75_ActivationRecipe', '活化还原液'),
    BATH: ('SVC25_TabICL75_PretreatmentBath', '前处理浴'),
    BOTH: ('SVC25_TabICL75_Activation_Pretreatment', '活化还原液及前处理浴'),
}
SPECS = {
    BASELINE: exp.SPECS[BASELINE],
    'SVC50_TabICL50': exp.SPECS['SVC50_TabICL50'],
    'SVC25_W1p5_TabICL75': ('none', {'svc_1p5': .25, 'tabicl': .75}),
    'SVC25_W2_TabICL75': ('none', {'svc_2': .25, 'tabicl': .75}),
    PROCESS: ('none', {'process_svc': .25, 'process_tabicl': .75}),
    IDENTITY: ('none', {'svc': .225, 'tabicl': .675, 'identity': .10}),
    GATE: exp.SPECS[GATE],
    TABICL: exp.SPECS[TABICL],
    ADAPTER: exp.SPECS['TabICLv2_InternalAdapter'],
    PFN: ('none', {'tabpfn': 1.}),
    PFN_FUSION: ('none', {'svc': .25, 'tabpfn': .75}),
    TRIPLE: exp.SPECS[TRIPLE],
    CTGAN_TRIPLE: exp.SPECS[CTGAN_TRIPLE],
    RANDOM_TRIPLE: ('random25', exp.SPECS[TRIPLE][1]),
    RANDOM_PRETREATMENT: ('random25', {f'{PRETREATMENT}_{c}': w for c, w in exp.SPECS[TRIPLE][1].items()}),
    **{name: ('none', {f'{kind}_svc': .25, f'{kind}_tabicl': .75})
       for kind, (name, _) in CHEMISTRY_GROUPS.items()},
}
SPECS.update({name: SPECS[reference] for name, reference in LINEAR_HEADS.items()})
SPECS.update({
    name: ('random25', {f'{mode}_{component}': weight
                       for component, weight in exp.SPECS[TRIPLE][1].items()})
    for name, mode in FEATURE_VARIANTS.items()
})
COMBINED = RANDOM_PRETREATMENT + '_PromptSpectral'
SOLVENT_KOH = COMBINED + '_SolventKOH'
SPECS[SOLVENT_KOH] = ('random25', {f'solventkoh_{c}': w for c, w in exp.SPECS[TRIPLE][1].items()})
SVC_CHECK = ('SVC_PromptSpectral', 'SVC_PromptSpectral_SolventKOH')
SPECS.update({name: ('random25', {f'{mode}_svc': 1.})
              for name, mode in zip(SVC_CHECK, ('modalfreq', 'solventkoh'))})
# (实验组, 对照, 候选)
PAIRS = (
    ('联合模型UV修正', COMBINED, COMBINED + '_UVChecked'),
    ('修正后加入图谱', RANDOM_PRETREATMENT + '_CrossModalPrompt_UVChecked', COMBINED + '_UVChecked'),
    ('图谱加入核实提示', RANDOM_PRETREATMENT + '_SpectralSplit', COMBINED + '_UVChecked'),
    ('溶剂与KOH', COMBINED, SOLVENT_KOH),
    ('溶剂与KOH_SVC诊断', *SVC_CHECK),
    ('融合权重', BASELINE, 'SVC50_TabICL50'),
    ('失败类别权重', BASELINE, 'SVC25_W1p5_TabICL75'),
    ('失败类别权重', BASELINE, 'SVC25_W2_TabICL75'),
    ('工艺特征', BASELINE, PROCESS),
    ('Adapter+Gate整组', BASELINE, GATE),
    ('Adapter+Gate训练作用', IDENTITY, GATE),
    ('单模型TabICLv2', BASELINE, TABICL),
    ('内部Adapter', TABICL, ADAPTER),
    ('单模型TabPFN', BASELINE, PFN),
    ('TabPFN融合', BASELINE, PFN_FUSION),
    ('三模型融合', BASELINE, TRIPLE),
    ('随机复制对照', TRIPLE, RANDOM_TRIPLE),
    ('Random25前处理特征', RANDOM_TRIPLE, RANDOM_PRETREATMENT),
    *(('提示与频阈消融', RANDOM_PRETREATMENT, name) for name in FEATURE_VARIANTS),
    ('提示加入频阈', RANDOM_PRETREATMENT + '_CrossModalPrompt', RANDOM_PRETREATMENT + '_PromptSpectral'),
    ('频阈加入提示', RANDOM_PRETREATMENT + '_SpectralSplit', RANDOM_PRETREATMENT + '_PromptSpectral'),
    ('CTGAN增强', TRIPLE, CTGAN_TRIPLE),
    ('CTGAN对比随机复制', RANDOM_TRIPLE, CTGAN_TRIPLE),
    *((label, BASELINE, name) for name, label in CHEMISTRY_GROUPS.values()),
    *(('线性分类头', reference, name) for name, reference in LINEAR_HEADS.items()),
)
RETAINED = (BASELINE, 'SVC50_TabICL50', CHEMISTRY_GROUPS[BATH][0], TABICL)
GROUPS = {
    'models': (*RETAINED, ADAPTER, PFN, PFN_FUSION, TRIPLE, RANDOM_TRIPLE, CTGAN_TRIPLE),
    'core': (*RETAINED, TRIPLE),
    'tabpfn': (BASELINE, PFN, PFN_FUSION),
    'ctgan': (BASELINE, TRIPLE, RANDOM_TRIPLE, CTGAN_TRIPLE),
    'basic': (BASELINE, 'SVC50_TabICL50', 'SVC25_W1p5_TabICL75',
              'SVC25_W2_TabICL75', PROCESS),
    'weights': (BASELINE, 'SVC50_TabICL50', 'SVC25_W1p5_TabICL75', 'SVC25_W2_TabICL75'),
    'process': (BASELINE, PROCESS),
    'adapter': (TABICL, ADAPTER),
    'linear_head': (*LINEAR_HEADS.values(), *LINEAR_HEADS),
    'pretreatment_opt': (RANDOM_TRIPLE, RANDOM_PRETREATMENT),
    'solvent_koh': (COMBINED, SOLVENT_KOH),
    'solvent_koh_svc': SVC_CHECK,
    'prompt_spectral': (RANDOM_PRETREATMENT, *(n for n, m in FEATURE_VARIANTS.items() if m not in UV_MODES)),
    'uv_ablation': (RANDOM_PRETREATMENT, RANDOM_PRETREATMENT + '_CrossModalPrompt_UVChecked',
                    RANDOM_PRETREATMENT + '_SpectralSplit', COMBINED + '_UVChecked', COMBINED),
    'gate': (BASELINE, IDENTITY, GATE),
    'chemistry': (BASELINE, *(name for name, _ in CHEMISTRY_GROUPS.values())),
    'all': tuple(name for name in SPECS
                 if name not in {SOLVENT_KOH, *SVC_CHECK, *LINEAR_HEADS, RANDOM_PRETREATMENT, *FEATURE_VARIANTS}),
}
HERE = Path(__file__).resolve().parent


def process_inputs(data, original):
    """从已录入的镀前结构化字段重编码，逐行固定规则，无跨行估计。"""
    data = data.reset_index(drop=True)

    def numeric(name):
        v = exp.base.exact_number(exp.base.series(data, name)).astype(float)
        return v.where(np.isfinite(v))

    def clean_range(low, high, *, maximum=None):
        lo, hi = numeric(low), numeric(high)
        mask = lo.ge(0) & hi.ge(lo)
        if maximum is not None:
            mask &= hi.le(maximum)
        return lo.where(mask), hi.where(mask)

    drop = ['原始__pH下限', '原始__pH上限',
            '原始__镍源_gL原文', '原始__镍源_molL原文',
            '原始__次磷酸盐_gL', '原始__次磷酸盐_molL',
            '原始__DMAB还原', '原始__前处理时间_min', '原始__前处理温度_C',
            '原始__活化浴pH原文']
    out = original.drop(columns=drop, errors='ignore').reset_index(drop=True)
    extra = {}

    def interval(label, low, high, **limits):
        lo, hi = clean_range(low, high, **limits)
        extra[label + '_中点'] = (lo + hi) / 2
        extra[label + '_跨度'] = hi - lo

    interval('镀浴pH', 'pH下限', 'pH上限', maximum=14)
    interval('前处理时间_min', '前处理时间下限_min', '前处理时间上限_min')
    interval('前处理温度_C', '前处理温度下限_C', '前处理温度上限_C')
    salt_state = exp.base.series(data, '镍盐浓度状态').fillna('').astype(str)
    salt_ok = ~salt_state.str.contains('冲突|矛盾|商业浴未披露|母液浓度未知', regex=True)
    second_salt = exp.base.series(data, '第二镍源名称原文').fillna('').astype(str).str.strip().ne('')
    second_salt |= numeric('第二镍源_gL原文').notna()
    salt_ok &= ~second_salt
    ni = numeric('镍离子_molL_标准')
    out['扩充__镍离子_molL'] = ni.where(salt_ok & ni.ge(0))
    for column in ('原始__镍源_硫酸盐', '原始__镍源_氯化物', '原始__镍源_乙酸盐'):
        out[column] = out[column].where(~salt_state.str.contains('冲突|矛盾', regex=True))
    interval('单镍盐质量浓度_gL', '镀浴镍盐_gL下限', '镀浴镍盐_gL上限')
    for key in ('单镍盐质量浓度_gL_中点', '单镍盐质量浓度_gL_跨度'):
        extra[key] = extra[key].where(salt_ok)

    reducer = exp.base.series(data, '还原剂名称_标准').fillna('').astype(str)
    reducer = reducer.where(reducer.str.strip().ne(''),
                            exp.base.series(data, '镀浴还原剂名称_补充').fillna('').astype(str))
    hypo = reducer.str.contains(r'NaH2PO2|hypophosphite|次亚磷酸钠|次磷酸钠', case=False, regex=True)
    dmab = reducer.str.contains(r'DMAB|dimethylamine borane|二甲胺硼烷', case=False, regex=True)
    known = hypo ^ dmab
    extra['镀浴_次磷酸盐'] = hypo.astype(float).where(known)
    extra['镀浴_DMAB'] = dmab.astype(float).where(known)
    mol = numeric('镀浴还原剂_molL_标准')
    extra['镀浴还原剂_molL'] = mol.where(known & mol.ge(0))
    interval('镀浴还原剂_gL', '镀浴还原剂_gL下限', '镀浴还原剂_gL上限')
    for key in ('镀浴还原剂_gL_中点', '镀浴还原剂_gL_跨度'):
        extra[key] = extra[key].where(known)

    ph = numeric('活化浴pH原文')
    extra['活化浴pH'] = ph.where(ph.between(0, 14))
    ph = numeric('活化还原浴pH')
    extra['活化还原浴pH'] = ph.where(ph.between(0, 14))
    dry = numeric('活化涂层干燥温度_C')
    extra['活化涂层干燥温度_C'] = dry.where(dry.ge(0))
    etch = numeric('PI刻蚀温度_C')
    extra['PI刻蚀温度_C'] = etch.where(etch.ge(0))
    # 旧特征已从明确字段读取 Pd 活化、催化剂浓度及潜像时间，保留这些输入。
    # 活化浴 pH 原本另有一个同值列，避免在处理组重复计权。
    if '工艺__活化浴pH' in out:
        out = out.drop(columns='工艺__活化浴pH')
    added = pd.DataFrame(extra).add_prefix('核实工艺__')
    out = pd.concat([out, added], axis=1)
    out.index = original.index
    return out


def score_split(task):
    """一个任务使用一个训练集，内层的两次预测分别保留各自查询集。"""
    tr, queries, *selection = task
    x, frames, y, groups, components, args, prompt_cues = _worker
    if selection:
        components = selection[0]
    train_sources = set(groups[tr])
    if any(train_sources.intersection(groups[te]) for _, te in queries):
        raise AssertionError('基础模型训练来源与留出来源重叠')
    test_sets = [(key, te, x.iloc[te]) for key, te in queries]
    subset = x.iloc[tr]
    labels = y[tr]
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError('当前训练折只有单一标签')
    training_frames = {kind: frame.iloc[tr] for kind, frame in frames.items()}
    if 'process' in training_frames:
        previous = training_frames['process']
        present = previous.notna().groupby(groups[tr]).any().sum(axis=0)
        keep = [c for c in previous if not c.startswith('核实工艺__') or present[c] >= 2]
        training_frames['process'] = previous[keep]
    modes = {component.partition('_')[0] for _, component in components} & FEATURE_MODES.keys()
    if any(c.startswith('solventkoh_') for _, c in components):
        modes.add('modalfreq')
    extractor = None
    feature_log = []
    if modes:
        training_cues = prompt_cues.iloc[tr] if prompt_cues is not None else None
        extractor = FoldFeatureExtractor(modes).fit(training_frames[PRETREATMENT], training_cues)
        fold_context = {
            '留出来源': ' | '.join(sorted(set(groups) - train_sources)),
            '训练来源数': len(train_sources),
        }
        feature_log = [{**fold_context, **entry} for entry in extractor.diagnostics_]
    output, aug_log, synthetic = {}, [], []
    augmented = {'none': (subset, labels)}
    donors = {}
    process_augmented = {}
    extracted = {}
    for method, component in sorted(components):
        if method not in augmented:
            if selection:
                held_sources = sorted(set(groups) - train_sources)
            else:
                held_sources = sorted({source for key, _ in queries for source in key})
            if train_sources.intersection(held_sources):
                raise AssertionError('增强训练来源与留出来源重叠')
            seed = exp.seed_for(args.seed, method, subset.index)
            train_aug, aug_labels, rows, log = exp.augment(
                subset, labels, method, seed, args.ctgan_ratio, args.ctgan_epochs, args.actual_device,
            )
            if not set(row['供体记录ID'] for row in rows).issubset(set(subset.index)):
                raise AssertionError('合成供体没有来自当前训练折')
            context = {'留出来源': ' | '.join(held_sources),
                       '训练来源数': len(train_sources), '训练真实记录数': len(subset),
                       '随机种子': seed}
            aug_log.append({**log, **context})
            synthetic.extend({**row, **context} for row in rows)
            augmented[method] = (train_aug, aug_labels)
            donors[method] = [row['供体记录ID'] for row in rows]
        model_inputs, model_labels = augmented[method]
        if component in exp.ADAPTER_MODES or component == 'identity':
            from tabicl_adapter_estimator import TabICLInternalAdapter

            cols = ([col for col in x if col.startswith('原始__')]
                    if component in {'identity', 'adapter_gate'} else list(x.columns))
            mode = 'identity' if component == 'identity' else exp.ADAPTER_MODES[component]
            model = TabICLInternalAdapter(
                mode=mode, device=args.actual_device, model_path=args.tabicl_path,
                epochs=args.adapter_epochs, lr=args.adapter_lr,
                bottleneck=args.adapter_bottleneck, seed=args.seed,
            )
            try:
                if component == 'adapter':
                    pre = exp.FoldPreprocessor(args.preprocess)
                    train_adapter = pre.fit_transform(model_inputs[cols].to_numpy(float))
                else:
                    train_adapter = model_inputs[cols]
                model.fit(train_adapter, model_labels)
                diagnostic = model.training_diagnostics_
                if not diagnostic['冻结主干'] or (mode != 'identity' and not diagnostic['收到非零梯度']):
                    raise RuntimeError('Adapter主干冻结或梯度检查未通过')
                for key, _, test in test_sets:
                    values = test[cols]
                    if component == 'adapter':
                        values = pre.transform(values.to_numpy(float))
                    output[method, component, key] = model.predict_proba(values)[:, 1]
            finally:
                model.release_backend()
        else:
            kind, _, short_name = component.partition('_')
            add_solvent = kind == 'solventkoh'
            if add_solvent:
                kind = 'modalfreq'
            base_kind = PRETREATMENT if kind in modes else kind
            name = short_name if base_kind in frames else component
            train = training_frames.get(base_kind, model_inputs)
            if base_kind in frames and method != 'none':
                if base_kind != PRETREATMENT or method != 'random25':
                    raise ValueError('前处理特征消融只复用随机复制增强')
                if base_kind not in process_augmented:
                    # Match the reference donors and their multiplicity. Keep IDs for aligning text.
                    extended = pd.concat([train, train.loc[donors[method]]])
                    if len(extended) != len(model_labels):
                        raise AssertionError('前处理特征的复制行与标签数不一致')
                    process_augmented[base_kind] = extended
                train = process_augmented[base_kind]
            if kind in modes:
                cache_key = method, kind
                cues = prompt_cues if FEATURE_MODES[kind][0] else None
                if cache_key not in extracted:
                    fitted = extractor.transform(kind, train, cues.loc[train.index] if cues is not None else None)
                    queries = {
                        key: extractor.transform(kind, frames[base_kind].iloc[te],
                                                 cues.iloc[te] if cues is not None else None)
                        for key, te, _ in test_sets
                    }
                    extracted[cache_key] = fitted, queries
                train, transformed = extracted[cache_key]
                if add_solvent:
                    facts = frames['solventfacts']
                    # Include only descriptors observed in this real training fold.
                    columns = training_frames['solventfacts'].notna().any()
                    facts = facts.loc[:, columns]
                    train = pd.concat([train, facts.loc[train.index]], axis=1)
            for key, te, test in test_sets:
                if kind in modes:
                    test = transformed[key]
                    if add_solvent:
                        test = pd.concat([test, facts.loc[test.index]], axis=1)
                elif base_kind in frames:
                    test = frames[base_kind].iloc[te][train.columns]
                if name in WEIGHTS:
                    pre = exp.FoldPreprocessor(args.preprocess)
                    xx = pre.fit_transform(train.to_numpy(float))
                    svc = SVC(C=1, kernel='rbf', class_weight={0: WEIGHTS[name], 1: 1.},
                              random_state=args.seed)
                    svc.fit(xx, model_labels)
                    score = expit(svc.decision_function(pre.transform(test.to_numpy(float))))
                else:
                    score = exp.one_component(name, train, model_labels, test, args)
                output[method, component, key] = score
    for (method, component, key), score in output.items():
        if not np.isfinite(score).all() or (score < 0).any() or (score > 1).any():
            raise RuntimeError(f'{method}/{component} 在 {key} 产生无效分数')
    return output, aug_log, synthetic, feature_log


def init_worker(x, corrected, y, groups, components, args, prompt_cues=None):
    global _worker, _limits
    _worker = x, corrected, y, groups, components, args, prompt_cues
    _limits = threadpool_limits(limits=args.threads)
    torch_components = {'solventkoh_tabicl', 'tabicl', 'tabpfn', 'identity', 'process_tabicl', f'{PRETREATMENT}_tabicl',
                        *(f'{kind}_tabicl' for kind in (*CHEMISTRY_GROUPS, *FEATURE_MODES)),
                        *exp.ADAPTER_MODES}
    if any(method == 'ctgan' or c in torch_components for method, c in components):
        import torch
        torch.set_num_threads(args.threads)


def split_plan(groups, smoke, fixed_only=False):
    names = np.unique(groups)
    selected = names[:smoke] if smoke else names
    indexes = {name: np.flatnonzero(groups == name) for name in names}
    for held in selected:
        yield np.flatnonzero(groups != held), [((held, held), indexes[held])]
    if fixed_only:
        return
    for a, b in itertools.combinations(names, 2):
        queries = []
        if a in selected:
            queries.append(((a, b), indexes[b]))
        if b in selected:
            queries.append(((b, a), indexes[a]))
        if queries:
            train = np.flatnonzero((groups != a) & (groups != b))
            yield train, queries


class StoredScores:
    """复用原实验的内层选阈值和外层汇总，输入已生成的分数。"""
    aug_log = synthetic = balance_log = ()

    def __init__(self, groups, scores, aug_log, synthetic):
        self.groups = groups
        self.names = np.unique(groups)
        self.scores = scores
        self.aug_log = aug_log
        self.synthetic = synthetic

    def score(self, method, component, train, test, outer):
        held = self.names[outer - 1]
        test_group = self.groups[test[0]]
        if held in self.groups[train] or test_group in self.groups[train]:
            raise AssertionError('分数读取的来源划分与嵌套验证不一致')
        if not (self.groups[test] == test_group).all():
            raise AssertionError('同一次评分必须对应单一来源')
        result = self.scores[method, component, (held, test_group)]
        if len(result) != len(test):
            raise AssertionError('分数和记录数不一致')
        return result


def fixed_report(data, labels, groups, specs, scores, out):
    rows, summary = [], []
    strategy = '默认0.5'
    for name, (method, weights) in specs.items():
        for fold, held in enumerate(np.unique(groups), 1):
            test = np.flatnonzero(groups == held)
            values = sum(w * scores[method, component, (held, held)]
                         for component, w in weights.items())
            for i, value in zip(test, values):
                y, prediction = int(labels[i]), int(value >= .5)
                kind = '正确' if y == prediction else ('失败误判成功' if y == 0 else '成功误判失败')
                rows.append({'模型': name, '增强方法': method, '阈值方案': strategy, '外层折': fold,
                             '记录ID': data.iloc[i]['记录ID'], '分组ID': held,
                             '真实标签': y, '预测标签': prediction,
                             '成功分数': value, '所用阈值': .5, '误判类型': kind})
    frame = pd.DataFrame(rows)
    for name, part in frame.groupby('模型', sort=False):
        if len(part) != len(data) or part['记录ID'].duplicated().any():
            raise AssertionError('固定阈值折外记录覆盖不完整')
        stats = exp.base.metrics(part['真实标签'], part['预测标签'], part['成功分数'])
        summary.append({'模型': name, '阈值方案': strategy, **stats})
    exp.save(frame, out / '逐条OOF预测.csv')
    exp.save(summary, out / '各模型固定阈值对比.csv')


def paired_report(out):
    data = pd.read_csv(out / '逐条OOF预测.csv', dtype={'记录ID': str}, encoding='utf-8-sig')
    available = set(data['模型'])
    rows, group_rows, record_rows = [], [], []
    keys = ['阈值方案', '外层折', '记录ID', '分组ID', '真实标签']
    values = ['预测标签', '成功分数', '所用阈值', '误判类型']
    for experiment, ref, candidate in PAIRS:
        if not {ref, candidate} <= available:
            continue
        a = data.loc[data['模型'].eq(ref), keys + values]
        b = data.loc[data['模型'].eq(candidate), keys + values]
        pair = a.merge(b, on=keys, how='outer', validate='one_to_one',
                       suffixes=('_基线', '_候选'), indicator=True)
        if not pair['_merge'].eq('both').all():
            raise AssertionError('基线与候选记录无法逐条匹配')
        pair = pair.drop(columns='_merge')
        pair.insert(0, '实验组', experiment)
        pair.insert(1, '基线', ref)
        pair.insert(2, '候选', candidate)
        pair['判别变化'] = np.select(
            [pair['误判类型_基线'].ne('正确') & pair['误判类型_候选'].eq('正确'),
             pair['误判类型_基线'].eq('正确') & pair['误判类型_候选'].ne('正确'),
             pair['误判类型_基线'].eq('正确')], ['纠正', '新增误判', '仍正确'], '仍误判')
        record_rows.append(pair)
        for strategy, frame in pair.groupby('阈值方案', sort=False):
            prefix = {'实验组': experiment, '基线': ref, '候选': candidate, '阈值方案': strategy}
            rows.append({**prefix, **paired_metrics(frame)})
            for group, part in frame.groupby('分组ID', sort=False):
                group_rows.append({**prefix, '留出来源': group, **paired_metrics(part)})
    if record_rows:
        exp.save(rows, out / '逐组消融对照.csv')
        exp.save(group_rows, out / '按来源配对对照.csv')
        exp.save(pd.concat(record_rows, ignore_index=True), out / '逐条配对误判.csv')


def paired_metrics(frame):
    y = frame['真实标签']
    row = {'样本数': len(y), '真实未镀上': int(y.eq(0).sum()),
           '真实镀上': int(y.eq(1).sum())}
    for role in ('基线', '候选'):
        p = frame[f'预测标签_{role}']
        misses = int((y.eq(0) & p.eq(1)).sum())
        alarms = int((y.eq(1) & p.eq(0)).sum())
        row.update({f'{role}_漏判未镀上': misses, f'{role}_误报未镀上': alarms,
                    f'{role}_准确率': float(p.eq(y).mean()),
                    f'{role}_未镀上召回率': 1 - misses / row['真实未镀上'] if row['真实未镀上'] else np.nan,
                    f'{role}_镀上召回率': 1 - alarms / row['真实镀上'] if row['真实镀上'] else np.nan})
    row['准确率变化_百分点'] = (row['候选_准确率'] - row['基线_准确率']) * 100
    row['未镀上召回变化_百分点'] = (row['候选_未镀上召回率'] - row['基线_未镀上召回率']) * 100
    row['漏判变化_条'] = row['候选_漏判未镀上'] - row['基线_漏判未镀上']
    row['误报变化_条'] = row['候选_误报未镀上'] - row['基线_误报未镀上']
    row['纠正记录数'] = int(frame['判别变化'].eq('纠正').sum())
    row['新增误判数'] = int(frame['判别变化'].eq('新增误判').sum())
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=GROUPS, default='models')
    parser.add_argument('--models', help='逗号分隔的确切模型名，覆盖阶段默认模型')
    parser.add_argument('--data', type=Path, help='线性头、前处理和提示频阈阶段默认用筛后数据')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--checkpoint', dest='tabicl_path', type=Path)
    parser.add_argument('--tabpfn-checkpoint', dest='tabpfn_path', type=Path)
    parser.add_argument('--tabpfn-version', choices=('3.5', '3', '2.5'), default='3.5')
    parser.add_argument('--tabpfn-estimators', type=int, default=4)
    parser.add_argument('--tabicl-estimators', type=int, default=4)
    parser.add_argument('--catboost-iterations', type=int, default=150)
    parser.add_argument('--ctgan-epochs', type=int, default=100)
    parser.add_argument('--adapter-epochs', type=int, default=25)
    parser.add_argument('--workers', type=int, default=1, help='CPU 可并行，CUDA 必须为 1')
    parser.add_argument('--threads', type=int, default=1, help='每个进程使用的 CPU 线程数')
    parser.add_argument('--bootstrap-repeats', type=int, default=200)
    parser.add_argument('--preflight', action='store_true', help='真实数据单次训练与预测检查')
    parser.add_argument('--smoke-folds', type=int, default=0, help='只检验前 N 个来源，不生成模型汇总')
    parser.add_argument('--fixed-only', action='store_true', help='仅进行固定0.5阈值的外层留来源对照')
    args = parser.parse_args()
    args.min_accuracy = .85
    if (min(args.workers, args.threads, args.tabpfn_estimators, args.tabicl_estimators, args.catboost_iterations,
            args.ctgan_epochs, args.adapter_epochs) < 1 or
            min(args.bootstrap_repeats, args.smoke_folds) < 0):
        parser.error('进程数和线程数须为正整数，重复数和冒烟折数须非负')
    if args.fixed_only and args.smoke_folds:
        parser.error('--fixed-only 与 --smoke-folds 请分开使用')
    if args.tabicl_path and not args.tabicl_path.is_file():
        parser.error('找不到指定的 TabICLv2 权重文件')
    if args.tabpfn_path and not args.tabpfn_path.is_file():
        parser.error('找不到指定的 TabPFN 权重文件')
    exp_parameters = dict(preprocess='legacy', seed=42, ctgan_ratio=.25,
                          adapter_lr=.001, adapter_bottleneck=16, min_success_recall=.85,
                          min_failure_recall=.60)
    vars(args).update(exp_parameters)
    chosen = GROUPS[args.stage] if not args.models else tuple(s.strip() for s in args.models.split(',') if s.strip())
    if not chosen or set(chosen) - SPECS.keys():
        parser.error('模型名无效。可用模型：' + ', '.join(SPECS))
    specs = {name: SPECS[name] for name in chosen}
    feature_candidates = {name: mode for name, mode in FEATURE_VARIANTS.items() if name in specs}
    feature_candidates.update({name: 'modalfreq' for name in (SOLVENT_KOH, *SVC_CHECK) if name in specs})
    args.refine_thresholds = (
        args.stage in {'pretreatment_opt', 'prompt_spectral'} or bool(feature_candidates)
    ) and not args.fixed_only
    linear_heads = tuple(name for name in specs if name in LINEAR_HEADS)
    if args.fixed_only and linear_heads:
        parser.error('线性分类头需要内层留来源训练，请省略 --fixed-only')
    if args.data is None:
        use_filtered = (args.stage in {'linear_head', 'pretreatment_opt', 'prompt_spectral'}
                        or linear_heads or RANDOM_PRETREATMENT in specs or feature_candidates)
        args.data = HERE / ('PI_nickel_data_filtered.csv' if use_filtered else 'PI_nickel_data_completed.csv')
    deps_specs = dict(specs)
    for name in {RANDOM_PRETREATMENT, *feature_candidates} & deps_specs.keys():
        deps_specs[name] = ('random25', {'svc': 1.}) if name in SVC_CHECK else SPECS[RANDOM_TRIPLE]
    args.actual_device = exp.check_deps(deps_specs, args.device)
    if args.actual_device == 'cuda' and args.workers != 1:
        parser.error('CUDA 请使用一个工作进程')
    d, x, y, groups, audit, conflicts, counts = exp.read_data(args.data)
    if args.smoke_folds >= counts['来源数']:
        parser.error('冒烟折数须小于完整来源数。完整实验请省略 --smoke-folds。')
    components = {(method, c) for method, weights in specs.values() for c in weights}
    frames = {}
    if PROCESS in specs:
        frames['process'] = process_inputs(d, x)
    if any(name in specs for name, _ in CHEMISTRY_GROUPS.values()):
        frames.update(chemistry_features(d, x))
    if RANDOM_PRETREATMENT in specs or feature_candidates:
        frames[PRETREATMENT] = pretreatment_features(d, x)
    solvent_audit = None
    if SOLVENT_KOH in specs or SVC_CHECK[1] in specs:
        frames['solventfacts'], solvent_audit = extract_solvent_koh(d, x.index)
    prompt_cues = None
    if any(FEATURE_MODES[mode][0] for mode in feature_candidates.values()):
        prompt_cues = process_text_cues(d, x.index, include_verified_uv=bool(UV_MODES.intersection(feature_candidates.values())))
    params = (x, frames, y, groups, components, args, prompt_cues)
    if args.preflight:
        init_worker(*params)
        scores, aug_log, _, feature_log = score_split(next(split_plan(groups, 1)))
        for (method, component, query), values in scores.items():
            print(f'检查通过 {method}/{component}，留出 {query[0]}，预测 {len(values)} 条')
        for row in aug_log:
            print(f"{row['方法']} 生成：{row['实际生成数']} 条")
        for row in feature_log:
            print(f"{row['特征模块']} 新增 {row['新增特征数']} 列镀前特征")
        return
    out = args.out or HERE / f'results_{args.stage}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    out.mkdir(parents=True, exist_ok=False)
    config = {'参数': vars(args), '模型': specs, '数据统计': counts,
              '数据SHA256': hashlib.sha256(args.data.read_bytes()).hexdigest(),
              '权重SHA256': hashlib.sha256(args.tabicl_path.read_bytes()).hexdigest() if args.tabicl_path else None,
              'TabPFN权重SHA256': hashlib.sha256(args.tabpfn_path.read_bytes()).hexdigest() if args.tabpfn_path else None,
              '软件版本': exp.version_info(), '状态': '运行中'}
    if linear_heads:
        config['线性分类头'] = {'模型': list(linear_heads), 'L2_C': HEAD_C,
                             '阈值分组折数': HEAD_GROUP_FOLDS, '阈值头训练分组折数': HEAD_GROUP_FOLDS}
    if feature_candidates:
        config['镀前特征模块'] = feature_candidates
    def save_config():
        (out / '实验配置.json').write_text(
            json.dumps(config, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    save_config()
    print(f'{args.actual_device}, {counts}', flush=True)
    try:
        if solvent_audit is not None:
            exp.save(solvent_audit, out / '溶剂碱浴逐条依据.csv')
            facts = frames['solventfacts']
            exp.save([{'特征': c, '有效记录数': int(facts[c].notna().sum()),
                       '有效来源数': len(set(groups[facts[c].notna()]))} for c in facts],
                     out / '溶剂碱浴覆盖.csv')
        audit_frame = frames.get(PRETREATMENT, frames.get(BOTH))
        if audit_frame is not None:
            coverage, pairs = chemistry_audit(x, audit_frame, groups)
            exp.save(coverage, out / '新增特征来源覆盖.csv')
            exp.save(pairs, out / '重点记录输入核查.csv')
        if PROCESS in specs:
            corrected = frames['process']
            exp.save([{'特征': c, '非空条数': int(corrected[c].notna().sum()),
                       '覆盖来源数': len(set(groups[corrected[c].notna()]))}
                      for c in corrected if c.startswith('核实工艺__')], out / '工艺特征覆盖.csv')
        exp.save(conflicts, out / '相同输入核查.csv')
        tasks = list(split_plan(groups, args.smoke_folds, args.fixed_only))
        if linear_heads:
            outer = list(LeaveOneGroupOut().split(x, y, groups))
            head_components = {(specs[name][0], c) for name in linear_heads for c in specs[name][1]}
            head_plans, head_tasks = plan_linear_head(
                outer[:args.smoke_folds or None], y, groups, args.seed, head_components,
            )
            tasks.extend(head_tasks)
        if any(method == 'ctgan' for method, _ in components):
            coverage = []
            for train, queries, *selection in tasks:
                if selection and not any(method == 'ctgan' for method, _ in selection[0]):
                    continue
                _, fields, common = exp.select_fields(x.iloc[train], y[train])
                coverage.append({'留出来源': ' | '.join(sorted({source for key, _ in queries for source in key})),
                                 '可用点值字段': ', '.join(field[2] for field in fields),
                                 '训练失败共同完整样本数': int(common.sum()),
                                 '可增强': bool(fields)})
            exp.save(coverage, out / 'CTGAN训练折覆盖.csv')
            if not all(row['可增强'] for row in coverage):
                raise RuntimeError('部分训练折无法做CTGAN增强，见 CTGAN训练折覆盖.csv；请选择其他实验组')
        scores, aug_log, synthetic, feature_log = {}, [], [], []
        def collect(results):
            for i, (result, logs, samples, features) in enumerate(results, 1):
                scores.update(result)
                aug_log.extend(logs)
                synthetic.extend(samples)
                feature_log.extend(features)
                if i == 1 or i % 10 == 0 or i == len(tasks):
                    print(f'已完成评分训练集 {i}/{len(tasks)}', flush=True)

        if args.workers == 1:
            init_worker(*params)
            collect(map(score_split, tasks))
        else:
            with ProcessPoolExecutor(args.workers, initializer=init_worker, initargs=params) as pool:
                collect(pool.map(score_split, tasks))
        if feature_log:
            exp.save(feature_log, out / '各训练折特征提取模块.csv')
        if args.fixed_only:
            if aug_log:
                exp.save(aug_log, out / '增强训练日志.csv')
                exp.save(synthetic, out / '合成样本审计.csv')
            fixed_report(d, y, groups, specs, scores, out)
            complete = True
        else:
            runner = StoredScores(groups, scores, aug_log, synthetic)
            head_scorer = LinearHeadScores(y, scores, runner, head_plans, args.seed) if linear_heads else None
            complete = exp.run(d, x, y, groups, args, specs, out, runner=runner,
                               linear_heads=linear_heads, head_scorer=head_scorer)
        if complete:
            paired_report(out)
            if args.stage == 'uv_ablation' and COMBINED in specs and not args.fixed_only:
                from alert_acceptance import alert_report
                alert_report(out)
        config['状态'] = '完成' if complete else '冒烟验证通过，无整体指标'
    except BaseException as exc:
        config.update(状态='失败或中断', 错误=repr(exc))
        raise
    finally:
        save_config()
    print(out.resolve(), flush=True)


if __name__ == '__main__':
    main()
