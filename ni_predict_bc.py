"""B/C嵌套留来源实验。运行 python ni_predict_bc.py --data 原始训练数据.csv"""
from pathlib import Path
from datetime import datetime
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
import ni_predict_fusion_adapter_gate as base

NAMES = ['Fusion_Logistic45_TabICL55', 'original_TabICLv2',
         'original_Fusion_SVC25_TabICL75']
GRID = np.round(np.arange(.30, .851, .05), 2)


def select_constrained(y, scores, floor=.80):
    """仅接收外层训练侧汇总的内层OOF；成功召回约束，失败召回优先。"""
    y, scores = np.asarray(y), np.asarray(scores, float)
    if not 0 < floor <= 1 or len(y) != len(scores) or not len(y):
        raise ValueError('无效阈值选择输入')
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError('模型分数必须有限且在[0,1]内')
    if set(np.unique(y)) != {0, 1}:
        raise ValueError('汇总内层OOF标签必须有两类；不以训练内预测替代OOF')
    rows = []
    for t in GRID:
        v = base.metrics(y, (scores >= t).astype(int), scores)
        rows.append(dict(阈值=float(t), 内层满足成功召回约束=v['镀上召回率'] >= floor, **v))
    feasible = [r for r in rows if r['内层满足成功召回约束']]
    if feasible:
        best = max(feasible, key=lambda r: (r['未镀上召回率'], r['平衡准确率'],
                   r['宏平均F1'], -abs(r['阈值']-.5), -r['阈值']))
        status = '粗网格存在可行阈值'
    else:
        # 不能悄悄降低80%约束；回退全判成功，明确记录失败识别退化。
        best = dict(阈值=0., 内层满足成功召回约束=True,
                    **base.metrics(y, np.ones(len(y), int), scores))
        rows.append(best)
        status = '粗网格不可行；回退0全判成功，需检查模型分数'
    best = dict(best, 阈值选择状态=status,
                位于网格边界=bool(best['阈值'] in (GRID[0], GRID[-1])),
                使用回退=not bool(feasible))
    return best, pd.DataFrame(rows)


def prepare_data(path, out, cohort='expanded', policy='recommended', expected=102):
    raw = base.read_csv(path)
    if base.TARGET not in raw:
        raise ValueError('请提供原始配方训练CSV，不是模型结果汇总表；缺少 '+base.TARGET)
    raw['BC原始CSV行号'] = np.arange(len(raw)) + 2
    d, audit = base.apply_label_policy(raw, policy)
    audit.to_csv(out/'标签与纳入审核.csv', index=False, encoding='utf-8-sig')
    if '分组ID' not in d or d['分组ID'].isna().any() or d['分组ID'].astype(str).str.strip().eq('').any():
        raise ValueError('每条记录必须有分组ID，不能随机拆分代替来源分组')
    d['分组ID'] = d['分组ID'].astype(str).str.strip()
    x = base.features(d)
    y = d[base.TARGET].astype(int).to_numpy()
    g = d['分组ID'].to_numpy()
    ax = base._original_features(d) if cohort == 'original' else x[base.expanded_feature_columns()]
    key = ax.fillna('__NA__').astype(str).agg('|'.join, axis=1) + '|' + d['分组ID']
    conflict = key.map(pd.DataFrame({'k': key, 'y': y}).groupby('k')['y'].nunique()).gt(1)
    dup = pd.DataFrame({'k': key, 'y': y}).duplicated()
    remove = conflict | dup
    audit = d.copy()
    audit['排除原因'] = np.where(conflict, '相同可用输入标签冲突', np.where(dup, '同来源相同输入标签重复', ''))
    audit.to_csv(out/'数据审核.csv', index=False, encoding='utf-8-sig')
    d, x = d.loc[~remove].reset_index(drop=True), x.loc[~remove].reset_index(drop=True)
    y, g = y[~remove], g[~remove]
    d.to_csv(out/'有效训练记录.csv', index=False, encoding='utf-8-sig')
    x.to_csv(out/'模型输入特征.csv', index=False, encoding='utf-8-sig')
    if set(np.unique(y)) != {0, 1} or len(np.unique(g)) < 3:
        raise ValueError('有效样本需要两类标签及至少3个来源')
    if expected and len(y) != expected:
        raise ValueError(f'有效样本为{len(y)}，不是预期{expected}。请核对数据审核，勿盲目补行；确认口径后可设--expected-n 0。')
    return d, x, y, g, dict(原始行数=len(raw), 有效样本数=len(y),
        未镀上数=int(sum(y == 0)), 镀上数=int(sum(y == 1)), 来源数=len(np.unique(g)))


def make_models(device, checkpoint):
    base.FOUNDATION_DEVICE = device
    base.FOUNDATION_PATHS = {'tabicl': checkpoint} if checkpoint else {}
    base.MODEL_SET = 'all'
    base.MODEL_NAMES = NAMES
    return base.candidates()


class ScoreCache:
    """同训练行/测试行/模型缓存组件分数；每次实验独立创建，不跨数据复用。"""
    def __init__(self, x, y):
        self.x, self.y, self.cache = x, y, {}

    def score(self, model, tr, te):
        if set(tr) & set(te):
            raise AssertionError('训练与测试行重叠')
        key = (base.joblib.hash(model.get_params(deep=True)), tuple(tr), tuple(te))
        if key in self.cache:
            return self.cache[key].copy()
        est = model.named_steps['model']
        if isinstance(est, base.MultiScoreFusionClassifier):
            s = est.combine_scores([self.score(m, tr, te) for m in est.estimators])
        elif isinstance(est, base.WeightedFusionClassifier):
            s = est.svc_weight*self.score(est.svc, tr, te) + (1-est.svc_weight)*self.score(est.tabicl, tr, te)
        else:
            fitted = base.fit_safe(model, self.x.iloc[tr], self.y[tr])
            try:
                s = base.score1(fitted, self.x.iloc[te])
            finally:
                base.release_foundation_backends(fitted)
                adapter = fitted.named_steps.get('model')
                if hasattr(adapter, 'release_backend'):
                    adapter.release_backend()
        s = np.asarray(s, float)
        if s.shape != (len(te),) or not np.isfinite(s).all() or ((s < 0) | (s > 1)).any():
            raise ValueError('无效模型分数')
        self.cache[key] = s.copy()
        return s


def run_nested(models, d, x, y, g, out, floor=.8, repeats=2000):
    cache = ScoreCache(x, y)
    details, folds, grids, splits, inner_details = [], [], [], [], []
    for fold, (tr, te) in enumerate(base.LeaveOneGroupOut().split(x, y, g), 1):
        held = g[te][0]
        print(f'外层{fold}/{len(np.unique(g))} 留出{held}：训练{len(tr)}，测试{len(te)}', flush=True)
        assert not set(g[tr]) & set(g[te])
        inner_splits = [(tr[a], tr[b]) for a, b in base.LeaveOneGroupOut().split(x.iloc[tr], y[tr], g[tr])]
        for a, b in inner_splits:
            assert not set(g[a]) & set(g[b]) and not set(g[te]) & (set(g[a]) | set(g[b]))
        splits.append(dict(外层折=fold, 留出来源=held,
            训练CSV行号=d.iloc[tr]['BC原始CSV行号'].tolist(), 测试CSV行号=d.iloc[te]['BC原始CSV行号'].tolist(),
            内层=[dict(训练CSV行号=d.iloc[a]['BC原始CSV行号'].tolist(),
                       验证CSV行号=d.iloc[b]['BC原始CSV行号'].tolist(),
                       单类训练折=len(np.unique(y[a])) < 2) for a, b in inner_splits]))
        for name, model in models.items():
            inner = np.full(len(y), np.nan)
            selected_weight = np.nan
            if name in ('SVC_TabICL_内层选权重', 'SVC_TabPFN35_内层选权重'):
                ref = model.named_steps['model']
                inner_svc, inner_tab = np.full(len(y), np.nan), np.full(len(y), np.nan)
                for a, b in inner_splits:
                    inner_svc[b] = cache.score(ref.svc, a, b)
                    inner_tab[b] = cache.score(ref.tabicl, a, b)
                candidates = []
                for w in ((0., .25, .50, .75, 1.) if name == 'SVC_TabPFN35_内层选权重' else (0., .15, .25, .35, .5)):
                    scores = w*inner_svc + (1-w)*inner_tab
                    choice, _ = select_constrained(y[tr], scores[tr], floor)
                    candidates.append((choice, w, scores))
                choice, selected_weight, inner = max(candidates, key=lambda z: (
                    not z[0]['使用回退'], z[0]['未镀上召回率'], z[0]['平衡准确率'],
                    z[0]['宏平均F1'], -abs(z[1]-.25)))
            else:
                for a, b in inner_splits:
                    inner[b] = cache.score(model, a, b)
            if not np.isfinite(inner[tr]).all():
                raise AssertionError('内层OOF覆盖不完整')
            if name == NAMES[0]:
                # 保留原45/55的宏F1阈值目标及默认阈值，而非改成新约束。
                t = base.choose_threshold(y[tr], inner[tr], model)
                selected = dict(阈值=t, 阈值选择状态='原45/55宏F1目标',
                    位于网格边界=t in (GRID[0], GRID[-1]), 使用回退=False,
                    **base.metrics(y[tr], (inner[tr] >= t).astype(int), inner[tr]))
                grid = base.threshold_table(y[tr], inner[tr])
                scheme = '原基线内层宏F1'
            else:
                selected, grid = select_constrained(y[tr], inner[tr], (.85 if name.endswith('_约束85') else .90 if name.endswith('_约束90') else floor))
                t, scheme = selected['阈值'], '内层成功召回约束_失败优先'
            for r in grid.to_dict('records'):
                grids.append(dict(模型=name, 外层折=fold, 留出来源=held, **r))
            for idx in tr:
                inner_details.append(dict(模型=name, 外层折=fold, 外层留出来源=held,
                    原始CSV行号=int(d.iloc[idx]['BC原始CSV行号']), 来源=g[idx], 真实标签=int(y[idx]),
                    内层OOF成功分数=float(inner[idx])))
            if np.isfinite(selected_weight):
                ref = model.named_steps['model']
                score = selected_weight*cache.score(ref.svc, tr, te) + (1-selected_weight)*cache.score(ref.tabicl, tr, te)
            else:
                score = cache.score(model, tr, te)
            folds.append(dict(模型=name, 外层折=fold, 留出来源=held, 阈值方案=scheme,
                内层选定SVC权重=selected_weight, 训练数=len(tr), 测试数=len(te), 训练失败数=int(sum(y[tr] == 0)),
                测试失败数=int(sum(y[te] == 0)), 内层单类训练折数=sum(len(np.unique(y[a])) < 2 for a, b in inner_splits),
                成功召回约束=(.85 if name.endswith('_约束85') else .90 if name.endswith('_约束90') else floor) if name != NAMES[0] else np.nan,
                **{'内层_'+k: v for k, v in selected.items()},
                **{'外层_'+k: v for k, v in base.metrics(y[te], (score >= t).astype(int), score).items()}))
            for mode, threshold in [('默认阈值0.5', .5), (scheme, t)]:
                for idx, s in zip(te, score):
                    pred = int(s >= threshold)
                    row = d.iloc[idx].to_dict()
                    row.update(模型=name, 阈值方案=mode, 外层折=fold, 真实标签=int(y[idx]),
                        预测标签=pred, 成功分数=float(s), 失败分数=float(1-s), 所用阈值=float(threshold),
                        分数说明='基础模型输出及融合分数未经校准；SVC为sigmoid决策分数，不等同真实成功率',
                        误判类型='正确' if pred == y[idx] else ('失败误判成功' if y[idx] == 0 else '成功误判失败'))
                    details.append(row)
        # 每折保存进度；partial文件不作为完成结果，不进行外层选模。
        pd.DataFrame(details).to_csv(out/'逐条OOF_进行中.csv', index=False, encoding='utf-8-sig')
        pd.DataFrame(folds).to_csv(out/'各折阈值与诊断.csv', index=False, encoding='utf-8-sig')
    q = pd.DataFrame(details)
    q.to_csv(out/'逐条OOF预测.csv', index=False, encoding='utf-8-sig')
    q[q['误判类型'] != '正确'].to_csv(out/'全部误判记录.csv', index=False, encoding='utf-8-sig')
    q[q['误判类型'] == '失败误判成功'].to_csv(out/'漏判失败_优先核查.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(inner_details).to_csv(out/'内层OOF阈值依据.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(grids).to_csv(out/'内层阈值候选表.csv', index=False, encoding='utf-8-sig')
    (out/'分折索引.json').write_text(json.dumps(splits, ensure_ascii=False, indent=2), encoding='utf-8')
    summaries, intervals, source_rows = [], [], []
    for (name, mode), part in q.groupby(['模型', '阈值方案'], sort=False):
        yy, pp, ss, gg = [part[c].to_numpy() for c in ['真实标签', '预测标签', '成功分数', '分组ID']]
        summaries.append(dict(模型=name, 阈值方案=mode,
            评价用途='固定候选嵌套留来源；基于既往结果制定，仍需新来源验证', **base.metrics(yy, pp, ss)))
        print(f'来源bootstrap：{name} / {mode}', flush=True)
        intervals.extend(dict(模型=name, 阈值方案=mode, **r) for r in base.source_bootstrap(yy, pp, ss, gg, repeats=repeats))
        for group, part_g in part.groupby('分组ID', sort=False):
            source_rows.append(dict(模型=name, 阈值方案=mode, 来源=group, 样本数=len(part_g),
                **base.metrics(part_g['真实标签'].to_numpy(), part_g['预测标签'].to_numpy(), part_g['成功分数'].to_numpy())))
    pd.DataFrame(summaries).to_csv(out/'各模型独立嵌套验证对比.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(intervals).to_csv(out/'来源Bootstrap区间.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(source_rows).to_csv(out/'各来源表现.csv', index=False, encoding='utf-8-sig')
    fd = pd.DataFrame(folds)
    fd.groupby('模型')['内层_阈值'].agg(['min','median','max','std','nunique']).to_csv(out/'阈值稳定性.csv', encoding='utf-8-sig')
    (out/'逐条OOF_进行中.csv').unlink(missing_ok=True)
    return q


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default=str(Path(__file__).parent/'PI基底镀镍数据.csv'))
    parser.add_argument('--out', default=None)
    parser.add_argument('--device', choices=['auto','cpu','cuda'], default='auto')
    parser.add_argument('--tabicl-path', default=None)
    parser.add_argument('--cohort', choices=['original','expanded'], default='expanded')
    parser.add_argument('--label-policy', choices=['recommended','raw'], default='recommended')
    parser.add_argument('--expected-n', type=int, default=102)
    parser.add_argument('--min-success-recall', type=float, default=.80)
    parser.add_argument('--bootstrap-repeats', type=int, default=2000)
    args = parser.parse_args()
    if not Path(args.data).is_file():
        parser.error('找不到原始配方训练CSV；请使用 --data 指定，勿使用模型结果汇总表')
    if not 0 < args.min_success_recall <= 1 or args.bootstrap_repeats < 1 or args.expected_n < 0:
        parser.error('成功召回下限须在(0,1]，bootstrap次数须为正数，expected-n不能为负')
    out = Path(args.out) if args.out else Path(__file__).parent/('results_BC_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error('输出目录非空；请用新目录以免混入旧结果')
    d, x, y, g, counts = prepare_data(args.data, out, args.cohort, args.label_policy, args.expected_n)
    print(counts, flush=True)
    versions = base.package_versions()
    config = dict(vars(args), **counts, 数据SHA256=hashlib.sha256(Path(args.data).read_bytes()).hexdigest(),
        依赖版本=versions, 阈值网格=GRID.tolist(), 模型=NAMES, 状态='运行中',
        说明='固定候选来源嵌套验证；不使用外层选择阈值；本轮不训练Adapter或校准器')
    (out/'实验配置.json').write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
    models = make_models(args.device, args.tabicl_path)
    config['模型'] = list(models)
    (out/'实验配置.json').write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
    base.check_compute_device(args.device)
    run_nested(models, d, x, y, g, out, args.min_success_recall, args.bootstrap_repeats)
    config['状态'] = '已完成'
    (out/'实验配置.json').write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
    print('全部完成，结果目录：'+str(out.resolve()), flush=True)


if __name__ == '__main__':
    main()
