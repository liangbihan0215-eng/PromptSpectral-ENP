"""100 条 PI 化学镀镍数据（剔除 JP2007077439_family）的留来源评估与新配方预测。"""
import argparse
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import run_targeted_ablation as r

HERE = Path(__file__).resolve().parent
RAW_DATA = HERE / 'PI_nickel_data_filtered.csv'
DATA = HERE / 'PI_nickel_data_100.csv'
EXCLUDED_GROUPS = ('JP2007077439_family',)
REF, JOINT = r.RANDOM_PRETREATMENT, r.COMBINED
STRATEGY = '成功召回85%_失败优先'
WEIGHT_GRID = (0.0, 0.2, 0.3, 0.4, 0.5)
MODEL_ORDER = ('原联合版', '纯前处理版', '内层寻优融合候选')


def prepare_filtered_csv(raw_path=RAW_DATA, out_path=DATA):
    """从原始筛选表中剔除指定来源组，生成 100 条训练表。"""
    df = pd.read_csv(raw_path, encoding='utf-8-sig')
    mask = ~df['分组ID'].astype(str).isin(EXCLUDED_GROUPS)
    if '原分组ID' in df.columns:
        mask &= ~df['原分组ID'].astype(str).isin(EXCLUDED_GROUPS)
    filtered = df.loc[mask].copy()
    filtered.to_csv(out_path, index=False, encoding='utf-8-sig')
    return out_path


def load_training():
    if not DATA.exists():
        prepare_filtered_csv()
    data, x, y, groups, *_ = r.exp.read_data(DATA)
    if (len(y), int(sum(y == 0)), len(set(groups))) != (100, 18, 21):
        raise ValueError(
            f'需要剔除 {EXCLUDED_GROUPS} 后的 100 条数据（18 条未镀上、21 个来源），'
            f'当前为 ({len(y)}, {int(sum(y == 0))}, {len(set(groups))})'
        )
    return data, x, y, groups


def select_blend_weight(y, ref_score, joint_score, grid=WEIGHT_GRID):
    """仅在内层 OOF 上选择最优融合权重 w（w 为 JOINT 权重，1-w 为 REF 权重）。"""
    best_w, best_key = 0.0, (-1.0, -1e9)
    for w in grid:
        score = w * joint_score + (1.0 - w) * ref_score
        auc = float(roc_auc_score(y, score))
        neg_brier = -float(np.mean((y - score) ** 2))
        key = (round(auc, 6), round(neg_brier, 6))
        if key > best_key:
            best_key = key
            best_w = float(w)
    return best_w


def cutoff(y, score, use_constrained, fail_min=0.80, pass_min=0.88):
    """仅在内层 OOF 或全队列 OOF 上确定分类阈值。"""
    original, grid = r.exp.threshold(y, score, 0.85)
    if not use_constrained:
        return float(original['阈值']), '失败优先'
    selected, feasible, _ = r.exp.accuracy_constrained_threshold(grid, original, fail_min, pass_min)
    status = (
        f'双召回约束({fail_min:.2f}/{pass_min:.2f})准确率优先'
        if feasible else '内层无可行阈值，回退失败优先'
    )
    return float(selected['阈值']), status


def align(table, keys, score):
    data = table[table['模型'].isin([JOINT, REF])]
    result = data.pivot(index=keys, columns='模型', values=score).reset_index()
    if not np.isfinite(result[[REF, JOINT]].to_numpy()).all():
        raise ValueError('特征版本分数缺失或无穷')
    return result


def summarize(folder, training, y, groups, fail_min=0.80, pass_min=0.88):
    keys = ['外层折', '记录ID', '真实标签']
    detail = pd.read_csv(folder / '逐条OOF预测.csv')
    test = align(detail[detail['阈值方案'].eq(STRATEGY)], keys + ['分组ID'], '成功分数')
    inner = align(pd.read_csv(folder / '内层OOF阈值依据.csv'), keys + ['外层留出来源'], '内层OOF成功分数')

    n_samples, n_groups = len(y), len(set(groups))
    truth = dict(zip(training['记录ID'].astype(int), zip(y, groups)))
    if len(test) != n_samples or test['记录ID'].nunique() != n_samples or test['外层折'].nunique() != n_groups:
        raise ValueError(f'外层结果不完整：期望 {n_samples} 条 / {n_groups} 折')
    for row in test.itertuples():
        if truth[row.记录ID] != (row.真实标签, row.分组ID):
            raise ValueError('评估数据版本不匹配')

    records = []
    fold_weights = []
    for fold, held in test.groupby('外层折'):
        source, = held['分组ID'].unique()
        train = inner[inner['外层折'].eq(fold)]
        expected = {i for i, (_, s) in truth.items() if s != source}
        if set(train['记录ID']) != expected or len(train) != len(expected) or not train['外层留出来源'].eq(source).all():
            raise ValueError('内外层来源划分不一致')

        y_in = train['真实标签'].to_numpy()
        ref_in, joint_in = train[REF].to_numpy(), train[JOINT].to_numpy()
        ref_out, joint_out = held[REF].to_numpy(), held[JOINT].to_numpy()

        w_fold = select_blend_weight(y_in, ref_in, joint_in)
        fold_weights.append({'外层折': fold, '留出来源': source, '内层最优JOINT权重': w_fold})

        candidates = [
            ('原联合版', joint_in, joint_out, False, 1.0),
            ('纯前处理版', ref_in, ref_out, True, 0.0),
            ('内层寻优融合候选', w_fold * joint_in + (1.0 - w_fold) * ref_in,
             w_fold * joint_out + (1.0 - w_fold) * ref_out, True, w_fold),
        ]
        for name, s_in, s_out, use_con, w_used in candidates:
            t, status = cutoff(y_in, s_in, use_con, fail_min=fail_min, pass_min=pass_min)
            out = held[keys + ['分组ID']].copy()
            out['模型'] = name
            out['JOINT权重'] = w_used
            out['成功分数'] = s_out
            out['阈值'] = t
            out['阈值策略'] = status
            out['预测标签'] = (s_out >= t).astype(int)
            records.append(out)

    details = pd.concat(records, ignore_index=True)

    # 校验原联合版与底层脚本输出完全一致
    old = detail[detail['阈值方案'].eq(STRATEGY) & detail['模型'].eq(JOINT)].set_index('记录ID').sort_index()
    reproduced = details[details['模型'].eq('原联合版')].set_index('记录ID').sort_index()
    if not np.array_equal(old['预测标签'], reproduced['预测标签']):
        raise ValueError('基线复算不一致')

    rows = []
    for name in MODEL_ORDER:
        f = details[details['模型'].eq(name)]
        y_true = f['真实标签'].to_numpy()
        y_pred = f['预测标签'].to_numpy()
        s_pred = f['成功分数'].to_numpy()
        fail = (y_true == 0)
        ok = (y_pred == y_true)
        fail_rec = float(ok[fail].mean())
        pass_rec = float(ok[~fail].mean())
        rows.append({
            '模型': name,
            '准确率': float(ok.mean()),
            '平衡准确率': 0.5 * (fail_rec + pass_rec),
            '未镀上召回率': fail_rec,
            '镀上召回率': pass_rec,
            'ROC_AUC': float(roc_auc_score(y_true, s_pred)),
            '判对数': int(ok.sum()),
            '漏判': int((~ok & fail).sum()),
            '误报': int((~ok & ~fail).sum()),
        })
    metrics = pd.DataFrame(rows).set_index('模型')

    # 动态选择最优模型：在不增加漏判的前提下，优先选判对数最高者（再按漏判更少、ROC_AUC 更高排序）
    base_miss = int(metrics.loc['原联合版', '漏判'])
    eligible = metrics[metrics['漏判'] <= base_miss]
    chosen = eligible.sort_values(
        by=['判对数', '漏判', 'ROC_AUC'], ascending=[False, True, False]
    ).index[0]

    # 在全队列 OOF 上确定新配方预测所需的最终权重与阈值
    y_all = test['真实标签'].to_numpy()
    ref_all, joint_all = test[REF].to_numpy(), test[JOINT].to_numpy()
    if chosen == '原联合版':
        final_w, use_con = 1.0, False
    elif chosen == '纯前处理版':
        final_w, use_con = 0.0, True
    else:
        final_w = select_blend_weight(y_all, ref_all, joint_all)
        use_con = True
    score_all = final_w * joint_all + (1.0 - final_w) * ref_all
    final_t, final_status = cutoff(y_all, score_all, use_con, fail_min=fail_min, pass_min=pass_min)

    decision = {
        '模型': chosen,
        '融合权重_JOINT': float(final_w),
        '融合权重_REF': float(1.0 - final_w),
        '新配方阈值': float(final_t),
        '阈值策略': final_status,
        '剔除来源': list(EXCLUDED_GROUPS),
        '训练样本数': int(n_samples),
        '训练数据SHA256': sha256(DATA.read_bytes()).hexdigest(),
    }
    details.to_csv(folder / '100条逐条评估.csv', index=False, encoding='utf-8-sig')
    metrics.to_csv(folder / '准确率与漏判对照.csv', encoding='utf-8-sig')
    pd.DataFrame(fold_weights).to_csv(folder / '各折内层寻优权重.csv', index=False, encoding='utf-8-sig')
    (folder / '预测配置.json').write_text(json.dumps(decision, indent=2, ensure_ascii=False), encoding='utf-8')
    print(metrics.to_string())
    print(f'\n新配方自动选用：{chosen}（JOINT权重={final_w:.2f}, 阈值={final_t:.4f}）')
    print('结果目录：', folder)


def predict(args, training, x, y):
    decision = json.loads((args.results / '预测配置.json').read_text(encoding='utf-8'))
    if decision['训练数据SHA256'] != sha256(DATA.read_bytes()).hexdigest():
        raise ValueError('预测配置和训练数据不匹配')
    new = r.exp.base.read_csv(args.predict)
    if new.empty:
        raise ValueError('新配方文件没有数据行')
    if '记录ID' not in new:
        new['记录ID'] = np.arange(1, len(new) + 1)
    if new['记录ID'].isna().any() or new['记录ID'].astype(str).duplicated().any():
        raise ValueError('新配方记录ID须唯一且非空')
    nx = r.exp.prediction_inputs(new).reindex(columns=x.columns)
    if nx.isna().all(axis=1).any():
        raise ValueError('有配方未能读取任何镀前特征，请使用训练数据中的字段名和单位')

    pre = r.pretreatment_features(training, x)
    query = r.pretreatment_features(new, nx)
    seed = r.exp.seed_for(42, 'random25', x.index)
    _, labels, donors, _ = r.exp.augment(x, y, 'random25', seed, 0.25, 100, 'cpu')
    aug = pd.concat([pre, pre.loc[[row['供体记录ID'] for row in donors]]])

    params = SimpleNamespace(
        actual_device=r.exp.check_deps({r.TRIPLE: r.SPECS[r.TRIPLE]}, args.device),
        seed=42,
        preprocess='legacy',
        tabicl_path=args.checkpoint,
        catboost_iterations=150,
        threads=1,
        tabicl_estimators=args.tabicl_estimators,
    )

    def score(train, test):
        return sum(
            weight * r.exp.one_component(c, train, labels, test, params)
            for c, weight in r.SPECS[r.TRIPLE][1].items()
        )

    w = float(decision.get('融合权重_JOINT', 1.0))
    s_joint = None
    s_ref = None
    if w > 0.0:
        cues = r.process_text_cues(training, x.index)
        qc = r.process_text_cues(new, nx.index)
        ext = r.FoldFeatureExtractor({'modalfreq'}).fit(pre, cues)
        s_joint = score(ext.transform('modalfreq', aug, cues.loc[aug.index]),
                        ext.transform('modalfreq', query, qc))
    if w < 1.0:
        s_ref = score(aug, query)

    if w >= 1.0:
        s = s_joint
    elif w <= 0.0:
        s = s_ref
    else:
        s = w * s_joint + (1.0 - w) * s_ref

    t = float(decision['新配方阈值'])
    output = pd.DataFrame({
        '记录ID': new['记录ID'],
        '模型': decision['模型'],
        '成功分数': s,
        '阈值': t,
        '预测结果': np.where(s >= t, '镀上', '未镀上'),
    })
    dest = args.results / ('新配方预测_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '.csv')
    output.to_csv(dest, index=False, encoding='utf-8-sig')
    print(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--predict', type=Path, help='含镀前输入列的新配方CSV')
    parser.add_argument('--results', type=Path, help='评估的新输出目录，或预测时已有的结果目录')
    parser.add_argument('--fail-recall-min', type=float, default=0.80, help='双召回约束的未镀上召回下限')
    parser.add_argument('--pass-recall-min', type=float, default=0.88, help='双召回约束的镀上召回下限')
    parser.add_argument('--tabicl-estimators', type=int, default=16, help='预测阶段 TabICLv2 集成数')
    args = parser.parse_args()

    prepare_filtered_csv()
    training, x, y, g = load_training()
    if args.predict:
        if args.results is None:
            parser.error('预测时需指定 --results 已完成评估的结果目录')
        predict(args, training, x, y)
        return

    folder = args.results or HERE / ('results_100_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    if folder.exists():
        from uuid import uuid4
        suffix = datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid4().hex[:8]
        folder = folder.with_name(folder.name + '_' + suffix)
    print('本次训练结果目录：', folder.resolve(), flush=True)

    cmd = [
        sys.executable, str(HERE / 'run_targeted_ablation.py'),
        '--models', REF + ',' + JOINT,
        '--data', str(DATA),
        '--out', str(folder),
        '--device', args.device,
    ]
    if args.checkpoint:
        cmd.extend(['--checkpoint', str(args.checkpoint)])
    subprocess.run(cmd, check=True)
    summarize(folder, training, y, g, fail_min=args.fail_recall_min, pass_min=args.pass_recall_min)


if __name__ == '__main__':
    main()
