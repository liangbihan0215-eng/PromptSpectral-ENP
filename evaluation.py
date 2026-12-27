import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix, precision_score, brier_score_loss, log_loss)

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

PRIMARY = '成功召回85%_失败优先'
FIXED = '默认0.5'
VARIANTS = ('基础', '加PromptSpectral')


def pick_threshold(y, scores):
    # 与原实验相同的网格和并列排序。只使用外层训练集的内层 OOF。
    candidates = []
    for raw in np.r_[np.arange(0, 1.001, .05), 1.000001]:
        pred = scores >= raw
        success = np.count_nonzero(pred & (y == 1))
        detected = np.count_nonzero(~pred & (y == 0))
        if success / np.count_nonzero(y == 1) < .85:
            continue
        misses = len(y) - success - detected
        macro_f1 = success / (2 * success + misses) + detected / (2 * detected + misses)
        threshold = float(round(raw, 6))
        rank = (detected, success + detected, macro_f1, -abs(threshold - .5))
        candidates.append((rank, threshold))
    return max(candidates, key=lambda item: item[0])[1]


def collect_predictions(data, labels, groups, model, fold_scores, fixed_only):
    records = []
    for outer in range(groups.max() + 1):
        testing = np.flatnonzero(groups == outer)
        train = np.flatnonzero(groups != outer)
        outer_scores = fold_scores[outer, outer]
        strategies = [(FIXED, [.5, .5])]
        if not fixed_only:
            inner = np.full((2, len(labels)), np.nan)
            for held in np.unique(groups[train]):
                inner[:, groups == held] = fold_scores[outer, held]
            if not np.isfinite(inner[:, train]).all():
                raise ValueError('内层预测不完整')
            strategies.append((PRIMARY, [pick_threshold(labels[train], s[train]) for s in inner]))
        for strategy, thresholds in strategies:
            for variant, scores, threshold in zip(VARIANTS, outer_scores, thresholds):
                for i, score in zip(testing, scores, strict=True):
                    records.append({'模型': model, '特征': variant, '阈值方案': strategy,
                                    '外层折': outer + 1, '记录ID': data.iloc[i]['记录ID'],
                                    '分组ID': data.iloc[i]['分组ID'], '真实标签': labels[i],
                                    '成功分数': score, '阈值': threshold, '预测标签': int(score >= threshold)})
    return pd.DataFrame(records)


def save_csv(frame, path):
    from tempfile import NamedTemporaryFile
    with NamedTemporaryFile(mode='w', encoding='utf-8-sig', newline='', dir=path.parent, delete=False) as f:
        frame.to_csv(f, index=False)
    from pathlib import Path
    Path(f.name).replace(path)


def reports(oof, data, out):
    keys = ['模型', '阈值方案', '特征']
    grouped = oof.groupby(keys, sort=False)
    if not grouped.size().eq(len(data)).all() or oof.duplicated(keys + ['记录ID']).any():
        raise ValueError('每种配置必须恰有一份完整的不重复折外预测')
    summary = []
    for (model, strategy, variant), part in grouped:
        m = metrics(part['真实标签'].to_numpy(), part['预测标签'].to_numpy(), part['成功分数'].to_numpy())
        summary.append(dict(模型=model, 阈值方案=strategy, 特征=variant, 样本数=len(part), **m,
                            检出失败=m['TN'], 漏报=m['FP'], 误报=m['FN']))
    table = pd.DataFrame(summary)
    save_csv(table, out/'各模型指标.csv')
    indexed = table.set_index(keys)
    delta = []
    for model, strategy in table[['模型', '阈值方案']].drop_duplicates().itertuples(index=False, name=None):
        base, plus = [indexed.loc[(model, strategy, name)] for name in VARIANTS]
        row = {'模型': model, '阈值方案': strategy}
        for column in base.index.drop('样本数'):
            diff = plus[column] - base[column]
            if column in ['准确率', '平衡准确率','未镀上召回率','镀上召回率','未镀上精确率','镀上精确率']:
                row[column + '变化_百分点'] = 100 * diff
            else:
                row[column + '变化'] = diff
        delta.append(row)
    save_csv(pd.DataFrame(delta), out/'PromptSpectral配对增益.csv')
    save_csv(oof, out/'逐条OOF预测.csv')
    save_csv(oof[keys+['外层折','分组ID','阈值']].drop_duplicates(), out/'各折阈值.csv')
    main = oof[oof['阈值方案'] == (PRIMARY if PRIMARY in set(oof['阈值方案']) else FIXED)]
    wide = main.pivot(index='记录ID', columns=['模型','特征'], values=['预测标签','成功分数'])
    wide.columns = ['_'.join([model, variant, metric]) for metric, model, variant in wide.columns]
    save_csv(data.merge(wide, left_on='记录ID', right_index=True, validate='one_to_one'),
             out/'114条样本与模型预测.csv')
