"""Source-balanced bagging and diagnostic reports for grouped validation."""
import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut

from augmentation import seed_for
from fold_preprocessing import FoldPreprocessor


def source_balanced_sample(y, groups, cap, seed):
    """Sample only training rows, with a cap per source and both classes when possible."""
    y = np.asarray(y, dtype=int)
    groups = np.asarray(groups, dtype=str)
    if len(y) != len(groups) or len(y) == 0:
        raise ValueError('训练标签与来源数量不一致或为空')
    if cap < 2:
        raise ValueError('每来源抽样上限至少为2')
    rng = np.random.default_rng(seed)
    selected = []
    for group in sorted(set(groups)):
        indices = np.flatnonzero(groups == group)
        if len(indices) <= cap:
            selected.extend(indices.tolist())
            continue
        negative = indices[y[indices] == 0]
        positive = indices[y[indices] == 1]
        if len(negative) and len(positive):
            n_negative = int(round(cap * len(negative) / len(indices)))
            n_negative = max(1, min(cap - 1, n_negative))
            n_negative = max(cap - len(positive), min(n_negative, len(negative)))
            n_positive = cap - n_negative
            selected.extend(rng.choice(negative, n_negative, replace=False).tolist())
            selected.extend(rng.choice(positive, n_positive, replace=False).tolist())
        else:
            selected.extend(rng.choice(indices, cap, replace=False).tolist())
    selected = np.sort(np.asarray(selected, dtype=int))
    if set(np.unique(y[selected])) != {0, 1}:
        raise ValueError('来源均衡抽样后的训练数据缺少类别，停止该折')
    return selected


def source_balanced_scores(X, y, groups, record_ids, Xtest, args, score_fn, outer):
    """Average TabICL scores from independently sampled, real training rows."""
    y = np.asarray(y)
    groups = np.asarray(groups, dtype=str)
    record_ids = np.asarray(record_ids).astype(str)
    cap = getattr(args, 'source_cap', 6)
    repeats = getattr(args, 'source_repeats', 2)
    if repeats < 1:
        raise ValueError('来源均衡抽样次数必须大于0')
    outputs = []
    logs = []
    for repeat in range(repeats):
        random_seed = seed_for(args.seed, f'source_balance_{repeat}', record_ids.tolist())
        chosen = source_balanced_sample(y, groups, cap, random_seed)
        outputs.append(score_fn('tabicl', X.iloc[chosen], y[chosen], Xtest, args))
        for group in sorted(set(groups)):
            in_group = np.flatnonzero(groups == group)
            selected_group = chosen[groups[chosen] == group]
            logs.append({
                '首次产生于外层折': int(outer),
                '集成轮次': repeat + 1,
                '抽样种子': random_seed,
                '训练来源': group,
                '原始训练样本数': len(in_group),
                '抽中样本数': len(selected_group),
                '抽中未镀上数': int((y[selected_group] == 0).sum()),
                '抽中镀上数': int((y[selected_group] == 1).sum()),
                '抽中记录ID': ','.join(record_ids[selected_group]),
            })
    return np.mean(np.vstack(outputs), axis=0), logs


def source_feature_audit(d, X, y, groups, mode):
    """Describe feature support and indistinguishable held-out rows for every outer fold.

    Uses held-out labels for diagnosis only. Reports never enter training or selection.
    """
    y = np.asarray(y, dtype=int)
    groups = np.asarray(groups, dtype=str)
    supports, collisions = [], []
    split = LeaveOneGroupOut()
    for fold, (train, test) in enumerate(split.split(X, y, groups), 1):
        held = str(groups[test][0])
        pre = FoldPreprocessor(mode).fit(X.iloc[train])
        transformed = pre.transform(X.iloc[test])
        for column in X.columns:
            train_values = pd.to_numeric(X.iloc[train][column], errors='coerce')
            test_values = pd.to_numeric(X.iloc[test][column], errors='coerce')
            train_known = train_values.notna().to_numpy()
            present_groups = groups[train][train_known]
            known_test = test_values.dropna()
            unique_train = train_values.dropna().nunique()
            supports.append({
                '外层折': fold,
                '外层留出来源': held,
                '特征': column,
                '训练有效记录数': int(train_known.sum()),
                '训练有效来源数': int(len(set(present_groups))),
                '训练未镀上有效数': int(((y[train] == 0) & train_known).sum()),
                '训练镀上有效数': int(((y[train] == 1) & train_known).sum()),
                '训练有效取值数': int(unique_train),
                '测试有效记录数': int(known_test.size),
                '训练全缺失': int(train_known.sum() == 0),
                '训练仅一种有效取值': int(unique_train == 1),
                '训练全缺失但测试有值': int(train_known.sum() == 0 and known_test.size > 0),
            })
        buckets = {}
        for local, row in enumerate(transformed):
            # Floating-point equality treats positive and negative zero as equal.
            buckets.setdefault(tuple(row.tolist()), []).append(test[local])
        for indices in buckets.values():
            if len(indices) < 2:
                continue
            labels = y[indices]
            counts = np.bincount(labels, minlength=2)
            if not counts[0] or not counts[1]:
                continue
            collisions.append({
                '外层折': fold,
                '外层留出来源': held,
                '预处理方案': mode,
                '相同输入总数': len(indices),
                '未镀上数': int(counts[0]),
                '镀上数': int(counts[1]),
                '同一确定性预测至少误判数': int(min(counts)),
                '记录ID': ','.join(d.iloc[indices]['记录ID'].astype(str)),
                '说明': '诊断仅使用留出来源标签统计，不参与训练和阈值选择',
            })
    return pd.DataFrame(supports), pd.DataFrame(collisions, columns=[
        '外层折', '外层留出来源', '预处理方案', '相同输入总数',
        '未镀上数', '镀上数', '同一确定性预测至少误判数', '记录ID', '说明'])
