"""Train-only numeric preprocessing and independent held-out diagnostics."""
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler


class FoldPreprocessor:
    """The preprocessing is fitted afresh inside every model training fold.

    legacy: median imputation, standard scaling after imputation, clip +/-15.
    unclipped: the same operations with the clipping removed.
    observed: scale continuous values using observed training values only,
              median-impute, scale missingness indicators, and do not clip.
    """
    def __init__(self, mode='legacy'):
        if mode not in ('legacy', 'unclipped', 'observed'):
            raise ValueError('未知预处理方案: ' + str(mode))
        self.mode = mode

    def fit(self, X):
        a = np.asarray(X, dtype=float)
        if a.ndim != 2:
            raise ValueError('输入特征必须为二维矩阵')
        a = np.where(np.isfinite(a), a, np.nan)
        self.n_input_ = a.shape[1]
        self.keep_ = np.isfinite(a).any(axis=0)
        if not self.keep_.any():
            raise ValueError('当前训练折全部特征为空')
        raw = a[:, self.keep_]
        self.n_continuous_ = raw.shape[1]
        self.imputer_ = SimpleImputer(strategy='median', add_indicator=True)
        filled = self.imputer_.fit_transform(raw)
        self.legacy_scaler_ = StandardScaler().fit(filled)
        self.observed_center_ = np.nanmean(raw, axis=0)
        self.observed_scale_ = np.nanstd(raw, axis=0)
        # A constant or numerically indistinguishable training column has no
        # estimable scale; use 1 rather than magnifying floating-point noise.
        max_abs = np.nanmax(np.abs(raw), axis=0)
        tiny = np.finfo(float).eps * 10.0 * np.maximum(1.0, max_abs)
        self.observed_scale_ = np.where(self.observed_scale_ <= tiny, 1.0, self.observed_scale_)
        self.indicator_scaler_ = None
        if filled.shape[1] > self.n_continuous_:
            self.indicator_scaler_ = StandardScaler().fit(filled[:, self.n_continuous_:])
        return self

    def transform(self, X):
        a = np.asarray(X, dtype=float)
        if a.ndim != 2 or a.shape[1] != self.n_input_:
            raise ValueError('训练与测试特征维度不一致')
        a = np.where(np.isfinite(a), a, np.nan)
        filled = self.imputer_.transform(a[:, self.keep_])
        if self.mode in ('legacy', 'unclipped'):
            transformed = self.legacy_scaler_.transform(filled)
            if self.mode == 'legacy':
                transformed = np.clip(transformed, -15, 15)
        else:
            k = self.n_continuous_
            numerical = (filled[:, :k] - self.observed_center_) / self.observed_scale_
            if self.indicator_scaler_ is None:
                transformed = numerical
            else:
                indicators = self.indicator_scaler_.transform(filled[:, k:])
                transformed = np.concatenate((numerical, indicators), axis=1)
        if not np.isfinite(transformed).all():
            raise ValueError('预处理产生非有限值；请检查训练折的数值与单位')
        return transformed

    def fit_transform(self, X):
        return self.fit(X).transform(X)


def outer_fold_diagnostics(X, y, groups):
    """Record test values affected by training-all-missing or +/-15 clipping.

    This audit describes *real* data without augmentation. It is never fed
    into model fitting, feature selection, or threshold selection.
    """
    rows, summaries = [], []
    values = X.to_numpy(dtype=float)
    names = list(X.columns)
    for fold, (tr, te) in enumerate(LeaveOneGroupOut().split(X, y, groups), 1):
        fitted = FoldPreprocessor('legacy').fit(values[tr])
        held = str(groups[te][0])
        kept_indices = np.flatnonzero(fitted.keep_)
        positions = {int(orig): j for j, orig in enumerate(kept_indices)}
        removed = clipped = 0
        for col in range(values.shape[1]):
            test_known = te[np.isfinite(values[te, col])]
            if not len(test_known):
                continue
            train_known = tr[np.isfinite(values[tr, col])]
            n_sources = len(set(groups[train_known]))
            for idx in test_known:
                raw = float(values[idx, col])
                if not fitted.keep_[col]:
                    kind, z, clipped_z, obs_z = '训练折全缺失而删除', np.nan, np.nan, np.nan
                    removed += 1
                else:
                    j = positions[col]
                    z = (raw - fitted.legacy_scaler_.mean_[j]) / fitted.legacy_scaler_.scale_[j]
                    if abs(z) <= 15:
                        continue
                    kind = '旧方案数值被截断'
                    clipped_z = float(np.clip(z, -15, 15))
                    obs_z = float((raw - fitted.observed_center_[j]) / fitted.observed_scale_[j])
                    clipped += 1
                rows.append({'外层折': fold, '留出来源': held, '记录ID': str(X.index[idx]),
                             '特征': names[col], '现象': kind, '测试原值': raw,
                             '训练非缺失记录数': len(train_known), '训练已知来源数': n_sources,
                             '旧方案截断前': z, '旧方案实际值': clipped_z,
                             '按观察值缩放无截断': obs_z})
        summaries.append({'外层折': fold, '留出来源': held, '训练数': len(tr), '测试数': len(te),
                          '训练侧全缺失特征数': int((~fitted.keep_).sum()),
                          '测试已知但训练侧全缺失的单元格数': removed,
                          '旧方案测试值被截断的单元格数': clipped,
                          '说明': '仅供审计；未包含合成样本；不参与拟合和选阈值'})
    return summaries, rows
