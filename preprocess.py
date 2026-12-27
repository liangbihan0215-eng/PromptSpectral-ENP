import numpy as np
from sklearn.impute import SimpleImputer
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
