"""与三模型融合相同的预测分数和超参数。"""
import numpy as np
from scipy.special import expit
from sklearn.svm import SVC

MODELS = ('SVC', 'CatBoost', 'TabICLv2', 'TabPFN3.5')
FUSION = '融合_SVC20_TabICL60_CatBoost20'
WEIGHTS = {'SVC': .2, 'TabICLv2': .6, 'CatBoost': .2}
TABICL_FILE = 'tabicl-classifier-v2-20260212.ckpt'
TABPFN_FILE = 'tabpfn-v3.5-20260909.safetensors'


def estimator(name, device, icl_path, pfn_path):
    if name == 'SVC':
        return SVC(C=1, kernel='rbf', class_weight='balanced', random_state=42)
    if name == 'CatBoost':
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=150, depth=3, learning_rate=.04,
                                  l2_leaf_reg=8, loss_function='Logloss',
                                  class_weights=[2., 1.], random_seed=42, thread_count=1,
                                  allow_writing_files=False, verbose=False, task_type='CPU')
    if name == 'TabICLv2':
        from tabicl import TabICLClassifier
        return TabICLClassifier(checkpoint_version=TABICL_FILE, model_path=icl_path,
                                device=device, n_estimators=4, random_state=42)
    if name == 'TabPFN3.5':
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion
        if not hasattr(ModelVersion, 'V3_5'):
            raise RuntimeError('请安装支持 ModelVersion.V3_5 的 tabpfn 版本')
        options = {'model_path': pfn_path} if pfn_path else {}
        return TabPFNClassifier.create_default_for_version(
            ModelVersion.V3_5, device=device, random_state=42, n_estimators=4,
            n_preprocessing_jobs=1, **options)
    raise ValueError(name)


def success_score(model, values):
    if isinstance(model, SVC):
        score = expit(model.decision_function(values))
    else:
        score = model.predict_proba(values)[:, list(model.classes_).index(1)]
    score = np.asarray(score, dtype=float)
    if score.shape != (len(values),) or not np.isfinite(score).all() or ((score < 0) | (score > 1)).any():
        raise ValueError('模型产生无效成功分数')
    return score
