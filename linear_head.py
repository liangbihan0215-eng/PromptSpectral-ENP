"""按来源交叉拟合 L2 LogisticRegression 堆叠分类头。"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


HEAD_C = 1.0
HEAD_GROUP_FOLDS = 3


def grouped_splits(indices, y, groups, seed):
    """Return global row positions while keeping each source in a single partition."""
    if np.unique(groups[indices]).size < HEAD_GROUP_FOLDS:
        raise ValueError('线性头的内层训练至少需要三个来源')
    splitter = StratifiedGroupKFold(n_splits=HEAD_GROUP_FOLDS, shuffle=True, random_state=seed)
    subsets = []
    for train, test in splitter.split(indices, y[indices], groups[indices]):
        if np.unique(y[indices[train]]).size != 2 or not len(test):
            raise ValueError('线性头的分组训练折缺少类别或留出样本')
        subsets.append((indices[train], indices[test]))
    return subsets


def plan_linear_head(outer_splits, y, groups, seed, components):
    """Plan independent base-score fits for each inner threshold validation fold."""
    plans, tasks = {}, []
    for fold, (outer_train, _) in enumerate(outer_splits, 1):
        validation_plan = []
        for split, (train, valid) in enumerate(grouped_splits(outer_train, y, groups, seed)):
            valid_key = (fold, split, 'validation')
            tasks.append((train, [(valid_key, valid)], components))
            fit_plan = []
            for part, (fit, held) in enumerate(grouped_splits(train, y, groups, seed)):
                fit_key = (fold, split, part)
                tasks.append((fit, [(fit_key, held)], components))
                fit_plan.append((fit_key, held))
            validation_plan.append((train, valid, valid_key, fit_plan))
        plans[fold] = validation_plan
    return plans, tasks


def fit_linear_head(scores, labels, seed):
    head = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=HEAD_C, solver='lbfgs', max_iter=1000, random_state=seed),
    )
    return head.fit(scores, labels)


class LinearHeadScores:
    def __init__(self, y, scores, runner, plans, seed):
        self.y = y
        self.scores = scores
        self.runner = runner
        self.plans = plans
        self.seed = seed

    def score_fold(self, method, components, train, test, inner_splits, fold):
        columns = tuple(components)
        width = len(columns)
        validation_scores = np.full(len(self.y), np.nan)
        for head_train, valid, valid_key, fit_plan in self.plans[fold]:
            meta = np.full((len(self.y), width), np.nan)
            for fit_key, held in fit_plan:
                meta[held] = np.column_stack([self.scores[method, c, fit_key] for c in columns])
            head = fit_linear_head(meta[head_train], self.y[head_train], self.seed)
            valid_scores = np.column_stack([self.scores[method, c, valid_key] for c in columns])
            validation_scores[valid] = head.predict_proba(valid_scores)[:, 1]

        # The final head sees only predictions for source groups outside each base learner's fit.
        meta = np.full((len(self.y), width), np.nan)
        for fit, held in inner_splits:
            meta[held] = np.column_stack([self.runner.score(method, c, fit, held, fold) for c in columns])
        head = fit_linear_head(meta[train], self.y[train], self.seed)
        test_scores = np.column_stack([self.runner.score(method, c, train, test, fold) for c in columns])

        # Express coefficients in the original units of the base scores for the audit.
        scaler, classifier = head.steps[0][1], head.steps[1][1]
        coefficients = classifier.coef_[0] / scaler.scale_
        audit = {'线性头C': HEAD_C, '截距': float(classifier.intercept_[0] - coefficients @ scaler.mean_)}
        audit.update({f'系数_{c}': float(coef) for c, coef in zip(columns, coefficients)})
        return validation_scores, head.predict_proba(test_scores)[:, 1], audit
