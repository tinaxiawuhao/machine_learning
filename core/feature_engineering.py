"""可配置的自动特征工程管道（轻量实现）。

各步骤均为 sklearn Transformer，可组合进 Pipeline，随模型一起保存与部署。

步骤：
  1. OutlierClipper    —— 异常值裁剪（分位数法）
  2. InteractionAdder  —— 交互特征（特征两两乘积，限量）
  3. PolynomialAdder   —— 多项式特征（主要数值特征的平方）
  4. SmartSelector     —— 智能特征选择（方差 + 高相关剔除 + 互信息/回归筛选）
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import (SelectKBest, VarianceThreshold,
                                       f_regression,
                                       mutual_info_classif,
                                       mutual_info_regression)
from sklearn.pipeline import Pipeline

from core.config import TASK_CLASSIFICATION


# ==================== 单步 Transformer ====================

class OutlierClipper(BaseEstimator, TransformerMixin):
    """按分位数裁剪极端值，降低离群点对模型的影响。"""

    def __init__(self, k: float = 1.5):
        self.k = float(k)

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        bounds = np.zeros((X.shape[1], 2))
        for i in range(X.shape[1]):
            q1, q3 = np.nanpercentile(X[:, i], [25, 75])
            lo, hi = q1 - self.k * (q3 - q1), q3 + self.k * (q3 - q1)
            bounds[i] = [lo, hi]
        self.bounds_ = bounds
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.clip(X, self.bounds_[:, 0], self.bounds_[:, 1])

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


class InteractionAdder(BaseEstimator, TransformerMixin):
    """两两交互特征（乘积），按方差优先选择特征组合并限量防止维度爆炸。"""

    def __init__(self, max_features: int = 30, max_pairs: int = 40):
        self.max_features = max_features
        self.max_pairs = max_pairs

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        n = X.shape[1]
        if n < 2:
            self.pairs_ = []
            self.n_features_in_ = n
            return self
        var = np.nanvar(X, axis=0)
        top = min(self.max_features, n)
        idx = np.argsort(var)[::-1][:top]
        pairs = []
        for a, b in itertools.combinations(idx.tolist(), 2):
            pairs.append((a, b))
            if len(pairs) >= self.max_pairs:
                break
        self.pairs_ = pairs
        self.n_features_in_ = n
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        cols = [X]
        for a, b in self.pairs_:
            cols.append(X[:, a] * X[:, b])
        return np.column_stack(cols)

    def get_feature_names_out(self, input_features=None):
        names = list(input_features)
        for a, b in self.pairs_:
            names.append(f"{names[a]}×{names[b]}")
        return np.asarray(names, dtype=object)


class PolynomialAdder(BaseEstimator, TransformerMixin):
    """主要特征的平方项（多项式特征），限量控制维度。"""

    def __init__(self, max_features: int = 20):
        self.max_features = max_features

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        n = X.shape[1]
        var = np.nanvar(X, axis=0)
        k = min(self.max_features, n)
        self.square_idx_ = np.argsort(var)[::-1][:k].tolist()
        self.n_features_in_ = n
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        cols = [X]
        for i in self.square_idx_:
            cols.append(X[:, i] ** 2)
        return np.column_stack(cols)

    def get_feature_names_out(self, input_features=None):
        names = list(input_features)
        for i in self.square_idx_:
            names.append(f"{names[i]}^2")
        return np.asarray(names, dtype=object)


class SmartSelector(BaseEstimator, TransformerMixin):
    """智能特征选择：方差阈值 -> 高相关剔除 -> 监督筛选(top_k)。"""

    def __init__(self, variance_threshold: float = 0.0,
                 corr_threshold: float = 0.95,
                 top_k: int = 100, task_type: str = TASK_CLASSIFICATION,
                 k_features: Optional[int] = None):
        self.variance_threshold = variance_threshold
        self.corr_threshold = corr_threshold
        self.top_k = top_k
        self.task_type = task_type
        self.k_features = k_features

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        n = X.shape[1]
        mask = np.ones(n, dtype=bool)

        # 1. 方差阈值
        if self.variance_threshold > 0:
            vt = VarianceThreshold(self.variance_threshold)
            vt.fit(X)
            mask &= vt.get_support()

        # 2. 高相关剔除（保留方差较大的一方；常量特征不参与，避免 NaN）
        if self.corr_threshold and self.corr_threshold < 1.0 and mask.sum() > 1:
            cols = np.where(mask)[0]
            Xsub = X[:, cols]
            var = np.nanvar(Xsub, axis=0)
            keep = np.ones(len(cols), dtype=bool)
            nz = np.where(var > 1e-12)[0]  # 仅对非常量特征计算相关性
            if len(nz) > 1:
                with np.errstate(invalid="ignore", divide="ignore"):
                    corr = np.corrcoef(Xsub[:, nz], rowvar=False)
                corr = np.nan_to_num(corr, nan=0.0)
                for a in range(len(nz)):
                    i = nz[a]
                    if not keep[i]:
                        continue
                    for b in range(a + 1, len(nz)):
                        j = nz[b]
                        if keep[j] and abs(corr[a, b]) > self.corr_threshold:
                            if var[i] >= var[j]:
                                keep[j] = False
                            else:
                                keep[i] = False
                                break
            mask[cols] = keep

        # 3. 监督筛选（互信息 / F 检验）
        final_cols = np.where(mask)[0]
        if self.k_features is not None:
            k = min(self.k_features, len(final_cols))
        else:
            k = min(self.top_k, len(final_cols))
        if y is not None and k < len(final_cols):
            Xsub = X[:, final_cols]
            yarr = np.asarray(y).ravel()
            try:
                if self.task_type == TASK_CLASSIFICATION:
                    kb = SelectKBest(mutual_info_classif, k=k)
                else:
                    kb = SelectKBest(f_regression, k=k)
                kb.fit(Xsub, yarr.astype(float))
                sel = final_cols[kb.get_support()]
            except Exception:
                sel = final_cols[:k]
        else:
            sel = final_cols

        self.selected_ = np.sort(sel).astype(int)
        self.n_features_in_ = n
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return X[:, self.selected_]

    def get_feature_names_out(self, input_features=None):
        names = list(input_features)
        return np.asarray([names[i] for i in self.selected_], dtype=object)


# ==================== 配置与构建 ====================

@dataclass
class FeatureEngineeringConfig:
    enable: bool = True
    outlier_clip: bool = True
    interactions: bool = True
    max_interactions: int = 40
    polynomial: bool = True
    max_polynomial: int = 20
    selection: bool = True
    variance_threshold: float = 0.0
    correlation_threshold: float = 0.95
    top_k: int = 100
    task_type: str = TASK_CLASSIFICATION


def build_feature_pipeline(config: FeatureEngineeringConfig) -> Pipeline:
    """按配置构建特征工程 Pipeline（输入为已标准化矩阵）。"""
    steps = []
    if config.enable:
        if config.outlier_clip:
            steps.append(("clip", OutlierClipper(k=1.5)))
        if config.interactions:
            steps.append(("interact", InteractionAdder(max_features=30,
                                                       max_pairs=config.max_interactions)))
        if config.polynomial:
            steps.append(("poly", PolynomialAdder(max_features=config.max_polynomial)))
        if config.selection:
            steps.append(("select", SmartSelector(
                variance_threshold=config.variance_threshold,
                corr_threshold=config.correlation_threshold,
                top_k=config.top_k, task_type=config.task_type)))
    return Pipeline(steps=steps)


def feature_engineering_report(pipeline: Pipeline, X: np.ndarray) -> dict:
    """估算特征工程前后的特征数与各步骤说明（供 UI 展示）。"""
    n_in = int(np.asarray(X).shape[1])
    steps_used = [(s[0], type(s[1]).__name__) for s in pipeline.steps]
    n_out = n_in
    for _, tr in pipeline.steps:
        if hasattr(tr, "pairs_"):
            n_out += len(tr.pairs_)
        elif hasattr(tr, "square_idx_"):
            n_out += len(tr.square_idx_)
        elif hasattr(tr, "selected_"):
            n_out = len(tr.selected_)
    return {
        "n_in": n_in,
        "n_out": n_out,
        "steps": steps_used,
        "added": n_out - n_in,
    }
