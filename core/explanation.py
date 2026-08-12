"""模型解释：特征重要性、SHAP、偏依赖。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from core.config import TASK_CLASSIFICATION
from core.data import Dataset


def _is_tree_model(model) -> bool:
    return hasattr(model, "feature_importances_")


def _is_dl_model(model) -> bool:
    """是否为 PyTorch 深度学习模型（TorchEstimator）。"""
    return hasattr(model, "net") and hasattr(model, "is_fitted")


def _inner_model(model):
    """取 Pipeline 末层模型（AutoML 的模型是带特征工程的 Pipeline）。"""
    if hasattr(model, "named_steps") and hasattr(model, "steps"):
        return model.steps[-1][1]
    return model


def _fe_prefix(model):
    """返回 Pipeline 的特征工程前缀（无则 None）。"""
    if hasattr(model, "named_steps") and hasattr(model, "steps") and len(model.steps) > 1:
        from sklearn.pipeline import Pipeline
        return Pipeline(model.steps[:-1])
    return None


def _native_importance(model, X, names):
    """返回 (重要性, 对应特征名)；模型为 Pipeline 时对特征工程前缀做变换。"""
    inner = _inner_model(model)
    if not hasattr(inner, "feature_importances_"):
        return None, None
    fi = np.asarray(inner.feature_importances_)
    prefix = _fe_prefix(model)
    if prefix is None:
        return (fi, None) if fi.size == X.shape[1] else (None, None)
    try:
        Xt = prefix.transform(X)
        names_out = [str(n) for n in prefix.get_feature_names_out(names)]
        if len(names_out) != Xt.shape[1]:
            names_out = [f"f{i}" for i in range(Xt.shape[1])]
    except Exception:
        Xt = prefix.transform(X)
        names_out = [f"f{i}" for i in range(Xt.shape[1])]
    if fi.size == Xt.shape[1]:
        return fi, names_out
    return None, None


def feature_importance(model, dataset: Dataset, top_n: int = 20):
    """获取特征重要性（原生 / 置换）。"""
    X = dataset.X_train
    # 时间序列：非深度学习按最后时间步展平；深度学习保留序列结构
    if dataset.is_time_series and not _is_dl_model(model):
        X = X[:, -1, :]
    names = dataset.processed_feature_names or [f"f{i}" for i in range(X.shape[1])]

    try:
        fi, fi_names = _native_importance(model, X, names)
        if fi is not None:
            return fi, fi_names if fi_names else names
    except Exception:
        pass

    # 置换重要性（通用）
    try:
        from sklearn.inspection import permutation_importance
        y = dataset.y_train.ravel() if dataset.y_train.ndim > 1 else dataset.y_train
        if len(X) > 3000:
            idx = np.random.default_rng(42).choice(len(X), 2000, replace=False)
            Xs, ys = X[idx], y[idx]
        else:
            Xs, ys = X, y
        r = permutation_importance(model, Xs, ys, n_repeats=3,
                                   random_state=42, scoring="r2" if dataset.task_type != TASK_CLASSIFICATION else "accuracy")
        return r.importances_mean, names
    except Exception:
        return None, names


def shap_values(model, dataset: Dataset, sample: int = 200):
    """计算 SHAP 值（可选依赖 shap 库）。"""
    try:
        import shap
    except Exception:
        return None, None

    X = dataset.X_train
    # 时间序列：非深度学习按最后时间步展平；深度学习保留序列结构
    if dataset.is_time_series and not _is_dl_model(model):
        X = X[:, -1, :]
    names = dataset.processed_feature_names or [f"f{i}" for i in range(X.shape[1])]

    if len(X) > sample:
        idx = np.random.default_rng(42).choice(len(X), sample, replace=False)
        Xs = X[idx]
    else:
        Xs = X

    # 树模型：原生 TreeExplainer（含 AutoML Pipeline 的末层树模型）
    if not dataset.is_time_series:
        inner = _inner_model(model)
        if hasattr(inner, "feature_importances_"):
            try:
                prefix = _fe_prefix(model)
                Xe = prefix.transform(Xs) if prefix is not None else Xs
                explainer = shap.TreeExplainer(inner)
                shaps = explainer.shap_values(Xe, check_additivity=False)
                if isinstance(shaps, list):
                    shaps = np.array(shaps)
                    if shaps.ndim == 3:  # 多类别：取第一类
                        shaps = shaps[:, :, 0]
                elif shaps.ndim == 3:
                    shaps = shaps[:, :, 0]
                if prefix is not None:
                    try:
                        names = [str(n) for n in prefix.get_feature_names_out(names)]
                    except Exception:
                        pass
                return shaps, names
            except Exception:
                pass

    # 通用：KernelExplainer（对样本数做约束避免过慢）
    try:
        model_fn = model.predict_proba if hasattr(model, "predict_proba") else model.predict
        background = Xs[:min(50, len(Xs))]
        explainer = shap.KernelExplainer(model_fn, background)
        shaps = explainer.shap_values(Xs[:min(50, len(Xs))])
        if isinstance(shaps, list):
            shaps = np.array(shaps)
        if np.ndim(shaps) == 3:
            shaps = shaps[:, :, 0]
        return shaps, names
    except Exception:
        return None, None


def shap_summary_fig(shaps, names: list, max_display: int = 15) -> go.Figure:
    """基于 SHAP 值绘制精简版 summary 图（violin/scatter 的条形近似）。"""
    if shaps is None:
        return None
    shaps = np.asarray(shaps)
    if shaps.ndim != 2:
        shaps = shaps.reshape(shaps.shape[0], -1)
    mean_abs = np.abs(shaps).mean(axis=0)
    order = np.argsort(mean_abs)[::-1][:max_display][::-1]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=mean_abs[order],
        y=[names[i] for i in order],
        orientation="h",
        marker_color="#1a6dff",
        text=[f"{v:.4f}" for v in mean_abs[order]],
        textposition="outside",
        name="平均 |SHAP|",
    ))
    fig.update_layout(title="SHAP 特征影响力（平均绝对 SHAP 值）",
                      xaxis_title="影响强度", yaxis_title="")
    fig.update_layout(template="plotly_white",
                      font=dict(family="Segoe UI, Microsoft YaHei", color="#1e293b"),
                      margin=dict(l=20, r=20, t=50, b=20))
    return fig


def prediction_explanation_fig(shaps, names, sample_index: int = 0) -> go.Figure:
    """单个样本的 SHAP 瀑布图（简化条形）。"""
    if shaps is None:
        return None
    shaps = np.asarray(shaps)
    if shaps.ndim != 2:
        return None
    vals = shaps[sample_index]
    order = np.argsort(np.abs(vals))[::-1][:15][::-1]
    fig = go.Figure(go.Bar(
        x=vals[order],
        y=[names[i] for i in order],
        orientation="h",
        marker_color=["#059669" if v >= 0 else "#dc2626" for v in vals[order]],
    ))
    fig.update_layout(title=f"样本 #{sample_index + 1} 的 SHAP 解释",
                      xaxis_title="SHAP 值（>0 推向预测类别/增大）",
                      yaxis_title="",
                      template="plotly_white",
                      font=dict(family="Segoe UI, Microsoft YaHei", color="#1e293b"),
                      margin=dict(l=20, r=20, t=50, b=20))
    return fig
