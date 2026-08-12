"""模型评估：指标计算与 Plotly 可视化。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from core.config import TASK_CLASSIFICATION, TASK_REGRESSION
from core.data import Dataset


@dataclass
class EvalResult:
    task_type: str
    metrics: dict = field(default_factory=dict)
    y_true: np.ndarray = None
    y_pred: np.ndarray = None
    y_proba: Optional[np.ndarray] = None
    report_df: Optional[pd.DataFrame] = None
    class_names: list = field(default_factory=list)
    loss_history: list = field(default_factory=list)
    model_name: str = ""


def decode_y(y_encoded: np.ndarray, label_encoder) -> np.ndarray:
    """将编码后的标签还原为原始标签。"""
    if label_encoder is None:
        return y_encoded
    y = np.asarray(y_encoded).ravel().astype(int)
    return label_encoder.inverse_transform(y)


def _is_dl_model(model) -> bool:
    """是否为 PyTorch 深度学习模型（TorchEstimator）。"""
    return hasattr(model, "net") and hasattr(model, "is_fitted")


def evaluate_model(model, dataset: Dataset, progress_cb=None) -> EvalResult:
    """对模型在测试集上进行评估。"""
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                                 classification_report, confusion_matrix,
                                 f1_score, mean_absolute_error,
                                 mean_squared_error, precision_score,
                                 r2_score, recall_score, roc_auc_score)

    X_test = dataset.X_test
    y_true_enc = np.asarray(dataset.y_test)
    # 时间序列：非深度学习模型训练时按最后时间步展平；深度学习保留 (n, 序列长, 特征)
    if dataset.is_time_series and not _is_dl_model(model):
        X_test = X_test[:, -1, :]

    # 预测
    y_pred_raw = np.asarray(model.predict(X_test))

    if dataset.task_type == TASK_CLASSIFICATION:
        # 概率
        y_proba = None
        if hasattr(model, "predict_proba"):
            try:
                y_proba = np.asarray(model.predict_proba(X_test))
                if y_proba.ndim == 2 and y_proba.shape[1] == 2:
                    y_proba = y_proba[:, 1]
            except Exception:
                y_proba = None

        # 标签对齐：分类标签从 0 开始
        y_true_int = y_true_enc.ravel().astype(int)
        y_pred_int = y_pred_raw.astype(int)

        n_classes = dataset.n_classes
        class_names = dataset.class_names or [str(i) for i in range(n_classes)]
        # 归一化标签（若预测出现负值或超范围则兜底）
        y_pred_clipped = np.clip(y_pred_int, 0, n_classes - 1)

        metrics = {
            "accuracy": accuracy_score(y_true_int, y_pred_clipped),
            "balanced_accuracy": balanced_accuracy_score(y_true_int, y_pred_clipped),
            "f1_macro": f1_score(y_true_int, y_pred_clipped, average="macro", zero_division=0),
            "f1_weighted": f1_score(y_true_int, y_pred_clipped, average="weighted", zero_division=0),
            "precision_macro": precision_score(y_true_int, y_pred_clipped, average="macro", zero_division=0),
            "recall_macro": recall_score(y_true_int, y_pred_clipped, average="macro", zero_division=0),
        }
        if y_proba is not None and n_classes <= 2:
            try:
                metrics["roc_auc"] = roc_auc_score(y_true_int, np.asarray(y_proba).ravel())
            except Exception:
                metrics["roc_auc"] = None

        report = classification_report(
            y_true_int, y_pred_clipped, output_dict=True, zero_division=0,
            labels=list(range(n_classes)),
            target_names=class_names)
        report_df = pd.DataFrame(report).T.reset_index().rename(columns={"index": "class"})

        cm = confusion_matrix(y_true_int, y_pred_clipped,
                              labels=list(range(n_classes)))
        metrics["cm"] = cm

        return EvalResult(
            task_type=dataset.task_type,
            metrics=metrics,
            y_true=y_true_int,
            y_pred=y_pred_clipped,
            y_proba=y_proba,
            report_df=report_df,
            class_names=class_names,
            loss_history=getattr(model, "loss_history", []),
        )
    else:
        # 回归（支持多目标列）
        y_2d = (y_true_enc if y_true_enc.ndim > 1 and y_true_enc.shape[1] > 1
                else y_true_enc.reshape(-1, 1))
        p_2d = (y_pred_raw if y_pred_raw.ndim > 1 and y_pred_raw.shape[1] > 1
                else y_pred_raw.reshape(-1, 1))

        # 反归一化到原始尺度
        if dataset.y_scaler is not None:
            try:
                y_true_d = dataset.y_scaler.inverse_transform(y_2d)
                y_pred_d = dataset.y_scaler.inverse_transform(p_2d)
            except Exception:
                y_true_d, y_pred_d = y_2d, p_2d
        else:
            y_true_d, y_pred_d = y_2d, p_2d

        def _col_metrics(yt, yp):
            _mse = float(mean_squared_error(yt, yp))
            return {"mse": _mse, "rmse": float(np.sqrt(_mse)),
                    "mae": float(mean_absolute_error(yt, yp)),
                    "r2": float(r2_score(yt, yp))}

        if y_true_d.shape[1] > 1:
            # 多目标：逐列计算后平均
            cols = [_col_metrics(y_true_d[:, k], y_pred_d[:, k])
                    for k in range(y_true_d.shape[1])]
            metrics = {k: float(np.mean([c[k] for c in cols])) for k in cols[0]}
        else:
            y_true_f = y_true_d.ravel()
            y_pred_f = y_pred_d.ravel()
            m = _col_metrics(y_true_f, y_pred_f)
            n, p = len(y_true_f), dataset.input_size
            adj_r2 = 1 - (1 - m["r2"]) * (n - 1) / max(n - p - 1, 1)
            mape = None
            if not np.any(y_true_f == 0):
                mape = float(np.mean(np.abs((y_true_f - y_pred_f) / y_true_f)) * 100)
            metrics = {"mse": m["mse"], "rmse": m["rmse"], "mae": m["mae"],
                       "r2": m["r2"], "adjusted_r2": float(adj_r2), "mape": mape}

        return EvalResult(
            task_type=dataset.task_type,
            metrics=metrics,
            y_true=y_true_d.ravel(),
            y_pred=y_pred_d.ravel(),
            class_names=dataset.target_columns,
            loss_history=getattr(model, "loss_history", []),
        )


# ---------------- 可视化 ----------------

# MateClaw 深蓝科技色系
CONFUSION_COLORS = "#1a2332"
INDI = "#1a6dff"
ACCENT = "#059669"


def _theme_fig(fig):
    fig.update_layout(
        template="plotly_white",
        font=dict(family="Segoe UI, Microsoft YaHei, sans-serif", color="#1e293b"),
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def confusion_matrix_fig(cm: np.ndarray, class_names: list) -> go.Figure:
    fig = ff.create_annotated_heatmap(
        cm.tolist(), x=class_names, y=class_names, colorscale="Blues",
        showscale=True, annotation_text=[[str(v) for v in row] for row in cm])
    fig.update_xaxes(title_text="预测标签", side="bottom")
    fig.update_yaxes(title_text="真实标签")
    return _theme_fig(fig)


def roc_curve_fig(y_true, y_proba) -> go.Figure:
    from sklearn.metrics import roc_curve, auc
    if y_proba is None:
        return None
    y_true = np.asarray(y_true).ravel()
    proba = np.asarray(y_proba)
    classes = np.unique(y_true)
    fig = go.Figure()
    if len(classes) == 2:
        scores = proba.ravel()
        fpr, tpr, _ = roc_curve(y_true, scores)
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines",
                                 name=f"ROC (AUC={auc(fpr, tpr):.4f})",
                                 line=dict(color=INDI, width=3)))
    elif proba.ndim == 2 and proba.shape[1] == len(classes):
        # 多分类：逐类别 One-vs-Rest + 宏平均
        grid = np.linspace(0, 1, 200)
        tprs = []
        for i, c in enumerate(classes):
            fpr, tpr, _ = roc_curve((y_true == c).astype(int), proba[:, i])
            fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines",
                                     name=f"类别 {c} (AUC={auc(fpr, tpr):.3f})",
                                     line=dict(width=1.5)))
            tprs.append(np.interp(grid, fpr, tpr))
        mean_tpr = np.mean(tprs, axis=0)
        mean_tpr[0], mean_tpr[-1] = 0.0, 1.0
        fig.add_trace(go.Scatter(x=grid, y=mean_tpr, mode="lines",
                                 name=f"宏平均 (AUC={auc(grid, mean_tpr):.3f})",
                                 line=dict(color=INDI, width=3)))
    else:
        return None
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                             line=dict(color="#cbd5e1", dash="dash"), name="随机基线"))
    fig.update_xaxes(title_text="假正率 FPR")
    fig.update_yaxes(title_text="真正率 TPR")
    fig.update_layout(title="ROC 曲线")
    return _theme_fig(fig)


def pr_curve_fig(y_true, y_proba, class_names=None) -> go.Figure:
    from sklearn.metrics import average_precision_score, precision_recall_curve
    if y_proba is None:
        return None
    y_true = np.asarray(y_true).ravel()
    proba = np.asarray(y_proba)
    classes = np.unique(y_true)
    fig = go.Figure()
    if len(classes) == 2:
        scores = proba.ravel()
        p, r, _ = precision_recall_curve(y_true, scores)
        ap = average_precision_score(y_true, scores)
        fig.add_trace(go.Scatter(x=r, y=p, mode="lines",
                                 name=f"PR (AP={ap:.4f})",
                                 line=dict(color=ACCENT, width=3)))
    elif proba.ndim == 2 and proba.shape[1] == len(classes):
        # 多分类：逐类别 One-vs-Rest + 宏平均 AP
        aps = []
        for i, c in enumerate(classes):
            y_bin = (y_true == c).astype(int)
            p, r, _ = precision_recall_curve(y_bin, proba[:, i])
            ap = average_precision_score(y_bin, proba[:, i])
            aps.append(ap)
            fig.add_trace(go.Scatter(x=r, y=p, mode="lines",
                                     name=f"类别 {c} (AP={ap:.3f})",
                                     line=dict(width=1.5)))
        m = float(np.mean(aps))
        fig.add_trace(go.Scatter(x=[0, 1], y=[m, m], mode="lines",
                                 name=f"宏平均 AP={m:.3f}",
                                 line=dict(color=ACCENT, width=3, dash="dash")))
    else:
        return None
    fig.update_xaxes(title_text="召回率 Recall")
    fig.update_yaxes(title_text="精确率 Precision")
    fig.update_layout(title="精确率-召回率曲线")
    return _theme_fig(fig)


def classification_report_fig(report_df: pd.DataFrame) -> go.Figure:
    df = report_df.copy()
    if "class" in df.columns:
        df = df.set_index("class")
    df = df.drop(columns=[c for c in ["support", "accuracy"] if c in df.columns],
                 errors="ignore")
    df = df.apply(pd.to_numeric, errors="coerce")
    fig = go.Figure(data=go.Heatmap(
        z=df.values, x=list(df.columns), y=[str(i) for i in df.index],
        colorscale="Teal", text=np.round(df.values, 3), texttemplate="%{text}",
        zmin=0, zmax=1))
    fig.update_layout(title="分类报告（每类别指标热力图）")
    return _theme_fig(fig)


def residual_fig(y_true, y_pred) -> go.Figure:
    resid = y_pred - y_true
    fig = make_subplots(rows=1, cols=2, subplot_titles=("预测 vs 真实", "残差分布"),
                        column_widths=[0.6, 0.4])
    fig.add_trace(go.Scatter(x=y_true, y=y_pred, mode="markers", name="预测值",
                             marker=dict(color=INDI, opacity=0.6, size=6)),
                  row=1, col=1)
    lo, hi = float(np.min(y_true)), float(np.max(y_true))
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines",
                             line=dict(color="#ef4444", dash="dash"), name="理想线"),
                  row=1, col=1)
    fig.add_trace(go.Histogram(x=resid, nbinsx=40,
                               marker_color=ACCENT, opacity=0.85),
                  row=1, col=2)
    fig.update_xaxes(title_text="真实值", row=1, col=1)
    fig.update_yaxes(title_text="预测值", row=1, col=1)
    fig.update_xaxes(title_text="残差", row=1, col=2)
    fig.update_layout(title="回归诊断图")
    return _theme_fig(fig)


def loss_history_fig(loss_history: list) -> go.Figure:
    fig = go.Figure(go.Scatter(y=loss_history, mode="lines+markers",
                               line=dict(color=INDI, width=3),
                               marker=dict(size=4), name="训练损失"))
    fig.update_layout(title="训练损失曲线", xaxis_title="轮次 / 批次", yaxis_title="损失")
    return _theme_fig(fig)


def feature_importance_fig(importance: np.ndarray, feature_names: list, top_n: int = 20) -> go.Figure:
    names = feature_names[:len(importance)]
    df = pd.DataFrame({"feature": names, "importance": np.abs(importance)})
    df = df.sort_values("importance", ascending=True).tail(top_n)
    fig = go.Figure(go.Bar(x=df["importance"], y=df["feature"], orientation="h",
                           marker_color=INDI, text=df["importance"].round(4),
                           textposition="outside"))
    fig.update_layout(title=f"特征重要性 Top {min(top_n, len(df))}",
                      xaxis_title="重要性", yaxis_title="")
    return _theme_fig(fig)
