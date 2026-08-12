"""预测：将原始输入转化为模型可用的特征并进行推理。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.config import TASK_CLASSIFICATION
from core.data import Dataset
from core.training import FittedModel


def preprocess_input(df: pd.DataFrame, ds: Dataset) -> np.ndarray:
    """按训练时的预处理流程转换原始输入。"""
    if df.empty:
        return np.empty((0, ds.input_size))

    X = df.copy()
    # 分类列 one-hot（与训练一致）
    cat_cols = [c for c in ds.categorical_columns if c in X.columns]
    if cat_cols:
        X = pd.get_dummies(X, columns=cat_cols, drop_first=True)
    # 对齐特征列
    X = X.reindex(columns=ds.processed_feature_names, fill_value=0)
    X = X.astype(float)
    # 标准化
    arr = ds.scaler.transform(X.values) if ds.scaler is not None else X.values

    if ds.is_time_series:
        # 时间序列模型需要 (batch, seq, features)；单点输入时复制序列长度
        seq = ds.sequence_length
        arr = np.repeat(arr[:, None, :], seq, axis=1)
    return arr


def predict_fitted(fm: FittedModel, ds: Dataset, input_df: pd.DataFrame,
                   verbose: bool = True) -> pd.DataFrame:
    """对输入 DataFrame 进行预测，返回附结果列的新 DataFrame。"""
    arr = preprocess_input(input_df, ds)
    result = input_df.copy()
    if arr.shape[0] == 0:
        return result

    # 时间序列上非深度学习模型在训练时按最后时间步展平，推理需一致
    if ds.is_time_series and fm.model_kind != "dl":
        arr = arr[:, -1, :]

    pred = np.asarray(fm.model.predict(arr))
    task = fm.task_type

    if task == TASK_CLASSIFICATION:
        n_classes = ds.n_classes
        class_names = ds.class_names or [str(i) for i in range(n_classes)]
        # 概率
        if hasattr(fm.model, "predict_proba"):
            try:
                proba = np.asarray(fm.model.predict_proba(arr))
                if proba.ndim == 2 and proba.shape[1] == n_classes:
                    for i, cn in enumerate(class_names):
                        result[f"概率_{cn}"] = proba[:, i]
                    conf = proba.max(axis=1)
                elif proba.ndim == 2 and proba.shape[1] == 2 and n_classes == 2:
                    result[f"概率_{class_names[0]}"] = proba[:, 0]
                    result[f"概率_{class_names[1]}"] = proba[:, 1]
                    conf = proba.max(axis=1)
                else:
                    conf = None
            except Exception:
                conf = None
        else:
            conf = None

        pred_int = pred.astype(int)
        pred_int = np.clip(pred_int, 0, len(class_names) - 1)
        if ds.label_encoder is not None:
            result["预测类别"] = ds.label_encoder.inverse_transform(pred_int)
        else:
            result["预测类别"] = pred_int
        if conf is not None:
            result["置信度"] = np.round(conf, 4)
        return result

    # 回归
    pred = pred.reshape(pred.shape[0], -1) if pred.ndim > 1 else pred.reshape(-1, 1)
    if ds.y_scaler is not None:
        try:
            pred = ds.y_scaler.inverse_transform(pred)
        except Exception:
            pass
    targets = ds.target_columns or [f"预测_{i+1}" for i in range(pred.shape[1])]
    for i, t in enumerate(targets):
        col = t if t in result.columns else f"预测_{t}"
        result[col if col not in result.columns else f"预测_{t}"] = pred[:, i]
    return result
