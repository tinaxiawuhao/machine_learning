"""模型持久化：保存 / 加载 / 删除 / 导出。"""
from __future__ import annotations

import io
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd

from core.config import MODELS_DIR
from core.data import Dataset
from core.training import FittedModel


def _resolve_model_path(sm_path: str) -> Path:
    """解析持久化模型路径。

    元数据里保存的是绝对路径，跨环境（如 Docker 挂载 /app/models 与本地 models/）
    时可能不存在。此时回退到当前 MODELS_DIR 下同文件名。
    """
    p = Path(sm_path)
    if p.exists():
        return p
    alt = MODELS_DIR / p.name
    return alt if alt.exists() else p


@dataclass
class SavedModel:
    id: str
    name: str
    model_name: str
    framework: str
    task_type: str
    timestamp: str
    path: str
    metrics: dict
    params: dict
    dataset_info: dict
    is_ensemble: bool = False
    ensemble_info: dict = None


def _json_safe_metrics(metrics: Optional[dict]) -> dict:
    """过滤掉 numpy 数组等无法 JSON 序列化的指标（如混淆矩阵）。"""
    if not metrics:
        return {}
    out = {}
    for k, v in metrics.items():
        if isinstance(v, np.ndarray):
            continue
        try:
            json.dumps(v)
            out[k] = v
        except Exception:
            out[k] = str(v)
    return out


def save_model(fm: FittedModel, dataset: Dataset, custom_name: str = "",
               metrics: Optional[dict] = None) -> SavedModel:
    """将 FittedModel 与数据集元数据一起持久化。"""
    ts = time.strftime("%Y%m%d_%H%M%S")
    safe = "".join(c if c.isalnum() or c in "_-" else "_" for c in fm.model_name)
    model_id = f"{safe}_{ts}"
    path = MODELS_DIR / f"{model_id}.pkl"

    metrics = _json_safe_metrics(metrics)

    # 深度模型：清理训练回调（闭包不可 pickle）
    model_obj = fm.model
    if hasattr(model_obj, "progress_cb"):
        try:
            model_obj.progress_cb = None
        except Exception:
            pass

    # 深度学习模型按值序列化（权重 + 结构参数），避免类对象身份不一致的 pickle 问题
    keras_data = {}
    if fm.framework == "TensorFlow / Keras" and hasattr(model_obj, "model") \
            and hasattr(model_obj.model, "to_json"):
        from core.models.keras_models import keras_serialize
        keras_data = keras_serialize(model_obj)
    torch_data = {}
    if fm.framework == "PyTorch" and getattr(model_obj, "net", None) is not None:
        from core.models.torch_models import torch_serialize
        torch_data = torch_serialize(model_obj)

    payload = {
        "model": None if (keras_data or torch_data) else model_obj,
        "model_name": fm.model_name,
        "model_kind": fm.model_kind,
        "framework": fm.framework,
        "task_type": fm.task_type,
        "params": fm.params,
        "fit_time": fm.fit_time,
        "loss_history": fm.loss_history,
        "is_ensemble": fm.is_ensemble,
        "ensemble_info": fm.ensemble_info,
        "dataset": {
            "feature_columns": dataset.feature_columns,
            "target_columns": dataset.target_columns,
            "processed_feature_names": dataset.processed_feature_names,
            "categorical_columns": dataset.categorical_columns,
            "categorical_values": dataset.categorical_values,
            "n_classes": dataset.n_classes,
            "class_names": dataset.class_names,
            "n_samples": dataset.n_samples,
            "summary": dataset.summary,
            "is_time_series": dataset.is_time_series,
            "sequence_length": dataset.sequence_length,
            "time_column": dataset.time_column,
            "input_size": dataset.input_size,
            "dropped_rows": getattr(dataset, "dropped_rows", 0),
        },
        "scaler": dataset.scaler,
        "y_scaler": dataset.y_scaler,
        "label_encoder": dataset.label_encoder,
        # 保存测试集以便离线评估 / 复现（不保存训练集以控制体积）
        "X_test": dataset.X_test,
        "y_test": dataset.y_test,
        "metrics": metrics or {},
        "custom_name": custom_name or fm.model_name,
    }
    payload.update(keras_data)
    payload.update(torch_data)
    joblib.dump(payload, path)

    sm = SavedModel(
        id=model_id,
        name=payload["custom_name"],
        model_name=fm.model_name,
        framework=fm.framework,
        task_type=fm.task_type,
        timestamp=ts,
        path=str(path),
        metrics=metrics or {},
        params=fm.params,
        dataset_info=payload["dataset"],
        is_ensemble=fm.is_ensemble,
        ensemble_info=fm.ensemble_info,
    )
    _write_meta(sm)
    return sm


def _meta_path(sm: SavedModel) -> str:
    return str(sm.path).replace(".pkl", ".json")


def _write_meta(sm: SavedModel):
    with open(_meta_path(sm), "w", encoding="utf-8") as f:
        json.dump(asdict(sm), f, ensure_ascii=False, indent=2, default=str)


def list_saved_models() -> list[SavedModel]:
    models = []
    for p in sorted(MODELS_DIR.glob("*.json"), reverse=True):
        try:
            with open(p, encoding="utf-8") as f:
                data = json.load(f)
            # 跨环境修复：若存储的绝对路径不存在，按元数据同目录下的 pkl 文件定位
            if not Path(data.get("path", "")).exists():
                data["path"] = str(p.with_suffix(".pkl"))
            models.append(SavedModel(**{k: v for k, v in data.items()}))
        except Exception:
            continue
    return models


def load_saved_model(sm: SavedModel) -> tuple[FittedModel, Dataset, dict, dict]:
    """加载持久化模型，返回 (FittedModel, Dataset, metrics, scalers)。"""
    payload = joblib.load(_resolve_model_path(sm.path))
    ds = Dataset(
        X_train=None, X_test=payload.get("X_test"), y_train=None,
        y_test=payload.get("y_test"),
        feature_columns=payload["dataset"].get("feature_columns", []),
        target_columns=payload["dataset"].get("target_columns", []),
        processed_feature_names=payload["dataset"].get("processed_feature_names", []),
        categorical_columns=payload["dataset"].get("categorical_columns", []),
        task_type=payload["task_type"],
        n_classes=payload["dataset"].get("n_classes", 2),
        class_names=payload["dataset"].get("class_names", []),
        n_samples=payload["dataset"].get("n_samples", 0),
        scaler=payload.get("scaler"),
        y_scaler=payload.get("y_scaler"),
        label_encoder=payload.get("label_encoder"),
        is_time_series=payload["dataset"].get("is_time_series", False),
        sequence_length=payload["dataset"].get("sequence_length", 1),
        time_column=payload["dataset"].get("time_column"),
        summary=payload["dataset"].get("summary", ""),
        categorical_values=payload["dataset"].get("categorical_values", {}),
        dropped_rows=payload["dataset"].get("dropped_rows", 0),
    )
    # 深度学习模型按值反序列化（Keras / PyTorch）
    if payload.get("keras_json"):
        from core.models.keras_models import keras_deserialize
        model_obj = keras_deserialize(payload)
    elif payload.get("torch_state_dict"):
        from core.models.torch_models import torch_deserialize
        model_obj = torch_deserialize(payload)
    else:
        model_obj = payload["model"]
    fm = FittedModel(
        model=model_obj,
        model_name=payload["model_name"],
        model_kind=payload.get("model_kind", ""),
        framework=payload["framework"],
        task_type=payload["task_type"],
        params=payload["params"],
        fit_time=payload.get("fit_time", 0),
        loss_history=payload.get("loss_history", []),
        is_ensemble=payload.get("is_ensemble", False),
        ensemble_info=payload.get("ensemble_info"),
    )
    return fm, ds, payload.get("metrics", {}), payload


def delete_model(sm: SavedModel):
    import os
    for p in (_resolve_model_path(sm.path), _meta_path(sm)):
        try:
            os.remove(p)
        except OSError:
            pass


def export_onnx(fm: FittedModel, dataset: Dataset) -> Optional[bytes]:
    """将深度学习模型导出为 ONNX 字节。"""
    if fm.model_kind != "dl":
        return None
    import io
    import torch
    from core.models.torch_models import TorchEstimator
    if isinstance(fm.model, TorchEstimator):
        buffer = io.BytesIO()
        dummy = torch.randn(1, dataset.input_size)
        if dataset.is_time_series:
            dummy = torch.randn(1, dataset.sequence_length, dataset.input_size)
        net = fm.model.net
        net.eval()
        torch.onnx.export(
            net, dummy, buffer, export_params=True, opset_version=17,
            dynamo=False,  # 使用稳定的 legacy 导出器
            input_names=["input"], output_names=["output"],
            dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}})
        return buffer.getvalue()
    return None


def _scaler_json(scaler) -> Optional[dict]:
    """导出标准化器参数（兼容 StandardScaler / RobustScaler 等）。"""
    if scaler is None:
        return None
    center = getattr(scaler, "center_", None)
    if center is None:
        center = getattr(scaler, "mean_", None)
    scale = getattr(scaler, "scale_", None)
    if scale is None:
        scale = getattr(scaler, "var_", None)
    return {
        "type": type(scaler).__name__,
        "center": center.tolist() if center is not None else None,
        "scale": scale.tolist() if scale is not None else None,
    }


def preprocessing_config(fm: FittedModel, dataset: Dataset, payload: Optional[dict] = None) -> str:
    """导出预处理配置 JSON（用于跨语言推理）。"""
    cfg = {
        "task_type": fm.task_type,
        "model_name": fm.model_name,
        "framework": fm.framework,
        "feature_columns": dataset.feature_columns,
        "target_columns": dataset.target_columns,
        "processed_feature_names_in_order": dataset.processed_feature_names,
        "categorical_columns": dataset.categorical_columns,
        "is_time_series": dataset.is_time_series,
        "sequence_length": dataset.sequence_length,
        "prediction_horizon": dataset.prediction_horizon,
        "time_column": dataset.time_column,
        "X_scaler": _scaler_json(dataset.scaler),
        "y_scaler": _scaler_json(dataset.y_scaler),
        "class_names": dataset.class_names,
    }
    return json.dumps(cfg, ensure_ascii=False, indent=2, default=str)
