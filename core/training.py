"""模型训练引擎：统一训练接口与模型制品封装。"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from core.config import TASK_CLASSIFICATION
from core.data import Dataset
from core.models.registry import get_spec


@dataclass
class FittedModel:
    """一次训练产出的模型制品。"""
    model: Any
    model_name: str
    model_kind: str
    framework: str
    task_type: str
    params: dict = field(default_factory=dict)
    fit_time: float = 0.0
    loss_history: list = field(default_factory=list)
    is_ensemble: bool = False
    ensemble_info: dict = field(default_factory=dict)

    @property
    def label(self) -> str:
        return self.model_name


def train_model(dataset: Dataset, model_name: str, params: dict,
                progress_cb=None, stop_check=None,
                validate: bool = True,
                X_fit=None, y_fit=None, X_val=None, y_val=None) -> FittedModel:
    """在给定数据集上训练模型。

    params 来自 get_params_for_model()；progress_cb(done, msg) 用于更新进度；
    stop_check() 返回 True 时停止训练（抛出中断异常）。
    可通过 X_fit/y_fit/X_val/y_val 覆盖训练与验证数据（AutoML 使用）。
    """
    from core.models.registry import build_estimator

    spec = get_spec(model_name)
    if spec is None:
        raise ValueError(f"未知模型: {model_name}")

    # 防御校验：旧版本缓存的脏数据集可能含 NaN/Inf 标签
    from core.data import validate_dataset_targets
    err = validate_dataset_targets(dataset)
    if err:
        raise ValueError(err)

    is_dl = spec.kind == "dl"
    task_type = dataset.task_type

    # 训练 / 验证数据
    if X_fit is None:
        X_train, y_train = dataset.X_train, dataset.y_train
    else:
        X_train, y_train = X_fit, y_fit

    # 时间序列数据对非深度学习模型：取最后一个时间步展平
    if dataset.is_time_series and not is_dl:
        X_train = X_train[:, -1, :] if X_train.ndim == 3 else X_train
        if X_val is not None and getattr(X_val, "ndim", 0) == 3:
            X_val = X_val[:, -1, :]

    if X_val is None and validate and len(X_train) > 20 and not dataset.is_time_series:
        from sklearn.model_selection import train_test_split
        strat = (y_train.ravel() if task_type == TASK_CLASSIFICATION else None)
        try:
            X_train, X_val, y_train, y_val = train_test_split(
                X_train, y_train, test_size=0.15, random_state=42, stratify=strat)
        except ValueError:
            X_train, X_val, y_train, y_val = train_test_split(
                X_train, y_train, test_size=0.15, random_state=42)

    # 内部验证集若只剩 1 个类别，则放弃早停验证（避免 XGBoost/LightGBM/CatBoost 报错）
    if (task_type == TASK_CLASSIFICATION and X_val is not None
            and len(np.unique(np.asarray(y_val).ravel())) < 2):
        X_val = y_val = None

    if stop_check and stop_check():
        raise RuntimeError("训练已中止")

    if progress_cb:
        progress_cb(0.02, f"正在构建 {model_name} 模型...")

    start = time.time()
    estimator = build_estimator(model_name, task_type, params, dataset, progress_cb)
    loss_history = []

    # 深度学习：走 PyTorch 训练
    if is_dl:
        estimator.fit(
            X_train, y_train,
            X_val=X_val, y_val=y_val,
        )
        loss_history = getattr(estimator, "loss_history", [])
        if progress_cb:
            progress_cb(0.98, "训练完成")
    else:
        fit_kwargs = {}
        # 树模型：配置早停（若提供验证集）
        early = params.get("early_stopping", True)
        if spec.framework in ("XGBoost", "LightGBM", "CatBoost") and X_val is not None and early:
            eval_metric = "logloss" if task_type == TASK_CLASSIFICATION else "rmse"
            if spec.framework == "XGBoost":
                fit_kwargs = dict(eval_set=[(X_val, y_val.ravel())],
                                  early_stopping_rounds=max(20, min(100, params.get("epochs", 100) // 5)),
                                  verbose=False)
            elif spec.framework == "LightGBM":
                fit_kwargs = dict(eval_set=[(X_val, y_val.ravel())],
                                  eval_metric=eval_metric,
                                  callbacks=[_lgb_early_stop(max(20, min(100, params.get("epochs", 100) // 5)))])
            elif spec.framework == "CatBoost":
                fit_kwargs = dict(eval_set=(X_val, y_val.ravel()),
                                  early_stopping_rounds=max(20, min(100, params.get("epochs", 100) // 5)))

        y_fit = y_train.ravel() if task_type == TASK_CLASSIFICATION else y_train
        try:
            estimator.fit(X_train, y_fit, **fit_kwargs)
        except TypeError:
            estimator.fit(X_train, y_fit)

        if hasattr(estimator, "evals_result_"):
            ev = getattr(estimator, "evals_result_", {})
            for k, v in ev.items():
                for kk in v:
                    loss_history = list(v[kk])
        if not loss_history and getattr(estimator, "best_iteration_", None) is not None:
            loss_history = [float(estimator.best_iteration_)]
        if progress_cb:
            progress_cb(1.0, "训练完成")

    fit_time = time.time() - start

    return FittedModel(
        model=estimator,
        model_name=model_name,
        model_kind=spec.kind,
        framework=spec.framework,
        task_type=task_type,
        params=params,
        fit_time=fit_time,
        loss_history=loss_history,
    )


def _lgb_early_stop(rounds: int):
    """LightGBM 早停回调（兼容旧版本无 early_stopping_rounds 情况）。"""
    from lightgbm import early_stopping
    return early_stopping(rounds, verbose=False)


def build_ensemble(fitted_models: list[FittedModel], dataset: Dataset,
                   method: str = "voting") -> FittedModel:
    """构建集成模型（Voting / Averaging / Stacking）。"""
    from sklearn.ensemble import VotingClassifier, VotingRegressor
    from sklearn.linear_model import LogisticRegression, Ridge

    models = [(fm.label, fm.model) for fm in fitted_models]
    task = dataset.task_type
    if task == TASK_CLASSIFICATION:
        if len(np.unique(np.asarray(dataset.y_train).ravel())) < 2:
            raise ValueError(
                "目标变量只有 1 个类别，无法构建集成。请更换目标列或改为「回归」任务。")
        est = VotingClassifier(estimators=models, voting="soft")
        est.fit(dataset.X_train, dataset.y_train.ravel())
    else:
        est = VotingRegressor(estimators=models)
        est.fit(dataset.X_train, dataset.y_train)

    return FittedModel(
        model=est,
        model_name=f"Ensemble({'+'.join(fm.model_name for fm in fitted_models)})",
        model_kind="ensemble",
        framework="scikit-learn",
        task_type=task,
        params={"method": method},
        is_ensemble=True,
        ensemble_info={"method": method, "members": [fm.model_name for fm in fitted_models]},
    )
