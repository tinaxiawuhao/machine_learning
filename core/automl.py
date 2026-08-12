"""AutoML：自动特征工程 + 超参搜索 + 交叉验证 + 集成 + 排行榜。

自动完成 特征工程 → 模型探索 → 超参优化 → 集成 → 排行榜。
保持轻量，聚焦表格数据的树模型与经典模型（深度学习请使用「训练」页）。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, KFold, cross_validate, train_test_split

from core.config import (TASK_CLASSIFICATION, TASK_REGRESSION, SEED,
                         framework_available)
from core.data import Dataset
from core.feature_engineering import (FeatureEngineeringConfig,
                                      build_feature_pipeline,
                                      feature_engineering_report)
from core.models.registry import (get_params_for_model, get_spec,
                                  build_estimator)
from core.training import FittedModel, train_model


@dataclass
class AutomlConfig:
    scope: str = "quick"                      # quick | full
    feature_engineering: FeatureEngineeringConfig = field(
        default_factory=FeatureEngineeringConfig)
    hyperparameter_search: str = "default"    # default | light
    cv_folds: int = 0                         # 0=保留验证集, >=2=K折交叉验证
    ensemble: str = "none"                    # none | voting | stacking
    time_budget_sec: float = 0.0              # 0=不限时
    max_models: int = 0                       # 0=不限
    random_state: int = SEED


@dataclass
class AutoMLResult:
    leaderboard: pd.DataFrame
    fitted_models: dict = field(default_factory=dict)
    errors: list = field(default_factory=list)
    fe_report: dict = field(default_factory=dict)
    primary_metric: str = "accuracy"


# 轻量超参搜索网格（每个模型最多 3 个组合）
PARAM_GRIDS = {
    "XGBoost": [{"learning_rate": 0.03, "n_estimators": 300},
                {"learning_rate": 0.1, "n_estimators": 300},
                {"learning_rate": 0.05, "n_estimators": 500, "max_depth": 4}],
    "LightGBM": [{"learning_rate": 0.03, "n_estimators": 300},
                 {"learning_rate": 0.1, "n_estimators": 300},
                 {"learning_rate": 0.05, "n_estimators": 500, "num_leaves": 16}],
    "CatBoost": [{"learning_rate": 0.03, "iterations": 300},
                 {"learning_rate": 0.1, "iterations": 300},
                 {"learning_rate": 0.05, "iterations": 500, "depth": 8}],
    "Random Forest": [{"n_estimators": 200, "max_depth": 10},
                      {"n_estimators": 400, "max_depth": None},
                      {"n_estimators": 200, "max_depth": 5}],
    "Extra Trees": [{"n_estimators": 200, "max_depth": 10},
                    {"n_estimators": 400, "max_depth": None},
                    {"n_estimators": 200, "max_depth": 5}],
    "Gradient Boosting": [{"learning_rate": 0.05, "n_estimators": 200},
                          {"learning_rate": 0.1, "n_estimators": 200},
                          {"learning_rate": 0.2, "n_estimators": 300}],
    "Hist Gradient Boosting": [{"learning_rate": 0.05, "max_iter": 200},
                               {"learning_rate": 0.1, "max_iter": 200},
                               {"learning_rate": 0.2, "max_iter": 300}],
    "AdaBoost": [{"n_estimators": 200, "learning_rate": 0.5},
                 {"n_estimators": 500, "learning_rate": 0.3},
                 {"n_estimators": 200, "learning_rate": 1.0}],
    "Decision Tree": [{"max_depth": 5}, {"max_depth": 10}, {"max_depth": None}],
    "Logistic Regression": [{"C": 0.1}, {"C": 1.0}, {"C": 10.0}],
    "Ridge Regression": [{"alpha": 0.1}, {"alpha": 1.0}, {"alpha": 10.0}],
    "Lasso": [{"alpha": 0.01}, {"alpha": 0.1}, {"alpha": 1.0}],
    "ElasticNet": [{"alpha": 0.01}, {"alpha": 0.1}, {"alpha": 1.0}],
    "SVC / SVR": [{"C": 1.0, "kernel": "rbf"}, {"C": 10.0, "kernel": "rbf"},
                  {"C": 1.0, "kernel": "linear"}],
    "KNN": [{"n_neighbors": 3, "weights": "distance"},
            {"n_neighbors": 5, "weights": "distance"},
            {"n_neighbors": 10, "weights": "uniform"}],
}


def quick_model_names(task_type: str) -> list[str]:
    from core.config import QUICK_CLASSIFIERS, QUICK_REGRESSORS
    from core.models.registry import get_spec
    base = (QUICK_CLASSIFIERS if task_type == TASK_CLASSIFICATION
            else QUICK_REGRESSORS)
    return [n for n in base if get_spec(n) is not None]


def all_model_names(task_type: str) -> list[str]:
    """全部可用模型名（仅经典/树模型），并按框架可用性过滤。"""
    from core.models.registry import available_model_names, get_spec
    avail = framework_available()
    return [n for n in available_model_names(task_type, include_dl=False)
            if get_spec(n).framework in avail and avail[get_spec(n).framework]]


def _param_combos(name: str, task_type: str, search: str) -> list[dict]:
    base = get_params_for_model(name, task_type)
    if search != "light" or name not in PARAM_GRIDS:
        return [base]
    combos = []
    for g in PARAM_GRIDS[name][:3]:
        combos.append({**base, **g})
    return combos


def _param_brief(name: str, params: dict) -> str:
    keys = {
        "XGBoost": ["n_estimators", "learning_rate", "max_depth"],
        "LightGBM": ["n_estimators", "learning_rate", "num_leaves"],
        "CatBoost": ["iterations", "learning_rate", "depth"],
        "Random Forest": ["n_estimators", "max_depth"],
        "Extra Trees": ["n_estimators", "max_depth"],
        "Gradient Boosting": ["n_estimators", "learning_rate"],
        "Hist Gradient Boosting": ["max_iter", "learning_rate"],
        "AdaBoost": ["n_estimators", "learning_rate"],
        "Decision Tree": ["max_depth"],
        "Logistic Regression": ["C"],
        "Ridge Regression": ["alpha"],
        "Lasso": ["alpha"],
        "ElasticNet": ["alpha"],
        "SVC / SVR": ["C", "kernel"],
        "KNN": ["n_neighbors"],
    }.get(name, [])
    parts = []
    for k in keys:
        if k in params and params[k] is not None:
            parts.append(f"{k}={params[k]}")
    return ", ".join(parts) if parts else "默认参数"


def _primary_scoring(task_type: str) -> dict:
    if task_type == TASK_CLASSIFICATION:
        return {"accuracy": "accuracy", "f1": "f1_weighted",
                "auc": "roc_auc_ovr"}
    return {"r2": "r2", "rmse": "neg_root_mean_squared_error",
            "mae": "neg_mean_absolute_error"}


def _score_full(model, X, y, dataset) -> dict:
    """在给定数据上计算完整指标（X 可为 3D 时间序列，自动取最后一步）。"""
    X = X[:, -1, :] if X.ndim == 3 else X
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                                 f1_score, mean_absolute_error,
                                 mean_squared_error, r2_score, roc_auc_score)
    pred = np.asarray(model.predict(X))
    metrics = {}
    if dataset.task_type == TASK_CLASSIFICATION:
        yt = np.asarray(y).ravel().astype(int)
        yp = np.clip(pred.astype(int), 0, dataset.n_classes - 1)
        metrics["accuracy"] = float(accuracy_score(yt, yp))
        metrics["f1_weighted"] = float(f1_score(yt, yp, average="weighted", zero_division=0))
        metrics["balanced_accuracy"] = float(balanced_accuracy_score(yt, yp))
        if hasattr(model, "predict_proba"):
            try:
                proba = np.asarray(model.predict_proba(X))
                if proba.ndim == 2 and proba.shape[1] == 2:
                    metrics["auc"] = float(roc_auc_score(yt, proba[:, 1]))
                elif proba.ndim == 2:
                    metrics["auc"] = float(roc_auc_score(yt, proba, multi_class="ovr"))
            except Exception:
                metrics["auc"] = None
    else:
        yt = np.asarray(y).ravel()
        yp = pred.ravel()
        if dataset.y_scaler is not None:
            try:
                yt = dataset.y_scaler.inverse_transform(yt.reshape(-1, 1)).ravel()
                yp = dataset.y_scaler.inverse_transform(yp.reshape(-1, 1)).ravel()
            except Exception:
                pass
        metrics["r2"] = float(r2_score(yt, yp))
        metrics["rmse"] = float(np.sqrt(mean_squared_error(yt, yp)))
        metrics["mae"] = float(mean_absolute_error(yt, yp))
    return metrics


def _fit_and_score(pipe, X_fit, y_fit, X_val, y_val, dataset, task_type):
    """拟合并打分（保留验证集模式）。"""
    y_fit_use = y_fit.ravel() if task_type == TASK_CLASSIFICATION else y_fit
    pipe.fit(X_fit, y_fit_use)
    metrics = _score_full(pipe, X_val, y_val, dataset)
    return metrics


def _run_automl_ts(dataset: Dataset, model_names: list[str],
                   config: AutomlConfig, progress_cb, stop_check) -> AutoMLResult:
    """时间序列数据：沿用通用训练引擎（无特征工程 / 集成）。"""
    task = dataset.task_type
    X_all, y_all = dataset.X_train, dataset.y_train
    strat = y_all.ravel() if task == TASK_CLASSIFICATION else None
    try:
        X_fit, X_val, y_fit, y_val = train_test_split(
            X_all, y_all, test_size=0.15, random_state=SEED, stratify=strat)
    except ValueError:
        X_fit, X_val, y_fit, y_val = train_test_split(
            X_all, y_all, test_size=0.15, random_state=SEED)

    rows, fitted, errors = [], {}, []
    start = time.time()
    for i, name in enumerate(model_names):
        if stop_check and stop_check():
            raise RuntimeError("AutoML 已中止")
        if config.max_models and i >= config.max_models:
            break
        if progress_cb:
            progress_cb(i / max(len(model_names), 1), f"探索 ({i + 1}/{len(model_names)}): {name}")
        params = get_params_for_model(name, task)
        try:
            fm = train_model(dataset, name, params, X_fit=X_fit, y_fit=y_fit,
                             X_val=X_val, y_val=y_val, progress_cb=None)
            m = _score_full(fm.model, X_val, y_val, dataset)
            rows.append(_make_row(name, fm, m, dataset, "默认", _param_brief(name, params)))
            fitted[name] = fm
        except Exception as e:
            errors.append({"model": name, "error": str(e)})
    if progress_cb:
        progress_cb(1.0, "探索完成")
    lb = _build_leaderboard(rows, task)
    return AutoMLResult(leaderboard=lb, fitted_models=fitted, errors=errors,
                        fe_report={"n_in": 0, "n_out": 0, "steps": [], "added": 0})


def _make_row(name: str, fm: FittedModel, metrics: dict, dataset: Dataset,
              score_std: str, param_brief: str) -> dict:
    task = dataset.task_type
    row = {
        "模型": name,
        "参数": param_brief,
        "框架": fm.framework,
        "类型": fm.model_kind,
        "耗时(s)": round(fm.fit_time, 2),
        "主指标": 0.0,
        "主指标±": score_std,
        "次指标": 0.0,
    }
    if task == TASK_CLASSIFICATION:
        row["主指标"] = round(metrics.get("accuracy", 0), 4)
        row["次指标"] = round(metrics.get("f1_weighted", 0), 4)
        if metrics.get("auc") is not None:
            row["AUC"] = round(metrics["auc"], 4)
    else:
        row["主指标"] = round(metrics.get("r2", 0), 4)
        row["次指标"] = round(metrics.get("rmse", 0), 4)
        row["MAE"] = round(metrics.get("mae", 0), 4)
    return row


def _build_leaderboard(rows: list[dict], task_type: str) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    sort_col = "主指标"
    df = df.sort_values(sort_col, ascending=False).reset_index(drop=True)
    df.insert(0, "排名", df.index + 1)
    return df


# ==================== 主入口 ====================

def run_automl(dataset: Dataset, model_names: list[str],
               config: AutomlConfig | None = None,
               progress_cb=None, stop_check=None) -> AutoMLResult:
    """执行完整 AutoML 流程。"""
    if config is None:
        config = AutomlConfig()
    task = dataset.task_type

    # 防御校验：旧版本缓存的脏数据集可能含 NaN/Inf 标签
    from core.data import validate_dataset_targets
    bad = validate_dataset_targets(dataset)
    if bad:
        raise ValueError(bad)

    start = time.time()

    # 时间序列走专用路径
    if dataset.is_time_series:
        return _run_automl_ts(dataset, model_names, config, progress_cb, stop_check)

    X_all = dataset.X_train
    y_all = dataset.y_train.ravel() if task == TASK_CLASSIFICATION else dataset.y_train

    # 内部验证子集
    strat = y_all if task == TASK_CLASSIFICATION else None
    try:
        X_fit, X_val, y_fit, y_val = train_test_split(
            X_all, y_all, test_size=0.15, random_state=SEED, stratify=strat)
    except ValueError:
        X_fit, X_val, y_fit, y_val = train_test_split(
            X_all, y_all, test_size=0.15, random_state=SEED)

    # 特征工程管道（在 fit 子集上拟合以避免泄漏）
    fe_cfg = config.feature_engineering
    fe_cfg.task_type = task
    fe_pipe = build_feature_pipeline(fe_cfg)
    fe_pipe.fit(X_fit, y_fit if task == TASK_CLASSIFICATION else y_fit.ravel() if y_fit.ndim > 1 else y_fit)
    fe_report = feature_engineering_report(fe_pipe, X_fit)

    rows, fitted, errors = [], {}, []
    model_count = 0
    total_models = len(model_names)

    for i, name in enumerate(model_names):
        if stop_check and stop_check():
            raise RuntimeError("AutoML 已中止")
        if config.max_models and model_count >= config.max_models:
            break
        if config.time_budget_sec and (time.time() - start) > config.time_budget_sec:
            if progress_cb:
                progress_cb(1.0, "已达到时间预算，提前结束")
            break

        if progress_cb:
            progress_cb(i / max(total_models, 1), f"探索模型 ({i + 1}/{total_models}): {name}")

        combos = _param_combos(name, task, config.hyperparameter_search)
        best_combo, best_metrics, best_std = None, None, ""

        for combo in combos:
            if config.max_models and model_count >= config.max_models:
                break
            if config.time_budget_sec and (time.time() - start) > config.time_budget_sec:
                break
            model_count += 1
            try:
                est = build_estimator(name, task, combo, dataset=None)
                from sklearn.base import clone
                pipe = clone(fe_pipe)
                pipe.steps.append(("model", est))
                if config.cv_folds > 1:
                    folds = config.cv_folds
                    scoring = _primary_scoring(task)
                    cv = (StratifiedKFold(folds, shuffle=True, random_state=SEED)
                          if task == TASK_CLASSIFICATION
                          else KFold(folds, shuffle=True, random_state=SEED))
                    cvres = cross_validate(pipe, X_fit, y_fit, cv=cv, scoring=scoring,
                                           n_jobs=1)
                    primary = "accuracy" if task == TASK_CLASSIFICATION else "r2"
                    mean = float(np.mean(cvres[f"test_{primary}"]))
                    std = float(np.std(cvres[f"test_{primary}"]))
                    metrics = {"accuracy" if task == TASK_CLASSIFICATION else "r2": mean}
                    if task == TASK_CLASSIFICATION:
                        metrics["f1_weighted"] = float(np.mean(cvres["test_f1"]))
                        metrics["auc"] = float(np.mean(cvres["test_auc"]))
                    else:
                        metrics["rmse"] = -float(np.mean(cvres["test_rmse"]))
                        metrics["mae"] = -float(np.mean(cvres["test_mae"]))
                    score_std = f"±{std:.4f}"
                    # 交叉验证后无需再拟合；最终模型在循环后统一用最佳组合训练
                else:
                    metrics = _fit_and_score(pipe, X_fit, y_fit, X_val, y_val,
                                             dataset, task)
                    score_std = ""
                if best_metrics is None:
                    best_metrics, best_combo, best_std = metrics, combo, score_std
                elif _primary(task, metrics) > _primary(task, best_metrics):
                    best_metrics, best_combo, best_std = metrics, combo, score_std
            except Exception as e:
                errors.append({"model": name, "param": _param_brief(name, combo), "error": str(e)})

        if best_combo is None:
            continue

        # 用最佳组合在完整训练集上重训最终模型
        est = build_estimator(name, task, best_combo, dataset=None)
        pipe_final = clone(fe_pipe)
        pipe_final.steps.append(("model", est))
        y_all_use = y_all.ravel() if task == TASK_CLASSIFICATION else y_all
        t0 = time.time()
        pipe_final.fit(X_all, y_all_use)
        fit_time = time.time() - t0

        spec = get_spec(name)
        fm = FittedModel(model=pipe_final, model_name=name, model_kind=spec.kind,
                         framework=spec.framework, task_type=task,
                         params=best_combo, fit_time=fit_time)
        fm.loss_history = []
        fitted[name] = fm
        rows.append(_make_row(name, fm, best_metrics, dataset, best_std,
                              _param_brief(name, best_combo)))

    # ---------------- 集成 ----------------
    if config.ensemble != "none" and len(fitted) >= 2:
        if progress_cb:
            progress_cb(0.95, f"构建 {config.ensemble} 集成模型...")
        try:
            fm_ens, ens_metrics = _build_ensemble(
                fitted, rows, dataset, task, config.ensemble, X_all, y_all, fe_pipe)
            fitted["Ensemble"] = fm_ens
            rows.append(_make_row(fm_ens.model_name, fm_ens, ens_metrics, dataset,
                                  "", config.ensemble))
        except Exception as e:
            errors.append({"model": "ensemble", "error": str(e)})

    if progress_cb:
        progress_cb(1.0, "AutoML 完成")

    lb = _build_leaderboard(rows, task)
    return AutoMLResult(
        leaderboard=lb, fitted_models=fitted, errors=errors,
        fe_report=fe_report,
        primary_metric="accuracy" if task == TASK_CLASSIFICATION else "r2")


def _primary(task: str, metrics: dict) -> float:
    key = "accuracy" if task == TASK_CLASSIFICATION else "r2"
    v = metrics.get(key, 0)
    return float(v) if v is not None else -1e9


def _build_ensemble(fitted: dict, rows: list[dict], dataset, task, method,
                    X_all, y_all, fe_pipe):
    """构建投票平均 / 堆叠集成。"""
    if method not in ("voting", "stacking"):
        raise ValueError(f"未知集成方法: {method}")
    scored = sorted(rows, key=lambda r: r["主指标"], reverse=True)
    top_names = [r["模型"] for r in scored if r["模型"] in fitted][:3]
    if len(top_names) < 2:
        top_names = list(fitted.keys())[:3]
    estimators = [(n, fitted[n].model) for n in top_names[:3]]
    y = y_all.ravel() if task == TASK_CLASSIFICATION else y_all

    # 防御：成员类别数不一致（如目标只有 1 个类别）时，投票/堆叠必然失败
    if task == TASK_CLASSIFICATION:
        sizes = []
        for _, est in estimators:
            try:
                sizes.append(len(getattr(est, "classes_", None) or []))
            except Exception:
                sizes.append(-1)
        if sizes and any(s != sizes[0] for s in sizes):
            raise ValueError(
                "无法构建集成：成员模型预测的类别数不一致。常见原因是目标变量类别过少"
                "（如只有 1 个类别），请确认分类目标列包含至少 2 个不同取值。")

    if task == TASK_CLASSIFICATION:
        from sklearn.ensemble import VotingClassifier, StackingClassifier
        from sklearn.linear_model import LogisticRegression
        if method == "voting":
            ens = VotingClassifier(estimators=estimators, voting="soft")
        else:
            ens = StackingClassifier(estimators=estimators,
                                     final_estimator=LogisticRegression(max_iter=2000),
                                     cv=max(2, min(3, len(X_all) // 5 + 1)), n_jobs=1)
    else:
        from sklearn.ensemble import VotingRegressor, StackingRegressor
        from sklearn.linear_model import Ridge
        if method == "voting":
            ens = VotingRegressor(estimators=estimators)
        else:
            ens = StackingRegressor(estimators=estimators,
                                    final_estimator=Ridge(),
                                    cv=max(2, min(3, len(X_all) // 5 + 1)), n_jobs=1)

    t0 = time.time()
    try:
        ens.fit(X_all, y)
        metrics = _score_full(ens, X_all, y, dataset)
    except Exception as e:
        msg = str(e)
        if any(k in msg.lower() for k in ("inhomogeneous", "only one class",
                                          "one unique value", "at least 2 classes",
                                          "1 class")):
            raise ValueError(
                "无法构建集成：成员模型预测的类别不一致（常见于分类目标只有 1 个类别）。"
                "请确认目标列包含至少 2 个不同取值。") from e
        raise
    fit_time = time.time() - t0
    fm = FittedModel(
        model=ens,
        model_name=f"Ensemble({'+'.join(top_names)})",
        model_kind="ensemble", framework="scikit-learn", task_type=task,
        params={"method": method, "members": top_names}, fit_time=fit_time,
        is_ensemble=True,
        ensemble_info={"method": method, "members": top_names},
    )
    return fm, metrics


# ==================== 集成模型优化重训 ====================

def parse_ensemble_members(label: str) -> list[str]:
    """从 Ensemble(a+b+c) 标签中解析成员模型名。"""
    if label.startswith("Ensemble(") and label.endswith(")"):
        inner = label[len("Ensemble("):-1]
        return [m.strip() for m in inner.split("+") if m.strip()]
    return []


# 集成优化训练：每个成员更充分的超参组合（按训练强度缩放迭代数）
ENSEMBLE_OPT_COMBOS = {
    "XGBoost": [
        {"learning_rate": 0.03, "n_estimators": 600, "max_depth": 6, "subsample": 0.9},
        {"learning_rate": 0.02, "n_estimators": 900, "max_depth": 5, "subsample": 0.85},
        {"learning_rate": 0.01, "n_estimators": 1200, "max_depth": 4, "subsample": 0.8},
    ],
    "LightGBM": [
        {"learning_rate": 0.03, "n_estimators": 600, "num_leaves": 31, "max_depth": 6},
        {"learning_rate": 0.02, "n_estimators": 900, "num_leaves": 24, "max_depth": 5},
        {"learning_rate": 0.01, "n_estimators": 1200, "num_leaves": 40, "max_depth": 4},
    ],
    "CatBoost": [
        {"learning_rate": 0.03, "iterations": 600, "depth": 6, "l2_leaf_reg": 3.0},
        {"learning_rate": 0.02, "iterations": 900, "depth": 5, "l2_leaf_reg": 4.0},
        {"learning_rate": 0.01, "iterations": 1200, "depth": 4, "l2_leaf_reg": 3.0},
    ],
    "Random Forest": [
        {"n_estimators": 400, "max_depth": None},
        {"n_estimators": 600, "max_depth": None},
    ],
    "Gradient Boosting": [
        {"learning_rate": 0.05, "n_estimators": 400},
        {"learning_rate": 0.02, "n_estimators": 800},
    ],
    "Hist Gradient Boosting": [
        {"learning_rate": 0.05, "max_iter": 400},
        {"learning_rate": 0.02, "max_iter": 800},
    ],
    "AdaBoost": [
        {"n_estimators": 400, "learning_rate": 0.5},
        {"n_estimators": 800, "learning_rate": 0.3},
    ],
    "Decision Tree": [
        {"max_depth": 5}, {"max_depth": 10}, {"max_depth": None},
    ],
    "KNN": [
        {"n_neighbors": 3, "weights": "distance"},
        {"n_neighbors": 5, "weights": "distance"},
        {"n_neighbors": 10, "weights": "uniform"},
    ],
    "SVC / SVR": [
        {"C": 1.0, "kernel": "rbf", "gamma": "scale"},
        {"C": 10.0, "kernel": "rbf", "gamma": "scale"},
        {"C": 1.0, "kernel": "linear"},
    ],
    "Logistic Regression": [
        {"C": 0.1}, {"C": 1.0}, {"C": 10.0},
    ],
    "Ridge Regression": [
        {"alpha": 0.1}, {"alpha": 1.0}, {"alpha": 10.0},
    ],
    "Lasso": [
        {"alpha": 0.01}, {"alpha": 0.1}, {"alpha": 1.0},
    ],
    "ElasticNet": [
        {"alpha": 0.01}, {"alpha": 0.1}, {"alpha": 1.0},
    ],
    "Linear Regression": [{}],
    "Bayesian Ridge": [{}],
    "Naive Bayes": [{}],
}


def _scale_iterations(combo: dict, scale: int) -> dict:
    c = dict(combo)
    for k in ("n_estimators", "iterations", "max_iter"):
        if k in c:
            c[k] = int(c[k] * scale)
    return c


def train_optimized_ensemble(dataset: Dataset, members: list[str],
                             method: str = "voting",
                             search_combos: int = 3,
                             iter_scale: int = 2,
                             progress_cb=None) -> FittedModel:
    """对 AutoML 采纳的集成模型做优化重训。

    每个成员在内部验证集上尝试多组更充分的超参组合（训练时间更长），
    选出最佳参数后在完整数据上重建成员，再组合为 投票/堆叠 集成。
    """
    from sklearn.base import clone
    from sklearn.ensemble import (StackingClassifier, StackingRegressor,
                                  VotingClassifier, VotingRegressor)
    from sklearn.linear_model import LogisticRegression, Ridge
    from core.models.registry import build_estimator

    task = dataset.task_type
    X = dataset.X_train
    y = dataset.y_train.ravel() if task == TASK_CLASSIFICATION else dataset.y_train

    strat = y if task == TASK_CLASSIFICATION else None
    try:
        X_fit, X_val, y_fit, y_val = train_test_split(
            X, y, test_size=0.15, random_state=SEED, stratify=strat)
    except ValueError:
        X_fit, X_val, y_fit, y_val = train_test_split(
            X, y, test_size=0.15, random_state=SEED)

    best_params = {}
    total = len(members)
    for i, name in enumerate(members):
        if progress_cb:
            progress_cb(i / max(total, 1), f"优化成员模型 ({i + 1}/{total}): {name}")
        base = get_params_for_model(name, task)
        base["early_stopping"] = True
        combos = ENSEMBLE_OPT_COMBOS.get(name, [{}])
        combos = [_scale_iterations(c, iter_scale) for c in combos][:search_combos]
        best_score, best_params[name] = -1e18, base
        for combo in combos:
            params = {**base, **combo}
            for k in ("n_estimators", "iterations", "max_iter"):
                if k in params:
                    params["epochs"] = max(params.get("epochs", 100), params[k])
                    break
            try:
                fm = train_model(dataset, name, params, X_fit=X_fit, y_fit=y_fit,
                                 X_val=X_val, y_val=y_val, progress_cb=None)
                m = _score_full(fm.model, X_val, y_val, dataset)
                score = _primary(task, m)
                if score > best_score:
                    best_score, best_params[name] = score, params
            except Exception:
                continue

    # 用最佳参数在完整数据上重建成员并组合集成
    if progress_cb:
        progress_cb(0.92, "构建集成模型...")
    estimators = [(name, build_estimator(name, task, best_params[name]))
                  for name in members]
    if task == TASK_CLASSIFICATION:
        if method == "stacking":
            ens = StackingClassifier(
                estimators=estimators,
                final_estimator=LogisticRegression(max_iter=2000),
                cv=max(2, min(3, len(X) // 5 + 1)), n_jobs=1)
        else:
            ens = VotingClassifier(estimators=estimators, voting="soft")
    else:
        if method == "stacking":
            ens = StackingRegressor(
                estimators=estimators, final_estimator=Ridge(),
                cv=max(2, min(3, len(X) // 5 + 1)), n_jobs=1)
        else:
            ens = VotingRegressor(estimators=estimators)

    t0 = time.time()
    ens.fit(X, y)
    fit_time = time.time() - t0
    return FittedModel(
        model=ens,
        model_name=f"Ensemble({'+'.join(members)})",
        model_kind="ensemble", framework="scikit-learn", task_type=task,
        params={"method": method, "members": list(members), "optimized": True},
        fit_time=fit_time,
        is_ensemble=True,
        ensemble_info={"method": method, "members": list(members), "optimized": True},
    )
