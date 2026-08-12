"""全局配置：路径、常量、主题与模型分类。"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

# ---------- 路径 ----------
ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
ASSETS_DIR = ROOT_DIR / "assets"
LOG_DIR = ROOT_DIR / "log"
CATBOOST_INFO_DIR = LOG_DIR / "catboost_info"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
ASSETS_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

# ---------- 随机种子 ----------
SEED = 42

# ---------- 主题（参考 MateClaw 深蓝科技色系）----------
THEME = {
    "primary": "#1a6dff",          # 品牌主色（深蓝）
    "primary_light": "#4d94ff",
    "primary_hover": "#0052cc",
    "accent": "#0077cc",           # 点缀色（科技蓝）
    "success": "#059669",
    "warning": "#d97706",
    "danger": "#dc2626",
    "info": "#2563eb",
    "bg": "#f0f4f8",               # 页面底色（浅色科技风）
    "bg_elevated": "#ffffff",
    "bg_muted": "#e2e8f0",
    "text": "#1a2332",
    "text_secondary": "#4a5568",
    "text_tertiary": "#718096",
    "border": "#d1d9e0",
    "border_light": "#e2e8f0",
}

APP_NAME = "ML Studio"
APP_SUBTITLE = "现代化低代码机器学习平台"

# ---------- 任务类型 ----------
TASK_CLASSIFICATION = "classification"
TASK_REGRESSION = "regression"
TASK_LABELS = {
    TASK_CLASSIFICATION: "分类 (Classification)",
    TASK_REGRESSION: "回归 (Regression)",
}

# ---------- 框架分组 ----------
FRAMEWORK_SKLEARN = "scikit-learn"
FRAMEWORK_XGBOOST = "XGBoost"
FRAMEWORK_LIGHTGBM = "LightGBM"
FRAMEWORK_CATBOOST = "CatBoost"
FRAMEWORK_TORCH = "PyTorch"

FRAMEWORK_ICONS = {
    FRAMEWORK_SKLEARN: "🧩",
    FRAMEWORK_XGBOOST: "🚀",
    FRAMEWORK_LIGHTGBM: "⚡",
    FRAMEWORK_CATBOOST: "🐱",
    FRAMEWORK_TORCH: "🔥",
}

# 分类模型族
FAMILY_TREE = "梯度提升树 (Gradient Boosting)"
FAMILY_ENSEMBLE = "集成学习 (Ensembles)"
FAMILY_LINEAR = "线性模型 (Linear)"
FAMILY_SVM = "支持向量机 (SVM)"
FAMILY_KNN = "近邻模型 (KNN)"
FAMILY_NAIVE = "朴素贝叶斯 (Naive Bayes)"
FAMILY_DL = "深度学习 (Deep Learning)"

# 推荐用于分类的快速模型（AutoML Quick 模式）
QUICK_CLASSIFIERS = [
    "Logistic Regression",
    "Random Forest",
    "Gradient Boosting",
    "LightGBM",
    "XGBoost",
    "CatBoost",
    "KNN",
    "Naive Bayes",
    "SVC / SVR",
    "Decision Tree",
]

# 推荐用于回归的快速模型
QUICK_REGRESSORS = [
    "Linear Regression",
    "Ridge Regression",
    "Lasso",
    "ElasticNet",
    "Random Forest",
    "Gradient Boosting",
    "LightGBM",
    "XGBoost",
    "CatBoost",
    "KNN",
    "SVC / SVR",
]

# AutoML 默认超时（秒/模型）
AUTOML_TIMEOUT_PER_MODEL = 120


@lru_cache(maxsize=1)
def framework_available() -> dict:
    """探测当前环境中各框架是否可用（进程内缓存，避免每次渲染重复导入）。"""
    avail = {}
    for name in (FRAMEWORK_SKLEARN, FRAMEWORK_XGBOOST, FRAMEWORK_LIGHTGBM,
                 FRAMEWORK_CATBOOST, FRAMEWORK_TORCH):
        try:
            if name == FRAMEWORK_SKLEARN:
                import sklearn  # noqa: F401
            elif name == FRAMEWORK_XGBOOST:
                import xgboost  # noqa: F401
            elif name == FRAMEWORK_LIGHTGBM:
                import lightgbm  # noqa: F401
            elif name == FRAMEWORK_CATBOOST:
                import catboost  # noqa: F401
            elif name == FRAMEWORK_TORCH:
                import torch  # noqa: F401
            avail[name] = True
        except Exception:
            avail[name] = False
    return avail


@lru_cache(maxsize=1)
def get_device() -> str:
    """返回 torch 可用设备。"""
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"
