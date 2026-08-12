"""核心模块端到端冒烟测试。"""
import os
import sys
import traceback

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

from core.data import prepare_dataset
from core.training import train_model, build_ensemble
from core.evaluation import evaluate_model
from core.prediction import predict_fitted
from core.automl import run_automl
from core.models.registry import get_params_for_model, get_spec

FAIL = []


def check(name, fn):
    try:
        fn()
        print(f"[OK]   {name}")
    except Exception as e:
        FAIL.append(name)
        print(f"[FAIL] {name}: {e}")
        traceback.print_exc()


def t_classification():
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df["target"] = data.target
    ds = prepare_dataset(df, data.feature_names, ["target"], "classification", test_size=0.2)
    assert ds.X_train.shape[0] > 0
    assert ds.n_classes == 2

    for m in ["XGBoost", "LightGBM", "CatBoost", "Random Forest", "Logistic Regression",
              "SVC / SVR", "KNN", "Naive Bayes", "PyTorch MLP"]:
        params = get_params_for_model(m, "classification")
        fm = train_model(ds, m, params, progress_cb=None)
        res = evaluate_model(fm.model, ds)
        assert "accuracy" in res.metrics
        print(f"      {m}: acc={res.metrics['accuracy']:.3f}")

    # 预测
    sample = ds.X_test[:3]
    df_in = pd.DataFrame(sample, columns=ds.processed_feature_names)
    fm = train_model(ds, "XGBoost", get_params_for_model("XGBoost", "classification"))
    out = predict_fitted(fm, ds, df_in)
    assert "预测类别" in out.columns


def t_regression():
    rng = np.random.default_rng(7)
    n = 800
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    x3 = rng.integers(0, 4, n)
    y = 3 * x1 - 2 * x2 + x3 + rng.normal(0, 0.5, n)
    df = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3.astype(float), "target": y})
    ds = prepare_dataset(df, ["x1", "x2", "x3"], ["target"], "regression", test_size=0.2)
    for m in ["XGBoost", "LightGBM", "CatBoost", "Random Forest", "Linear Regression",
              "SVC / SVR", "PyTorch MLP"]:
        params = get_params_for_model(m, "regression")
        fm = train_model(ds, m, params, progress_cb=None)
        res = evaluate_model(fm.model, ds)
        assert "r2" in res.metrics
        print(f"      {m}: r2={res.metrics['r2']:.3f} rmse={res.metrics['rmse']:.3f}")


def t_automl():
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df["target"] = data.target
    ds = prepare_dataset(df, data.feature_names, ["target"], "classification", test_size=0.2)
    names = ["XGBoost", "LightGBM", "Random Forest", "Logistic Regression", "KNN"]
    from core.automl import AutomlConfig
    from core.feature_engineering import FeatureEngineeringConfig
    cfg = AutomlConfig(
        hyperparameter_search="light",
        feature_engineering=FeatureEngineeringConfig(enable=True, task_type="classification"),
    )
    result = run_automl(ds, names, cfg, progress_cb=None)
    assert not result.leaderboard.empty
    assert result.leaderboard.iloc[0]["主指标"] >= result.leaderboard.iloc[-1]["主指标"]
    assert len(result.fitted_models) == len(names)
    assert result.fe_report["n_out"] > 0
    print(f"      leaderboard rows={len(result.leaderboard)} top={result.leaderboard.iloc[0]['模型']} "
          f"fe={result.fe_report['n_in']}->{result.fe_report['n_out']}")


def t_automl_cv_ensemble():
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df["target"] = data.target
    ds = prepare_dataset(df, data.feature_names, ["target"], "classification", test_size=0.2)
    names = ["XGBoost", "Random Forest", "Logistic Regression"]
    from core.automl import AutomlConfig
    from core.feature_engineering import FeatureEngineeringConfig
    cfg = AutomlConfig(cv_folds=3, ensemble="voting",
                       feature_engineering=FeatureEngineeringConfig(enable=True))
    result = run_automl(ds, names, cfg, progress_cb=None)
    assert not result.leaderboard.empty
    assert "主指标±" in result.leaderboard.columns
    assert any(r["模型"].startswith("Ensemble") for _, r in result.leaderboard.iterrows())
    # 集成模型可评估与预测
    from core.evaluation import evaluate_model
    from core.prediction import predict_fitted
    ens = result.fitted_models["Ensemble"]
    res = evaluate_model(ens.model, ds)
    assert res.metrics["accuracy"] > 0.5
    out = predict_fitted(ens, ds, pd.DataFrame(ds.X_test[:3], columns=ds.processed_feature_names))
    assert "预测类别" in out.columns
    print(f"      cv3+ensemble rows={len(result.leaderboard)} ens_acc={res.metrics['accuracy']:.3f}")


def t_ensemble():
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df["target"] = data.target
    ds = prepare_dataset(df, data.feature_names, ["target"], "classification", test_size=0.2)
    fms = []
    for m in ["XGBoost", "Random Forest", "Logistic Regression"]:
        fms.append(train_model(ds, m, get_params_for_model(m, "classification")))
    fm = build_ensemble(fms, ds)
    res = evaluate_model(fm.model, ds)
    print(f"      ensemble acc={res.metrics['accuracy']:.3f}")


def t_ts():
    # 时间序列
    np.random.seed(0)
    t = np.arange(300)
    y = np.sin(t / 10) + np.random.randn(300) * 0.1
    x1 = np.cos(t / 8)
    df = pd.DataFrame({"t": t, "x1": x1, "y": y})
    ds = prepare_dataset(df, ["x1"], ["y"], "regression", test_size=0.2,
                         time_column="t", sequence_length=10, prediction_horizon=1)
    assert ds.is_time_series and ds.X_train.ndim == 3
    fm = train_model(ds, "PyTorch LSTM", get_params_for_model("PyTorch LSTM", "regression"))
    res = evaluate_model(fm.model, ds)
    print(f"      ts LSTM r2={res.metrics['r2']:.3f}")
    # 树模型在时间序列上应能展平训练
    fm2 = train_model(ds, "XGBoost", get_params_for_model("XGBoost", "regression"))
    print(f"      ts XGBoost r2={evaluate_model(fm2.model, ds).metrics['r2']:.3f}")


check("分类 + 多模型 + 预测", t_classification)
check("回归 + 多模型", t_regression)
check("AutoML 排行榜", t_automl)
check("AutoML CV + 集成", t_automl_cv_ensemble)
check("集成模型", t_ensemble)
check("时间序列", t_ts)

if FAIL:
    print("\nFAILED:", FAIL)
    sys.exit(1)
print("\nALL SMOKE TESTS PASSED")
