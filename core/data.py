"""数据加载、清洗、预处理与数据集封装。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, RobustScaler, StandardScaler

from core.config import SEED, TASK_CLASSIFICATION, TASK_REGRESSION


@dataclass
class Dataset:
    """一份已处理好的、可用于训练的数据集。"""

    # 数据
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    X_all: np.ndarray = None
    y_all: np.ndarray = None

    # 元数据
    feature_columns: list = field(default_factory=list)          # 原始特征列
    target_columns: list = field(default_factory=list)          # 原始目标列
    processed_feature_names: list = field(default_factory=list)  # 编码后的特征名
    categorical_columns: list = field(default_factory=list)
    task_type: str = TASK_CLASSIFICATION
    n_classes: int = 2
    class_names: list = field(default_factory=list)
    n_samples: int = 0

    # 预处理器
    scaler: Any = None          # 特征标准化器
    y_scaler: Any = None        # 目标标准化器（回归）
    label_encoder: Any = None   # 目标标签编码器（分类）
    preprocessor: Any = None    # ColumnTransformer（分类特征）

    # 时间序列
    is_time_series: bool = False
    sequence_length: int = 1
    prediction_horizon: int = 1
    time_column: Optional[str] = None

    # 摘要文本
    summary: str = ""

    # 训练集行索引（便于追溯）
    train_index: Optional[np.ndarray] = None
    test_index: Optional[np.ndarray] = None

    # 分类特征取值（供预测页下拉选择，持久化模型也能用）
    categorical_values: dict = field(default_factory=dict)

    # 因目标值无效（NaN/Inf/0 过滤）而被剔除的行数
    dropped_rows: int = 0

    @property
    def input_size(self) -> int:
        arr = self.X_train if self.X_train is not None else self.X_test
        return int(arr.shape[-1])

    @property
    def output_size(self) -> int:
        if self.task_type == TASK_CLASSIFICATION:
            return max(self.n_classes, 1)
        arr = self.y_train if self.y_train is not None else self.y_test
        if arr is None:
            return 1
        return int(np.prod(arr.shape[1:]) if arr.ndim > 1 else 1)


def load_dataframe(uploaded_file) -> Optional[pd.DataFrame]:
    """从上传文件读取 DataFrame，支持 csv/xlsx/xls。"""
    try:
        name = uploaded_file.name.lower()
        if name.endswith(".csv"):
            return pd.read_csv(uploaded_file)
        return pd.read_excel(uploaded_file)
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"无法读取文件: {e}") from e


def clean_dataframe(df: pd.DataFrame, drop_duplicates: bool = True) -> pd.DataFrame:
    """基础清洗：类型推断、缺失值占位、去重。"""
    df = df.copy()
    if drop_duplicates:
        df = df.drop_duplicates()
    # 空列名修复
    df.columns = [str(c).strip() if str(c).strip() else f"col_{i}"
                  for i, c in enumerate(df.columns)]
    return df


def _fill_nulls(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    for col in X.columns:
        if pd.api.types.is_numeric_dtype(X[col]):
            X[col] = pd.to_numeric(X[col], errors="coerce")
            med = X[col].median()
            X[col] = X[col].fillna(0.0 if pd.isna(med) else med)
            X[col] = X[col].replace([np.inf, -np.inf], np.nan)
            X[col] = X[col].fillna(0.0)
        else:
            X[col] = X[col].astype(str).fillna("missing")
    return X


def _valid_target_mask(y: pd.DataFrame) -> np.ndarray:
    """目标列有效行掩码：剔除 NaN；数值目标同时剔除 Inf。"""
    mask = ~y.isnull().any(axis=1).to_numpy()
    if mask.any():
        try:
            num = y[mask].astype(float)
            finite = np.isfinite(num.to_numpy()).all(axis=1)
            mask[mask] = finite
        except (ValueError, TypeError):
            pass
    return mask


def validate_dataset_targets(dataset) -> Optional[str]:
    """校验数据集标签是否合法（防御旧版本缓存的脏数据）。

    返回描述性错误信息；数据可用时返回 None。
    """
    for name, arr in (("训练集", getattr(dataset, "y_train", None)),
                      ("测试集", getattr(dataset, "y_test", None))):
        if arr is not None and getattr(arr, "size", 0):
            try:
                if not np.isfinite(np.asarray(arr, dtype=float)).all():
                    return (f"{name}标签包含 NaN/Inf 等非法值。请回到「数据准备」页"
                            "重新生成数据集（系统会自动剔除无效目标行）。")
            except (ValueError, TypeError):
                pass
    # 分类任务：目标必须至少包含 2 个类别
    if getattr(dataset, "task_type", None) == TASK_CLASSIFICATION:
        y = getattr(dataset, "y_train", None)
        if y is not None and getattr(y, "size", 0):
            try:
                n_uniq = len(np.unique(np.asarray(y).ravel()))
            except Exception:
                n_uniq = 0
            if n_uniq < 2:
                return ("目标变量只有 1 个类别，无法进行分类训练。请回到「数据准备」页"
                        "更换目标列，或将该列的任务类型改为「回归」。")
    return None


def prepare_dataset(
    df: pd.DataFrame,
    feature_columns: list,
    target_columns: list,
    task_type: str,
    test_size: float = 0.2,
    stratify: bool = True,
    drop_zero_targets: bool = False,
    time_column: Optional[str] = None,
    sequence_length: int = 20,
    prediction_horizon: int = 1,
    time_based_split: bool = True,
    progress_cb: Optional[callable] = None,
) -> Dataset:
    """将原始 DataFrame 处理为 Dataset。

    流程：数值填充 -> 分类编码 -> 目标编码 -> 分割 -> 标准化。
    """
    if progress_cb:
        progress_cb(0.1, "准备特征与目标变量...")

    df = df.copy()
    feat_cols = [c for c in feature_columns if c != time_column]
    X = df[feat_cols].copy()
    y = df[target_columns].copy()
    if isinstance(y, pd.Series):
        y = y.to_frame()
    target_columns = list(target_columns)

    # 时间列取值（与 X/y 同步过滤，保证索引对齐）
    time_series_vals = None
    if time_column and time_column in df.columns:
        time_series_vals = df[time_column]

    # 目标值过滤：NaN/Inf 无条件剔除（监督学习无法处理），drop_zero 时再剔除 0
    valid_mask = _valid_target_mask(y)
    if drop_zero_targets:
        zero_mask = ~((y == 0).any(axis=1) | y.isnull().any(axis=1)).to_numpy()
        valid_mask &= zero_mask
    dropped = int((~valid_mask).sum())
    if not valid_mask.any():
        raise ValueError(
            "目标变量经清洗后无有效样本：请检查目标列是否全为 NaN / 空值 / 0。")
    X, y = X[valid_mask], y[valid_mask]
    if time_series_vals is not None:
        time_series_vals = time_series_vals.loc[X.index]

    # 特征缺失值处理
    X = _fill_nulls(X)

    # 分类列识别
    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    for col in list(cat_cols):
        nun = X[col].nunique()
        if nun > 50:  # 超高基数转为数值频率编码
            freq = X[col].map(X[col].value_counts())
            X[col] = freq.astype(float)
            cat_cols.remove(col)
    num_cols = [c for c in X.columns if c not in cat_cols]

    if progress_cb:
        progress_cb(0.3, "编码分类特征与目标变量...")

    # 时间特征（基于已过滤的行）
    if time_series_vals is not None and not pd.api.types.is_numeric_dtype(time_series_vals):
        try:
            dt = pd.to_datetime(time_series_vals, errors="coerce")
            time_feats = pd.DataFrame({
                "year": dt.dt.year, "month": dt.dt.month, "day": dt.dt.day,
                "hour": dt.dt.hour, "day_of_week": dt.dt.dayofweek,
                "is_weekend": dt.dt.dayofweek.isin([5, 6]).astype(int),
            })
            X = pd.concat([X, time_feats.fillna(0)], axis=1)
        except Exception:
            pass

    # 分类特征取值（预测页下拉候选，随模型一起持久化）
    categorical_values = {}
    for col in cat_cols:
        if col in X.columns:
            vals = [str(v) for v in X[col].dropna().unique().tolist()
                    if str(v) != "missing"]
            if vals:
                categorical_values[col] = vals[:200]

    # 分类特征 one-hot 编码（对齐训练特征列，预测时按此列表 reindex）
    cat_cols = [c for c in cat_cols if c in X.columns]
    if cat_cols:
        X = pd.get_dummies(X, columns=cat_cols, drop_first=True)
    processed_feature_names = [str(c) for c in X.columns]
    X = X.astype(float)

    # 目标编码
    label_encoder, y_scaler = None, None
    if task_type == TASK_CLASSIFICATION:
        y_raw = y.iloc[:, 0] if isinstance(y, pd.DataFrame) and y.shape[1] == 1 else y
        label_encoder = LabelEncoder()
        y_enc = label_encoder.fit_transform(y_raw.astype(str))
        class_names = [str(c) for c in label_encoder.classes_]
        n_classes = len(class_names)
        if n_classes < 2:
            raise ValueError(
                f"目标变量只有 1 个类别（{class_names[0]}），分类任务至少需要 2 个不同取值。"
                "请更换目标列，或将该列的任务类型改为「回归」。")
        y_arr = y_enc.reshape(-1, 1).astype(np.float32)
    else:
        # 回归：单目标取 1 列，多目标保留全部列（按列分别标准化）
        if isinstance(y, pd.DataFrame) and y.shape[1] == 1:
            y_raw = y.iloc[:, 0]
        else:
            y_raw = y
        if isinstance(y_raw, pd.Series):
            y_2d = y_raw.values.reshape(-1, 1)
        else:
            y_2d = y_raw.values.astype(float)
        y_2d = y_2d.astype(float)
        y_scaler = StandardScaler()
        y_arr = y_scaler.fit_transform(y_2d)
        class_names = [str(c) for c in (target_columns if target_columns else ["target"])]
        n_classes = 1

    if progress_cb:
        progress_cb(0.5, "分割训练/测试集...")

    # 时间序列滑动窗口
    is_ts = time_series_vals is not None
    if is_ts:
        if pd.api.types.is_numeric_dtype(time_series_vals):
            order = np.argsort(time_series_vals.values.astype(float))
        else:
            order = np.argsort(
                pd.to_datetime(time_series_vals).values.astype("datetime64[ns]").astype(np.int64))
        X_sorted = X.values.astype(float)[order]
        y_sorted = y_arr[order]
        combined = np.hstack((X_sorted, y_sorted))
        Xw, yw = create_sliding_window(combined, sequence_length, prediction_horizon)
        Xw_feat = Xw[:, :, :X_sorted.shape[1]]
        yw_tgt = Xw[:, -1, X_sorted.shape[1]:]
        if time_based_split:
            split = int(len(Xw) * (1 - test_size))
            X_train, X_test = Xw_feat[:split], Xw_feat[split:]
            y_train, y_test = yw_tgt[:split], yw_tgt[split:]
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                Xw_feat, yw_tgt, test_size=test_size, random_state=SEED)
        scaler = RobustScaler()
        X_train_2d = X_train.reshape(-1, X_sorted.shape[1])
        X_test_2d = X_test.reshape(-1, X_sorted.shape[1])
        X_train = scaler.fit_transform(X_train_2d).reshape(X_train.shape)
        X_test = scaler.transform(X_test_2d).reshape(X_test.shape)
        # 常量特征可能导致 RobustScaler 产生 NaN/Inf，统一替换为 0
        X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
        X_test = np.nan_to_num(X_test, nan=0.0, posinf=0.0, neginf=0.0)
        ds_ts = True
    else:
        X_values = X.values.astype(float)
        strat = y_arr.ravel() if (task_type == TASK_CLASSIFICATION and stratify) else None
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X_values, y_arr, test_size=test_size, random_state=SEED, stratify=strat)
        except ValueError:
            X_train, X_test, y_train, y_test = train_test_split(
                X_values, y_arr, test_size=test_size, random_state=SEED)
        scaler = RobustScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
        # 常量特征可能导致 RobustScaler 产生 NaN/Inf，统一替换为 0
        X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
        X_test = np.nan_to_num(X_test, nan=0.0, posinf=0.0, neginf=0.0)
        ds_ts = False

    if progress_cb:
        progress_cb(0.9, "生成数据集...")

    summary = (
        f"样本数 {len(df)} | 特征 {X.shape[1]} | "
        f"训练集 {len(X_train)} / 测试集 {len(X_test)} | "
        f"{'时间序列(窗口 ' + str(sequence_length) + ')' if ds_ts else '表格数据'}"
        + (f" | 剔除无效目标行 {dropped}" if dropped else "")
    )

    ds = Dataset(
        X_train=X_train.astype(np.float32),
        X_test=X_test.astype(np.float32),
        y_train=np.asarray(y_train, dtype=np.float32),
        y_test=np.asarray(y_test, dtype=np.float32),
        feature_columns=feat_cols,
        target_columns=target_columns,
        processed_feature_names=processed_feature_names,
        categorical_columns=cat_cols,
        task_type=task_type,
        n_classes=n_classes,
        class_names=class_names,
        n_samples=len(df),
        scaler=scaler,
        y_scaler=y_scaler,
        label_encoder=label_encoder,
        is_time_series=ds_ts,
        sequence_length=sequence_length if ds_ts else 1,
        prediction_horizon=prediction_horizon if ds_ts else 1,
        time_column=time_column if ds_ts else None,
        summary=summary,
        categorical_values=categorical_values,
        dropped_rows=dropped,
    )
    return ds


def create_sliding_window(data: np.ndarray, window_size: int, horizon: int = 1):
    """构建滑动窗口样本序列。"""
    X, y = [], []
    n = len(data)
    for i in range(n - window_size - horizon + 1):
        X.append(data[i:i + window_size, :])
        y.append(data[i + window_size:i + window_size + horizon, :])
    return np.array(X), np.squeeze(np.array(y))
