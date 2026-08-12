"""数据准备页：上传、清洗、列选择、分割。"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from core.config import TASK_CLASSIFICATION, TASK_LABELS, TASK_REGRESSION
from core.data import clean_dataframe, load_dataframe, prepare_dataset
from ui.styles import hero


def render():
    

    # ---------- 上传 ----------
    up_col, cfg_col = st.columns([1, 1], gap="large")
    with up_col:
        uploaded = st.file_uploader("上传数据集 (CSV / Excel)", type=["csv", "xlsx", "xls"])
        if uploaded is not None and st.session_state.get("_loaded_file") != uploaded.name:
            try:
                df = load_dataframe(uploaded)
                st.session_state.df = clean_dataframe(df)
                st.session_state.dataset = None
                st.session_state.fitted_models = {}
                st.session_state["_loaded_file"] = uploaded.name
                st.success(f"✅ 已加载「{uploaded.name}」：{df.shape[0]} 行 × {df.shape[1]} 列")
            except Exception as e:
                st.error(f"读取失败: {e}")

    if st.session_state.df is None:
        with cfg_col:
            st.markdown("""
<div class="callout">
  <span class="icon">1</span>
  <div>
    <h5>等待上传数据集</h5>
    <p>上传 CSV / Excel 文件后，即可进行目标列、特征列选择与预处理配置。</p>
  </div>
</div>
""", unsafe_allow_html=True)
        return

    df = st.session_state.df

    # ---------- 预览 ----------
    with st.expander("🔍 数据预览", expanded=False):
        st.dataframe(df.head(100), width='stretch')
        st.caption(f"共 {len(df)} 行")

    c1, c2 = st.columns(2)
    with c1:
        target_cols = st.multiselect("🎯 选择目标变量 (Y)", df.columns.tolist(),
                                     default=st.session_state.get("_target", [])[:1],
                                     key="target_sel",
                                     help="分类任务请只选 1 个目标列")
    with c2:
        task_options = [TASK_LABELS[TASK_CLASSIFICATION], TASK_LABELS[TASK_REGRESSION]]
        force_reg = len(target_cols) > 1
        prev_task = st.session_state.get("_task")
        idx = 1 if (force_reg or prev_task == TASK_REGRESSION) else 0
        task_label = st.radio("🎛️ 任务类型", task_options, horizontal=True,
                              index=idx, disabled=force_reg,
                              key="task_radio")
        if force_reg:
            task_label = TASK_LABELS[TASK_REGRESSION]

    task_type = TASK_CLASSIFICATION if TASK_LABELS[TASK_CLASSIFICATION] in task_label else TASK_REGRESSION

    # 特征列选择
    avail_feat = [c for c in df.columns if c not in target_cols]
    default_feat = [c for c in avail_feat if c not in st.session_state.get("_target", [])]
    feat_cols = st.multiselect("🧬 选择特征变量 (X)", avail_feat,
                               default=default_feat if default_feat else avail_feat,
                               key="feat_sel")

    # ---------- 预处理配置 ----------
    with st.expander("⚙️ 预处理与分割设置", expanded=True):
        c1, c2 = st.columns(2)
        test_size = c1.slider("测试集比例", 0.1, 0.5, 0.2, 0.05)
        drop_zero = c2.checkbox("过滤目标为 0 或空值的行", value=False)

        time_options = ["无（表格数据）"] + df.columns.tolist()
        time_col = st.selectbox("⏰ 时间列（选择后启用时间序列建模）", time_options,
                                index=0)
        is_ts = time_col != "无（表格数据）"
        if is_ts:
            sc1, sc2, sc3 = st.columns(3)
            seq_len = sc1.slider("序列长度（滑动窗口）", 3, 100, 20)
            horizon = sc2.slider("预测步数", 1, 10, 1)
            time_split = sc3.checkbox("按时间顺序分割", value=True)
        else:
            seq_len, horizon, time_split = 20, 1, True

    st.session_state["_target"] = target_cols
    st.session_state["_task"] = task_type

    if st.button("🚀 生成数据集", type="primary", width='stretch'):
        if not feat_cols or not target_cols:
            st.error("请至少选择一个特征和一个目标变量。")
            return
        try:
            progress = st.progress(0)
            text = st.empty()
            def cb(done, msg):
                progress.progress(min(done, 1.0))
                text.text(msg)
            ds = prepare_dataset(
                df, feat_cols, target_cols, task_type,
                test_size=test_size,
                drop_zero_targets=drop_zero,
                time_column=time_col if is_ts else None,
                sequence_length=seq_len,
                prediction_horizon=horizon,
                time_based_split=time_split,
                progress_cb=cb,
            )
            st.session_state.dataset = ds
            # 数据集已变更，旧模型/排行榜/采纳参数不再适用
            st.session_state.fitted_models = {}
            st.session_state.active_fitted = None
            st.session_state.leaderboard = None
            st.session_state.explore_errors = []
            st.session_state.pop("adopted_model", None)
            st.session_state.pop("adopted_params", None)
            progress.progress(1.0)
            text.text("✅ 数据处理完成")
            st.rerun()
        except Exception as e:
            st.error(f"处理失败: {e}")

    # ---------- 当前数据集摘要 ----------
    if st.session_state.dataset is not None:
        ds = st.session_state.dataset
        st.markdown("---")
        st.markdown("### ✅ 数据集已就绪")
        cc = st.columns(5)
        cc[0].metric("样本数", f"{ds.n_samples:,}")
        cc[1].metric("训练集", f"{ds.X_train.shape[0]:,}")
        cc[2].metric("测试集", f"{ds.X_test.shape[0]:,}")
        cc[3].metric("特征维度", ds.input_size)
        cc[4].metric("任务", "分类" if ds.task_type == TASK_CLASSIFICATION else "回归")

        if ds.task_type == TASK_CLASSIFICATION:
            st.caption(f"类别：{ds.n_classes} 个 —— {', '.join(str(c) for c in ds.class_names)}")
        else:
            st.caption(f"目标列：{', '.join(ds.target_columns)}")
        if ds.categorical_columns:
            st.caption(f"分类特征（已自动编码）：{', '.join(ds.categorical_columns)}")
        if getattr(ds, "dropped_rows", 0):
            st.warning(f"已自动剔除 {ds.dropped_rows} 行目标值为空/非法的样本（监督学习无法处理）。")
