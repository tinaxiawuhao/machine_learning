"""模型解释页：特征重要性 / SHAP。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
from ui.styles import hero

from core.config import TASK_CLASSIFICATION
from core.explanation import (feature_importance, prediction_explanation_fig,
                              shap_summary_fig, shap_values)
from ui.components import require_dataset


def render():
    

    if not require_dataset():
        return
    ds = st.session_state.dataset
    from ui.components import workflow_filtered_models
    fitted = workflow_filtered_models()
    if not fitted:
        st.warning("请先在「训练」/「深度训练」页训练一个对应路线的模型。")
        return

    names = list(fitted.keys())
    sel = st.selectbox("选择模型", names,
                       index=names.index(st.session_state.active_fitted) if st.session_state.active_fitted in names else 0)
    fm = fitted[sel]

    tab1, tab2 = st.tabs(["📊 特征重要性", "🧠 SHAP 值"])

    with tab1:
        with st.spinner("计算特征重要性..."):
            try:
                imp, fnames = feature_importance(fm.model, ds)
                if imp is not None:
                    from core.evaluation import feature_importance_fig
                    st.plotly_chart(feature_importance_fig(imp, fnames),
                                    width='stretch')
                    df_imp = pd.DataFrame(
                        {"特征": fnames[:len(imp)], "重要性": np.abs(imp)}
                    ).sort_values("重要性", ascending=False)
                    st.dataframe(df_imp.round(4), width='stretch',
                                 hide_index=True)
                else:
                    st.info("该模型无法计算特征重要性。")
            except Exception as e:
                st.error(f"计算失败: {e}")

    with tab2:
        st.caption("SHAP 值反映每个特征对预测结果的贡献方向与强度（若 shap 库不可用将自动降级）。")
        with st.spinner("计算 SHAP 值（可能需要一点时间）..."):
            try:
                shaps, fnames = shap_values(fm.model, ds)
                if shaps is None:
                    st.warning("SHAP 计算不可用：请安装 `shap` 库（pip install shap）。")
                else:
                    fig = shap_summary_fig(shaps, fnames)
                    if fig is not None:
                        st.plotly_chart(fig, width='stretch')

                    st.markdown("#### 单个样本解释")
                    if len(shaps) > 0:
                        sample_idx = st.slider("样本序号", 1, min(int(len(shaps)), 200), 1)
                        fig2 = prediction_explanation_fig(shaps, fnames, sample_idx - 1)
                        if fig2 is not None:
                            st.plotly_chart(fig2, width='stretch')
            except Exception as e:
                st.error(f"SHAP 计算失败: {e}")
