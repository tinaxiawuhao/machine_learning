"""模型预测页：手动输入 / 批量上传。"""
from __future__ import annotations

import io

import pandas as pd
import streamlit as st

from core.config import TASK_CLASSIFICATION
from core.data import load_dataframe
from core.prediction import predict_fitted
from core.storage import load_saved_model
from ui.components import require_dataset
from ui.styles import hero


def _pick_model():
    """返回 (FittedModel, Dataset, source_label)。会话模型按当前路线过滤。"""
    from ui.components import workflow_filtered_models
    fitted = workflow_filtered_models()
    saved = st.session_state.get("saved_models", [])

    if not fitted and not saved:
        st.warning("暂无模型。请先在「训练」/「深度训练」页训练模型，或从「模型库」加载。")
        return None, None, None

    src = st.radio("模型来源", ["会话中已训练", "模型库（持久化）"], horizontal=True)
    if src == "会话中已训练" and fitted:
        names = list(fitted.keys())
        sel = st.selectbox("选择模型", names)
        return fitted[sel], st.session_state.dataset, sel

    if src == "模型库（持久化）" and saved:
        sm_names = [f"{s.name} ({s.model_name})" for s in saved]
        sel_sm = st.selectbox("选择已保存模型", sm_names)
        sm = saved[sm_names.index(sel_sm)]
        fm, ds, _, _ = load_saved_model(sm)
        return fm, ds, sm.name

    st.info("当前来源无可用模型。")
    return None, None, None


def render():
    

    fm, ds, src_label = _pick_model()
    if fm is None or ds is None:
        return

    st.caption(f"模型: `{src_label}` | 任务: {'分类' if fm.task_type == TASK_CLASSIFICATION else '回归'} | 特征: {len(ds.feature_columns)} 个")

    tab1, tab2 = st.tabs(["✍️ 手动输入", "📄 批量预测"])

    # ---------------- 手动输入 ----------------
    with tab1:
        st.markdown("根据模型训练时的特征自动生成输入表单。")
        with st.form("manual_pred"):
            input_data = {}
            for col in ds.feature_columns:
                if col in ds.categorical_columns:
                    input_data[col] = st.selectbox(
                        f"选择 {col}", [""] + list(df_unique(ds, col)), key=f"mp_{col}")
                else:
                    input_data[col] = st.number_input(
                        f"输入 {col}", value=0.0, key=f"mp_num_{col}")
            submitted = st.form_submit_button("🔮 预测", type="primary")

        if submitted:
            df_in = pd.DataFrame([{k: (None if v == "" else v) for k, v in input_data.items()}])
            try:
                result = predict_fitted(fm, ds, df_in)
                st.markdown("#### 预测结果")
                st.dataframe(result, width='stretch', hide_index=True)
                st.session_state["_last_pred"] = result
            except Exception as e:
                st.error(f"预测失败: {e}")

    # ---------------- 批量预测 ----------------
    with tab2:
        up = st.file_uploader("上传 CSV / Excel 文件（需包含全部特征列）",
                              type=["csv", "xlsx", "xls"])
        if up is not None:
            try:
                df = load_dataframe(up)
            except Exception as e:
                st.error(str(e))
                return
            st.write("上传数据预览：")
            st.dataframe(df.head(10), width='stretch')
            missing = [c for c in ds.feature_columns if c not in df.columns]
            if missing:
                st.error(f"缺少特征列: {', '.join(missing)}")
            elif st.button("🚀 批量预测", type="primary"):
                result = predict_fitted(fm, ds, df)
                st.markdown("#### 批量预测结果")
                st.dataframe(result, width='stretch')
                st.session_state["_last_pred"] = result
                # 下载
                csv = result.to_csv(index=False).encode("utf-8-sig")
                st.download_button("⬇️ 下载 CSV", csv,
                                   file_name="prediction_result.csv", mime="text/csv")
                buf = io.BytesIO()
                with pd.ExcelWriter(buf, engine="openpyxl") as w:
                    result.to_excel(w, index=False, sheet_name="预测结果")
                st.download_button("⬇️ 下载 Excel", buf.getvalue(),
                                   file_name="prediction_result.xlsx",
                                   mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    if st.session_state.get("_last_pred") is not None:
        st.markdown("---")
        if st.button("清除最近结果"):
            st.session_state["_last_pred"] = None
            st.rerun()


def df_unique(ds, col):
    """从已有数据中取类别候选值；持久化模型回退到保存时的取值。"""
    s = st.session_state.get("df")
    if s is not None and col in s.columns:
        return list(s[col].dropna().unique())[:50]
    vals = getattr(ds, "categorical_values", {}).get(col)
    return list(vals) if vals else []
