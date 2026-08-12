"""模型评估页。"""
from __future__ import annotations

import numpy as np
import streamlit as st
from ui.styles import hero

from core.config import TASK_CLASSIFICATION, TASK_REGRESSION
from core.evaluation import (classification_report_fig, confusion_matrix_fig,
                             evaluate_model, loss_history_fig, pr_curve_fig,
                             residual_fig, roc_curve_fig)
from core.storage import load_saved_model, list_saved_models, save_model
from ui.components import require_dataset


def _render_classification(res):
    m = res.metrics
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("准确率（Accuracy）", f"{m.get('accuracy', 0):.4f}")
    c2.metric("平衡准确率（Balanced Acc）", f"{m.get('balanced_accuracy', 0):.4f}")
    c3.metric("F1（宏平均 Macro）", f"{m.get('f1_macro', 0):.4f}")
    c4.metric("F1（加权平均 Weighted）", f"{m.get('f1_weighted', 0):.4f}")
    if m.get("roc_auc") is not None:
        c5.metric("ROC AUC（曲线下面积）", f"{m['roc_auc']:.4f}")
    else:
        c5.metric("类别数（Class Count）", len(res.class_names))

    tabs = st.tabs(["混淆矩阵", "分类报告", "ROC 曲线", "PR 曲线", "训练损失"])
    with tabs[0]:
        st.plotly_chart(confusion_matrix_fig(m["cm"], res.class_names),
                        width='stretch')
    with tabs[1]:
        if res.report_df is not None:
            st.dataframe(res.report_df.round(4), width='stretch',
                         hide_index=True)
            st.plotly_chart(classification_report_fig(res.report_df),
                            width='stretch')
    with tabs[2]:
        fig = roc_curve_fig(res.y_true, res.y_proba)
        if fig is not None:
            st.plotly_chart(fig, width='stretch')
        else:
            st.info("该模型不提供预测概率，无法绘制 ROC 曲线。")
    with tabs[3]:
        fig = pr_curve_fig(res.y_true, res.y_proba)
        if fig is not None:
            st.plotly_chart(fig, width='stretch')
        else:
            st.info("该模型不提供预测概率，无法绘制 PR 曲线。")
    with tabs[4]:
        if res.loss_history:
            st.plotly_chart(loss_history_fig(res.loss_history), width='stretch')
        else:
            st.info("无训练损失记录。")


def _render_regression(res):
    m = res.metrics
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("R²（决定系数）", f"{m.get('r2', 0):.4f}")
    c2.metric("调整 R²（调整决定系数）", f"{m.get('adjusted_r2', 0):.4f}")
    c3.metric("RMSE（均方根误差）", f"{m.get('rmse', 0):.4f}")
    c4.metric("MAE（平均绝对误差）", f"{m.get('mae', 0):.4f}")
    c5.metric("MSE（均方误差）", f"{m.get('mse', 0):.4f}")
    if m.get("mape") is not None:
        st.metric("MAPE（平均绝对百分比误差）", f"{m['mape']:.2f}%")

    tabs = st.tabs(["回归诊断图", "训练损失"])
    with tabs[0]:
        st.plotly_chart(residual_fig(res.y_true, res.y_pred), width='stretch')
    with tabs[1]:
        if res.loss_history:
            st.plotly_chart(loss_history_fig(res.loss_history), width='stretch')
        else:
            st.info("无训练损失记录。")


def render():
    

    if not require_dataset():
        return
    ds = st.session_state.dataset

    # 来源：会话已训练模型（按当前路线过滤） or 持久化模型
    from ui.components import workflow_filtered_models
    fitted = workflow_filtered_models()
    saved_models = st.session_state.get("saved_models", [])
    if not fitted and not saved_models:
        st.warning("请先在「训练」/「深度训练」页训练一个模型，或在「模型库」加载一个模型。")
        return

    src = st.radio("模型来源", ["会话中已训练", "模型库（持久化）"], horizontal=True)
    fm = None
    if src == "会话中已训练" and fitted:
        names = list(fitted.keys())
        sel = st.selectbox("选择模型", names,
                           index=names.index(st.session_state.active_fitted) if st.session_state.active_fitted in names else 0)
        fm = fitted[sel]
    elif src == "模型库（持久化）" and saved_models:
        sm_names = [f"{s.name} ({s.model_name})" for s in saved_models]
        sel_sm = st.selectbox("选择已保存模型", sm_names)
        sm = saved_models[sm_names.index(sel_sm)]
        try:
            fm, ds_loaded, metrics, _ = load_saved_model(sm)
            ds = ds_loaded  # 用保存时的数据集元数据
        except Exception as e:
            st.error(f"模型加载失败：{e}")
            st.warning("该模型可能由不同环境/版本（如 Docker GPU 版与本地 CPU 版）保存，"
                       "或文件已损坏，无法在当前环境解析。可到「模型库」页删除。")
            fm = None

    if fm is None:
        st.info("当前来源无可评估模型。")
        return

    st.markdown(f"**评估模型**: `{fm.label}`  |  框架: {fm.framework}  |  任务: {'分类' if fm.task_type == TASK_CLASSIFICATION else '回归'}")
    try:
        res = evaluate_model(fm.model, ds)
        if fm.task_type == TASK_CLASSIFICATION:
            _render_classification(res)
        else:
            _render_regression(res)

        st.markdown("---")
        if st.button("💾 保存该模型到模型库", type="primary"):
            sm = save_model(fm, ds, custom_name=fm.label, metrics=res.metrics)
            st.session_state.saved_models = list_saved_models()
            st.success(f"已保存为 {sm.name}")
    except Exception as e:
        st.error(f"评估失败: {e}")
