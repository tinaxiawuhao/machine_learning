"""首页：仪表盘。"""
from __future__ import annotations

import streamlit as st

from core.config import APP_NAME, APP_SUBTITLE
from ui.components import render_framework_badges
from ui.styles import hero, section_title

_STEPS = [
    ("01", "上传数据", "CSV / Excel，自动清洗与类别编码"),
    ("02", "AutoML 探索", "一键批量训练，自动生成模型排行榜"),
    ("03", "训练与评估", "可视化调参，多指标与图表评估"),
    ("04", "预测与导出", "批量预测，导出模型 / ONNX / JSON"),
]


def _render_steps():
    cards = "".join(
        f'<div class="step-card"><span class="num">{num}</span>'
        f"<h4>{title}</h4><p>{desc}</p></div>"
        for num, title, desc in _STEPS
    )
    st.markdown(f'<div class="steps">{cards}</div>', unsafe_allow_html=True)


def render():
    hero(APP_NAME, f"{APP_SUBTITLE} · 一站式 数据 → 建模 → 评估 → 部署",
         kicker="MACHINE LEARNING STUDIO")

    section_title("快速上手", "从数据到模型部署，只需四个步骤")
    _render_steps()

    st.markdown("---")
    section_title("支持的机器学习框架",
                  "未安装的框架对应模型会自动隐藏，不影响其它功能")
    render_framework_badges()

    st.markdown("""
- **梯度提升树**：XGBoost、LightGBM、CatBoost —— 表格数据性能标杆，支持早停与原生特征重要性
- **经典机器学习**：scikit-learn 全系（线性、SVM、KNN、朴素贝叶斯、随机森林、梯度提升等）
- **深度学习**：PyTorch（MLP / LSTM / Transformer）
- **AutoML**：一键批量探索多模型，自动生成排行榜
- **模型解释**：特征重要性、SHAP 值、置换重要性
- **模型导出**：Pickle / Joblib、ONNX、预处理配置 JSON，支持 Python / Java 集成
""")

    st.markdown("---")
    if st.session_state.dataset is not None:
        ds = st.session_state.dataset
        section_title("当前数据集")
        cc = st.columns(4)
        cc[0].metric("样本数", f"{ds.n_samples:,}")
        cc[1].metric("特征数", ds.input_size)
        cc[2].metric("任务类型", "分类" if ds.task_type == "classification" else "回归")
        cc[3].metric("类别/目标", ds.n_classes if ds.task_type == "classification" else len(ds.target_columns))
        st.caption(ds.summary)

    if st.session_state.fitted_models:
        section_title("本次会话已训练模型")
        for name in st.session_state.fitted_models:
            st.write(f"- **{name}**")
