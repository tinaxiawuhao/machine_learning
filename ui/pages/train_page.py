"""模型训练页：手动调参与训练。"""
from __future__ import annotations

import streamlit as st

from core.config import TASK_CLASSIFICATION
from core.models.registry import (COMMON_TRAIN_PARAMS, get_params_for_model,
                                  get_spec)
from core.training import train_model
from ui.components import require_dataset
from ui.styles import hero


def render_param(ps, params: dict, prefix: str = ""):
    """根据 ParamSpec 渲染一个参数控件，写回 params。"""
    key = f"{prefix}{ps.key}"
    label = ps.label
    if ps.ptype == "int":
        params[ps.key] = int(st.number_input(
            label, min_value=int(ps.min), max_value=int(ps.max),
            value=int(ps.default), step=int(ps.step), key=key,
            help=ps.help or None))
    elif ps.ptype == "float":
        params[ps.key] = float(st.number_input(
            label, min_value=float(ps.min), max_value=float(ps.max),
            value=float(ps.default), step=float(ps.step), key=key,
            help=ps.help or None, format="%.4f"))
    elif ps.ptype == "choice":
        params[ps.key] = st.selectbox(label, ps.choices,
                                      index=ps.choices.index(ps.default) if ps.default in ps.choices else 0,
                                      key=key, help=ps.help or None)
    elif ps.ptype == "bool":
        params[ps.key] = st.checkbox(label, value=bool(ps.default), key=key,
                                     help=ps.help or None)
    elif ps.ptype == "layers":
        raw = st.text_input(label, value=",".join(str(x) for x in ps.default),
                            key=key, help=ps.help or None)
        try:
            params[ps.key] = [int(x.strip()) for x in raw.split(",") if x.strip()]
        except Exception:
            params[ps.key] = ps.default


def render():
    

    if not require_dataset():
        return

    ds = st.session_state.dataset
    task_type = ds.task_type

    # 当前可用框架（过滤 Torch 缺失）
    from core.config import framework_available
    avail = framework_available()

    # ---------- 模型选择 ----------
    from core.models.registry import available_model_names
    names = available_model_names(task_type, include_dl=True)
    filtered = []
    for n in names:
        spec = get_spec(n)
        if spec.framework == "PyTorch" and not avail.get("PyTorch"):
            continue
        filtered.append(n)

    pre = st.session_state.get("active_fitted")
    default_idx = filtered.index(pre) if pre in filtered else 0

    c1, c2 = st.columns([2, 1])
    with c1:
        model_name = st.selectbox("选择模型", filtered, index=default_idx,
                                  help="AutoML 采纳的模型会默认选中")
    with c2:
        spec = get_spec(model_name)
        st.markdown(f"**框架**：{spec.framework}  \n**类型**：{spec.kind}")
        st.caption(spec.description)

    params = get_params_for_model(model_name, task_type)

    # 若刚从 AutoML 采纳，预填探索到的最佳参数
    if st.session_state.get("adopted_model") == model_name:
        adopted = st.session_state.get("adopted_params")
        if adopted:
            params.update(adopted)

    st.markdown("---")
    tab1, tab2, tab3 = st.tabs(["📐 模型参数", "⚙️ 训练设置", "ℹ️ 训练建议"])

    with tab1:
        st.markdown(f"#### {model_name} 超参数")
        for ps in spec.params:
            render_param(ps, params, prefix=f"{model_name}_")

    with tab2:
        st.markdown("#### 通用训练设置")
        cc = st.columns(2)
        with cc[0]:
            render_param(COMMON_TRAIN_PARAMS["epochs"], params, prefix="common_")
            if spec.kind == "dl":
                render_param(COMMON_TRAIN_PARAMS["batch_size"], params, prefix="common_")
                render_param(COMMON_TRAIN_PARAMS["lr"], params, prefix="common_")
        with cc[1]:
            if spec.kind == "dl":
                render_param(COMMON_TRAIN_PARAMS["weight_decay"], params, prefix="common_")
                render_param(COMMON_TRAIN_PARAMS["patience"], params, prefix="common_")
                render_param(COMMON_TRAIN_PARAMS["early_stopping"], params, prefix="common_")
            else:
                render_param(COMMON_TRAIN_PARAMS["early_stopping"], params, prefix="common_")
                st.caption("树模型将使用内部验证集自动早停，确定最佳迭代轮数。")

    with tab3:
        advice = {
            "tree": "**梯度提升/树模型**：优先调 `learning_rate` 与 `max_depth`，`n_estimators` 交给早停决定。数据量较大时优先 LightGBM。",
            "ensemble": "**集成模型**：主要调 `n_estimators` 与 `max_depth`，随机森林对超参数不敏感，先跑默认即可。",
            "linear": "**线性模型**：特征需标准化（本平台已自动处理），调正则化强度 `C/alpha`。",
            "svm": "**SVM**：对特征缩放敏感（已自动标准化），调 `C` 与核函数。",
            "knn": "**KNN**：调 `K` 邻居数，K 越小越容易过拟合。",
            "bayes": "**朴素贝叶斯**：假设特征独立，适合高维稀疏数据。",
            "dl": "**深度学习**：建议开早停；学习率从 1e-3 开始；数据量小时浅层网络更稳。",
        }
        st.markdown(advice.get(spec.kind, ""))

    st.markdown("---")
    c1, c2, c3 = st.columns([1, 1, 1])
    if c1.button("🚀 开始训练", type="primary", width='stretch'):
        try:
            progress = st.progress(0)
            text = st.empty()
            def cb(done, msg):
                progress.progress(min(done, 1.0))
                text.text(msg)
            fm = train_model(ds, model_name, params, progress_cb=cb)
            st.session_state.fitted_models[fm.label] = fm
            st.session_state.active_fitted = fm.label
            progress.progress(1.0)
            text.text("✅ 训练完成")
            st.rerun()
        except Exception as e:
            st.error(f"训练失败: {e}")

    # ---------- 已训练模型 ----------
    if st.session_state.fitted_models:
        st.markdown("---")
        st.markdown("### 🧠 本次会话已训练模型")
        names_ = list(st.session_state.fitted_models.keys())
        sel = st.selectbox("选择要评估的模型", names_, key="eval_model_sel")
        st.session_state.active_fitted = sel
        fm = st.session_state.fitted_models[sel]
        st.caption(f"框架: {fm.framework} | 耗时: {fm.fit_time:.2f}s | 任务: {fm.task_type}")
        if st.button("📊 前往评估", width='stretch'):
            st.session_state.page = "评估"
            st.rerun()
