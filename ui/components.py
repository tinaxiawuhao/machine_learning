"""共享状态与通用组件。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from core.config import framework_available


def init_state():
    """初始化全部 session 状态。"""
    defaults = {
        "page": "首页",
        "df": None,
        "dataset": None,
        "fitted_models": {},          # name -> FittedModel
        "active_fitted": None,        # 当前选中的已训练模型名
        "leaderboard": None,
        "explore_errors": [],
        "active_saved": None,         # 当前加载的持久化模型 id
        "automl_running": False,
        "_loaded_file": None,
        "_target": [],
        "_task": "classification",
        "workflow": "tree",              # 当前建模工作流：tree（训练）/ dl（深度训练）
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def framework_status() -> dict:
    """框架可用性，附带 UI 文案。"""
    avail = framework_available()
    return avail


def render_framework_badges():
    """框架可用性胶囊徽章（一行 HTML，无 Emoji 依赖）。"""
    avail = framework_available()
    chips = []
    for name, ok in avail.items():
        cls = "ok" if ok else "miss"
        status = "可用" if ok else "未安装"
        chips.append(
            f'<span class="fw-chip {cls}"><span class="dot"></span>'
            f'{name}<span class="status">{status}</span></span>'
        )
    st.markdown(f'<div class="fw-badges">{"".join(chips)}</div>',
                unsafe_allow_html=True)
    return avail


def get_dataset():
    return st.session_state.dataset


def require_dataset() -> bool:
    if st.session_state.dataset is None:
        st.warning("⚠️ 请先在「数据准备」页面上传数据并完成预处理。")
        return False
    return True


def run_name_choices() -> list[str]:
    return list(st.session_state.fitted_models.keys())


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


def gpu_banner() -> str:
    """GPU 可用性提示（供深度学习入口展示）。"""
    try:
        import torch
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            return f"🔥 已检测到 GPU：**{name}**，深度学习模型将自动使用 GPU 加速训练。"
        return "⚠️ 当前未检测到 GPU，将以 CPU 训练（速度较慢）。"
    except Exception:
        return None


def workflow_filtered_models() -> dict:
    """当前工作流对应的已训练模型（tree → 非深度学习；dl → 深度学习）。"""
    fitted = st.session_state.get("fitted_models", {})
    if st.session_state.get("workflow") == "dl":
        return {k: v for k, v in fitted.items() if getattr(v, "model_kind", "") == "dl"}
    return {k: v for k, v in fitted.items() if getattr(v, "model_kind", "") != "dl"}


def go_to(page: str):
    """on_click 跳页回调（脚本执行前切换，避免旧页面重算）。"""
    st.session_state.page = page


def render_fitted_models():
    """本次会话已训练模型列表 + 前往评估（训练页 / 深度训练页共用，按当前路线过滤）。"""
    fitted = workflow_filtered_models()
    if not fitted:
        return
    st.markdown("---")
    st.markdown("### 🧠 本次会话已训练模型")
    names_ = list(fitted.keys())
    active = st.session_state.get("active_fitted")
    idx = names_.index(active) if active in names_ else 0
    sel = st.selectbox("选择要评估的模型", names_, index=idx, key="eval_model_sel")
    st.session_state.active_fitted = sel
    fm = fitted[sel]
    st.caption(f"框架: {fm.framework} | 耗时: {fm.fit_time:.2f}s | 任务: {fm.task_type}")
    st.button("📊 前往评估", width='stretch', on_click=go_to, args=("评估",))
