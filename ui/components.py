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
