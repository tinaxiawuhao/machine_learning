"""ML Studio —— 现代化低代码机器学习平台（Streamlit 主入口）。

运行方式：
    streamlit run app.py
"""
from __future__ import annotations

import os
import sys

import streamlit as st

# 将项目根目录加入路径（保证从任意位置启动均可导入 core/ui）
ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core.config import APP_NAME, APP_SUBTITLE, framework_available
from core.storage import list_saved_models
from ui.components import init_state
from ui.styles import inject_css

PAGES = {
    "首页": "ui.pages.home",
    "数据准备": "ui.pages.data_page",
    "AutoML": "ui.pages.automl_page",
    "训练": "ui.pages.train_page",
    "深度训练": "ui.pages.dl_train_page",
    "评估": "ui.pages.evaluate_page",
    "预测": "ui.pages.predict_page",
    "解释": "ui.pages.explain_page",
    "模型库": "ui.pages.models_page",
}

# 侧边栏导航：「训练」为树模型建模工作流，「深度训练」为 PyTorch 专用
NAV_ITEMS = ["首页", "训练", "深度训练", "预测", "模型库"]

# 建模工作流（两条路线共用 数据准备 / 评估 / 解释 步骤）
TREE_WORKFLOW = ["数据准备", "AutoML", "训练", "评估", "解释"]
DL_WORKFLOW = ["数据准备", "深度训练", "评估", "解释"]


def _current_workflow() -> list:
    """当前建模工作流步骤（由会话状态 workflow 决定）。"""
    return DL_WORKFLOW if st.session_state.get("workflow") == "dl" else TREE_WORKFLOW


# ---- 导航回调：在脚本执行前切换页面，避免旧页面被重算一次 ----
def _navigate_to(page: str):
    st.session_state.page = page


def _nav_train():
    st.session_state.workflow = "tree"
    st.session_state.page = ("训练" if st.session_state.dataset is not None
                             else TREE_WORKFLOW[0])


def _nav_deep_train():
    st.session_state.workflow = "dl"
    st.session_state.page = ("深度训练" if st.session_state.dataset is not None
                             else DL_WORKFLOW[0])


def _render_page(page_name: str):
    mod = __import__(PAGES[page_name], fromlist=["render"])
    mod.render()


def _render_stepper(steps: list, idx: int):
    items = []
    for i, s in enumerate(steps):
        cls = "step-item active" if i == idx else ("step-item done" if i < idx else "step-item")
        items.append(f'<span class="{cls}"><span class="step-num">{i + 1}</span>{s}</span>')
        if i < len(steps) - 1:
            items.append('<span class="step-arrow">›</span>')
    st.markdown(f'<div class="stepper">{"".join(items)}</div>', unsafe_allow_html=True)


def _render_step_nav(idx: int, steps: list):
    """工作流底部：上一步 / 下一步（on_click 跳页，避免旧页面重算）。"""
    st.markdown("---")
    c1, c2, c3 = st.columns([1, 3, 1])
    with c1:
        if idx > 0:
            st.button("← 上一步", key="wf_prev", width='stretch',
                      on_click=_navigate_to, args=(steps[idx - 1],))
    with c3:
        if idx < len(steps) - 1:
            st.button("下一步 →", key="wf_next", type="primary", width='stretch',
                      on_click=_navigate_to, args=(steps[idx + 1],))
        else:
            st.button("完成", key="wf_done", type="primary", width='stretch',
                      on_click=_navigate_to, args=("首页",))


def _render_workflow(steps: list):
    idx = steps.index(st.session_state.page)
    _render_stepper(steps, idx)
    _render_page(st.session_state.page)
    _render_step_nav(idx, steps)


def _sidebar():
    with st.sidebar:
        st.markdown(f"""
<div class="mc-logo">
  <div class="name">{APP_NAME}</div>
  <div class="sub">{APP_SUBTITLE}</div>
</div>
""", unsafe_allow_html=True)

        st.markdown("#### 功能导航")
        for name in NAV_ITEMS:
            if name == "训练":
                active = (st.session_state.get("workflow") != "dl"
                          and st.session_state.page in TREE_WORKFLOW)
                cb, cb_args = _nav_train, None
            elif name == "深度训练":
                active = (st.session_state.get("workflow") == "dl"
                          and st.session_state.page in DL_WORKFLOW)
                cb, cb_args = _nav_deep_train, None
            else:
                active = st.session_state.page == name
                cb, cb_args = _navigate_to, (name,)
            kind = "primary" if active else "secondary"
            st.button(name, key=f"nav_{name}", type=kind, width='stretch',
                      on_click=cb, args=cb_args)

        st.markdown("---")
        st.markdown("#### 框架状态")
        avail = framework_available()
        for fw, ok in avail.items():
            cls = "ok" if ok else "miss"
            tag = "可用" if ok else "未安装"
            st.markdown(
                f'<div class="fw-status {cls}"><span class="dot"></span>'
                f"{fw}<span class=\"tag\">{tag}</span></div>",
                unsafe_allow_html=True)

        # 状态摘要
        st.markdown("---")
        ds_ok = st.session_state.dataset is not None
        st.markdown(
            f'<div class="fw-status {"ok" if ds_ok else "miss"}"><span class="dot"></span>'
            f"数据集<span class=\"tag\">{'已就绪' if ds_ok else '未加载'}</span></div>",
            unsafe_allow_html=True)
        st.markdown(
            f'<div class="fw-status"><span class="dot" style="background:#718096"></span>'
            f"已训练模型<span class=\"tag\">{len(st.session_state.fitted_models)} 个</span></div>",
            unsafe_allow_html=True)
        st.markdown(
            f'<div class="fw-status"><span class="dot" style="background:#718096"></span>'
            f"模型库<span class=\"tag\">{len(st.session_state.saved_models)} 个</span></div>",
            unsafe_allow_html=True)

        if st.button("清空会话数据", key="reset_session", width='stretch',
                     help="清除当前加载的数据与本次会话训练的全部模型"):
            for k in list(st.session_state.keys()):
                del st.session_state[k]
            st.rerun()


def main():
    st.set_page_config(page_title=f"{APP_NAME} · 机器学习平台", layout="wide",
                       page_icon=":material/smart_toy:", initial_sidebar_state="expanded")
    inject_css()
    init_state()

    # 每次加载时刷新模型库列表
    if "saved_models" not in st.session_state:
        st.session_state.saved_models = list_saved_models()

    _sidebar()

    try:
        page_name = st.session_state.page
        steps = _current_workflow()
        if page_name in steps:
            _render_workflow(steps)
        else:
            _render_page(page_name)
    except Exception as e:
        st.error(f"页面渲染失败: {e}")
        import traceback
        st.code(traceback.format_exc(), language="text")


if __name__ == "__main__":
    main()
