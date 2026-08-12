"""现代科技风 UI 样式（参考 MateClaw 深蓝科技色系设计语言）。"""
from __future__ import annotations

import streamlit as st


def inject_css():
    st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

/* ========== 设计令牌（MateClaw 风格） ========== */
:root {
    --mc-primary: #1a6dff;
    --mc-primary-light: #4d94ff;
    --mc-primary-hover: #0052cc;
    --mc-primary-bg: rgba(26, 109, 255, 0.08);
    --mc-accent: #0077cc;
    --mc-bg: #f0f4f8;
    --mc-bg-elevated: #ffffff;
    --mc-bg-muted: #e2e8f0;
    --mc-border: #d1d9e0;
    --mc-border-light: #e2e8f0;
    --mc-text-primary: #1a2332;
    --mc-text-secondary: #4a5568;
    --mc-text-tertiary: #718096;
    --mc-shadow-soft: 0 4px 16px rgba(0, 0, 0, 0.08);
    --mc-shadow-medium: 0 8px 32px rgba(0, 0, 0, 0.12);
    --mc-radius: 14px;
    --mc-success: #059669;
    --mc-danger: #dc2626;
}

/* ========== 全局 ========== */
html, body, [class*="css"] {
    font-family: 'Inter', 'Segoe UI', 'PingFang SC', 'Microsoft YaHei', sans-serif;
}

.stApp {
    color: var(--mc-text-primary);
    background-color: var(--mc-bg);
    background-image:
        radial-gradient(circle at top left, rgba(26, 109, 255, 0.10), transparent 32%),
        radial-gradient(circle at bottom right, rgba(0, 119, 204, 0.08), transparent 28%);
}

/* 极简网格底纹 */
.stApp::before {
    content: '';
    position: fixed;
    inset: 0;
    pointer-events: none;
    background-image:
        linear-gradient(rgba(26, 109, 255, 0.025) 1px, transparent 1px),
        linear-gradient(90deg, rgba(26, 109, 255, 0.025) 1px, transparent 1px);
    background-size: 24px 24px;
}

/* ========== 顶栏 Hero（玻璃拟态） ========== */
.hero {
    position: relative;
    overflow: hidden;
    background: rgba(255, 255, 255, 0.92);
    backdrop-filter: blur(12px) saturate(1.1);
    border: 1px solid var(--mc-border-light);
    border-radius: 20px;
    padding: 26px 32px;
    margin-bottom: 22px;
    box-shadow: var(--mc-shadow-soft);
}
.hero::before {
    content: '';
    position: absolute;
    inset: 0;
    border-radius: inherit;
    background: radial-gradient(circle at top, rgba(26, 109, 255, 0.07), transparent 55%);
    pointer-events: none;
}
.hero .kicker {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 999px;
    background: var(--mc-primary-bg);
    border: 1px solid rgba(26, 109, 255, 0.18);
    color: var(--mc-primary);
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 10px;
}
.hero h1 {
    margin: 0;
    font-size: 1.9rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: var(--mc-text-primary);
}
.hero p {
    margin: 8px 0 0;
    color: var(--mc-text-secondary);
    font-size: 1rem;
    line-height: 1.6;
}

/* ========== 卡片 ========== */
.ml-card {
    background: var(--mc-bg-elevated);
    border: 1px solid var(--mc-border-light);
    border-radius: var(--mc-radius);
    padding: 20px 24px;
    box-shadow: var(--mc-shadow-soft);
    margin-bottom: 16px;
    transition: box-shadow 0.25s ease;
}
.ml-card:hover { box-shadow: var(--mc-shadow-medium); }
.ml-card h3 { margin: 0 0 8px; font-size: 1.02rem; font-weight: 700; color: var(--mc-text-primary); }
.ml-card .sub { color: var(--mc-text-tertiary); font-size: 0.88rem; }

/* ========== 指标卡片 ========== */
div[data-testid="stMetric"] {
    background: var(--mc-bg-elevated);
    border: 1px solid var(--mc-border-light);
    border-radius: var(--mc-radius);
    padding: 14px 18px;
    min-height: 96px;
    box-shadow: var(--mc-shadow-soft);
}
div[data-testid="stMetricLabel"] { color: var(--mc-text-secondary); font-weight: 600; font-size: 0.85rem; }
div[data-testid="stMetricValue"] { color: var(--mc-primary); font-weight: 800; }

/* ========== 分节标题 ========== */
.section-title {
    display: flex;
    align-items: center;
    gap: 12px;
    margin: 26px 0 14px;
}
.section-title::before {
    content: '';
    width: 4px;
    height: 22px;
    border-radius: 2px;
    background: linear-gradient(180deg, var(--mc-primary), var(--mc-accent));
    flex: none;
}
.section-title h2 {
    margin: 0;
    font-size: 1.22rem;
    font-weight: 800;
    letter-spacing: -0.01em;
    color: var(--mc-text-primary);
}
.section-title .desc {
    margin-top: 2px;
    color: var(--mc-text-tertiary);
    font-size: 0.86rem;
}

/* ========== 步骤卡片（快速上手） ========== */
.steps {
    display: flex;
    gap: 14px;
    margin: 4px 0 8px;
}
.step-card {
    flex: 1;
    min-width: 0;
    background: var(--mc-bg-elevated);
    border: 1px solid var(--mc-border-light);
    border-radius: var(--mc-radius);
    padding: 16px 16px 18px;
    box-shadow: var(--mc-shadow-soft);
    transition: box-shadow 0.25s ease, transform 0.25s ease;
}
.step-card:hover { box-shadow: var(--mc-shadow-medium); transform: translateY(-2px); }
.step-card .num {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 34px;
    height: 34px;
    border-radius: 10px;
    background: var(--mc-primary-bg);
    border: 1px solid rgba(26, 109, 255, 0.18);
    color: var(--mc-primary);
    font-weight: 800;
    font-size: 1rem;
    margin-bottom: 12px;
}
.step-card h4 { margin: 0 0 6px; font-size: 0.98rem; font-weight: 700; color: var(--mc-text-primary); }
.step-card p { margin: 0; font-size: 0.85rem; color: var(--mc-text-tertiary); line-height: 1.55; }

/* ========== 工作流步骤条 ========== */
.stepper {
    display: flex;
    align-items: center;
    gap: 2px;
    flex-wrap: wrap;
    background: var(--mc-bg-elevated);
    border: 1px solid var(--mc-border-light);
    border-radius: var(--mc-radius);
    padding: 10px 14px;
    margin: 0 0 18px;
    box-shadow: var(--mc-shadow-soft);
}
.step-item {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 6px 12px;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 600;
    color: var(--mc-text-tertiary);
    white-space: nowrap;
}
.step-item .step-num {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 20px;
    height: 20px;
    border-radius: 50%;
    background: var(--mc-bg-muted);
    color: var(--mc-text-secondary);
    font-size: 0.72rem;
    flex: none;
}
.step-item.done .step-num { background: rgba(5, 150, 105, 0.15); color: var(--mc-success); }
.step-item.active {
    background: var(--mc-primary-bg);
    color: var(--mc-primary);
}
.step-item.active .step-num { background: var(--mc-primary); color: #fff; }
.step-arrow { color: var(--mc-border); font-weight: 700; margin: 0 4px; }

/* ========== 框架徽章（胶囊） ========== */
.fw-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin: 6px 0 14px;
}
.fw-chip {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 8px 14px;
    border-radius: 999px;
    background: var(--mc-bg-elevated);
    border: 1px solid var(--mc-border-light);
    box-shadow: var(--mc-shadow-soft);
    font-weight: 600;
    font-size: 0.85rem;
    color: var(--mc-text-primary);
}
.fw-chip .dot { width: 8px; height: 8px; border-radius: 50%; flex: none; }
.fw-chip.ok .dot { background: var(--mc-success); box-shadow: 0 0 0 3px rgba(5, 150, 105, 0.15); }
.fw-chip.miss .dot { background: var(--mc-danger); box-shadow: 0 0 0 3px rgba(220, 38, 38, 0.12); }
.fw-chip .status { font-weight: 500; font-size: 0.76rem; color: var(--mc-text-tertiary); }
.fw-chip.miss { opacity: 0.8; }

/* ========== 侧边栏框架状态 ========== */
.fw-status {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 0.8rem;
    color: var(--mc-text-secondary);
    margin-bottom: 6px;
}
.fw-status .dot { width: 7px; height: 7px; border-radius: 50%; flex: none; }
.fw-status.ok .dot { background: var(--mc-success); }
.fw-status.miss .dot { background: var(--mc-danger); }
.fw-status .tag { margin-left: auto; color: var(--mc-text-tertiary); font-size: 0.72rem; }

/* ========== 按钮 ========== */
.stButton > button, .stDownloadButton > button {
    border-radius: 10px;
    font-weight: 600;
    border: 1px solid var(--mc-border-light);
    color: var(--mc-text-primary);
    transition: all .15s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    border-color: var(--mc-primary);
    color: var(--mc-primary);
    box-shadow: 0 2px 8px rgba(26, 109, 255, 0.15);
}
.stButton > button[kind="primary"] {
    background: var(--mc-primary);
    border: none;
    color: #fff;
}
.stButton > button[kind="primary"]:hover {
    background: var(--mc-primary-hover);
    color: #fff;
    box-shadow: 0 6px 16px rgba(26, 109, 255, 0.35);
    transform: translateY(-1px);
}

/* ========== 侧边栏 ========== */
section[data-testid="stSidebar"] {
    background: var(--mc-bg-elevated);
    border-right: 1px solid var(--mc-border-light);
}
section[data-testid="stSidebar"] .stButton { width: 100%; margin-bottom: 2px; }
section[data-testid="stSidebar"] .stButton > button {
    width: 100%;
    justify-content: flex-start;
    background: transparent;
    border: none;
    border-radius: 10px;
    padding: 9px 14px;
    font-weight: 500;
    color: var(--mc-text-secondary);
}
section[data-testid="stSidebar"] .stButton > button:hover {
    background: var(--mc-bg);
    color: var(--mc-primary);
    box-shadow: none;
    transform: none;
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: var(--mc-primary-bg);
    color: var(--mc-primary);
    font-weight: 600;
    border: 1px solid rgba(26, 109, 255, 0.2);
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
    background: var(--mc-primary-bg);
    color: var(--mc-primary);
}
section[data-testid="stSidebar"] h3, section[data-testid="stSidebar"] h4 {
    color: var(--mc-text-primary);
    font-size: 0.95rem;
    font-weight: 700;
    margin: 18px 0 10px;
    letter-spacing: 0.02em;
}

/* 侧边栏品牌区 */
.mc-logo {
    position: relative;
    overflow: hidden;
    background: linear-gradient(135deg, #1a6dff 0%, #0052cc 55%, #0077cc 100%);
    border-radius: 16px;
    padding: 20px;
    color: #fff;
    margin-bottom: 18px;
    box-shadow: 0 8px 24px rgba(26, 109, 255, 0.35);
}
.mc-logo::before {
    content: '';
    position: absolute;
    inset: 0;
    background: radial-gradient(circle at top, rgba(255,255,255,0.18), transparent 55%);
}
.mc-logo .name { position: relative; font-size: 1.45rem; font-weight: 800; letter-spacing: -0.02em; }
.mc-logo .sub { position: relative; opacity: .9; font-size: .82rem; margin-top: 2px; }

/* ========== Tabs ========== */
.stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid var(--mc-border-light); }
.stTabs [data-baseweb="tab"] {
    border-radius: 10px 10px 0 0;
    padding: 8px 18px;
    font-weight: 600;
    color: var(--mc-text-secondary);
}
.stTabs [aria-selected="true"] { color: var(--mc-primary) !important; }

/* ========== Expander ========== */
[data-testid="stExpander"] {
    background: var(--mc-bg-elevated);
    border: 1px solid var(--mc-border-light);
    border-radius: var(--mc-radius);
    box-shadow: var(--mc-shadow-soft);
}

/* ========== 其它 ========== */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: #cbd5e1; border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: #94a3b8; }

hr { border-color: var(--mc-border-light); }

/* ========== 隐藏顶栏 Deploy 与右上角菜单 ========== */
.stDeployButton { display: none !important; }
[data-testid="stToolbar"] { display: none !important; }
[data-testid="stDecoration"] { display: none !important; }
[data-testid="stHeader"] { display: none !important; }

/* ========== 正文排版与间距 ========== */
.block-container {
    max-width: 1380px;
    margin: 0 auto;
    padding-top: 1.8rem;
    padding-bottom: 3.5rem;
}
h1, h2, h3, h4, h5, h6 { color: var(--mc-text-primary); font-weight: 700; letter-spacing: -0.01em; }
h3 { font-size: 1.18rem; margin: 26px 0 12px; }
h4 { font-size: 1rem; margin: 18px 0 10px; color: var(--mc-text-secondary); }
p, li { line-height: 1.65; }
a { color: var(--mc-primary); }

/* ========== 输入控件统一样式 ========== */
[data-testid="stTextInput"] [data-baseweb="input"],
[data-testid="stNumberInput"] [data-baseweb="input"],
[data-testid="stTextArea"] [data-baseweb="textarea"],
[data-testid="stSelectbox"] [data-baseweb="select"],
[data-testid="stMultiselect"] [data-baseweb="select"],
[data-testid="stDateInput"] [data-baseweb="input"] {
    border-radius: 10px;
    border: 1px solid var(--mc-border) !important;
    background: var(--mc-bg-elevated);
    transition: border-color .15s ease, box-shadow .15s ease;
}
[data-testid="stTextInput"] [data-baseweb="input"]:focus-within,
[data-testid="stNumberInput"] [data-baseweb="input"]:focus-within,
[data-testid="stTextArea"] [data-baseweb="textarea"]:focus-within,
[data-testid="stSelectbox"] [data-baseweb="select"]:focus-within,
[data-testid="stMultiselect"] [data-baseweb="select"]:focus-within,
[data-testid="stDateInput"] [data-baseweb="input"]:focus-within {
    border-color: var(--mc-primary) !important;
    box-shadow: 0 0 0 3px rgba(26, 109, 255, 0.12);
}
[data-testid="stWidgetLabel"] p {
    color: var(--mc-text-secondary);
    font-weight: 600;
    font-size: 0.85rem;
    margin-bottom: 4px;
}

/* 下拉 / 多选 悬浮选项 */
[data-baseweb="popover"] [role="option"]:hover { background: var(--mc-primary-bg) !important; }
[data-baseweb="popover"] [role="option"][aria-selected="true"] {
    background: var(--mc-primary-bg) !important;
    color: var(--mc-primary);
}
[data-baseweb="tag"] { border-radius: 6px; }

/* ========== Radio 胶囊 ========== */
[data-testid="stRadio"] > div { gap: 8px; }
[data-testid="stRadio"] > div > label {
    background: var(--mc-bg-elevated);
    border: 1px solid var(--mc-border-light);
    border-radius: 999px;
    padding: 6px 16px;
    transition: all .15s ease;
    cursor: pointer;
}
[data-testid="stRadio"] > div > label:hover { border-color: var(--mc-primary); }
[data-testid="stRadio"] > div > label:has(input:checked) {
    background: var(--mc-primary-bg);
    border-color: var(--mc-primary);
    color: var(--mc-primary);
    font-weight: 600;
}

/* ========== Checkbox ========== */
[data-testid="stCheckbox"] label { cursor: pointer; }
[data-testid="stCheckbox"] input { accent-color: var(--mc-primary); }

/* ========== Slider ========== */
[data-testid="stSlider"] [role="slider"] {
    background: var(--mc-primary) !important;
    border: 2px solid #fff;
    box-shadow: 0 1px 5px rgba(0, 0, 0, 0.25);
}
[data-testid="stSlider"] [data-baseweb="slider"] div[aria-hidden="true"] { background: var(--mc-primary) !important; }

/* ========== 文件上传 ========== */
[data-testid="stFileUploaderDropzone"] {
    background: var(--mc-primary-bg);
    border: 1.5px dashed var(--mc-primary-light) !important;
    border-radius: var(--mc-radius);
    padding: 22px;
    transition: all .2s ease;
}
[data-testid="stFileUploaderDropzone"]:hover {
    background: rgba(26, 109, 255, 0.12);
    border-color: var(--mc-primary) !important;
}
[data-testid="stFileUploaderDropzone"] button {
    background: var(--mc-primary);
    color: #fff;
    border: none;
    border-radius: 8px;
    font-weight: 600;
}
[data-testid="stFileUploaderDropzone"] button:hover { background: var(--mc-primary-hover); color: #fff; }

/* ========== 提示条 ========== */
[data-testid="stAlert"] {
    border-radius: 12px;
    box-shadow: var(--mc-shadow-soft);
    border: 1px solid var(--mc-border-light);
}
[data-testid="stAlert"] [data-testid="stCaptionContainer"] { color: var(--mc-text-secondary); }

/* ========== 自定义提示卡（callout） ========== */
.callout {
    display: flex;
    align-items: flex-start;
    gap: 12px;
    background: var(--mc-primary-bg);
    border: 1px solid rgba(26, 109, 255, 0.2);
    border-left: 4px solid var(--mc-primary);
    border-radius: 12px;
    padding: 16px 18px;
    margin: 6px 0;
}
.callout .icon {
    flex: none;
    width: 30px;
    height: 30px;
    border-radius: 9px;
    background: var(--mc-primary);
    color: #fff;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-weight: 800;
    font-size: 0.9rem;
}
.callout h5 {
    margin: 0 0 4px;
    color: var(--mc-primary);
    font-size: 0.95rem;
    font-weight: 700;
}
.callout p {
    margin: 0;
    color: var(--mc-text-secondary);
    font-size: 0.88rem;
    line-height: 1.6;
}

/* ========== 表格 ========== */
[data-testid="stDataFrame"] {
    border: 1px solid var(--mc-border-light);
    border-radius: var(--mc-radius);
    overflow: hidden;
    box-shadow: var(--mc-shadow-soft);
}

/* ========== 代码块 ========== */
pre {
    border-radius: 12px !important;
    border: 1px solid var(--mc-border-light) !important;
}

/* ========== 进度条 ========== */
[data-testid="stProgress"] > div { background: var(--mc-bg-muted); border-radius: 999px; }
[data-testid="stProgress"] > div > div > div {
    background: linear-gradient(90deg, var(--mc-primary), var(--mc-accent));
    border-radius: 999px;
}

/* ========== Expander 头部 ========== */
[data-testid="stExpanderHeader"] { font-weight: 600; color: var(--mc-text-primary); }

/* ========== Tabs 激活下划线 ========== */
.stTabs [data-baseweb="tab-highlight"] {
    background-color: var(--mc-primary);
    height: 3px;
    border-radius: 3px;
}

/* ========== Spinner ========== */
[data-testid="stSpinner"] svg { color: var(--mc-primary) !important; }
</style>
""", unsafe_allow_html=True)


def hero(title: str, subtitle: str, kicker: str = "ML STUDIO"):
    """MateClaw 风格页头：kicker 标签 + 大标题 + 描述。"""
    st.markdown(
        f"""
<div class="hero">
  <span class="kicker">✦ {kicker}</span>
  <h1>{title}</h1>
  <p>{subtitle}</p>
</div>
""",
        unsafe_allow_html=True)


def section_title(title: str, desc: str = ""):
    """分节标题：左侧强调条 + 主标题 +（可选）描述。"""
    body = f"<h2>{title}</h2>"
    if desc:
        body = f"<div><h2>{title}</h2><div class=\"desc\">{desc}</div></div>"
    st.markdown(f'<div class="section-title">{body}</div>', unsafe_allow_html=True)


def card(title: str = "", subtitle: str = "", children=None):
    """卡片容器。"""
    html = f'<div class="ml-card"><h3>{title}</h3>'
    if subtitle:
        html += f'<div class="sub">{subtitle}</div>'
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)
    with st.container():
        if children:
            children()
