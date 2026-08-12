"""深度训练页：PyTorch 专用训练（网络结构可视化 + 训练过程展示）。"""
from __future__ import annotations

import re

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from core.config import TASK_CLASSIFICATION
from core.models.registry import (COMMON_TRAIN_PARAMS, get_params_for_model,
                                  get_spec)
from core.training import train_model
from ui.components import (gpu_banner, render_fitted_models, render_param,
                           require_dataset)
from ui.styles import hero


# ---------------- 网络结构可视化 ----------------

def _mlp_structure_fig(input_size, hidden, output_size, max_nodes=14) -> go.Figure:
    """MLP 节点图：每层一列节点，随 hidden_layers 实时变化。"""
    layers = ([("输入层", input_size)]
              + [(f"隐藏层 {i + 1}", h) for i, h in enumerate(hidden)]
              + [("输出层", output_size)])
    n_layers = len(layers)
    fig = go.Figure()

    # 层间连线
    for li in range(n_layers - 1):
        cnt0, cnt1 = min(layers[li][1], max_nodes), min(layers[li + 1][1], max_nodes)
        y0 = np.linspace(1, -1, cnt0)
        y1 = np.linspace(1, -1, cnt1)
        for a in y0:
            for b in y1:
                fig.add_trace(go.Scatter(
                    x=[li, li + 1], y=[a, b], mode="lines",
                    line=dict(color="rgba(26,109,255,0.10)", width=1),
                    hoverinfo="skip", showlegend=False))

    # 节点
    for li, (name, cnt) in enumerate(layers):
        shown = min(cnt, max_nodes)
        ys = np.linspace(1, -1, shown)
        is_edge = li in (0, n_layers - 1)
        fig.add_trace(go.Scatter(
            x=[li] * shown, y=list(ys), mode="markers+text",
            marker=dict(size=26 if is_edge else 22,
                        color="#059669" if is_edge else "#1a6dff",
                        line=dict(color="#fff", width=1.5)),
            text=[str(cnt) if k == shown // 2 else "" for k in range(shown)],
            textfont=dict(color="#fff", size=9),
            name=name,
            hovertemplate=f"{name}：{cnt} 节点<extra></extra>",
            showlegend=li == 0))

    # 层名标注
    for li, (name, cnt) in enumerate(layers):
        fig.add_annotation(x=li, y=-1.42, text=f"{name} ({cnt})",
                           showarrow=False, font=dict(size=11, color="#4a5568"))

    fig.update_xaxes(showticklabels=False, range=[-0.3, n_layers - 0.7])
    fig.update_yaxes(showticklabels=False, range=[-1.75, 1.25])
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=20, b=10),
                      template="plotly_white",
                      font=dict(family="Segoe UI, Microsoft YaHei", color="#1a2332"),
                      paper_bgcolor="rgba(0,0,0,0)")
    return fig


def _block_structure_fig(title, blocks) -> go.Figure:
    """LSTM / Transformer 的块状结构图。blocks: [(名称, 说明), ...]"""
    fig = go.Figure()
    for i, (name, desc) in enumerate(blocks):
        fig.add_shape(type="rect", x0=i, y0=-0.42, x1=i + 0.8, y1=0.42,
                      line=dict(color="#1a6dff", width=2),
                      fillcolor="rgba(26,109,255,0.10)")
        fig.add_annotation(x=i + 0.4, y=0, text=name, showarrow=False,
                           font=dict(size=12, color="#1a2332", family="Microsoft YaHei"))
        fig.add_annotation(x=i + 0.4, y=-0.78, text=desc, showarrow=False,
                           font=dict(size=10, color="#4a5568"))
        if i < len(blocks) - 1:
            fig.add_annotation(x=i + 0.85, y=0, text="→", showarrow=False,
                               font=dict(size=16, color="#1a6dff"))
    fig.update_xaxes(showticklabels=False, range=[-0.3, len(blocks) - 0.1])
    fig.update_yaxes(showticklabels=False, range=[-1.15, 0.9])
    fig.update_layout(title=title, height=300, margin=dict(l=10, r=10, t=40, b=10),
                      template="plotly_white", showlegend=False,
                      font=dict(family="Segoe UI, Microsoft YaHei", color="#1a2332"),
                      paper_bgcolor="rgba(0,0,0,0)")
    return fig


def structure_fig(model_name, params, input_size, output_size) -> go.Figure:
    """根据模型与当前参数绘制网络结构图（参数变化即重绘）。"""
    if model_name == "PyTorch MLP":
        hidden = [int(x) for x in (params.get("hidden_layers") or [64, 32])]
        return _mlp_structure_fig(input_size, hidden, output_size)

    if model_name == "PyTorch LSTM":
        hs = int(params.get("hidden_size", 64))
        nl = int(params.get("num_layers", 2))
        bi = "双向" if params.get("bidirectional") else ""
        blocks = [(f"输入", f"{input_size} 特征")]
        for i in range(nl):
            blocks.append((f"LSTM 层 {i + 1}", f"hidden={hs} {bi}".strip()))
        blocks.append(("输出", f"{output_size} 目标"))
        return _block_structure_fig("LSTM 网络结构（随 num_layers / hidden_size 变化）", blocks)

    # Transformer
    hs = int(params.get("hidden_size", 64))
    nh = int(params.get("num_heads", 4))
    nl = int(params.get("num_layers", 2))
    blocks = [(f"输入投影", f"{input_size} → {hs}")]
    for i in range(nl):
        blocks.append((f"编码器块 {i + 1}", f"heads={nh}, dim={hs}"))
    blocks.append(("输出", f"{output_size} 目标"))
    return _block_structure_fig("Transformer 编码器结构（随 num_layers / num_heads 变化）", blocks)


# ---------------- 训练过程展示 ----------------

def _training_report(fm, ds):
    """训练完成后：损失曲线 + 训练摘要 + 快速指标（成熟项目风格）。"""
    est = fm.model
    n_epochs = getattr(est, "n_epochs_", len(fm.loss_history))
    best_loss = getattr(est, "best_loss_", None)
    best_epoch = getattr(est, "best_epoch_", n_epochs)
    device = getattr(est, "device", "")

    st.markdown("---")
    st.markdown("### 📈 训练过程与结果")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("实际训练轮数", int(n_epochs or 0))
    c2.metric("最佳验证损失", f"{best_loss:.4f}" if best_loss not in (None, float("inf")) else "—")
    c3.metric("最佳轮次", int(best_epoch or 0))
    c4.metric("训练设备", "GPU ⚡" if device.startswith("cuda") else "CPU")

    if fm.loss_history:
        fig = go.Figure()
        fig.add_trace(go.Scatter(y=fm.loss_history, mode="lines+markers",
                                 line=dict(color="#1a6dff", width=3),
                                 marker=dict(size=5), name="训练损失"))
        if best_epoch and 0 < best_epoch <= len(fm.loss_history):
            fig.add_vline(x=best_epoch - 1, line_dash="dash", line_color="#dc2626",
                          annotation_text=f"最佳 {best_epoch}",
                          annotation_position="top right")
        fig.update_layout(title="训练损失曲线", xaxis_title="轮次", yaxis_title="损失",
                          template="plotly_white",
                          font=dict(family="Segoe UI, Microsoft YaHei", color="#1a2332"),
                          margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig, width='stretch')

    # 快速指标（复用评估模块）
    try:
        from core.evaluation import evaluate_model
        res = evaluate_model(fm.model, ds)
        m = res.metrics
        st.markdown("#### 测试集快速指标")
        if fm.task_type == TASK_CLASSIFICATION:
            cc = st.columns(3)
            cc[0].metric("准确率", f"{m.get('accuracy', 0):.4f}")
            cc[1].metric("F1 (macro)", f"{m.get('f1_macro', 0):.4f}")
            cc[2].metric("ROC AUC", f"{m.get('roc_auc', '—')}")
        else:
            cc = st.columns(3)
            cc[0].metric("R²", f"{m.get('r2', 0):.4f}")
            cc[1].metric("RMSE", f"{m.get('rmse', 0):.4f}")
            cc[2].metric("MAE", f"{m.get('mae', 0):.4f}")
    except Exception:
        pass


# ---------------- 页面 ----------------

def render():
    hero("🔥 深度训练 (PyTorch)",
         "PyTorch 深度学习训练：网络结构实时预览、GPU 加速、早停与训练过程完整记录。",
         kicker="DEEP TRAINING")

    if not require_dataset():
        st.info("请先在「数据准备」完成数据上传与预处理，再使用深度训练。")
        return
    ds = st.session_state.dataset

    banner = gpu_banner()
    if banner:
        st.markdown(banner)

    model_name = st.selectbox(
        "选择模型",
        ["PyTorch MLP", "PyTorch LSTM", "PyTorch Transformer"],
        help="表格数据用 MLP；时间序列用 LSTM / Transformer")
    spec = get_spec(model_name)
    params = get_params_for_model(model_name, ds.task_type)

    left, right = st.columns([1, 1], gap="large")

    with left:
        st.markdown("#### 网络超参数")
        for ps in spec.params:
            render_param(ps, params, prefix=f"dl_{model_name}_")

        st.markdown("#### 训练设置")
        c1, c2 = st.columns(2)
        with c1:
            render_param(COMMON_TRAIN_PARAMS["epochs"], params, prefix="dl_common_")
            render_param(COMMON_TRAIN_PARAMS["batch_size"], params, prefix="dl_common_")
            render_param(COMMON_TRAIN_PARAMS["lr"], params, prefix="dl_common_")
        with c2:
            render_param(COMMON_TRAIN_PARAMS["weight_decay"], params, prefix="dl_common_")
            render_param(COMMON_TRAIN_PARAMS["patience"], params, prefix="dl_common_")
            render_param(COMMON_TRAIN_PARAMS["early_stopping"], params, prefix="dl_common_")

    with right:
        st.markdown("#### 网络结构预览")
        st.caption("随左侧参数实时变化")
        fig = structure_fig(model_name, params, ds.input_size, ds.output_size)
        st.plotly_chart(fig, width='stretch')

    st.markdown("---")
    if st.button("🚀 开始训练", type="primary", width='stretch'):
        try:
            progress = st.progress(0)
            text = st.empty()
            live_chart = st.empty()          # 训练过程中实时更新的损失折线
            losses: list = []                # 每轮损失（用于实时折线）

            def cb(done, msg):
                progress.progress(min(done, 1.0))
                text.text(msg)
                # 从状态文本解析本轮损失，实时追加到折线图
                m = re.search(r"损失\s*([\d.eE+-]+)", msg)
                if m:
                    try:
                        losses.append(float(m.group(1)))
                    except ValueError:
                        return
                    live_chart.line_chart(
                        losses, height=260, width='stretch',
                        color="#1a6dff")

            fm = train_model(ds, model_name, params, progress_cb=cb)
            st.session_state.fitted_models[fm.label] = fm
            st.session_state.active_fitted = fm.label
            st.session_state.pop("eval_model_sel", None)
            progress.progress(1.0)
            text.text("✅ 训练完成")
            _training_report(fm, ds)
            st.success("训练完成！可点击下方「📊 前往评估」查看详细指标，或到「模型库」保存 / 导出。")
        except Exception as e:
            st.error(f"训练失败: {e}")

    render_fitted_models()
