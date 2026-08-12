"""AutoML 页：自动特征工程 + 超参搜索 + 交叉验证 + 集成 + 排行榜。"""
from __future__ import annotations

import streamlit as st
from ui.styles import hero

from core.automl import (AutomlConfig, all_model_names, quick_model_names,
                         run_automl)
from core.config import TASK_CLASSIFICATION
from core.feature_engineering import FeatureEngineeringConfig
from ui.components import require_dataset

# 训练速度提示（用于悬浮展示）
_SLOW_MARKS = {"SVC / SVR": "训练较慢", "KNN": "预测较慢"}


def _adopt_model(adopt: str):
    """采纳排行榜模型：记录参数并跳转训练页（on_click 回调，脚本执行前执行）。"""
    fm = st.session_state.fitted_models.get(adopt)
    if fm is None:
        # 集成模型以 model_name 存储（字典键为 "Ensemble"）
        for _fm in st.session_state.fitted_models.values():
            if getattr(_fm, "model_name", None) == adopt:
                fm = _fm
                break
    st.session_state.active_fitted = adopt
    if fm is not None:
        # 记住 AutoML 探索到的最佳参数，供训练页预填/优化训练
        st.session_state.adopted_model = adopt
        st.session_state.adopted_params = dict(fm.params)
    st.session_state.page = "训练"


def _mark_slow(names) -> list[str]:
    return [f"{n}（{_SLOW_MARKS[n]}）" if n in _SLOW_MARKS else n for n in names]


def _inject_scope_tooltips(quick_label: str, full_label: str,
                           quick_names: list, full_names: list):
    """为「快速 / 全面」两个单选项注入 CSS 悬浮提示，悬停展示对应模型清单。"""
    quick_text = f"{quick_label}：{'、'.join(_mark_slow(quick_names))}"
    full_text = f"{full_label}：{'、'.join(_mark_slow(full_names))}"
    def esc(s):
        return s.replace("\\", "\\\\").replace('"', '\\"')
    st.markdown(f"""
<style>
div[data-testid="stRadio"] > div > label {{ position: relative; }}
div[data-testid="stRadio"] > div > label::after {{
    content: "{esc(quick_text)}";
    position: absolute; top: 112%; left: 0;
    width: 300px; z-index: 1000;
    background: #1a2332; color: #fff;
    padding: 10px 12px; border-radius: 8px;
    font-size: 0.74rem; font-weight: 400; line-height: 1.6;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25);
    opacity: 0; pointer-events: none; transition: opacity .15s;
}}
div[data-testid="stRadio"] > div > label:nth-of-type(2)::after {{ content: "{esc(full_text)}"; }}
div[data-testid="stRadio"] > div > label:hover::after {{ opacity: 1; }}
</style>
""", unsafe_allow_html=True)


def render():
    st.markdown("自动完成 **特征工程 → 超参搜索 → 交叉验证 → 集成 → 排行榜** 全流程，让模型自己证明实力。")

    if not require_dataset():
        return

    ds = st.session_state.dataset
    task_type = ds.task_type
    is_ts = ds.is_time_series

    if is_ts:
        st.info("当前为时间序列数据集：AutoML 将按序列数据训练模型（特征工程与集成暂不适用）。")

    # ================= 配置面板 =================
    with st.expander("⚙️ AutoML 配置", expanded=True):
        c1, c2, c3 = st.columns(3)

        with c1:
            quick_names = quick_model_names(task_type)
            full_names = all_model_names(task_type)
            quick_label = f"快速 ({len(quick_names)} 个代表模型)"
            full_label = f"全面 ({len(full_names)} 个模型)"

            st.markdown("**📋 探索范围**")
            scope = st.radio("范围", [quick_label, full_label], index=0,
                             help="快速：仅运行常用且高效的模型；全面：运行全部可用模型（耗时更长）。"
                                  "提示：SVC/SVR 训练较慢，KNN 训练快但预测较慢。")
            _inject_scope_tooltips(quick_label, full_label, quick_names, full_names)
            scope_names = quick_names if scope.startswith("快速") else full_names
            st.caption("包含：" + "、".join(_mark_slow(scope_names)))

            search = st.radio("超参搜索", ["默认参数", "轻量搜索 (每模型 ≤3 组)"], index=0,
                              help="轻量搜索会对关键超参做少量组合尝试，更可能找到更好的模型")

        with c2:
            st.markdown("**🎯 评估策略**")
            if is_ts:
                cv_label = "保留验证集（时间序列）"
                st.radio("评估方式", [cv_label], index=0)
                cv_folds = 0
            else:
                cv_opt = st.radio("评估方式", ["保留验证集", "3 折交叉验证"], index=0,
                                  help="交叉验证更稳健（均值±标准差），但耗时约 3 倍")
                cv_folds = 0 if cv_opt.startswith("保留") else 3
            ens = st.selectbox("集成策略", ["关闭", "投票平均 (Top-3)", "堆叠 (Stacking Top-3)"],
                               index=1,
                               help="集成多个最佳模型提升稳定性；堆叠用元模型学习组合权重")

        with c3:
            st.markdown("**⏱️ 资源控制**")
            time_budget = st.slider("时间预算（分钟，0=不限）", 0, 60, 0,
                                    help="达到预算后停止探索新模型")
            max_models = st.slider("最大模型数（0=不限）", 0, 50, 0)

    # ================= 特征工程面板 =================
    if not is_ts:
        with st.expander("🧬 特征工程", expanded=True):
            fe_enable = st.checkbox("启用自动特征工程", value=True,
                                    help="自动完成异常值处理、交互/多项式特征与特征选择")
            c = st.columns(4)
            clip = c[0].checkbox("异常值裁剪", value=True,
                                 help="按分位数裁剪极端值，降低离群点影响")
            inter = c[1].checkbox("交互特征", value=True,
                                  help="特征两两乘积，捕捉变量间协同作用")
            poly = c[2].checkbox("多项式特征", value=True,
                                 help="主要特征的平方项，捕捉非线性关系")
            sel = c[3].checkbox("智能特征选择", value=True,
                                help="方差过滤 + 高相关剔除 + 互信息/回归筛选")
    else:
        fe_enable = clip = inter = poly = sel = False

    ensemble_map = {"关闭": "none", "投票平均 (Top-3)": "voting", "堆叠 (Stacking Top-3)": "stacking"}

    # 预显示模型数量
    if scope.startswith("快速"):
        names = quick_names
    else:
        names = full_names
    st.caption(f"将探索 **{len(names)}** 个模型"
               + ("（轻量搜索下最多尝试组合）" if search.startswith("轻量") else ""))

    # ================= 开始 =================
    if st.button("🚀 启动 AutoML", type="primary", width='stretch'):
        from core.data import validate_dataset_targets
        bad = validate_dataset_targets(ds)
        if bad:
            st.error(f"{bad}\n\n👉 请到「数据准备」页点击「生成数据集」重建数据。")
            return
        # 新一轮探索，旧的采纳参数不再适用
        st.session_state.pop("adopted_model", None)
        st.session_state.pop("adopted_params", None)
        config = AutomlConfig(
            scope="quick" if scope.startswith("快速") else "full",
            hyperparameter_search="light" if search.startswith("轻量") else "default",
            cv_folds=cv_folds,
            ensemble=ensemble_map[ens],
            time_budget_sec=time_budget * 60,
            max_models=int(max_models),
            feature_engineering=FeatureEngineeringConfig(
                enable=fe_enable and not is_ts,
                outlier_clip=clip, interactions=inter, polynomial=poly,
                selection=sel, task_type=task_type,
            ),
        )
        progress = st.progress(0)
        text = st.empty()

        def cb(done, msg):
            progress.progress(min(done, 1.0))
            text.text(msg)

        try:
            result = run_automl(ds, names, config, progress_cb=cb)
            st.session_state.leaderboard = result.leaderboard
            st.session_state.explore_errors = result.errors
            st.session_state.fe_report = result.fe_report
            st.session_state.fitted_models = result.fitted_models
            st.session_state.automl_primary = result.primary_metric
            st.session_state.automl_config = {
                "cv": config.cv_folds, "ensemble": config.ensemble,
                "search": config.hyperparameter_search,
            }
            progress.progress(1.0)
            text.text("✅ AutoML 完成")
        except Exception as e:
            st.error(f"AutoML 失败: {e}")

    # ================= 结果展示 =================
    lb = st.session_state.get("leaderboard")
    if lb is not None and not lb.empty:
        st.markdown("---")
        st.markdown("### 🏆 模型排行榜")
        fe_report = st.session_state.get("fe_report", {})
        if fe_report and fe_report.get("steps"):
            added = fe_report.get("added", 0)
            delta = f"+{added}" if added >= 0 else str(added)
            steps = " → ".join(n for n, _ in fe_report["steps"])
            st.success(f"🧬 特征工程：**{fe_report['n_in']} → {fe_report['n_out']}** 个特征 ({delta}) ｜ 步骤：{steps}")

        show_cols = ["排名", "模型", "参数", "框架", "主指标", "主指标±", "次指标"]
        for extra in ("AUC", "MAE"):
            if extra in lb.columns:
                show_cols.append(extra)
        show_cols.append("耗时(s)")
        st.dataframe(lb[show_cols], width='stretch', hide_index=True)

        # 采纳最佳
        st.markdown("**从排行榜采纳一个模型进入训练/评估**：")
        try:
            model_choices = [str(m) for m in lb["模型"].tolist()] if "模型" in lb.columns else []
        except Exception:
            model_choices = []
        if not model_choices:
            st.warning("排行榜暂无可用模型，无法采纳。请检查下方失败详情。")
        else:
            adopt = st.selectbox("选择模型", model_choices)
            st.button("✅ 采纳该模型", type="primary",
                      on_click=_adopt_model, args=(adopt,))

    if st.session_state.get("explore_errors"):
        with st.expander("⚠️ 部分模型/参数组合训练失败详情"):
            for e in st.session_state.explore_errors:
                st.error(f"**{e.get('model')}**（{e.get('param', '默认')}）：{e.get('error')}")
