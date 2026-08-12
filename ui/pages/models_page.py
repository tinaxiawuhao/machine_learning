"""模型库与导出页。"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from core.config import TASK_CLASSIFICATION
from core.storage import (delete_model, export_onnx, list_saved_models,
                          load_saved_model, preprocessing_config, save_model)
from ui.styles import hero


def render():
    

    saved = st.session_state.get("saved_models", [])
    if not saved:
        st.info("模型库为空。可在「评估」页点击「保存到模型库」保存训练好的模型。")
    else:
        st.markdown(f"共 {len(saved)} 个已保存模型：")
        rows = []
        for s in saved:
            rows.append({
                "名称": s.name, "模型": s.model_name, "框架": s.framework,
                "任务": "分类" if s.task_type == TASK_CLASSIFICATION else "回归",
                "保存时间": s.timestamp,
            })
        st.dataframe(pd.DataFrame(rows), width='stretch', hide_index=True)

        sel = st.selectbox("选择模型进行操作", [f"{s.name} ({s.model_name})" for s in saved])
        sm = saved[[f"{s.name} ({s.model_name})" for s in saved].index(sel)]
        fm, ds, metrics, payload = load_saved_model(sm)

        c1, c2, c3 = st.columns(3)
        if c1.button("📥 下载模型 (.pkl)", width='stretch'):
            with open(sm.path, "rb") as f:
                st.download_button("点击下载", f.read(), file_name=sm.path.split("\\")[-1],
                                   mime="application/octet-stream")

        # ONNX 导出（仅深度学习）
        onnx_data = None
        if fm.model_kind == "dl":
            if c2.button("📤 导出 ONNX", width='stretch'):
                with st.spinner("正在导出 ONNX..."):
                    try:
                        onnx_data = export_onnx(fm, ds)
                    except Exception as e:
                        st.error(f"ONNX 导出失败: {e}")
            if onnx_data:
                st.download_button("⬇️ 下载 .onnx", onnx_data,
                                   file_name=f"{sm.name}.onnx", mime="application/octet-stream")
        else:
            c2.caption("非深度学习模型不支持 ONNX（可下载 .pkl 使用）")

        if c3.button("🗑️ 删除模型", width='stretch'):
            delete_model(sm)
            st.session_state.saved_models = list_saved_models()
            st.rerun()

        # 预处理配置
        st.markdown("---")
        st.markdown("#### ⚙️ 预处理配置 (跨语言推理用)")
        st.caption("该 JSON 描述完整的数据预处理参数，可在 Java 等其它语言中复现。")
        cfg = preprocessing_config(fm, ds, payload)
        st.code(cfg, language="json")
        st.download_button("⬇️ 下载配置 JSON", cfg.encode("utf-8"),
                           file_name=f"{sm.name}_preprocessing.json", mime="application/json")

        # 推理代码示例
        st.markdown("---")
        st.markdown("#### 🐍 推理代码示例（Python）")
        code = _inference_code(sm, fm, ds)
        st.code(code, language="python")
        st.download_button("⬇️ 下载推理示例", code.encode("utf-8"),
                           file_name="inference_example.py", mime="text/x-python")


def _inference_code(sm, fm, ds) -> str:
    feat = str(ds.feature_columns)
    return f'''# -*- coding: utf-8 -*-
"""模型推理示例：{sm.name}"""
import joblib
import numpy as np
import pandas as pd

# 1. 加载模型（包含模型 + 预处理器）
payload = joblib.load(r"{sm.path}")
model = payload["model"]
scaler = payload["scaler"]
y_scaler = payload.get("y_scaler")
label_encoder = payload.get("label_encoder")
categorical_columns = payload["dataset"]["categorical_columns"]
feature_columns = {feat}

# 2. 构造单条输入（示例：全 0 占位）
sample = {{col: 0.0 for col in feature_columns}}
# 若为分类特征，请填入训练时的类别字符串，例如 sample["地区"] = "华东"

# 3. 预处理 + 预测
df = pd.DataFrame([sample])
if categorical_columns:
    df = pd.get_dummies(df, columns=[c for c in categorical_columns if c in df.columns],
                        drop_first=True)
df = df.reindex(columns=payload["dataset"]["processed_feature_names"], fill_value=0)
X = scaler.transform(df.values.astype(float))

{"result = model.predict(X)" if True else ""}
print("预测结果:", result)
'''
