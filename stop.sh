#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

# 停止 ML Studio 本地服务（Linux / macOS）
if command -v pkill >/dev/null 2>&1; then
    pkill -f "streamlit run app.py" && echo "ML Studio 已关闭。" || echo "未发现运行中的 ML Studio 服务。"
else
    echo "未找到 pkill 命令，请手动执行：lsof -i :8501"
fi
