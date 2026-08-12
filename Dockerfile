# ============================================================
#  ML Studio —— 现代化低代码机器学习平台
#  构建：docker build -t ml-studio .
#  运行：docker run -p 8501:8501 -v $(pwd)/models:/app/models ml-studio
# ============================================================

FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_MAX_UPLOAD_SIZE=200 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    STREAMLIT_THEME_BASE=light \
    STREAMLIT_THEME_PRIMARY_COLOR="#6366F1"

# 系统依赖：libgomp1 供 LightGBM 使用；curl 供健康检查
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libgomp1 \
        curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ---- 构建参数（镜像源，国内网络建议使用阿里云镜像加速）----
#   docker build --build-arg PIP_INDEX=https://mirrors.aliyun.com/pypi/simple/ -t ml-studio .
ARG PIP_INDEX=https://pypi.org/simple
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu

# 1) 先安装 CPU 版 PyTorch（体积小、免 CUDA 依赖）
# 2) 再安装核心依赖
# 3) 最后安装可选增强：SHAP 解释 / ONNX 导出
COPY requirements.txt ./
RUN pip install --no-cache-dir torch --index-url ${TORCH_INDEX} \
    && pip install --no-cache-dir -r requirements.txt --index-url ${PIP_INDEX} \
    && pip install --no-cache-dir shap onnx onnxruntime --index-url ${PIP_INDEX}

# 复制应用代码（.dockerignore 已排除 .venv/models/日志等）
COPY . .

# 以非 root 用户运行，提升安全性
RUN useradd -m -s /bin/bash mluser \
    && mkdir -p /app/models /app/assets \
    && chown -R mluser:mluser /app
USER mluser

EXPOSE 8501

# 健康检查（Streamlit 提供 /_stcore/health 接口）
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD curl -fsS http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "app.py"]
