# ============================================================
#  ML Studio —— GPU 版镜像（CUDA 12.x，PyTorch 2.6.0）
#
#  兼容性（本机 + 服务器同时适用）：
#    - 本机    RTX 3080（CC 8.6）驱动 610.88 / CUDA UMD 13.3
#    - 服务器  RTX 2070（CC 7.5）驱动 580.173 / CUDA 13.0
#  原理：
#    1) 容器内 CUDA 运行时版本必须 <= 主机驱动支持的 CUDA 版本。
#       两台主机均为 13.x，故选用 CUDA 12.x 的 PyTorch 可同时兼容。
#    2) 本镜像通过阿里云 PyPI 镜像安装 torch 2.6.0（Linux 版即 CUDA 构建，
#       自带 CUDA 12.4 运行时 + cuDNN，兼容驱动 CUDA >= 12.4）。
#    3) RTX 2070（sm_75）/ RTX 3080（sm_86）均在支持范围内。
#    4) 运行时只需主机通过 nvidia-container-toolkit 挂载驱动
#       （libcuda.so.1），容器内无需安装完整 CUDA toolkit。
#
#  全流程国内网络，apt / pip 均使用阿里云镜像。
#
#  构建：docker build -t ml-studio .
#  运行（主机需已安装 nvidia-container-toolkit）：
#     docker run --gpus all -p 8501:8501 -v $(pwd)/models:/app/models ml-studio
#  或 docker compose up -d --build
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
    STREAMLIT_THEME_PRIMARY_COLOR="#6366F1" \
    # nvidia-container-toolkit 运行时配置（不传 --gpus 时也会生效）
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

# 系统依赖：libgomp1 供 LightGBM 使用；curl 供健康检查
# 先把 apt 源切换为阿里云镜像（国内网络必需）
RUN sed -i 's|deb.debian.org|mirrors.aliyun.com|g' /etc/apt/sources.list.d/debian.sources 2>/dev/null \
    || sed -i 's|deb.debian.org|mirrors.aliyun.com|g' /etc/apt/sources.list 2>/dev/null \
    || true; \
    apt-get update \
    && apt-get install -y --no-install-recommends \
        libgomp1 \
        curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ---- 构建参数（国内网络默认走清华 PyPI 镜像，可自行替换为阿里云/中科大等）----
ARG PIP_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple/
ARG TORCH_VERSION=2.6.0

# 1) 安装 GPU 版 PyTorch 2.6.0（Linux 版即 CUDA 构建，自带 CUDA 12.4 运行时）
# 2) 安装核心依赖（xgboost 官方 wheel 已内置 GPU 支持）
# 3) 安装可选增强：SHAP 解释 / ONNX 导出
COPY requirements.txt ./
RUN pip install --no-cache-dir torch==${TORCH_VERSION} --index-url ${PIP_INDEX} \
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
