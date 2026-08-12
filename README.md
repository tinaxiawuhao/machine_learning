# 🤖 ML Studio 现代化低代码机器学习平台

基于 **scikit-learn / XGBoost / LightGBM / CatBoost / PyTorch** 的一站式机器学习平台，
借鉴 **H2O AutoML** 的设计思路（模型排行榜、一键建模、丰富解释），但保持轻量、现代、易用。

支持 **Docker 一键部署**、Web 可视化操作，无需编写代码即可完成从数据到模型部署的全流程。

---

## ✨ 功能特性

| 模块 | 说明 |
| --- | --- |
| 📥 数据准备 | CSV/Excel 上传、自动清洗、分类特征编码、目标编码、分层分割、时间序列滑动窗口 |
| ⚡ AutoML | **特征工程 → 超参搜索 → 交叉验证 → 集成(投票/堆叠) → 排行榜** 全流程（参考 H2O AutoML 思路） |
| 🧬 特征工程 | 异常值裁剪、交互特征、多项式特征、智能特征选择（方差/相关性/互信息），随模型一起保存部署 |
| 🧠 模型训练 | 超参数可视化面板 + 早停 + 训练进度，支持 20+ 模型 |
| 📊 模型评估 | 分类：混淆矩阵/ROC/PR/分类报告；回归：R²/RMSE/残差诊断；Plotly 交互图表 |
| 🔍 模型解释 | 特征重要性（原生/置换）、SHAP 值、单样本解释 |
| 🔮 模型预测 | 手动输入表单 / 批量文件预测 / CSV、Excel 结果下载 |
| 🗂️ 模型库与导出 | Pickle 下载、ONNX 导出（深度学习）、预处理配置 JSON、Python 推理代码示例 |

---

## 📋 系统要求

| 项 | 本地运行 | Docker 部署 |
| --- | --- | --- |
| 操作系统 | Windows / Linux / macOS | 任意（需 Docker 24+） |
| Python | 3.10 ~ 3.12 | 内置 3.12（无需安装） |
| 内存 | ≥ 8GB 推荐 | ≥ 4GB |
| 磁盘 | ≥ 5GB | ≥ 6GB |
| GPU | 可选（PyTorch CUDA） | 可选（CUDA 版需自行改镜像） |

---

## 🚀 快速开始（本地运行）

### 方式一：Windows

```powershell
cd machine_learning
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

### 方式二：Linux / macOS

```bash
cd machine_learning
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

启动后浏览器访问 **http://localhost:8501**。

> **注意**：本项目默认使用 **GPU（CUDA 12.6）版 PyTorch**。`pip install -r requirements.txt`
> 会安装 CPU 版 torch，请随后单独安装 GPU 版（RTX 30/40 系列驱动 CUDA >= 12.6 均兼容）：
> ```bash
> pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu126
> ```
> 如需 CPU 版（体积小）：
> ```bash
> pip install torch --index-url https://download.pytorch.org/whl/cpu
> ```

### 🛑 停止 / 重启本地服务

项目内置了一键启停脚本：

```powershell
# Windows —— 启动（自动打开浏览器） / 停止
.\start_local.ps1        # 或直接双击 start.bat
.\stop_local.ps1         # 或直接双击 stop.bat
```

```bash
# Linux / macOS —— 启动 / 停止
./start.sh
./stop.sh
```

手动停止方式：

```bash
# 方法一：查找并结束 8501 端口进程（Windows）
netstat -ano | findstr :8501
taskkill /F /PID <进程号>

# 方法二：Linux/macOS
pkill -f "streamlit run app.py"
```

### 💡 国内网络加速（本地）

```bash
pip install -r requirements.txt --index-url https://mirrors.aliyun.com/pypi/simple/
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu126
```

### 🧪 快速自检

安装完成后运行内置冒烟测试，验证全链路（分类/回归/AutoML/集成/时间序列）：

```bash
python smoke_test.py
```

### ➕ 可选增强（不安装不影响使用，界面自动隐藏对应能力）

| 能力 | 安装命令 | 影响 |
| --- | --- | --- |
| SHAP 解释 | `pip install shap` | 「解释」页启用 SHAP 值 |
| ONNX 导出 | `pip install onnx onnxruntime onnxscript` | 「模型库」启用 ONNX 导出 |

---

## 🐳 Docker 部署（推荐）

本项目已内置完整的 Docker 部署方案，镜像包含 **全部核心功能 + SHAP 解释 + ONNX 导出**。

### 文件清单

```
machine_learning/
├── Dockerfile           # 镜像构建（含 CPU 版 PyTorch）
├── docker-compose.yml   # 一键编排（含模型目录持久化）
├── .dockerignore        # 构建忽略清单
├── start_local.ps1      # 本地一键启动脚本
├── stop_local.ps1       # 本地一键停止脚本
├── start.bat            # 双击启动（Windows）
├── stop.bat             # 双击停止（Windows）
└── .streamlit/config.toml  # Streamlit 服务配置
```

### 方法一：docker compose（推荐）

```bash
cd machine_learning

# 构建并启动（后台运行）
docker compose up -d --build

# 查看日志
docker compose logs -f

# 停止 / 删除
docker compose down
```

访问 **http://localhost:8501**。

### 方法二：docker build + run

```bash
cd machine_learning
docker build -t ml-studio .

# Linux / macOS
docker run -d --name ml-studio -p 8501:8501 -v $(pwd)/models:/app/models ml-studio

# Windows PowerShell
docker run -d --name ml-studio -p 8501:8501 -v "${PWD}/models:/app/models" ml-studio
```

### 🇨🇳 国内网络加速（Docker 构建）

基础镜像 `python:3.12-slim` 与依赖下载可能较慢，构建时通过 `--build-arg` 指定镜像源：

```bash
docker compose build --build-arg PIP_INDEX=https://mirrors.aliyun.com/pypi/simple/
docker compose up -d
```

或直接 build：

```bash
docker build --build-arg PIP_INDEX=https://mirrors.aliyun.com/pypi/simple/ -t ml-studio .
```

> 若拉取基础镜像失败，请在 Docker Desktop 的
> `Settings → Docker Engine` 中配置镜像加速源（如 `https://docker.1ms.run`），保存后重启 Docker。

### 💾 数据持久化（重要）

`models/` 目录通过 volume 挂载到容器内的 `/app/models`：

- 应用训练、保存的所有模型都会**持久化**在宿主机 `models/` 文件夹
- 容器删除或重建后模型不会丢失
- 迁移部署时只需复制 `models/` 目录

### 🛑 停止 / 删除容器

```bash
# 停止容器（保留镜像与数据）
docker compose stop

# 停止并删除容器（不影响 models/ 数据）
docker compose down

# 彻底删除容器与镜像
docker compose down --rmi all

# 停止单容器
docker stop ml-studio
```

### ⚙️ 常用运维命令

```bash
# 健康检查（返回 ok 即正常）
curl http://localhost:8501/_stcore/health

# 查看容器运行状态
docker ps --filter name=ml-studio

# 跟随查看日志
docker compose logs -f

# 重启容器
docker compose restart
```

### 🔧 构建参数与环境变量

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `PIP_INDEX` | `https://pypi.org/simple` | pip 软件源（国内用阿里云镜像） |
| `TORCH_INDEX` | `https://download.pytorch.org/whl/cpu` | PyTorch 安装源（默认 CPU 版） |
| `STREAMLIT_SERVER_PORT` | `8501` | 服务端口 |
| `STREAMLIT_SERVER_MAX_UPLOAD_SIZE` | `200` | 上传文件大小上限（MB） |

### ❓ Docker 常见问题

**Q1：需要 GPU（CUDA）加速 PyTorch？**
将 `Dockerfile` 基础镜像改为 `nvidia/cuda` 相关镜像，并将
`TORCH_INDEX` 指向 CUDA 版本 wheel（参考 https://pytorch.org/get-started/locally/）。

**Q2：模型体积过大，导出失败？**
限制上传大小可在 `docker-compose.yml` 或 `.streamlit/config.toml` 中调整
`maxUploadSize`（单位 MB）。

---

## 🧩 支持的模型

| 类别 | 模型 |
| --- | --- |
| 🚀 梯度提升树 | XGBoost、LightGBM、CatBoost、Gradient Boosting、Hist Gradient Boosting、AdaBoost |
| 🌳 集成学习 | Random Forest、Extra Trees、Decision Tree |
| 📈 线性模型 | Logistic Regression、Ridge、Lasso、ElasticNet、Linear Regression、Bayesian Ridge |
| 🎯 SVM / 近邻 / 贝叶斯 | SVC/SVR、KNN、GaussianNB |
| 🔥 深度学习 | PyTorch MLP / LSTM / Transformer |

---

## ⚡ AutoML 工作流

借鉴 H2O AutoML，内置全自动建模流水线：

```
原始数据 → 数据清洗/编码 → [特征工程] → [超参搜索] → [交叉验证] → 模型训练 → [集成] → 排行榜 → 采纳
```

| 阶段 | 说明 |
| --- | --- |
| 特征工程 | 异常值裁剪、交互特征（两两乘积）、多项式特征、智能特征选择（方差/相关性/互信息） |
| 超参搜索 | 「轻量搜索」模式：每模型最多 3 组关键超参组合 |
| 交叉验证 | 保留验证集（快）或 3 折交叉验证（稳，均值±标准差） |
| 集成 | 投票平均 / Stacking 堆叠（Top-3 模型） |
| 排行榜 | 排名、参数、主指标±标准差、F1/AUC/RMSE/MAE、耗时 |
| 采纳 | 一键将排行榜最佳模型进入训练/评估页 |

> 特征工程以 sklearn Pipeline 形式**随模型一起保存**，预测、导出时自动复现，保证线上一致性。

---

## 📂 项目结构

```
machine_learning/
├── app.py                     # Streamlit 入口
├── Dockerfile                 # Docker 镜像构建
├── docker-compose.yml         # Docker 编排（模型目录持久化）
├── .dockerignore              # 构建忽略清单
├── .streamlit/config.toml     # Streamlit 服务配置
├── start_local.ps1 / start.bat  # 本地一键启动（Windows）
├── stop_local.ps1 / stop.bat    # 本地一键停止（Windows）
├── start.sh / stop.sh           # 本地启停（Linux/macOS）
├── requirements.txt             # Python 依赖
├── smoke_test.py              # 全链路冒烟测试
├── core/                      # 机器学习核心
│   ├── config.py              # 全局配置 / 框架探测
│   ├── data.py                # 数据加载、清洗、编码、分割、时间序列
│   ├── feature_engineering.py # 自动特征工程（裁剪/交互/多项式/选择）
│   ├── automl.py              # AutoML：搜索 + 交叉验证 + 集成 + 排行榜
│   ├── training.py            # 统一训练引擎（早停、进度回调）
│   ├── evaluation.py          # 评估指标 + Plotly 可视化
│   ├── prediction.py          # 推理预处理与预测
│   ├── explanation.py         # 特征重要性 / SHAP
│   ├── storage.py             # 模型持久化 / ONNX 导出 / 配置导出
│   └── models/
│       ├── registry.py        # 模型注册表（20+ 模型）
│       └── torch_models.py    # PyTorch 模型封装
├── ui/                        # Streamlit 界面
│   ├── styles.py              # 现代样式 / 卡片组件
│   ├── components.py          # 共享状态
│   └── pages/                 # 8 个功能页
│       ├── home.py            #   首页仪表盘
│       ├── data_page.py       #   数据准备
│       ├── automl_page.py     #   AutoML 智能建模
│       ├── train_page.py      #   模型训练
│       ├── evaluate_page.py   #   模型评估
│       ├── predict_page.py    #   模型预测
│       ├── explain_page.py    #   模型解释
│       └── models_page.py     #   模型库与导出
├── models/                    # 训练产物（Docker volume 持久化）
└── assets/                    # 静态资源
```

---

## 🤖 与 H2O 的思路对照

| H2O AutoML | 本项目 |
| --- | --- |
| 自动特征工程 | 异常值裁剪 + 交互/多项式特征 + 智能特征选择 |
| 自动训练多模型 | AutoML 页一键探索 10~30 个模型 |
| 超参搜索 | 「轻量搜索」模式，每模型最多 3 组关键超参组合 |
| 交叉验证 | 3 折交叉验证（均值±标准差）或保留验证集 |
| 集成 | 投票平均 / Stacking 堆叠（Top-3 模型） |
| Leaderboard 排行榜 | 多指标排行榜（含 AUC/RMSE/MAE、参数、耗时） |
| 最优模型一键采纳 | 「采纳」后进入训练页微调 |

同时避免了 H2O 的臃肿：**无需 Java 运行时、无需集群**，单机/单容器轻量运行，全部可视化交互。

---

## ❓ 常见问题（本地）

**Q1：`SVC` 的 `probability` 参数报弃用警告？**
scikit-learn 1.9+ 建议使用 `CalibratedClassifierCV(SVC(), ensemble=False)`。当前实现已兼容，
警告不影响使用，后续版本会自动适配。

**Q2：运行 `streamlit run app.py` 提示端口占用？**
`streamlit run app.py --server.port 8502` 更换端口。

**Q3：上传文件超过大小限制？**
在 `.streamlit/config.toml` 中增大 `maxUploadSize`（默认 200MB）。

---

## 📝 许可

MIT
