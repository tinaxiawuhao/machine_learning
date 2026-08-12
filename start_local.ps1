# ============================================================
#  ML Studio 本地服务 —— 启动脚本
#  用法：powershell -ExecutionPolicy Bypass -File start_local.ps1
#        或直接双击 start.bat
# ============================================================

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$py = Join-Path $root ".venv\Scripts\python.exe"

if (-not (Test-Path $py)) {
    Write-Error "未找到虚拟环境 .venv，请先执行：python -m venv .venv && .venv\Scripts\Activate.ps1 && pip install -r requirements.txt"
    exit 1
}

# 若已有服务在 8501 运行，先提示
$existing = Get-NetTCPConnection -LocalPort 8501 -State Listen -ErrorAction SilentlyContinue
if ($existing) {
    Write-Warning "端口 8501 已被占用，可能已有一个实例在运行。"
}

Write-Host "正在启动 ML Studio ... 访问地址: http://localhost:8501"
Start-Process -FilePath $py -ArgumentList '-m', 'streamlit', 'run', 'app.py' `
    -WorkingDirectory $root -WindowStyle Hidden

Start-Sleep -Seconds 8
Start-Process "http://localhost:8501"
