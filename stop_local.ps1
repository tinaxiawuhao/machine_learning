# ============================================================
#  ML Studio 本地服务 —— 停止脚本
#  用法：powershell -ExecutionPolicy Bypass -File stop_local.ps1
#        或直接双击 stop.bat
# ============================================================

$killed = $false

# 1) 结束监听 8501 端口的进程（Streamlit 主进程）
$listeners = Get-NetTCPConnection -LocalPort 8501 -State Listen -ErrorAction SilentlyContinue
foreach ($c in $listeners) {
    $pidOf = $c.OwningProcess
    try {
        Stop-Process -Id $pidOf -Force -ErrorAction Stop
        Write-Host "已停止监听 8501 的进程 PID $pidOf"
        $killed = $true
    } catch {
        Write-Host "进程 $pidOf 已不存在或无法停止"
    }
}

# 2) 兜底：结束所有包含 streamlit run app.py 的 Python 进程
Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -like '*streamlit*' -and $_.CommandLine -like '*app.py*' } |
    ForEach-Object {
        Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
        Write-Host "已停止 ML Studio 进程 PID $($_.ProcessId)"
        $killed = $true
    }

if (-not $killed) {
    Write-Host "未发现运行中的 ML Studio 服务（http://localhost:8501 无进程）。"
} else {
    Start-Sleep -Seconds 2
    Write-Host "ML Studio 已关闭。"
}
