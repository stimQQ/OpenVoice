@echo off
chcp 65001 >nul
echo ========================================================================
echo   启动 OpenVoice GPU API 服务器
echo ========================================================================
echo.

cd /d "%~dp0"

:: 检查虚拟环境
if not exist venv (
    echo [错误] 虚拟环境不存在
    echo 请先运行 setup_windows_gpu.bat 进行安装
    pause
    exit /b 1
)

:: 激活虚拟环境
call venv\Scripts\activate.bat

:: 检查模型文件
if not exist checkpoints_v2\converter\checkpoint.pth (
    echo [错误] 模型文件不存在
    echo 请先运行 setup_windows_gpu.bat 下载模型
    pause
    exit /b 1
)

:: 显示 GPU 信息
echo 🔍 检查 GPU...
python -c "import torch; gpu=torch.cuda.is_available(); print(f'GPU 可用: {gpu}'); print(f'设备: {torch.cuda.get_device_name(0) if gpu else \"CPU\"}')"
echo.

:: 启动服务器
echo ========================================================================
echo   🚀 启动 FastAPI 服务器
echo ========================================================================
echo.
echo 访问地址:
echo   API 文档: http://localhost:5000/docs
echo   健康检查: http://localhost:5000/api/health
echo   服务器信息: http://localhost:5000/api/info
echo.
echo 按 Ctrl+C 停止服务器
echo.
echo ========================================================================
echo.

python api_server_fastapi.py

pause
