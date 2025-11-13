@echo off
chcp 65001 >nul
echo ========================================================================
echo   OpenVoice GPU API 服务器 - Windows 自动安装脚本
echo ========================================================================
echo.

:: 检查是否以管理员权限运行
net session >nul 2>&1
if %errorLevel% neq 0 (
    echo [错误] 请以管理员身份运行此脚本
    echo 右键点击脚本 → 以管理员身份运行
    pause
    exit /b 1
)

:: 设置项目目录
set PROJECT_DIR=%~dp0
cd /d "%PROJECT_DIR%"

echo [步骤 1/7] 检查 Python 环境
echo ------------------------------------------------------------------------
python --version >nul 2>&1
if %errorLevel% neq 0 (
    echo [错误] 未找到 Python
    echo 请从 https://www.python.org/downloads/ 下载并安装 Python 3.9+
    echo 安装时请勾选 "Add Python to PATH"
    pause
    exit /b 1
)

python --version
echo Python 环境 ✓
echo.

echo [步骤 2/7] 检查 GPU 和 CUDA
echo ------------------------------------------------------------------------
nvidia-smi >nul 2>&1
if %errorLevel% neq 0 (
    echo [警告] 未检测到 NVIDIA GPU 或驱动
    echo 将使用 CPU 模式运行（速度较慢）
    echo.
    echo 如需使用 GPU，请：
    echo 1. 确保有 NVIDIA 显卡
    echo 2. 安装最新 NVIDIA 驱动: https://www.nvidia.com/Download/index.aspx
    echo 3. 安装 CUDA Toolkit: https://developer.nvidia.com/cuda-downloads
    echo.
    set USE_GPU=false
) else (
    echo GPU 信息:
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
    echo GPU 环境 ✓
    set USE_GPU=true
)
echo.

echo [步骤 3/7] 创建虚拟环境
echo ------------------------------------------------------------------------
if exist venv (
    echo 虚拟环境已存在，跳过创建
) else (
    echo 创建虚拟环境...
    python -m venv venv
    if %errorLevel% neq 0 (
        echo [错误] 虚拟环境创建失败
        pause
        exit /b 1
    )
    echo 虚拟环境创建成功 ✓
)
echo.

echo [步骤 4/7] 激活虚拟环境
echo ------------------------------------------------------------------------
call venv\Scripts\activate.bat
if %errorLevel% neq 0 (
    echo [错误] 虚拟环境激活失败
    pause
    exit /b 1
)
echo 虚拟环境已激活 ✓
echo.

echo [步骤 5/7] 安装 PyTorch
echo ------------------------------------------------------------------------
if "%USE_GPU%"=="true" (
    echo 安装 PyTorch GPU 版本 (CUDA 11.8)...
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118 --no-cache-dir
) else (
    echo 安装 PyTorch CPU 版本...
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu --no-cache-dir
)

if %errorLevel% neq 0 (
    echo [错误] PyTorch 安装失败
    pause
    exit /b 1
)
echo PyTorch 安装成功 ✓
echo.

echo [步骤 6/7] 安装项目依赖
echo ------------------------------------------------------------------------
echo 安装 FastAPI 和相关库...
pip install fastapi uvicorn python-multipart --no-cache-dir

echo 安装音频处理库...
pip install librosa soundfile pydub --no-cache-dir

echo 安装其他依赖...
pip install requests typeguard inflect unidecode pypinyin cn2an --no-cache-dir

if %errorLevel% neq 0 (
    echo [错误] 依赖安装失败
    pause
    exit /b 1
)
echo 依赖安装成功 ✓
echo.

echo [步骤 7/7] 下载模型文件
echo ------------------------------------------------------------------------
if exist checkpoints_v2\converter\checkpoint.pth (
    echo 模型文件已存在，跳过下载
) else (
    echo 正在下载 OpenVoice V2 模型 (~130 MB)...
    echo 这可能需要几分钟，请耐心等待...

    python -c "import requests, zipfile, os; url='https://myshell-public-repo-host.s3.amazonaws.com/openvoice/checkpoints_v2_0417.zip'; print('下载中...'); r=requests.get(url); open('checkpoints_v2.zip','wb').write(r.content); print('解压中...'); zipfile.ZipFile('checkpoints_v2.zip').extractall('.'); os.remove('checkpoints_v2.zip'); print('完成！')"

    if %errorLevel% neq 0 (
        echo [错误] 模型下载失败
        echo 请手动下载：
        echo https://myshell-public-repo-host.s3.amazonaws.com/openvoice/checkpoints_v2_0417.zip
        echo 并解压到项目目录
        pause
        exit /b 1
    )
    echo 模型下载成功 ✓
)
echo.

echo ========================================================================
echo   验证安装
echo ========================================================================
echo.
echo 检查 GPU 可用性...
python -c "import torch; gpu=torch.cuda.is_available(); print(f'GPU 可用: {gpu}'); print(f'设备: {torch.cuda.get_device_name(0) if gpu else \"CPU\"}')"
echo.

echo ========================================================================
echo   安装完成！
echo ========================================================================
echo.
echo ✓ Python 环境
echo ✓ PyTorch (%USE_GPU% 版本)
echo ✓ 项目依赖
echo ✓ 模型文件
echo.
echo ------------------------------------------------------------------------
echo 下一步：
echo ------------------------------------------------------------------------
echo 1. 测试基础功能：
echo    python test_simple_convert.py
echo.
echo 2. 启动 API 服务器：
echo    python api_server_fastapi.py
echo.
echo 3. 访问 API 文档：
echo    http://localhost:5000/docs
echo.
echo 4. 测试 API 接口：
echo    python api_client_test.py
echo.
echo ========================================================================
echo.
pause
