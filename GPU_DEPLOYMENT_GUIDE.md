# OpenVoice GPU API 服务器部署指南

## 📋 目录

1. [环境要求](#环境要求)
2. [GPU 环境配置](#gpu-环境配置)
3. [安装步骤](#安装步骤)
4. [启动服务器](#启动服务器)
5. [API 使用示例](#api-使用示例)
6. [性能优化](#性能优化)
7. [生产环境部署](#生产环境部署)
8. [故障排除](#故障排除)

---

## 环境要求

### 硬件要求

| 组件 | 最低要求 | 推荐配置 | 备注 |
|------|---------|---------|------|
| **GPU** | NVIDIA GTX 1060 (6GB) | RTX 3060+ (12GB) | 需要 CUDA 支持 |
| **CPU** | 4核 | 8核+ | 用于音频预处理 |
| **内存** | 8GB | 16GB+ | |
| **存储** | 10GB | 50GB+ | 模型 + 缓存 + 输出 |

### 软件要求

- **操作系统**: Windows 10/11, Linux (Ubuntu 18.04+), macOS
- **Python**: 3.9+
- **CUDA**: 11.8+ (NVIDIA GPU)
- **NVIDIA 驱动**: 最新稳定版

---

## GPU 环境配置

### 1. 检查 GPU 是否可用

#### Windows

```cmd
# 检查 NVIDIA 驱动
nvidia-smi

# 检查 CUDA 版本
nvcc --version
```

#### Linux

```bash
# 检查 GPU
lspci | grep -i nvidia

# 检查驱动
nvidia-smi

# 检查 CUDA
nvcc --version
```

### 2. 安装 NVIDIA 驱动和 CUDA

#### Windows

1. **下载 NVIDIA 驱动**
   - 访问: https://www.nvidia.com/Download/index.aspx
   - 选择你的 GPU 型号
   - 安装最新稳定版驱动

2. **安装 CUDA Toolkit**
   - 访问: https://developer.nvidia.com/cuda-downloads
   - 下载 CUDA 11.8 或更高版本
   - 运行安装程序

3. **验证安装**
   ```cmd
   nvidia-smi
   nvcc --version
   ```

#### Linux (Ubuntu/Debian)

```bash
# 1. 添加 NVIDIA 软件源
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update

# 2. 安装 NVIDIA 驱动和 CUDA
sudo apt-get install -y cuda-drivers cuda-toolkit-11-8

# 3. 设置环境变量
echo 'export PATH=/usr/local/cuda/bin:$PATH' >> ~/.bashrc
echo 'export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc
source ~/.bashrc

# 4. 验证
nvidia-smi
nvcc --version
```

---

## 安装步骤

### 步骤 1: 克隆项目

```bash
cd D:\AI-Projects\OpenVoice-main  # Windows
# 或
cd ~/projects/OpenVoice  # Linux/Mac
```

### 步骤 2: 创建 Python 虚拟环境（推荐）

#### Windows

```cmd
python -m venv venv
venv\Scripts\activate
```

#### Linux/Mac

```bash
python3 -m venv venv
source venv/bin/activate
```

### 步骤 3: 安装 PyTorch (GPU 版本)

**重要**: 必须安装 GPU 版本的 PyTorch

#### CUDA 11.8

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

#### CUDA 12.1+

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

#### 验证 PyTorch GPU 支持

```python
python -c "import torch; print(f'CUDA Available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"
```

**预期输出**:
```
CUDA Available: True
GPU: NVIDIA GeForce RTX 3060
```

### 步骤 4: 安装项目依赖

```bash
# FastAPI 和相关库
pip install fastapi uvicorn python-multipart

# 音频处理库
pip install librosa soundfile pydub

# 其他依赖
pip install typeguard inflect unidecode pypinyin cn2an
```

### 步骤 5: 下载模型文件

#### 方法 1: 手动下载

1. 下载: https://myshell-public-repo-host.s3.amazonaws.com/openvoice/checkpoints_v2_0417.zip
2. 解压到项目目录的 `checkpoints_v2/` 文件夹

#### 方法 2: 使用 Python 脚本

```python
import requests
import zipfile
import os

url = "https://myshell-public-repo-host.s3.amazonaws.com/openvoice/checkpoints_v2_0417.zip"
print("下载模型文件...")
response = requests.get(url)

with open("checkpoints_v2.zip", "wb") as f:
    f.write(response.content)

print("解压...")
with zipfile.ZipFile("checkpoints_v2.zip", "r") as zip_ref:
    zip_ref.extractall(".")

os.remove("checkpoints_v2.zip")
print("✅ 完成！")
```

### 步骤 6: 验证安装

```python
python test_simple_convert.py
```

如果成功生成音频文件，说明安装成功！

---

## 启动服务器

### 方法 1: 直接运行

```bash
python api_server_fastapi.py
```

### 方法 2: 使用 uvicorn（推荐）

```bash
# 开发环境（自动重载）
uvicorn api_server_fastapi:app --host 0.0.0.0 --port 5000 --reload

# 生产环境（多进程）
uvicorn api_server_fastapi:app --host 0.0.0.0 --port 5000 --workers 4
```

### 方法 3: Windows 批处理脚本

创建 `start_server.bat`:

```batch
@echo off
echo Starting OpenVoice GPU API Server...
cd /d "%~dp0"

if not exist venv (
    echo Creating virtual environment...
    python -m venv venv
)

call venv\Scripts\activate
python api_server_fastapi.py

pause
```

### 访问 API 文档

启动后访问:
- **Swagger UI**: http://localhost:5000/docs
- **ReDoc**: http://localhost:5000/redoc

---

## API 使用示例

### 1. 健康检查

```bash
curl http://localhost:5000/api/health
```

**响应**:
```json
{
  "status": "ok",
  "device": "cuda",
  "gpu_available": true,
  "timestamp": "2025-11-13T12:00:00"
}
```

### 2. 服务器信息

```bash
curl http://localhost:5000/api/info
```

**响应**:
```json
{
  "device": "cuda",
  "gpu_available": true,
  "model_path": "checkpoints_v2/converter",
  "gpu_name": "NVIDIA GeForce RTX 3060",
  "gpu_memory_total": "12.00 GB",
  "gpu_memory_allocated": "0.85 GB"
}
```

### 3. 音色转换（基础用法）

```bash
curl -X POST http://localhost:5000/api/convert \
  -F "source_audio=@video_audio.mp3" \
  -F "target_audio=@my_voice.mp3" \
  -F "tau=0.3" \
  -o output.wav
```

### 4. 提取音色（用于缓存）

```bash
curl -X POST http://localhost:5000/api/extract_tone \
  -F "audio_file=@my_voice.mp3" \
  -F "user_id=user_123"
```

**响应**:
```json
{
  "tone_id": "a1b2c3d4e5f6...",
  "user_id": "user_123",
  "message": "音色特征已提取并缓存"
}
```

### 5. 使用缓存的音色转换（更快）

```bash
curl -X POST http://localhost:5000/api/convert_with_cache \
  -F "source_audio=@video_audio.mp3" \
  -F "user_id=user_123" \
  -F "tau=0.3" \
  -o output.wav
```

### Python 客户端示例

```python
import requests

# 基础转换
with open('video_audio.mp3', 'rb') as source, \
     open('my_voice.mp3', 'rb') as target:

    files = {
        'source_audio': source,
        'target_audio': target
    }
    data = {'tau': 0.3}

    response = requests.post(
        'http://localhost:5000/api/convert',
        files=files,
        data=data
    )

    with open('output.wav', 'wb') as f:
        f.write(response.content)

print("✅ 转换完成！")
```

### JavaScript 客户端示例

```javascript
// 使用 FormData 上传文件
const formData = new FormData();
formData.append('source_audio', sourceAudioFile);
formData.append('target_audio', targetAudioFile);
formData.append('tau', '0.3');

fetch('http://localhost:5000/api/convert', {
  method: 'POST',
  body: formData
})
.then(response => response.blob())
.then(blob => {
  // 下载转换后的音频
  const url = window.URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = 'converted.wav';
  a.click();
});
```

---

## 性能优化

### 1. GPU 显存优化

```python
# 在 api_server_fastapi.py 中添加
import torch
torch.cuda.empty_cache()  # 清空缓存

# 使用混合精度
torch.backends.cudnn.benchmark = True
```

### 2. 批处理优化

对于多个文件的转换，使用批处理可以提高效率：

```python
# 批量转换（伪代码）
batch_size = 4
for i in range(0, len(files), batch_size):
    batch = files[i:i+batch_size]
    # 批量处理
```

### 3. 缓存策略

**音色特征缓存**:
- 用户首次上传音频 → 提取音色特征 → 缓存到磁盘
- 后续使用 `user_id` 或 `tone_id` 直接加载缓存
- 缓存文件大小：约 3-5 KB/用户

**Redis 缓存**（可选）:

```bash
pip install redis

# 修改 api_server_fastapi.py
import redis
r = redis.Redis(host='localhost', port=6379, db=0)

# 缓存音色特征
r.set(f"tone:{user_id}", tone_embedding_bytes)
```

### 4. 负载均衡

**使用 Nginx**:

```nginx
upstream openvoice_backend {
    server 127.0.0.1:5000;
    server 127.0.0.1:5001;
    server 127.0.0.1:5002;
    server 127.0.0.1:5003;
}

server {
    listen 80;
    server_name api.example.com;

    location / {
        proxy_pass http://openvoice_backend;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }
}
```

---

## 生产环境部署

### 使用 systemd (Linux)

创建 `/etc/systemd/system/openvoice-api.service`:

```ini
[Unit]
Description=OpenVoice GPU API Server
After=network.target

[Service]
Type=simple
User=your_user
WorkingDirectory=/path/to/OpenVoice
Environment="PATH=/path/to/venv/bin"
ExecStart=/path/to/venv/bin/uvicorn api_server_fastapi:app --host 0.0.0.0 --port 5000 --workers 4
Restart=always

[Install]
WantedBy=multi-user.target
```

启动服务:

```bash
sudo systemctl daemon-reload
sudo systemctl start openvoice-api
sudo systemctl enable openvoice-api
sudo systemctl status openvoice-api
```

### 使用 Docker

创建 `Dockerfile`:

```dockerfile
FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04

# 安装 Python
RUN apt-get update && apt-get install -y python3 python3-pip

# 设置工作目录
WORKDIR /app

# 复制项目文件
COPY . /app

# 安装依赖
RUN pip3 install --no-cache-dir -r requirements.txt

# 下载模型（如果需要）
# RUN python3 download_models.py

# 暴露端口
EXPOSE 5000

# 启动服务
CMD ["uvicorn", "api_server_fastapi:app", "--host", "0.0.0.0", "--port", "5000"]
```

构建并运行:

```bash
# 构建镜像
docker build -t openvoice-api .

# 运行容器（GPU 支持）
docker run --gpus all -p 5000:5000 openvoice-api
```

### 使用 HTTPS (Let's Encrypt)

```bash
# 安装 certbot
sudo apt-get install certbot python3-certbot-nginx

# 获取证书
sudo certbot --nginx -d api.example.com

# 自动续期
sudo certbot renew --dry-run
```

---

## 故障排除

### 问题 1: CUDA 不可用

**症状**: `torch.cuda.is_available()` 返回 `False`

**解决方法**:
1. 检查 NVIDIA 驱动: `nvidia-smi`
2. 重新安装 PyTorch GPU 版本
3. 检查 CUDA 版本兼容性

### 问题 2: GPU 显存不足

**症状**: `CUDA out of memory`

**解决方法**:
```python
# 减小批处理大小
# 清空缓存
import torch
torch.cuda.empty_cache()

# 使用 CPU 模式
CONFIG['DEVICE'] = 'cpu'
```

### 问题 3: 转换速度慢

**原因**:
- 使用 CPU 而非 GPU
- 未启用缓存
- 音频文件过大

**解决方法**:
- 确认 GPU 可用
- 启用音色缓存
- 预处理音频（降采样、裁剪）

### 问题 4: 端口被占用

**症状**: `Address already in use`

**解决方法**:
```bash
# Windows
netstat -ano | findstr :5000
taskkill /PID <PID> /F

# Linux
lsof -i :5000
kill -9 <PID>
```

### 问题 5: 文件上传失败

**症状**: `413 Request Entity Too Large`

**解决方法**:
```python
# 修改 api_server_fastapi.py
CONFIG['MAX_FILE_SIZE'] = 100 * 1024 * 1024  # 100MB
```

---

## 监控和日志

### 添加日志

```python
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('openvoice_api.log'),
        logging.StreamHandler()
    ]
)
```

### GPU 监控

```bash
# 实时监控 GPU 使用率
watch -n 1 nvidia-smi

# 监控显存使用
python -c "import torch; print(f'Memory: {torch.cuda.memory_allocated()/1024**3:.2f}GB / {torch.cuda.get_device_properties(0).total_memory/1024**3:.2f}GB')"
```

---

## 安全建议

1. **API 认证**: 添加 API Key 验证
2. **速率限制**: 防止滥用
3. **文件验证**: 检查上传文件的内容
4. **HTTPS**: 使用加密传输
5. **防火墙**: 限制访问 IP

---

## 总结

✅ GPU 环境配置完成
✅ FastAPI 服务器部署成功
✅ 自动生成 API 文档（Swagger）
✅ 支持音色缓存
✅ 生产环境就绪

**下一步**:
- 集成到你的应用
- 添加用户认证
- 监控和日志
- 性能测试

**获取帮助**:
- GitHub Issues: https://github.com/myshell-ai/OpenVoice/issues
- 文档: https://research.myshell.ai/open-voice
