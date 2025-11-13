# OpenVoice GPU API 服务器

将本地 GPU 作为音色转换服务器，为外部应用提供 RESTful API 接口。

## 🚀 快速开始（Windows）

### 一键安装

```cmd
# 以管理员身份运行
setup_windows_gpu.bat
```

### 启动服务器

```cmd
start_api_server.bat
```

### 访问 API 文档

打开浏览器访问：http://localhost:5000/docs

---

## 📚 主要文件

| 文件 | 说明 |
|------|------|
| `api_server_fastapi.py` | FastAPI 服务器（推荐） |
| `api_server.py` | Flask 服务器（备选） |
| `api_client_test.py` | API 客户端测试脚本 |
| `setup_windows_gpu.bat` | Windows 一键安装脚本 |
| `start_api_server.bat` | Windows 启动脚本 |
| `GPU_DEPLOYMENT_GUIDE.md` | 完整部署指南 |
| `requirements_api.txt` | Python 依赖列表 |

---

## 🔧 手动安装（所有平台）

### 1. 安装 PyTorch GPU 版本

```bash
# CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 2. 安装依赖

```bash
pip install fastapi uvicorn python-multipart
pip install librosa soundfile pydub
pip install typeguard inflect unidecode pypinyin cn2an
```

### 3. 下载模型

```bash
# 自动下载
python -c "import requests, zipfile; r=requests.get('https://myshell-public-repo-host.s3.amazonaws.com/openvoice/checkpoints_v2_0417.zip'); open('model.zip','wb').write(r.content); zipfile.ZipFile('model.zip').extractall('.')"
```

或手动下载：
- https://myshell-public-repo-host.s3.amazonaws.com/openvoice/checkpoints_v2_0417.zip
- 解压到 `checkpoints_v2/` 目录

### 4. 验证 GPU

```python
import torch
print(f"GPU 可用: {torch.cuda.is_available()}")
print(f"设备: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
```

### 5. 启动服务器

```bash
# 方式 1: 直接运行
python api_server_fastapi.py

# 方式 2: 使用 uvicorn（推荐）
uvicorn api_server_fastapi:app --host 0.0.0.0 --port 5000 --reload
```

---

## 📡 API 端点

### 健康检查

```bash
GET /api/health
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

### 服务器信息

```bash
GET /api/info
```

**响应**:
```json
{
  "device": "cuda",
  "gpu_name": "NVIDIA GeForce RTX 3060",
  "gpu_memory_total": "12.00 GB"
}
```

### 音色转换（基础）

```bash
POST /api/convert
```

**参数**:
- `source_audio`: 源音频文件（视频音轨）
- `target_audio`: 目标音频（用户声音样本，3-10秒）
- `tau`: 转换强度 (0.1-1.0，默认 0.3)

**示例**:
```bash
curl -X POST http://localhost:5000/api/convert \
  -F "source_audio=@video.mp3" \
  -F "target_audio=@voice.mp3" \
  -F "tau=0.3" \
  -o output.wav
```

### 提取音色（用于缓存）

```bash
POST /api/extract_tone
```

**参数**:
- `audio_file`: 用户声音样本
- `user_id`: 用户ID（可选）

**示例**:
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

### 使用缓存转换（推荐，更快）

```bash
POST /api/convert_with_cache
```

**参数**:
- `source_audio`: 源音频文件
- `user_id`: 用户ID（与 tone_id 二选一）
- `tone_id`: 音色ID（与 user_id 二选一）
- `tau`: 转换强度

**示例**:
```bash
curl -X POST http://localhost:5000/api/convert_with_cache \
  -F "source_audio=@video.mp3" \
  -F "user_id=user_123" \
  -F "tau=0.3" \
  -o output.wav
```

---

## 💻 客户端调用示例

### Python

```python
import requests

# 方式 1: 基础转换
with open('video.mp3', 'rb') as src, open('voice.mp3', 'rb') as tgt:
    files = {
        'source_audio': src,
        'target_audio': tgt
    }
    response = requests.post('http://localhost:5000/api/convert', files=files)

    with open('output.wav', 'wb') as f:
        f.write(response.content)

# 方式 2: 使用缓存（更快）
# 第一步：提取用户音色（只需一次）
with open('my_voice.mp3', 'rb') as f:
    files = {'audio_file': f}
    data = {'user_id': 'user_123'}
    response = requests.post('http://localhost:5000/api/extract_tone', files=files, data=data)
    print(response.json())  # {'tone_id': '...', 'user_id': 'user_123'}

# 第二步：使用缓存转换（后续多次调用）
with open('video.mp3', 'rb') as f:
    files = {'source_audio': f}
    data = {'user_id': 'user_123', 'tau': 0.3}
    response = requests.post('http://localhost:5000/api/convert_with_cache', files=files, data=data)

    with open('output.wav', 'wb') as f:
        f.write(response.content)
```

### JavaScript

```javascript
// 基础转换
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
  const url = window.URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = 'converted.wav';
  a.click();
});
```

### cURL

```bash
# 基础转换
curl -X POST http://localhost:5000/api/convert \
  -F "source_audio=@video.mp3" \
  -F "target_audio=@voice.mp3" \
  -o output.wav

# 提取音色
curl -X POST http://localhost:5000/api/extract_tone \
  -F "audio_file=@voice.mp3" \
  -F "user_id=user_123"

# 使用缓存转换
curl -X POST http://localhost:5000/api/convert_with_cache \
  -F "source_audio=@video.mp3" \
  -F "user_id=user_123" \
  -o output.wav
```

---

## 🎯 工作流程

### 典型应用场景

```
1. 用户上传视频 + 音频样本（网页/App）
   ↓
2. 前端调用 /api/extract_tone 提取音色（首次）
   ↓
3. 后端缓存用户音色特征（~5KB）
   ↓
4. 用户每次上传新视频时：
   a. 提取视频音轨
   b. 调用 /api/convert_with_cache 转换
   c. 合成新视频
   ↓
5. 返回处理后的视频
```

### 性能优势

| 方式 | 首次 | 后续 | 说明 |
|------|------|------|------|
| 基础转换 | 5-10秒 | 5-10秒 | 每次都提取音色 |
| 缓存转换 | 5-10秒 | 2-3秒 | 音色特征缓存 |

---

## ⚡ 性能参数

### 处理速度（RTX 3060）

| 音频时长 | CPU | GPU (RTX 3060) | GPU (RTX 4090) |
|---------|-----|----------------|----------------|
| 10秒 | ~30秒 | ~3秒 | ~1秒 |
| 1分钟 | ~3分钟 | ~15秒 | ~5秒 |
| 5分钟 | ~15分钟 | ~1分钟 | ~20秒 |

### 并发处理

```bash
# 单进程
uvicorn api_server_fastapi:app --host 0.0.0.0 --port 5000

# 多进程（4个 worker）
uvicorn api_server_fastapi:app --host 0.0.0.0 --port 5000 --workers 4
```

### 音色缓存

- **缓存大小**: ~3-5 KB/用户
- **支持用户数**: 理论上无限
- **缓存位置**: `tone_cache/` 目录

---

## 🔒 生产环境建议

### 1. 添加 API 认证

```python
from fastapi import Header, HTTPException

async def verify_api_key(x_api_key: str = Header(...)):
    if x_api_key != "your-secret-api-key":
        raise HTTPException(status_code=401, detail="Invalid API Key")
    return x_api_key

# 在路由中使用
@app.post("/api/convert")
async def convert_voice(api_key: str = Depends(verify_api_key), ...):
    ...
```

### 2. 速率限制

```bash
pip install slowapi

from slowapi import Limiter
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter

@app.post("/api/convert")
@limiter.limit("10/minute")  # 每分钟最多 10 次
async def convert_voice(...):
    ...
```

### 3. 使用 HTTPS

```bash
# 使用 Let's Encrypt
sudo apt-get install certbot
sudo certbot certonly --standalone -d api.example.com

# 启动服务器
uvicorn api_server_fastapi:app \
  --host 0.0.0.0 \
  --port 443 \
  --ssl-keyfile=/etc/letsencrypt/live/api.example.com/privkey.pem \
  --ssl-certfile=/etc/letsencrypt/live/api.example.com/fullchain.pem
```

### 4. 反向代理（Nginx）

```nginx
server {
    listen 80;
    server_name api.example.com;

    location / {
        proxy_pass http://127.0.0.1:5000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;

        # 文件上传大小限制
        client_max_body_size 50M;
    }
}
```

---

## 📊 监控和日志

### GPU 监控

```bash
# 实时监控
watch -n 1 nvidia-smi

# 显存使用
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
```

### 日志配置

```python
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('api.log'),
        logging.StreamHandler()
    ]
)
```

---

## 🐛 故障排除

### GPU 不可用

```bash
# 检查驱动
nvidia-smi

# 检查 PyTorch
python -c "import torch; print(torch.cuda.is_available())"

# 重新安装 PyTorch GPU 版本
pip uninstall torch torchvision torchaudio
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### 端口被占用

```bash
# Windows
netstat -ano | findstr :5000
taskkill /PID <PID> /F

# Linux
lsof -i :5000
kill -9 <PID>

# 使用其他端口
uvicorn api_server_fastapi:app --host 0.0.0.0 --port 8000
```

### 文件上传失败

修改 `api_server_fastapi.py`:

```python
CONFIG['MAX_FILE_SIZE'] = 100 * 1024 * 1024  # 100MB
```

---

## 📖 更多文档

- **完整部署指南**: `GPU_DEPLOYMENT_GUIDE.md`
- **测试报告**: `TEST_RESULTS.md`
- **API 文档**: http://localhost:5000/docs（启动后访问）

---

## ❓ 常见问题

**Q: CPU 模式能用吗？**
A: 可以，但速度慢很多（约 10-30 倍）。建议使用 GPU。

**Q: 支持哪些音频格式？**
A: MP3, WAV, M4A, FLAC, OGG

**Q: 音色样本需要多长？**
A: 建议 3-10 秒，清晰、无背景噪音

**Q: 可以同时处理多个请求吗？**
A: 可以，使用多进程模式：`--workers 4`

**Q: 如何提高处理速度？**
A: 1) 使用 GPU 2) 启用音色缓存 3) 使用多进程

**Q: 支持视频吗？**
A: 需要先提取音轨，参考 FFmpeg：
```bash
ffmpeg -i video.mp4 -q:a 0 -map a audio.mp3
```

---

## 📞 获取帮助

- **GitHub**: https://github.com/myshell-ai/OpenVoice
- **文档**: https://research.myshell.ai/open-voice
- **Issues**: https://github.com/myshell-ai/OpenVoice/issues

---

## ⚖️ 许可证

MIT License - 可免费用于商业和研究用途

**注意**: 请负责任地使用，遵守当地法律法规，不得用于欺诈或冒充他人。
