#!/usr/bin/env python3
"""
OpenVoice GPU API 服务器 (FastAPI 版本)

功能：
- 使用本地 GPU 进行音色转换
- 提供 RESTful API 接口
- 自动生成 Swagger API 文档
- 支持多用户并发处理
- 音色特征缓存

运行：
    pip install fastapi uvicorn python-multipart
    python api_server_fastapi.py

或使用 uvicorn:
    uvicorn api_server_fastapi:app --host 0.0.0.0 --port 5000 --reload

访问 API 文档：
    http://localhost:5000/docs (Swagger UI)
    http://localhost:5000/redoc (ReDoc)

测试：
    curl -X POST http://localhost:5000/api/convert \
         -F "source_audio=@video_audio.mp3" \
         -F "target_audio=@user_voice.mp3"
"""

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import os
import torch
import librosa
import soundfile
import hashlib
import json
from datetime import datetime
import uuid
import traceback
import uvicorn

from openvoice.mel_processing import spectrogram_torch
from openvoice import utils
from openvoice.models import SynthesizerTrn

# ==================== 配置 ====================
CONFIG = {
    'MODEL_PATH': 'checkpoints_v2/converter',
    'UPLOAD_FOLDER': 'uploads',
    'OUTPUT_FOLDER': 'outputs_api',
    'CACHE_FOLDER': 'tone_cache',
    'MAX_FILE_SIZE': 50 * 1024 * 1024,  # 50MB
    'ALLOWED_EXTENSIONS': {'mp3', 'wav', 'm4a', 'flac', 'ogg'},
    'DEVICE': 'cuda' if torch.cuda.is_available() else 'cpu',
    'PORT': 5000,
    'HOST': '0.0.0.0'  # 允许外部访问
}

# 创建必要的目录
for folder in ['UPLOAD_FOLDER', 'OUTPUT_FOLDER', 'CACHE_FOLDER']:
    os.makedirs(CONFIG[folder], exist_ok=True)

# ==================== FastAPI 应用 ====================
app = FastAPI(
    title="OpenVoice GPU API Server",
    description="音色转换 API 服务 - 使用本地 GPU 进行高性能音频处理",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS 配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境应该限制具体域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==================== 数据模型 ====================
class HealthResponse(BaseModel):
    status: str
    device: str
    gpu_available: bool
    timestamp: str

class ServerInfo(BaseModel):
    device: str
    gpu_available: bool
    model_path: str
    max_file_size: int
    allowed_formats: list
    gpu_name: Optional[str] = None
    gpu_memory_total: Optional[str] = None
    gpu_memory_allocated: Optional[str] = None

class ToneExtractionResponse(BaseModel):
    tone_id: str
    user_id: Optional[str] = None
    message: str

# ==================== 全局模型加载 ====================
print("=" * 70)
print("🚀 初始化 OpenVoice GPU 服务器 (FastAPI)")
print("=" * 70)

class VoiceConverter:
    """音色转换器（单例模式）"""
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return

        print(f"\n📌 设备: {CONFIG['DEVICE']}")
        if CONFIG['DEVICE'] == 'cuda':
            print(f"   GPU: {torch.cuda.get_device_name(0)}")
            print(f"   显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")

        print(f"\n📦 加载模型: {CONFIG['MODEL_PATH']}")

        # 加载配置
        config_path = f"{CONFIG['MODEL_PATH']}/config.json"
        self.hps = utils.get_hparams_from_file(config_path)

        # 加载模型
        self.model = SynthesizerTrn(
            len(getattr(self.hps, 'symbols', [])),
            self.hps.data.filter_length // 2 + 1,
            n_speakers=self.hps.data.n_speakers,
            **self.hps.model,
        ).to(CONFIG['DEVICE'])

        self.model.eval()

        # 加载权重
        checkpoint_path = f"{CONFIG['MODEL_PATH']}/checkpoint.pth"
        checkpoint_dict = torch.load(checkpoint_path, map_location=torch.device(CONFIG['DEVICE']))
        self.model.load_state_dict(checkpoint_dict['model'], strict=False)

        print("✅ 模型加载完成\n")
        self._initialized = True

    def extract_tone(self, audio_path, use_cache=True):
        """提取音色特征"""
        # 生成缓存键
        cache_key = self._get_cache_key(audio_path)
        cache_path = f"{CONFIG['CACHE_FOLDER']}/{cache_key}.pth"

        # 检查缓存
        if use_cache and os.path.exists(cache_path):
            print(f"   📦 使用缓存: {cache_key[:12]}...")
            return torch.load(cache_path).to(CONFIG['DEVICE']), cache_key

        # 提取音色
        print(f"   🎵 提取音色: {os.path.basename(audio_path)}")
        audio_ref, sr = librosa.load(audio_path, sr=self.hps.data.sampling_rate)
        y = torch.FloatTensor(audio_ref).to(CONFIG['DEVICE']).unsqueeze(0)

        y_spec = spectrogram_torch(
            y, self.hps.data.filter_length,
            self.hps.data.sampling_rate,
            self.hps.data.hop_length,
            self.hps.data.win_length,
            center=False
        ).to(CONFIG['DEVICE'])

        with torch.no_grad():
            tone_embedding = self.model.ref_enc(y_spec.transpose(1, 2)).unsqueeze(-1)

        # 保存缓存
        if use_cache:
            torch.save(tone_embedding.cpu(), cache_path)
            print(f"   💾 缓存已保存: {cache_key[:12]}...")

        return tone_embedding, cache_key

    def convert(self, source_audio_path, target_tone_embedding, output_path, tau=0.3):
        """执行音色转换"""
        print(f"   🔄 转换音频: {os.path.basename(source_audio_path)}")

        # 加载源音频
        audio, sr = librosa.load(source_audio_path, sr=self.hps.data.sampling_rate)
        audio = torch.FloatTensor(audio).to(CONFIG['DEVICE']).unsqueeze(0)

        # 生成频谱图
        spec = spectrogram_torch(
            audio, self.hps.data.filter_length,
            self.hps.data.sampling_rate,
            self.hps.data.hop_length,
            self.hps.data.win_length,
            center=False
        ).to(CONFIG['DEVICE'])

        spec_lengths = torch.LongTensor([spec.size(-1)]).to(CONFIG['DEVICE'])

        # 提取源音色
        source_tone, _ = self.extract_tone(source_audio_path, use_cache=False)

        # 执行转换
        with torch.no_grad():
            audio_converted = self.model.voice_conversion(
                spec, spec_lengths,
                sid_src=source_tone,
                sid_tgt=target_tone_embedding,
                tau=tau
            )[0][0, 0].data.cpu().float().numpy()

        # 保存输出
        soundfile.write(output_path, audio_converted, self.hps.data.sampling_rate)
        print(f"   ✅ 转换完成: {output_path}")

        return output_path

    @staticmethod
    def _get_cache_key(file_path):
        """生成文件缓存键"""
        with open(file_path, 'rb') as f:
            file_hash = hashlib.md5(f.read()).hexdigest()
        return file_hash

# 初始化全局转换器
converter = VoiceConverter()

# ==================== 辅助函数 ====================

def allowed_file(filename: str) -> bool:
    """检查文件扩展名"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in CONFIG['ALLOWED_EXTENSIONS']

async def save_uploaded_file(file: UploadFile) -> str:
    """保存上传的文件"""
    if not file or not file.filename:
        raise HTTPException(status_code=400, detail="无效的文件")

    if not allowed_file(file.filename):
        raise HTTPException(status_code=400, detail="不支持的文件格式")

    # 生成唯一文件名
    ext = file.filename.rsplit('.', 1)[1].lower()
    unique_filename = f"{uuid.uuid4()}.{ext}"
    file_path = os.path.join(CONFIG['UPLOAD_FOLDER'], unique_filename)

    # 保存文件
    with open(file_path, 'wb') as f:
        content = await file.read()
        f.write(content)

    return file_path

# ==================== API 路由 ====================

@app.get("/", tags=["根路径"])
async def root():
    """API 根路径"""
    return {
        "message": "OpenVoice GPU API Server",
        "version": "2.0.0",
        "docs": "/docs",
        "health": "/api/health",
        "info": "/api/info"
    }

@app.get("/api/health", response_model=HealthResponse, tags=["系统"])
async def health_check():
    """
    健康检查

    返回服务器运行状态
    """
    return HealthResponse(
        status="ok",
        device=CONFIG['DEVICE'],
        gpu_available=torch.cuda.is_available(),
        timestamp=datetime.now().isoformat()
    )

@app.get("/api/info", response_model=ServerInfo, tags=["系统"])
async def server_info():
    """
    服务器信息

    返回服务器配置和 GPU 信息
    """
    info = ServerInfo(
        device=CONFIG['DEVICE'],
        gpu_available=torch.cuda.is_available(),
        model_path=CONFIG['MODEL_PATH'],
        max_file_size=CONFIG['MAX_FILE_SIZE'],
        allowed_formats=list(CONFIG['ALLOWED_EXTENSIONS'])
    )

    if torch.cuda.is_available():
        info.gpu_name = torch.cuda.get_device_name(0)
        info.gpu_memory_total = f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB"
        info.gpu_memory_allocated = f"{torch.cuda.memory_allocated(0) / 1024**3:.2f} GB"

    return info

@app.post("/api/convert", tags=["音色转换"])
async def convert_voice(
    source_audio: UploadFile = File(..., description="源音频文件（视频音轨）"),
    target_audio: UploadFile = File(..., description="目标音频文件（用户声音样本，3-10秒）"),
    tau: float = Form(0.3, description="转换强度 (0.1-1.0)"),
    use_cache: bool = Form(True, description="是否使用缓存")
):
    """
    音色转换 API

    - **source_audio**: 源音频文件（要被转换的音频，通常是视频音轨）
    - **target_audio**: 目标音频文件（用户声音样本，建议 3-10 秒）
    - **tau**: 转换强度，范围 0.1-1.0，默认 0.3
    - **use_cache**: 是否使用音色缓存，默认 true

    返回转换后的 WAV 音频文件
    """
    try:
        print("\n" + "=" * 70)
        print(f"📥 收到转换请求: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

        # 保存上传的文件
        source_path = await save_uploaded_file(source_audio)
        target_path = await save_uploaded_file(target_audio)

        print(f"   源音频: {source_audio.filename}")
        print(f"   目标音色: {target_audio.filename}")
        print(f"   转换强度: {tau}")

        # 提取目标音色
        print("\n🎯 步骤 1/2: 提取目标音色特征")
        target_tone, _ = converter.extract_tone(target_path, use_cache=use_cache)

        # 执行转换
        print("\n🎯 步骤 2/2: 执行音色转换")
        output_filename = f"converted_{uuid.uuid4()}.wav"
        output_path = os.path.join(CONFIG['OUTPUT_FOLDER'], output_filename)

        converter.convert(source_path, target_tone, output_path, tau=tau)

        # 清理上传的文件
        os.remove(source_path)
        os.remove(target_path)

        print(f"\n✅ 转换成功！")
        print("=" * 70)

        # 返回文件
        return FileResponse(
            path=output_path,
            media_type='audio/wav',
            filename=output_filename
        )

    except Exception as e:
        print(f"\n❌ 错误: {str(e)}")
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/extract_tone", response_model=ToneExtractionResponse, tags=["音色管理"])
async def extract_tone(
    audio_file: UploadFile = File(..., description="用户声音样本（3-10秒）"),
    user_id: Optional[str] = Form(None, description="用户ID（可选）")
):
    """
    提取并缓存音色特征

    用于预先提取用户的音色特征并缓存，后续可以直接使用 tone_id 或 user_id 进行转换

    - **audio_file**: 用户声音样本，建议 3-10 秒
    - **user_id**: 可选的用户ID，用于后续通过 user_id 调用

    返回音色ID，可用于后续的 convert_with_cache 调用
    """
    try:
        # 保存上传的文件
        audio_path = await save_uploaded_file(audio_file)

        # 提取音色
        tone_embedding, tone_id = converter.extract_tone(audio_path, use_cache=True)

        # 如果提供了 user_id，创建映射
        if user_id:
            mapping_path = f"{CONFIG['CACHE_FOLDER']}/user_mapping.json"
            mapping = {}
            if os.path.exists(mapping_path):
                with open(mapping_path, 'r') as f:
                    mapping = json.load(f)

            mapping[user_id] = tone_id

            with open(mapping_path, 'w') as f:
                json.dump(mapping, f, indent=2)

        # 清理上传的文件
        os.remove(audio_path)

        return ToneExtractionResponse(
            tone_id=tone_id,
            user_id=user_id,
            message='音色特征已提取并缓存'
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/convert_with_cache", tags=["音色转换"])
async def convert_with_cached_tone(
    source_audio: UploadFile = File(..., description="源音频文件"),
    tone_id: Optional[str] = Form(None, description="音色ID（从 extract_tone 获取）"),
    user_id: Optional[str] = Form(None, description="用户ID（二选一）"),
    tau: float = Form(0.3, description="转换强度 (0.1-1.0)")
):
    """
    使用缓存的音色进行转换

    使用预先提取并缓存的音色特征进行转换，速度更快

    - **source_audio**: 源音频文件
    - **tone_id**: 音色ID（与 user_id 二选一）
    - **user_id**: 用户ID（与 tone_id 二选一）
    - **tau**: 转换强度

    需要先调用 extract_tone 提取音色特征
    """
    try:
        # 如果提供了 user_id，查找对应的 tone_id
        if user_id and not tone_id:
            mapping_path = f"{CONFIG['CACHE_FOLDER']}/user_mapping.json"
            if os.path.exists(mapping_path):
                with open(mapping_path, 'r') as f:
                    mapping = json.load(f)
                tone_id = mapping.get(user_id)

        if not tone_id:
            raise HTTPException(
                status_code=400,
                detail='未找到音色缓存，请先调用 /api/extract_tone'
            )

        # 加载缓存的音色
        cache_path = f"{CONFIG['CACHE_FOLDER']}/{tone_id}.pth"
        if not os.path.exists(cache_path):
            raise HTTPException(status_code=404, detail='音色缓存不存在')

        target_tone = torch.load(cache_path).to(CONFIG['DEVICE'])

        # 保存源音频
        source_path = await save_uploaded_file(source_audio)

        # 执行转换
        output_filename = f"converted_{uuid.uuid4()}.wav"
        output_path = os.path.join(CONFIG['OUTPUT_FOLDER'], output_filename)

        converter.convert(source_path, target_tone, output_path, tau=tau)

        # 清理
        os.remove(source_path)

        return FileResponse(
            path=output_path,
            media_type='audio/wav',
            filename=output_filename
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ==================== 启动事件 ====================

@app.on_event("startup")
async def startup_event():
    """服务器启动时执行"""
    print("\n" + "=" * 70)
    print("✅ FastAPI 服务器已启动")
    print("=" * 70)
    print(f"\n📡 访问地址:")
    print(f"   API 文档 (Swagger): http://{CONFIG['HOST']}:{CONFIG['PORT']}/docs")
    print(f"   API 文档 (ReDoc):   http://{CONFIG['HOST']}:{CONFIG['PORT']}/redoc")
    print(f"   健康检查:           http://{CONFIG['HOST']}:{CONFIG['PORT']}/api/health")
    print("\n" + "=" * 70)

@app.on_event("shutdown")
async def shutdown_event():
    """服务器关闭时执行"""
    print("\n🛑 服务器正在关闭...")

# ==================== 主函数 ====================

if __name__ == '__main__':
    print("\n" + "=" * 70)
    print("🌐 启动 FastAPI 服务器")
    print("=" * 70)
    print(f"\n   设备: {CONFIG['DEVICE']}")
    print(f"   地址: http://{CONFIG['HOST']}:{CONFIG['PORT']}")
    print("\n   按 Ctrl+C 停止服务器\n")

    uvicorn.run(
        app,
        host=CONFIG['HOST'],
        port=CONFIG['PORT'],
        log_level="info"
    )
