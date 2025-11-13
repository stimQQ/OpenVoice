#!/usr/bin/env python3
"""
OpenVoice GPU API 服务器

功能：
- 使用本地 GPU 进行音色转换
- 提供 RESTful API 接口
- 支持多用户并发处理
- 音色特征缓存

运行：
    python api_server.py

测试：
    curl -X POST http://localhost:5000/api/convert \
         -F "source_audio=@video_audio.mp3" \
         -F "target_audio=@user_voice.mp3"
"""

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import os
import torch
import librosa
import soundfile
import hashlib
import json
from datetime import datetime
from pathlib import Path
import uuid
import traceback

from openvoice.mel_processing import spectrogram_torch
from openvoice import utils
from openvoice.models import SynthesizerTrn

# ==================== 配置 ====================
app = Flask(__name__)
CORS(app)  # 允许跨域请求

# 配置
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

# ==================== 全局模型加载 ====================
print("=" * 70)
print("🚀 初始化 OpenVoice GPU 服务器")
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
            return torch.load(cache_path).to(CONFIG['DEVICE'])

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

        return tone_embedding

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
        source_tone = self.extract_tone(source_audio_path, use_cache=False)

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

def allowed_file(filename):
    """检查文件扩展名"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in CONFIG['ALLOWED_EXTENSIONS']

def save_uploaded_file(file):
    """保存上传的文件"""
    if not file or file.filename == '':
        return None

    if not allowed_file(file.filename):
        return None

    # 生成唯一文件名
    ext = file.filename.rsplit('.', 1)[1].lower()
    unique_filename = f"{uuid.uuid4()}.{ext}"
    file_path = os.path.join(CONFIG['UPLOAD_FOLDER'], unique_filename)

    file.save(file_path)
    return file_path

# ==================== API 路由 ====================

@app.route('/api/health', methods=['GET'])
def health_check():
    """健康检查"""
    return jsonify({
        'status': 'ok',
        'device': CONFIG['DEVICE'],
        'gpu_available': torch.cuda.is_available(),
        'timestamp': datetime.now().isoformat()
    })

@app.route('/api/info', methods=['GET'])
def server_info():
    """服务器信息"""
    info = {
        'device': CONFIG['DEVICE'],
        'gpu_available': torch.cuda.is_available(),
        'model_path': CONFIG['MODEL_PATH'],
        'max_file_size': CONFIG['MAX_FILE_SIZE'],
        'allowed_formats': list(CONFIG['ALLOWED_EXTENSIONS']),
    }

    if torch.cuda.is_available():
        info['gpu_name'] = torch.cuda.get_device_name(0)
        info['gpu_memory_total'] = f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB"
        info['gpu_memory_allocated'] = f"{torch.cuda.memory_allocated(0) / 1024**3:.2f} GB"

    return jsonify(info)

@app.route('/api/convert', methods=['POST'])
def convert_voice():
    """
    音色转换 API

    参数：
        source_audio: 源音频文件（视频音轨）
        target_audio: 目标音频文件（用户声音样本）
        tau: 转换强度 (0.1-1.0, 默认 0.3)
        use_cache: 是否使用缓存 (默认 true)

    返回：
        转换后的音频文件
    """
    try:
        print("\n" + "=" * 70)
        print(f"📥 收到转换请求: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

        # 检查文件
        if 'source_audio' not in request.files or 'target_audio' not in request.files:
            return jsonify({'error': '缺少必需的文件'}), 400

        source_file = request.files['source_audio']
        target_file = request.files['target_audio']

        # 获取参数
        tau = float(request.form.get('tau', 0.3))
        use_cache = request.form.get('use_cache', 'true').lower() == 'true'

        # 保存上传的文件
        source_path = save_uploaded_file(source_file)
        target_path = save_uploaded_file(target_file)

        if not source_path or not target_path:
            return jsonify({'error': '文件格式不支持'}), 400

        print(f"   源音频: {source_file.filename}")
        print(f"   目标音色: {target_file.filename}")
        print(f"   转换强度: {tau}")

        # 提取目标音色
        print("\n🎯 步骤 1/2: 提取目标音色特征")
        target_tone = converter.extract_tone(target_path, use_cache=use_cache)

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
        return send_file(
            output_path,
            mimetype='audio/wav',
            as_attachment=True,
            download_name=output_filename
        )

    except Exception as e:
        print(f"\n❌ 错误: {str(e)}")
        print(traceback.format_exc())
        return jsonify({'error': str(e)}), 500

@app.route('/api/extract_tone', methods=['POST'])
def extract_tone():
    """
    提取音色特征 API（用于缓存用户音色）

    参数：
        audio_file: 音频文件
        user_id: 用户ID（可选，用于命名缓存）

    返回：
        音色特征ID（可用于后续转换）
    """
    try:
        if 'audio_file' not in request.files:
            return jsonify({'error': '缺少音频文件'}), 400

        audio_file = request.files['audio_file']
        user_id = request.form.get('user_id', None)

        # 保存上传的文件
        audio_path = save_uploaded_file(audio_file)
        if not audio_path:
            return jsonify({'error': '文件格式不支持'}), 400

        # 提取音色
        tone_embedding = converter.extract_tone(audio_path, use_cache=True)

        # 生成音色ID
        tone_id = converter._get_cache_key(audio_path)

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

        return jsonify({
            'tone_id': tone_id,
            'user_id': user_id,
            'message': '音色特征已提取并缓存'
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/convert_with_cache', methods=['POST'])
def convert_with_cached_tone():
    """
    使用缓存的音色进行转换

    参数：
        source_audio: 源音频文件
        tone_id: 音色ID（从 extract_tone 获取）
        或
        user_id: 用户ID
    """
    try:
        if 'source_audio' not in request.files:
            return jsonify({'error': '缺少源音频文件'}), 400

        source_file = request.files['source_audio']
        tone_id = request.form.get('tone_id')
        user_id = request.form.get('user_id')
        tau = float(request.form.get('tau', 0.3))

        # 如果提供了 user_id，查找对应的 tone_id
        if user_id and not tone_id:
            mapping_path = f"{CONFIG['CACHE_FOLDER']}/user_mapping.json"
            if os.path.exists(mapping_path):
                with open(mapping_path, 'r') as f:
                    mapping = json.load(f)
                tone_id = mapping.get(user_id)

        if not tone_id:
            return jsonify({'error': '未找到音色缓存，请先调用 extract_tone'}), 400

        # 加载缓存的音色
        cache_path = f"{CONFIG['CACHE_FOLDER']}/{tone_id}.pth"
        if not os.path.exists(cache_path):
            return jsonify({'error': '音色缓存不存在'}), 404

        target_tone = torch.load(cache_path).to(CONFIG['DEVICE'])

        # 保存源音频
        source_path = save_uploaded_file(source_file)
        if not source_path:
            return jsonify({'error': '文件格式不支持'}), 400

        # 执行转换
        output_filename = f"converted_{uuid.uuid4()}.wav"
        output_path = os.path.join(CONFIG['OUTPUT_FOLDER'], output_filename)

        converter.convert(source_path, target_tone, output_path, tau=tau)

        # 清理
        os.remove(source_path)

        return send_file(
            output_path,
            mimetype='audio/wav',
            as_attachment=True,
            download_name=output_filename
        )

    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ==================== 启动服务器 ====================

if __name__ == '__main__':
    print("\n" + "=" * 70)
    print("🌐 启动 API 服务器")
    print("=" * 70)
    print(f"\n   地址: http://{CONFIG['HOST']}:{CONFIG['PORT']}")
    print(f"   设备: {CONFIG['DEVICE']}")
    print(f"\n📡 API 端点:")
    print(f"   GET  /api/health              - 健康检查")
    print(f"   GET  /api/info                - 服务器信息")
    print(f"   POST /api/convert             - 音色转换")
    print(f"   POST /api/extract_tone        - 提取并缓存音色")
    print(f"   POST /api/convert_with_cache  - 使用缓存音色转换")
    print("\n" + "=" * 70)
    print("按 Ctrl+C 停止服务器\n")

    app.run(
        host=CONFIG['HOST'],
        port=CONFIG['PORT'],
        debug=False,
        threaded=True
    )
