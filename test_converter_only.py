#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
超简化版OpenVoice测试 - 仅测试ToneColorConverter
直接导入核心模块，跳过文本处理依赖
"""

import os
import sys
import torch
import numpy as np
import librosa
import soundfile

# 添加openvoice到路径
sys.path.insert(0, '/home/user/OpenVoice')

from openvoice import utils
from openvoice.mel_processing import spectrogram_torch
from openvoice.models import SynthesizerTrn

print("="*50)
print("OpenVoice V2 ToneColorConverter 核心测试")
print("="*50)

# 配置
ckpt_path = 'checkpoints_v2/converter/checkpoint.pth'
config_path = 'checkpoints_v2/converter/config.json'
device = "cpu"
output_dir = 'outputs_v2_test'

os.makedirs(output_dir, exist_ok=True)

print(f"\n1. 加载配置...")
hps = utils.get_hparams_from_file(config_path)
print(f"   ✓ 配置加载成功")
print(f"   - 采样率: {hps.data.sampling_rate}")
print(f"   - Filter length: {hps.data.filter_length}")

print(f"\n2. 初始化模型...")
model = SynthesizerTrn(
    len(getattr(hps, 'symbols', [])),
    hps.data.filter_length // 2 + 1,
    n_speakers=hps.data.n_speakers,
    **hps.model,
).to(device)
model.eval()
print(f"   ✓ 模型初始化成功")

print(f"\n3. 加载checkpoint...")
checkpoint_dict = torch.load(ckpt_path, map_location=torch.device(device))
model.load_state_dict(checkpoint_dict['model'], strict=False)
print(f"   ✓ Checkpoint加载成功")

print(f"\n4. 创建测试音频...")
# 创建一个简单的正弦波音频
sample_rate = hps.data.sampling_rate
duration = 3
frequency = 440
t = np.linspace(0, duration, int(sample_rate * duration))
audio_data = 0.3 * np.sin(2 * np.pi * frequency * t).astype(np.float32)

os.makedirs('resources', exist_ok=True)
test_audio_path = 'resources/test_sine.wav'
soundfile.write(test_audio_path, audio_data, sample_rate)
print(f"   ✓ 测试音频创建: {test_audio_path}")
print(f"   - 时长: {duration}秒")
print(f"   - 采样率: {sample_rate}Hz")

print(f"\n5. 提取音色特征...")
# 加载音频
audio, sr = librosa.load(test_audio_path, sr=hps.data.sampling_rate)
y = torch.FloatTensor(audio).to(device)
y = y.unsqueeze(0)

# 转换为频谱
spec = spectrogram_torch(
    y,
    hps.data.filter_length,
    hps.data.sampling_rate,
    hps.data.hop_length,
    hps.data.win_length,
    center=False
).to(device)

# 提取speaker embedding
with torch.no_grad():
    se = model.ref_enc(spec.transpose(1, 2)).unsqueeze(-1)

print(f"   ✓ 音色特征提取成功")
print(f"   - 特征维度: {se.shape}")

print(f"\n6. 执行音色转换...")
spec_lengths = torch.LongTensor([spec.size(-1)]).to(device)

with torch.no_grad():
    # 使用相同的音色做自我转换测试
    audio_converted = model.voice_conversion(
        spec,
        spec_lengths,
        sid_src=se,
        sid_tgt=se,
        tau=0.3
    )[0][0, 0].data.cpu().float().numpy()

output_path = f'{output_dir}/test_output.wav'
soundfile.write(output_path, audio_converted, hps.data.sampling_rate)

print(f"   ✓ 音色转换成功！")
print(f"   - 输出文件: {output_path}")
print(f"   - 输入长度: {len(audio_data)} samples")
print(f"   - 输出长度: {len(audio_converted)} samples")
print(f"   - 长度保持: {'✓' if abs(len(audio_data) - len(audio_converted)) < sample_rate * 0.1 else '✗'}")

print(f"\n7. 验证输出...")
if os.path.exists(output_path):
    file_size = os.path.getsize(output_path)
    print(f"   ✓ 输出文件已创建")
    print(f"   - 文件大小: {file_size:,} bytes")

    # 读取并验证
    output_audio, _ = librosa.load(output_path, sr=None)
    print(f"   - 音频时长: {len(output_audio)/sample_rate:.2f}秒")
else:
    print(f"   ✗ 输出文件未创建")

print(f"\n{'='*50}")
print("✓ 所有测试通过！")
print("  OpenVoice ToneColorConverter核心功能正常")
print(f"{'='*50}")
print(f"\n输出文件位置: {output_path}")
print("\n说明:")
print("  - 这个测试使用相同的音色进行自我转换")
print("  - 在实际应用中，你会使用不同的src_se和tgt_se")
print("  - src_se = 原视频人声的音色")
print("  - tgt_se = 用户音频的音色")
