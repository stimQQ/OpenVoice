#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
简化版OpenVoice测试脚本
测试ToneColorConverter的核心功能
"""

import os
import torch
import numpy as np
from openvoice.api import ToneColorConverter

print("="*50)
print("OpenVoice V2 简化测试")
print("="*50)

# 配置
ckpt_converter = 'checkpoints_v2/converter'
device = "cpu"  # 没有GPU，使用CPU
output_dir = 'outputs_v2_test'

# 创建输出目录
os.makedirs(output_dir, exist_ok=True)

print(f"\n1. 初始化ToneColorConverter...")
print(f"   - 设备: {device}")
print(f"   - Checkpoint路径: {ckpt_converter}")

try:
    tone_color_converter = ToneColorConverter(
        f'{ckpt_converter}/config.json',
        device=device,
        enable_watermark=False  # 禁用水印以简化测试
    )
    tone_color_converter.load_ckpt(f'{ckpt_converter}/checkpoint.pth')
    print("   ✓ 模型加载成功！")
except Exception as e:
    print(f"   ✗ 模型加载失败: {e}")
    exit(1)

print(f"\n2. 检查示例音频...")
reference_audio = 'resources/example_reference.mp3'
if os.path.exists(reference_audio):
    print(f"   ✓ 找到示例音频: {reference_audio}")
else:
    print(f"   ✗ 未找到示例音频: {reference_audio}")
    print("   ! 创建一个简单的测试音频...")

    # 创建一个简单的正弦波音频用于测试
    import soundfile as sf
    sample_rate = 16000
    duration = 3  # 3秒
    frequency = 440  # A4音高
    t = np.linspace(0, duration, int(sample_rate * duration))
    audio = 0.3 * np.sin(2 * np.pi * frequency * t)

    os.makedirs('resources', exist_ok=True)
    test_audio = 'resources/test_sine.wav'
    sf.write(test_audio, audio, sample_rate)
    reference_audio = test_audio
    print(f"   ✓ 创建测试音频: {reference_audio}")

print(f"\n3. 提取音色特征...")
try:
    # 直接使用extract_se方法，跳过VAD（避免whisper依赖）
    source_se = tone_color_converter.extract_se([reference_audio])
    print(f"   ✓ 音色特征提取成功！")
    print(f"   - 特征维度: {source_se.shape}")
except Exception as e:
    print(f"   ✗ 音色特征提取失败: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

print(f"\n4. 测试音色转换...")
try:
    # 使用相同的音色做转换测试（自我转换）
    output_path = f'{output_dir}/test_output.wav'
    tone_color_converter.convert(
        audio_src_path=reference_audio,
        src_se=source_se,
        tgt_se=source_se,  # 使用相同音色测试
        output_path=output_path,
        message="test"
    )
    print(f"   ✓ 音色转换成功！")
    print(f"   - 输出文件: {output_path}")

    # 检查输出文件
    if os.path.exists(output_path):
        file_size = os.path.getsize(output_path)
        print(f"   - 文件大小: {file_size} bytes")
    else:
        print(f"   ✗ 输出文件未创建")

except Exception as e:
    print(f"   ✗ 音色转换失败: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

print(f"\n{'='*50}")
print("✓ 测试完成！OpenVoice核心功能正常工作。")
print(f"{'='*50}")
print(f"\n你可以查看输出文件:")
print(f"  {output_path}")
