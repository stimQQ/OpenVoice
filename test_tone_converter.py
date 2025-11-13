#!/usr/bin/env python3
"""
OpenVoice Tone Color Converter 测试脚本

场景说明：
- 用户上传视频 + 自己的音频
- 把视频中的声音换成用户自己的声音
- 保持原视频的内容、情绪和音调不变

工作流程：
1. 提取源音频（视频音轨）的音色特征 (source_se)
2. 提取目标音频（用户声音）的音色特征 (target_se)
3. 使用 ToneColorConverter 进行转换：保持源音频的内容/情绪/语调，只替换音色
"""

import os
import torch
from openvoice import se_extractor
from openvoice.api import ToneColorConverter

def main():
    print("=" * 60)
    print("OpenVoice Tone Color Converter 测试")
    print("=" * 60)

    # 配置
    ckpt_converter = 'checkpoints_v2/converter'
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    output_dir = 'outputs_test'

    print(f"\n设备: {device}")
    print(f"模型路径: {ckpt_converter}")

    # 初始化 ToneColorConverter
    print("\n[1/4] 初始化 ToneColorConverter...")
    tone_color_converter = ToneColorConverter(
        f'{ckpt_converter}/config.json',
        device=device
    )
    tone_color_converter.load_ckpt(f'{ckpt_converter}/checkpoint.pth')

    os.makedirs(output_dir, exist_ok=True)

    # 模拟场景：
    # - source_audio = 视频音轨（这里用 demo_speaker0.mp3 模拟）
    # - target_audio = 用户自己的声音（这里用 demo_speaker1.mp3 模拟）
    source_audio = 'resources/demo_speaker0.mp3'  # 模拟：视频中的原始声音
    target_audio = 'resources/demo_speaker1.mp3'  # 模拟：用户自己的声音

    print(f"\n[2/4] 提取源音频音色（视频音轨）...")
    print(f"   源音频: {source_audio}")
    source_se, _ = se_extractor.get_se(
        source_audio,
        tone_color_converter,
        target_dir='processed',
        vad=True
    )
    print(f"   ✓ 源音色提取完成")

    print(f"\n[3/4] 提取目标音色（用户声音）...")
    print(f"   目标音频: {target_audio}")
    target_se, _ = se_extractor.get_se(
        target_audio,
        tone_color_converter,
        target_dir='processed',
        vad=True
    )
    print(f"   ✓ 目标音色提取完成")

    # 进行音色转换
    print(f"\n[4/4] 执行音色转换...")
    print(f"   原理: 保持源音频的【内容+情绪+语调】，只替换【音色】")
    output_path = f'{output_dir}/converted_output.wav'

    tone_color_converter.convert(
        audio_src_path=source_audio,
        src_se=source_se,
        tgt_se=target_se,
        output_path=output_path,
        message="@OpenVoiceTest"
    )

    print(f"   ✓ 转换完成！")
    print(f"\n输出文件: {output_path}")
    print("\n" + "=" * 60)
    print("测试成功！")
    print("=" * 60)
    print("\n结果说明:")
    print("- 输出音频保持了源音频（视频）的内容、情绪和语调")
    print("- 但声音听起来像目标音频（用户声音）")
    print(f"- 这正是你需要的功能：把视频中的声音换成用户的声音！")
    print("\n适用场景:")
    print("✓ 用户上传视频 + 自己的音频样本（3-10秒即可）")
    print("✓ 系统自动提取视频音轨")
    print("✓ 提取用户音频的音色特征")
    print("✓ 转换并输出：内容来自视频，音色是用户的")
    print("✓ 支持成千上万个不同用户（每个用户的音色特征独立提取）")

if __name__ == "__main__":
    main()
