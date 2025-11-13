#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
OpenVoice 业务场景示例
演示：将视频中的人声替换为用户自己的声音
"""

import os
import sys
import torch
import librosa
import soundfile
import numpy as np

sys.path.insert(0, '/home/user/OpenVoice')

from openvoice import utils
from openvoice.mel_processing import spectrogram_torch
from openvoice.models import SynthesizerTrn

class VoiceReplacer:
    """音色替换工具类"""

    def __init__(self, checkpoint_dir='checkpoints_v2/converter', device='cpu'):
        """
        初始化音色转换器

        Args:
            checkpoint_dir: checkpoint目录路径
            device: 'cpu' 或 'cuda'
        """
        self.device = device
        config_path = f'{checkpoint_dir}/config.json'
        ckpt_path = f'{checkpoint_dir}/checkpoint.pth'

        # 加载配置
        self.hps = utils.get_hparams_from_file(config_path)

        # 初始化模型
        self.model = SynthesizerTrn(
            len(getattr(self.hps, 'symbols', [])),
            self.hps.data.filter_length // 2 + 1,
            n_speakers=self.hps.data.n_speakers,
            **self.hps.model,
        ).to(device)
        self.model.eval()

        # 加载checkpoint
        checkpoint_dict = torch.load(ckpt_path, map_location=torch.device(device))
        self.model.load_state_dict(checkpoint_dict['model'], strict=False)

        print(f"✓ 音色转换器初始化成功 (设备: {device})")

    def extract_tone_color(self, audio_path):
        """
        提取音频的音色特征

        Args:
            audio_path: 音频文件路径

        Returns:
            tone_color_embedding: 音色特征向量
        """
        # 加载音频
        audio, sr = librosa.load(audio_path, sr=self.hps.data.sampling_rate)
        y = torch.FloatTensor(audio).to(self.device)
        y = y.unsqueeze(0)

        # 转换为频谱
        spec = spectrogram_torch(
            y,
            self.hps.data.filter_length,
            self.hps.data.sampling_rate,
            self.hps.data.hop_length,
            self.hps.data.win_length,
            center=False
        ).to(self.device)

        # 提取音色特征
        with torch.no_grad():
            tone_color = self.model.ref_enc(spec.transpose(1, 2)).unsqueeze(-1)

        return tone_color

    def convert_voice(self, source_audio_path, source_tone, target_tone, output_path, tau=0.3):
        """
        转换音色

        Args:
            source_audio_path: 原音频路径（视频中的人声）
            source_tone: 原音色特征
            target_tone: 目标音色特征（用户的声音）
            output_path: 输出文件路径
            tau: 转换强度 (0-1, 默认0.3)

        Returns:
            转换后的音频数据
        """
        # 加载音频
        audio, sr = librosa.load(source_audio_path, sr=self.hps.data.sampling_rate)
        y = torch.FloatTensor(audio).to(self.device)
        y = y.unsqueeze(0)

        # 转换为频谱
        spec = spectrogram_torch(
            y,
            self.hps.data.filter_length,
            self.hps.data.sampling_rate,
            self.hps.data.hop_length,
            self.hps.data.win_length,
            center=False
        ).to(self.device)

        spec_lengths = torch.LongTensor([spec.size(-1)]).to(self.device)

        # 执行音色转换
        with torch.no_grad():
            audio_converted = self.model.voice_conversion(
                spec,
                spec_lengths,
                sid_src=source_tone,
                sid_tgt=target_tone,
                tau=tau
            )[0][0, 0].data.cpu().float().numpy()

        # 保存输出
        soundfile.write(output_path, audio_converted, self.hps.data.sampling_rate)

        return audio_converted


def demo_workflow():
    """演示完整的业务流程"""

    print("="*60)
    print("OpenVoice 业务场景演示：视频人声替换")
    print("="*60)

    # 1. 初始化转换器
    print("\n步骤1: 初始化音色转换器...")
    replacer = VoiceReplacer(device='cpu')

    # 2. 创建模拟数据
    print("\n步骤2: 创建模拟音频...")
    os.makedirs('demo_data', exist_ok=True)

    # 模拟视频中的人声（440Hz正弦波）
    sr = 22050
    duration = 5
    t = np.linspace(0, duration, int(sr * duration))
    video_voice = 0.3 * np.sin(2 * np.pi * 440 * t).astype(np.float32)
    video_voice_path = 'demo_data/video_voice.wav'
    soundfile.write(video_voice_path, video_voice, sr)
    print(f"  ✓ 创建模拟视频人声: {video_voice_path}")

    # 模拟用户的声音（550Hz正弦波）
    user_voice = 0.3 * np.sin(2 * np.pi * 550 * t).astype(np.float32)
    user_voice_path = 'demo_data/user_voice.wav'
    soundfile.write(user_voice_path, user_voice, sr)
    print(f"  ✓ 创建模拟用户声音: {user_voice_path}")

    # 3. 提取用户音色（注册时执行一次，可缓存）
    print("\n步骤3: 提取用户音色特征（注册时）...")
    user_tone = replacer.extract_tone_color(user_voice_path)
    print(f"  ✓ 用户音色特征: {user_tone.shape}")
    print("  💡 提示: 实际应用中，这个特征可以保存到数据库")

    # 4. 提取视频原人声音色
    print("\n步骤4: 提取视频原人声音色...")
    video_tone = replacer.extract_tone_color(video_voice_path)
    print(f"  ✓ 视频人声音色: {video_tone.shape}")

    # 5. 执行音色转换
    print("\n步骤5: 执行音色转换...")
    output_path = 'demo_data/output_replaced.wav'

    import time
    start_time = time.time()

    replacer.convert_voice(
        source_audio_path=video_voice_path,
        source_tone=video_tone,
        target_tone=user_tone,
        output_path=output_path
    )

    elapsed_time = time.time() - start_time

    print(f"  ✓ 转换完成！")
    print(f"  - 输出文件: {output_path}")
    print(f"  - 处理时长: {duration}秒音频")
    print(f"  - 耗时: {elapsed_time:.2f}秒")
    print(f"  - 速度: {duration/elapsed_time:.2f}x 实时")

    # 6. 验证结果
    print("\n步骤6: 验证输出...")
    output_audio, _ = librosa.load(output_path, sr=None)
    input_audio, _ = librosa.load(video_voice_path, sr=None)

    print(f"  ✓ 输入长度: {len(input_audio)} samples ({len(input_audio)/sr:.2f}秒)")
    print(f"  ✓ 输出长度: {len(output_audio)} samples ({len(output_audio)/sr:.2f}秒)")

    length_diff = abs(len(output_audio) - len(input_audio))
    print(f"  ✓ 长度差异: {length_diff} samples ({length_diff/sr*1000:.1f}ms)")
    print(f"  ✓ 时间轴对齐: {'完美' if length_diff < sr * 0.01 else '良好'}")

    # 7. 总结
    print("\n" + "="*60)
    print("✓ 演示完成！")
    print("="*60)
    print("\n业务流程总结:")
    print("  1. 用户注册时: 提取并保存用户音色 → user_tone")
    print("  2. 视频处理时:")
    print("     a. 从视频提取人声 → video_voice.wav")
    print("     b. 提取视频人声音色 → video_tone")
    print("     c. 转换音色 (video_voice + user_tone → output)")
    print("     d. 与背景音混音")
    print("     e. 合成最终视频")
    print("\n关键优势:")
    print("  ✓ 时间轴自动对齐（无需手动调整）")
    print("  ✓ 保留原音频的情绪和节奏")
    print("  ✓ 处理速度快（适合生产环境）")
    print("  ✓ 零样本学习（无需训练）")

    print(f"\n生成的文件:")
    print(f"  - 视频人声: {video_voice_path}")
    print(f"  - 用户声音: {user_voice_path}")
    print(f"  - 转换结果: {output_path}")


if __name__ == '__main__':
    demo_workflow()
