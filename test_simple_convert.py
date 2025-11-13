#!/usr/bin/env python3
"""
OpenVoice Tone Color Converter 简化测试
直接使用音频转换功能，不需要TTS
"""

import os
import torch
import librosa
from openvoice.mel_processing import spectrogram_torch
from openvoice import utils
from openvoice.models import SynthesizerTrn
import soundfile

def load_tone_converter(config_path, checkpoint_path, device='cpu'):
    """加载 ToneColorConverter 模型"""
    print(f"加载配置: {config_path}")
    hps = utils.get_hparams_from_file(config_path)

    print(f"初始化模型...")
    model = SynthesizerTrn(
        len(getattr(hps, 'symbols', [])),
        hps.data.filter_length // 2 + 1,
        n_speakers=hps.data.n_speakers,
        **hps.model,
    ).to(device)

    model.eval()

    print(f"加载检查点: {checkpoint_path}")
    checkpoint_dict = torch.load(checkpoint_path, map_location=torch.device(device))
    model.load_state_dict(checkpoint_dict['model'], strict=False)
    print("✓ 模型加载完成\n")

    return model, hps

def extract_tone_color(audio_path, model, hps, device):
    """从音频中提取音色特征"""
    print(f"  提取音频: {os.path.basename(audio_path)}")
    audio_ref, sr = librosa.load(audio_path, sr=hps.data.sampling_rate)
    y = torch.FloatTensor(audio_ref)
    y = y.to(device)
    y = y.unsqueeze(0)
    y = spectrogram_torch(y, hps.data.filter_length,
                          hps.data.sampling_rate, hps.data.hop_length, hps.data.win_length,
                          center=False).to(device)
    with torch.no_grad():
        g = model.ref_enc(y.transpose(1, 2)).unsqueeze(-1)
    print(f"  ✓ 音色特征提取完成")
    return g

def convert_tone_color(audio_src_path, src_se, tgt_se, output_path, model, hps, device, tau=0.3):
    """将源音频的音色转换为目标音色"""
    print(f"\n执行音色转换:")
    print(f"  源音频: {os.path.basename(audio_src_path)}")
    print(f"  目标音色: 用户音色")
    print(f"  输出: {output_path}")

    # 加载源音频
    audio, sample_rate = librosa.load(audio_src_path, sr=hps.data.sampling_rate)
    audio = torch.tensor(audio).float()

    with torch.no_grad():
        y = torch.FloatTensor(audio).to(device)
        y = y.unsqueeze(0)
        spec = spectrogram_torch(y, hps.data.filter_length,
                                hps.data.sampling_rate, hps.data.hop_length, hps.data.win_length,
                                center=False).to(device)
        spec_lengths = torch.LongTensor([spec.size(-1)]).to(device)
        audio_converted = model.voice_conversion(spec, spec_lengths, sid_src=src_se, sid_tgt=tgt_se, tau=tau)[0][
                    0, 0].data.cpu().float().numpy()

    # 保存输出
    soundfile.write(output_path, audio_converted, hps.data.sampling_rate)
    print(f"  ✓ 转换完成！")

def main():
    print("=" * 70)
    print("OpenVoice Tone Color Converter - 简化测试")
    print("=" * 70)
    print("\n场景说明:")
    print("用户上传视频 + 自己的音频样本")
    print("→ 提取视频音轨（源音频）")
    print("→ 提取用户音频的音色特征（目标音色）")
    print("→ 转换：保持视频内容/情绪/语调，只替换音色\n")
    print("=" * 70)

    # 配置
    ckpt_converter = 'checkpoints_v2/converter'
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    output_dir = 'outputs_test'

    print(f"\n设备: {device}")
    print(f"模型路径: {ckpt_converter}\n")

    # 加载模型
    print("[1/4] 加载 Tone Color Converter 模型")
    print("-" * 70)
    model, hps = load_tone_converter(
        f'{ckpt_converter}/config.json',
        f'{ckpt_converter}/checkpoint.pth',
        device=device
    )

    os.makedirs(output_dir, exist_ok=True)

    # 模拟场景
    source_audio = 'resources/demo_speaker0.mp3'  # 模拟：视频中的原始声音
    target_audio = 'resources/demo_speaker1.mp3'  # 模拟：用户自己的声音

    print("[2/4] 提取源音频音色（视频音轨）")
    print("-" * 70)
    source_se = extract_tone_color(source_audio, model, hps, device)

    print("\n[3/4] 提取目标音色（用户声音）")
    print("-" * 70)
    target_se = extract_tone_color(target_audio, model, hps, device)

    print("\n[4/4] 执行音色转换")
    print("-" * 70)
    output_path = f'{output_dir}/converted_simple.wav'
    convert_tone_color(
        source_audio,
        source_se,
        target_se,
        output_path,
        model,
        hps,
        device
    )

    print("\n" + "=" * 70)
    print("测试成功！")
    print("=" * 70)
    print(f"\n输出文件: {output_path}")
    print("\n结果说明:")
    print("✓ 输出音频保持了源音频（视频）的:")
    print("  - 说话内容（what was said）")
    print("  - 情绪表达（emotion）")
    print("  - 语调节奏（intonation & rhythm）")
    print("\n✓ 但声音听起来像:")
    print("  - 目标音频（用户的声音）")
    print("\n" + "-" * 70)
    print("生产环境使用流程:")
    print("-" * 70)
    print("1. 用户上传视频 + 3-10秒音频样本")
    print("2. 后端提取视频音轨作为源音频")
    print("3. 提取用户音频的音色特征（可缓存）")
    print("4. 执行转换：内容来自视频，音色是用户的")
    print("5. 将转换后的音频与视频画面合成")
    print("\n优势:")
    print("✓ 支持成千上万个用户（每个用户音色特征独立）")
    print("✓ 音色特征可缓存，提高处理速度")
    print("✓ 保持原视频的所有语义和情感信息")

if __name__ == "__main__":
    main()
