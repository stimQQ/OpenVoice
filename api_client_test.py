#!/usr/bin/env python3
"""
OpenVoice API 客户端测试脚本

测试 API 服务器的各种功能
"""

import requests
import json
import os
import time

# API 服务器地址
API_BASE_URL = "http://localhost:5000"

def test_health():
    """测试健康检查"""
    print("\n" + "=" * 70)
    print("🏥 测试 1: 健康检查")
    print("=" * 70)

    response = requests.get(f"{API_BASE_URL}/api/health")
    print(f"状态码: {response.status_code}")
    print(f"响应: {json.dumps(response.json(), indent=2, ensure_ascii=False)}")

def test_info():
    """测试服务器信息"""
    print("\n" + "=" * 70)
    print("ℹ️  测试 2: 服务器信息")
    print("=" * 70)

    response = requests.get(f"{API_BASE_URL}/api/info")
    print(f"状态码: {response.status_code}")
    print(f"响应: {json.dumps(response.json(), indent=2, ensure_ascii=False)}")

def test_convert():
    """测试音色转换"""
    print("\n" + "=" * 70)
    print("🎵 测试 3: 音色转换")
    print("=" * 70)

    source_audio = "resources/demo_speaker0.mp3"
    target_audio = "resources/demo_speaker1.mp3"

    if not os.path.exists(source_audio) or not os.path.exists(target_audio):
        print("❌ 测试音频文件不存在")
        return

    print(f"源音频: {source_audio}")
    print(f"目标音色: {target_audio}")

    with open(source_audio, 'rb') as sf, open(target_audio, 'rb') as tf:
        files = {
            'source_audio': ('source.mp3', sf, 'audio/mpeg'),
            'target_audio': ('target.mp3', tf, 'audio/mpeg')
        }
        data = {
            'tau': 0.3,
            'use_cache': 'true'
        }

        print("\n发送请求...")
        start_time = time.time()

        response = requests.post(
            f"{API_BASE_URL}/api/convert",
            files=files,
            data=data
        )

        elapsed_time = time.time() - start_time

    if response.status_code == 200:
        output_path = "test_output_api.wav"
        with open(output_path, 'wb') as f:
            f.write(response.content)
        print(f"✅ 转换成功！")
        print(f"   输出文件: {output_path}")
        print(f"   耗时: {elapsed_time:.2f} 秒")
        print(f"   文件大小: {len(response.content) / 1024:.2f} KB")
    else:
        print(f"❌ 转换失败")
        print(f"   状态码: {response.status_code}")
        print(f"   错误: {response.text}")

def test_extract_and_convert():
    """测试先提取音色，再使用缓存转换"""
    print("\n" + "=" * 70)
    print("💾 测试 4: 提取音色 + 缓存转换")
    print("=" * 70)

    # 步骤 1: 提取用户音色
    print("\n步骤 1: 提取并缓存用户音色")
    target_audio = "resources/demo_speaker2.mp3"

    if not os.path.exists(target_audio):
        print("❌ 测试音频文件不存在")
        return

    with open(target_audio, 'rb') as f:
        files = {'audio_file': ('user_voice.mp3', f, 'audio/mpeg')}
        data = {'user_id': 'test_user_123'}

        response = requests.post(
            f"{API_BASE_URL}/api/extract_tone",
            files=files,
            data=data
        )

    if response.status_code == 200:
        result = response.json()
        print(f"✅ 音色提取成功")
        print(f"   用户ID: {result['user_id']}")
        print(f"   音色ID: {result['tone_id'][:12]}...")
        tone_id = result['tone_id']
        user_id = result['user_id']
    else:
        print(f"❌ 音色提取失败: {response.text}")
        return

    # 步骤 2: 使用缓存的音色进行转换
    print("\n步骤 2: 使用缓存的音色进行转换")
    source_audio = "resources/demo_speaker0.mp3"

    with open(source_audio, 'rb') as f:
        files = {'source_audio': ('source.mp3', f, 'audio/mpeg')}
        data = {'user_id': user_id, 'tau': 0.3}

        start_time = time.time()
        response = requests.post(
            f"{API_BASE_URL}/api/convert_with_cache",
            files=files,
            data=data
        )
        elapsed_time = time.time() - start_time

    if response.status_code == 200:
        output_path = "test_output_cached.wav"
        with open(output_path, 'wb') as f:
            f.write(response.content)
        print(f"✅ 缓存转换成功！")
        print(f"   输出文件: {output_path}")
        print(f"   耗时: {elapsed_time:.2f} 秒（使用缓存更快！）")
    else:
        print(f"❌ 缓存转换失败: {response.text}")

def main():
    """运行所有测试"""
    print("\n" + "🚀" * 35)
    print("OpenVoice API 客户端测试")
    print("🚀" * 35)

    try:
        test_health()
        test_info()
        test_convert()
        test_extract_and_convert()

        print("\n" + "=" * 70)
        print("✅ 所有测试完成！")
        print("=" * 70)

    except requests.exceptions.ConnectionError:
        print("\n❌ 无法连接到 API 服务器")
        print(f"   请确保服务器运行在 {API_BASE_URL}")
        print("   运行命令: python api_server.py")
    except Exception as e:
        print(f"\n❌ 测试出错: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
