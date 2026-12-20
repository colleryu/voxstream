import requests
import time

# 本地服务的地址
url = "http://localhost:8000/v1/audio/speech"

# 请求体：指定模型、文本、音色和输出格式
payload = {
    "model": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",  # 与启动服务时的模型标识对应
    "input": "你好，这是使用 SGLang-Omni 离线推理生成的语音，希望一切顺利。",
    "voice": "Ryan",  # CustomVoice 模型内置的男声，也可以尝试其他内置音色
    "language": "Chinese",  # 明确指定中文，有助于提升发音准确度
    "response_format": "wav",  # 直接生成 wav 文件，方便播放
}

print("正在发送推理请求...")
start_time = time.time()

try:
    # 发送 POST 请求，设置较长的超时时间，以应对模型首次推理的冷启动
    response = requests.post(url, json=payload, timeout=300)
    response.raise_for_status()  # 如果 HTTP 状态码不是 2xx，则抛出异常

    elapsed = time.time() - start_time
    output_file = "offline_tts_output.wav"

    with open(output_file, "wb") as f:
        f.write(response.content)

    print(f"✅ 推理成功！耗时 {elapsed:.2f} 秒。")
    print(f"音频已保存至: {output_file}")
    print("你可以使用播放器 (如 vlc, mpv) 或 Python 的 soundfile 库来播放/检查该文件。")

except requests.exceptions.Timeout:
    print("❌ 请求超时。模型可能仍在加载中，请稍后重试或增加 timeout 参数。")
except requests.exceptions.HTTPError as e:
    print(f"❌ HTTP 错误: {e}")
    print("服务端返回信息:", e.response.text)
except requests.exceptions.ConnectionError:
    print("❌ 连接失败。请确认 sgl-omni serve 服务已在 localhost:8000 启动。")
except Exception as e:
    print(f"❌ 发生未知错误: {e}")