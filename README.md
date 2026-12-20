# VoxStream

一个用于验证实时语音 Agent 的最小前后端。它支持两条链路：

```text
浏览器麦克风
  -> WebSocket /api/voice/stream（16 kHz、单声道、PCM16）
  -> Qwen3-ASR /v1/realtime
  -> OpenAI-compatible Chat Completions（stream + function calling）
  -> speak_reply tool
  -> Qwen3-TTS /v1/audio/speech（stream=true、PCM）
  -> WebSocket base64 PCM（24 kHz、单声道、S16LE）
  -> 浏览器 Web Audio 实时播放
```

```text
浏览器文本
  -> POST /api/chat/stream
  -> OpenAI-compatible Chat Completions（stream + function calling）
  -> speak_reply tool
  -> Qwen3-TTS PCM
  -> NDJSON + base64 PCM
  -> 浏览器 Web Audio 实时播放
```

OpenAI 模型通过 `speak_reply(text, voice, language)` 工具决定最终口语内容、音色和语言。它是终端副作用工具：参数经 Pydantic 校验后，服务端直接把 Qwen3-TTS 的 PCM 流推给浏览器，不再额外等待一轮 LLM 回复。若兼容服务偶尔没有发起工具调用，后端会把普通文本自动转入同一 TTS 路径作为兜底。

## 实时演示

以下视频展示了 RTX 3090 上 `app`、Qwen3-ASR 与 Qwen3-TTS 三服务同时在线时的实际实时语音对话：

<video controls muted playsinline preload="metadata" width="100%" src="https://raw.githubusercontent.com/colleryu/voxstream/main/vedio/voxstream-demo.mp4"></video>

[直接打开演示视频](vedio/voxstream-demo.mp4)

在当前 RTX 3090 单路回环测试口径下，最新一次“停止说话到首段音频”为约 `0.85 s`（ASR 定稿 `25.4 ms` + Agent/TTS 首音 `823.9 ms`），热态正常预期约 `0.8-1.1 s`，可概括为**约 1 秒级首音**。当外部 LLM 的首个工具 delta 与 reasoning 抖动到极值时，首音可能拉长到约 `2.2-2.6 s`，因此不构成“稳定低于 1 秒”的 SLA。完整实验过程与数据见 [RTX 3090 推理优化报告](docs/voxstream-rtx3090-optimization.md)。

## 当前硬件边界

当前机器为 RTX 2060 6GB（`sm75`）+ WSL 7.5 GiB 内存。实测**不能同时运行 Qwen3-TTS 和 Qwen3-ASR 两个 SGLang-Omni 服务**：

| 服务 | GPU 显存 | 主机内存（cgroup） | 说明 |
| --- | --- | --- | --- |
| Qwen3-TTS 稳定基线 | 空闲约 `5651 MiB`，峰值接近 6GB 上限 | 当前/峰值约 `5.89 / 6.00 GB` | 当前默认脚本配置 |
| Qwen3-TTS 低内存候选 | 约 `5677 MiB` 已用 | 峰值约 `4.77 GiB` | 延迟抖动较大，仅作为备选 |
| Qwen3-ASR 优化配置 | 空闲约 `1.9-2.1 GiB` | 当前约 `3.50 GiB`，峰值一致 | 当前默认脚本配置 |

仅按最低组合估算，双服务也至少需要约 `7.4-7.6 GiB` 显存和 `8.27 GiB` 主机内存，已经超过当前 6GB 显存和 7.5 GiB 内存；系统、VoxStream 和浏览器还没有计入。`cpu_offload_gb` 也没有解决双服务共存问题。

因此，当前机器必须分时启动模型：

- 测试语音识别：只运行 Qwen3-ASR，可验证“浏览器麦克风 -> ASR -> Agent 工具调用”。因为 TTS 未启动，回合末尾会按预期出现 `tts_failed`。
- 测试语音合成：停止 Qwen3-ASR 后只运行 Qwen3-TTS，可用文本聊天验证“Agent -> `speak_reply` -> 实时 PCM 播放”。
- 同时完成“麦克风 -> ASR -> Agent -> TTS -> 扬声器”全链路，建议至少升级到 **12GB 显存 + 16GB 主机内存**；8GB 显存仍然会比较紧张。

详细基准与调优记录：

- [Qwen3-ASR RTX 2060 工程指南](docs/qwen3-asr-rtx2060-engineering.md)
- [Qwen3-TTS RTX 2060 工程指南](docs/qwen3-tts-rtx2060-engineering.md)
- [VoxStream RTX 3090 推理优化与实时语音链路工程记录](docs/voxstream-rtx3090-optimization.md)

## 启动

环境变量配置可参考 [`.env.example`](.env.example)。启动脚本不会自动读取 `.env`；需要先由当前 shell 注入 `LLM_MODEL`、`LLM_API_KEY` 等变量。

### Docker 镜像部署

项目提供一个单镜像、三服务的 Compose 部署方案：`app`、`tts`、`asr` 共用
`voxstream:0.1.0` 镜像，模型目录通过只读 bind mount 挂到 `/models`。

在满足 12GB 显存和 16GB 内存的远程 GPU 服务器上：

```bash
docker compose build
docker compose up -d
curl -fsS http://127.0.0.1:8010/api/health
```

镜像导出、模型权重传输、SSH 隧道、低显存分时启动及多 GPU 分配说明见
[容器部署与远程迁移](docs/container-deployment.md)。

### 启动 VoxStream

前台启动：

```bash
.venv/bin/voxstream
```

带内存保护的常驻启动：

```bash
systemd-run --user \
  --unit=voxstream-app \
  --property=MemoryHigh=1024M \
  --property=MemoryMax=1536M \
  --working-directory="$PWD" \
  .venv/bin/voxstream
```

### 启动 Qwen3-ASR（端口 8001）

前台启动：

```bash
bash scripts/serve_qwen3_asr.sh
```

带内存保护的常驻启动：

```bash
systemd-run --user \
  --unit=voxstream-asr \
  --property=MemoryHigh=3584M \
  --property=MemoryMax=4608M \
  --working-directory="$PWD" \
  /bin/bash scripts/serve_qwen3_asr.sh
```

### 启动 Qwen3-TTS（端口 8000）

先确认 Qwen3-ASR 已停止，再执行：

```bash
systemd-run --user \
  --unit=voxstream-tts \
  --property=MemoryHigh=6G \
  --property=MemoryMax=7G \
  --working-directory="$PWD" \
  /bin/bash scripts/serve_qwen3_tts.sh
```

当前 7.5 GiB 内存机器上不要让 `voxstream-tts` 与 `voxstream-asr` 同时运行。服务启动、健康检查和停止方式：

```bash
curl --noproxy '*' -fsS http://127.0.0.1:8000/health
curl --noproxy '*' -fsS http://127.0.0.1:8001/health
curl --noproxy '*' -fsS http://127.0.0.1:8010/api/health

systemctl --user status voxstream-asr
journalctl --user -u voxstream-asr -f
systemctl --user stop voxstream-asr
```

然后打开 <http://127.0.0.1:8010>。也可以直接使用 Uvicorn：

```bash
.venv/bin/uvicorn voxstream.app:app --host 127.0.0.1 --port 8010
```

Qwen3-TTS 通过 `QWEN3_TTS_MAX_CONCURRENCY=1` 串行化本地合成请求；超过 120 字的回复会按中英文标点切句后顺序合成。

## 接口

| 接口 | 用途 |
| --- | --- |
| `GET /` | 前后端测试页面 |
| `GET /api/health` | 检查 LLM 配置、Qwen3-ASR `/health` 和 Qwen3-TTS `/health` |
| `WS /api/voice/stream` | 浏览器实时语音对话 |
| `POST /api/chat/stream` | 文本触发的流式工具调用与语音回复 |

`/api/voice/stream` 的输入为单声道 `PCM16 / 16 kHz` 二进制帧，每帧必须包含完整的 16-bit 样本，单条消息不超过 `64 KiB`。前端 AudioWorklet 按 640 个样本（约 40 ms）发送。

客户端可发送的 JSON 控制事件：

- `session.init`：替换会话历史。
- `voice.resume`：恢复接收音频。
- `voice.cancel`：中断当前 Agent/TTS 回合并重置 ASR 输入。
- `voice.clear`：清空历史并重置。
- `ping`：保活探测。

服务端事件包括：

- 会话与识别：`voice_ready`、`session.initialized`、`voice_speech_started`、`asr_partial`、`voice_speech_stopped`、`voice_committed`、`asr_final`。
- Agent 与合成：`turn_start`、`status`、`tool_call_start`、`tool_call`、`audio_start`、`audio`、`audio_end`。
- 控制与结束：`voice_cancelled`、`voice_cleared`、`voice_resumed`、`pong`、`error`、`done`。

`audio.data` 以及 `/api/chat/stream` 中 `audio` 事件的 `data` 都是单声道、16-bit、24 kHz PCM 的 base64 数据。`/api/chat/stream` 返回 `application/x-ndjson`，请求体为 `{"messages": [{"role": "user", "content": "你好"}]}`。

## 验证与基准

基础验证：

```bash
.venv/bin/pytest -q test/
.venv/bin/python -m compileall -q src
bash -n scripts/serve_qwen3_tts.sh scripts/serve_qwen3_asr.sh
```

单元测试使用假的 OpenAI 流、ASR 和 TTS 传输层，不消耗 API 额度。

ASR 服务运行后，可用任意中文单声道 WAV 测量实时识别延迟；下面以当前工作区中的 `offline_tts_output.wav` 为例：

```bash
.venv/bin/python scripts/benchmark_asr_realtime.py \
  --audio ./offline_tts_output.wav \
  --name warmup \
  --fast

.venv/bin/python scripts/benchmark_asr_realtime.py \
  --audio ./offline_tts_output.wav \
  --name paced
```

第一次 Triton 请求会触发约 1.5 秒 JIT 编译，服务启动后应先预热一次。`--fast` 会连续上传 PCM，未加 `--fast` 时按真实 40 ms 节奏发送。

TTS 服务运行后，可测量首包延迟和 RTF：

```bash
.venv/bin/python scripts/benchmark_tts_stream.py \
  --name warmup \
  --text "你好，这是实时语音测试。"
```

## 已验证范围

- 真实 Qwen3-ASR -> Agent -> `speak_reply` 已通过 `/api/voice/stream` 验证；TTS 未启动时按预期返回 `tts_failed`。
- 真实 Agent -> `speak_reply` -> Qwen3-TTS 流式 PCM 已通过 `/api/chat/stream` 验证。
- 当前 RTX 2060 6GB + 7.5 GiB 内存无法让两个模型并发运行，因此尚未在这台机器上验证“两个服务同时在线”的全链路语音对话。
