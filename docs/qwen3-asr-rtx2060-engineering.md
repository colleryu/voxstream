# Qwen3-ASR RTX 2060 工程部署与实时识别指南

> 状态：当前可用低显存基线  
> 最后验证：2026-12-20  
> 适用硬件：NVIDIA GeForce RTX 2060 6GB（`sm75`）、WSL 7.5 GiB RAM  
> 服务地址：`http://127.0.0.1:8001`  
> 配置唯一来源：[`scripts/serve_qwen3_asr.sh`](../scripts/serve_qwen3_asr.sh)

本文记录 Qwen3-ASR-0.6B 在 RTX 2060 6GB 上的实时服务配置、逐项调优结果、显存与主机内存边界、WebSocket 协议以及启动和验证方法。脚本与本文不一致时，以启动脚本为准。

## 1. 结论摘要

- 当前模型目录为 `$HOME/models/Qwen3-ASR-0.6B`，使用 `sgl-omni serve` 启动实时识别服务，监听端口 `8001`。
- 当前默认配置组合为：FP16、Triton attention、关闭 pre-LM encoder、关闭 encoder CUDA Graph、关闭 prefill CUDA Graph、关闭 `torch.compile`、保留 decode CUDA Graph、流式事件间隔 `0.01s`、KV cache `128 MiB`、单并发。
- 最优组合将服务空闲设备占用降到约 `1921 MiB`，整卡 `nvidia-smi memory.used` 约 `2057 MiB`，当前剩余约 `3899 MiB`。
- 在 7.6 秒中文 WAV 上，热请求尾包转写约 `119-380 ms`，真实 40 ms 节奏上传时 `speech_stopped_to_final` 为 `272.9 ms`。不同上传方式下各时间戳的统计口径不同，结果应带条件比较。
- 首次 Triton 请求会触发约 `1.5s` JIT 编译，冷请求尾包约 `1492.7 ms`。服务启动后必须先预热一次，再判断稳态延迟。
- 服务常驻内存峰值约 `3.50 GiB`。启动时应使用 systemd cgroup 将 `MemoryHigh` 设为 `3584M`、`MemoryMax` 设为 `4608M`。
- 当前 Qwen3-TTS 与 Qwen3-ASR 不能在这台 6GB 显存、7.5 GiB 内存机器上同时运行。双模型至少需要约 `7.4-7.6 GiB` 显存和 `8.27 GiB` 以上主机内存，建议升级到 **12GB 显存 + 16GB 主机内存**。
- `cpu_offload_gb=1` 虽可将 ASR 占用降到约 `1509 MiB`，但把热尾包延迟恶化到约 `2405 ms`，不适合实时对话。

## 2. 运行环境

| 项目 | 当前值 |
| --- | --- |
| GPU | NVIDIA GeForce RTX 2060 |
| 显存 | `6144 MiB` |
| 计算能力 | `7.5`（`sm75`） |
| WSL 主机内存 | `7.5 GiB`，另有 `2.0 GiB` swap |
| Python | `3.12.3` |
| PyTorch | `2.14.1+cu130` |
| SGLang-Omni | `0.3.0` |
| Triton | `3.8.0` |

本地路径：

| 资源 | 路径 |
| --- | --- |
| 工程目录 | `/home/ayu/my_projects/voxstream` |
| 虚拟环境 | `/home/ayu/my_projects/voxstream/.venv` |
| ASR 启动脚本 | `/home/ayu/my_projects/voxstream/scripts/serve_qwen3_asr.sh` |
| ASR 基准脚本 | `/home/ayu/my_projects/voxstream/scripts/benchmark_asr_realtime.py` |
| 模型目录 | `$HOME/models/Qwen3-ASR-0.6B` |

## 3. 启动、健康检查与停止

### 3.1 前台启动

```bash
cd /home/ayu/my_projects/voxstream
bash scripts/serve_qwen3_asr.sh
```

脚本默认监听 `127.0.0.1:8001`，并以 `exec` 启动 `sgl-omni serve`。需要覆盖模型路径或端口时，可使用环境变量：

```bash
PORT=8002 \
QWEN3_ASR_MODEL_PATH="$HOME/models/Qwen3-ASR-0.6B" \
bash scripts/serve_qwen3_asr.sh
```

### 3.2 带内存保护的常驻启动

本机曾因多个模型和 CUDA Graph 捕获耗尽主机内存而卡死。所有重型服务都应通过 systemd cgroup 限制内存：

```bash
systemd-run --user \
  --unit=voxstream-asr \
  --property=MemoryHigh=3584M \
  --property=MemoryMax=4608M \
  --working-directory="$PWD" \
  /bin/bash scripts/serve_qwen3_asr.sh
```

查看状态与资源：

```bash
systemctl --user show voxstream-asr \
  --property=ActiveState,SubState,MainPID,MemoryHigh,MemoryMax,MemoryCurrent,MemoryPeak

journalctl --user -u voxstream-asr -f
```

停止服务：

```bash
systemctl --user stop voxstream-asr
```

### 3.3 健康检查

```bash
curl --noproxy '*' -fsS http://127.0.0.1:8001/health
```

ASR 服务的正常响应应满足 `status=healthy`、`running=true`、`stages` 包含 `asr`：

```json
{
  "status": "healthy",
  "running": true,
  "stages": ["asr"],
  "total_requests": 0,
  "pending_completions": 0
}
```

VoxStream 的统一健康检查为：

```bash
curl --noproxy '*' -fsS http://127.0.0.1:8010/api/health
```

如果 `asr.ok=false`，前端麦克风按钮会保持禁用。

## 4. 当前生效配置

以下参数来自 [`scripts/serve_qwen3_asr.sh`](../scripts/serve_qwen3_asr.sh) 的默认值。

| 环境变量 | 默认值 | 对应参数 | 选择原因 |
| --- | --- | --- | --- |
| `QWEN3_ASR_MODEL_PATH` | `$HOME/models/Qwen3-ASR-0.6B` | `--model-path` | 本地 0.6B 模型目录 |
| `QWEN3_ASR_MODEL_NAME` | `Qwen/Qwen3-ASR-0.6B` | `--model-name` | 对外模型名 |
| `HOST` | `127.0.0.1` | `--host` | 仅本机访问 |
| `PORT` | `8001` | `--port` | 与 VoxStream 默认配置一致 |
| 固定参数 | 开启 | `--enable-realtime` | 暴露 `/v1/realtime` |
| `QWEN3_ASR_DTYPE` | `float16` | `--asr.factory.dtype` | 比默认精度更省显存 |
| `QWEN3_ASR_ATTENTION_BACKEND` | `triton` | `--asr.engine.attention_backend` | 当前环境可用的低显存路径 |
| `QWEN3_ASR_ENABLE_PRE_LM_ENCODER` | `false` | `--asr.factory.enable_pre_lm_encoder` | 降低启动与运行内存开销 |
| `QWEN3_ASR_ENABLE_ENCODER_CUDA_GRAPH` | `false` | `--asr.factory.enable_encoder_cuda_graph` | 捕获收益小，且多占约 400 MiB |
| `QWEN3_ASR_STREAM_EMIT_INTERVAL_S` | `0.01` | `--asr.factory.stream_emit_interval_s` | 缩短尾包等待 |
| `QWEN3_ASR_KV_CACHE_BYTES` | `128MiB` | `--asr.engine.kv_cache_bytes` | 实时短轮次足够，避免过度预留 |
| `QWEN3_ASR_MAX_RUNNING_REQUESTS` | `1` | `--asr.engine.max_running_requests` | 单路模式稳定尾延迟 |
| `QWEN3_ASR_MAX_QUEUED_REQUESTS` | `1` | `--asr.engine.max_queued_requests` | 限制排队，避免积压 |
| 固定参数 | `true` | `--asr.engine.disable_prefill_cuda_graph` | 省去启动与显存开销 |
| 固定参数 | `false` | `--asr.engine.enable_torch_compile` | 避免额外编译时间和内存 |
| 固定参数 | `0` | `--asr.factory.prefill_coalesce_requests` | 单路场景关闭 prefill 合并 |
| 固定参数 | `1 / 4` | `request_build_max_workers / pending` | 控制请求构建资源 |

decode CUDA Graph 保持默认开启，没有通过额外参数禁用。此前实测关闭 decode graph 会使热请求约慢 4.5 倍。

脚本还暴露 `QWEN3_ASR_MM_ATTENTION_BACKEND`、`QWEN3_ASR_CPU_OFFLOAD_GB`、`QWEN3_ASR_PRE_LM_CACHE_SIZE_BYTES`、`QWEN3_ASR_PRE_LM_CACHE_MAX_ENTRIES`、`QWEN3_ASR_PRE_LM_MAX_BATCH_SIZE`，默认均为空，不传入额外参数。

## 5. 调优结果

### 5.1 逐项对比

以下数据来自同一台 RTX 2060、同一段约 7.6 秒中文音频的纵向调优，用于比较参数方向，不应作为其他硬件的 SLA。

| 配置 | 显存占用 | 热请求首个 partial / 尾包转写 | 结论 |
| --- | --- | --- | --- |
| 初始基线 | `2513 MiB` | `424.1 / 293.0 ms` | 可运行，但显存和延迟都有优化空间 |
| FP16 + pre-LM 参数调整 + batch=1 | `2345 MiB` | `339.9 / 298.4 ms` | 降低显存，改善首个 partial |
| 叠加 `stream_emit_interval_s=0.01` | `2345 MiB` | `371.7 / 176.1 ms` | 显著缩短尾包等待 |
| 叠加关闭 pre-LM encoder | `2345 MiB` | `303.3 / 199.8 ms` | 不增加显存，整体更适合单路实时 |
| 开启 encoder CUDA Graph | `2745 MiB` | `289.8 / 196.4 ms` | 延迟收益有限，多占约 400 MiB |
| Triton 最终组合 | 约 `1921 MiB` 设备占用 | 热尾包约 `119-132 ms` | **当前默认配置**，显存与尾延迟最均衡 |
| `cpu_offload_gb=1` | `1509 MiB` | 热尾包约 `2405 ms` | 显存更低，但不可用于实时对话 |

### 5.2 当前脚本默认配置复测

使用 `offline_tts_output.wav`（约 7.6 秒，识别文本“你好。”）复测：

| 场景 | 首个 partial | `speech_stopped_to_final` | `stream_end_to_final` | 识别文本 |
| --- | --- | --- | --- | --- |
| 冷请求，`--fast` | 未记录 | `1492.7 ms` | `1676.3 ms` | `你好。` |
| 热请求，`--fast` | 未记录 | `119.3 ms` | `380.1 ms` | `你好。` |
| 真实 40 ms 节奏上传 | `286.7 ms` | `272.9 ms` | `-4.3 ms` | `你好。` |

说明：

- `--fast` 连续发送全部 PCM，不模拟真实播放节奏，因此相对 `stream_end` 的尾延迟会更大。
- 真实节奏上传时，`speech_stopped` 由服务端 VAD 判断；最终转写通常早于尾部静音发送结束，所以 `stream_end_to_final` 可以为负数。
- 冷请求包含 Triton JIT 编译，不应拿来估算稳定交互延迟。

### 5.3 预热要求

服务刚启动后执行一次识别：

```bash
.venv/bin/python scripts/benchmark_asr_realtime.py \
  --audio ./offline_tts_output.wav \
  --name warmup \
  --fast
```

预热完成后再测真实节奏：

```bash
.venv/bin/python scripts/benchmark_asr_realtime.py \
  --audio ./offline_tts_output.wav \
  --name paced
```

需要比较不同 VAD、chunk 和 decode interval 时，可追加 `--matrix`。默认浏览器接入参数为：`decode_interval_ms=200`、`threshold=0.5`、`prefix_padding_ms=200`、`silence_duration_ms=500`。

## 6. 显存与主机内存边界

### 6.1 单 ASR 服务

当前 `voxstream-asr` 运行状态：

| 指标 | 实测值 |
| --- | --- |
| 整卡显存 `memory.used` | 约 `2057 MiB` |
| 整卡显存 `memory.free` | 约 `3899 MiB` |
| cgroup 当前内存 `MemoryCurrent` | 约 `3.45 GiB` |
| cgroup 峰值内存 `MemoryPeak` | 约 `3.50 GiB` |
| cgroup `MemoryHigh` | `3584 MiB`（`3.5 GiB`） |
| cgroup `MemoryMax` | `4608 MiB`（`4.5 GiB`） |

ASR 本身约占用 `1.9-2.1 GiB` 显存，但这不意味着剩余约 4GB 足以再运行 Qwen3-TTS。

### 6.2 与 Qwen3-TTS 并发的硬件要求

| 服务 | 显存 | 主机内存峰值 |
| --- | --- | --- |
| Qwen3-ASR 当前配置 | 约 `1.92-2.06 GiB` | 约 `3.50 GiB` |
| Qwen3-TTS 稳定基线 | 约 `5651 MiB` 已用 | 约 `6.00 GiB` |
| Qwen3-TTS 低内存候选 | 约 `5677 MiB` 已用 | 约 `4.77 GiB` |
| 双服务最低估算 | 约 `7.4-7.6 GiB` | 至少 `8.27 GiB`，另需系统与浏览器 |

结论：

- 6GB RTX 2060 无法同时装下两个模型，无论 TTS 使用默认配置还是低内存候选。
- 7.5 GiB WSL 主机内存同样不足，且低内存候选的 TTS 首包抖动明显。
- `cpu_offload_gb` 不能作为双服务方案：ASR 上严重拖慢尾包，TTS 上未释放可见显存。
- 当前机器应分时运行两个模型；完整双服务部署建议至少 **12GB 显存 + 16GB 主机内存**。

## 7. 实时 WebSocket 协议

### 7.1 Qwen3-ASR 服务端协议

VoxStream 连接：

```text
ws://127.0.0.1:8001/v1/realtime?intent=transcription
```

握手顺序：

1. 服务端发送 `session.created`。
2. 客户端发送 `session.update`。
3. 服务端返回 `session.updated`。

`session.update` 示例：

```json
{
  "type": "session.update",
  "session": {
    "language": "Chinese",
    "decode_interval_ms": 200,
    "input_audio_format": "pcm16",
    "turn_detection": {
      "type": "server_vad",
      "threshold": 0.5,
      "prefix_padding_ms": 200,
      "silence_duration_ms": 500
    }
  }
}
```

音频以 base64 PCM16 追加：

```json
{
  "type": "input_audio_buffer.append",
  "audio": "<base64 pcm16>"
}
```

取消或重置当前输入：

```json
{"type": "input_audio_buffer.clear"}
```

服务端主要事件：

- `input_audio_buffer.speech_started`
- `input_audio_buffer.speech_stopped`
- `input_audio_buffer.committed`
- `input_audio_buffer.cleared`
- `transcription.segment`，通过 `is_final` 区分 partial 和最终文本
- `error`

### 7.2 浏览器到 VoxStream

浏览器连接：

```text
ws://127.0.0.1:8010/api/voice/stream
```

输入音频要求：

| 项目 | 值 |
| --- | --- |
| 采样率 | `16000 Hz` |
| 声道 | `1` |
| 位深 | `16-bit signed PCM` |
| 字节序 | little-endian |
| 单条消息上限 | `64 KiB` |
| 前端发送块 | `640` 样本，约 `40 ms` |

每次二进制消息必须是完整的 16-bit 样本，即字节长度必须为偶数。前端通过 AudioWorklet 重采样到 16 kHz 后发送。

### 7.3 VoxStream 到浏览器

`asr_final` 到达后，VoxStream 阻止继续上传 PCM，把文本加入历史并启动 Agent 回合。Agent 自动调用 `speak_reply`，Qwen3-TTS 的 24 kHz PCM 音频以 base64 放在 `audio` 事件中。

主要事件：

| 阶段 | 事件 |
| --- | --- |
| 会话就绪 | `voice_ready`、`session.initialized` |
| VAD 与识别 | `voice_speech_started`、`asr_partial`、`voice_speech_stopped`、`voice_committed`、`asr_final` |
| Agent | `turn_start`、`status`、`tool_call_start`、`tool_call` |
| 音频 | `audio_start`、`audio`、`audio_end`、`done` |
| 控制 | `voice_cancelled`、`voice_cleared`、`voice_resumed`、`pong`、`error` |

客户端控制事件：

- `session.init`：同步历史。
- `voice.cancel`：取消当前 Agent/TTS 回合。
- `voice.clear`：清空历史并重置输入。
- `voice.resume`：在回合处理完成后恢复 ASR 输入。
- `ping`：保活。

## 8. 与 Qwen3-TTS 的分时联调

### 8.1 验证 ASR -> Agent

1. 启动 `voxstream-asr` 和 `voxstream-app`。
2. 确认 `http://127.0.0.1:8010/api/health` 中 `asr.ok=true`。
3. 打开前端并点击麦克风，说一句中文。
4. 预期看到 `voice_speech_started`、`asr_partial`、`asr_final`，随后 Agent 调用 `speak_reply`。
5. 由于 TTS 未启动，最后应看到 `tts_failed`。这代表 ASR 到 Agent 链路正常，不代表完整语音回复已经完成。

### 8.2 验证 Agent -> TTS

1. 停止 `voxstream-asr`：

   ```bash
   systemctl --user stop voxstream-asr
   ```

2. 启动 `voxstream-tts`，等待 `/health` 正常。
3. 确认 `http://127.0.0.1:8010/api/health` 中 `tts.ok=true`、`asr.ok=false`。
4. 在页面文本框中发送问候，或在服务端调用 `POST /api/chat/stream`。
5. 预期 Agent 自动调用 `speak_reply`，持续收到 `audio_start`、`audio`、`audio_end`。

两个模型不要在当前机器上同时启动。只有升级到满足上述显存和内存要求的硬件后，才应让 `voxstream-tts` 与 `voxstream-asr` 同时在线。

## 9. 故障排查

### 首次请求慢约 1.5 秒

这是 Triton JIT 编译，不是稳态推理延迟。启动后先运行一次 `benchmark_asr_realtime.py --fast` 预热。

### 热尾包延迟突然升高

检查：

- 是否误设置了 `QWEN3_ASR_CPU_OFFLOAD_GB`。
- 是否开启了 `QWEN3_ASR_ENABLE_ENCODER_CUDA_GRAPH=true`。
- 是否有其他 GPU 进程或 Qwen3-TTS 同时运行。
- 主机是否已经 swap 抖动，可检查 `free -h` 和 cgroup `MemoryPeak`。

### 前端麦克风按钮不可用

检查 `GET /api/health` 中 `asr.ok` 是否为 `true`，以及浏览器控制台是否成功建立 `/api/voice/stream` 和完成麦克风授权。

### 识别结果过早或一直不提交

浏览器默认 `silence_duration_ms=500`。调小可以更快提交回合，但更容易被环境噪声误触发；调大则更稳，但等待明显增加。当前 `decode_interval_ms` 在 VoxStream 中最小为 `200 ms`。

### 进程退出或主机响应迟缓

确认服务由 `systemd-run --user` 启动并设置了 `MemoryHigh` 和 `MemoryMax`。不要在未设置内存限制的情况下同时启动 TTS、ASR 或重复启动同一服务。

## 10. 开发验收清单

- [ ] `bash -n scripts/serve_qwen3_asr.sh` 通过。
- [ ] `/health` 返回 `status=healthy`、`running=true`、`stages` 包含 `asr`。
- [ ] 服务启动后已执行一次预热请求。
- [ ] 完整识别测试文本正确，冷请求与热请求分开记录。
- [ ] 真实 40 ms 节奏测试的尾包延迟处于当前基线同一量级。
- [ ] `nvidia-smi` 仍有充足剩余显存，没有其他模型共享 GPU。
- [ ] `MemoryHigh`、`MemoryMax` 已设置，cgroup 峰值未触发 swap 抖动。
- [ ] 同一时间只运行 Qwen3-ASR 或 Qwen3-TTS 中的一个。
- [ ] 前端能收到 `asr_final`，Agent 能自动调用 `speak_reply`。
- [ ] 升级到双模型硬件后，再验证 ASR、Agent、TTS 同时在线且没有 OOM。
