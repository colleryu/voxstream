# Qwen3-TTS RTX 2060 工程部署与开发指南

> 状态：当前可用稳定基线  
> 最后验证：2026-12-20  
> 适用硬件：NVIDIA GeForce RTX 2060 6GB（`sm75`）  
> 服务地址：`http://127.0.0.1:8000`  
> 配置唯一来源：[`scripts/serve_qwen3_tts.sh`](../scripts/serve_qwen3_tts.sh)

本文记录当前 Qwen3-TTS 部署环境的启动方式、参数选择依据、实测性能、显存边界、实时流式接入方法以及后续开发时需要规避的配置。脚本与本文不一致时，以启动脚本为准；升级 SGLang-Omni 或驱动后，应重新执行基准测试并更新本文。

## 1. 结论摘要

- 最初观察到的约 19 秒延迟不是单纯的服务首次启动开销。在旧配置下，连续两次非流式 WAV 请求分别耗时 `29.640s` 和 `25.204s`，几乎每次请求都会等待整段音频生成完成。
- 当前配置使用 Engine CUDA Graph、Vocoder 初始 CUDA Graph 和 `mem-fraction-static=0.96`，在 RTX 2060 6GB 上可实现**单路实时流式 TTS**。
- 2026-12-20 对当前脚本默认配置的最新复核结果为：冷/热请求 TTFA `445.4ms / 440.9ms`，RTF `0.537 / 0.510`，生成速度约为实时播放的 1.9 倍。早期不同文本和运行条件下的调优记录曾达到 TTFA `120-130ms`、RTF 约 `0.40`，该数据保留在第 7 节历史对比中，不作为当前稳定基线。
- 非流式 WAV 请求仍需等待整段音频生成完成，早期实测为 `4.074s` 至 `6.989s`。实时对话必须使用 `stream=true` 和 `response_format=pcm`。
- 该进程同一时刻只能运行 1 个生成请求，最多再排队 4 个请求；RTX 2060 6GB 不适合多路并发的实时语音服务。
- 峰值显存非常紧张。最新复核中空闲 `memory.used` 约 `5651 MiB`，请求峰值可接近显存上限；主机 cgroup 当前/峰值约 `5.89 / 6.00 GB`。非确定性且关闭全部 Vocoder Graph 的候选可把主机内存峰值降到约 `4.77 GiB`，但首包延迟波动明显，未设为默认。
- 当前 Qwen3-TTS 与 Qwen3-ASR 不能在这台 6GB 显存、7.5 GiB 主机内存机器上同时运行。双服务最低估算约需 `7.4-7.6 GiB` 显存和 `8.27 GiB` 以上主机内存，建议至少使用 **12GB 显存 + 16GB 主机内存**。

## 2. 适用范围

### 支持的场景

- 单会话、单路实时语音合成。
- 将回复切分为短句或短段落，逐句流式合成和播放。
- 本地开发、接口联调、语音交互原型。
- 在 6GB 显存预算内复现当前延迟性能。

### 不支持或未验证的场景

- 多个用户同时进行实时 TTS。
- 单次合成数分钟以上的长文本。
- 与 Stable Diffusion、LLM 或其他 GPU 进程共用同一张 RTX 2060。
- 对首包延迟、可用性或并发有严格 SLA 的生产流量。
- 依赖 stateful / incremental codec 解码路径的功能。

## 3. 运行环境

| 项目 | 当前值 |
| --- | --- |
| GPU | NVIDIA GeForce RTX 2060 |
| 显存 | `6144 MiB` |
| 计算能力 | `7.5`（`sm75`） |
| NVIDIA 驱动 | `621.47` |
| Python | `3.12.3` |
| PyTorch | `2.14.1+cu130` |
| CUDA Runtime | `13.0` |
| SGLang-Omni | `0.3.0` |
| SGLang | `1.0.0` |
| FlashInfer | `0.7.4`（cu13） |
| Triton | `3.8.0` |
| 注意力实现 | 当前环境未启用 `flash-attn` |

本地路径：

| 资源 | 路径 |
| --- | --- |
| 工程目录 | `/home/ayu/my_projects/voxstream` |
| 虚拟环境 | `/home/ayu/my_projects/voxstream/.venv` |
| 启动脚本 | `/home/ayu/my_projects/voxstream/scripts/serve_qwen3_tts.sh` |
| 离线 WAV 示例 | `/home/ayu/my_projects/voxstream/test/qwen3-tts.py` |
| 模型目录 | `$HOME/models/Qwen3-TTS-12Hz-1.7B-CustomVoice` |

模型检查点信息：

- 模型：`Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`
- 模型类型：`custom_voice`
- 参数量标识：`1b7`
- 音频 tokenizer：`12Hz`
- `model.safetensors` 大小：`3,833,402,552` 字节，约 `3.57 GiB`

> 启动脚本不会自动读取工程根目录下的 `.env`。环境变量应由 shell、容器或进程管理器显式注入。

## 4. 启动、检查与停止

### 4.1 启动服务

```bash
cd /home/ayu/my_projects/voxstream
bash scripts/serve_qwen3_tts.sh
```

脚本默认以前台方式运行 `sgl-omni serve`，最终通过 `exec` 启动服务进程。开发时可以直接在终端观察日志；常驻运行时应交给 `systemd`、`supervisor` 或容器编排管理，并采集标准输出和标准错误。

脚本支持以下环境变量覆盖：

| 环境变量 | 默认值 | 用途 |
| --- | --- | --- |
| `VOXSTREAM_VENV` | `<工程根目录>/.venv` | 指定包含 `sgl-omni` 的虚拟环境 |
| `QWEN3_TTS_MODEL_PATH` | `$HOME/models/Qwen3-TTS-12Hz-1.7B-CustomVoice` | 指定模型目录 |
| `PORT` | `8000` | 指定 HTTP 监听端口 |

示例：

```bash
PORT=8001 \
QWEN3_TTS_MODEL_PATH="$HOME/models/Qwen3-TTS-12Hz-1.7B-CustomVoice" \
bash scripts/serve_qwen3_tts.sh
```

脚本会把额外参数原样传给 `sgl-omni`：

```bash
bash scripts/serve_qwen3_tts.sh --log-level info
```

使用额外的同名参数覆盖默认值时，应在变更后重新记录完整启动命令并复测显存和延迟。

### 4.2 CUDA 兼容处理

当前虚拟环境中的 CUDA 13 wheel 将工具链安装在 `nvidia/cu13`，而 FlashInfer 0.7.x 和 `deep_gemm` 仍按传统 `CUDA_HOME` 与 `lib64` 布局查找依赖。启动脚本会执行以下兼容处理：

1. 若未显式设置 `CUDA_HOME`，自动指向 `.venv/.../nvidia/cu13`。
2. 如缺少 `nvidia/cu13/lib64`，创建指向 `lib` 的符号链接。
3. 如缺少 `libcudart.so`，创建指向 `libcudart.so.13` 的符号链接。
4. 如缺少 `stubs/libcuda.so`，尝试从系统 WSL 或 `/usr/local/cuda` 路径创建符号链接。

该逻辑针对 Python 3.12 和 CUDA 13 目录结构编写。更换 Python 或 CUDA wheel 版本时，应同步检查脚本路径。

### 4.3 健康检查

服务启动完成后执行：

```bash
curl --noproxy '*' -fsS http://127.0.0.1:8000/health
```

正常响应示例：

```json
{
  "status": "healthy",
  "running": true,
  "stages": ["preprocessing", "vocoder", "tts_engine"],
  "entry_stage": "preprocessing",
  "total_requests": 0,
  "pending_completions": 0
}
```

`status=healthy`、`running=true` 且三个 stage 均存在，表示服务已进入可接收请求状态。启动阶段会加载模型并捕获所需的 CUDA Graph，健康检查失败时不应提前切流。

### 4.4 停止服务

前台运行时使用 `Ctrl+C` 优雅停止。后台运行时，由进程管理器发送停止信号并记录 PID；不要在服务处理请求时直接用 `kill -9` 终止。

## 5. 当前生效配置

以下参数全部来自 [`scripts/serve_qwen3_tts.sh`](../scripts/serve_qwen3_tts.sh)。

| 参数 | 当前值 | 说明 |
| --- | --- | --- |
| `--model-path` | `$HOME/models/Qwen3-TTS-12Hz-1.7B-CustomVoice` | 使用 1.7B CustomVoice 检查点 |
| `--port` | `8000` | HTTP 服务端口 |
| `--vocoder.factory.codec_state_slots` | `1` | 与单并发模型匹配，减少 codec 状态副本 |
| `--vocoder.factory.enable_stateful_codec_decoder` | `false` | `sm75` 上 stateful 路径触发 `fused_bias_snake_beta` 连续性断言，当前使用稳定路径 |
| `--vocoder.factory.initial_cuda_graph` | `true` | 启用 Vocoder 初始图，降低首包延迟并稳定 chunk 间隔 |
| `--vocoder.factory.followup_cuda_graph` | `false` | 6GB 显存上同时捕获初始图和后续图会导致无显存留给 KV cache |
| `--vocoder.factory.incremental_codec_cuda_graph` | `false` | 依赖 stateful/incremental codec 路径，`sm75` 上不可用 |
| `--vocoder.factory.incremental_codec_compile` | `false` | 之前实测触发 Dynamo `Unsupported python_type()` 及 Triton 相关错误 |
| `--vocoder.factory.enable_deterministic_inference` | `true` | 走已验证的确定性左上下文路径 |
| `--tts_engine.engine.max_running_requests` | `1` | 6GB 显存只允许单路活跃生成 |
| `--tts_engine.engine.max_queued_requests` | `4` | 活跃请求之外最多排队 4 个请求 |
| `--tts_engine.engine.disable_cuda_graph` | `false` | 启用 Engine decode CUDA Graph，是主要优化项 |
| `--tts_engine.engine.disable_prefill_cuda_graph` | `true` | 短句场景下 prefill 开销占比较低，关闭以节省显存和启动开销 |
| `--tts_engine.engine.max_prefill_tokens` | `512` | 限制单次 prefill token 上限；不等于 512 token 的请求一定能装入 KV 池 |
| `--mem-fraction-static` | `0.96` | 当前稳定性与 KV 容量的折中点 |

注意：确定性推理默认策略通常会关闭 Vocoder CUDA Graph，因此这里必须显式设置 `initial_cuda_graph=true`，才能复现当前首包性能。

## 6. 显存与 KV 预算

### 6.1 显存占用

稳定基线启动完成且空闲时：

```text
memory.total: 6144 MiB
memory.used:  5651 MiB
memory.free:   305 MiB
```

GPU 同时存在约 `188 MiB` 的驱动保留或其他不可分配空间。当前配置在请求峰值附近观察到：

- `memory.used`：约 `5919 MiB`
- 实际 `memory.free`：约 `37 MiB`

因此，这张卡上的服务必须独占 GPU。即使只是启动浏览器硬件加速、视频处理或其他 CUDA 进程，也可能触发显存不足。

### 6.2 KV 池与请求长度

- `mem-fraction-static=0.96` 对应的 KV 池容量为约 `489` tokens。
- 12Hz codec 每秒产生约 `12.5` 个 token。仅按输出粗算，489 tokens 约对应 39 秒音频。
- prompt、条件信息与生成 token 会共同占用 KV 空间，因此不能把 39 秒作为可承诺的输入或输出长度。
- `max_prefill_tokens=512` 只是 prefill 上限，KV 池本身只有约 489 tokens；长 prompt 仍可能触发预算不足。
- 实测流式短句输出 `9.84s` 和 `11.36s` 均正常以 `finish_reason=stop` 结束；未观察到 `budget_exhausted`。

开发时应满足：

1. 按中文标点和语义将回复拆成短句或短段落。
2. 由客户端逐句请求，不要依赖单次生成超长文本。
3. 对 `budget_exhausted`、空音频和提前结束做显式处理。
4. 记录每个请求的文本 token/字符数、音频时长与结束原因，用于持续校准可用长度。

## 7. 性能基线与最新复核

### 7.1 指标定义

| 指标 | 定义 |
| --- | --- |
| TTFA | 从发送 HTTP 请求到收到第一段可播放音频字节的时间 |
| RTF | 服务端总生成耗时 `total_time / audio_duration`；小于 1 表示快于实时播放 |
| Chunk 间隔 | 相邻两块流式音频到达客户端的时间差 |
| 非流式 WAV 耗时 | 从请求开始到完整 WAV 返回的时间，不包含实时播放时间 |

流式 PCM 为单声道、16-bit 有符号整数，默认采样率 `24000Hz`。音频时长可按以下公式计算：

```text
duration_seconds = pcm_bytes / (sample_rate * 2 * channels)
```

当前格式下：

```text
duration_seconds = pcm_bytes / 48000
```

### 7.2 早期关键优化对比（历史测量）

以下结果均为 RTX 2060 6GB 上早期调优时的实测值。文本长度、服务运行状态和预热程度与 7.4 节最新复核不同，只用于同一台机器、同一模型和相近 prompt 的纵向比较，不应直接作为当前基线或其他硬件的 SLA。

| 配置 | 非流式 WAV 第 1 / 第 2 次 | WAV RTF | 流式 TTFA | 流式总耗时 / 音频时长 | 流式 RTF | Chunk 间隔中位数 / 最大值 |
| --- | --- | --- | --- | --- | --- | --- |
| 旧基线：CUDA Graph 全关，`mem-fraction-static=0.95` | `29.640s / 25.204s` | `2.917 / 2.813` | `0.551s` | `16.485s / 8.080s` | 大于 1 | `1.226s / 1.525s` |
| 仅启用 Engine CUDA Graph | `10.929s / 10.934s` | `1.380 / 1.470` | `0.448s` | `13.980s / 12.400s` | 大于 1 | `0.482s / 1.096s` |
| 早期调优基线：Engine Graph + Vocoder 初始图 + `0.96` | `6.989s / 4.074s` | `0.747 / 0.504` | `0.130s / 0.120s` | `3.959s / 9.840s`；`4.533s / 11.360s` | `0.402 / 0.399` | `238.6ms / 293.1ms`；`246.3ms / 282.5ms` |

结论：

- 旧配置 RTF 在 `2.8` 左右，单路生成速度只有实时播放的约三分之一，因此延迟会持续累积。
- 仅启用 Engine CUDA Graph 后流式明显改善，但总生成仍慢于播放。
- 早期调优配置将总生成速度提升到实时播放的约 2.5 倍，是能支撑单路实时播放的关键。最新复核虽然 TTFA 和 RTF 高于该次记录，但仍保持约 1.9 倍实时速度。

### 7.3 历史长文本流式基线

以下为早期调优时连续合成较长文本的记录，用于观察 chunk 间隔和播放连续性。

| 指标 | 第 1 次 | 第 2 次 |
| --- | --- | --- |
| TTFA | `0.130s` | `0.120s` |
| 总生成耗时 | `3.959s` | `4.533s` |
| 输出音频时长 | `9.840s` | `11.360s` |
| RTF | `0.402` | `0.399` |
| Chunk 数量 | `18` | `20` |
| Chunk 间隔中位数 | `238.6ms` | `246.3ms` |
| Chunk 间隔 p95 / 最大值 | `293.1ms` | `282.5ms` |

按输出总量平均，单块音频约包含 `547ms` 至 `568ms` 内容，明显长于 chunk 到达间隔。因此只要客户端使用合理的小型缓冲，播放过程可以持续运行而不会因 ~240ms 至 ~290ms 的到达间隔产生欠载。

### 7.4 2026-12-20 最新复核

#### 当前脚本默认稳定基线

配置为确定性推理 + Vocoder 初始 CUDA Graph + Engine CUDA Graph + `mem-fraction-static=0.96`。

| 指标 | 实测值 |
| --- | --- |
| 服务就绪时间 | 约 `50.56s` |
| 空闲显存 `memory.used` | 约 `5651 MiB` |
| 主机 cgroup `MemoryCurrent` | 约 `5.89 GB` |
| 主机 cgroup `MemoryPeak` | 约 `6.00 GB` |
| 冷请求 TTFA / RTF | `445.4ms / 0.537` |
| 热请求 TTFA / RTF | `440.9ms / 0.510` |

该配置仍是默认选择：首包延迟稳定，RTF 小于 1，能够支撑单路实时流式播放。

#### 低主机内存候选：非确定性 + 关闭全部 Vocoder Graph

启动时额外覆盖：

```bash
QWEN3_TTS_DETERMINISTIC_INFERENCE=false \
QWEN3_TTS_INITIAL_CUDA_GRAPH=false \
QWEN3_TTS_FOLLOWUP_CUDA_GRAPH=false \
QWEN3_TTS_VOCODER_MAX_BATCH_SIZE=1 \
QWEN3_TTS_VOCODER_INITIAL_MAX_BATCH_SIZE=1 \
QWEN3_TTS_VOCODER_FOLLOWUP_MAX_BATCH_SIZE=1 \
QWEN3_TTS_FOLLOWUP_WORKER_COUNT=1 \
bash scripts/serve_qwen3_tts.sh
```

| 指标 | 实测值 |
| --- | --- |
| pipeline 启动 / 总就绪 | 约 `41.8s / 45.27s` |
| 显存 `used / free` | `5677 MiB / 279 MiB` |
| cgroup `MemoryCurrent / MemoryPeak` | 约 `4.48 GiB / 4.77 GiB` |
| swap | 约 `8.7 MiB` |
| 连续三次 TTFA | `678.4ms`、`262.8ms`、`487.3ms` |
| 连续三次 RTF | `0.597`、`0.501`、`0.562` |

该候选降低了主机内存峰值且启动更快，但没有释放可见显存，TTFA 波动也显著增大，因此只作为低内存时的备选，不替代默认稳定基线。

#### 确定性推理 + 关闭 Vocoder Graph

| 指标 | 实测值 |
| --- | --- |
| 总就绪时间 | 约 `46.16s` |
| 显存 `memory.used` | 约 `5677 MiB` |
| cgroup `MemoryCurrent / MemoryPeak` | 约 `5.20 GB / 5.24 GB` |
| swap | 约 `275 MiB` |
| 冷/热 TTFA | `534.6ms / 297.8ms` |
| RTF | `0.533 / 0.555` |

与默认稳定基线相比，该组合没有明显主机内存收益，还增加了 swap，因此不推荐。

## 8. HTTP API

### 8.1 端点

```text
POST http://127.0.0.1:8000/v1/audio/speech
Content-Type: application/json
```

### 8.2 请求字段

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `model` | string | 使用 `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` |
| `input` | string | 待合成文本 |
| `voice` | string | 音色名，见下方列表 |
| `language` | string | 语言，`Auto` 或受支持的语言名 |
| `response_format` | string | 非流式常用 `wav`；实时流式推荐 `pcm`，也支持流式 `wav` |
| `stream` | boolean | `false` 等待完整文件；`true` 分块返回 |
| `stream_format` | string | `audio` 返回原始音频流；`sse` 返回 Server-Sent Events 封装 |
| `sample_rate` | integer | 可选；不传时由模型输出默认 `24000Hz`，实际值以响应头为准 |

已支持的 `language` 值：

```text
Auto, Chinese, English, Japanese, Korean, German, French, Russian,
Portuguese, Spanish, Italian
```

CustomVoice 模型内置音色：

```text
Vivian, Serena, Uncle_Fu, Dylan, Eric, Ryan, Aiden, Ono_Anna, Sohee
```

### 8.3 流式请求示例

```json
{
  "model": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
  "input": "你好，这是实时语音测试。",
  "voice": "Ryan",
  "language": "Chinese",
  "response_format": "pcm",
  "stream": true,
  "stream_format": "audio"
}
```

流式响应可能包含以下响应头：

| 响应头 | 示例 | 说明 |
| --- | --- | --- |
| `X-Request-Id` | 服务端生成 | 请求追踪 ID |
| `X-Sample-Rate` | `24000` | PCM 采样率 |
| `X-Channels` | `1` | 单声道 |
| `X-Bit-Depth` | `16` | 每样本 16-bit |
| `X-SGLang-Omni-Speech-Id` | 服务端生成 | 本次语音合成 ID |

当 `response_format=pcm` 且 `stream=true`、`stream_format=audio` 时，响应体是原始单声道 `s16le` PCM 数据流，不包含 WAV 文件头。播放器必须使用响应头中的采样率、声道数和位深。

### 8.4 非流式与流式的区别

| 模式 | 服务端行为 | 客户端体验 |
| --- | --- | --- |
| `stream=false`、`response_format=wav` | 完成整段推理后一次返回 WAV | 必须等待完整音频生成，早期实测 `4s` 至 `7s` |
| `stream=true`、`response_format=pcm` | 边生成边返回 PCM chunk | 早期调优约 `0.12-0.13s`，本次复核约 `0.44s`；均可立即排队播放 |
| `stream=true`、`response_format=wav` | 分块返回 WAV 格式数据 | 可用，但客户端需处理 WAV 头与数据边界；实时播放优先使用 PCM |
| `stream_format=sse` | 使用 SSE 帧封装音频事件 | 适合需要事件元数据的调用方，不是最低开销的原始播放路径 |

现有 [`test/qwen3-tts.py`](../test/qwen3-tts.py) 是阻塞式 WAV 示例，仅适合检查服务可用性和离线保存文件，不应作为实时语音接入代码。

### 8.5 Python 流式消费示例

```python
import requests


URL = "http://127.0.0.1:8000/v1/audio/speech"
MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
FRAME_20MS_24K_MONO_S16 = 960  # 24000 * 2 bytes * 0.02s


def stream_pcm(text: str, voice: str = "Ryan", language: str = "Chinese"):
    payload = {
        "model": MODEL,
        "input": text,
        "voice": voice,
        "language": language,
        "response_format": "pcm",
        "stream": True,
        "stream_format": "audio",
    }

    with requests.post(
        URL,
        json=payload,
        stream=True,
        timeout=(5, 120),
    ) as response:
        response.raise_for_status()

        sample_rate = int(response.headers.get("X-Sample-Rate", "24000"))
        channels = int(response.headers.get("X-Channels", "1"))
        bit_depth = int(response.headers.get("X-Bit-Depth", "16"))

        if (sample_rate, channels, bit_depth) != (24000, 1, 16):
            raise RuntimeError(
                f"unexpected audio format: {sample_rate}Hz/{channels}ch/{bit_depth}bit"
            )

        pending = bytearray()
        for chunk in response.iter_content(chunk_size=960):
            if not chunk:
                continue

            pending.extend(chunk)
            while len(pending) >= FRAME_20MS_24K_MONO_S16:
                yield bytes(pending[:FRAME_20MS_24K_MONO_S16])
                del pending[:FRAME_20MS_24K_MONO_S16]

        if pending:
            yield bytes(pending)
```

使用方式：

```python
for pcm_20ms in stream_pcm("你好，这是实时语音测试。"):
    player.write(pcm_20ms)  # 替换为实际音频设备或播放器实现
```

实现要点：

- 不要读取 `response.content`，它会等待完整响应体结束，抵消流式收益。
- 不要假设每次 `iter_content` 返回的 chunk 大小固定，也不要把单次网络 chunk 当成完整 PCM 帧。示例通过累积缓冲区按 20ms 帧切分。
- 连接超时和读取超时是业务级参数。示例中的 `(5, 120)` 只是保守起始值，应根据排队策略和 SLA 调整。
- 在把首帧送入播放设备前，应先校验响应头格式。

## 9. 实时客户端开发规范

### 9.1 串行化与背压

- 服务端 `max_running_requests=1`，同一时刻只有一个请求真正进行推理。
- 服务端最多排队 4 个请求。客户端不要因句子切分而一次性无上限并发提交所有句子。
- 建议客户端维护有界发送队列，并按“当前句正在播放、下一句最多预取 1 句”的方式控制队列深度。
- 队列满时应停止继续提交，而不是立即高频重试。重试应采用指数退避，并记录服务端返回的状态码。

### 9.2 播放缓冲

- 建议先缓存约 `100ms` 至 `300ms` PCM，再启动播放器；上线前应按目标硬件和实际网络测量欠载率。
- 早期长文本调优中，chunk 到达间隔中位数约 `239ms` 至 `246ms`，p95 约 `283ms` 至 `293ms`。缓冲应能覆盖该抖动，同时避免把首次可听延迟增加到不可接受。
- 实时播放应直接消费 PCM 字节流，不要先写完整文件再播放。
- 处理流结束和剩余不足 20ms 的尾帧，避免最后一个样本块丢失。

### 9.3 打断与取消

- 用户打断时，客户端应立即停止本地播放，关闭当前 HTTP 响应，并丢弃该请求后续到达的所有音频。
- 为每次用户回合分配递增的 generation/session ID，播放队列在消费前校验 ID，避免旧请求的尾音频混入新回复。
- 关闭响应不等于服务端一定能瞬时中止推理。当前单并发实例上，被打断的请求仍可能短暂占用生成槽位；新请求可能进入排队，客户端应避免重复轰击服务。
- 若产品需要严格的服务端取消语义，需要在后续版本中验证 SGLang-Omni 对断连的取消行为及状态码，并补充自动化测试。

### 9.4 文本切分

- 优先按句号、问号、感叹号、分号等自然边界切分。
- 单句过长时再按逗号或语义短语拆分，避免把一个长从句无限堆积到单次请求。
- 若使用预取，需要预留“已预取但用户打断”时的丢弃逻辑。
- 不应把整段长回复一次性发送后再期望通过流式降低首句等待，因为首包仍取决于首个生成 token。

### 9.5 异常处理

客户端至少应处理以下情况：

- 服务未启动、连接被拒绝或健康检查失败。
- HTTP 非 2xx、排队超时和显式超时。
- 流建立成功但只返回部分音频后断开。
- 音频时长为 0、格式响应头异常或 finish reason 不是正常结束。
- `budget_exhausted` 或 KV 预算不足导致的生成提前终止。
- 播放设备写入阻塞造成 RTF 看起来正常但客户端持续欠载。

## 10. 调优矩阵与当前选型依据

以下均为 RTX 2060 6GB 上早期调优的实测探索。性能数字会受 prompt、音色、文本长度、驱动和 SGLang 版本影响；最新复核结果见 7.4 节。

| `mem-fraction-static` | Vocoder CUDA Graph | KV 池 | 非流式 WAV RTF | 流式 TTFA | 流式 RTF | Chunk 中位数 | 峰值显存状态 | 结论 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `0.98` | 初始图开启 | `1227` | `0.857 / 0.851` | `0.269s / 0.125s` | `0.429 / 0.396` | `220.2ms / 227.9ms` | `memory.used` 约 `5941 MiB`，剩余约 `15 MiB` | 性能好，但显存余量过小，未采用 |
| `0.97` | 初始图开启 | `858` | `0.738 / 0.451` | `0.349s / 0.122s` | `0.426 / 0.394` | 约 `242ms` | `memory.used` 约 `5947 MiB`，剩余约 `9 MiB` | 显存余量不足，未采用 |
| `0.97` | 初始图 + follow-up 图 | 无可用 KV 池 | 启动失败 | 启动失败 | 启动失败 | 不适用 | 权重与两组图占满显存 | 6GB 上不可用 |
| `0.96` | 初始图开启 | `489` | `0.747 / 0.504` | `0.130s / 0.120s` | `0.402 / 0.399` | `238.6ms / 246.3ms` | `memory.used` 约 `5919 MiB`，剩余约 `37 MiB` | **历史测得的稳定选型**：保留较多 KV 和相对更好的稳定性；最新复核见 7.4 节 |
| `0.955` | 初始图开启 | `304` | `0.529 / 0.493` | `0.130s / 0.138s` | `0.461 / 0.458` | `278ms / 283ms` | `memory.used` 约 `5917 MiB` | 显存只多出约 2 MiB，却损失大量 KV 容量和流式平滑度，未采用 |

### 调优红线

- 不要在当前 6GB GPU 上开启 `followup_cuda_graph`。启动阶段会因显存不足没有 KV 空间。
- 不要在 `sm75` 上启用 `enable_stateful_codec_decoder`、`incremental_codec_cuda_graph` 或 `incremental_codec_compile`，除非已经升级依赖并重新通过所有验证。
- 不要把 `mem-fraction-static` 提高到 `0.97` 或 `0.98` 后直接上线。虽然请求更快，但 `memory.free` 仅剩个位数到十几 MiB。
- 不要通过增加 `max_running_requests` 来提升并发。KV 池只有约 489 tokens，单路已经接近硬件边界。
- 不要在服务进程中继续调低 `mem-fraction-static` 来换取显存，除非接受更短的请求长度和更明显的流式 chunk 间隔。

## 11. 已知兼容性问题

### Stateful / incremental codec 路径

在 `sm75` 上实验时出现：

```text
fused_bias_snake_beta: each row of conv_output and out is one contiguous span
```

启用 incremental compile 时还出现 Dynamo `Unsupported python_type()` 和 Triton 相关错误。因此当前配置关闭 stateful 解码、incremental codec graph 和 incremental compile。

### 非确定性左上下文图

之前实验中出现图捕获超时，当前使用 `enable_deterministic_inference=true` 保持稳定路径。

2026-12-20 复核确认：关闭确定性推理并同时关闭所有 Vocoder CUDA Graph 后可以启动，主机内存峰值降到约 `4.77 GiB`，但连续 TTFA 在 `262.8ms` 至 `678.4ms` 之间波动，而且显存仍为 `5677 MiB`。因此它不能解决与 Qwen3-ASR 的并发问题，也没有替代默认稳定基线。

### Follow-up Vocoder Graph

初始图和 follow-up 图同时开启会让 6GB 显卡没有剩余空间创建 KV cache，服务无法完成启动。

以上限制与 GPU 架构、显存和当前 `SGLang-Omni 0.3.0` 实现相关。升级软件后可以重新验证，但必须同时检查：

1. 服务能够完整启动并创建 KV 池。
2. 健康检查正常。
3. 连续非流式请求无 `budget_exhausted`。
4. 连续流式请求的 TTFA、chunk 间隔与欠载情况。
5. 请求峰值和空闲时的 `nvidia-smi` 显存余量。

## 12. 生产化建议

当前 RTX 2060 6GB 配置适合单路开发与演示，不建议直接承载多用户生产流量。后续可按优先级推进：

### 12.1 与 Qwen3-ASR 并发的硬件边界

- 当前 Qwen3-TTS 稳定基线显存约 `5651 MiB`，主机内存峰值约 `6.00 GiB`。
- 当前 Qwen3-ASR 优化配置显存约 `1.92-2.06 GiB`，主机内存峰值约 `3.50 GiB`。
- 双服务最低估算需要约 `7.4-7.6 GiB` 显存，主机内存至少 `8.27 GiB`，还要为系统、VoxStream 和浏览器留出余量。
- `cpu_offload_gb=1` 对 TTS 没有释放可见显存，`--stage-offload-components` 在 Qwen3-TTS 上不受支持；ASR 的 `cpu_offload_gb=1` 会把尾包延迟恶化到约 `2.4s`，两者都不能构成可用的双服务方案。
- 结论：当前 RTX 2060 6GB + WSL 7.5 GiB 必须分时运行 TTS 和 ASR。完整双服务建议至少升级到 **12GB 显存 + 16GB 主机内存**；8GB 显存仍然可能很紧。

1. **更换更大显存的 GPU**：这是解决并发、KV 容量和显存余量问题的首要手段。上线前应在新卡上重新调优 `mem-fraction-static` 和请求并发。
2. **一进程一路，多副本扩容**：在确认多副本前，优先保持每个 GPU 进程只服务一路或少量受控会话。
3. **固定依赖版本**：记录并锁定 SGLang-Omni、SGLang、PyTorch、FlashInfer、Triton 和驱动的组合，避免参数语义或 capture 行为变化。
4. **增加指标采集**：至少记录请求总数、失败率、排队时长、TTFA、总生成耗时、输出音频时长、RTF、chunk 间隔 p95、`budget_exhausted` 次数和 GPU 显存余量。
5. **完善生命周期管理**：用 `systemd` 或容器编排处理启动健康检查、异常退出重启、日志轮转和优雅停机。
6. **验证打断语义**：针对客户端断连、barge-in、并发句子预取和取消后的槽位释放编写自动化测试。
7. **重新测试 codec 优化路径**：在更大显存或升级驱动/SGLang 后，再验证 stateful codec、incremental compile 和 follow-up graph，不要直接将实验参数带入 6GB 环境。

## 13. 开发验收清单

修改部署配置或客户端代码后，至少确认以下项目：

- [ ] `bash -n scripts/serve_qwen3_tts.sh` 通过。
- [ ] `/health` 返回 `status=healthy`、`running=true`，三个 stage 均存在。
- [ ] 空闲 `memory.free` 足以支撑正常请求，且没有其他进程共享 GPU。
- [ ] 使用 cgroup `MemoryHigh` / `MemoryMax` 限制主机内存，确认 `MemoryPeak` 没有触发 swap 抖动。
- [ ] 未在当前 6GB 显存、7.5 GiB 内存机器上与 Qwen3-ASR 同时启动。
- [ ] 连续 4 个流式 PCM 请求均能开始返回音频，且正常以 `finish_reason=stop` 结束。
- [ ] TTFA 与当前基线处于同一量级；记录第 1 次和第 2 次结果，区分冷启动和稳态。
- [ ] 流式 RTF 小于 1，chunk 间隔在客户端缓冲承受范围内。
- [ ] 非流式 WAV 仅用于离线验收，不作为实时交互主路径。
- [ ] 长文本切句后在 KV 预算内完成，不发生 `budget_exhausted`。
- [ ] 用户打断后不会播放旧请求尾音，也不会产生无限重试。
- [ ] 连续请求期间的 `nvidia-smi` 峰值显存没有侵入保留区域或触发 OOM。
