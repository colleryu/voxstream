# VoxStream RTX 3090 推理优化与实时语音链路工程记录

本文记录 VoxStream 从 RTX 2060 6 GB 迁移到 RTX 3090 24 GB 后，对
Qwen3-ASR、Qwen3-TTS 和端到端语音链路进行的基线建立、瓶颈分析、
A/B 实验、负向实验与最终配置选择。文中所有性能数据均来自实际测量；
不同 GPU、不同事件口径和未获得的测量结果会明确标注，不混用。

## 1. 结果速览

| 项目 | RTX 3090 实测结果 | 条件 |
| --- | --- | --- |
| 三服务常驻 | `app`、`asr`、`tts` 全部 healthy | 单镜像、三容器 |
| 双模型常驻显存 | `11,603 MiB / 24,576 MiB`，约 `47.2%` | ASR 与 TTS 同时在线 |
| ASR 启动耗时 | `49.26 s` | FlashInfer + CUDA Graph + `512MiB` KV |
| ASR 热首 partial | 约 `181 ms` | 单并发、FP16、40 ms 输入节奏 |
| ASR 尾延迟 | `22.5-23.2 ms` | `speech_stopped -> final` |
| TTS 启动耗时 | `48.20 s` | 最终稳定配置 |
| TTS TTFA | 热前缀 `35-36 ms`；分段复测 `39.6-42.0 ms`；冷新长句 `126-129 ms`；历史长句正式测量 `240.8 ms` | 缓存、文本长度和测量条件不同，不能混成一个口径 |
| TTS RTF | `0.148`，约 `6.76x` 实时速度 | 长句流式输出 `7.76 s` 音频 |
| 端到端语音链路 | 连续 `3/3` 次 `complete=true`；最终切段配置复测 `1/1` 次通过 | 单路 WAV 以 40 ms 节奏回放 |
| 端到端 ASR 尾延迟 | `21.6-27.0 ms` | 三服务同时常驻 |
| 单路停止说话到首音 | 最新实测约 `849.3 ms`（约 `0.85 s`） | 热态、服务端回环 WAV 回放 |
| 外部 LLM 首个工具 delta | `500.2-2262.6 ms`，中位 `705.5 ms` | 固定提示词、原始 OpenAI 流式请求 5 次 |
| 外部 LLM reasoning | `83-144` 个字符，工具参数生成前出现 | 响应头 `276-397 ms` 之后仍需等待 reasoning |
| 应用层增量流式 A/B | `tool_call -> audio_start` 从 `36.0-42.1 ms` 降到 `0.2-0.3 ms` | 5/5 次完成；隐藏了 TTS 首包，但没有消除 LLM 等待 |
| 端到端主瓶颈 | 外部 LLM 推理、排队与首个工具参数 delta | 不是 RTX 3090 上的 ASR 或 TTS 推理瓶颈 |

最终系统已在 RTX 3090 上实现单路实时语音聊天链路：

```text
浏览器/测试客户端 16 kHz PCM16
  -> FastAPI WebSocket /api/voice/stream
  -> Qwen3-ASR（流式识别与 VAD）
  -> OpenAI SDK Agent
  -> speak_reply 工具调用
  -> Qwen3-TTS（流式 24 kHz PCM16）
  -> WebSocket 音频分段
  -> 浏览器/测试客户端播放
```

**范围限定：** 当前架构优化与压测证据覆盖单路会话。尚未完成多用户并发、
长时稳定性、p95/p99 尾延迟、浏览器真实麦克风设备矩阵和语音质量主观评测，
因此不能把本报告表述为“生产级多用户 SLA 已达成”。

### 1.1 实时首音时间结论

在 RTX 3090 三服务同时常驻、完成预热，并通过服务端回环以 `40 ms` 节奏回放
WAV 的单路口径下，最终流式配置实测：

- `speech_stopped -> asr_final`：`25.4 ms`。
- `asr_final -> audio_start`：`823.9 ms`。
- 停止说话到首段音频：约 `849.3 ms`，即约 `0.85 s`。
- 应用层推测式 TTS 开启后，`tool_call -> audio_start`：`0.2-0.3 ms`。
- TTS RTF：`0.148`，约 `6.76x` 实时；本轮 `5.52 s` 回复音频在约
  `0.64 s` 内完成服务端流式产出，客户端可以边接收边播放。

**结论：当前 RTX 3090 单路实时语音聊天可做到约 1 秒级首音。** 热态正常
预期约为 `0.8-1.1 s`。当外部 LLM 的首个工具 delta 与隐藏 reasoning 抖动到
极值（原始测量 `500.2-2262.6 ms`）时，首音可能拉长到约 `2.2-2.6 s`，
因此不能表述为“稳定低于 1 秒”或生产 SLA。

**测量边界：** 上述数据为 RTX 3090 服务端回环 WAV 回放口径，不包含公网
往返、SSH 隧道和浏览器音频播放缓冲。

## 2. 硬件、软件与部署环境

### 2.1 硬件

| 项目 | 配置 |
| --- | --- |
| GPU | NVIDIA RTX 3090，`24 GiB`（`24,576 MiB`） |
| NVIDIA 驱动 | `595.58.03` |
| CPU | 12 核 |
| 主机内存 | `31 GiB RAM + 4 GiB swap` |
| 模型存储 | 只读挂载到容器 `/models` |
| 网络暴露 | 仅绑定远端 `127.0.0.1`，通过 SSH 隧道访问 |

服务端口：

| 服务 | 端口 | 访问方式 |
| --- | --- | --- |
| VoxStream `app` | `127.0.0.1:8010` | SSH 隧道或本机回环 |
| Qwen3-TTS `tts` | `127.0.0.1:8000` | Compose 内部网络，禁止公网暴露 |
| Qwen3-ASR `asr` | `127.0.0.1:8001` | Compose 内部网络，禁止公网暴露 |

### 2.2 软件栈

| 组件 | 版本或配置 |
| --- | --- |
| 推理框架 | `sglang-omni 0.3.0` |
| PyTorch | `2.14.1+cu130` |
| CUDA | `13` |
| FlashInfer | `0.7.x` |
| Triton | `3.8.0` |
| App 环境 | `/opt/voxstream/.venv` |
| Omni 环境 | `/opt/omni-venv` |
| FastAPI / OpenAI SDK | OpenAI SDK `3.74.1` |
| WebSocket 客户端 | `websockets 17.4` |
| ASR 模型 | `Qwen3-ASR-0.6B` |
| TTS 模型 | `Qwen3-TTS-12Hz-1.7B-CustomVoice` |

容器镜像 `voxstream:0.1.0` 同时运行 `app`、`tts`、`asr`。镜像本体约
`18.1 GB`，压缩传输包约 `4.9 GB`；模型不打包进镜像，而是通过宿主目录
只读挂载。ASR 与 TTS 使用独立的 SGLang 缓存卷，避免缓存互相污染。

## 3. 指标定义与测试方法

### 3.1 指标定义

| 指标 | 定义 | 解释 |
| --- | --- | --- |
| 启动耗时 | 从启动模型服务到模型加载、CUDA Graph 捕获完成并可接受请求 | 反映冷启动与部署恢复时间 |
| 首 partial | 从音频流开始发送到首个非空识别文本事件 | 反映用户开口后的视觉反馈速度 |
| ASR 尾延迟 | 服务端 `speech_stopped` 到 `asr_final` | 反映用户说完后的定稿速度 |
| ASR final -> tool_call | 最终转写事件到 Agent 发出 `speak_reply` 工具调用 | 反映 Agent 推理与工具编排耗时 |
| ASR final -> audio_start | 最终转写事件到开始返回 TTS 音频 | 反映端到端首包响应 |
| TTFA | 从发送 TTS HTTP 请求到收到第一段可播放音频字节 | TTS 首包延迟 |
| RTF | `服务端总生成耗时 / 输出音频时长` | 小于 1 表示生成快于实时播放 |
| Chunk 最大间隔 | 相邻流式音频块接收时间的最大差值 | 反映流式供数是否存在卡顿 |
| `first_tool_delta_ms` | 从发起 OpenAI-compatible 请求到收到首个 `tool_calls` delta | 包含公网往返、排队、reasoning 和模型 prefill |
| `argument_generation_ms` | 首条工具参数片段到末条参数片段 | 只反映 `speak_reply` JSON 参数生成阶段 |
| `tool_call -> audio_start` | 完整工具参数校验并发出 `tool_call` 后到发出 `audio_start` | 流式模式下表示排空已缓存音频的间隔，不是完整端到端 TTFA |

单位约定：

- ASR 输入为单声道 PCM16、16 kHz，测试按 `40 ms` 分块发送。
- TTS 输出为单声道 PCM16、24 kHz。
- 输出音频时长按 `bytes / (24,000 * 2)` 计算。
- RTF 使用同一请求的总生成耗时和实际输出音频时长计算。
- 应用层增量流式只在完整 JSON 通过 Pydantic 校验后发送 `tool_call` 和音频；
  因此“用户可见首音频”仍受 `full_text_ms` 约束。`tool_call -> audio_start`
  变小只能说明 TTS 首包已提前生成，不能解释为消除了 LLM 延迟。

### 3.2 基线建立与稳态测量协议

迁移到 RTX 3090 后，没有保存一份“从 RTX 2060 原样搬过来的保守配置”
的完整端到端原始数据。为避免事后补造数字，本报告不虚构该组端到端基线；
RTX 3090 的基线由受控 A/B 实验中的首轮可复现测量结果构成：

- ASR attention backend A/B：以 `Triton + CUDA Graph + 512 MiB KV` 为对照。
- ASR KV cache A/B：以 `FlashInfer + CUDA Graph + 128 MiB KV` 为对照。
- 所有 ASR 候选固定单并发、FP16、`max_running_requests=1`、
  `max_queued_requests=1`，并启用 pre-LM encoder、encoder CUDA Graph
  和 prefill CUDA Graph；每组只改变被比较的核心开关。
- TTS 在 RTX 2060 上已经完成多轮配置消融；到 RTX 3090 后重点验证最终配置
  与 ASR 同时常驻时的稳定性、TTFA 和 RTF。

正式测试遵循以下顺序：

1. 先启动 ASR，等待健康检查通过，执行至少一次预热。
2. 再启动 TTS，等待健康检查通过，执行至少一次预热。
3. 最后启动 `app`，确认三个健康接口均正常。
4. 使用热态服务测量稳态延迟；冷启动耗时单独记录。
5. 对同一配置重复测量，报告范围或中位数，不使用单次偶然最优值代替稳态值。
6. 端到端测试将含约 `700 ms` 停顿的中文 WAV 以 `40 ms` 实时节奏回放到
   `/api/voice/stream`，检查 `asr_final -> tool_call -> audio_start ->
   audio_end -> done` 全事件链。

**重要口径：** 冷启动、FlashInfer JIT、CUDA Graph 捕获和稳态请求是不同
阶段。服务刚启动时的首次请求可能同时包含编译、图捕获和缓存构建，不能与
预热后的 TTFA 或 ASR 尾延迟直接比较。

## 4. 迁移背景：RTX 2060 6 GB 基线与资源矛盾

### 4.1 ASR 保守配置基线

RTX 2060 6 GB + WSL `7.5 GiB` 内存环境使用 6 GB 保守档：

- Triton attention、FP16。
- `128 MiB` KV cache。
- `max_running_requests=1`、`max_queued_requests=1`。
- 关闭 prefill CUDA Graph 与 `torch.compile`。
- 保留 decode CUDA Graph。

实测数据：

| 指标 | RTX 2060 数据 |
| --- | --- |
| 显存占用 | 约 `1921 MiB` |
| 主机内存峰值 | 约 `3.50 GiB` |
| 真实 40 ms 节奏首 partial | `286.7 ms` |
| `speech_stopped -> final` | `272.9 ms` |
| 首次 Triton 请求 JIT | 约 `1492.7 ms` |
| 更早初始配置显存 | 约 `2513 MiB` |
| 更早初始配置首 partial / 尾包 | `424.1 ms / 293.0 ms` |

这组数据说明：ASR 热态可以运行，但首次请求受 Triton JIT 影响很大，
且 2060 上首 partial 与尾延迟都明显高于后来的 RTX 3090 结果。

### 4.2 TTS 演进基线

RTX 2060 上的关键消融路径如下：

| 配置 | 非流式 WAV 第 1 / 第 2 次 | WAV RTF | 流式 TTFA | 流式 RTF | 结论 |
| --- | --- | --- | --- | --- | --- |
| CUDA Graph 全关，`mem-fraction-static=0.95` | `29.640 s / 25.204 s` | `2.917 / 2.813` | `551 ms` | `> 1` | 生成速度不足实时 |
| 仅开启 Engine CUDA Graph | 约 `10.93 s / 10.93 s` | `1.380 / 1.470` | `448 ms` | `> 1` | 改善但仍慢于播放 |
| Engine Graph + Vocoder 初始图 + `0.96`（历史调优） | - | - | `120-130 ms` | 约 `0.40` | 证明 Graph 优化方向有效 |
| 当前稳定配置复核 | - | - | 冷/热 `445.4 / 440.9 ms` | `0.537 / 0.510` | 约 `1.9x` 实时，作为稳定基线 |

最新稳定复核的模型启动耗时约为 `50.56 s`。历史 `120-130 ms` TTFA 只用于
说明优化方向，不作为当前稳定基线。

### 4.3 为什么必须迁移

RTX 2060 无法让两个模型常驻：

- 估算双模型至少需要 `7.4-7.6 GiB` 显存，超过 6 GB。
- 估算主机内存需求至少约 `8.27 GiB`，超过 WSL 环境 `7.5 GiB`。
- 同时启动模型并捕获 CUDA Graph 还会引发内存峰值，导致进程卡死或长时间
  无法进入健康状态。

因此 RTX 2060 只能分时验证 ASR 或 TTS，不能测试两个服务同时在线的完整
语音闭环。迁移到 RTX 3090 24 GB 的核心目的，是让两个模型常驻并完成
真实端到端链路测量。

## 5. 瓶颈发现过程

### 5.1 瓶颈一：双模型容量不足

2060 的问题首先是容量，不是单个服务参数。通过对比 ASR 显存、TTS 显存、
主机内存和 CUDA Graph 捕获峰值，确认必须升级 GPU 显存和主机内存。
迁移到 RTX 3090 后，最终双模型常驻显存为 `11,603 MiB`，说明 24 GB 卡有
足够余量容纳当前 `512 MiB` ASR KV、`2 GiB` TTS KV、CUDA Graph 和两个
模型权重。

### 5.2 瓶颈二：ASR 启动时间与 attention backend

ASR 在 RTX 3090 上比较了 Triton 与 FlashInfer：

- Triton 启动约 `61.1 s`。
- FlashInfer 启动约 `49.26 s`。
- FlashInfer 减少了启动时间，也降低了热态尾延迟。
- FlashInfer 仍有首次请求 JIT 成本，因此必须预热后再测稳态。

### 5.3 瓶颈三：ASR KV cache 与尾延迟

固定 FlashInfer + CUDA Graph 后，比较 `128 MiB` 与 `512 MiB` KV：

- `512 MiB` 比 `128 MiB` 多占约 `186 MiB` 显存。
- 尾延迟由 `27.1-28.8 ms` 降到 `22.5-23.2 ms`。
- 首 partial 从中位约 `176 ms` 略增至中位约 `181 ms`。

实验表明，在 24 GB 卡上多付出约 `186 MiB` 显存，换取更低的句子定稿
尾延迟，是更合适的资源与延迟交换。

### 5.4 瓶颈四：`torch.compile` 的启动成本

在 FlashInfer 配置上开启 `torch.compile` 后：

- 启动时间从 `49.26 s` 增至 `80.87 s`，增加 `31.61 s`，约 `64%`。
- 首 partial 为 `177.3-186.0 ms`，没有稳定收益。
- 尾延迟也没有稳定改善。

因此拒绝 `torch.compile`。该实验说明优化不能只看理论吞吐，静态编译成本
会显著拉长容器启动和故障恢复时间。

### 5.5 瓶颈五：TTS 解码与 CUDA Graph 稳定性

RTX 2060 的消融已经证明：

- 不启用 Engine CUDA Graph 时，RTF 超过 1，流式播放会持续欠载。
- 仅启用 Engine CUDA Graph 仍不能满足实时播放。
- 启用 Engine Graph、Vocoder 初始图和合理的 KV/显存预算后，RTX 2060
  才进入单路实时区间。

迁移到 RTX 3090 后，最终配置继续启用 Engine CUDA Graph、Initial CUDA
Graph 和 Follow-up CUDA Graph，同时关闭 prefill CUDA Graph 与增量 codec
编译，保证在 ASR 同时常驻时稳定达到 RTF 远小于 1。

### 5.6 瓶颈六：VAD 与测试音频停顿

测试 WAV 在“你好”后有约 `700 ms` 自然停顿：

- 默认 `500 ms` 静音阈值会提前切句，只识别出“你好。”。
- 将 app 的 `QWEN3_ASR_SILENCE_DURATION_MS` 调到 `700 ms` 后，
  可完整提交整句。

代价是每个回合结束多等待约 `200 ms`。这说明实时语音中“更低的切句延迟”
不一定等于“更好的对话体验”，需要根据停顿习惯和误切代价联合调优。

### 5.7 瓶颈七：主要瓶颈在外部 LLM 首个工具 delta

在早期端到端复测中：

- `speech_stopped -> asr_final` 只有 `24.2 ms`。
- `asr_final -> tool_call_start` 为 `854.5 ms`。
- `asr_final -> tool_call` 为 `1006.9 ms`。
- `asr_final -> audio_start` 为 `1054.3 ms`。

为确认延迟究竟来自本地 Agent 编排、RTX 3090 上的模型推理，还是外部
OpenAI-compatible LLM，随后使用 `benchmark_llm_stream.py` 直接测量原始
LLM 流式响应，不经过 ASR、TTS 和 WebSocket。固定提示词运行 5 次：

| 样本 | `first_tool_delta_ms` | `reasoning_chars` | 参数生成耗时 | 流完成 |
| --- | ---: | ---: | ---: | ---: |
| 1 | `705.5` | `84` | `231.9` | `969.2` |
| 2 | `500.2` | `83` | `326.9` | `856.1` |
| 3 | `585.4` | `141` | `374.0` | `1004.7` |
| 4 | `2262.6` | `144` | `278.0` | `2575.0` |
| 5 | `1139.3` | `93` | `242.6` | `1415.1` |

补充数据：

- HTTP 响应头仅需约 `276-397 ms`，但首个 `tool_calls` delta 中位为
  `705.5 ms`，范围为 `500.2-2262.6 ms`，均值为 `1038.6 ms`。
- 在工具参数出现前，服务端返回了 `83-144` 个字符的隐藏
  `reasoning_content`，中位 `93` 个字符。
- 工具 JSON 参数生成阶段为 `231.9-374.0 ms`，中位 `278.0 ms`。
- 流式响应总完成时间为 `856.1-2575.0 ms`，中位 `1004.7 ms`。

结论：**当前端到端主瓶颈确实是外部 LLM 阶段，而不是 RTX 3090 上的 ASR
或 TTS 推理。** 瓶颈由公网 API 往返、服务端排队、模型推理和
`reasoning_content` 生成共同构成。ASR 尾延迟约 `22.5-23.2 ms`，TTS 热前缀
首包约 `35-42 ms`；原始 LLM 的首个工具 delta 比 ASR 尾延迟高一到两个数量级。

### 5.8 LLM 负向 A/B：关闭 reasoning 与强制工具调用

针对 reasoning 阻塞工具调用的问题，测试了以下请求侧参数：

| 实验 | 结果 | 决策 |
| --- | --- | --- |
| `reasoning_effort=none` / `minimal` | 服务端未报错，但仍按原路径生成 reasoning 或未稳定降低首工具 delta | 不采用 |
| `thinking={"type":"disabled"}` | 被 OpenAI-compatible 服务端静默忽略，无稳定收益 | 不采用 |
| `chat_template_kwargs={"enable_thinking":false}` | 被静默忽略，无稳定收益 | 不采用 |
| `tool_choice={"type":"function","function":{"name":"speak_reply"}}` | 仍出现 reasoning，延迟波动扩大 | 不采用 |

强制 `tool_choice` 的 5 次 `first_tool_delta_ms` 为：

```text
2586.1 / 1038.2 / 663.3 / 542.0 / 554.0 ms
```

该组中位数为 `663.3 ms`，均值为 `1076.7 ms`，最大值从自动模式的
`2262.6 ms` 增至 `2586.1 ms`。中位数虽然略低，但样本量小、分布更不稳定，
且没有消除 reasoning，因此不能算稳定优化，最终保留 `tool_choice=auto`。

### 5.9 应用层增量流式 A/B

应用层方案不是等待完整 `speak_reply` 参数后再请求 TTS，而是在 LLM 流式生成
JSON 参数时：

1. 用 `StreamingToolArguments` 增量解析 `voice`、`language` 和 `text`。
2. 一旦收到第一段可合成文本，立即启动推测式 TTS 生成并缓存输出。
3. 等完整 JSON 通过 Pydantic 校验后，才按协议发送
   `tool_call -> audio_start -> audio`，避免把非法或半截参数直接播放给用户。
4. 如果最终参数与推测式默认值不一致，则丢弃推测结果并重新合成。

使用真实 `/api/chat/stream` 和相同的随机编号提示词模板，先预热 1 次，再在
`VOXSTREAM_STREAMING_TTS=true` 与 `false` 两种配置下各运行 5 次：

| 指标 | 流式开启 | 流式关闭 |
| --- | --- | --- |
| `tool_call_start_ms` | `530.4-1403.2 ms`，中位 `674.9 ms` | `505.9-2372.0 ms`，中位 `787.1 ms` |
| `tool_arguments_generation_ms` | `215.2-362.4 ms`，中位 `266.0 ms` | `280.0-366.3 ms`，中位 `296.7 ms` |
| `tool_call -> audio_start` | `0.2-0.3 ms`，中位 `0.2 ms` | `36.0-42.1 ms`，中位 `37.9 ms` |
| `audio_start_segment_count` | 5/5 次均为 `2` | 5/5 次均为 `1` |
| 完成状态 | `5/5` 次 `complete=true` | `5/5` 次 `complete=true` |

此前同一协议的独立 A/B 也测到 `tool_call -> audio_start` 从
`39.4-40.0 ms` 降到 `0.2-0.3 ms`，方向一致。

结果解释：

- 应用层增量流式稳定隐藏了 TTS 首包等待，使完整参数校验后的首音频间隔中位
  从 `37.9 ms` 降到 `0.2 ms`，减少约 `37.7 ms`。
- `tool_call_start_ms` 的区间高度重叠，且两组使用不同随机编号，无法声称
  应用层流式降低了 LLM 首个工具 delta。该阶段仍由外部 LLM 决定。
- 当前协议要在完整 JSON 校验后才发送可见音频，所以 `audio_start` 仍发生在
  LLM 流结束之后。该优化只把 TTS 生成与 LLM 参数生成并行化，没有消除
  reasoning、模型排队或公网往返。

### 5.10 切段策略 A/B 与 ASR 回读

最初的策略在第一段之后仍会在约 `12` 字处按软标点频繁切分，使两句话的回复
扩展成约 4 个 TTS 段。实测出现段间停顿增大、总音频时长膨胀，以及 ASR 回读
插入“呵呵”等异常词。

最终策略改为：

- 第一段：允许在达到 `12` 字后按硬标点或软标点提前释放，用于隐藏 TTS 首包。
- 后续段落：只在硬标点且达到 `max(min_chars, max_chars // 2) = 60` 字时切分。
- 达到最大 `120` 字时，优先在最后一个硬标点或软标点切分，避免词中硬截断。

使用 `benchmark_streaming_pipeline.py` 跑 1 次预热和 5 次正式样本。每次使用
同一份 LLM 回复分别比较“边生成边分段 TTS”和“完整参数后一次 TTS”：

| 样本 | 首工具 delta | 首段释放 | 完整文本 | 首段 TTFA | 段数 | 流式音频 | 完整参数后音频 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 预热 | `778.9` | `828.0` | `1122.2` | `65.5` | `2` | `19.20 s` | `16.00 s` |
| 1 | `457.1` | `491.3` | `756.8` | `42.0` | `2` | `14.88 s` | `13.92 s` |
| 2 | `396.3` | `433.9` | `804.3` | `41.6` | `2` | `15.92 s` | `13.84 s` |
| 3 | `1140.7` | `1240.9` | `1395.6` | `42.0` | `2` | `18.64 s` | `14.32 s` |
| 4 | `704.6` | `785.0` | `1022.0` | `40.3` | `2` | `18.24 s` | `18.96 s` |
| 5 | `393.6` | `430.1` | `663.6` | `39.6` | `2` | `11.76 s` | `13.28 s` |

5 条正式样本全部稳定为 2 段，首段 TTFA 为 `39.6-42.0 ms`，中位 `41.6 ms`。
流式分段后的音频总时长中位为 `15.92 s`，完整参数后合成为 `13.92 s`；
逐条差值为 `+0.96 / +2.08 / +4.32 / -0.72 / -1.52 s`。这说明分段仍会带来
语调、停顿和时长波动，不能仅凭音频更短或更长判断音质。

将 6 组共 12 份 PCM（1 组预热 + 5 组正式样本的流式与完整参数后合成版本）
重新送入 Qwen3-ASR 回读：

- 6 组均未出现整句丢失或整句重复。
- 排除随机编号后，5 条正式样本的正文全部一致；样本 2、5 另有逗号和句号
  差异。
- 样本 2、3 和预热样本的随机字母数字编号在 TTS/ASR 往返中出现不同误读，
  因此随机 nonce 不适合作为严格 WER 语料。
- 预热样本中流式版本的“实时语音助手”比完整参数后版本的“实施语音助手”
  更准确。

第 5 条还暴露了一个残余问题：`测试编号 91D904：` 被第一段策略单独切出，
仅这段编号就生成 `2.16 s` 音频，第二段生成 `9.60 s`。这说明软标点早切
虽然能降低首包，但可能把短编号或固定前缀切成不自然的独立 TTS 请求。后续应
为“测试编号”类短前缀增加合并规则，并用真实对话语料做 WER/听感评估。

## 6. Qwen3-ASR A/B 实验

### 6.1 固定条件

所有候选固定：

- 模型：`Qwen3-ASR-0.6B`
- 精度：FP16
- 并发：`max_running_requests=1`、`max_queued_requests=1`
- pre-LM encoder：开启
- encoder CUDA Graph：开启
- prefill CUDA Graph：开启
- 输入：真实 40 ms 节奏 PCM16 音频
- 指标：服务启动耗时、热首 partial、`speech_stopped -> final`

### 6.2 A/B 结果

| 配置 | 启动耗时 | 热首 partial | `speech_stopped -> final` | 结论 |
| --- | --- | --- | --- | --- |
| FlashInfer + CUDA Graph + `128 MiB` KV | 约 `48.4 s` | `175.4-176.7 ms` | `27.1-28.8 ms` | 显存更省，尾延迟略高 |
| FlashInfer + CUDA Graph + `512 MiB` KV | `49.26 s` | 中位约 `181 ms` | `22.5-23.2 ms` | 采用；多占约 `186 MiB` |
| Triton + CUDA Graph + `512 MiB` KV | `61.1 s` | `181.1-181.6 ms` | `28.4-36.4 ms` | 启动慢、尾延迟更差 |
| FlashInfer + `torch.compile` | `80.87 s` | `177.3-186.0 ms` | 无稳定收益 | 关闭 |

### 6.3 量化差异与决策

- Triton `61.1 s` -> FlashInfer `49.26 s`：
  启动缩短 `11.84 s`，约 `19.4%`。
- FlashInfer `512 MiB` 相比 `128 MiB`：
  多占约 `186 MiB` 显存，尾延迟降低 `4.6-5.6 ms`。
- FlashInfer `512 MiB` 相比 Triton `512 MiB`：
  尾延迟下界降低 `5.9 ms`，上界降低 `13.2 ms`，两个区间不重叠。
- 开启 `torch.compile` 相比 FlashInfer `512 MiB`：
  启动增加 `31.61 s`，约 `64%`，无稳定延迟收益，因此拒绝。

### 6.4 最终 ASR 配置

| 参数 | 最终值 | 选择理由 |
| --- | --- | --- |
| `QWEN3_ASR_ATTENTION_BACKEND` | `flashinfer` | 启动更快、尾延迟更低 |
| `QWEN3_ASR_DTYPE` | `float16` | 兼顾显存与性能 |
| `QWEN3_ASR_KV_CACHE_BYTES` | `512MiB` | 用约 `186 MiB` 显存换低尾延迟 |
| `QWEN3_ASR_MAX_RUNNING_REQUESTS` | `1` | 当前只验证单路，避免资源过订阅 |
| `QWEN3_ASR_MAX_QUEUED_REQUESTS` | `1` | 限制排队，快速暴露过载 |
| `QWEN3_ASR_ENABLE_PRE_LM_ENCODER` | `true` | 降低流式编码开销 |
| `QWEN3_ASR_ENABLE_ENCODER_CUDA_GRAPH` | `true` | 固化 encoder 执行路径 |
| `QWEN3_ASR_DISABLE_PREFILL_CUDA_GRAPH` | `false` | 启用 prefill CUDA Graph |
| `QWEN3_ASR_ENABLE_TORCH_COMPILE` | `false` | 启动代价过高且无稳定收益 |

## 7. Qwen3-TTS 优化、负向实验与最终结果

### 7.1 最终配置

| 参数 | 最终值 | 目的 |
| --- | --- | --- |
| `QWEN3_TTS_KV_CACHE_BYTES` | `2GiB` | 满足流式解码与上下文需求 |
| `QWEN3_TTS_DISABLE_CUDA_GRAPH` | `false` | 启用 Engine CUDA Graph |
| `QWEN3_TTS_INITIAL_CUDA_GRAPH` | `true` | 降低初始解码路径开销 |
| `QWEN3_TTS_FOLLOWUP_CUDA_GRAPH` | `true` | 降低后续 chunk 生成开销 |
| `QWEN3_TTS_DISABLE_PREFILL_CUDA_GRAPH` | `true` | 避免 prefill graph 的额外资源占用 |
| `QWEN3_TTS_MAX_PREFILL_TOKENS` | `512` | 控制 prefill 计算与显存波动 |
| `QWEN3_TTS_DETERMINISTIC_INFERENCE` | `true` | 保证推理结果稳定可复现 |
| `QWEN3_TTS_ENABLE_STATEFUL_CODEC_DECODER` | `false` | 避免异常 codec 状态与输出长度问题 |
| `QWEN3_TTS_INCREMENTAL_CODEC_CUDA_GRAPH` | `false` | 避免增量 codec graph 不稳定 |
| `QWEN3_TTS_INCREMENTAL_CODEC_COMPILE` | `false` | 避免编译与启动成本 |
| `QWEN3_TTS_MAX_RUNNING_REQUESTS` | `1` | 与当前单路验证范围一致 |
| `QWEN3_TTS_MAX_QUEUED_REQUESTS` | `4` | 允许短时排队并保留背压 |
| `QWEN3_TTS_MEM_FRACTION_STATIC` | `0.96` | 保持与已验证镜像默认策略一致 |

### 7.2 RTX 3090 实测结果

| 场景 | TTFA | RTF | 其他数据 |
| --- | --- | --- | --- |
| 最终配置启动 | - | - | `48.20 s` |
| 与 ASR 并发常驻，后两轮请求 | `248.5-252.4 ms` | `0.20` | 证明双模型常驻下仍快于实时 |
| 最终预热请求 | `242.6 ms` | `0.209` | 约 `4.8x` 实时 |
| 最终长句正式测量 | `240.8 ms` | `0.148` | 输出 `7.76 s` 音频，总生成 `1.15 s`，约 `6.76x` 实时，chunk 最大间隔 `75.6 ms` |

RTF `0.148` 表示生成 `1 秒` 音频平均只需要约 `0.148 秒` 推理时间，
因此流式客户端可以在播放上一段音频时继续接收后续 chunk，不会因为生成
速度不足而持续欠载。

### 7.3 负向实验与禁止配置

#### Stateful + incremental codec + 非确定性推理

配置：

- `QWEN3_TTS_ENABLE_STATEFUL_CODEC_DECODER=true`
- `QWEN3_TTS_INCREMENTAL_CODEC_CUDA_GRAPH=true`
- `QWEN3_TTS_DETERMINISTIC_INFERENCE=false`

现象：

- 生成音频时长异常。
- 将输出音频交由 ASR 回读时出现“呵呵。”等错误内容。

结论：该组合禁止用于生产，最终配置保留确定性推理，并关闭 stateful codec
decoder 与 incremental codec CUDA Graph。

#### 同时启动并捕获 CUDA Graph

现象：

- ASR 与 TTS 同时启动并捕获 CUDA Graph 时会竞争 GPU 与资源。
- TTS 在并发启动后的首次生成出现约 `3 s` 的异常前缀。

结论：模型服务必须串行启动并预热。启动顺序固定为：

```text
ASR 启动 -> 等待 health -> ASR 预热
  -> TTS 启动 -> 等待 health -> TTS 预热
  -> app 启动
```

#### 首次请求 JIT 与缓存冷启动

FlashInfer 首次请求包含 JIT 和 graph/cache 初始化成本。直接把冷请求纳入
稳态 TTFA 或 ASR 尾延迟统计会得到不可比的偏大结果。因此正式测量前必须
至少完成一次预热，并分别记录首次请求与稳态结果。

## 8. 端到端语音链路验证

### 8.1 VAD 阈值 A/B

测试音频在“你好”后有约 `700 ms` 停顿：

| `QWEN3_ASR_SILENCE_DURATION_MS` | 识别结果 | 结论 |
| --- | --- | --- |
| `500 ms` | 提前切句，仅识别“你好。” | 默认值不适合该停顿模式 |
| `700 ms` | 完整提交整句 | 采用，回合结束多等待约 `200 ms` |

`700 ms` 下的实测完整识别文本保留了 ASR 原始返回：

```text
你好，这是使用 S Taun Omni 离线推理生成的语音。希望一切顺利。
```

### 8.2 连续三次端到端回放

在 ASR、TTS、app 三服务全部健康且完成预热的条件下，连续三次将测试 WAV
以 40 ms 节奏回放至 `/api/voice/stream`：

| 指标 | 三次结果范围 |
| --- | --- |
| 首个 partial | `174.8-201.3 ms` |
| `speech_stopped -> ASR final` | `21.6-27.0 ms` |
| `ASR final -> 首段音频` | `968.9-1501.4 ms` |
| 回合完成状态 | `3/3` 次 `complete=true` |
| `speak_reply` 调用 | `3/3` 次 |
| 回复音频 | `3/3` 次非空 |

三次输出音频时长分别为 `8.08 s`、`10.4 s`、`7.84 s`。将三份回复音频重新
交给 ASR 回读后，均得到连贯文本，没有出现异常短音频或“呵呵。”。

### 8.3 最终持久化配置复测

输入音频时长：`7.6 s`。

| 时间间隔 | 实测值 |
| --- | --- |
| 首个 partial | `181.8 ms` |
| `speech_stopped -> ASR final` | `24.2 ms` |
| `ASR final -> tool_call_start` | `854.5 ms` |
| `ASR final -> tool_call` | `1006.9 ms` |
| `ASR final -> audio_start` | `1054.3 ms` |
| `audio_start -> audio_end` | `1084.4 ms` |

本轮输出：

| 项目 | 结果 |
| --- | --- |
| Agent 回复 | `你好！语音已经成功生成，听起来很清晰，一切都很顺利。有什么需要我帮忙的吗？` |
| 输出音频 | `9.12 s`、`437,760 bytes`、`228 chunks` |
| 完成状态 | `complete=true` |
| 音频 ASR 回读 | `您好，嗯，语音已经成功生成，嗯，听起来很清晰，一切都很顺利，有什么需要我帮忙的吗？` |

补充说明：

- `audio_start -> audio_end` 是开始返回首段音频之后到音频流结束的间隔，
  不包含完整 TTFA，不能直接当作 RTF 分子使用。
- TTS 的 RTF 和 TTFA 以独立 `benchmark_tts_stream.py` 请求为准。
- ASR 尾延迟已经降到约 `24 ms`，而 `ASR final -> tool_call` 达到约
  `1007 ms`，端到端优化重点已经转移到外部 LLM 的工具调用路径。

### 8.4 最终增量流式配置复测

在恢复 `VOXSTREAM_STREAMING_TTS=true` 和最终切段参数后，重新将
`7.6 s` 测试 WAV 以 `40 ms` 节奏回放到 `/api/voice/stream`：

| 时间间隔 | 实测值 |
| --- | --- |
| 首个 partial | `199.6 ms` |
| `speech_stopped -> ASR final` | `25.4 ms` |
| `speech_stopped -> audio_start` | 约 `849.3 ms` |
| `ASR final -> tool_call_start` | `664.4 ms` |
| `ASR final -> tool_call` | `823.9 ms` |
| `ASR final -> audio_start` | `823.9 ms` |
| `audio_start -> audio_end` | `643.7 ms` |
| `ASR final -> done` | `1467.7 ms` |

本轮输出：

| 项目 | 结果 |
| --- | --- |
| ASR 文本 | `你好，这是使用 S Taun Omni 离线推理生成的语音。希望一切顺利。` |
| Agent 回复 | `你好！语音很清晰，播放一切正常，希望你也一切顺利。` |
| 完成状态 | `complete=true` |
| 事件链 | `asr_final -> tool_call_start -> tool_call -> audio_start -> audio_end -> done` 全部出现 |
| 输出音频 | `5.52 s`、`264,960 bytes`、`138 chunks` |
| 音频 ASR 回读 | `你好，语音很清晰，播放一切正常。希望你也一切顺利。` |

回读结果与 Agent 回复在正文上一致，仅“你好”后的标点和句间断句存在轻微
差异，没有少字、重复或异常插入词。该结果证明最终切段策略与 WebSocket
实时播放链路在 RTX 3090 三服务同时常驻时可用。

## 9. 最终资源配置与稳定性规则

### 9.1 双模型常驻资源

| 资源 | 实测占用 |
| --- | --- |
| GPU 显存 | `11,603 MiB / 24,576 MiB`，约 `47.2%` |
| 剩余显存 | 约 `12,973 MiB` |
| `app` 容器内存 | 约 `66.7 MiB` |
| `asr` 容器内存 | 约 `2.64 GiB` |
| `tts` 容器内存 | 约 `3.41 GiB` |
| 主机 | 12 CPU、31 GiB RAM、4 GiB swap |

当前显存余量可以覆盖运行波动和少量重试，但不等于可以安全放开多并发。
`max_running_requests=1` 仍然是最稳妥的单路配置。

### 9.2 必须遵守的运行规则

1. 先启动 ASR 并预热，再启动 TTS 并预热，最后启动 app。
2. 正式性能测量前必须完成一次热请求，排除 FlashInfer JIT 和 graph/cache
   初始化影响。
3. 保持 TTS 确定性推理开启，关闭 stateful codec 与 incremental codec
   CUDA Graph。
4. 仅在 `127.0.0.1` 暴露服务，通过 SSH 隧道访问页面。
5. 保留 `asr_sglang_cache`、`tts_sglang_cache` 持久卷。
6. 修改模型服务配置后，重新记录冷启动、热态和端到端数据，不沿用旧基线。

## 10. 复现命令

### 10.1 启动与健康检查

在 GPU 服务器项目目录执行，Compose 会自动使用本机单独传输的 `.env`；
不要将 `.env` 提交到版本库或在日志中打印其内容。

```bash
cd /opt/voxstream

docker compose -f compose.yaml -f compose.remote.yaml up -d \
  --force-recreate --no-deps asr
curl -fsS http://127.0.0.1:8001/health

docker compose -f compose.yaml -f compose.remote.yaml up -d \
  --force-recreate --no-deps tts
curl -fsS http://127.0.0.1:8000/health

docker compose -f compose.yaml -f compose.remote.yaml up -d \
  --force-recreate --no-deps app
curl -fsS http://127.0.0.1:8010/api/health
```

### 10.2 ASR 预热与稳态测试

先执行一次预热请求，再运行正式测量：

```bash
.venv/bin/python scripts/benchmark_asr_realtime.py \
  --url http://127.0.0.1:8001 \
  --audio /path/to/voice-test.wav \
  --chunk-ms 40 \
  --decode-interval-ms 200 \
  --silence-duration-ms 500 \
  --tail-ms 1000 \
  --name asr-warmup

.venv/bin/python scripts/benchmark_asr_realtime.py \
  --url http://127.0.0.1:8001 \
  --audio /path/to/voice-test.wav \
  --chunk-ms 40 \
  --decode-interval-ms 200 \
  --silence-duration-ms 500 \
  --tail-ms 1000 \
  --name asr-steady
```

测试 VAD 切句时，可对 `--silence-duration-ms 500` 与
`--silence-duration-ms 700` 做受控对比。

### 10.3 TTS 预热与长句流式测试

```bash
.venv/bin/python scripts/benchmark_tts_stream.py \
  --url http://127.0.0.1:8000 \
  --name tts-warmup \
  --text "你好，这是实时语音测试。"

.venv/bin/python scripts/benchmark_tts_stream.py \
  --url http://127.0.0.1:8000 \
  --name tts-long-sentence \
  --text "请用一段较长的中文回复验证流式首包延迟、实时因子和音频块连续性。" \
  --save-pcm /tmp/voxstream-tts-long.pcm
```

### 10.4 LLM 与应用层增量流式 A/B

先测量外部 LLM 的原始流式时序，再测量应用层推测式 TTS：

```bash
docker compose -f compose.yaml -f compose.remote.yaml exec -T app \
  /opt/voxstream/.venv/bin/python /app/scripts/benchmark_llm_stream.py \
  --warmup 1 --repeat 5 --name llm-baseline

docker compose -f compose.yaml -f compose.remote.yaml exec -T app \
  /opt/voxstream/.venv/bin/python /app/scripts/benchmark_streaming_pipeline.py \
  --prompt-template '请用两句话介绍实时语音助手的用途，并在回复开头自然带上测试编号 {nonce}。' \
  --warmup 1 --repeat 5 \
  --min-segment-chars 12 --min-soft-chars 12 --max-segment-chars 120 \
  --save-pcm-dir /tmp/voxstream-stream-new --name stream-new
```

通过 `/api/chat/stream` 做流式开关 A/B 时，分别运行：

```bash
VOXSTREAM_STREAMING_TTS=true \
docker compose -f compose.yaml -f compose.remote.yaml up -d --no-deps app

docker compose -f compose.yaml -f compose.remote.yaml exec -T app \
  /opt/voxstream/.venv/bin/python /app/scripts/benchmark_agent_stream.py \
  --url http://127.0.0.1:8010 \
  --prompt-template '请用两句话介绍实时语音助手的用途，并在回复开头自然带上测试编号 {nonce}。' \
  --warmup 1 --repeat 5 --name agent-stream-on

VOXSTREAM_STREAMING_TTS=false \
docker compose -f compose.yaml -f compose.remote.yaml up -d --no-deps app

docker compose -f compose.yaml -f compose.remote.yaml exec -T app \
  /opt/voxstream/.venv/bin/python /app/scripts/benchmark_agent_stream.py \
  --url http://127.0.0.1:8010 \
  --prompt-template '请用两句话介绍实时语音助手的用途，并在回复开头自然带上测试编号 {nonce}。' \
  --warmup 1 --repeat 5 --name agent-stream-off
```

实验结束后必须恢复 `VOXSTREAM_STREAMING_TTS=true` 并重新创建 `app`，再确认
`/api/health` 返回 `ok:true`。PCM 保存在 `app` 容器内时，可用 ASR 回读：

```bash
docker compose -f compose.yaml -f compose.remote.yaml exec -T app \
  /opt/voxstream/.venv/bin/python /app/scripts/transcribe_pcm_files.py \
  --url http://asr:8001 /tmp/voxstream-stream-new/*.pcm
```

### 10.5 端到端语音链路

```bash
.venv/bin/python scripts/test_voice_e2e.py \
  --url http://127.0.0.1:8010 \
  --audio /path/to/voice-test.wav \
  --chunk-ms 40 \
  --tail-ms 1200 \
  --name voice-e2e-run1
```

脚本退出码为 `0` 且结果中 `complete=true`，表示完整收到
`asr_final`、`speak_reply` 工具调用、`audio_start`、非空 PCM 音频、
`audio_end` 和 `done`，且无 error 事件。

### 10.6 查看显存与容器资源

```bash
nvidia-smi --query-gpu=memory.used,memory.total \
  --format=csv,noheader

docker stats --no-stream \
  voxstream-app-1 voxstream-asr-1 voxstream-tts-1
```

## 11. 简历可用表述

### 11.1 一句话版本

> 基于 FastAPI、OpenAI Agent 与 sglang-omni 实现单路实时语音聊天系统，在
> RTX 3090 上完成 Qwen3-ASR / Qwen3-TTS 联合部署与 A/B 调优，双模型常驻
> 显存约 11.6 GiB，ASR 热态尾延迟 22.5-23.2 ms，TTS RTF 0.148（约 6.76x
> 实时），端到端停止说话到首音约 0.85 s、单路热态为约 1 秒级；通过事件
> 时间戳和原始 OpenAI 流式基准定位外部 LLM 首个工具 delta 的
> 500.2-2262.6 ms 等待为主瓶颈，并把应用层推测式 TTS 的首音频间隔从
> 36.0-42.1 ms 降到 0.2-0.3 ms，完成单路端到端语音闭环。

### 11.2 分点版本

- 构建浏览器/测试客户端到 Qwen3-ASR、OpenAI SDK Agent、`speak_reply` 工具
  和 Qwen3-TTS 的流式语音链路，将两个模型与 Web 服务封装为单镜像三容器
  部署；服务仅绑定回环地址并通过 SSH 隧道访问。
- 在 RTX 3090 上建立“冷启动 + 预热 + 稳态”测试协议，对 ASR 的
  Triton/FlashInfer、`128MiB/512MiB` KV 和 `torch.compile` 进行受控 A/B：
  FlashInfer 相比 Triton 将启动耗时从 `61.1 s` 降到 `49.26 s`（约 `-19.4%`），
  `512MiB` KV 将尾延迟降到 `22.5-23.2 ms`；`torch.compile` 因增加
  `31.61 s` 启动时间且无稳定收益被关闭。
- 通过 Engine/Initial/Follow-up CUDA Graph、确定性推理和 `2GiB` KV 配置，
  在 RTX 3090 上实现 TTS RTF `0.148`（约 `6.76x` 实时），热前缀首包
  `35-42 ms`，与 ASR 同时常驻时显存占用 `11,603 / 24,576 MiB`；在报告中
  严格区分热前缀、冷新文本和历史长句 `240.8 ms` 等不同 TTFA 口径。
- 用原始 OpenAI 流式请求拆解 Agent 延迟：HTTP 响应头只需 `276-397 ms`，
  但隐藏 reasoning `83-144` 个字符使首个工具 delta 达到
  `500.2-2262.6 ms`（中位 `705.5 ms`），参数生成再消耗
  `231.9-374.0 ms`；验证 `reasoning_effort`、关闭 thinking 和强制
  `tool_choice` 均未带来稳定收益，并记录为负向实验。
- 实现流式 JSON 参数解析与推测式 TTS，在完整参数通过 Pydantic 校验前并行
  合成、校验后再发送音频；A/B 5 次显示 `tool_call -> audio_start` 中位从
  `37.9 ms` 降到 `0.2 ms`。同时把后续软标点切段合并到 60-120 字预算，使
  两句话回复从约 4 段降到稳定 2 段，并通过 12 份音频 ASR 回读检查内容完整性。
- 使用 `40 ms` 实时节奏 WAV 验证 WebSocket 端到端链路，历史基线连续
  `3/3` 次、最终流式切段配置复测 `1/1` 次 `complete=true`；首 partial
  `174.8-201.3 ms`，ASR 尾延迟 `21.6-27.0 ms`，最新停止说话到首音约
  `0.85 s`、单路热态约 1 秒级，最终端到端输出回读与回复正文一致。

### 11.3 面试讲述结构

1. **背景：** 6 GB 显存和 7.5 GiB 内存无法让 ASR、TTS 同时常驻，只能分时
   验证，因此必须迁移到 24 GB GPU。
2. **目标：** 打通语音采集、流式 ASR、Agent 工具调用、流式 TTS 和音频
   返回，并量化每个阶段的延迟。
3. **方法：** 先建立冷启动与热态口径，再控制单变量做 A/B；不把首次 JIT、
   并发启动抖动和稳态结果混在一起。
4. **关键决策：** 选择 FlashInfer、`512MiB` ASR KV、关闭 `torch.compile`；
   TTS 保留 CUDA Graph、关闭 stateful/incremental codec 风险组合；模型串行
   启动并预热；VAD 从 500 ms 调到 700 ms 解决提前切句。
5. **瓶颈迁移：** 本地 ASR 和 TTS 达标后，通过事件时间戳及原始 LLM 流式
   基准确认主瓶颈转移到外部 LLM；reasoning、模型排队和首个工具 delta 的
   波动占主导，关闭 reasoning 或强制工具调用的尝试没有稳定收益。
6. **应用流式 A/B：** 在 LLM 生成工具 JSON 时提前启动 TTS，隐藏首包并
   把校验后的 `tool_call -> audio_start` 从约 `38 ms` 降到 `0.2 ms`；同时
   明确它不能减少首工具 delta，因为音频仍要等完整 JSON 校验。
7. **质量与复盘：** 调整切段策略把段数从约 4 降到 2，用 ASR 回读验证无
   整句缺失，并识别出短编号被单独切段的残余问题；下一步优先做更短 system
   prompt、更快或本地 LLM、连接预热，再补真实语料 WER、多路压测和
   p95/p99。

### 11.4 不建议写入简历的说法

- 不写“已验证生产级多用户并发”，当前只验证单路。
- 不写“首音稳定低于 1 秒”；最新回环实测约 `0.85 s`，正常单路预期约
  `0.8-1.1 s`，且外部 LLM 抖动时可能达到约 `2.2-2.6 s`。
- 不写“p95/p99 已达标”，当前没有长时间、大样本尾延迟统计。
- 不写“应用层流式消除了 LLM 延迟”或“解决 reasoning 阻塞”，实测只隐藏了
  TTS 首包，`first_tool_delta_ms` 仍由外部 LLM 决定。
- 不把 TTS TTFA 写成单一数字；必须带上热前缀、冷新文本或长句正式测量等
  条件，否则容易把 `35-42 ms` 与 `240.8 ms` 混用。
- 不写“ASR 回读完全无误”；随机字母数字编号仍会出现误读，且冷启动、缓存、
  尾延迟必须明确口径。
- 不把 RTX 2060 的 `440 ms` TTS TTFA 或历史 `120-130 ms` 数据写成 RTX 3090
  最终结果。
- 不把 WAV 回放自动化链路写成“真实浏览器麦克风和扬声器设备矩阵已全面
  验收”；如需这样表述，应补充实际浏览器人工验收记录。
- 不把 TTS 与 ASR 的独立耗时简单相加当作端到端总延迟，端到端必须以
  WebSocket 事件时间戳为准。

## 12. 当前局限与后续优化方向

### 12.1 当前局限

- 只验证单路会话，没有验证 2/4/8 路并发和排队行为。
- 没有长时 soak test、p95/p99 延迟、内存泄漏或反复重启统计。
- 自动化端到端测试通过 WAV 回放到同一 WebSocket 接口完成，未包含真实
  浏览器设备采集和播放延迟。
- 未进行 WER、音频自然度或 MOS 等主观质量评测。
- RTX 3090 初始保守配置的完整端到端基线未留存，当前基线由受控 A/B 的
  实测候选构成。
- 当前单卡同时承载 ASR、TTS，Agent 还可能调用外部 LLM，未验证多卡隔离
  或本地 Agent 部署。
- 外部 LLM 的 reasoning 和排队行为不可控，已测得首个工具 delta 为
  `500.2-2262.6 ms`，无法提供稳定的生产 SLA。
- 当前切段策略仍可能在短编号、固定前缀或特殊标点处产生不自然的独立 TTS
  请求，且分段会改变音频时长和停顿。

### 12.2 后续优化顺序

1. **优先优化外部 LLM 路径。** 当前首个工具 delta 为
   `500.2-2262.6 ms`，是端到端首音频的主要成本。优先做更短 system prompt
   与工具 schema、更快或本地/低延迟 LLM、HTTP 连接复用和预热，以及服务端
   可控的 reasoning 策略；按 `first_tool_delta_ms`、完整流完成时间的 p50/p95
   评估，避免只比较单次最好结果。
2. **改进切段与质量评测。** 为“测试编号”等短前缀增加合并规则，避免把编号
   单独送到 TTS；用真实中文对话、数字、英文和混合语料统计 ASR WER、
   段间静音和音频时长，再决定首段最小长度。
3. **建立多会话压测。** 在固定 RTF/TTFA 目标下测试 2/4/8 路并发，记录
   p50/p95/p99、排队时长、失败率、OOM 和 GPU 利用率。
4. **补真实浏览器验收。** 使用实际麦克风、Opus/PCM 格式转换、播放缓冲
   和打断逻辑，分别记录采集、网络、ASR、Agent、TTS、播放各段延迟。
5. **增加长时间稳定性测试。** 连续运行数小时并周期发起回合，监控显存、
   RSS、CUDA context、缓存增长和健康检查恢复。
6. **评估多 GPU / 多副本。** 若需要多用户并发，优先把 ASR 与 TTS 分配到
   独立 GPU，再按显存余量增加副本，不使用单卡强行堆并发。

## 13. 相关文档与脚本

- [容器部署与 SSH 隧道](container-deployment.md)
- [Qwen3-ASR RTX 2060 工程指南](qwen3-asr-rtx2060-engineering.md)
- [Qwen3-TTS RTX 2060 工程指南](qwen3-tts-rtx2060-engineering.md)
- [`compose.remote.yaml`](../compose.remote.yaml)
- [`benchmark_asr_realtime.py`](../scripts/benchmark_asr_realtime.py)
- [`benchmark_tts_stream.py`](../scripts/benchmark_tts_stream.py)
- [`benchmark_llm_stream.py`](../scripts/benchmark_llm_stream.py)
- [`benchmark_streaming_pipeline.py`](../scripts/benchmark_streaming_pipeline.py)
- [`benchmark_agent_stream.py`](../scripts/benchmark_agent_stream.py)
- [`transcribe_pcm_files.py`](../scripts/transcribe_pcm_files.py)
- [`test_voice_e2e.py`](../scripts/test_voice_e2e.py)
- [`tool_arguments.py`](../src/voxstream/tool_arguments.py)
