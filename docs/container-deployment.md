# 容器部署与远程迁移

项目用一个 `voxstream` 镜像承载三个角色：

- `app`：FastAPI、OpenAI SDK、前端静态资源，以及 Agent 的 `speak_reply` 工具。
- `tts`：使用镜像内的 `sglang-omni` 环境运行 Qwen3-TTS。
- `asr`：使用同一个 `sglang-omni` 环境运行 Qwen3-ASR 实时服务。

镜像内部有两个隔离的 Python 环境：

- `/opt/voxstream/.venv`：只安装 VoxStream 应用依赖，保留 OpenAI SDK 3.x。
- `/opt/omni-venv`：固定安装 `sglang-omni 0.3.0` 及其指定的 PyTorch/CUDA 依赖。

这样可以避免 `sglang-omni 0.3.0` 固定 `openai==2.8.0` 与 VoxStream 所需 OpenAI SDK 3.x 互相覆盖。

## 远程主机要求

完整同时运行 ASR、Agent 和 TTS，建议至少：

| 项目 | 最低建议 |
| --- | --- |
| GPU 显存 | 12 GB 起，建议 16 GB 以上 |
| CUDA 架构 | 支持 CUDA 13 的 NVIDIA GPU，`x86_64` |
| NVIDIA 驱动 | 支持 CUDA 13 的版本（建议 580 或更新） |
| 主机内存 | 16 GB 起 |
| 可用磁盘 | 至少 50 GB；在服务器上重新构建镜像建议 80 GB |
| 软件 | Docker Engine、Docker Compose v2、NVIDIA Container Toolkit |

当前 RTX 2060 6GB + 7.5 GiB 内存环境无法同时运行两个模型，因此本地容器也不能完成完整的并发语音闭环。8GB 显存仍然会很紧张。

模型权重不打进镜像，而是从宿主机目录只读挂载到容器 `/models`。镜像包含完整的 PyTorch/CUDA 13 和 `sglang-omni` 运行环境，本地实测加载后约 18.1 GB，压缩传输包约 4.9 GB。模型单独传输更方便，也便于更换版本。

## 迁移目录布局

远程主机推荐使用：

```text
/opt/voxstream/
  compose.yaml
  compose.remote.yaml
  .env
  models/
    Qwen3-ASR-0.6B/
    Qwen3-TTS-12Hz-1.7B-CustomVoice/
```

仓库中的源码、脚本和文档也应一起同步；如果直接使用导出的镜像，远程主机仍需要 `compose.yaml`、`compose.remote.yaml`、`.env` 和模型目录。

## 远程构建运行

在远程服务器上先确认 Docker 能看到 GPU：

```bash
docker run --rm --gpus all voxstream:0.1.0 \
  /opt/omni-venv/bin/python -c \
  "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name())"
```

第一次执行前镜像还不存在，可先完成构建：

```bash
docker compose build
```

构建完成后执行上面的 GPU 检查。在 24 GB 显存服务器上使用远端调优配置启动全部服务：

```bash
docker compose -f compose.yaml -f compose.remote.yaml up -d
docker compose -f compose.yaml -f compose.remote.yaml ps
```

首次启动和预热需要一些时间。检查三个服务：

```bash
curl -fsS http://127.0.0.1:8010/api/health
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8001/health
```

不追加 `-f compose.remote.yaml` 会退回仓库默认的 6 GB ASR 保守配置，并丢失本文后面记录的远端调优参数。

默认只把端口绑定到远程主机的 `127.0.0.1`，测试页面通过 SSH 隧道访问：

```bash
ssh -L 8010:127.0.0.1:8010 <user>@<server>
```

然后在本地浏览器打开 <http://127.0.0.1:8010>。如果确实需要直接访问，可在 `.env` 里把 `VOXSTREAM_BIND_HOST` 改为 `0.0.0.0`，但应先配置防火墙或带认证的 HTTPS 反向代理。当前接口没有用户认证，不要把 8000/8001 直接暴露到公网。

## 导出与加载单镜像

本机构建后导出镜像：

```bash
docker compose build
bash scripts/export_image.sh
```

默认生成：

```text
dist/voxstream-image-amd64.tar.gz
dist/voxstream-image-amd64.tar.gz.sha256
```

把镜像包、仓库中的 `compose.yaml`、`.env` 和模型目录传到远程主机，然后在远程加载：

```bash
gunzip -c voxstream-image-amd64.tar.gz | docker load
docker image inspect voxstream:0.1.0 --format '{{.Id}} {{.Size}}'
```

直接使用公开镜像仓库时，可在 `.env` 里修改 `VOXSTREAM_IMAGE`，例如 `registry.example.com/team/voxstream:0.1.0`，再执行 `docker compose build && docker compose push`。

## 模型权重传输

模型目录合计约 6.1 GB：

- `Qwen3-ASR-0.6B`：约 1.8 GB。
- `Qwen3-TTS-12Hz-1.7B-CustomVoice`：约 4.3 GB。

可以使用 `rsync` 保持目录结构：

```bash
rsync -avP ~/models/Qwen3-ASR-0.6B \
  <user>@<server>:/opt/voxstream/models/
rsync -avP ~/models/Qwen3-TTS-12Hz-1.7B-CustomVoice \
  <user>@<server>:/opt/voxstream/models/
```

如果模型放在别处，在 `.env` 中设置 `VOXSTREAM_MODELS_DIR=/absolute/path/to/models`。目录下必须保留上述两个模型子目录名称。

## 低显存分时运行

只有 6-8 GB 显存的服务器不能同时启动 `tts` 和 `asr`。可以先跑 ASR：

```bash
docker compose up -d app asr
```

再切换到 TTS：

```bash
docker compose stop asr
docker compose up -d app tts
```

`app` 没有强依赖模型容器健康状态，所以可以独立启动；页面顶部的 `/api/health` 会显示当前哪些模型在线。

## 多 GPU 分配

默认两个模型服务都能看到全部 GPU，并通过容器内的 `CUDA_VISIBLE_DEVICES` 选择设备。单卡时都使用 GPU 0。多卡时可在 `.env` 中指定：

```dotenv
QWEN3_TTS_CUDA_VISIBLE_DEVICES=0
QWEN3_ASR_CUDA_VISIBLE_DEVICES=1
```

## 24 GB GPU 远端调优配置

`compose.remote.yaml` 记录了在一台 RTX 3090 24 GB、驱动 `595.58.03`、12 核 CPU、31 GiB 内存和 4 GiB swap 服务器上实测通过的配置：

| 服务 | 参数 | 值 |
| --- | --- | --- |
| `app` | `QWEN3_ASR_SILENCE_DURATION_MS` | `700` |
| `asr` | `QWEN3_ASR_ATTENTION_BACKEND` | `flashinfer` |
| `asr` | `QWEN3_ASR_ENABLE_PRE_LM_ENCODER` | `true` |
| `asr` | `QWEN3_ASR_ENABLE_ENCODER_CUDA_GRAPH` | `true` |
| `asr` | `QWEN3_ASR_DISABLE_PREFILL_CUDA_GRAPH` | `false` |
| `asr` | `QWEN3_ASR_ENABLE_TORCH_COMPILE` | `false` |
| `asr` | `QWEN3_ASR_KV_CACHE_BYTES` | `512MiB` |
| `asr` | `QWEN3_ASR_MAX_RUNNING_REQUESTS` | `1` |
| `asr` | `QWEN3_ASR_MAX_QUEUED_REQUESTS` | `1` |
| `tts` | `QWEN3_TTS_KV_CACHE_BYTES` | `2GiB` |
| `tts` | `QWEN3_TTS_MAX_RUNNING_REQUESTS` | `1` |
| `tts` | `QWEN3_TTS_MAX_QUEUED_REQUESTS` | `4` |
| `tts` | `QWEN3_TTS_DISABLE_CUDA_GRAPH` | `false` |
| `tts` | `QWEN3_TTS_DISABLE_PREFILL_CUDA_GRAPH` | `true` |
| `tts` | `QWEN3_TTS_MAX_PREFILL_TOKENS` | `512` |
| `tts` | `QWEN3_TTS_DETERMINISTIC_INFERENCE` | `true` |
| `tts` | `QWEN3_TTS_ENABLE_STATEFUL_CODEC_DECODER` | `false` |
| `tts` | `QWEN3_TTS_INCREMENTAL_CODEC_CUDA_GRAPH` | `false` |
| `tts` | `QWEN3_TTS_INCREMENTAL_CODEC_COMPILE` | `false` |
| `tts` | `QWEN3_TTS_INITIAL_CUDA_GRAPH` | `true` |
| `tts` | `QWEN3_TTS_FOLLOWUP_CUDA_GRAPH` | `true` |

ASR 与 TTS 同时常驻时，RTX 3090 显存占用约 11.6 GiB / 24 GiB；容器内存占用约为 `app` 70 MiB、`asr` 2.63 GiB、`tts` 3.45 GiB。

### 实测结果

ASR 对比结果：

| 配置 | 启动耗时 | 热首 partial | 尾延迟（`speech_stopped -> final`） | 结论 |
| --- | --- | --- | --- | --- |
| FlashInfer + CUDA Graph + 128 MiB | 约 48.4 s | 175.4-176.7 ms | 27.1-28.8 ms | 显存更省，尾延迟略高 |
| FlashInfer + CUDA Graph + 512 MiB | 49.26 s | 中位约 181 ms | 22.5-23.2 ms | 采用；约多占 186 MiB |
| Triton + CUDA Graph + 512 MiB | 61.1 s | 181.1-181.6 ms | 28.4-36.4 ms | 启动更慢、尾延迟更差 |
| FlashInfer + `torch.compile` | 80.87 s | 177.3-186.0 ms | 无稳定收益 | 关闭 |

TTS 配置实测启动耗时 48.20 s；与 ASR 并发常驻时，后两轮 TTFA 为 248.5-252.4 ms，RTF 为 0.20。

使用 `QWEN3_ASR_SILENCE_DURATION_MS=700` 的完整语音链路连续 3 次成功：ASR 完整识别测试句，Agent 调用 `speak_reply`，TTS 返回非空音频；首 partial 为 174.8-201.3 ms，`speech_stopped -> ASR final` 为 21.6-27.0 ms，`ASR final -> 首段音频` 为 968.9-1501.4 ms。三份回复音频均由 ASR 回读为连贯文本，未出现异常短音频或“呵呵。”误识别。

完整的环境、指标口径、A/B 数据、负向实验、端到端瓶颈归因和复现命令见
[VoxStream RTX 3090 推理优化与实时语音链路工程记录](voxstream-rtx3090-optimization.md)。

### 启动与预热顺序

两个模型同时启动并捕获 CUDA Graph 会争夺显存并拉长启动时间。重建服务时按下面顺序执行：

```bash
docker compose -f compose.yaml -f compose.remote.yaml up -d \
  --force-recreate --no-deps asr
```

等待 `http://127.0.0.1:8001/health` 就绪并完成一次 ASR 预热后，再单独重建 TTS：

```bash
docker compose -f compose.yaml -f compose.remote.yaml up -d \
  --force-recreate --no-deps tts
```

等待 `http://127.0.0.1:8000/health`，至少运行一次 TTS 请求做预热。TTS 在并发启动后的首次生成可能出现约 3 秒异常前缀，预热后再投入正式测试。最后重建 `app`：

```bash
docker compose -f compose.yaml -f compose.remote.yaml up -d \
  --force-recreate --no-deps app
```

### CUDA 13 与缓存

两个启动脚本会自动定位 `/opt/omni-venv/lib/python3.12/site-packages/nvidia/cu13`，设置 `CUDA_HOME` 并补齐 FlashInfer/deep_gemm 需要的 `lib64`、`libcudart.so` 和 `libcuda.so` 兼容链接。FlashInfer 首次执行会进行 JIT 编译，启动和首次请求时间会明显长于后续热请求。

Compose 已为 TTS 和 ASR 分别挂载持久缓存卷：

```text
tts_sglang_cache -> /root/.cache/sglang
asr_sglang_cache -> /root/.cache/sglang
```

不要删除这些卷，除非需要验证冷启动；保留后可以减少重启时的重复编译。

### TTS 配置禁忌

`QWEN3_TTS_ENABLE_STATEFUL_CODEC_DECODER=true`、`QWEN3_TTS_INCREMENTAL_CODEC_CUDA_GRAPH=true` 和 `QWEN3_TTS_DETERMINISTIC_INFERENCE=false` 的组合已在实测中导致生成时长异常，ASR 回读甚至会变成“呵呵。”。生产配置保持 `false`、`false`、`true`。

### VAD 取舍

当前测试音频在“你好”之后有约 700 ms 停顿。默认 500 ms 静音阈值会提前切句，只识别到“你好。”；远端覆盖配置将该值设为 700 ms，以完整识别长句为优先，代价是每轮语音结束判定多等待约 200 ms。如果只追求短句轮次的最低延迟，可将其调回 500 ms。

### 容器内端到端测试

`scripts/test_voice_e2e.py` 不在运行时镜像内，测试前先复制脚本和 WAV 到容器，再运行：

```bash
docker cp scripts/test_voice_e2e.py voxstream-app-1:/tmp/test_voice_e2e.py
docker cp offline_tts_output.wav voxstream-app-1:/tmp/offline_tts_output.wav
docker exec voxstream-app-1 /opt/voxstream/.venv/bin/python \
  /tmp/test_voice_e2e.py \
  --url http://127.0.0.1:8010 \
  --audio /tmp/offline_tts_output.wav \
  --save-pcm /tmp/e2e_reply.pcm
```

确认结果的 `complete` 为 `true`、`tool_name` 为 `speak_reply` 且 `audio_bytes` 大于 0。回复 PCM 为 24 kHz 单声道 16-bit，可转换为 WAV 后再用 `scripts/benchmark_asr_realtime.py` 或 ASR WebSocket 回读，以排除 TTS 生成的异常短音频。

## 常用诊断命令

```bash
docker compose logs -f app
docker compose logs -f tts
docker compose logs -f asr
docker compose ps
docker compose down
```

`docker compose down` 不会删除宿主机上的模型目录。更新代码后执行：

```bash
docker compose build
docker compose up -d --remove-orphans
```

`app` 容器启动后如果 `/api/health` 中模型仍显示离线，先观察 `tts` 或 `asr` 日志。ASR 首次 FlashInfer 请求还会经历一次 JIT 编译，建议在正式测试前先预热。
