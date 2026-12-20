#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
venv_dir="${VOXSTREAM_VENV:-$repo_root/.venv}"
model_path="${QWEN3_ASR_MODEL_PATH:-$HOME/models/Qwen3-ASR-0.6B}"
model_name="${QWEN3_ASR_MODEL_NAME:-Qwen/Qwen3-ASR-0.6B}"
host="${HOST:-127.0.0.1}"
port="${PORT:-8001}"
cuda_root="$venv_dir/lib/python3.12/site-packages/nvidia/cu13"
kv_cache_bytes="${QWEN3_ASR_KV_CACHE_BYTES:-128MiB}"
max_running_requests="${QWEN3_ASR_MAX_RUNNING_REQUESTS:-1}"
max_queued_requests="${QWEN3_ASR_MAX_QUEUED_REQUESTS:-1}"
enable_pre_lm_encoder="${QWEN3_ASR_ENABLE_PRE_LM_ENCODER:-false}"
enable_encoder_cuda_graph="${QWEN3_ASR_ENABLE_ENCODER_CUDA_GRAPH:-false}"
disable_prefill_cuda_graph="${QWEN3_ASR_DISABLE_PREFILL_CUDA_GRAPH:-true}"
enable_torch_compile="${QWEN3_ASR_ENABLE_TORCH_COMPILE:-false}"
stream_emit_interval_s="${QWEN3_ASR_STREAM_EMIT_INTERVAL_S:-0.01}"
mm_attention_backend="${QWEN3_ASR_MM_ATTENTION_BACKEND:-}"
attention_backend="${QWEN3_ASR_ATTENTION_BACKEND:-triton}"
dtype="${QWEN3_ASR_DTYPE:-float16}"
cpu_offload_gb="${QWEN3_ASR_CPU_OFFLOAD_GB:-}"
prefill_coalesce_requests="${QWEN3_ASR_PREFILL_COALESCE_REQUESTS:-0}"
request_build_max_workers="${QWEN3_ASR_REQUEST_BUILD_MAX_WORKERS:-1}"
request_build_max_pending="${QWEN3_ASR_REQUEST_BUILD_MAX_PENDING:-4}"
pre_lm_cache_size_bytes="${QWEN3_ASR_PRE_LM_CACHE_SIZE_BYTES:-}"
pre_lm_cache_max_entries="${QWEN3_ASR_PRE_LM_CACHE_MAX_ENTRIES:-}"
pre_lm_max_batch_size="${QWEN3_ASR_PRE_LM_MAX_BATCH_SIZE:-}"

if [[ ! -x "$venv_dir/bin/sgl-omni" ]]; then
  printf 'error: sgl-omni not found in %s\n' "$venv_dir/bin" >&2
  exit 1
fi

export PATH="$venv_dir/bin:$PATH"

# CUDA 13 wheels expose the toolkit under nvidia/cu13, while FlashInfer 0.7.x
# and deep_gemm expect a conventional CUDA_HOME and lib64 layout.
if [[ -z "${CUDA_HOME:-}" && -x "$cuda_root/bin/nvcc" ]]; then
  export CUDA_HOME="$cuda_root"
fi

if [[ -d "$cuda_root/lib" ]]; then
  if [[ ! -e "$cuda_root/lib64" && ! -L "$cuda_root/lib64" ]]; then
    ln -s lib "$cuda_root/lib64"
  fi
  if [[ ! -e "$cuda_root/lib/libcudart.so" && -e "$cuda_root/lib/libcudart.so.13" ]]; then
    ln -s libcudart.so.13 "$cuda_root/lib/libcudart.so"
  fi
  if [[ ! -e "$cuda_root/lib/stubs/libcuda.so" && -d "$cuda_root/lib/stubs" ]]; then
    for candidate in \
      /usr/lib/wsl/lib/libcuda.so \
      /usr/local/cuda/lib64/stubs/libcuda.so \
      /usr/lib/x86_64-linux-gnu/libcuda.so.1; do
      if [[ -e "$candidate" ]]; then
        ln -s "$candidate" "$cuda_root/lib/stubs/libcuda.so"
        break
      fi
    done
  fi
fi

# Default 6 GB RTX 2060 profile:
# - Keep decode CUDA Graphs: disabling them makes hot requests about 4.5x slower.
# - Skip prefill CUDA Graphs and torch.compile: they add startup time and memory
#   without improving realtime recognition.
# - A 128 MiB KV budget avoids reserving memory needed by realtime short turns.
# - One running request keeps tail latency predictable for a single browser stream.
# Larger GPUs can override the corresponding QWEN3_ASR_* variables.
args=(
  --model-path "$model_path"
  --model-name "$model_name"
  --host "$host"
  --port "$port"
  --enable-realtime
  --asr.engine.kv_cache_bytes "$kv_cache_bytes"
  --asr.engine.disable_prefill_cuda_graph "$disable_prefill_cuda_graph"
  --asr.engine.enable_torch_compile "$enable_torch_compile"
  --asr.engine.max_running_requests "$max_running_requests"
  --asr.engine.max_queued_requests "$max_queued_requests"
  --asr.factory.enable_pre_lm_encoder "$enable_pre_lm_encoder"
  --asr.factory.enable_encoder_cuda_graph "$enable_encoder_cuda_graph"
  --asr.factory.stream_emit_interval_s "$stream_emit_interval_s"
  --asr.factory.dtype "$dtype"
  --asr.factory.prefill_coalesce_requests "$prefill_coalesce_requests"
  --asr.factory.request_build_max_workers "$request_build_max_workers"
  --asr.factory.request_build_max_pending "$request_build_max_pending"
)

if [[ -n "$mm_attention_backend" ]]; then
  args+=(--asr.factory.mm_attention_backend "$mm_attention_backend")
fi
if [[ -n "$attention_backend" ]]; then
  args+=(--asr.engine.attention_backend "$attention_backend")
fi
if [[ -n "$cpu_offload_gb" ]]; then
  args+=(--asr.engine.cpu_offload_gb "$cpu_offload_gb")
fi
if [[ -n "$pre_lm_cache_size_bytes" ]]; then
  args+=(--asr.factory.pre_lm_cache_size_bytes "$pre_lm_cache_size_bytes")
fi
if [[ -n "$pre_lm_cache_max_entries" ]]; then
  args+=(--asr.factory.pre_lm_cache_max_entries "$pre_lm_cache_max_entries")
fi
if [[ -n "$pre_lm_max_batch_size" ]]; then
  args+=(--asr.factory.pre_lm_max_batch_size "$pre_lm_max_batch_size")
fi

exec "$venv_dir/bin/sgl-omni" serve "${args[@]}" "$@"
