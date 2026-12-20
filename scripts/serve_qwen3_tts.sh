#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
venv_dir="${VOXSTREAM_VENV:-$repo_root/.venv}"
model_path="${QWEN3_TTS_MODEL_PATH:-$HOME/models/Qwen3-TTS-12Hz-1.7B-CustomVoice}"
host="${HOST:-127.0.0.1}"
port="${PORT:-8000}"
cuda_root="$venv_dir/lib/python3.12/site-packages/nvidia/cu13"
codec_state_slots="${QWEN3_TTS_CODEC_STATE_SLOTS:-1}"
enable_stateful_codec_decoder="${QWEN3_TTS_ENABLE_STATEFUL_CODEC_DECODER:-false}"
initial_cuda_graph="${QWEN3_TTS_INITIAL_CUDA_GRAPH:-true}"
followup_cuda_graph="${QWEN3_TTS_FOLLOWUP_CUDA_GRAPH:-false}"
incremental_codec_cuda_graph="${QWEN3_TTS_INCREMENTAL_CODEC_CUDA_GRAPH:-false}"
incremental_codec_compile="${QWEN3_TTS_INCREMENTAL_CODEC_COMPILE:-false}"
deterministic_inference="${QWEN3_TTS_DETERMINISTIC_INFERENCE:-true}"
max_running_requests="${QWEN3_TTS_MAX_RUNNING_REQUESTS:-1}"
max_queued_requests="${QWEN3_TTS_MAX_QUEUED_REQUESTS:-4}"
disable_cuda_graph="${QWEN3_TTS_DISABLE_CUDA_GRAPH:-false}"
disable_prefill_cuda_graph="${QWEN3_TTS_DISABLE_PREFILL_CUDA_GRAPH:-true}"
max_prefill_tokens="${QWEN3_TTS_MAX_PREFILL_TOKENS:-512}"
mem_fraction_static="${QWEN3_TTS_MEM_FRACTION_STATIC:-0.96}"
kv_cache_bytes="${QWEN3_TTS_KV_CACHE_BYTES:-}"
cpu_offload_gb="${QWEN3_TTS_CPU_OFFLOAD_GB:-}"
attention_backend="${QWEN3_TTS_ATTENTION_BACKEND:-}"
sampling_backend="${QWEN3_TTS_SAMPLING_BACKEND:-}"
vocoder_max_batch_size="${QWEN3_TTS_VOCODER_MAX_BATCH_SIZE:-}"
vocoder_initial_max_batch_size="${QWEN3_TTS_VOCODER_INITIAL_MAX_BATCH_SIZE:-}"
vocoder_followup_max_batch_size="${QWEN3_TTS_VOCODER_FOLLOWUP_MAX_BATCH_SIZE:-}"
followup_worker_count="${QWEN3_TTS_FOLLOWUP_WORKER_COUNT:-}"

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

args=(
  --model-path "$model_path"
  --host "$host"
  --port "$port"
  --vocoder.factory.codec_state_slots "$codec_state_slots"
  --vocoder.factory.enable_stateful_codec_decoder "$enable_stateful_codec_decoder"
  --vocoder.factory.initial_cuda_graph "$initial_cuda_graph"
  --vocoder.factory.followup_cuda_graph "$followup_cuda_graph"
  --vocoder.factory.incremental_codec_cuda_graph "$incremental_codec_cuda_graph"
  --vocoder.factory.incremental_codec_compile "$incremental_codec_compile"
  --vocoder.factory.enable_deterministic_inference "$deterministic_inference"
  --tts_engine.engine.max_running_requests "$max_running_requests"
  --tts_engine.engine.max_queued_requests "$max_queued_requests"
  --tts_engine.engine.disable_cuda_graph "$disable_cuda_graph"
  --tts_engine.engine.disable_prefill_cuda_graph "$disable_prefill_cuda_graph"
  --tts_engine.engine.max_prefill_tokens "$max_prefill_tokens"
)

if [[ -n "$kv_cache_bytes" ]]; then
  args+=(--tts_engine.engine.kv_cache_bytes "$kv_cache_bytes")
else
  args+=(--mem-fraction-static "$mem_fraction_static")
fi

if [[ -n "$cpu_offload_gb" ]]; then
  args+=(--tts_engine.engine.cpu_offload_gb "$cpu_offload_gb")
fi
if [[ -n "$attention_backend" ]]; then
  args+=(--tts_engine.engine.attention_backend "$attention_backend")
fi
if [[ -n "$sampling_backend" ]]; then
  args+=(--tts_engine.engine.sampling_backend "$sampling_backend")
fi
if [[ -n "$vocoder_max_batch_size" ]]; then
  args+=(--vocoder.factory.max_batch_size "$vocoder_max_batch_size")
fi
if [[ -n "$vocoder_initial_max_batch_size" ]]; then
  args+=(
    --vocoder.factory.initial_max_batch_size
    "$vocoder_initial_max_batch_size"
  )
fi
if [[ -n "$vocoder_followup_max_batch_size" ]]; then
  args+=(
    --vocoder.factory.followup_max_batch_size
    "$vocoder_followup_max_batch_size"
  )
fi
if [[ -n "$followup_worker_count" ]]; then
  args+=(--vocoder.factory.followup_worker_count "$followup_worker_count")
fi

exec "$venv_dir/bin/sgl-omni" serve "${args[@]}" "$@"
