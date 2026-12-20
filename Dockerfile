ARG PYTHON_IMAGE=python:3.12-slim-bookworm

FROM ${PYTHON_IMAGE} AS python-base

ARG UV_VERSION=0.14.0

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        curl \
        ffmpeg \
        git \
        libaio1 \
        libcurl4 \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
        libnuma1 \
        libsndfile1 \
        libsox-fmt-all \
        ninja-build \
        sox \
    && rm -rf /var/lib/apt/lists/* \
    && python -m pip install --no-cache-dir "uv==${UV_VERSION}"


FROM python-base AS app-venv

WORKDIR /opt/voxstream

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project

COPY src ./src
RUN uv sync --locked --no-dev --no-editable


FROM python-base AS omni-venv

ARG SGLANG_OMNI_VERSION=0.3.0
ARG QWEN_TTS_VERSION=0.1.1
ARG CUDA_NVCC_VERSION=13.0.88
ARG CUDA_CRT_VERSION=13.0.88
ARG CUDA_NVVM_VERSION=13.0.88
ARG CUDA_RUNTIME_VERSION=13.0.96
ARG CUDA_CCCL_VERSION=13.0.85

RUN uv venv --python /usr/local/bin/python /opt/omni-venv \
    && uv pip install \
        --python /opt/omni-venv/bin/python \
        --no-cache \
        "sglang-omni==${SGLANG_OMNI_VERSION}" \
    && uv pip install \
        --python /opt/omni-venv/bin/python \
        --no-cache \
        --no-deps \
        "qwen-tts==${QWEN_TTS_VERSION}" \
    && uv pip install \
        --python /opt/omni-venv/bin/python \
        --no-cache \
        "nvidia-cuda-nvcc==${CUDA_NVCC_VERSION}" \
        "nvidia-cuda-crt==${CUDA_CRT_VERSION}" \
        "nvidia-nvvm==${CUDA_NVVM_VERSION}" \
        "nvidia-cuda-runtime==${CUDA_RUNTIME_VERSION}" \
        "nvidia-cuda-cccl==${CUDA_CCCL_VERSION}"


FROM python-base AS runtime

ENV PATH="/opt/voxstream/.venv/bin:/opt/omni-venv/bin:${PATH}" \
    VOXSTREAM_VENV=/opt/omni-venv \
    VOXSTREAM_HOST=0.0.0.0 \
    VOXSTREAM_PORT=8010 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

WORKDIR /app

COPY --from=app-venv /opt/voxstream /opt/voxstream
COPY --from=omni-venv /opt/omni-venv /opt/omni-venv
COPY scripts /app/scripts

RUN chmod +x /app/scripts/*.sh

EXPOSE 8000 8001 8010

CMD ["/opt/voxstream/.venv/bin/voxstream"]
