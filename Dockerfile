# syntax=docker/dockerfile:1
#
# One image, two commands: the API (default CMD) and the worker (`board worker`).
#
#   docker build -t artwork-board .                         # CPU (default, works everywhere)
#   docker build --build-arg ACCEL=cuda -t artwork-board:cuda .        # NVIDIA GPU
#   docker build --build-arg ACCEL=openvino -t artwork-board:openvino .  # Intel iGPU/Arc
#
# ---------------------------------------------------------------------------- frontend
FROM node:22.12.0-alpine AS frontend
WORKDIR /workspace/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
# vite writes into ../backend/static
RUN mkdir -p /workspace/backend && npm run build

# ---------------------------------------------------------------------------- native
# The Rust routines for duplicate grouping and clustering (backend/native -> the
# board_native wheel, see app/native.py). abi3, so only a change under backend/native
# rebuilds this stage. The compiler version comes from backend/native/rust-toolchain.toml.
FROM rust:1.83.0-slim-bookworm AS rust-toolchain

FROM python:3.12.8-slim-bookworm AS native
ENV RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    PATH=/usr/local/cargo/bin:$PATH \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
COPY --from=rust-toolchain /usr/local/rustup /usr/local/rustup
COPY --from=rust-toolchain /usr/local/cargo /usr/local/cargo
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && pip install "maturin==1.7.8"
WORKDIR /native
COPY backend/native/ ./
RUN rm -f rust-toolchain.toml && rustc --version && maturin build --release --locked --out /wheels

# ---------------------------------------------------------------------------- runtime
FROM python:3.12.8-slim-bookworm AS runtime
ARG ACCEL=cpu
ARG ONNXRUNTIME_VERSION=1.22.0
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/opt/artwork-board \
    HF_HOME=/models/hf \
    LIBRARY_PATH=/library \
    DATA_PATH=/data \
    MODELS_PATH=/models \
    ACCEL=${ACCEL}

RUN apt-get update \
    && apt-get install -y --no-install-recommends gosu libvips42 ca-certificates \
    && if [ "$ACCEL" = "openvino" ]; then \
         apt-get install -y --no-install-recommends intel-opencl-icd ocl-icd-libopencl1; \
       fi \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/artwork-board
# Dependencies first, from pyproject.toml alone, so editing app code does not invalidate
# this layer (the CUDA variant downloads ~3 GB of wheels here).
COPY backend/pyproject.toml ./pyproject.toml
RUN mkdir -p app && touch app/__init__.py \
    && pip install --no-cache-dir . "pyvips==2.2.3" \
    && case "$ACCEL" in \
         cuda) pip uninstall -y onnxruntime \
               && pip install --no-cache-dir "onnxruntime-gpu[cuda,cudnn]==${ONNXRUNTIME_VERSION}" ;; \
         openvino) pip uninstall -y onnxruntime \
               && pip install --no-cache-dir "onnxruntime-openvino==${ONNXRUNTIME_VERSION}" ;; \
         cpu) ;; \
         *) echo "unknown ACCEL=$ACCEL (use cpu, cuda or openvino)" >&2; exit 1 ;; \
       esac \
    && pip uninstall -y artwork-board && rm -rf app
# Mount tools for the library keeper (app/mountd.py: SMB and NFS shares mounted from inside
# the container). A layer of its own after the wheels, so adding it re-downloads nothing.
RUN apt-get update \
    && apt-get install -y --no-install-recommends cifs-utils nfs-common \
    && rm -rf /var/lib/apt/lists/*
RUN --mount=type=bind,from=native,source=/wheels,target=/wheels \
    pip install --no-cache-dir --no-deps /wheels/*.whl
COPY backend/app ./app
RUN pip install --no-cache-dir --no-deps .
# CUDA/cuDNN come from pip wheels (no 3 GB CUDA base image); make them findable even when
# onnxruntime.preload_dlls() is unavailable.
ENV LD_LIBRARY_PATH=/usr/local/lib/python3.12/site-packages/nvidia/cublas/lib:/usr/local/lib/python3.12/site-packages/nvidia/cudnn/lib:/usr/local/lib/python3.12/site-packages/nvidia/cufft/lib:/usr/local/lib/python3.12/site-packages/nvidia/curand/lib:/usr/local/lib/python3.12/site-packages/nvidia/cuda_runtime/lib:/usr/local/lib/python3.12/site-packages/nvidia/cuda_nvrtc/lib
# glibc: two malloc arenas instead of 8 per core, so memory freed by one decoding thread
# can be reused by the others and handed back to the OS (see app/memory.py). Set after
# the dependency layer so changing it never re-downloads the CUDA wheels.
ENV MALLOC_ARENA_MAX=2
# A native crash (segfault in a decoder or a GPU library) prints every thread's Python
# stack to the log instead of dying silently.
ENV PYTHONFAULTHANDLER=1

COPY backend/migrations ./migrations
COPY backend/alembic.ini ./alembic.ini
COPY --from=frontend /workspace/backend/static ./static
COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint
# Strip CRs in case the repo was checked out on Windows with autocrlf.
RUN sed -i 's/\r$//' /usr/local/bin/docker-entrypoint \
    && chmod 755 /usr/local/bin/docker-entrypoint \
    && groupadd --gid 568 artwork \
    && useradd --uid 568 --gid 568 --home-dir /data --no-create-home --shell /usr/sbin/nologin artwork \
    && mkdir -p /library /data /models /export \
    && chown artwork:artwork /data /models /export

# 8000: the web app; 8443: the same over HTTPS with the board's own certificate (phone app)
EXPOSE 8000 8443
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=4)" || exit 1
ENTRYPOINT ["/usr/local/bin/docker-entrypoint"]
# `board serve`: uvicorn on 8000 plus HTTPS on HTTPS_LISTEN_PORT (app/server.py). uvicorn only
# believes X-Forwarded-For from FORWARDED_ALLOW_IPS (default 127.0.0.1), so TRUSTED_PROXIES
# always sees the real peer and cannot be spoofed by a header.
CMD ["board", "serve"]
