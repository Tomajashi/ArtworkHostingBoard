FROM node:24-alpine AS frontend
WORKDIR /workspace/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
COPY backend/ /workspace/backend/
RUN npm run build

FROM python:3.12-slim AS runtime
ARG INSTALL_GPU=0
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/opt/artwork-board
RUN apt-get update \
    && apt-get install -y --no-install-recommends gosu libvips42 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/artwork-board
COPY backend/pyproject.toml ./pyproject.toml
COPY backend/app ./app
COPY backend/migrations ./migrations
COPY backend/alembic.ini ./alembic.ini
COPY --from=frontend /workspace/backend/static ./static
RUN pip install --no-cache-dir . "pyvips==2.2.3" \
    && if [ "$INSTALL_GPU" = "1" ]; then \
         pip uninstall -y onnxruntime && pip install --no-cache-dir "onnxruntime-gpu==1.20.1"; \
       fi \
    && groupadd --gid 568 artwork \
    && useradd --uid 568 --gid 568 --home-dir /nonexistent --shell /usr/sbin/nologin artwork \
    && mkdir -p /data /models /export \
    && chown -R artwork:artwork /data /models /export
COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint
RUN chmod 755 /usr/local/bin/docker-entrypoint
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3)" || exit 1
ENTRYPOINT ["/usr/local/bin/docker-entrypoint"]
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
