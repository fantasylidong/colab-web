# syntax=docker/dockerfile:1.7

# =============================================================================
# Stage 1: Build React + TypeScript + Vite Frontend
# =============================================================================
FROM node:20-slim AS frontend-builder

WORKDIR /frontend

COPY frontend/package*.json ./
RUN npm ci || npm install

COPY frontend/ ./
RUN npm run build && \
    mkdir -p /static_out && \
    if [ -d /backend/static ]; then \
        cp -r /backend/static/. /static_out/; \
    elif [ -d /frontend/dist ]; then \
        cp -r /frontend/dist/. /static_out/; \
    fi

# =============================================================================
# Stage 2: Production Python Backend + CLI + cloudflared + Built Static SPA
# =============================================================================
FROM python:3.12-slim AS runtime

ARG TARGETARCH

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# System packages + official cloudflared binary (amd64 / arm64)
# A single dropped package download through a proxy should not fail the whole build.
RUN echo 'Acquire::Retries "5";' > /etc/apt/apt.conf.d/80-retries && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
        ffmpeg \
        openssh-client \
        curl \
        ca-certificates \
        git && \
    ARCH="${TARGETARCH:-amd64}" && \
    case "${ARCH}" in \
        amd64|x86_64) CF_ARCH="amd64" ;; \
        arm64|aarch64) CF_ARCH="arm64" ;; \
        *) echo "Unsupported TARGETARCH: ${ARCH}" && exit 1 ;; \
    esac && \
    curl -fsSL "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-${CF_ARCH}" \
        -o /usr/local/bin/cloudflared && \
    chmod +x /usr/local/bin/cloudflared && \
    cloudflared --version && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python backend dependencies and google-colab-cli. The CLI is pinned: 0.7.x could not open
# SSH port forwards (Colab answered 403) and lacked `colab ssh -- CMD`; bump deliberately and re-run
# the real-Colab checks in the README.
# Note: If a newer unreleased google-colab-cli feature is required, replace the PyPI install with:
#   pip install --no-cache-dir git+https://github.com/googlecolab/google-colab-cli.git@main
COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --no-cache-dir -r /app/backend/requirements.txt && \
    pip install --no-cache-dir google-colab-cli==0.8.1

# Copy backend application, templates, sample notebooks, and built frontend assets
COPY backend/app /app/backend/app
COPY templates /app/templates
COPY notebooks /app/notebooks
COPY --from=frontend-builder /static_out /app/backend/static

RUN mkdir -p /app/data/accounts /app/data/tmp /app/data/uploads

WORKDIR /app/backend

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/api/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
