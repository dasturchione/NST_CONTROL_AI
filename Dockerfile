# syntax=docker/dockerfile:1

# ============================================================================
# Stage 1 — builder: install Python dependencies into a venv.
# Python 3.12 (not host's 3.14) so every wheel — incl. paddle if ever needed —
# resolves cleanly. Linux paths are ASCII, so the Windows non-ASCII path
# workarounds are irrelevant here.
# ============================================================================
FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Build tools needed by some wheels.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
 && rm -rf /var/lib/apt/lists/*

# Isolated virtualenv we can copy wholesale into the runtime image.
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Install CPU-only torch FIRST from the CPU index so ultralytics does not pull
# the multi-GB CUDA build.
RUN pip install --index-url https://download.pytorch.org/whl/cpu \
    torch==2.5.1 torchvision==0.20.1

# Application + ML dependencies.
COPY requirements.txt requirements-ml.txt ./
RUN pip install -r requirements.txt \
 && pip install -r requirements-ml.txt

# ============================================================================
# Stage 2 — runtime: slim image with only what is needed to serve.
# ============================================================================
FROM python:3.12-slim AS runtime

# Runtime shared libraries: OpenCV needs libGL/glib, onnxruntime needs libgomp.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
 && rm -rf /var/lib/apt/lists/*

# Non-root user for security.
RUN useradd --create-home --uid 1000 appuser

COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# Application code.
COPY app ./app

# Writable runtime dirs (also provided as volumes in compose).
RUN mkdir -p uploads logs models/weights \
 && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

# Report model readiness to orchestrators (curl not installed → use stdlib).
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/v1/vision/health').status==200 else 1)"

# One worker: each worker loads its own copy of the (heavy) models. Scale via
# replicas or raise workers only if memory allows.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
