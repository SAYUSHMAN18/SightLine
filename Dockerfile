# Reference image for the Python control plane + CPU reference engine. The DeepStream/TensorRT image is a separate
# build FROM nvcr.io/nvidia/deepstream:<9.2 tag> and is NOT provided here (needs NGC access + EULA acceptance).
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir --upgrade pip==26.3.1 \
    && python -m pip install --no-cache-dir --only-binary=:all: -r requirements.txt \
    && python -m pip check
COPY sightline ./sightline
COPY scripts ./scripts
COPY THIRD_PARTY.md LICENSE-APACHE-2.0 ./
RUN addgroup --system sightline \
    && adduser --system --ingroup sightline --no-create-home sightline \
    && mkdir -p /var/lib/sightline \
    && chown sightline:sightline /var/lib/sightline
ENV PYTHONDONTWRITEBYTECODE=1 \
    SIGHTLINE_MODEL_CACHE=/tmp/sightline-cache \
    PYTHONUNBUFFERED=1 \
    SIGHTLINE_ENV=production \
    SIGHTLINE_AUDIT=/var/lib/sightline/audit.jsonl \
    SIGHTLINE_AUTH_STATE=/var/lib/sightline/auth-state.sqlite3 \
    HOST=0.0.0.0 \
    PORT=8000
VOLUME ["/var/lib/sightline"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/readyz', timeout=2)"]
USER sightline
# Terminate TLS 1.3 at the ingress. Raw frames are not persisted; keep audit and token state durable.
CMD ["python","-m","scripts.serve"]
