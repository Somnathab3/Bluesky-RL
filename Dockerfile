# BlueSky-Gym entry: evaluation of the submitted networks on CPU.
#   docker build -t bluesky-rl .
#   docker run --rm bluesky-rl            (lists the commands)
FROM python:3.11-slim
LABEL org.opencontainers.image.source="https://github.com/Somnathab3/Bluesky-RL" \
      org.opencontainers.image.description="BlueSky-Gym entry: evaluation of the submitted single- and multi-agent networks" \
      org.opencontainers.image.licenses="MIT"

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    SDL_VIDEODRIVER=dummy MPLBACKEND=Agg QT_QPA_PLATFORM=offscreen

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# the locked versions; PyTorch as its CPU build (the lock pins the CUDA build used for training)
COPY requirements-lock.txt .
RUN pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu \
    && grep -v '^torch==' requirements-lock.txt > /tmp/requirements.txt \
    && pip install -r /tmp/requirements.txt

COPY . .
RUN pip install --no-deps -e . && chmod +x docker/entrypoint.sh && mkdir -p /out

ENTRYPOINT ["/app/docker/entrypoint.sh"]
CMD ["help"]
