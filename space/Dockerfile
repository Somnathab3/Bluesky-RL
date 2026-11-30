# Hugging Face Space (Docker SDK): the Scenario Studio on CPU.
# Built from the folder that space/stage.py assembles; see space/README.md.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    SDL_VIDEODRIVER=dummy MPLBACKEND=Agg QT_QPA_PLATFORM=offscreen

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# the locked versions; PyTorch as its CPU build (the lock pins the CUDA build used for training)
COPY requirements-lock.txt /tmp/
RUN pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu \
    && grep -v '^torch==' /tmp/requirements-lock.txt > /tmp/requirements.txt \
    && pip install -r /tmp/requirements.txt \
    && pip install huggingface_hub==1.26.0   # pushes the recorded runs to a dataset

# Spaces run the container as uid 1000; BlueSky writes its settings and cache under $HOME
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user
WORKDIR /home/user/app
COPY --chown=user . .

# fly one small scenario at build time: fills BlueSky's cache and fails the build if anything is missing
RUN python -c "import sys; sys.path.insert(0, 'scripts'); import scenario_studio as s; s.DEVICE = 'cpu'; \
g = s.generate(1, 2); r = s.fly(g['sector'], g['obstacles'], g['agents']); print('build check:', r['metrics'])"

# every run is saved and pushed to this dataset (needs the Space secret HF_TOKEN; see space/README.md)
ENV STUDIO_RUNS_REPO=somnathab3/atc-scenario-studio-runs

EXPOSE 7860
CMD ["python", "scripts/scenario_studio.py", "--host", "0.0.0.0", "--port", "7860", "--device", "cpu"]
