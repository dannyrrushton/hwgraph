# Handwriting demo for gpu-lab (ardjuna, RTX A6000), built from the repo root.
# Same app as deploy/cloudflare/Dockerfile, but with CUDA PyTorch so the deep model runs on the GPU.
# The CUDA runtime ships inside the PyTorch wheels; the host only needs the NVIDIA driver and the
# NVIDIA Container Toolkit. Falls back to CPU if no GPU is visible.
FROM python:3.12-slim

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    GRADIO_ANALYTICS_ENABLED=False \
    HF_HOME=/opt/hf

RUN apt-get update \
 && apt-get install -y --no-install-recommends libglib2.0-0 curl \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-demo.txt .
RUN pip install torch --index-url https://download.pytorch.org/whl/cu128 \
 && pip install -r requirements-demo.txt

# the deep model's backbone config, cached at build time so the container never fetches it
RUN python -c "from transformers import AutoConfig; AutoConfig.from_pretrained('facebook/dinov2-base')"
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

COPY analyze.py demo.py demo_ui.py demo01.png ./
COPY hwa/ hwa/
COPY models/ models/
# labels for the sample page, so the demo can show right/wrong
COPY data/dataset.csv data/split.csv data/

# fail the build if the models are Git LFS pointers instead of real files
RUN python -c "import analyze; analyze.load_models('ensemble')"

# server mode loads the models and analyzes the sample before it starts listening,
# so "/" answering means the demo is ready
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
  CMD curl -fsS -o /dev/null http://localhost:8080/ || exit 1

EXPOSE 8080
CMD ["python", "demo.py", "--web", "--server", "--port", "8080"]
