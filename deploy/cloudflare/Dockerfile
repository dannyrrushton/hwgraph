# Handwriting demo for Cloudflare Containers (built from the repo root; see wrangler.jsonc).
# CPU-only PyTorch, models baked in, no network needed at runtime.
FROM python:3.12-slim

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    GRADIO_ANALYTICS_ENABLED=False \
    HF_HOME=/opt/hf

RUN apt-get update \
 && apt-get install -y --no-install-recommends libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-demo.txt .
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu \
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

EXPOSE 8080
CMD ["python", "demo.py", "--web", "--server", "--port", "8080"]
