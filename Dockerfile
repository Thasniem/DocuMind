FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/home/documind/.cache/huggingface

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system documind \
    && useradd --system --gid documind --create-home --home-dir /home/documind documind \
    && mkdir -p /app/data/uploads /app/data/processed /app/data/vectorstore \
        /home/documind/.cache/huggingface \
    && chown -R documind:documind /app /home/documind

COPY requirements.txt ./
# Embeddings run on CPU, so avoid downloading PyTorch's CUDA runtime packages.
RUN pip install --no-cache-dir \
        --timeout 300 \
        --retries 10 \
        --index-url https://download.pytorch.org/whl/cpu \
        --no-deps "torch==2.14.1" \
    && pip install --no-cache-dir --timeout 300 --retries 10 -r requirements.txt

COPY --chown=documind:documind app ./app
COPY --chown=documind:documind scripts ./scripts
COPY --chown=documind:documind .streamlit ./.streamlit

USER documind

EXPOSE 8000 8501
