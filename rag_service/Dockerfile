FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models/hf \
    TRANSFORMERS_CACHE=/models/hf \
    SENTENCE_TRANSFORMERS_HOME=/models/hf \
    ASKPDF_REPO_DIR=/workspace

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    poppler-utils \
    tesseract-ocr \
    libmagic-dev \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    libsndfile1 \
    espeak-ng \
    curl \
    g++ \
    nodejs \
    npm \
    && rm -rf /var/lib/apt/lists/*

COPY rag_service/requirements.txt requirements.txt
RUN pip install -r requirements.txt
COPY runtime_protocol /tmp/runtime_protocol
RUN pip install --no-deps /tmp/runtime_protocol

ARG DOWNLOAD_LOCAL_MODELS=true
COPY rag_service/config/embedding_models.json /tmp/rag_config/embedding_models.json
COPY rag_service/app/__init__.py /tmp/app/__init__.py
COPY rag_service/app/services/__init__.py /tmp/app/services/__init__.py
COPY rag_service/app/services/embedding_model_catalog.py /tmp/app/services/embedding_model_catalog.py
COPY rag_service/scripts/download_embedding_tokenizers.py /tmp/download_embedding_tokenizers.py
ENV EMBEDDING_MODELS_CONFIG=/tmp/rag_config/embedding_models.json \
    PYTHONPATH=/tmp
RUN if [ "$DOWNLOAD_LOCAL_MODELS" = "true" ]; then \
      python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; SentenceTransformer('BAAI/bge-m3', trust_remote_code=True); CrossEncoder('BAAI/bge-reranker-v2-m3', trust_remote_code=True); print('Downloaded local embedding + reranker models')"; \
      python /tmp/download_embedding_tokenizers.py; \
    fi

RUN mkdir -p /models/hf /static

COPY rag_service/config config
COPY rag_service/alembic alembic
COPY rag_service/scripts scripts
COPY rag_service/app app
COPY rag_service/alembic.ini rag_service/main.py ./
COPY scripts/docker_compose_db_migrate.sh scripts/docker_compose_rag_start.sh \
  scripts/docker_load_env_secrets.sh /opt/askpdf/
RUN chmod +x /opt/askpdf/docker_compose_db_migrate.sh /opt/askpdf/docker_compose_rag_start.sh \
  /opt/askpdf/docker_load_env_secrets.sh

COPY canvas-kit /workspace/canvas-kit
COPY scripts/docker_install_canvas_v2_runtime.sh \
  scripts/canvas-v2-validate.mjs \
  scripts/canvas-v2-compile.mjs \
  /workspace/scripts/
RUN chmod +x /workspace/scripts/docker_install_canvas_v2_runtime.sh \
  && bash /workspace/scripts/docker_install_canvas_v2_runtime.sh

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
