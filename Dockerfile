# Minimal CPU-only serving container for a registered chemistry-agents predictor (Phase 7)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CHEMISTRY_AGENTS_NO_C_EXT=1 \
    CHEMISTRY_AGENTS_REGISTRY_DIR=/app/models/registry \
    CHEMISTRY_AGENTS_MODEL_SPEC=solubility@production

WORKDIR /app

# Install minimal runtime dependencies (CPU-only, no CUDA bloat)
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
      --extra-index-url https://download.pytorch.org/whl/cpu \
      torch \
      numpy pandas scikit-learn rdkit scipy pyyaml requests joblib \
      fastapi uvicorn mlflow-skinny pyarrow

COPY pyproject.toml setup.py README.md LICENSE ./
COPY src ./src
COPY configs ./configs

RUN pip install --no-cache-dir --no-deps .

# Train and register the default deterministic solubility predictor inside the image
# (in production, mount or download registry artifacts at runtime rather than baking weights)
RUN python -m chemistry_agents.mlops.pipeline \
      --config configs/pipelines/solubility.yaml \
      --seed 0 \
      --registry-dir /app/models/registry \
      --model-cards-dir /tmp/model_cards \
      --promote production

EXPOSE 8000

CMD ["uvicorn", "chemistry_agents.mlops.serve:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
