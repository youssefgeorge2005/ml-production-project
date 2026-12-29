FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_PATH=/app/models/breast_cancer_pipeline.joblib \
    SELECTED_FEATURES_PATH=/app/models/selected_features.json

WORKDIR /app

RUN pip install --no-cache-dir uv
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY production_app ./production_app

EXPOSE 8000
CMD ["uv", "run", "--no-sync", "uvicorn", "production_app.api:app", "--host", "0.0.0.0", "--port", "8000"]
