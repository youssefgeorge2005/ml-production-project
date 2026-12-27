# ML Production Project

## 1. Project Overview

This project implements a Machine Learning classification application using the Breast Cancer Wisconsin dataset.

Assignment 01 implemented the ML workflow, including preprocessing, training, evaluation, and saving the fitted pipeline.

Assignment 02 extends the same project by exposing the saved ML pipeline through a FastAPI backend and validating requests and responses using Pydantic.

## 2. Dataset

Breast Cancer Wisconsin dataset from Scikit-learn.

- 569 samples
- 30 features
- Two target classes: malignant and benign

## 3. Model

- Logistic Regression
- StandardScaler preprocessing
- Scikit-learn Pipeline
- Saved using Joblib

## 4. Project Structure

- `notebooks/`: Experimentation notebook
- `production_app/`: Reusable Python modules
- `production_app/schemas.py`: Pydantic request and response schemas
- `production_app/api.py`: FastAPI application and endpoints
- `production_app/model_service.py`: Model loading, saving, and prediction
- `models/`: Saved model artifacts
- `run.py`: Original ML workflow entry point

## 5. Installation

Install Python 3.10 and uv.

Clone the repository and enter the project directory.

Install dependencies:

    uv sync

Create environment configuration:

    Copy-Item .env.example .env

## 6. Prepare the Saved Model

If the saved model artifact is not available, generate it using the original training workflow:

    uv run python run.py train

This command trains and saves the fitted pipeline.

The API itself does not train or refit the model.

## 7. Run the Original ML Workflow

Training:

    uv run python run.py train

Prediction:

    uv run python run.py predict

## 8. Run the FastAPI Application

Start the API server:

    uv run uvicorn production_app.api:app --reload

Open the automatic API documentation:

    http://127.0.0.1:8000/docs

Stop the server using CTRL+C.

## 9. API Endpoints

### GET /health

Checks whether the API can load the saved model.

Successful response:

    {
        "status": "healthy",
        "model_loaded": true
    }

If the model is unavailable, the endpoint returns HTTP 503.

### POST /predict

Accepts one observation containing all 30 original dataset features.

The request is validated using Pydantic before prediction.

A successful response contains:

    {
        "predicted_class": 0,
        "predicted_label": "malignant"
    }

The model uses the saved fitted preprocessing and classification pipeline.

### Validation Errors

- HTTP 422: Missing features, invalid types, or invalid numerical values.
- HTTP 503: Saved model is unavailable.
- HTTP 500: Unexpected prediction error.

## 10. API Flow

1. A client sends an HTTP/JSON request.
2. FastAPI receives the request.
3. Pydantic validates the input features.
4. The request is converted into a Pandas DataFrame.
5. The saved fitted pipeline is loaded or reused from memory.
6. The pipeline performs preprocessing and prediction.
7. FastAPI returns the predicted class and readable label as JSON.

## 11. Engineering Practices

- Reuse the original Assignment 01 project.
- Do not retrain the model inside API requests.
- Use centralized configuration.
- Use logging and controlled exception handling.
- Keep dependencies managed through uv.
- Do not commit `.venv`, `.env`, credentials, or unnecessary generated files.

## 12. Code Quality

Run Ruff:

    uv run ruff check production_app

Run Black:

    uv run black production_app

## 13. Assignment 02 Summary

Assignment 02 extends the original ML project with a validated FastAPI backend.

It introduces Pydantic schemas, model serving, health monitoring, prediction endpoints, and structured JSON responses while preserving the original fitted ML pipeline.
