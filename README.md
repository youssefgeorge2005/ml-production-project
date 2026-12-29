# ML Production Project

## 1. Project overview

This repository extends the same Breast Cancer Wisconsin ML project through three assignments:

- **Task 01:** dataset exploration, preprocessing, Logistic Regression training, and evaluation.
- **Task 02:** modular training/prediction workflows and a Pydantic-validated FastAPI service.
- **Task 03:** ANOVA Filter feature selection, a reduced-feature model, a Streamlit HTTP client, Docker packaging, and pytest coverage.

This is an educational ML project, not a clinically validated diagnostic tool.

## 2. Dataset and model

- Scikit-learn Breast Cancer Wisconsin dataset: 569 samples and 30 original features.
- Classifier: Logistic Regression.
- Preprocessing: StandardScaler inside a scikit-learn Pipeline.
- The final serving pipeline is trained with 10 selected features.

### Selected feature names (API order)

1. `mean radius`
2. `mean perimeter`
3. `mean area`
4. `mean concavity`
5. `mean concave points`
6. `worst radius`
7. `worst perimeter`
8. `worst area`
9. `worst concavity`
10. `worst concave points`

The ordered list is saved in `models/selected_features.json` alongside the fitted model artifact.

## 3. Feature-selection research

| Family | How it works | Example | Strength | Limitation |
|---|---|---|---|---|
| Filter | Scores features using statistics without repeatedly fitting the final predictor. | ANOVA F-test / SelectKBest | Fast, simple, model-independent. | May miss interactions between features. |
| Wrapper | Searches feature subsets by fitting/evaluating a model. | RFE / RFECV | Considers model performance. | More computationally expensive and can overfit the selection process. |
| Embedded | Selects features during model fitting. | L1 regularization / tree importance | Selection is integrated with model learning. | Depends on estimator and its assumptions. |

**Implemented method:** Filter selection with `SelectKBest(score_func=f_classif, k=10)`. It is suitable for this introductory project because it is understandable, computationally light, and works with the existing classification workflow.

**Leakage prevention:** the dataset is split first. The selector is fitted only on `X_train` and `y_train`. The test set is used only for final evaluation. The selected columns are then used to fit a fresh StandardScaler + Logistic Regression pipeline.

## 4. Baseline and selected-model comparison

The following values were measured by the implemented training workflow using the same stratified 80/20 split (random state 42):

| Metric | Baseline (30 features) | Selected (10 features) |
|---|---:|---:|
| Accuracy | 0.9825 | 0.9474 |
| Macro precision | 0.9812 | 0.9403 |
| Macro recall | 0.9812 | 0.9484 |
| Macro F1 | 0.9812 | 0.9440 |

- Baseline confusion matrix: `[[41, 1], [1, 71]]`
- Selected-model confusion matrix: `[[40, 2], [4, 68]]`

The selected model reduces the number of required inputs by 66.7% (30 to 10), but the measured metrics are lower. This is an explicit simplicity/performance trade-off; feature reduction is not claimed to improve predictive accuracy. Both results are calculated on the same held-out test split.

## 5. Installation

Requirements: Python 3.10+ and `uv`.

```powershell
uv lock
uv sync
Copy-Item .env.example .env
```

## 6. Train and use the CLI

Train/evaluate both baseline and selected models, then save the selected pipeline and feature list:

```powershell
uv run python run.py train
```

Run inference using the saved artifact (no retraining):

```powershell
uv run python run.py predict
```

Training creates:

- `models/breast_cancer_pipeline.joblib`
- `models/selected_features.json`

These generated artifacts are intentionally not committed. Generate them before starting the API or building/running the Dockerized service.

## 7. FastAPI

```powershell
uv run uvicorn production_app.api:app --reload
```

Docs: <http://127.0.0.1:8000/docs>

### `GET /health`

Returns HTTP 200 when both the saved model and its ordered feature list are available and match the API schema. Otherwise returns HTTP 503.

### `POST /predict`

The JSON body must contain exactly the ten selected feature names listed above. Missing, extra, non-numeric, negative, NaN, and infinite values are rejected by Pydantic with HTTP 422.

Example body:

```json
{
  "mean radius": 17.99,
  "mean perimeter": 122.8,
  "mean area": 1001.0,
  "mean concavity": 0.3001,
  "mean concave points": 0.1471,
  "worst radius": 25.38,
  "worst perimeter": 184.6,
  "worst area": 2019.0,
  "worst concavity": 0.7119,
  "worst concave points": 0.2654
}
```

Success response:

```json
{"predicted_class": 0, "predicted_label": "malignant"}
```

Errors: 422 invalid request, 503 unavailable model/artifact, 500 unexpected prediction failure.

## 8. Streamlit client

Start FastAPI in one terminal, then run in another:

```powershell
uv run streamlit run streamlit_app.py
```

The UI sends an HTTP request to FastAPI. It does not load or train the model. Configure the service URL with `API_URL` in `.env` (default `http://127.0.0.1:8000`). If Streamlit runs on the host while API runs in Docker with port 8000 published, the same default URL works.

## 9. Docker (FastAPI backend only)

First generate the ignored model artifacts locally:

```powershell
uv run python run.py train
```

Build the image:

```powershell
docker build -t breast-cancer-api .
```

Run the API and mount the locally generated artifacts into the container:

```powershell
docker run --name breast-cancer-api -p 8000:8000 -v "${PWD}/models:/app/models:ro" breast-cancer-api
```

Check health:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

Send a valid prediction using the JSON example above (use the included `examples/predict_request.json`):

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/predict -Method Post -ContentType "application/json" -InFile .\examples\predict_request.json
```

Stop and remove the container:

```powershell
docker stop breast-cancer-api
docker rm breast-cancer-api
```

The Docker image contains the application and dependencies, not the generated model files. The read-only volume mount supplies the model and feature metadata. This keeps model generation reproducible and avoids requiring model artifacts in Git.

## 10. Tests and code quality

```powershell
uv run pytest
uv run ruff check production_app tests streamlit_app.py run.py
uv run black --check production_app tests streamlit_app.py run.py
uv run pre-commit run --all-files
```

Tests cover saved-model loading/inference, feature selection, API health, valid predictions, invalid payloads, and missing-model behavior. API tests use FastAPI's in-process TestClient and do not require a running external server.

## 11. Git submission

Commit source code, tests, Docker files, dependency files, notebook/research documentation, and README. Do not commit `.env`, `.venv`, or generated model artifacts. Push to the existing Task 01/02 GitHub repository.
