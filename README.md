# ML Production Project

## 1. Project Overview

This project implements a Machine Learning classification
application using the Breast Cancer Wisconsin dataset.

The project starts with experimentation in a Jupyter Notebook
and then refactors the workflow into reusable Python modules.

## 2. Dataset

Breast Cancer Wisconsin dataset from Scikit-learn.

- 569 samples
- 30 features
- Two target classes: malignant and benign

## 3. Model

Logistic Regression with StandardScaler preprocessing.

The preprocessing and model are combined into a
Scikit-learn Pipeline.

## 4. ML Workflow

1. Load dataset.
2. Inspect data.
3. Split into training and testing sets.
4. Preprocess data.
5. Train the model.
6. Evaluate performance.
7. Save the fitted pipeline.
8. Load the saved pipeline.
9. Predict new samples.

## 5. Project Structure

- notebooks/: experimentation notebook
- production_app/: reusable Python modules
- models/: saved model artifacts
- run.py: application entry point

## 6. Installation

Install Python 3.10 and uv.

Clone the repository and enter the project directory.

Install dependencies:

    uv sync

Create your environment configuration:

    Copy-Item .env.example .env

## 7. Run Training

    uv run python run.py train

## 8. Run Prediction

    uv run python run.py predict

Training saves the fitted pipeline.
Prediction loads the saved pipeline without retraining.

## 9. Code Quality

    uv run ruff check .
    uv run black .
    uv run pre-commit run --all-files

## 10. Evaluation

Evaluation metrics are displayed in the training logs.
Run the training workflow to reproduce the results.
