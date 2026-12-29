import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    model_path: Path
    selected_features_path: Path
    test_size: float
    random_state: int
    log_level: str


def get_settings() -> Settings:
    model_path = Path(os.getenv("MODEL_PATH", "models/breast_cancer_pipeline.joblib"))
    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path

    selected_features_path = Path(
        os.getenv("SELECTED_FEATURES_PATH", "models/selected_features.json")
    )
    if not selected_features_path.is_absolute():
        selected_features_path = PROJECT_ROOT / selected_features_path

    settings = Settings(
        model_path=model_path,
        selected_features_path=selected_features_path,
        test_size=float(os.getenv("TEST_SIZE", "0.2")),
        random_state=int(os.getenv("RANDOM_STATE", "42")),
        log_level=os.getenv("LOG_LEVEL", "INFO"),
    )

    if not 0 < settings.test_size < 1:
        raise ValueError("TEST_SIZE must be between 0 and 1")

    return settings
