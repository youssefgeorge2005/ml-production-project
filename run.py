import argparse

from production_app.config import get_settings
from production_app.data import load_data
from production_app.logging_config import setup_logging
from production_app.main import (
    predict_workflow,
    train_workflow,
)


def main() -> None:
    settings = get_settings()

    setup_logging(settings.log_level)

    parser = argparse.ArgumentParser(description="ML Production Application")

    parser.add_argument(
        "command",
        choices=["train", "predict"],
        help="Choose training or prediction",
    )

    args = parser.parse_args()

    if args.command == "train":
        train_workflow()

    elif args.command == "predict":
        X, y = load_data()

        sample = X.iloc[[0]]

        prediction = predict_workflow(sample)

        print("Predicted class:", int(prediction[0]))
        print("Actual class:", int(y.iloc[0]))


if __name__ == "__main__":
    main()
