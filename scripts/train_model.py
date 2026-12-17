import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from electrofacies import DEFAULT_FEATURES, ElectrofaciesModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate an electrofacies classifier."
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--target", default="facies")
    parser.add_argument(
        "--features",
        nargs="+",
        default=DEFAULT_FEATURES,
        help="Feature columns; defaults to the package's synthetic-well feature set",
    )
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--output-dir", default="outputs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = pd.read_csv(args.input)
    required = set(args.features) | {args.target}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
    if not 0 < args.test_size < 1:
        raise ValueError("--test-size must be greater than 0 and less than 1")
    if data[args.target].nunique() < 2:
        raise ValueError("The target must contain at least two classes")

    x = data[args.features]
    y = data[args.target]
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=y,
    )

    model = ElectrofaciesModel(
        n_estimators=args.n_estimators,
        random_state=args.random_state,
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    labels = sorted(y.unique())

    metrics = {
        "accuracy": float(model.pipeline.score(x_test, y_test)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_test, predictions)
        ),
        "macro_precision": float(
            precision_score(y_test, predictions, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_test, predictions, average="macro", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(y_test, predictions, average="macro", zero_division=0)
        ),
        "n_train": int(len(x_train)),
        "n_test": int(len(x_test)),
        "random_state": args.random_state,
        "target": args.target,
        "features": args.features,
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save(str(output_dir / "model.joblib"))
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n",
        encoding="utf-8",
    )
    report = classification_report(
        y_test,
        predictions,
        labels=labels,
        zero_division=0,
    )
    (output_dir / "classification_report.txt").write_text(
        report,
        encoding="utf-8",
    )
    matrix = confusion_matrix(y_test, predictions, labels=labels)
    pd.DataFrame(matrix, index=labels, columns=labels).to_csv(
        output_dir / "confusion_matrix.csv"
    )

    print(json.dumps(metrics, indent=2))
    print(f"\nSaved model and evaluation artifacts to {output_dir}")


if __name__ == "__main__":
    main()
