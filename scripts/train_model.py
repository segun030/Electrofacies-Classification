import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    adjusted_rand_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import silhouette_score

from electrofacies import (
    DEFAULT_FEATURES,
    ElectrofaciesModel,
    KMeansElectrofaciesModel,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run K-means electrofacies clustering or Random Forest comparison."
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
    parser.add_argument(
        "--method",
        choices=["kmeans", "random-forest", "both"],
        default="kmeans",
    )
    parser.add_argument("--n-clusters", type=int, default=5)
    parser.add_argument("--output-dir", default="outputs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = pd.read_csv(args.input)
    required = set(args.features)
    has_reference_labels = args.target in data.columns
    if args.method in {"random-forest", "both"} or has_reference_labels:
        required.add(args.target)
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
    if not 0 < args.test_size < 1:
        raise ValueError("--test-size must be greater than 0 and less than 1")
    if has_reference_labels and data[args.target].nunique() < 2:
        raise ValueError("The target must contain at least two classes")

    x = data[args.features]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    all_metrics = {"method": args.method, "random_state": args.random_state,
                   "features": args.features}

    if args.method in {"kmeans", "both"}:
        kmeans = KMeansElectrofaciesModel(
            n_clusters=args.n_clusters,
            random_state=args.random_state,
        )
        cluster_ids = kmeans.fit_predict(x)
        scaled_x = kmeans.pipeline[:-1].transform(x)
        kmeans_metrics = {
            "n_clusters": args.n_clusters,
            "silhouette_score": float(silhouette_score(scaled_x, cluster_ids)),
            "n_samples": int(len(x)),
        }

        classified = data.copy()
        classified["cluster_id"] = cluster_ids
        if has_reference_labels:
            y = data[args.target]
            mapped_labels = kmeans.map_clusters_from_labels(x, y)
            classified["classified_facies"] = mapped_labels
            kmeans_metrics["adjusted_rand_score"] = float(
                adjusted_rand_score(y, cluster_ids)
            )
            kmeans_metrics["cluster_to_reference_mapping"] = kmeans.cluster_labels_
        else:
            classified["classified_facies"] = [
                f"Cluster {cluster_id}" for cluster_id in cluster_ids
            ]

        kmeans.save(str(output_dir / "kmeans_model.joblib"))
        classified.to_csv(output_dir / "classified_wells.csv", index=False)
        all_metrics["kmeans"] = kmeans_metrics

    if args.method in {"random-forest", "both"}:
        if not has_reference_labels:
            raise ValueError(
                "Random Forest comparison requires a labeled target column."
            )
        y = data[args.target]
        x_train, x_test, y_train, y_test = train_test_split(
            x,
            y,
            test_size=args.test_size,
            random_state=args.random_state,
            stratify=y,
        )
        rf = ElectrofaciesModel(
            n_estimators=args.n_estimators,
            random_state=args.random_state,
        )
        rf.fit(x_train, y_train)
        predictions = rf.predict(x_test)
        labels = sorted(y.unique())
        rf_metrics = {
            "accuracy": float(rf.pipeline.score(x_test, y_test)),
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
        }
        rf.save(str(output_dir / "random_forest_model.joblib"))
        (output_dir / "classification_report.txt").write_text(
            classification_report(y_test, predictions, labels=labels, zero_division=0),
            encoding="utf-8",
        )
        pd.DataFrame(
            confusion_matrix(y_test, predictions, labels=labels),
            index=labels,
            columns=labels,
        ).to_csv(output_dir / "confusion_matrix.csv")
        all_metrics["random_forest"] = rf_metrics

    (output_dir / "metrics.json").write_text(
        json.dumps(all_metrics, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(all_metrics, indent=2))
    print(f"\nSaved model and evaluation artifacts to {output_dir}")


if __name__ == "__main__":
    main()
