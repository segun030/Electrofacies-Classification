import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    balanced_accuracy_score,
    confusion_matrix,
)
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier


LITHOLOGY_NAMES = {
    30000: "Sandstone",
    65030: "Sandstone/Shale",
    65000: "Shale",
    80000: "Marl",
    74000: "Dolomite",
    70000: "Limestone",
    70032: "Chalk",
    88000: "Halite",
    86000: "Anhydrite",
    99000: "Tuff",
    90000: "Coal",
    93000: "Basement",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate K-means and Random Forest on real FORCE 2020 well logs."
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--target", default="FORCE_2020_LITHOFACIES_LITHOLOGY")
    parser.add_argument(
        "--features",
        nargs="+",
        default=["GR", "RHOB", "NPHI", "RDEP", "PEF"],
    )
    parser.add_argument("--n-clusters", type=int, default=8)
    parser.add_argument("--train-fraction", type=float, default=0.75)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--output-dir", default="outputs/real_well_validation")
    return parser


def main() -> None:
    args = parse_args().parse_args()
    data = pd.read_csv(args.input)
    required = set(args.features) | {args.target, "DEPTH_MD"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
    if not 0 < args.train_fraction < 1:
        raise ValueError("--train-fraction must be between 0 and 1")

    data = data.sort_values("DEPTH_MD").reset_index(drop=True)
    x = data[args.features]
    y = data[args.target]
    split = int(len(data) * args.train_fraction)
    x_train, x_test = x.iloc[:split], x.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    kmeans = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "clusterer",
                KMeans(
                    n_clusters=args.n_clusters,
                    random_state=args.random_state,
                    n_init=20,
                ),
            ),
        ]
    )
    train_clusters = kmeans.fit_predict(x_train)
    test_clusters = kmeans.named_steps["clusterer"].predict(
        kmeans.named_steps["scaler"].transform(
            kmeans.named_steps["imputer"].transform(x_test)
        )
    )

    cluster_to_code = {}
    for cluster_id in sorted(np.unique(train_clusters)):
        mask = train_clusters == cluster_id
        counts = y_train[mask].value_counts()
        if not counts.empty:
            cluster_to_code[int(cluster_id)] = int(counts.index[0])

    test_predicted_codes = np.asarray(
        [cluster_to_code.get(int(cluster_id), -1) for cluster_id in test_clusters]
    )
    valid = test_predicted_codes >= 0

    kmeans_metrics = {
        "n_train": int(len(x_train)),
        "n_test": int(len(x_test)),
        "n_clusters": args.n_clusters,
        "train_depth_min_m": float(data["DEPTH_MD"].iloc[:split].min()),
        "train_depth_max_m": float(data["DEPTH_MD"].iloc[:split].max()),
        "test_depth_min_m": float(data["DEPTH_MD"].iloc[split:].min()),
        "test_depth_max_m": float(data["DEPTH_MD"].iloc[split:].max()),
        "adjusted_rand_score": float(
            adjusted_rand_score(y_test, test_clusters)
        ),
        "mapped_accuracy": float(
            accuracy_score(y_test[valid], test_predicted_codes[valid])
        ) if valid.any() else None,
        "mapped_balanced_accuracy": float(
            balanced_accuracy_score(
                y_test[valid], test_predicted_codes[valid]
            )
        ) if valid.any() else None,
        "cluster_to_lithology_code": cluster_to_code,
        "validation": "depth-ordered holdout within one real well",
    }

    rf = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    random_state=args.random_state,
                    class_weight="balanced",
                    n_jobs=-1,
                ),
            ),
        ]
    )
    rf.fit(x_train, y_train)
    rf_predictions = rf.predict(x_test)
    rf_metrics = {
        "accuracy": float(accuracy_score(y_test, rf_predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_test, rf_predictions)
        ),
    }

    all_test_codes = y_test.to_numpy()
    test_frame = data.iloc[split:].copy()
    test_frame["kmeans_cluster_id"] = test_clusters
    test_frame["kmeans_predicted_lithology_code"] = test_predicted_codes
    test_frame["kmeans_predicted_lithology"] = [
        LITHOLOGY_NAMES.get(int(code), f"Code {code}")
        if code >= 0 else "Unmapped"
        for code in test_predicted_codes
    ]
    test_frame["random_forest_predicted_lithology_code"] = rf_predictions
    test_frame["random_forest_predicted_lithology"] = [
        LITHOLOGY_NAMES.get(int(code), f"Code {code}")
        for code in rf_predictions
    ]

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    test_frame.to_csv(output / "real_well_predictions.csv", index=False)
    (output / "metrics.json").write_text(
        json.dumps(
            {
                "kmeans": kmeans_metrics,
                "random_forest": rf_metrics,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    labels = sorted(set(y_test) | set(test_predicted_codes))
    pd.DataFrame(
        confusion_matrix(all_test_codes, test_predicted_codes, labels=labels),
        index=[LITHOLOGY_NAMES.get(int(label), str(label)) for label in labels],
        columns=[LITHOLOGY_NAMES.get(int(label), str(label)) for label in labels],
    ).to_csv(output / "kmeans_confusion_matrix.csv")

    print(json.dumps({"kmeans": kmeans_metrics, "random_forest": rf_metrics}, indent=2))
    print(f"Saved validation artifacts to {output}")


if __name__ == "__main__":
    main()
