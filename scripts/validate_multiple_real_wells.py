import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    balanced_accuracy_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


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
        description="Retrain K-means on multiple real wells and hold out wells."
    )
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--file-pattern", default="*.csv")
    parser.add_argument(
        "--features",
        nargs="+",
        default=["GR", "RHOB", "NPHI"],
    )
    parser.add_argument(
        "--target",
        default="FORCE_2020_LITHOFACIES_LITHOLOGY",
    )
    parser.add_argument(
        "--n-clusters",
        type=int,
        default=None,
        help="Evaluate only this K; otherwise sweep --cluster-start through --cluster-end",
    )
    parser.add_argument("--cluster-start", type=int, default=3)
    parser.add_argument("--cluster-end", type=int, default=15)
    parser.add_argument("--n-estimators", type=int, default=None)
    parser.add_argument("--permutations", type=int, default=200)
    parser.add_argument("--test-fraction", type=float, default=0.25)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        default="outputs/multi_well_validation",
    )
    return parser


def load_well(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["well_id"] = path.stem
    depth_column = "DEPTH_MD" if "DEPTH_MD" in frame else "DEPT"
    frame["depth_m"] = pd.to_numeric(frame[depth_column], errors="coerce")
    frame = frame.dropna(subset=["depth_m"])
    return frame


def main() -> None:
    args = parse_args().parse_args()
    input_dir = Path(args.input_dir)
    paths = sorted(input_dir.glob(args.file_pattern))
    if len(paths) < 2:
        raise ValueError("At least two well CSV files are required")
    if not 0 < args.test_fraction < 1:
        raise ValueError("--test-fraction must be between 0 and 1")

    frames = []
    skipped = []
    for path in paths:
        frame = load_well(path)
        missing = set(args.features) | {args.target}
        if missing.difference(frame.columns):
            skipped.append(path.name)
            continue
        frame[args.target] = pd.to_numeric(
            frame[args.target],
            errors="coerce",
        )
        frame = frame.dropna(subset=args.features + [args.target])
        frames.append(frame)
    if len(frames) < 2:
        raise ValueError("At least two wells need all required feature and target columns")

    train_paths, test_paths = train_test_split(
        frames,
        test_size=args.test_fraction,
        random_state=args.random_state,
    )
    train = pd.concat(train_paths, ignore_index=True)
    test = pd.concat(test_paths, ignore_index=True)

    x_train = train[args.features]
    y_train = train[args.target]
    x_test = test[args.features]
    y_test = test[args.target]

    if args.n_clusters is not None:
        cluster_values = [args.n_clusters]
    else:
        if args.cluster_end < args.cluster_start:
            raise ValueError("--cluster-end must be at least --cluster-start")
        cluster_values = list(range(args.cluster_start, args.cluster_end + 1))

    sweep = []
    best = None
    rng = np.random.default_rng(args.random_state)
    silhouette_sample = min(20_000, len(train))

    for n_clusters in cluster_values:
        model = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "clusterer",
                    KMeans(
                        n_clusters=n_clusters,
                        random_state=args.random_state,
                        n_init=20,
                    ),
                ),
            ]
        )
        train_clusters = model.fit_predict(x_train)
        test_clusters = model.predict(x_test)

        cluster_to_code = {}
        for cluster_id in sorted(np.unique(train_clusters)):
            mask = train_clusters == cluster_id
            counts = y_train[mask].value_counts()
            if not counts.empty:
                cluster_to_code[int(cluster_id)] = int(counts.index[0])

        test_predicted_codes = np.asarray(
            [
                cluster_to_code.get(int(cluster_id), -1)
                for cluster_id in test_clusters
            ]
        )
        mapped = test_predicted_codes >= 0
        scaled_train = model.named_steps["scaler"].transform(
            model.named_steps["imputer"].transform(x_train)
        )
        sample_idx = rng.choice(
            len(scaled_train),
            size=silhouette_sample,
            replace=False,
        )
        train_silhouette = float(
            silhouette_score(
                scaled_train[sample_idx],
                train_clusters[sample_idx],
            )
        )
        ari = float(adjusted_rand_score(y_test, test_clusters))
        mapped_acc = float(
            accuracy_score(y_test[mapped], test_predicted_codes[mapped])
        ) if mapped.any() else None
        mapped_balanced_acc = float(
            balanced_accuracy_score(
                y_test[mapped],
                test_predicted_codes[mapped],
            )
        ) if mapped.any() else None
        result = {
            "n_clusters": n_clusters,
            "train_silhouette": train_silhouette,
            "held_out_adjusted_rand_score": ari,
            "held_out_mapped_accuracy": mapped_acc,
            "held_out_mapped_balanced_accuracy": mapped_balanced_acc,
        }
        sweep.append(result)
        if best is None or train_silhouette > best["train_silhouette"]:
            best = {
                **result,
                "model": model,
                "test_clusters": test_clusters,
                "test_predicted_codes": test_predicted_codes,
                "cluster_to_code": cluster_to_code,
            }

    test_clusters = best["test_clusters"]
    test_predicted_codes = best["test_predicted_codes"]
    cluster_to_code = best["cluster_to_code"]

    observed_ari = float(
        adjusted_rand_score(y_test, test_clusters)
    )
    rng = np.random.default_rng(args.random_state)
    permuted_ari = []
    y_values = y_test.to_numpy()
    for _ in range(args.permutations):
        permuted_ari.append(
            float(
                adjusted_rand_score(
                    rng.permutation(y_values),
                    test_clusters,
                )
            )
        )
    ari_permutation_p = float(
        (1 + sum(value >= observed_ari for value in permuted_ari))
        / (1 + args.permutations)
    )

    test["kmeans_cluster_id"] = test_clusters
    test["kmeans_predicted_lithology_code"] = test_predicted_codes
    test["kmeans_predicted_lithology"] = [
        LITHOLOGY_NAMES.get(int(code), f"Code {code}")
        if code >= 0 else "Unmapped"
        for code in test_predicted_codes
    ]
    test["reference_lithology"] = [
        LITHOLOGY_NAMES.get(int(code), f"Code {code}")
        for code in y_test
    ]

    rf_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "classifier",
                RandomForestClassifier(
                    random_state=args.random_state,
                    class_weight="balanced",
                    n_jobs=-1,
                ),
            ),
        ]
    )
    rf_search = GridSearchCV(
        rf_pipeline,
        param_grid={
            "classifier__n_estimators": [100, 300],
            "classifier__max_depth": [12, None],
            "classifier__min_samples_leaf": [1, 4],
            "classifier__max_features": ["sqrt"],
        },
        scoring="balanced_accuracy",
        cv=GroupKFold(n_splits=min(3, train["well_id"].nunique())),
        n_jobs=-1,
        refit=True,
        error_score="raise",
    )
    rf_search.fit(
        x_train,
        y_train,
        groups=train["well_id"].to_numpy(),
    )
    rf = rf_search.best_estimator_
    rf_predictions = rf.predict(x_test)
    test["random_forest_predicted_lithology_code"] = rf_predictions
    test["random_forest_predicted_lithology"] = [
        LITHOLOGY_NAMES.get(int(code), f"Code {code}")
        for code in rf_predictions
    ]

    rf_accuracy = float(accuracy_score(y_test, rf_predictions))
    rf_balanced_accuracy = float(
        balanced_accuracy_score(y_test, rf_predictions)
    )

    metrics = {
        "validation": "independent-well holdout",
        "features": args.features,
        "selected_n_clusters": best["n_clusters"],
        "cluster_selection": "highest unsupervised train silhouette in requested sweep",
        "cluster_sweep": sweep,
        "random_state": args.random_state,
        "permutations": args.permutations,
        "ari_permutation_p_value": ari_permutation_p,
        "train_wells": sorted(train["well_id"].unique().tolist()),
        "test_wells": sorted(test["well_id"].unique().tolist()),
        "skipped_wells": sorted(skipped),
        "n_train_samples": int(len(train)),
        "n_test_samples": int(len(test)),
        "held_out_adjusted_rand_score": observed_ari,
        "held_out_mapped_accuracy": best["held_out_mapped_accuracy"],
        "held_out_mapped_balanced_accuracy":
            best["held_out_mapped_balanced_accuracy"],
        "cluster_to_lithology_code": cluster_to_code,
        "random_forest": {
            "grid_search": {
                "cv": "GroupKFold",
                "n_splits": min(3, train["well_id"].nunique()),
                "scoring": "balanced_accuracy",
                "best_parameters": rf_search.best_params_,
                "best_cv_score": float(rf_search.best_score_),
            },
            "n_estimators":
                rf_search.best_params_["classifier__n_estimators"],
            "max_depth":
                rf_search.best_params_["classifier__max_depth"],
            "min_samples_leaf":
                rf_search.best_params_["classifier__min_samples_leaf"],
            "max_features":
                rf_search.best_params_["classifier__max_features"],
            "accuracy": rf_accuracy,
            "balanced_accuracy": rf_balanced_accuracy,
        },
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    test.to_csv(output_dir / "held_out_well_predictions.csv", index=False)
    joblib.dump(best["model"], output_dir / "kmeans_model.joblib")
    joblib.dump(rf, output_dir / "random_forest_model.joblib")
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metrics, indent=2))
    print(f"Saved independent-well validation to {output_dir}")


if __name__ == "__main__":
    main()
