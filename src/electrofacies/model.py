from __future__ import annotations

from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class KMeansElectrofaciesModel:
    """Primary unsupervised electrofacies clustering workflow."""

    n_clusters: int = 5
    random_state: int = 42
    n_init: int = 20
    pipeline: Pipeline = field(init=False)
    cluster_labels_: dict[int, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "clusterer",
                    KMeans(
                        n_clusters=self.n_clusters,
                        random_state=self.random_state,
                        n_init=self.n_init,
                    ),
                ),
            ]
        )

    def fit(self, x: pd.DataFrame) -> "KMeansElectrofaciesModel":
        self.pipeline.fit(x)
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict(x)

    def fit_predict(self, x: pd.DataFrame) -> np.ndarray:
        return self.pipeline.fit_predict(x)

    def map_clusters_from_labels(
        self, x: pd.DataFrame, reference_labels: pd.Series
    ) -> np.ndarray:
        cluster_ids = self.predict(x)
        mapping = {}
        for cluster_id in sorted(np.unique(cluster_ids)):
            mask = cluster_ids == cluster_id
            counts = reference_labels[mask].value_counts()
            if counts.empty:
                continue
            mapping[int(cluster_id)] = str(counts.index[0])
        self.cluster_labels_ = mapping
        return np.asarray([mapping.get(int(cluster_id), f"Cluster {cluster_id}")
                           for cluster_id in cluster_ids])

    def save(self, path: str) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str) -> "KMeansElectrofaciesModel":
        return joblib.load(path)


@dataclass
class ElectrofaciesModel:
    n_estimators: int = 300
    max_depth: int | None = None
    random_state: int = 42
    class_weight: str | dict[str, float] | None = "balanced"
    pipeline: Pipeline = field(init=False)

    def __post_init__(self) -> None:
        self.pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=self.n_estimators,
                        max_depth=self.max_depth,
                        random_state=self.random_state,
                        class_weight=self.class_weight,
                        n_jobs=-1,
                    ),
                ),
            ]
        )

    def fit(self, x: pd.DataFrame, y: pd.Series) -> "ElectrofaciesModel":
        self.pipeline.fit(x, y)
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict(x)

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict_proba(x)

    def save(self, path: str) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str) -> "ElectrofaciesModel":
        return joblib.load(path)
