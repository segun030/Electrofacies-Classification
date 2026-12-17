from __future__ import annotations

from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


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
