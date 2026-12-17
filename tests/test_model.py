import numpy as np
import pandas as pd

from electrofacies import (
    DEFAULT_FEATURES,
    ElectrofaciesModel,
    KMeansElectrofaciesModel,
)


def test_model_fit_and_predict() -> None:
    rng = np.random.default_rng(7)
    rows = []
    for facies, offset in {"A": 0.0, "B": 2.0, "C": 4.0}.items():
        for _ in range(40):
            rows.append(
                {
                    "gamma_ray": rng.normal(offset, 0.5),
                    "bulk_density": rng.normal(2.5, 0.1),
                    "neutron_porosity": rng.normal(0.15, 0.02),
                    "deep_resistivity": rng.normal(20.0, 2.0),
                    "photoelectric_factor": rng.normal(3.0, 0.2),
                    "facies": facies,
                }
            )

    data = pd.DataFrame(rows)
    model = ElectrofaciesModel(n_estimators=20, random_state=7)
    model.fit(data[DEFAULT_FEATURES], data["facies"])
    predictions = model.predict(data[DEFAULT_FEATURES])

    assert predictions.shape == (120,)
    assert set(predictions).issubset({"A", "B", "C"})
    assert model.predict_proba(data[DEFAULT_FEATURES].head()).shape == (5, 3)


def test_kmeans_fit_predict_and_reference_mapping() -> None:
    rng = np.random.default_rng(11)
    frames = []
    reference = []
    for facies, offset in {"A": 0.0, "B": 2.0, "C": 4.0}.items():
        for _ in range(30):
            frames.append(
                {
                    "gamma_ray": rng.normal(offset, 0.3),
                    "bulk_density": rng.normal(2.5, 0.05),
                    "neutron_porosity": rng.normal(0.15, 0.01),
                    "deep_resistivity": rng.normal(20.0, 1.0),
                    "photoelectric_factor": rng.normal(3.0, 0.1),
                }
            )
            reference.append(facies)

    data = pd.DataFrame(frames)
    reference = pd.Series(reference)
    model = KMeansElectrofaciesModel(n_clusters=3, random_state=11)
    cluster_ids = model.fit_predict(data)
    mapped = model.map_clusters_from_labels(data, reference)

    assert cluster_ids.shape == (90,)
    assert mapped.shape == (90,)
    assert set(mapped).issubset({"A", "B", "C"})
