import argparse
from pathlib import Path

import numpy as np
import pandas as pd


FACIES = {
    "shale": (95.0, 2.35, 0.28, 8.0, 3.0),
    "mudstone": (75.0, 2.44, 0.22, 12.0, 3.2),
    "siltstone": (58.0, 2.50, 0.18, 20.0, 2.8),
    "sandstone": (38.0, 2.40, 0.16, 45.0, 2.3),
    "carbonate": (22.0, 2.65, 0.08, 90.0, 4.8),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate clearly labeled synthetic electrofacies well-log data."
    )
    parser.add_argument("--output", default="data/example_well_logs.csv")
    parser.add_argument("--samples-per-facies", type=int, default=400)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--missing-rate", type=float, default=0.02)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.samples_per_facies < 1:
        raise ValueError("--samples-per-facies must be positive")
    if not 0 <= args.missing_rate < 1:
        raise ValueError("--missing-rate must be between 0 and 1")

    rng = np.random.default_rng(args.random_state)
    rows = []
    for facies_index, (facies, means) in enumerate(FACIES.items()):
        for sample_index in range(args.samples_per_facies):
            gamma_ray, density, neutron, resistivity, pe = means
            rows.append(
                {
                    "well_id": f"demo_well_{1 + sample_index // 200}",
                    "depth_m": 1000.0
                    + facies_index * args.samples_per_facies * 0.15
                    + sample_index * 0.15,
                    "gamma_ray": rng.normal(gamma_ray, 7.0),
                    "bulk_density": rng.normal(density, 0.07),
                    "neutron_porosity": rng.normal(neutron, 0.025),
                    "deep_resistivity": rng.lognormal(
                        np.log(resistivity), 0.25
                    ),
                    "photoelectric_factor": rng.normal(pe, 0.25),
                    "facies": facies,
                }
            )

    data = pd.DataFrame(rows)
    if args.missing_rate:
        feature_columns = [
            "gamma_ray",
            "bulk_density",
            "neutron_porosity",
            "deep_resistivity",
            "photoelectric_factor",
        ]
        missing_mask = rng.random(data[feature_columns].shape) < args.missing_rate
        data.loc[:, feature_columns] = data.loc[:, feature_columns].mask(missing_mask)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(output, index=False)
    print(f"Wrote {len(data)} synthetic rows to {output}")


if __name__ == "__main__":
    main()
