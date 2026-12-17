# Electrofacies Classification

A reproducible Python baseline for classifying electrofacies from well-log
measurements.

The included example uses synthetic well data so it can run without proprietary
logs or licensing restrictions. It is **not** a substitute for real petrophysical
validation.

## Features

- Real FORCE 2020 well-log sample and generated composite-log illustration
- K-means clustering as the primary unsupervised electrofacies method
- Optional majority-based mapping of clusters to reference facies labels
- Optional Random Forest supervised comparison
- TIBCO Spotfire-ready classified-well export
- Synthetic multi-track well-log illustrations
- Synthetic well-log dataset with five geological electrofacies
- Median or configurable imputation
- Standard scaling
- Saved model pipeline and evaluation artifacts
- Example notebook-ready tabular data format

## Repository layout

```text
data/
  example_well_logs.csv
  README.md
docs/
  methodology.md
scripts/
  generate_synthetic_data.py
  plot_well_logs.py
  train_model.py
src/electrofacies/
  features.py
  model.py
tests/
  test_model.py
pyproject.toml
```

## Installation

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

## Run the example

Generate the synthetic dataset:

```bash
python scripts/generate_synthetic_data.py \
  --output data/example_well_logs.csv \
  --samples-per-facies 400 \
  --random-state 42
```

Run the primary K-means workflow:

```bash
python scripts/train_model.py \
  --input data/example_well_logs.csv \
  --target facies \
  --method kmeans \
  --n-clusters 5 \
  --output-dir outputs
```

The command writes:

- `outputs/kmeans_model.joblib`
- `outputs/classified_wells.csv` for analysis or TIBCO Spotfire import
- `outputs/metrics.json`

Run both methods for a supervised comparison:

```bash
python scripts/train_model.py \
  --input data/example_well_logs.csv \
  --target facies \
  --method both \
  --n-clusters 5 \
  --output-dir outputs
```

Create a multi-track well-log illustration:

```bash
python scripts/plot_well_logs.py \
  --input outputs/classified_wells.csv \
  --well-id demo_well_1 \
  --classified-column classified_facies \
  --output docs/synthetic_well_log_illustration.png
```

Create the real-well composite-log illustration:

```bash
python scripts/plot_real_well_log.py \
  --input data/15_9-23_FORCE2020.csv \
  --well "15/9-23" \
  --top 2000 \
  --bottom 2300 \
  --output docs/well_log_illustration.png
```

## Real well-log data

The default feature names are:

- `gamma_ray`
- `bulk_density`
- `neutron_porosity`
- `deep_resistivity`
- `photoelectric_factor`

Real datasets may use different names or units. Supply them with `--features`,
or update `src/electrofacies/features.py`. Preserve original units and provide
data provenance, depth intervals, missing-value handling, and well-level
cross-validation decisions in `data/README.md`.