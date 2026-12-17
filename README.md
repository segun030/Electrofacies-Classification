# Electrofacies Classification

A reproducible Python baseline for classifying electrofacies from well-log
measurements.

The included example uses synthetic well data so it can run without proprietary
logs or licensing restrictions. It is **not** a substitute for real petrophysical
validation.

## Features

- Synthetic well-log dataset with five geological electrofacies
- Stratified train/test splitting
- Median or configurable imputation
- Standard scaling
- Random Forest classification
- Accuracy, balanced accuracy, macro-precision, macro-recall, macro-F1,
  confusion matrix, and classification report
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

Train and evaluate the model:

```bash
python scripts/train_model.py \
  --input data/example_well_logs.csv \
  --target facies \
  --output-dir outputs
```

The command writes:

- `outputs/model.joblib`
- `outputs/metrics.json`
- `outputs/classification_report.txt`
- `outputs/confusion_matrix.csv`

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