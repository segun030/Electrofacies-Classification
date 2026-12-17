# Electrofacies Classification

Reproducible K-means electrofacies clustering with a Random Forest comparison
and real-well validation.

**Primary method:** K-means clustering using GR, RHOB, and NPHI.
**Comparison method:** supervised Random Forest.

## Repository structure

```text
data/
  15_9-23_FORCE2020.csv       Real FORCE 2020 example well
  example_well_logs.csv       Synthetic demonstration data
  README.md                   Data format and provenance
docs/
  methodology.md              Methods and validation design
  RESULTS.md                  Documented real-well results
  SOURCE.md                   Data-source and license details
scripts/
  generate_synthetic_data.py
  train_model.py
  validate_multiple_real_wells.py
  validate_real_well.py
  plot_*.py
src/electrofacies/
  model.py                    KMeansElectrofaciesModel and Random Forest
tests/
  test_model.py
```

## Installation

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

## Synthetic demonstration

```bash
python scripts/generate_synthetic_data.py \
  --output data/example_well_logs.csv \
  --random-state 42

python scripts/train_model.py \
  --input data/example_well_logs.csv \
  --target facies \
  --method kmeans \
  --n-clusters 5 \
  --output-dir outputs
```

The synthetic dataset is for pipeline demonstration only. It is not
petrophysical or geological validation data.

## Real-well K-means validation

The included single-well script uses GR, RHOB, NPHI, RDEP, and PEF. The
reference lithology column is validation data only; it is not used as a
K-means input:

```bash
python scripts/validate_real_well.py \
  --input data/15_9-23_FORCE2020.csv \
  --n-clusters 8 \
  --train-fraction 0.75 \
  --output-dir outputs/real_well_validation
```

## Independent multi-well retraining

For independent-well evaluation, supply a directory containing real FORCE 2020
CSV wells. Training and test wells must be disjoint:

```bash
python scripts/validate_multiple_real_wells.py \
  --input-dir data/real_wells \
  --features GR RHOB NPHI \
  --target FORCE_2020_LITHOFACIES_LITHOLOGY \
  --test-fraction 0.25 \
  --cluster-start 5 \
  --cluster-end 12 \
  --permutations 200 \
  --output-dir outputs/multi_well_validation
```

The script retrains K-means and Random Forest on the training wells, sweeps
cluster counts, and evaluates both on held-out wells.

## Random Forest comparison

Random Forest is supervised and uses lithology labels during training:

```bash
python scripts/train_model.py \
  --input data/example_well_logs.csv \
  --target facies \
  --method both \
  --n-clusters 5 \
  --output-dir outputs
```

## Results and plots

See [`docs/RESULTS.md`](docs/RESULTS.md) for the reported real-well metrics,
limitations, and interpretation. Source and license details are in
[`docs/SOURCE.md`](docs/SOURCE.md).
