# Methodology

## Baseline

The default classifier is a Random Forest with median imputation and standard
scaling. Median imputation prevents missing log values from stopping training,
but it is only a baseline. Better production workflows may estimate missing
values from depth, neighboring measurements, or within-well relationships.

The synthetic demo uses stratified random splitting. Stratified splitting
preserves class proportions; it does not prevent leakage if samples from the
same well occur on both sides of the split. Real studies should use well-level
GroupKFold or a similar spatial/blocking strategy.

## Evaluation

The CLI reports overall accuracy, balanced accuracy, macro-precision,
macro-recall, macro-F1, a classification report, and a labeled confusion
matrix. Macro averaging gives every class equal weight and is useful when class
counts are uneven.

## Reproducibility

Set `--random-state` consistently and report the software versions and exact
feature list. Synthetic examples can demonstrate pipeline behavior but cannot
validate geological generalization. Real performance should be evaluated on
held-out wells, intervals, or geological units not used during fitting.
