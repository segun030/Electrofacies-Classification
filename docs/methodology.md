# Methodology

## Primary method: K-means clustering

The primary workflow clusters standardized well-log measurements with K-means.
Missing log values are median-imputed and features are standardized before
clustering. The example default is five clusters, matching the five synthetic
facies.

When a reference `facies` column is available, each cluster is also assigned a
display label using the most frequent reference facies in that cluster. This
mapping supports visual comparison but does not convert K-means into a
supervised classifier.

The output `classified_wells.csv` contains `cluster_id`,
`classified_facies`, well, depth, and original log columns. It is tabular data
that can be imported into TIBCO Spotfire for cross-plotting, depth tracks,
facies-by-well maps, and interactive filtering.

## Optional supervised comparison: Random Forest

Random Forest remains available through `--method random-forest` or
`--method both`. It uses median imputation, standard scaling, stratified
splitting, and a balanced 300-tree ensemble. Random Forest metrics are reported
only for comparison and should not be described as the primary method unless
the repository workflow is changed accordingly.

## Train/test considerations

The K-means workflow clusters all supplied observations. Random Forest
evaluation uses stratified random splitting. Stratified splitting preserves
class proportions; it does not prevent leakage if samples from the same well
occur on both sides of the split. Real studies should use well-level GroupKFold
or a similar spatial/blocking strategy.

## Random Forest evaluation

The CLI reports overall accuracy, balanced accuracy, macro-precision,
macro-recall, macro-F1, a classification report, and a labeled confusion
matrix. Macro averaging gives every class equal weight and is useful when class
counts are uneven.

## Reproducibility

Set `--random-state` consistently and report the software versions and exact
feature list. Synthetic examples can demonstrate pipeline behavior but cannot
validate geological generalization. Real performance should be evaluated on
held-out wells, intervals, or geological units not used during fitting.
