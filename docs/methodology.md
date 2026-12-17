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
`--method both`. It uses median imputation, standard scaling, and balanced
class weights. The number of trees, maximum depth, minimum leaf size, and
feature sampling strategy can be tuned by grid search to reduce overfitting
and improve generalization across wells.

For independent-well validation, `validate_multiple_real_wells.py` uses
`GridSearchCV` with `GroupKFold`, keeping entire wells in each cross-validation
fold. It tunes `n_estimators`, `max_depth`, `min_samples_leaf`, and
`max_features` against balanced accuracy. This matters because increasing tree
depth or decreasing leaf size can create too many leaves and memorize well-
specific patterns, while undersized ensembles or overly shallow trees can
underfit. Documenting the selected parameters makes Random Forest results
auditable and prevents use of an arbitrary 300-tree default.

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

## Real-well validation

For independent-well validation, retrain K-means on a subset of real wells and
evaluate it on wells that were not used for clustering or cluster-to-lithology
mapping:

```bash
python scripts/validate_multiple_real_wells.py \
  --input-dir data/real_wells \
  --features GR RHOB NPHI \
  --test-fraction 0.25 \
  --cluster-start 3 \
  --cluster-end 15 \
  --permutations 200
```

This is the recommended validation mode for the current repository. The
previous within-well depth holdout is not an independent-well test.
The script retrains K-means on the training wells and tests both K-means and
Random Forest on held-out wells. It sweeps cluster counts from 3 through 15
and selects the unsupervised model with the highest training-silhouette score,
while reporting held-out Adjusted Rand Score and mapped lithology accuracy.
Permuting held-out reference labels gives a p-value for cluster/reference
association.

The Random Forest is tuned with `GridSearchCV` and `GroupKFold`, so each CV
fold contains complete wells rather than randomly mixing samples from the same
well. The search covers tree count, maximum depth, minimum leaf size, and
maximum feature fraction using balanced accuracy. This tuning is important
because 300 trees or unrestricted depth can create excessive leaves and model
well-specific noise; pruning and larger leaves can improve held-out behavior.

The FORCE 2020 well 15/9-23 validation uses GR, RHOB, NPHI, RDEP, and PEF as
the log features. FORCE 2020 lithology codes are reference labels, not model
inputs. The K-means model is trained on the upper 75% of measured depth and
clusters are assigned lithology codes by majority vote in that training
interval. Prediction is then evaluated on the lower 25%.

This is a one-well, depth-ordered holdout. It is useful for detecting whether
the clustering separates log patterns in a real interval, but it is not
independent-well validation. It should not be presented as geological
deployment accuracy without additional wells.

The Random Forest comparison uses the same upper/lower depth split. It is
supervised and uses the reference lithology codes during training, unlike
K-means.
