# Validation results

## Independent multi-well holdout

The 11-well public well-log archive was split by well: eight wells trained the
models and three wells were held out. GR, RHOB, and NPHI were the common log
features.

| Method | Held-out result |
| --- | --- |
| K-means, 3 clusters | 49.3% mapped accuracy; ARI 0.207 |
| Random Forest, 100 tuned trees | 55.9% accuracy; 41.8% balanced accuracy |

The K-means cluster sweep tested 3–15 clusters. Three clusters had the highest
unsupervised training silhouette score. An ARI label permutation test returned
`p ≈ 0.005`.

The K-means track in the figure uses the requested **user-defined visual
interpretation**: Cluster 0 = Sand - 1, Cluster 1 = Shale - 2, and Cluster 2 =
Limestone - 3. This is a display annotation only, not the label mapping learned
from the training wells. The training-well majority mapping in the metrics file
is Cluster 0 = sandstone and Clusters 1 and 2 = shale; therefore, the displayed
interpretation should not be read as validation truth.

Held-out wells: 15/9-14, 25/11-24, and 35/11-10.

![Multi-well held-out validation](multi_well_validation.png)

## Within-well holdout

Well 15/9-23 was split by measured depth: the upper 75% trained the model and
the lower 25% was held out.

| Method | Held-out result |
| --- | --- |
| K-means, 8 clusters | 41.2% mapped accuracy |
| Random Forest, 300 trees | 47.5% accuracy |

This within-well split is not independent-well validation.

![Within-well validation](real_well_validation.png)

## Interpretation

These are benchmark results on public FORCE 2020 logs, not evidence of
production readiness. Lithology labels are reference data used for cluster
mapping and evaluation. Random Forest is supervised and should not be presented
as a replacement for independent geological validation.
