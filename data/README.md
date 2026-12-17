# Data

## Real example

`15_9-23_FORCE2020.csv` is a real sample from the FORCE 2020 Lithology
Prediction Dataset. It contains well 15/9-23, as distributed in the public
community sample repository by WMFAIZ and used as a common FORCE 2020
visualization example.

Source repository:
https://github.com/wanmuhammadfaizzaki/Well-Log-Visualization

The source repository is MIT licensed. Verify the FORCE 2020 dataset terms
before redistribution or commercial use. Record the original Kaggle dataset
license and provenance in downstream analyses.

This file is used for real-well validation. The lithology code column is a
reference label for comparison and cluster mapping; GR, RHOB, NPHI, RDEP, and
PEF are the K-means input features.

## Synthetic example

`example_well_logs.csv` is synthetic demonstration data. It is generated from
five intentionally separated electrofacies distributions and includes a small
amount of missing data. It must not be interpreted as actual petrophysical,
core-calibrated, or reservoir data.

## Example columns

| Column | Description |
| --- | --- |
| `well_id` | Synthetic well identifier |
| `depth_m` | Synthetic depth in metres |
| `gamma_ray` | Gamma-ray log |
| `bulk_density` | Bulk-density log |
| `neutron_porosity` | Neutron porosity |
| `deep_resistivity` | Deep-resistivity log |
| `photoelectric_factor` | Photoelectric factor |
| `facies` | Target facies label |

For real data, document the original source, owner, license, units, depth
reference, missing-value policy, class definitions, and train/test well
selection. Well-level or cross-validation grouping should be used when
observations from the same well could leak between splits.
