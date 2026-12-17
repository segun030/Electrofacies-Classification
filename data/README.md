# Data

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
