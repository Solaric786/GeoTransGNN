# Code and Data Availability

## Code
The public implementation is included in this repository in:
- `scripts/hatu_geotransgnn_onecell_v7_final.py`
- `notebooks/GeoTransGNN_Hatu_Reviewer_Ready.ipynb`

## Data
The runtime expects the raw Hatu geochemistry CSV file used in the study:
- `Hatu-China-5W Geochemistry Z0011.csv`

This repository does **not** automatically redistribute the raw dataset. Add the file locally or upload it in your execution environment and update `CSV_PATH` in the script/notebook.

Optional auxiliary files can also be supplied:
- fault traces file with `x`, `y`, and optional `line_id`
- mineral points file with `x` and `y`

## Reproducibility scope
This release reproduces the final workflow and outputs needed for reviewer-facing comparison:
- cleaned working dataset summary
- deep-model comparison
- classical C-A and S-A baselines
- MSE and SSIM summaries
- publication-style anomaly maps
- method-comparison plots/tables
