# GeoTransGNN

Reviewer-ready public implementation for **"An Unsupervised GNN-Transformer Model for Gold Geochemical Anomaly Detection"**.

This repository contains the final reproducible code used to run the Hatu gold-field case study with:
- **GeoTransGNN**
- **GNN baseline**
- **Transformer baseline**
- **Classical univariate baselines: C-A and S-A**

The implementation is designed to match the manuscript's core data story:
- primary input is the **raw Hatu geochemistry CSV**
- the working dataset is cleaned to **10,939 samples**
- the modeling input uses **Au + spatial coordinates**
- **KNN graph construction uses k = 13**
- outputs include **MSE**, **SSIM**, publication-style anomaly maps, and method-comparison plots/tables

## Repository layout

```text
GeoTransGNN/
├── README.md
├── .gitignore
├── requirements-public.txt
├── CITATION.cff
├── CODE_AND_DATA_AVAILABILITY.md
├── LICENSE_TO_BE_ADDED.md
├── .zenodo.json
├── data/
│   └── README.md
├── docs/
│   ├── reviewer_alignment.md
│   └── expected_outputs.md
├── notebooks/
│   └── GeoTransGNN_Hatu_Reviewer_Ready.ipynb
├── outputs/
│   └── README.md
└── scripts/
    ├── hatu_geotransgnn_onecell_v7_final.py
    └── hatu_geotransgnn_onecell_v7_final.txt
```

## Quick start

### 1) Create environment

```bash
pip install -r requirements-public.txt
```

### 2) Prepare input data

Upload or place the raw Hatu CSV file in your runtime or local workspace.

Expected source file:
- `Hatu-China-5W Geochemistry Z0011.csv`

The code reads the raw CSV, parses the combined coordinate field, keeps the Au-based workflow, and applies the paper-aligned cleaning rule to reach **10,939 records**.

### 3) Run

You can run either:
- `notebooks/GeoTransGNN_Hatu_Reviewer_Ready.ipynb`
- `scripts/hatu_geotransgnn_onecell_v7_final.py`

Before running, update the following variables at the top of the script:
- `CSV_PATH`
- `FAULTS_PATH` (optional)
- `MINERAL_POINTS_PATH` (optional)
- `OUTPUT_DIR`

## Main outputs

The script writes reviewer-facing outputs such as:
- `hatu_cleaned_for_geotransgnn.csv`
- `hatu_geotransgnn_results.csv`
- `model_comparison_metrics.csv`
- `all_method_comparison_metrics.csv`
- `ssim_summary.txt`
- `classical_method_summary.txt`
- `quantitative_comparison_barplots.png`
- `anomaly_map_transformer.png`
- `anomaly_map_gnn.png`
- `anomaly_map_geotransgnn.png`
- `anomaly_map_ca.png`
- `anomaly_map_sa.png`
- `au_concentration_map_publication_style.png`
- `hatu_run_summary.txt`

If optional mineral-point or fault files are supplied, the script can also write optional ROC/fault-consistency summaries.

## Notes on reproducibility

- The public code is intended to reproduce the **workflow** and **method ranking** used in the manuscript.
- Small differences in absolute metric values can still occur across environments or if input overlays differ.
- The anomaly maps do not need to be pixel-identical to manuscript figures, but they should follow the **same stated workflow**.

## Reviewer-alignment summary

This public release directly supports the main revision points:
- clearer **data treatment and workflow**
- public **source code availability**
- explicit **comparison with conventional methods** via **C-A** and **S-A**
- reproducible generation of quantitative comparison plots and anomaly maps

## Citation

Please cite both:
1. the manuscript
2. the code repository release once archived on Zenodo

See `CITATION.cff` for repository citation metadata.
