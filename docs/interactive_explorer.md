# GeoTransGNN Interactive 3D Explorer

Live browser visualization:

**https://solaric786.github.io/GeoHybridGNN/geotransgnn/**

This interactive companion visualizes the GeoTransGNN sample graph using spatial coordinates together with Au concentration, predicted Au, and reconstruction-based anomaly intensity.

## Data handling

The raw Hatu geochemical dataset is not redistributed. The public explorer therefore opens in a clearly labelled synthetic demonstration mode. Authorized users can load the workflow output `hatu_geotransgnn_results.csv` locally. CSV parsing and visualization are performed client-side in the browser; the file is not uploaded by the page.

Expected columns include:

- `x`
- `y`
- `Au` or `actual_au`
- `predicted_au_geotransgnn`
- `anomaly_score_geotransgnn`

## Scientific interpretation

- X/Y represent sample-space coordinates.
- The 3D Z axis is a user-selected analytical variable; it is not terrain elevation or a subsurface geological model.
- The displayed edges are visualization-neighbour links for the rendered subset.
- The published GeoTransGNN workflow uses the full spatial KNN graph with `k = 13`.

## Publication

**An unsupervised GNN-transformer model for gold geochemical anomaly detection**

Muhammad Atif Bilal; Yongzhi Wang; Jiangtao Tian; Kateryna Hlyniana; Yajie Feng; Muhammad Pervez Akhter; Fahad Hameed.

*Ore Geology Reviews* 196 (2026) 107432.

DOI: **10.1016/j.oregeorev.2026.107432**

Code archive DOI: **10.5281/zenodo.19860155**
