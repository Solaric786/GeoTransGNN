# Verified Hatu input CSV schema

The original file `Hatu-China-5W Geochemistry Z0011.csv` was checked directly before updating the interactive explorer.

## File properties

- Encoding: **GBK**
- Raw rows: **10,946**
- Columns: **22**
- Combined coordinate column: `x       y`

## Exact column names

```text
点号
图幅号
送样号
实验室分析号
yh
x       y
Au
Ag
Sn
Pb
B
Cu
Zn
Cr
Ni
Co
Mn
As
Sb
Bi
W
Mo
```

## Paper-aligned cleaning

1. Parse the combined `x       y` field into numeric `x` and `y` coordinates.
2. Convert `Au` to numeric.
3. Remove records with unusable x, y, or Au values: **1 row removed**, leaving **10,945**.
4. Apply the paper-aligned upper Au screen `Au > 300`: **6 rows removed** (Au values 320, 419, 430, 450, 1100, and 1500).
5. Final modeling table: **10,939 records**.

The raw-data browser view uses the same coordinate parsing and Au screening logic. It does not fabricate GeoTransGNN predictions or reconstruction-error anomaly scores. Those variables are enabled only when an actual `hatu_geotransgnn_results.csv` file is loaded.
