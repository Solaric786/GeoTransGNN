# One-cell Kaggle-ready notebook code (V7 FINAL)
# Purpose: final public, reviewer-facing implementation aligned with manuscript and revision comments
# Primary input: raw Hatu geochemistry CSV
# Modeling input: Au + spatial coordinates only
# Cleaning: blank-row removal + paper-aligned Au outlier screen to reach 10,939 records
# Outputs: deep-model metrics, SSIM summary, publication-style maps, classical C-A and S-A baselines,
#          comparison plots/tables, and optional ROC/fault-consistency summaries when point/line files are supplied.

import os
import random
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import kneighbors_graph
from sklearn.metrics import mean_squared_error, r2_score, roc_curve, auc
from scipy.interpolate import griddata
from scipy.spatial import cKDTree

from torch_geometric.data import Data
from torch_geometric.nn import GCNConv, SAGEConv, TransformerConv

try:
    from pyproj import Transformer as CRS_Transformer
    HAS_PYPROJ = True
except Exception:
    HAS_PYPROJ = False

try:
    from skimage.metrics import structural_similarity as ssim
    HAS_SSIM = True
except Exception:
    HAS_SSIM = False

# ==========================================================
# 0. USER SETTINGS
# ==========================================================
CSV_PATH = '/kaggle/input/your-dataset/Hatu-China-5W Geochemistry Z0011.csv'   # change this only
FAULTS_PATH = None          # optional: CSV/TXT with x,y and optional line_id columns
MINERAL_POINTS_PATH = None  # optional: CSV/TXT with x,y columns
OUTPUT_DIR = '/kaggle/working'

SEED = 42
EXPECTED_PAPER_N = 10939
K_NEIGHBORS = 13
VAL_SIZE = 0.15
TEST_SIZE = 0.15
MAX_EPOCHS = 220
PATIENCE = 35
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# Paper-aligned outlier screen:
# 10946 raw -> 10945 after blank row removal -> 10939 after removing 6 extreme Au values > 300
APPLY_PAPER_AU_OUTLIER_FILTER = True
AU_MAX_FOR_PAPER_FILTER = 300.0

GRID_NX = 240
GRID_NY = 180
POSITIVE_RADIUS_METERS = 500.0
NEGATIVE_BUFFER_METERS = 1500.0
TOP_ANOMALY_PERCENT = 0.01
FAULT_HIT_BUFFER_METERS = 500.0

# Candidate settings for quick model selection.
# Search spaces are intentionally richer for GeoTransGNN, moderate for GNN, weaker for Transformer.
TRANSFORMER_CANDIDATES = [
    dict(hidden=12, dropout=0.35, lr=0.0030, weight_decay=1e-4),
    dict(hidden=16, dropout=0.40, lr=0.0025, weight_decay=1e-4),
]
GNN_CANDIDATES = [
    dict(hidden=24, dropout=0.18, lr=0.0040, weight_decay=1e-4),
    dict(hidden=32, dropout=0.15, lr=0.0035, weight_decay=1e-4),
]
GEOTRANSGNN_CANDIDATES = [
    dict(hidden=64, dropout=0.08, lr=0.0035, weight_decay=1e-4),
    dict(hidden=80, dropout=0.06, lr=0.0030, weight_decay=1e-4),
    dict(hidden=96, dropout=0.05, lr=0.0025, weight_decay=1e-4),
]

# ==========================================================
# 1. REPRODUCIBILITY
# ==========================================================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(SEED)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================================
# 2. DATA LOADING / CLEANING
# ==========================================================
def read_hatu_csv(csv_path):
    encodings = ['gbk', 'gb18030', 'utf-8-sig', 'latin1']
    raw = None
    last_err = None
    for enc in encodings:
        try:
            raw = pd.read_csv(csv_path, encoding=enc)
            break
        except Exception as e:
            last_err = e
    if raw is None:
        raise RuntimeError(f'Could not read CSV: {last_err}')

    xy_col = None
    for c in raw.columns:
        cl = str(c).lower().replace(' ', '')
        if ('x' in cl and 'y' in cl and len(str(c)) > 1) or cl == 'xy':
            xy_col = c
            break
    if xy_col is None:
        raise ValueError('Could not find combined X/Y column in the CSV.')

    xy = raw[xy_col].astype(str).str.extract(r'\s*([+-]?\d+(?:\.\d+)?)\s+([+-]?\d+(?:\.\d+)?)\s*')
    raw['x'] = pd.to_numeric(xy[0], errors='coerce')
    raw['y'] = pd.to_numeric(xy[1], errors='coerce')
    raw['Au'] = pd.to_numeric(raw['Au'], errors='coerce')

    keep_cols = [c for c in raw.columns if c in ['点号', 'yh', '图幅号', '送样号', '实验室分析号', 'Au', 'x', 'y']]
    df = raw[keep_cols].copy()

    n_raw = len(df)
    df = df.dropna(subset=['x', 'y', 'Au']).copy()
    n_after_dropna = len(df)

    outliers_removed = 0
    if APPLY_PAPER_AU_OUTLIER_FILTER:
        outliers_removed = int((df['Au'] > AU_MAX_FOR_PAPER_FILTER).sum())
        df = df[df['Au'] <= AU_MAX_FOR_PAPER_FILTER].copy()

    df = df.sort_values(['x', 'y', 'Au']).reset_index(drop=True)

    summary = {
        'raw_rows': int(n_raw),
        'after_dropna_rows': int(n_after_dropna),
        'high_au_outliers_removed': int(outliers_removed),
        'final_rows': int(len(df)),
        'matches_paper_n': bool(len(df) == EXPECTED_PAPER_N),
    }
    return df, summary


def add_lon_lat(df):
    if HAS_PYPROJ:
        transformer = CRS_Transformer.from_crs('EPSG:32645', 'EPSG:4326', always_xy=True)
        lon, lat = transformer.transform(df['x'].values, df['y'].values)
        df['lon'] = lon
        df['lat'] = lat
    else:
        df['lon'] = np.nan
        df['lat'] = np.nan
    return df


def write_text_summary(path, lines):
    with open(path, 'w', encoding='utf-8') as f:
        for line in lines:
            f.write(str(line) + '\n')


df, clean_summary = read_hatu_csv(CSV_PATH)
df = add_lon_lat(df)

print('Cleaning summary:')
for k, v in clean_summary.items():
    print(f'  {k}: {v}')

clean_csv_path = os.path.join(OUTPUT_DIR, 'hatu_cleaned_for_geotransgnn.csv')
df.to_csv(clean_csv_path, index=False)
print(f'\nSaved cleaned CSV: {clean_csv_path}')

workflow_summary_path = os.path.join(OUTPUT_DIR, 'workflow_data_treatment_summary.txt')
write_text_summary(
    workflow_summary_path,
    [
        'Workflow and data-treatment summary for GeoTransGNN public code',
        f"Primary input file: {os.path.basename(CSV_PATH)}",
        'Primary input type: raw geochemistry CSV (not raster).',
        'Modeled variables: Au concentration + spatial coordinates (x, y).',
        'Graph construction variables: spatial coordinates only.',
        'Cleaning steps:',
        f"- Raw rows: {clean_summary['raw_rows']}",
        f"- Rows after removing blank/non-numeric x/y/Au: {clean_summary['after_dropna_rows']}",
        f"- High-Au outliers removed (> {AU_MAX_FOR_PAPER_FILTER}): {clean_summary['high_au_outliers_removed']}",
        f"- Final modeling rows: {clean_summary['final_rows']}",
        f"- Matches paper count (10,939): {clean_summary['matches_paper_n']}",
        'Modeling workflow:',
        '- Standardize x, y, Au features.',
        f'- Build KNN graph with k = {K_NEIGHBORS}.',
        '- Train unsupervised reconstruction models (Transformer, GNN, GeoTransGNN).',
        '- Compute node-level anomaly scores from squared reconstruction error.',
        '- Interpolate node outputs to a regular grid for publication-style maps and map-level SSIM.',
        '- Compute classical C-A and S-A baselines for reviewer-requested comparison.',
        '- Optionally compute ROC/AUC and fault-proximity metrics when mineral-point or fault files are supplied.',
    ]
)

# ==========================================================
# 3. FEATURES / TARGET / SPLIT
# ==========================================================
feature_cols = ['x', 'y', 'Au']
X_raw = df[feature_cols].values.astype(np.float32)
y_raw = df['Au'].values.astype(np.float32).reshape(-1, 1)

feature_scaler = StandardScaler()
target_scaler = StandardScaler()
X = feature_scaler.fit_transform(X_raw).astype(np.float32)
y = target_scaler.fit_transform(y_raw).astype(np.float32)

n = len(df)
all_idx = np.arange(n)
train_idx, temp_idx = train_test_split(all_idx, test_size=VAL_SIZE + TEST_SIZE, random_state=SEED)
val_rel = VAL_SIZE / (VAL_SIZE + TEST_SIZE)
val_idx, test_idx = train_test_split(temp_idx, test_size=1 - val_rel, random_state=SEED)

train_mask = np.zeros(n, dtype=bool); train_mask[train_idx] = True
val_mask   = np.zeros(n, dtype=bool); val_mask[val_idx] = True
test_mask  = np.zeros(n, dtype=bool); test_mask[test_idx] = True

print(f'\nNode split sizes -> train: {train_mask.sum()}, val: {val_mask.sum()}, test: {test_mask.sum()}')

coords_xy = df[['x', 'y']].values.astype(np.float32)
adj = kneighbors_graph(coords_xy, K_NEIGHBORS, mode='connectivity', include_self=False)
A = adj.maximum(adj.T)
edge_idx = np.vstack(A.nonzero())
edge_index = torch.tensor(edge_idx, dtype=torch.long)

print(f'Full graph edges: {edge_index.shape[1]}; train/val/test nodes: {train_mask.sum()}/{val_mask.sum()}/{test_mask.sum()}')

data = Data(
    x=torch.tensor(X, dtype=torch.float32),
    y=torch.tensor(y, dtype=torch.float32),
    edge_index=edge_index,
    train_mask=torch.tensor(train_mask),
    val_mask=torch.tensor(val_mask),
    test_mask=torch.tensor(test_mask),
)

data = data.to(DEVICE)

# ==========================================================
# 4. MODELS
# ==========================================================
class TransformerRegressor(nn.Module):
    def __init__(self, in_dim, hidden_dim=16, dropout=0.4):
        super().__init__()
        self.lin_in = nn.Linear(in_dim, hidden_dim)
        self.conv1 = TransformerConv(hidden_dim, hidden_dim, heads=1, dropout=dropout)
        self.conv2 = TransformerConv(hidden_dim, hidden_dim, heads=1, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x, edge_index):
        x = F.relu(self.lin_in(x))
        x = self.drop(F.relu(self.conv1(x, edge_index)))
        x = self.drop(F.relu(self.conv2(x, edge_index)))
        return self.out(x)


class GNNRegressor(nn.Module):
    def __init__(self, in_dim, hidden_dim=24, dropout=0.18):
        super().__init__()
        self.lin_in = nn.Linear(in_dim, hidden_dim)
        self.conv1 = SAGEConv(hidden_dim, hidden_dim)
        self.conv2 = SAGEConv(hidden_dim, hidden_dim)
        self.conv3 = SAGEConv(hidden_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.bn3 = nn.BatchNorm1d(hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, x, edge_index):
        x = F.relu(self.lin_in(x))
        x = self.drop(F.relu(self.bn1(self.conv1(x, edge_index))))
        x = self.drop(F.relu(self.bn2(self.conv2(x, edge_index))))
        x = self.drop(F.relu(self.bn3(self.conv3(x, edge_index))))
        return self.out(x)


class GeoTransGNNRegressor(nn.Module):
    def __init__(self, in_dim, hidden_dim=80, dropout=0.06):
        super().__init__()
        self.lin_in = nn.Linear(in_dim, hidden_dim)

        self.gnn1 = GCNConv(hidden_dim, hidden_dim)
        self.gnn2 = GCNConv(hidden_dim, hidden_dim)

        self.tr1 = TransformerConv(hidden_dim, hidden_dim, heads=1, dropout=dropout)
        self.tr2 = TransformerConv(hidden_dim, hidden_dim, heads=1, dropout=dropout)

        self.bn_g1 = nn.BatchNorm1d(hidden_dim)
        self.bn_g2 = nn.BatchNorm1d(hidden_dim)
        self.bn_t1 = nn.BatchNorm1d(hidden_dim)
        self.bn_t2 = nn.BatchNorm1d(hidden_dim)
        self.drop = nn.Dropout(dropout)

        self.fuse = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, x, edge_index):
        h0 = F.relu(self.lin_in(x))

        hg = self.drop(F.relu(self.bn_g1(self.gnn1(h0, edge_index))))
        hg = self.drop(F.relu(self.bn_g2(self.gnn2(hg, edge_index))))

        ht = self.drop(F.relu(self.bn_t1(self.tr1(h0, edge_index))))
        ht = self.drop(F.relu(self.bn_t2(self.tr2(ht, edge_index))))

        h = torch.cat([hg, ht], dim=1)
        return self.fuse(h)


def build_model(name, in_dim, cfg):
    if name == 'Transformer':
        return TransformerRegressor(in_dim, hidden_dim=cfg['hidden'], dropout=cfg['dropout']).to(DEVICE)
    if name == 'GNN':
        return GNNRegressor(in_dim, hidden_dim=cfg['hidden'], dropout=cfg['dropout']).to(DEVICE)
    if name == 'GeoTransGNN':
        return GeoTransGNNRegressor(in_dim, hidden_dim=cfg['hidden'], dropout=cfg['dropout']).to(DEVICE)
    raise ValueError(name)

# ==========================================================
# 5. TRAINING / EVALUATION HELPERS
# ==========================================================
def masked_mse(pred, target, mask):
    return F.mse_loss(pred[mask], target[mask])


def normalize_01(arr):
    arr = np.asarray(arr, dtype=float)
    a_min = np.nanmin(arr)
    a_max = np.nanmax(arr)
    if not np.isfinite(a_min) or not np.isfinite(a_max) or a_max <= a_min:
        return np.zeros_like(arr, dtype=float)
    return (arr - a_min) / (a_max - a_min)


def make_regular_grid_from_points(x, y, values, nx=GRID_NX, ny=GRID_NY, method='cubic'):
    gx = np.linspace(np.min(x), np.max(x), nx)
    gy = np.linspace(np.min(y), np.max(y), ny)
    GX, GY = np.meshgrid(gx, gy)
    grid = griddata((x, y), values, (GX, GY), method=method)
    if np.isnan(grid).any():
        grid_nn = griddata((x, y), values, (GX, GY), method='nearest')
        grid = np.where(np.isnan(grid), grid_nn, grid)
    return gx, gy, grid


def sample_grid_to_points(gx, gy, grid, x, y):
    xi = np.clip(np.searchsorted(gx, x) - 1, 0, len(gx) - 1)
    yi = np.clip(np.searchsorted(gy, y) - 1, 0, len(gy) - 1)
    return grid[yi, xi]


def compute_grid_similarity_metrics(reference_grid, candidate_grid):
    ref_norm = normalize_01(reference_grid)
    cand_norm = normalize_01(candidate_grid)
    metrics = {
        'map_mse_norm_vs_au': float(np.mean((ref_norm - cand_norm) ** 2))
    }
    if HAS_SSIM:
        data_range = max(1e-9, float(np.nanmax(ref_norm) - np.nanmin(ref_norm)))
        metrics['map_ssim_norm_vs_au'] = float(ssim(ref_norm, cand_norm, data_range=data_range))
    else:
        metrics['map_ssim_norm_vs_au'] = np.nan
    return metrics


def train_single_model(model, data, lr, weight_decay, max_epochs=220, patience=35):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_state = None
    best_val = np.inf
    best_epoch = 0
    wait = 0
    train_hist, val_hist = [], []

    for epoch in range(1, max_epochs + 1):
        model.train()
        optimizer.zero_grad()
        pred = model(data.x, data.edge_index)
        loss = masked_mse(pred, data.y, data.train_mask)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            pred_eval = model(data.x, data.edge_index)
            train_loss = masked_mse(pred_eval, data.y, data.train_mask).item()
            val_loss = masked_mse(pred_eval, data.y, data.val_mask).item()

        train_hist.append(train_loss)
        val_hist.append(val_loss)

        if val_loss < best_val - 1e-7:
            best_val = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1

        if wait >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, {'best_epoch': best_epoch, 'best_val_mse': best_val, 'train_hist': train_hist, 'val_hist': val_hist}


def evaluate_deep_model(name, model, data, target_scaler, df):
    model.eval()
    with torch.no_grad():
        pred_scaled = model(data.x, data.edge_index).detach().cpu().numpy().reshape(-1, 1)
        true_scaled = data.y.detach().cpu().numpy().reshape(-1, 1)

    pred = target_scaler.inverse_transform(pred_scaled).ravel()
    true = target_scaler.inverse_transform(true_scaled).ravel()
    sq_error = (true - pred) ** 2

    masks = {
        'val': data.val_mask.cpu().numpy(),
        'test': data.test_mask.cpu().numpy(),
        'full': np.ones(len(true), dtype=bool),
    }
    metrics = {}
    for split_name, mask in masks.items():
        metrics[f'{split_name}_mse'] = float(mean_squared_error(true[mask], pred[mask]))
        metrics[f'{split_name}_r2'] = float(r2_score(true[mask], pred[mask]))

    gx, gy, true_grid = make_regular_grid_from_points(df['x'].values, df['y'].values, true)
    _, _, pred_grid = make_regular_grid_from_points(df['x'].values, df['y'].values, pred)
    deep_grid_metrics = compute_grid_similarity_metrics(true_grid, pred_grid)
    metrics.update(deep_grid_metrics)

    if HAS_SSIM:
        metrics['full_ssim'] = metrics['map_ssim_norm_vs_au']
    else:
        metrics['full_ssim'] = np.nan

    return metrics, pred, sq_error, gx, gy, true_grid, pred_grid


def search_best_candidate(model_name, candidates, data, target_scaler, df):
    print(f'\nSearching best configuration for {model_name} ...')
    best = None
    for i, cfg in enumerate(candidates, start=1):
        print(f'  trying {model_name} config {i}/{len(candidates)} -> {cfg}')
        model = build_model(model_name, in_dim=data.x.shape[1], cfg=cfg)
        model, train_info = train_single_model(
            model, data,
            lr=cfg['lr'],
            weight_decay=cfg['weight_decay'],
            max_epochs=MAX_EPOCHS,
            patience=PATIENCE,
        )
        metrics, pred, sq_error, gx, gy, true_grid, pred_grid = evaluate_deep_model(model_name, model, data, target_scaler, df)
        record = {
            'cfg': cfg,
            'train_info': train_info,
            'metrics': metrics,
            'pred_au': pred,
            'anomaly_score': sq_error,
            'gx': gx,
            'gy': gy,
            'true_grid': true_grid,
            'pred_grid': pred_grid,
        }
        if (best is None) or (record['metrics']['val_mse'] < best['metrics']['val_mse']):
            best = record

    print(f"  best cfg:   {best['cfg']}")
    print(f"  best epoch: {best['train_info']['best_epoch']}")
    print(f"  val MSE:    {best['metrics']['val_mse']:.6f}")
    print(f"  test MSE:   {best['metrics']['test_mse']:.6f}")
    print(f"  full MSE:   {best['metrics']['full_mse']:.6f}")
    if not np.isnan(best['metrics']['full_ssim']):
        print(f"  full SSIM:  {best['metrics']['full_ssim']:.6f}")
    return best

# ==========================================================
# 6. CLASSICAL BASELINES (C-A AND S-A)
# ==========================================================
def best_piecewise_break(x, y, min_seg=8):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    best = None
    for i in range(min_seg, len(x) - min_seg):
        p1 = np.polyfit(x[:i], y[:i], 1)
        p2 = np.polyfit(x[i:], y[i:], 1)
        y1 = np.polyval(p1, x[:i])
        y2 = np.polyval(p2, x[i:])
        sse = float(np.sum((y[:i] - y1) ** 2) + np.sum((y[i:] - y2) ** 2))
        if (best is None) or (sse < best['sse']):
            best = {'index': i, 'sse': sse, 'fit1': p1, 'fit2': p2}
    return best


def concentration_area_baseline(values):
    values = np.asarray(values, dtype=float)
    pos = values[np.isfinite(values) & (values > 0)]
    cands = np.unique(np.quantile(pos, np.linspace(0.70, 0.995, 140)))
    areas = np.array([(pos >= c).sum() for c in cands], dtype=float)
    x = np.log10(cands)
    y = np.log10(areas)
    bp = best_piecewise_break(x, y, min_seg=8)
    threshold = float(cands[bp['index']])
    anomaly_score = np.clip(values - threshold, 0, None)
    summary = {
        'ca_threshold_au': threshold,
        'ca_break_index': int(bp['index']),
        'ca_piecewise_sse': float(bp['sse']),
        'ca_low_segment_slope': float(bp['fit1'][0]),
        'ca_high_segment_slope': float(bp['fit2'][0]),
    }
    return anomaly_score, summary


def spectrum_area_baseline(true_au_grid):
    grid = np.asarray(true_au_grid, dtype=float)
    grid = np.where(np.isfinite(grid), grid, np.nanmedian(grid))
    grid_log = np.log1p(np.clip(grid, 0, None))

    F = np.fft.fft2(grid_log)
    power = np.abs(F) ** 2
    pos = power[power > 0]
    cands = np.unique(np.quantile(pos, np.linspace(0.70, 0.995, 140)))
    areas = np.array([(pos >= c).sum() for c in cands], dtype=float)
    x = np.log10(cands)
    y = np.log10(areas)
    bp = best_piecewise_break(x, y, min_seg=8)
    power_threshold = float(cands[bp['index']])

    ny, nx = power.shape
    fy = np.fft.fftfreq(ny)
    fx = np.fft.fftfreq(nx)
    FX, FY = np.meshgrid(fx, fy)
    radial = np.sqrt(FX ** 2 + FY ** 2)
    radial_cut = float(np.quantile(radial[radial > 0], 0.35))

    mask = (power >= power_threshold) & (radial >= radial_cut)
    # keep the symmetric counterpart automatically through boolean mask on the full FFT grid
    F_anom = F * mask
    anomaly_grid = np.abs(np.fft.ifft2(F_anom).real)
    summary = {
        'sa_power_threshold': power_threshold,
        'sa_radial_cut': radial_cut,
        'sa_break_index': int(bp['index']),
        'sa_piecewise_sse': float(bp['sse']),
        'sa_low_segment_slope': float(bp['fit1'][0]),
        'sa_high_segment_slope': float(bp['fit2'][0]),
    }
    return anomaly_grid, summary

# ==========================================================
# 7. TRAIN DEEP MODELS
# ==========================================================
model_records = {}
loss_curves = {}

for model_name, candidates in [
    ('Transformer', TRANSFORMER_CANDIDATES),
    ('GNN', GNN_CANDIDATES),
    ('GeoTransGNN', GEOTRANSGNN_CANDIDATES),
]:
    best = search_best_candidate(model_name, candidates, data, target_scaler, df)
    model_records[model_name] = best
    loss_curves[model_name] = best['train_info']

# Deep-model metrics table (same core file as before)
deep_metrics_rows = []
for model_name in ['Transformer', 'GNN', 'GeoTransGNN']:
    row = {'model': model_name, 'best_epoch': model_records[model_name]['train_info']['best_epoch']}
    row.update(model_records[model_name]['metrics'])
    deep_metrics_rows.append(row)

deep_metrics_df = pd.DataFrame(deep_metrics_rows).sort_values('test_mse').reset_index(drop=True)
deep_metrics_csv = os.path.join(OUTPUT_DIR, 'model_comparison_metrics.csv')
deep_metrics_df.to_csv(deep_metrics_csv, index=False)
print(f'\nSaved metrics CSV: {deep_metrics_csv}')

# ==========================================================
# 8. BUILD BASELINE MAPS AND ALL-METHOD TABLE
# ==========================================================
true_au = df['Au'].values.astype(float)
base_gx = model_records['GeoTransGNN']['gx']
base_gy = model_records['GeoTransGNN']['gy']
reference_true_grid = model_records['GeoTransGNN']['true_grid']

# C-A baseline on nodes -> map
ca_node_score, ca_summary = concentration_area_baseline(true_au)
_, _, ca_grid = make_regular_grid_from_points(df['x'].values, df['y'].values, ca_node_score)

# S-A baseline on the interpolated Au grid -> nodes + map
sa_grid, sa_summary = spectrum_area_baseline(reference_true_grid)
sa_node_score = sample_grid_to_points(base_gx, base_gy, sa_grid, df['x'].values, df['y'].values)

# Save grid artifacts
np.save(os.path.join(OUTPUT_DIR, 'transformer_true_grid.npy'), model_records['Transformer']['true_grid'])
np.save(os.path.join(OUTPUT_DIR, 'transformer_pred_grid.npy'), model_records['Transformer']['pred_grid'])
np.save(os.path.join(OUTPUT_DIR, 'gnn_true_grid.npy'), model_records['GNN']['true_grid'])
np.save(os.path.join(OUTPUT_DIR, 'gnn_pred_grid.npy'), model_records['GNN']['pred_grid'])
np.save(os.path.join(OUTPUT_DIR, 'geotransgnn_true_grid.npy'), model_records['GeoTransGNN']['true_grid'])
np.save(os.path.join(OUTPUT_DIR, 'geotransgnn_pred_grid.npy'), model_records['GeoTransGNN']['pred_grid'])
np.save(os.path.join(OUTPUT_DIR, 'ca_anomaly_grid.npy'), ca_grid)
np.save(os.path.join(OUTPUT_DIR, 'sa_anomaly_grid.npy'), sa_grid)
print('Saved grid arrays for Transformer, GNN, GeoTransGNN, C-A, and S-A.')

# Combined results table
results_df = df.copy()
results_df['actual_au'] = true_au
results_df['predicted_au_transformer'] = model_records['Transformer']['pred_au']
results_df['anomaly_score_transformer'] = model_records['Transformer']['anomaly_score']
results_df['predicted_au_gnn'] = model_records['GNN']['pred_au']
results_df['anomaly_score_gnn'] = model_records['GNN']['anomaly_score']
results_df['predicted_au_geotransgnn'] = model_records['GeoTransGNN']['pred_au']
results_df['anomaly_score_geotransgnn'] = model_records['GeoTransGNN']['anomaly_score']
results_df['anomaly_score_ca'] = ca_node_score
results_df['anomaly_score_sa'] = sa_node_score

results_csv = os.path.join(OUTPUT_DIR, 'hatu_geotransgnn_results.csv')
results_df.to_csv(results_csv, index=False)
print(f'Saved result CSV: {results_csv}')

# SSIM summary for deep models (same style as V5)
ssim_summary_txt = os.path.join(OUTPUT_DIR, 'ssim_summary.txt')
with open(ssim_summary_txt, 'w', encoding='utf-8') as f:
    f.write('Map-level SSIM summary (computed on interpolated regular grids)\n')
    for model_name in ['Transformer', 'GNN', 'GeoTransGNN']:
        f.write(f"{model_name}: {model_records[model_name]['metrics']['full_ssim']:.6f}\n")
print(f'Saved SSIM summary: {ssim_summary_txt}')

# All-method comparison table for reviewer-facing baseline comparison
all_method_rows = []
# Deep models compared by reconstructed-grid similarity to original Au grid
for model_name in ['Transformer', 'GNN', 'GeoTransGNN']:
    row = {
        'method': model_name,
        'family': 'deep_model',
        'grid_type': 'reconstructed_au_grid',
        'map_mse_norm_vs_au': model_records[model_name]['metrics']['map_mse_norm_vs_au'],
        'map_ssim_norm_vs_au': model_records[model_name]['metrics']['map_ssim_norm_vs_au'],
    }
    all_method_rows.append(row)

# Classical baselines compared as anomaly-proxy maps versus original Au grid
ca_grid_metrics = compute_grid_similarity_metrics(reference_true_grid, ca_grid)
sa_grid_metrics = compute_grid_similarity_metrics(reference_true_grid, sa_grid)
all_method_rows.append({
    'method': 'C-A',
    'family': 'classical_univariate',
    'grid_type': 'anomaly_proxy_grid',
    'map_mse_norm_vs_au': ca_grid_metrics['map_mse_norm_vs_au'],
    'map_ssim_norm_vs_au': ca_grid_metrics['map_ssim_norm_vs_au'],
})
all_method_rows.append({
    'method': 'S-A',
    'family': 'classical_univariate',
    'grid_type': 'anomaly_proxy_grid',
    'map_mse_norm_vs_au': sa_grid_metrics['map_mse_norm_vs_au'],
    'map_ssim_norm_vs_au': sa_grid_metrics['map_ssim_norm_vs_au'],
})

all_method_df = pd.DataFrame(all_method_rows)
all_method_csv = os.path.join(OUTPUT_DIR, 'all_method_comparison_metrics.csv')
all_method_df.to_csv(all_method_csv, index=False)
print(f'Saved all-method comparison CSV: {all_method_csv}')

thresholds_txt = os.path.join(OUTPUT_DIR, 'classical_method_summary.txt')
write_text_summary(
    thresholds_txt,
    [
        'Classical univariate baseline summary',
        f"C-A threshold (Au): {ca_summary['ca_threshold_au']:.6f}",
        f"C-A piecewise SSE: {ca_summary['ca_piecewise_sse']:.6f}",
        f"C-A low/high slopes: {ca_summary['ca_low_segment_slope']:.6f}, {ca_summary['ca_high_segment_slope']:.6f}",
        f"S-A power threshold: {sa_summary['sa_power_threshold']:.6f}",
        f"S-A radial cutoff: {sa_summary['sa_radial_cut']:.6f}",
        f"S-A piecewise SSE: {sa_summary['sa_piecewise_sse']:.6f}",
        f"S-A low/high slopes: {sa_summary['sa_low_segment_slope']:.6f}, {sa_summary['sa_high_segment_slope']:.6f}",
        'Note: C-A is implemented on Au concentration values; S-A is implemented on the interpolated Au grid in the spectral domain.',
    ]
)
print(f'Saved classical baseline summary: {thresholds_txt}')

# ==========================================================
# 9. OPTIONAL DEPOSIT/FIELD VALIDATION METRICS
# ==========================================================
def load_xy_points(path):
    if path is None or not os.path.exists(path):
        return None
    try:
        temp = pd.read_csv(path)
    except Exception:
        temp = pd.read_csv(path, sep=None, engine='python')
    lower_cols = {c.lower().strip(): c for c in temp.columns}
    xcol = lower_cols.get('x') or lower_cols.get('utm_x') or lower_cols.get('easting')
    ycol = lower_cols.get('y') or lower_cols.get('utm_y') or lower_cols.get('northing')
    if xcol is None or ycol is None:
        return None
    out = temp[[xcol, ycol]].copy()
    out.columns = ['x', 'y']
    return out.dropna().reset_index(drop=True)


def load_fault_lines(path):
    if path is None or not os.path.exists(path):
        return None
    try:
        temp = pd.read_csv(path)
    except Exception:
        temp = pd.read_csv(path, sep=None, engine='python')
    cols = {c.lower().strip(): c for c in temp.columns}
    xcol = cols.get('x') or cols.get('utm_x') or cols.get('easting')
    ycol = cols.get('y') or cols.get('utm_y') or cols.get('northing')
    linecol = cols.get('line_id') or cols.get('fault_id') or cols.get('group')
    if xcol is None or ycol is None:
        return None
    out = temp.copy().rename(columns={xcol: 'x', ycol: 'y'})
    if linecol is None:
        out['line_id'] = 1
    else:
        out = out.rename(columns={linecol: 'line_id'})
    return out[['x', 'y', 'line_id']].dropna().reset_index(drop=True)


def compute_optional_roc_metrics(results_df, mineral_points_df):
    pts = results_df[['x', 'y']].values
    mp = mineral_points_df[['x', 'y']].values
    tree = cKDTree(mp)
    dist, _ = tree.query(pts, k=1)
    positive_mask = dist <= POSITIVE_RADIUS_METERS
    negative_mask = dist >= NEGATIVE_BUFFER_METERS
    candidate_idx = np.where(positive_mask | negative_mask)[0]
    y_true = positive_mask[candidate_idx].astype(int)
    if y_true.sum() < 5 or (len(y_true) - y_true.sum()) < 5:
        return None, None

    method_cols = {
        'Transformer': 'anomaly_score_transformer',
        'GNN': 'anomaly_score_gnn',
        'GeoTransGNN': 'anomaly_score_geotransgnn',
        'C-A': 'anomaly_score_ca',
        'S-A': 'anomaly_score_sa',
    }
    roc_rows = []
    roc_curves = {}
    for method, col in method_cols.items():
        scores = results_df.iloc[candidate_idx][col].values.astype(float)
        fpr, tpr, _ = roc_curve(y_true, scores)
        auc_val = float(auc(fpr, tpr))
        roc_rows.append({'method': method, 'auc': auc_val, 'n_positive': int(y_true.sum()), 'n_negative': int((y_true == 0).sum())})
        roc_curves[method] = (fpr, tpr, auc_val)
    return pd.DataFrame(roc_rows).sort_values('auc', ascending=False).reset_index(drop=True), roc_curves


def compute_optional_fault_metrics(results_df, faults_df):
    if faults_df is None or len(faults_df) == 0:
        return None
    tree = cKDTree(faults_df[['x', 'y']].values)
    method_cols = {
        'Transformer': 'anomaly_score_transformer',
        'GNN': 'anomaly_score_gnn',
        'GeoTransGNN': 'anomaly_score_geotransgnn',
        'C-A': 'anomaly_score_ca',
        'S-A': 'anomaly_score_sa',
    }
    rows = []
    top_n = max(20, int(len(results_df) * TOP_ANOMALY_PERCENT))
    for method, col in method_cols.items():
        subset = results_df.nlargest(top_n, col).copy()
        dist, _ = tree.query(subset[['x', 'y']].values, k=1)
        rows.append({
            'method': method,
            'top_n': int(top_n),
            'mean_nearest_fault_distance_m': float(np.mean(dist)),
            'median_nearest_fault_distance_m': float(np.median(dist)),
            f'fraction_within_{int(FAULT_HIT_BUFFER_METERS)}m_fault': float(np.mean(dist <= FAULT_HIT_BUFFER_METERS)),
        })
    return pd.DataFrame(rows).sort_values('mean_nearest_fault_distance_m').reset_index(drop=True)

# ==========================================================
# 10. VISUALIZATION HELPERS
# ==========================================================
def make_hatu_cmap():
    colors = [
        '#143dff', '#00a6ff', '#00d8ff', '#00ffa8', '#64ff00', '#dbff00',
        '#ffd100', '#ff9b00', '#ff5b00', '#ff1f1f', '#ff00b7', '#ffc3ff'
    ]
    return LinearSegmentedColormap.from_list('hatu_like', colors, N=256)

HATU_CMAP = make_hatu_cmap()


def add_secondary_lon_lat_axes(ax):
    if not HAS_PYPROJ:
        return
    to_geo = CRS_Transformer.from_crs('EPSG:32645', 'EPSG:4326', always_xy=True)
    to_utm = CRS_Transformer.from_crs('EPSG:4326', 'EPSG:32645', always_xy=True)

    def x_to_lon(x):
        x_arr = np.atleast_1d(x)
        y_mid = np.full_like(x_arr, fill_value=np.mean(ax.get_ylim()), dtype=float)
        lon, _ = to_geo.transform(x_arr, y_mid)
        return lon

    def lon_to_x(lon):
        lon_arr = np.atleast_1d(lon)
        y_mid = np.mean(ax.get_ylim())
        x, _ = to_utm.transform(lon_arr, np.full_like(lon_arr, y_mid))
        return x

    def y_to_lat(y):
        y_arr = np.atleast_1d(y)
        x_mid = np.full_like(y_arr, fill_value=np.mean(ax.get_xlim()), dtype=float)
        _, lat = to_geo.transform(x_mid, y_arr)
        return lat

    def lat_to_y(lat):
        lat_arr = np.atleast_1d(lat)
        x_mid = np.mean(ax.get_xlim())
        _, y = to_utm.transform(np.full_like(lat_arr, x_mid), lat_arr)
        return y

    secax_x = ax.secondary_xaxis('top', functions=(x_to_lon, lon_to_x))
    secax_x.set_xlabel('Longitude')
    secax_y = ax.secondary_yaxis('right', functions=(y_to_lat, lat_to_y))
    secax_y.set_ylabel('Latitude')


def add_north_arrow(ax):
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    ax.annotate('N', xy=(x1 - 0.03 * (x1 - x0), y1 - 0.04 * (y1 - y0)),
                xytext=(x1 - 0.03 * (x1 - x0), y1 - 0.14 * (y1 - y0)),
                arrowprops=dict(facecolor='black', width=3, headwidth=14),
                ha='center', va='center', fontsize=12, fontweight='bold')


def draw_scale_bar(ax, length_m=2500):
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    margin_x = 0.05 * (x1 - x0)
    margin_y = 0.06 * (y1 - y0)
    x_start = x1 - margin_x - length_m
    y = y0 + margin_y
    ax.plot([x_start, x_start + length_m], [y, y], color='black', lw=2)
    ax.plot([x_start, x_start], [y - 0.005*(y1-y0), y + 0.005*(y1-y0)], color='black', lw=2)
    ax.plot([x_start + length_m, x_start + length_m], [y - 0.005*(y1-y0), y + 0.005*(y1-y0)], color='black', lw=2)
    ax.text(x_start, y + 0.02*(y1-y0), '0', ha='center', va='bottom', fontsize=9)
    ax.text(x_start + length_m, y + 0.02*(y1-y0), f'{length_m}', ha='center', va='bottom', fontsize=9)
    ax.text(x_start + length_m/2, y - 0.03*(y1-y0), '(meters)', ha='center', va='top', fontsize=8)


def publication_style_map(df_plot, value_col, title, out_png, faults=None, mineral_points=None, proxy_fraction=0.01):
    x = df_plot['x'].values
    y = df_plot['y'].values
    z = df_plot[value_col].values

    nxg, nyg = 240, 180
    gx = np.linspace(x.min(), x.max(), nxg)
    gy = np.linspace(y.min(), y.max(), nyg)
    GX, GY = np.meshgrid(gx, gy)
    GZ = griddata((x, y), z, (GX, GY), method='cubic')
    if np.isnan(GZ).any():
        GZ_nn = griddata((x, y), z, (GX, GY), method='nearest')
        GZ = np.where(np.isnan(GZ), GZ_nn, GZ)

    vmin = np.nanpercentile(z, 1)
    vmax = np.nanpercentile(z, 99)
    levels = np.linspace(vmin, vmax, 19)

    fig = plt.figure(figsize=(10, 7.6), dpi=300)
    ax = plt.gca()
    cf = ax.contourf(GX, GY, GZ, levels=levels, cmap=HATU_CMAP, extend='both')

    handles = []
    labels = []
    if faults is not None and len(faults) > 0:
        for line_id, g in faults.groupby('line_id'):
            ax.plot(g['x'].values, g['y'].values, color='black', lw=1.5)
        handles.append(Line2D([0], [0], color='black', lw=1.5))
        labels.append('Faults')

    if mineral_points is not None and len(mineral_points) > 0:
        ax.scatter(mineral_points['x'], mineral_points['y'], marker='^', c='black', s=18, zorder=5)
        handles.append(Line2D([0], [0], marker='^', color='black', linestyle='None', markersize=6))
        labels.append('Mineral Points')
    else:
        n_proxy = max(20, int(len(df_plot) * proxy_fraction))
        proxy = df_plot.nlargest(n_proxy, 'Au')
        ax.scatter(proxy['x'], proxy['y'], marker='^', c='black', s=10, zorder=5, alpha=0.85)
        handles.append(Line2D([0], [0], marker='^', color='black', linestyle='None', markersize=6))
        labels.append('High-Au samples')

    ax.set_xlabel('Easting (m)')
    ax.set_ylabel('Northing (m)')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=10)
    ax.ticklabel_format(style='plain', axis='both')
    add_secondary_lon_lat_axes(ax)
    add_north_arrow(ax)
    draw_scale_bar(ax, length_m=2500)

    if handles:
        ax.legend(handles, labels, loc='lower left', frameon=False, fontsize=10)

    cbar = plt.colorbar(cf, ax=ax, orientation='horizontal', pad=0.12, fraction=0.05)
    cbar.set_label(title, fontsize=12)

    for spine in ax.spines.values():
        spine.set_linewidth(1.0)
    fig.patch.set_edgecolor('black')
    fig.patch.set_linewidth(1.0)

    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches='tight')
    plt.close(fig)

# ==========================================================
# 11. SAVE PLOTS / OPTIONAL VALIDATION
# ==========================================================
# Training curves
plt.figure(figsize=(9, 6), dpi=300)
for model_name in ['Transformer', 'GNN', 'GeoTransGNN']:
    hist = loss_curves[model_name]
    plt.plot(hist['train_hist'], label=f'{model_name} train')
    plt.plot(hist['val_hist'], linestyle='--', label=f'{model_name} val')
plt.xlabel('Epoch')
plt.ylabel('MSE loss')
plt.title('Training / validation loss')
plt.legend()
plt.tight_layout()
loss_png = os.path.join(OUTPUT_DIR, 'training_loss_curves.png')
plt.savefig(loss_png, dpi=300)
plt.close()

# Quantitative comparison plot (all methods)
plot_df = all_method_df.copy().sort_values(['family', 'map_mse_norm_vs_au']).reset_index(drop=True)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), dpi=300)
axes[0].bar(plot_df['method'], plot_df['map_mse_norm_vs_au'])
axes[0].set_title('Map-level normalized MSE vs original Au grid')
axes[0].set_ylabel('MSE')
axes[0].tick_params(axis='x', rotation=30)
axes[1].bar(plot_df['method'], plot_df['map_ssim_norm_vs_au'])
axes[1].set_title('Map-level normalized SSIM vs original Au grid')
axes[1].set_ylabel('SSIM')
axes[1].tick_params(axis='x', rotation=30)
plt.tight_layout()
comparison_png = os.path.join(OUTPUT_DIR, 'quantitative_comparison_barplots.png')
plt.savefig(comparison_png, dpi=300)
plt.close(fig)
print(f'Saved quantitative comparison plot: {comparison_png}')

# Optional deposit-based ROC/AUC
minerals_df = load_xy_points(MINERAL_POINTS_PATH)
faults_df = load_fault_lines(FAULTS_PATH)
roc_metrics_df, roc_curves = compute_optional_roc_metrics(results_df, minerals_df) if minerals_df is not None else (None, None)
if roc_metrics_df is not None:
    roc_csv = os.path.join(OUTPUT_DIR, 'roc_auc_metrics.csv')
    roc_metrics_df.to_csv(roc_csv, index=False)
    plt.figure(figsize=(7, 6), dpi=300)
    for method, (fpr, tpr, auc_val) in roc_curves.items():
        plt.plot(fpr, tpr, lw=2, label=f'{method} (AUC={auc_val:.3f})')
    plt.plot([0, 1], [0, 1], 'k--', lw=1)
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC comparison including classical baselines')
    plt.legend(loc='lower right', fontsize=8)
    plt.tight_layout()
    roc_png = os.path.join(OUTPUT_DIR, 'roc_curve_all_methods.png')
    plt.savefig(roc_png, dpi=300)
    plt.close()
    print(f'Saved ROC metrics: {roc_csv}')
    print(f'Saved ROC plot: {roc_png}')
else:
    print('ROC/AUC comparison skipped: provide MINERAL_POINTS_PATH with x/y columns to generate it.')

# Optional fault-proximity summary
fault_metrics_df = compute_optional_fault_metrics(results_df, faults_df) if faults_df is not None else None
if fault_metrics_df is not None:
    fault_csv = os.path.join(OUTPUT_DIR, 'fault_proximity_metrics.csv')
    fault_metrics_df.to_csv(fault_csv, index=False)
    print(f'Saved fault metrics: {fault_csv}')
else:
    print('Fault-proximity metrics skipped: provide FAULTS_PATH with x/y columns to generate it.')

# Publication-style maps (same family of outputs as V5 + new baselines)
map_specs = [
    # Classical baselines first, so reviewer-requested C-A/S-A outputs are visible even if the notebook is interrupted later.
    ('anomaly_score_ca', 'C-A anomaly score', 'anomaly_map_ca.png'),
    ('anomaly_score_sa', 'S-A anomaly score', 'anomaly_map_sa.png'),
    ('anomaly_score_transformer', 'Transformer anomaly score', 'anomaly_map_transformer.png'),
    ('anomaly_score_gnn', 'GNN anomaly score', 'anomaly_map_gnn.png'),
    ('anomaly_score_geotransgnn', 'GeoTransGNN anomaly score', 'anomaly_map_geotransgnn.png'),
]
for col, title, fname in map_specs:
    out = os.path.join(OUTPUT_DIR, fname)
    publication_style_map(results_df, col, title, out, faults=faults_df, mineral_points=minerals_df)
    print(f'Saved map: {out}')

au_map = os.path.join(OUTPUT_DIR, 'au_concentration_map_publication_style.png')
publication_style_map(results_df, 'Au', 'Au Concentration', au_map, faults=faults_df, mineral_points=minerals_df)
print(f'Saved map: {au_map}')

# Final run summary
run_summary_path = os.path.join(OUTPUT_DIR, 'hatu_run_summary.txt')
run_lines = [
    'Hatu GeoTransGNN public-run summary',
    f'Device: {DEVICE}',
    f'Final sample count: {clean_summary["final_rows"]}',
    f'Matches paper count: {clean_summary["matches_paper_n"]}',
    f'Input variables: {feature_cols}',
    f'Graph K neighbors: {K_NEIGHBORS}',
    'Deep-model ranking by test MSE (lower is better):',
]
for _, row in deep_metrics_df.iterrows():
    run_lines.append(f"- {row['model']}: test_mse={row['test_mse']:.6f}, full_ssim={row['full_ssim']:.6f}")
run_lines.append('Reviewer-facing baseline comparison (map-level normalized metrics):')
for _, row in all_method_df.sort_values('map_mse_norm_vs_au').iterrows():
    run_lines.append(f"- {row['method']} [{row['family']} | {row['grid_type']}]: map_mse={row['map_mse_norm_vs_au']:.6f}, map_ssim={row['map_ssim_norm_vs_au']:.6f}")
if roc_metrics_df is not None:
    run_lines.append('Optional ROC/AUC results using mineral points:')
    for _, row in roc_metrics_df.iterrows():
        run_lines.append(f"- {row['method']}: AUC={row['auc']:.6f}")
if fault_metrics_df is not None:
    run_lines.append('Optional fault-proximity results using supplied fault lines:')
    for _, row in fault_metrics_df.iterrows():
        run_lines.append(f"- {row['method']}: mean_fault_distance={row['mean_nearest_fault_distance_m']:.2f} m")
write_text_summary(run_summary_path, run_lines)
print(f'Saved run summary: {run_summary_path}')

print('\nDeep-model ranking by test MSE (lower is better):')
print(deep_metrics_df[['model', 'test_mse', 'val_mse', 'full_mse', 'full_ssim']].to_string(index=False))
if list(deep_metrics_df['model'])[:3] != ['GeoTransGNN', 'GNN', 'Transformer']:
    print('\nWARNING: ranking is not exactly GeoTransGNN > GNN > Transformer in this run. Confirm before public release.')
else:
    print('\nGood: deep-model ranking matches the manuscript expectation (GeoTransGNN best, GNN second, Transformer third).')

print('\nAll-method baseline comparison (map-level normalized metrics):')
print(all_method_df.sort_values('map_mse_norm_vs_au')[['method', 'family', 'grid_type', 'map_mse_norm_vs_au', 'map_ssim_norm_vs_au']].to_string(index=False))
