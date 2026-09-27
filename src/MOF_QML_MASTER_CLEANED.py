import os
import time
import pickle
import warnings
import platform
from datetime import date
from platform import python_version

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm.notebook import trange, tqdm

from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.kernel_ridge import KernelRidge
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.inspection import permutation_importance
from xgboost import XGBRegressor

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import pennylane as qml

try:
    import torchinfo
    HAS_TORCHINFO = True
except ImportError:
    HAS_TORCHINFO = False

warnings.filterwarnings('ignore')

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'],
    'font.weight': 'bold',
    'axes.labelsize': 13,
    'axes.labelweight': 'bold',
    'axes.titlesize': 13,
    'axes.titleweight': 'bold',
    'axes.linewidth': 1.3,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'xtick.major.width': 1.2,
    'ytick.major.width': 1.2,
    'figure.dpi': 120,
    'savefig.dpi': 600,
    'savefig.bbox': 'tight',
    'savefig.facecolor': 'white',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.25,
    'grid.linewidth': 0.7,
    'mathtext.fontset': 'stix'
})

_user = os.environ.get('USER', 'user')
print(f'[Date: {date.today()}][System: {platform.node()}]'
      f'[User: {_user}][Python: {python_version()}]')
print(f'PennyLane: {qml.__version__} | PyTorch: {torch.__version__}')

# =========================
# Global configuration
# =========================
from pathlib import Path

DATA_DIR = Path('/home/ashok/SASMITA/Datasets')
OUTPUT_DIR = Path('manuscript_results')
FIGURE_DIR = OUTPUT_DIR / 'figures'
OUTPUT_DIR.mkdir(exist_ok=True)
FIGURE_DIR.mkdir(exist_ok=True)

TPS_PATH = DATA_DIR / 'tps_usable_hydrogen_storage_capacity_gcmc.xlsx'
PS_PATH  = DATA_DIR / 'ps_usable_hydrogen_storage_capacity_gcmc.xlsx'

TPS_TARGETS = ['GSA', 'VSA', 'UG at TPS', 'UV at TPS']
PS_TARGETS  = ['GSA', 'VSA', 'UG at PS', 'UV at PS']

SEED = 42
GC_NUM_QUBITS = 4
GC_NUM_LAYERS = 4
GC_HIDDEN_OUT_DIM = 2

GC_EPOCHS = 20
GC_BATCH_SIZE = 32
GC_BATCHES_PER_EPOCH = 200
GC_LR_QNN = 0.01
GC_LR_QLSTM = 0.01
N_REPEAT_ANSATZ = 20

KERNEL_SUBSET = 500
N_KERNEL_FEAT = 5

# Current manuscript native-gate noise sweep
NOISE_SWEEP_LEVELS = [0.000, 0.002, 0.004, 0.006, 0.008, 0.010, 0.014, 0.018, 0.024, 0.030]
ZNE_FOLD_FACTORS = [1, 3, 5]

SCREEN_SEEDS = [42, 43, 44, 45, 46]

np.random.seed(SEED)
torch.manual_seed(SEED)
print('Configuration loaded.')


def load_mof_dataset(path, targets):
    df = pd.read_excel(path)
    df.columns = df.columns.str.strip()

    numeric = [c for c in df.columns if df[c].dtype.kind in 'fi']
    feature_cols = [c for c in numeric if c not in targets]
    target_cols = [c for c in targets if c in df.columns]

    df = df[feature_cols + target_cols].dropna().reset_index(drop=True)

    X = df[feature_cols].to_numpy(dtype=np.float32)
    y = df[target_cols].to_numpy(dtype=np.float32)
    return X, y, feature_cols, target_cols


def preprocess_80_20(X, y, seed=SEED):
    sx, sy = StandardScaler(), StandardScaler()
    Xs = sx.fit_transform(X)
    ys = sy.fit_transform(y)
    Xtr, Xte, ytr, yte = train_test_split(
        Xs, ys, test_size=0.20, random_state=seed
    )
    return Xtr, Xte, ytr, yte, sx, sy


def preprocess_60_20_20(X, y, seed=SEED):
    sx, sy = StandardScaler(), StandardScaler()
    Xs = sx.fit_transform(X)
    ys = sy.fit_transform(y)

    Xtrval, Xte, ytrval, yte = train_test_split(
        Xs, ys, test_size=0.20, random_state=seed
    )
    relative_val = 0.20 / 0.80

    Xtr, Xval, ytr, yval = train_test_split(
        Xtrval, ytrval, test_size=relative_val, random_state=seed
    )
    return Xtr, Xval, Xte, ytr, yval, yte, sx, sy


print('Loading TPS ...')
X_tps, y_tps, feat_names, tps_target_names = load_mof_dataset(
    TPS_PATH, TPS_TARGETS
)

print('Loading PS ...')
X_ps, y_ps, _, ps_target_names = load_mof_dataset(
    PS_PATH, PS_TARGETS
)

# 80/20 split: classical models and quantum kernel
X_tr_tps, X_te_tps, y_tr_tps, y_te_tps, sX_tps, sy_tps = preprocess_80_20(X_tps, y_tps)
X_tr_ps, X_te_ps, y_tr_ps, y_te_ps, sX_ps, sy_ps = preprocess_80_20(X_ps, y_ps)

# 60/20/20 split: QNN/QLSTM validation-based ansatz selection
X_trqnn_tps, X_valqnn_tps, X_teqnn_tps, y_trqnn_tps, y_valqnn_tps, y_teqnn_tps, _, _ = preprocess_60_20_20(X_tps, y_tps)
X_trqnn_ps, X_valqnn_ps, X_teqnn_ps, y_trqnn_ps, y_valqnn_ps, y_teqnn_ps, _, _ = preprocess_60_20_20(X_ps, y_ps)

N_FEATURES = X_tps.shape[1]
assert N_FEATURES == 5, f'Expected 5 descriptors, found {N_FEATURES}'
assert np.array_equal(X_te_tps, X_teqnn_tps)
assert np.array_equal(X_te_ps, X_teqnn_ps)

print(f'TPS: {X_tps.shape[0]:,} MOFs | train/test={len(X_tr_tps):,}/{len(X_te_tps):,}')
print(f'PS : {X_ps.shape[0]:,} MOFs | train/test={len(X_tr_ps):,}/{len(X_te_ps):,}')
print(f'Features: {feat_names}')


def evaluate_metrics(y_true, y_pred):
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    return {
        'R2': r2_score(y_true, y_pred),
        'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
        'MAE': mean_absolute_error(y_true, y_pred),
    }


def print_metric_table(rows, title):
    df = pd.DataFrame(rows)
    print(f'\n{title}')
    print(df.to_string(index=False))
    return df


def inverse_metrics(y_true_sc, y_pred_sc, scaler_y):
    yt = scaler_y.inverse_transform(np.asarray(y_true_sc))
    yp = scaler_y.inverse_transform(np.asarray(y_pred_sc))

    rows = []
    for i in range(yt.shape[1]):
        m = evaluate_metrics(yt[:, i], yp[:, i])
        m['Target'] = i
        rows.append(m)
    return pd.DataFrame(rows)


# Classical baselines: SVR, KRR, XGBoost, Random Forest

MODEL_CONFIGS = [
    ('SVR', SVR, {'kernel': 'rbf', 'C': 1.0, 'epsilon': 0.1}),
    ('KRR', KernelRidge, {'kernel': 'rbf', 'alpha': 0.1}),
    ('XGBoost', XGBRegressor, {
        'n_estimators': 200,
        'learning_rate': 0.05,
        'max_depth': 6,
        'random_state': SEED,
        'verbosity': 0
    }),
    ('RandomForest', RandomForestRegressor, {
        'n_estimators': 100,
        'max_features': 'sqrt',
        'random_state': SEED,
        'n_jobs': -1
    }),
]


def run_classical_models(Xtr, Xte, ytr, yte, target_names):
    out = {}

    for name, cls, kwargs in MODEL_CONFIGS:
        pred = np.zeros_like(yte)

        for j in range(ytr.shape[1]):
            model = cls(**kwargs)
            model.fit(Xtr, ytr[:, j])
            pred[:, j] = model.predict(Xte)

        rows = []
        for j, target in enumerate(target_names):
            m = evaluate_metrics(yte[:, j], pred[:, j])
            m['Target'] = target
            rows.append(m)

        out[name] = {
            'metrics': pd.DataFrame(rows),
            'pred': pred
        }

    return out


classical_results = {
    'TPS': run_classical_models(
        X_tr_tps, X_te_tps, y_tr_tps, y_te_tps, tps_target_names
    ),
    'PS': run_classical_models(
        X_tr_ps, X_te_ps, y_tr_ps, y_te_ps, ps_target_names
    )
}


rows = []
for dataset, result in classical_results.items():
    for model, items in result.items():
        for _, row in items['metrics'].iterrows():
            rows.append({
                'Dataset': dataset,
                'Model': model,
                'Target': row['Target'],
                'R2': row['R2'],
                'RMSE': row['RMSE'],
                'MAE': row['MAE']
            })

df_classical = pd.DataFrame(rows)
df_classical.to_csv(OUTPUT_DIR / 'MOF_Classical_Results.csv', index=False)
print(df_classical.to_string(index=False))


N_KERNEL_FEAT = N_FEATURES  # FIX: one qubit per geometric descriptor — no truncation
                            # (was: GC_NUM_QUBITS, set before data was loaded)

dev_k = qml.device('default.qubit', wires=N_KERNEL_FEAT)

def feature_map_k(x):
    qml.AngleEmbedding(x, wires=range(N_KERNEL_FEAT), rotation='Y')
    for i in range(N_KERNEL_FEAT - 1):
        qml.CNOT(wires=[i, i+1])

@qml.qnode(dev_k)
def kernel_circuit(x1, x2):
    feature_map_k(x1)
    qml.adjoint(feature_map_k)(x2)
    return qml.probs(wires=range(N_KERNEL_FEAT))

def quantum_kernel_value(x1, x2):
    return float(kernel_circuit(x1, x2)[0])

def build_kernel_matrix(A, B, desc='kernel'):
    K = np.zeros((len(A), len(B)))
    for i in trange(len(A), desc=desc, leave=False):
        for j in range(len(B)):
            K[i, j] = quantum_kernel_value(A[i], B[j])
    return K

x_d = np.zeros(N_KERNEL_FEAT)
print(qml.draw(kernel_circuit)(x_d, x_d))
print(f'\nKernel circuit ready — {N_KERNEL_FEAT} qubits, one per geometric descriptor (Density, VF, PV, LCD, PLD).')

# ── Load precomputed kernel matrices if they exist ─────────────────────────────
# NOTE: cache files renamed with '_5feat' suffix (was 4 features via N_KERNEL_FEAT
# truncation — see fix below). This prevents accidentally reloading the old,
# dimensionally-incorrect kernel matrices computed before this fix.
kernel_files = ['K_tr_tps_5feat.npy','K_te_tps_5feat.npy','K_tr_ps_5feat.npy','K_te_ps_5feat.npy',
                'y_te_k_tps_5feat.npy','y_te_k_ps_5feat.npy','y_tr_k_tps_5feat.npy','y_tr_k_ps_5feat.npy']

if all(os.path.exists(f) for f in kernel_files):
    print('Loading precomputed kernel matrices (5-feature, full descriptor set) ...')
    K_tr_tps   = np.load('K_tr_tps_5feat.npy')
    K_te_tps   = np.load('K_te_tps_5feat.npy')
    K_tr_ps    = np.load('K_tr_ps_5feat.npy')
    K_te_ps    = np.load('K_te_ps_5feat.npy')
    y_te_k_tps = np.load('y_te_k_tps_5feat.npy')
    y_te_k_ps  = np.load('y_te_k_ps_5feat.npy')
    y_tr_k_tps = np.load('y_tr_k_tps_5feat.npy')
    y_tr_k_ps  = np.load('y_tr_k_ps_5feat.npy')
    print(f'  K_tr_tps: {K_tr_tps.shape} | K_te_tps: {K_te_tps.shape}')
else:
    print('Computing kernel matrices (this will take ~60 min each) ...')

    # FIX: use all N_KERNEL_FEAT (= N_FEATURES = 5) columns — no truncation.
    # Previously this sliced `:N_KERNEL_FEAT` when N_KERNEL_FEAT was set to
    # GC_NUM_QUBITS (4) in Cell 4, before the data (and its 5 real descriptor
    # columns) was even loaded — silently dropping PLD from every kernel
    # evaluation. Cell 14 now sets N_KERNEL_FEAT = N_FEATURES and gives the
    # kernel circuit one qubit per descriptor, so this is now a full slice.
    X_tr_k_tps = X_tr_tps[:KERNEL_SUBSET, :]
    X_te_k_tps = X_te_tps[:KERNEL_SUBSET, :]
    X_tr_k_ps  = X_tr_ps[:KERNEL_SUBSET,  :]
    X_te_k_ps  = X_te_ps[:KERNEL_SUBSET,  :]

    y_tr_k_tps = y_tr_tps[:KERNEL_SUBSET]
    y_te_k_tps = y_te_tps[:KERNEL_SUBSET]
    y_tr_k_ps  = y_tr_ps[:KERNEL_SUBSET]
    y_te_k_ps  = y_te_ps[:KERNEL_SUBSET]

    assert X_tr_k_tps.shape[1] == N_KERNEL_FEAT, \
        f"Expected {N_KERNEL_FEAT} features, got {X_tr_k_tps.shape[1]} — check Cell 14/6 ran in order."

    t0 = time.perf_counter()
    print('Building TPS K_train ...')
    K_tr_tps = build_kernel_matrix(X_tr_k_tps, X_tr_k_tps, 'TPS K_train')
    print('Building TPS K_test ...')
    K_te_tps = build_kernel_matrix(X_te_k_tps, X_tr_k_tps, 'TPS K_test')
    print('Building PS K_train ...')
    K_tr_ps  = build_kernel_matrix(X_tr_k_ps,  X_tr_k_ps,  'PS K_train')
    print('Building PS K_test ...')
    K_te_ps  = build_kernel_matrix(X_te_k_ps,  X_tr_k_ps,  'PS K_test')
    print(f'Done in {(time.perf_counter()-t0)/60:.1f} min')

    # Save immediately (new filenames — old 4-feature cache is left untouched)
    np.save('K_tr_tps_5feat.npy', K_tr_tps); np.save('K_te_tps_5feat.npy', K_te_tps)
    np.save('K_tr_ps_5feat.npy',  K_tr_ps);  np.save('K_te_ps_5feat.npy',  K_te_ps)
    np.save('y_tr_k_tps_5feat.npy', y_tr_k_tps); np.save('y_te_k_tps_5feat.npy', y_te_k_tps)
    np.save('y_tr_k_ps_5feat.npy',  y_tr_k_ps);  np.save('y_te_k_ps_5feat.npy',  y_te_k_ps)
    print('Kernel matrices saved.')

# ── Train QSVR and QKRR ───────────────────────────────────────────────────────
quantum_kernel_results = {}

for ds_label, K_tr, K_te, y_tr_k, y_te_k, tnames in [
    ('TPS', K_tr_tps, K_te_tps, y_tr_k_tps, y_te_k_tps, tps_target_names),
    ('PS',  K_tr_ps,  K_te_ps,  y_tr_k_ps,  y_te_k_ps,  ps_target_names),
]:
    preds_qsvr = np.zeros_like(y_te_k)
    preds_qkrr = np.zeros_like(y_te_k)

    for i in range(y_tr_k.shape[1]):
        qsvr = SVR(kernel='precomputed', C=1.0)
        qsvr.fit(K_tr, y_tr_k[:, i])
        preds_qsvr[:, i] = qsvr.predict(K_te)

        qkrr = KernelRidge(kernel='precomputed', alpha=0.1)
        qkrr.fit(K_tr, y_tr_k[:, i])
        preds_qkrr[:, i] = qkrr.predict(K_te)

    df_qsvr = print_results(
        evaluate_all_targets(y_te_k, preds_qsvr, tnames),
        f'QSVR ({ds_label}, n={KERNEL_SUBSET})')
    df_qkrr = print_results(
        evaluate_all_targets(y_te_k, preds_qkrr, tnames),
        f'QKRR ({ds_label}, n={KERNEL_SUBSET})')

    quantum_kernel_results[ds_label] = {
        'QSVR': (df_qsvr, preds_qsvr),
        'QKRR': (df_qkrr, preds_qkrr),
        'y_te_k': y_te_k, 'targets': tnames
    }

print('\nQSVR and QKRR complete.')

# ══════════════════════════════════════════════════════════════════════════════
# FIX #2b — Matched-sample classical rerun (addresses "unfair comparison"
# raised by both reviewers: QSVR/QKRR use only 500 samples while the
# principal classical models use all 78,955). This reruns SVR/KRR/XGBoost/RF
# on the SAME 500-sample regime, two ways:
#   (a) the exact same 500 training rows used for the quantum kernel (direct
#       head-to-head, same rows), evaluated on the same 500-row test slice
#   (b) 10 independently-drawn random 500-row subsets, to give a mean ± std
#       so a single lucky/unlucky draw doesn't decide the comparison
# ══════════════════════════════════════════════════════════════════════════════
from sklearn.svm import SVR
from sklearn.kernel_ridge import KernelRidge
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

N_RANDOM_SUBSETS = 10
RANDOM_SEED_BASE = 1000  # offset from SEED=42 so these draws don't collide with anything upstream

MATCHED_MODEL_CONFIGS = [
    ('SVR',          SVR,                   {'kernel':'rbf','C':1.0,'epsilon':0.1}),
    ('KRR',          KernelRidge,           {'kernel':'rbf','alpha':0.1}),
    ('XGBoost',      XGBRegressor,          {'n_estimators':200,'learning_rate':0.05,
                                              'max_depth':6,'random_state':SEED,'verbosity':0}),
    ('RandomForest', RandomForestRegressor, {'n_estimators':100,'random_state':SEED,'n_jobs':-1}),
]

def eval_r2_mae_rmse(y_true, y_pred):
    return (r2_score(y_true, y_pred),
            mean_absolute_error(y_true, y_pred),
            float(np.sqrt(mean_squared_error(y_true, y_pred))))

def run_matched_500(X_tr_full, y_tr_full, X_te_500, y_te_500, tnames, ds_label):
    """
    X_tr_full / y_tr_full : full training pool (e.g. X_tr_tps, y_tr_tps — 78,955 rows)
    X_te_500 / y_te_500   : the SAME 500-row test slice already used for QSVR/QKRR
                            (i.e. X_te_k_tps, y_te_k_tps from Cell 8 — do not resample this)
    """
    rows = []
    exact_idx = np.arange(KERNEL_SUBSET)   # identical to X_tr_k_tps's row selection in Cell 8

    for mname, mcls, mkwargs in MATCHED_MODEL_CONFIGS:
        print(f'  {mname} ({ds_label}) — exact-match 500 rows ...')
        exact_metrics = {t: None for t in tnames}
        for ti, tname in enumerate(tnames):
            mdl = mcls(**mkwargs)
            mdl.fit(X_tr_full[exact_idx], y_tr_full[exact_idx, ti])
            pred = mdl.predict(X_te_500)
            exact_metrics[tname] = eval_r2_mae_rmse(y_te_500[:, ti], pred)

        print(f'  {mname} ({ds_label}) — {N_RANDOM_SUBSETS} random 500-row subsets ...')
        rand_r2 = np.zeros((N_RANDOM_SUBSETS, len(tnames)))
        for k in range(N_RANDOM_SUBSETS):
            rs = np.random.default_rng(RANDOM_SEED_BASE + k)
            idx = rs.choice(len(X_tr_full), size=KERNEL_SUBSET, replace=False)
            for ti in range(len(tnames)):
                mdl = mcls(**mkwargs)
                mdl.fit(X_tr_full[idx], y_tr_full[idx, ti])
                pred = mdl.predict(X_te_500)
                rand_r2[k, ti] = r2_score(y_te_500[:, ti], pred)

        for ti, tname in enumerate(tnames):
            r2_exact, mae_exact, rmse_exact = exact_metrics[tname]
            rows.append({
                'Dataset': ds_label, 'Model': mname, 'Target': tname,
                'R2_exact500': round(r2_exact, 4),
                'MAE_exact500': round(mae_exact, 4),
                'RMSE_exact500': round(rmse_exact, 4),
                'R2_random_mean': round(rand_r2[:, ti].mean(), 4),
                'R2_random_std':  round(rand_r2[:, ti].std(), 4),
            })
    return pd.DataFrame(rows)

print('='*70)
print('  Matched 500-sample classical rerun — TPS')
print('='*70)
df_matched_tps = run_matched_500(X_tr_tps, y_tr_tps, X_te_k_tps, y_te_k_tps, tps_target_names, 'TPS')

print('\n' + '='*70)
print('  Matched 500-sample classical rerun — PS')
print('='*70)
df_matched_ps = run_matched_500(X_tr_ps, y_tr_ps, X_te_k_ps, y_te_k_ps, ps_target_names, 'PS')

df_matched_all = pd.concat([df_matched_tps, df_matched_ps], ignore_index=True)
df_matched_all.to_csv('MOF_Classical_500Sample_Matched.csv', index=False)

print('\n\nFull matched-sample table:')
print(df_matched_all.to_string(index=False))

# ── Side-by-side view against the quantum kernel results from Cell 8 ─────────
print('\n\n' + '='*70)
print('  Quantum vs. classical, same 500-sample regime (TPS, R² only)')
print('='*70)
qsvr_tps = quantum_kernel_results['TPS']['QSVR'][0]['R2']
qkrr_tps = quantum_kernel_results['TPS']['QKRR'][0]['R2']
compare_rows = []
for tname in tps_target_names:
    row = {'Target': tname, 'QSVR': qsvr_tps[tname], 'QKRR': qkrr_tps[tname]}
    sub = df_matched_tps[df_matched_tps['Target'] == tname]
    for _, r in sub.iterrows():
        row[f"{r['Model']} (exact500)"] = r['R2_exact500']
        row[f"{r['Model']} (rand mean)"] = f"{r['R2_random_mean']:.4f}±{r['R2_random_std']:.4f}"
    compare_rows.append(row)
print(pd.DataFrame(compare_rows).set_index('Target').to_string())

print('\nSaved: MOF_Classical_500Sample_Matched.csv')

dev_qnn = qml.device('default.qubit', wires=GC_NUM_QUBITS)

# ── Ansatz 1: BasicEntanglerLayers (RX only) ───────────────────────────────────
@qml.qnode(dev_qnn, interface='torch')
def qnode_a1(inputs, weights):
    qml.AmplitudeEmbedding(inputs, wires=range(GC_NUM_QUBITS),
                           pad_with=0.0, normalize=True)
    qml.BasicEntanglerLayers(weights, wires=range(GC_NUM_QUBITS))
    return [qml.expval(qml.PauliZ(w)) for w in range(GC_NUM_QUBITS)]


# ── Ansatz 2: Rot + ring CNOT ──────────────────────────────────────────────────
def _layer2(W):
    for i in range(GC_NUM_QUBITS):
        qml.Rot(W[i, 0], W[i, 1], W[i, 2], wires=i)
    for j in range(GC_NUM_QUBITS - 1):
        qml.CNOT(wires=[j, j+1])
    qml.CNOT(wires=[GC_NUM_QUBITS-1, 0])

@qml.qnode(dev_qnn, interface='torch')
def qnode_a2(inputs, weights):
    qml.AmplitudeEmbedding(inputs, wires=range(GC_NUM_QUBITS),
                           pad_with=0.0, normalize=True)
    for W in weights:
        _layer2(W)
    return [qml.expval(qml.PauliZ(w)) for w in range(GC_NUM_QUBITS)]


# ── Ansatz 3: Double Rot + skip CNOT (StronglyEntangling-style) ────────────────
def _layer3(W):
    for i in range(GC_NUM_QUBITS):
        qml.Rot(W[i, 0], W[i, 1], W[i, 2], wires=i)
    for j in range(GC_NUM_QUBITS - 1):
        qml.CNOT(wires=[j, j+1])
    qml.CNOT(wires=[GC_NUM_QUBITS-1, 0])
    for i in range(GC_NUM_QUBITS):
        qml.Rot(W[i, 0], W[i, 1], W[i, 2], wires=i)
    for j in range(GC_NUM_QUBITS - 2):
        qml.CNOT(wires=[j, j+2])
    qml.CNOT(wires=[GC_NUM_QUBITS-2, 0])
    qml.CNOT(wires=[GC_NUM_QUBITS-1, 1])

@qml.qnode(dev_qnn, interface='torch')
def qnode_a3(inputs, weights):
    qml.AmplitudeEmbedding(inputs, wires=range(GC_NUM_QUBITS),
                           pad_with=0.0, normalize=True)
    for W in weights:
        _layer3(W)
    return [qml.expval(qml.PauliZ(w)) for w in range(GC_NUM_QUBITS)]


ANSATZES = {
    'Ansatz1': (qnode_a1, {'weights': (GC_NUM_LAYERS, GC_NUM_QUBITS)}),
    'Ansatz2': (qnode_a2, {'weights': (GC_NUM_LAYERS, GC_NUM_QUBITS, 3)}),
    'Ansatz3': (qnode_a3, {'weights': (GC_NUM_LAYERS, GC_NUM_QUBITS, 3)}),
}

# Print circuits
x_d = torch.zeros(N_FEATURES)
for name, (qnode, ws) in ANSATZES.items():
    wshape = list(ws['weights'])
    w_d = torch.zeros(wshape)
    print(f'\n── {name} ──')
    print(qml.draw(qnode)(x_d, w_d))

print('\nAll 3 ansatze defined.')

class QNNModel(nn.Module):
    """Hybrid QNN: Linear(input→qubits) → VQC → Linear(qubits→1)."""
    def __init__(self, name, qnode, weight_shapes, input_dim):
        super().__init__()
        self.name       = name
        self.clayer_in  = nn.Linear(input_dim, GC_NUM_QUBITS)
        self.qlayer     = qml.qnn.TorchLayer(qnode, weight_shapes)
        self.clayer_out = nn.Linear(GC_NUM_QUBITS, 1)

    def forward(self, x):
        x = self.clayer_in(x)
        x = self.qlayer(x)
        return self.clayer_out(x).flatten()


def make_loaders_qnn(X_tr, y_tr, X_val, y_val, target_idx):
    """
    FIX: builds train_dl and val_dl only (no test_dl). Per-epoch monitoring
    during training now watches validation loss, never test loss — the test
    set is not touched anywhere in this function. Final test-set evaluation
    happens once, post-hoc, via predict_qnn() in Cell 11, after the ansatz
    has already been selected using validation performance.
    """
    X_tr_t  = torch.tensor(X_tr, dtype=torch.float32)
    y_tr_t  = torch.tensor(y_tr[:, target_idx], dtype=torch.float32)
    X_val_t = torch.tensor(X_val, dtype=torch.float32)
    y_val_t = torch.tensor(y_val[:, target_idx], dtype=torch.float32)
    train_dl = DataLoader(TensorDataset(X_tr_t, y_tr_t),
                          batch_size=GC_BATCH_SIZE, shuffle=True, drop_last=True)
    val_dl   = DataLoader(TensorDataset(X_val_t, y_val_t),
                          batch_size=GC_BATCH_SIZE, shuffle=False, drop_last=True)
    return train_dl, val_dl


def train_single_target(model, train_dl, val_dl, n_epochs, lr,
                         n_batches, optimizer_class=torch.optim.SGD):
    """Per-epoch loss logging now uses val_dl (was test_dl) — see make_loaders_qnn."""
    criterion = nn.MSELoss()
    optimizer = optimizer_class(model.parameters(), lr=lr)
    stats = []
    model.train()
    for epoch in range(n_epochs):
        t_epoch  = time.perf_counter()
        dl_iter  = iter(train_dl)
        run_loss = 0.0
        for _ in range(n_batches):
            try:
                Xb, yb = next(dl_iter)
            except StopIteration:
                dl_iter = iter(train_dl)
                Xb, yb = next(dl_iter)
            optimizer.zero_grad()
            loss = criterion(model(Xb), yb)
            loss.backward()
            optimizer.step()
            run_loss += loss.item()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for Xb, yb in val_dl:
                val_loss += criterion(model(Xb), yb).item()
        model.train()

        stats.append({
            'Epoch':      epoch + 1,
            'Train Loss': run_loss / n_batches,
            'Val Loss':   val_loss / max(len(val_dl), 1),
            'Epoch Time': time.perf_counter() - t_epoch
        })
    return pd.DataFrame(stats)


def predict_qnn(model, X):
    model.eval()
    with torch.no_grad():
        preds = model(torch.tensor(X, dtype=torch.float32)).numpy()
    return preds


print('QNNModel and training helpers ready (validation-based monitoring).')

import pickle

# FIX: cache filenames changed ('_valsplit' suffix) so the old leakage-prone
# results (selected/reported by test R2 directly) can't be silently reloaded.
QNN_RESULTS_FILE   = 'qnn_results_valsplit.pkl'
QNN_EPOCHTIME_FILE = 'qnn_epoch_times_valsplit.pkl'
QNN_SELECTION_FILE = 'qnn_ansatz_selection_valsplit.pkl'

if os.path.exists(QNN_RESULTS_FILE) and os.path.exists(QNN_EPOCHTIME_FILE):
    with open(QNN_RESULTS_FILE, 'rb') as f:
        qnn_results = pickle.load(f)
    with open(QNN_EPOCHTIME_FILE, 'rb') as f:
        qnn_epoch_times = pickle.load(f)
    print('QNN results loaded from disk.')
    print(f'Keys: {list(qnn_results.keys())[:3]} ...')

else:
    qnn_results     = {}   # (ds_label, ansatz_name, target) -> {'R2_val':[...], 'R2_test':[...], ...}
    qnn_epoch_times = {}

    # NOTE: uses the '_qnn' 60/20/20 split from Cell 3 (preprocess_with_val),
    # NOT X_tr_tps/X_te_tps — those stay reserved for the kernel (Cell 7/8)
    # and classical baselines (Cell 6), which do not need a validation split.
    for ds_label, X_tr, X_val, X_te, y_tr, y_val, y_te, target_names in [
        ('TPS', X_trqnn_tps, X_valqnn_tps, X_teqnn_tps, y_trqnn_tps, y_valqnn_tps, y_teqnn_tps, tps_target_names),
        ('PS',  X_trqnn_ps,  X_valqnn_ps,  X_teqnn_ps,  y_trqnn_ps,  y_valqnn_ps,  y_teqnn_ps,  ps_target_names),
    ]:
        print(f"\n{'='*55}")
        print(f'  QNN — Dataset: {ds_label}')
        print(f"{'='*55}")

        for ansatz_name, (qnode, wshapes) in ANSATZES.items():
            all_r2_val,   all_r2_test   = {t: [] for t in target_names}, {t: [] for t in target_names}
            all_rmse_val, all_rmse_test = {t: [] for t in target_names}, {t: [] for t in target_names}
            all_mae_val,  all_mae_test  = {t: [] for t in target_names}, {t: [] for t in target_names}
            all_mape_val, all_mape_test = {t: [] for t in target_names}, {t: [] for t in target_names}
            epoch_times_all = []

            print(f'\n  {ansatz_name} — {N_REPEAT_ANSATZ} runs ...')

            for run_idx in trange(N_REPEAT_ANSATZ,
                                  desc=f'{ds_label}/{ansatz_name}'):
                run_times = []
                for ti, tname in enumerate(target_names):
                    train_dl, val_dl = make_loaders_qnn(
                        X_tr, y_tr, X_val, y_val, ti)
                    model = QNNModel(ansatz_name, qnode, wshapes,
                                     input_dim=X_tr.shape[1])
                    stats_df = train_single_target(
                        model, train_dl, val_dl,
                        GC_EPOCHS, GC_LR_QNN, GC_BATCHES_PER_EPOCH,
                        optimizer_class=torch.optim.SGD)
                    run_times.append(stats_df['Epoch Time'].mean())

                    # Validation metrics — used ONLY for ansatz selection below
                    preds_val = predict_qnn(model, X_val)
                    m_val = evaluate_metrics(y_val[:, ti], preds_val)
                    all_r2_val[tname].append(m_val['R2'])
                    all_rmse_val[tname].append(m_val['RMSE'])
                    all_mae_val[tname].append(m_val['MAE'])
                    all_mape_val[tname].append(m_val['MAPE'])

                    # Test metrics — computed and stored now (so we don't need
                    # to retrain later), but not used for selection at all.
                    preds_test = predict_qnn(model, X_te)
                    m_test = evaluate_metrics(y_te[:, ti], preds_test)
                    all_r2_test[tname].append(m_test['R2'])
                    all_rmse_test[tname].append(m_test['RMSE'])
                    all_mae_test[tname].append(m_test['MAE'])
                    all_mape_test[tname].append(m_test['MAPE'])

                epoch_times_all.append(np.mean(run_times))

            for tname in target_names:
                key = (ds_label, ansatz_name, tname)
                qnn_results[key] = {
                    'R2_val': all_r2_val[tname],     'R2_test': all_r2_test[tname],
                    'RMSE_val': all_rmse_val[tname],  'RMSE_test': all_rmse_test[tname],
                    'MAE_val': all_mae_val[tname],    'MAE_test': all_mae_test[tname],
                    'MAPE_val': all_mape_val[tname],  'MAPE_test': all_mape_test[tname],
                }
            qnn_epoch_times[(ds_label, ansatz_name)] = epoch_times_all

            print(f'  {ansatz_name} avg epoch: {np.mean(epoch_times_all):.2f}s')
            for tname in target_names:
                v_val  = qnn_results[(ds_label, ansatz_name, tname)]['R2_val']
                v_test = qnn_results[(ds_label, ansatz_name, tname)]['R2_test']
                print(f'    {tname}: VAL R2 = {np.mean(v_val):.4f} ± {np.std(v_val):.4f}  '
                      f'(test R2, not yet used for selection: {np.mean(v_test):.4f} ± {np.std(v_test):.4f})')

            with open(QNN_RESULTS_FILE, 'wb') as f:
                pickle.dump(qnn_results, f)
            with open(QNN_EPOCHTIME_FILE, 'wb') as f:
                pickle.dump(qnn_epoch_times, f)
            print(f'  Checkpoint saved after {ansatz_name}.')

    print('\nAll QNN runs complete.')

# ══════════════════════════════════════════════════════════════════════════════
# ANSATZ SELECTION — decided by VALIDATION median R², never by test R².
# This is the step reviewers flagged as missing. The chosen ansatz's TEST R²
# (already computed and stored above) is what gets reported as the final,
# generalization-estimate number in the manuscript.
# ══════════════════════════════════════════════════════════════════════════════
qnn_ansatz_selection = {}   # (ds_label, target) -> selected ansatz name

for ds_label, target_names in [('TPS', tps_target_names), ('PS', ps_target_names)]:
    print(f"\n{'='*55}")
    print(f'  Ansatz selection (by validation R²) — {ds_label}')
    print(f"{'='*55}")
    for tname in target_names:
        val_medians = {
            ansatz_name: np.median(qnn_results[(ds_label, ansatz_name, tname)]['R2_val'])
            for ansatz_name in ANSATZES
        }
        best_ansatz = max(val_medians, key=val_medians.get)
        qnn_ansatz_selection[(ds_label, tname)] = best_ansatz

        test_r2_selected = qnn_results[(ds_label, best_ansatz, tname)]['R2_test']
        print(f'  {tname:12s} -> selected {best_ansatz} '
              f'(val R² median={val_medians[best_ansatz]:.4f}) | '
              f'reported test R² = {np.mean(test_r2_selected):.4f} ± {np.std(test_r2_selected):.4f}')

with open(QNN_SELECTION_FILE, 'wb') as f:
    pickle.dump(qnn_ansatz_selection, f)
print(f'\nSelection saved to {QNN_SELECTION_FILE}.')
print('\nUse qnn_ansatz_selection[(ds_label, target)] and qnn_results[(ds_label, selected_ansatz, target)]'
      "['R2_test'] downstream (Section 3.2 tables, Figure 2, noise/ZNE study, screening) "
      'instead of picking whichever ansatz happens to have the best test R2.')




GC_HIDDEN_OUT_DIM = 2

class QLSTMCell(nn.Module):
    """Parameterized QLSTM cell — accepts any ansatz's (qnode, weight_shapes)
    pair from ANSATZES, matching QNNModel's pattern, so the same class can be
    trained with Ansatz1, Ansatz2, or Ansatz3 gates. Previously this was
    hardcoded to a single Ansatz-2-style circuit (qnode_scr/WSHAPES_SCR),
    which made an honest per-ansatz comparison impossible."""
    def __init__(self, input_dim, qnode, wshapes):
        super().__init__()
        self.hs = GC_HIDDEN_OUT_DIM
        self.ci = nn.Linear(input_dim + self.hs, GC_NUM_QUBITS)
        self.VF = qml.qnn.TorchLayer(qnode, wshapes)   # forget gate
        self.VI = qml.qnn.TorchLayer(qnode, wshapes)   # input gate
        self.VU = qml.qnn.TorchLayer(qnode, wshapes)   # update/candidate gate
        self.VO = qml.qnn.TorchLayer(qnode, wshapes)   # output gate
        self.co = nn.Linear(GC_NUM_QUBITS, self.hs)

    def forward(self, x_t, h, c):
        v = torch.cat([h, x_t], dim=1)
        y = self.ci(v)
        f = torch.sigmoid(self.co(self.VF(y)))
        i = torch.sigmoid(self.co(self.VI(y)))
        g = torch.tanh(   self.co(self.VU(y)))
        o = torch.sigmoid(self.co(self.VO(y)))
        c = f * c + i * g
        h = o * torch.tanh(c)
        return h, c


class QLSTM(nn.Module):
    """Parameterized QLSTM — takes ansatz_name + the matching (qnode, wshapes)
    from ANSATZES, exactly like QNNModel does. Single time step (seq_len=1),
    unchanged from the original design — the manuscript already documents
    that the input descriptors have no temporal structure."""
    def __init__(self, ansatz_name, qnode, wshapes, input_dim):
        super().__init__()
        self.name = ansatz_name
        self.cell = QLSTMCell(input_dim, qnode, wshapes)
        self.fc   = nn.Linear(GC_HIDDEN_OUT_DIM, 1)

    def forward(self, x):
        b = x.shape[0]
        h = torch.zeros(b, GC_HIDDEN_OUT_DIM)
        c = torch.zeros(b, GC_HIDDEN_OUT_DIM)
        for t in range(x.shape[1]):
            h, c = self.cell(x[:, t, :], h, c)
        return self.fc(h).flatten()


def make_loaders_qlstm(X_tr, y_tr, X_val, y_val, target_idx):
    """Mirrors make_loaders_qnn from the QNN validation-split fix — train/val
    split only, test set never touched during this phase."""
    X_tr_t  = torch.tensor(X_tr, dtype=torch.float32).unsqueeze(1)
    y_tr_t  = torch.tensor(y_tr[:, target_idx], dtype=torch.float32)
    X_val_t = torch.tensor(X_val, dtype=torch.float32).unsqueeze(1)
    y_val_t = torch.tensor(y_val[:, target_idx], dtype=torch.float32)
    train_dl = DataLoader(TensorDataset(X_tr_t, y_tr_t), batch_size=GC_BATCH_SIZE,
                          shuffle=True, drop_last=True)
    val_dl   = DataLoader(TensorDataset(X_val_t, y_val_t), batch_size=GC_BATCH_SIZE,
                          shuffle=False, drop_last=True)
    return train_dl, val_dl


def train_qlstm_valsplit(model, train_dl, n_epochs, lr, n_batches):
    opt = torch.optim.Adagrad(model.parameters(), lr=lr)
    lf = nn.MSELoss(); model.train()
    for _ in range(n_epochs):
        dl_iter = iter(train_dl)
        for _ in range(n_batches):
            try:
                Xb, yb = next(dl_iter)
            except StopIteration:
                dl_iter = iter(train_dl)
                Xb, yb = next(dl_iter)
            opt.zero_grad()
            loss = lf(model(Xb), yb)
            loss.backward()
            opt.step()
    return model


def predict_qlstm(model, X):
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(X, dtype=torch.float32).unsqueeze(1)).numpy()


print('QLSTM (parameterized) model class and training helpers ready.')
print(f'Hidden/output dim: {GC_HIDDEN_OUT_DIM}, qubits per gate circuit: {GC_NUM_QUBITS}')
print('Each of the 4 gates (forget/input/update/output) gets its own independently-')
print('initialized quantum layer, built from whichever ansatz is passed to QLSTM().')

QLSTM_RESULTS_FILE = 'qlstm_results_valsplit.pkl'
QLSTM_SELECTION_FILE = 'qlstm_ansatz_selection_valsplit.pkl'

if os.path.exists(QLSTM_RESULTS_FILE):
    with open(QLSTM_RESULTS_FILE, 'rb') as f:
        qlstm_results = pickle.load(f)
    print('QLSTM results loaded from disk.')
else:
    qlstm_results = {}  # (ds_label, ansatz_name, target) -> {'R2_val':[...], 'R2_test':[...]}

    for ds_label, X_tr, X_val, X_te, y_tr, y_val, y_te, target_names in [
        ('TPS', X_trqnn_tps, X_valqnn_tps, X_teqnn_tps, y_trqnn_tps, y_valqnn_tps, y_teqnn_tps, tps_target_names),
        ('PS',  X_trqnn_ps,  X_valqnn_ps,  X_teqnn_ps,  y_trqnn_ps,  y_valqnn_ps,  y_teqnn_ps,  ps_target_names),
    ]:
        print(f"\n{'='*55}\n  QLSTM — Dataset: {ds_label}\n{'='*55}")

        for ansatz_name in ['Ansatz1', 'Ansatz2', 'Ansatz3']:
            # NOTE: your QLSTMCell needs to accept which ansatz's circuit to
            # use internally for its VF/VI/VU/VO gates — if your current
            # QLSTM class hardcodes Ansatz2's _layer2 circuit, you'll need
            # to parameterize it the same way ANSATZES does for QNN before
            # this loop can actually vary the ansatz. Flag this to me if
            # your QLSTMCell isn't already built that way.
            all_r2_val, all_r2_test = {t: [] for t in target_names}, {t: [] for t in target_names}

            print(f'\n  {ansatz_name} — {N_REPEAT_ANSATZ} runs ...')
            for run_idx in trange(N_REPEAT_ANSATZ, desc=f'{ds_label}/{ansatz_name}'):
                for ti, tname in enumerate(target_names):
                    train_dl, val_dl = make_loaders_qlstm(X_tr, y_tr, X_val, y_val, ti)
                    model = QLSTMScr(X_tr.shape[1])  # or your ansatz-parameterized constructor
                    train_qlstm_valsplit(model, train_dl, GC_EPOCHS, GC_LR_QLSTM, GC_BATCHES_PER_EPOCH)

                    preds_val = predict_qlstm(model, X_val)
                    all_r2_val[tname].append(evaluate_metrics(y_val[:, ti], preds_val)['R2'])
                    preds_test = predict_qlstm(model, X_te)
                    all_r2_test[tname].append(evaluate_metrics(y_te[:, ti], preds_test)['R2'])

            for tname in target_names:
                qlstm_results[(ds_label, ansatz_name, tname)] = {
                    'R2_val': all_r2_val[tname], 'R2_test': all_r2_test[tname]
                }
            with open(QLSTM_RESULTS_FILE, 'wb') as f:
                pickle.dump(qlstm_results, f)
            print(f'  {ansatz_name} checkpoint saved.')

# ── Selection by validation R2, same as QNN ──────────────────────────────────
qlstm_ansatz_selection = {}
for ds_label, target_names in [('TPS', tps_target_names), ('PS', ps_target_names)]:
    for tname in target_names:
        val_medians = {a: np.median(qlstm_results[(ds_label, a, tname)]['R2_val']) for a in ['Ansatz1','Ansatz2','Ansatz3']}
        best = max(val_medians, key=val_medians.get)
        qlstm_ansatz_selection[(ds_label, tname)] = best
        test_r2 = qlstm_results[(ds_label, best, tname)]['R2_test']
        print(f"{ds_label}/{tname} -> {best} (val={val_medians[best]:.4f}, test={np.mean(test_r2):.4f}±{np.std(test_r2):.4f})")

with open(QLSTM_SELECTION_FILE, 'wb') as f:
    pickle.dump(qlstm_ansatz_selection, f)

# ══════════════════════════════════════════════════════════════════════════════
# Noise sensitivity + ZNE, generalized to all 4 targets x 2 datasets, each using
# the ansatz Cell 11 actually selected for it (qnn_ansatz_selection). Builds on
# the verified single-target (TPS/GSA, Ansatz3) fix -- same physical-gate-level
# noise, same genuine unitary folding, now dispatched across Ansatz1/2/3.
# ══════════════════════════════════════════════════════════════════════════════

# ---- Shared building blocks ----
def rot_decomp(phi, theta, omega, wires, dagger=False):
    if not dagger:
        return [('RZ', phi, wires), ('RY', theta, wires), ('RZ', omega, wires)]
    else:
        return [('RZ', -omega, wires), ('RY', -theta, wires), ('RZ', -phi, wires)]

def apply_ops_with_noise(ops, gamma):
    for name, angle, wires in ops:
        (qml.RZ if name == 'RZ' else qml.RY)(angle, wires=wires)
        if gamma > 0:
            qml.DepolarizingChannel(gamma, wires=wires)

def apply_cnot_with_noise(w1, w2, gamma):
    qml.CNOT(wires=[w1, w2])
    if gamma > 0:
        qml.DepolarizingChannel(gamma, wires=w1)
        qml.DepolarizingChannel(gamma, wires=w2)

def cnot_section(pairs, gamma, dagger):
    for (a, b) in (list(reversed(pairs)) if dagger else pairs):
        apply_cnot_with_noise(a, b, gamma)

RING_PAIRS = [(j, j+1) for j in range(GC_NUM_QUBITS-1)] + [(GC_NUM_QUBITS-1, 0)]
SKIP_PAIRS = [(j, j+2) for j in range(GC_NUM_QUBITS-2)] + [(GC_NUM_QUBITS-2, 0), (GC_NUM_QUBITS-1, 1)]

# ---- Ansatz 1: RX + ring CNOT ----
def rx_section(W, gamma, dagger):
    for i in range(GC_NUM_QUBITS):
        angle = -W[i] if dagger else W[i]
        qml.RX(angle, wires=i)
        if gamma > 0:
            qml.DepolarizingChannel(gamma, wires=i)

def sub_block_1(W, gamma, dagger):
    if not dagger:
        rx_section(W, gamma, False); cnot_section(RING_PAIRS, gamma, False)
    else:
        cnot_section(RING_PAIRS, gamma, True); rx_section(W, gamma, True)

def layer1_folded(W, gamma, fold):
    sub_block_1(W, gamma, False)
    for _ in range((fold - 1) // 2):
        sub_block_1(W, gamma, True); sub_block_1(W, gamma, False)

# ---- Ansatz 2: Rot (decomposed) + ring CNOT ----
def rot_section(W, gamma, dagger):
    for i in range(GC_NUM_QUBITS):
        apply_ops_with_noise(rot_decomp(W[i,0], W[i,1], W[i,2], wires=i, dagger=dagger), gamma)

def sub_block_2(W, gamma, dagger):
    if not dagger:
        rot_section(W, gamma, False); cnot_section(RING_PAIRS, gamma, False)
    else:
        cnot_section(RING_PAIRS, gamma, True); rot_section(W, gamma, True)

def layer2_folded(W, gamma, fold):
    sub_block_2(W, gamma, False)
    for _ in range((fold - 1) // 2):
        sub_block_2(W, gamma, True); sub_block_2(W, gamma, False)

# ---- Ansatz 3: double Rot (decomposed) + ring/skip CNOT ----
def sub_block_3(W, pairs, gamma, dagger):
    if not dagger:
        rot_section(W, gamma, False); cnot_section(pairs, gamma, False)
    else:
        cnot_section(pairs, gamma, True); rot_section(W, gamma, True)

def folded_block_3(W, pairs, gamma, fold):
    sub_block_3(W, pairs, gamma, False)
    for _ in range((fold - 1) // 2):
        sub_block_3(W, pairs, gamma, True); sub_block_3(W, pairs, gamma, False)

def layer3_folded(W, gamma, fold):
    folded_block_3(W, RING_PAIRS, gamma, fold)
    folded_block_3(W, SKIP_PAIRS, gamma, fold)

LAYER_FN = {'Ansatz1': layer1_folded, 'Ansatz2': layer2_folded, 'Ansatz3': layer3_folded}

dev_noisy_shared = qml.device('default.mixed', wires=GC_NUM_QUBITS)

def make_noisy_qnode(ansatz_name, gamma, fold):
    layer_fn = LAYER_FN[ansatz_name]
    @qml.qnode(dev_noisy_shared)
    def circuit(inputs, weights):
        qml.AmplitudeEmbedding(inputs, wires=range(GC_NUM_QUBITS), pad_with=0.0, normalize=True)
        for W in weights:
            layer_fn(W, gamma, fold)
        return [qml.expval(qml.PauliZ(w)) for w in range(GC_NUM_QUBITS)]
    return circuit

def predict_noisy(model, X, ansatz_name, gamma, fold):
    with torch.no_grad():
        X_enc = model.clayer_in(torch.tensor(X, dtype=torch.float32)).numpy()
    qnode = make_noisy_qnode(ansatz_name, gamma, fold)
    W_trained = model.qlayer.weights.detach().numpy()
    q_out = np.array([qnode(x, W_trained) for x in X_enc])
    with torch.no_grad():
        preds = model.clayer_out(torch.tensor(q_out, dtype=torch.float32)).numpy().flatten()
    return preds

# ---- Main loop over all 8 (dataset, target) combinations ----
NOISE_SWEEP_LEVELS = [0.0, 0.002, 0.004, 0.006, 0.008, 0.010, 0.014, 0.018, 0.024, 0.030]
FOLD_FACTORS = [1, 3, 5]

all_noise_sweep_rows = []
all_zne_rows = []

for ds_label, X_tr, X_val, X_te, y_tr, y_val, y_te, target_names in [
    ('TPS', X_trqnn_tps, X_valqnn_tps, X_teqnn_tps, y_trqnn_tps, y_valqnn_tps, y_teqnn_tps, tps_target_names),
    ('PS',  X_trqnn_ps,  X_valqnn_ps,  X_teqnn_ps,  y_trqnn_ps,  y_valqnn_ps,  y_teqnn_ps,  ps_target_names),
]:
    for ti, tname in enumerate(target_names):
        ansatz_name = qnn_ansatz_selection[(ds_label, tname)]
        print(f"\n{'='*70}\n  {ds_label}/{tname} -> {ansatz_name}\n{'='*70}")

        train_dl, val_dl = make_loaders_qnn(X_tr, y_tr, X_val, y_val, ti)
        qnode, wshapes = ANSATZES[ansatz_name]
        model = QNNModel(ansatz_name, qnode, wshapes, input_dim=X_tr.shape[1])
        _ = train_single_target(model, train_dl, val_dl, GC_EPOCHS, GC_LR_QNN, GC_BATCHES_PER_EPOCH)

        baseline_r2 = evaluate_metrics(y_te[:, ti], predict_qnn(model, X_te))['R2']
        print(f"  Baseline (clean) test R2 = {baseline_r2:.4f}")

        sweep = []
        for gamma in NOISE_SWEEP_LEVELS:
            preds = predict_noisy(model, X_te, ansatz_name, gamma, fold=1)
            r2 = evaluate_metrics(y_te[:, ti], preds)['R2']
            delta = r2 - baseline_r2
            sweep.append({'gamma': gamma, 'R2': r2, 'Delta': delta})
            all_noise_sweep_rows.append({'Dataset': ds_label, 'Target': tname, 'Ansatz': ansatz_name,
                                          'gamma': gamma, 'Test_R2': r2, 'Delta': delta})
        print(f"  Sweep: " + ", ".join(f"g={s['gamma']:.3f}:R2={s['R2']:.3f}" for s in sweep))

        candidates = [s['gamma'] for s in sweep if -0.15 <= s['Delta'] <= -0.05 and s['gamma'] > 0]
        if candidates:
            base_gamma = min(candidates, key=lambda g: abs(next(s['Delta'] for s in sweep if s['gamma']==g) + 0.10))
        else:
            viable = [s for s in sweep if s['gamma'] > 0 and s['R2'] > 0.3]
            base_gamma = min(viable, key=lambda s: s['R2'])['gamma'] if viable else NOISE_SWEEP_LEVELS[1]
        print(f"  Base gamma selected: {base_gamma}")

        fold_preds, fold_r2 = {}, {}
        for fold in FOLD_FACTORS:
            preds = predict_noisy(model, X_te, ansatz_name, base_gamma, fold)
            fold_preds[fold] = preds
            fold_r2[fold] = evaluate_metrics(y_te[:, ti], preds)['R2']
        print(f"  Fold R2: " + ", ".join(f"{f}x={fold_r2[f]:.4f}" for f in FOLD_FACTORS))

        folds_arr = np.array(FOLD_FACTORS, dtype=float)
        r2_arr = np.array([fold_r2[f] for f in FOLD_FACTORS])
        _, intercept_a = np.polyfit(folds_arr, r2_arr, 1)

        preds_matrix = np.stack([fold_preds[f] for f in FOLD_FACTORS], axis=1)
        preds_zne = np.array([np.polyfit(folds_arr, preds_matrix[i, :], 1)[1] for i in range(preds_matrix.shape[0])])
        r2_zne_pred = evaluate_metrics(y_te[:, ti], preds_zne)['R2']

        print(f"  Method A (metric-level, secondary) : {intercept_a:.4f}"
              f"{'  <-- INVALID (>1)' if intercept_a > 1.0 else ''}")
        print(f"  Method B (prediction-level, PRIMARY): {r2_zne_pred:.4f}  "
              f"(gain {r2_zne_pred - fold_r2[1]:+.4f} over noisy fold=1)")

        all_zne_rows.append({
            'Dataset': ds_label, 'Target': tname, 'Ansatz': ansatz_name, 'Base_Gamma': base_gamma,
            'R2_baseline_clean': baseline_r2,
            'R2_fold1_noisy': fold_r2[1], 'R2_fold3': fold_r2[3], 'R2_fold5': fold_r2[5],
            'R2_ZNE_metric_level': intercept_a, 'Metric_level_valid': intercept_a <= 1.0,
            'R2_ZNE_prediction_level': r2_zne_pred, 'Gain_prediction_level': r2_zne_pred - fold_r2[1],
        })

df_noise_sweep_all = pd.DataFrame(all_noise_sweep_rows)
df_zne_all = pd.DataFrame(all_zne_rows)
df_noise_sweep_all.to_csv('Noise_Sweep_AllTargets.csv', index=False)
df_zne_all.to_csv('ZNE_AllTargets.csv', index=False)

print(f"\n\n{'='*70}\n  SUMMARY — all 8 target/dataset combinations\n{'='*70}")
print(df_zne_all.to_string(index=False))
print("\nSaved: Noise_Sweep_AllTargets.csv, ZNE_AllTargets.csv")

# ============================================================
# CLEAN QNN + RANDOM FOREST + RIDGE STACKING
# ALL 8 TARGETS
#
# Uses the ACTUAL QNN variables/functions from this notebook:
#   X_trqnn_tps, X_valqnn_tps, X_teqnn_tps
#   X_trqnn_ps,  X_valqnn_ps,  X_teqnn_ps
#   y_trqnn_tps, y_valqnn_tps, y_teqnn_tps
#   y_trqnn_ps,  y_valqnn_ps,  y_teqnn_ps
#   ANSATZES
#   QNNModel
#   make_loaders_qnn
#   train_single_target
#   predict_qnn
#
# No noisy QNN is used.
# ============================================================

import numpy as np
import pandas as pd
import torch
import time

from sklearn.model_selection import KFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

# ------------------------------------------------------------
# SETTINGS
# ------------------------------------------------------------

STACK_SEED = 42
N_STACK_FOLDS = 5

# Keep the same QNN training protocol as the main experiment.
STACK_EPOCHS = GC_EPOCHS
STACK_BATCHES_PER_EPOCH = GC_BATCHES_PER_EPOCH
STACK_LR = GC_LR_QNN

np.random.seed(STACK_SEED)
torch.manual_seed(STACK_SEED)

# Validation-selected ansatz from your existing QNN analysis
SELECTED_ANSATZ = {
    ("TPS", "GSA"): "Ansatz3",
    ("TPS", "VSA"): "Ansatz3",
    ("TPS", "UG"):  "Ansatz3",
    ("TPS", "UV"):  "Ansatz2",

    ("PS", "GSA"): "Ansatz2",
    ("PS", "VSA"): "Ansatz1",
    ("PS", "UG"):  "Ansatz3",
    ("PS", "UV"):  "Ansatz1",
}

TARGET_MAP = {
    "TPS": {
        "GSA": "GSA",
        "VSA": "VSA",
        "UG":  "UG at TPS",
        "UV":  "UV at TPS",
    },
    "PS": {
        "GSA": "GSA",
        "VSA": "VSA",
        "UG":  "UG at PS",
        "UV":  "UV at PS",
    }
}


# ============================================================
# DATASET ACCESSOR
# ============================================================

def get_qnn_data(condition):

    if condition == "TPS":

        return (
            X_trqnn_tps,
            X_valqnn_tps,
            X_teqnn_tps,
            y_trqnn_tps,
            y_valqnn_tps,
            y_teqnn_tps,
            tps_target_names
        )

    elif condition == "PS":

        return (
            X_trqnn_ps,
            X_valqnn_ps,
            X_teqnn_ps,
            y_trqnn_ps,
            y_valqnn_ps,
            y_teqnn_ps,
            ps_target_names
        )

    else:
        raise ValueError(f"Unknown condition: {condition}")


# ============================================================
# RANDOM FOREST
# ============================================================

def make_stack_rf():

    return RandomForestRegressor(
        n_estimators=100,
        max_features="sqrt",
        random_state=STACK_SEED,
        n_jobs=-1
    )


# ============================================================
# TRAIN ONE QNN FOR STACKING
#
# For an OOF fold:
#   X_fit/y_fit = QNN training data
#   X_val/y_val = held-out OOF fold
#
# The OOF fold is NOT used for gradient updates.
# ============================================================

def train_stack_qnn(
    X_fit,
    y_fit,
    X_val,
    y_val,
    target_idx,
    ansatz_name,
    seed=42
):

    np.random.seed(seed)
    torch.manual_seed(seed)

    qnode, weight_shapes = ANSATZES[ansatz_name]

    train_dl, val_dl = make_loaders_qnn(
        X_fit,
        y_fit,
        X_val,
        y_val,
        target_idx
    )

    model = QNNModel(
        ansatz_name,
        qnode,
        weight_shapes,
        input_dim=X_fit.shape[1]
    )

    stats = train_single_target(
        model,
        train_dl,
        val_dl,
        STACK_EPOCHS,
        STACK_LR,
        STACK_BATCHES_PER_EPOCH,
        optimizer_class=torch.optim.SGD
    )

    return model, stats


# ============================================================
# METRICS
# ============================================================

def stack_metrics(y_true, y_pred):

    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()

    return {
        "R2": r2_score(y_true, y_pred),
        "RMSE": np.sqrt(
            mean_squared_error(y_true, y_pred)
        ),
        "MAE": mean_absolute_error(
            y_true, y_pred
        )
    }


# ============================================================
# STORAGE
# ============================================================

stack_results = []
stack_oof_results = {}
stack_models = {}


# ============================================================
# RUN ALL 8 TARGETS
# ============================================================

for condition in ["TPS", "PS"]:

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
        target_names
    ) = get_qnn_data(condition)

    print("\n")
    print("=" * 90)
    print(f"CONDITION: {condition}")
    print("=" * 90)

    for target_short in ["GSA", "VSA", "UG", "UV"]:

        target_name = TARGET_MAP[condition][target_short]
        target_idx = target_names.index(target_name)

        ansatz_name = SELECTED_ANSATZ[
            (condition, target_short)
        ]

        print("\n" + "-" * 90)
        print(
            f"{condition} / {target_short}   "
            f"({target_name})   "
            f"{ansatz_name}"
        )
        print("-" * 90)

        y_train_target = y_train[:, target_idx]
        y_test_target  = y_test[:, target_idx]


        # ====================================================
        # 1. 5-FOLD OOF PREDICTIONS
        # ====================================================

        oof_qnn = np.zeros(len(y_train_target))
        oof_rf  = np.zeros(len(y_train_target))

        kfold = KFold(
            n_splits=N_STACK_FOLDS,
            shuffle=True,
            random_state=STACK_SEED
        )

        for fold, (fit_idx, oof_idx) in enumerate(
            kfold.split(X_train),
            start=1
        ):

            print(
                f"\n  Fold {fold}/{N_STACK_FOLDS}"
            )

            X_fit = X_train[fit_idx]
            X_oof = X_train[oof_idx]

            y_fit = y_train[fit_idx]
            y_oof = y_train[oof_idx]


            # ------------------------------------------------
            # RF OOF
            # ------------------------------------------------

            t0 = time.perf_counter()

            rf_fold = make_stack_rf()

            rf_fold.fit(
                X_fit,
                y_fit[:, target_idx]
            )

            pred_rf_oof = rf_fold.predict(X_oof)

            oof_rf[oof_idx] = pred_rf_oof

            rf_time = time.perf_counter() - t0


            # ------------------------------------------------
            # QNN OOF
            # ------------------------------------------------

            print(
                f"    Training {ansatz_name} QNN..."
            )

            t0 = time.perf_counter()

            qnn_fold, stats_fold = train_stack_qnn(
                X_fit,
                y_fit,
                X_oof,
                y_oof,
                target_idx,
                ansatz_name,
                seed=STACK_SEED + fold
            )

            pred_qnn_oof = predict_qnn(
                qnn_fold,
                X_oof
            )

            oof_qnn[oof_idx] = pred_qnn_oof

            qnn_time = time.perf_counter() - t0


            # ------------------------------------------------
            # Fold diagnostics
            # ------------------------------------------------

            r2_qnn_fold = r2_score(
                y_oof[:, target_idx],
                pred_qnn_oof
            )

            r2_rf_fold = r2_score(
                y_oof[:, target_idx],
                pred_rf_oof
            )

            print(
                f"    QNN OOF R2 = {r2_qnn_fold:.4f}"
            )

            print(
                f"    RF  OOF R2 = {r2_rf_fold:.4f}"
            )

            print(
                f"    RF time  = {rf_time:.1f}s"
            )

            print(
                f"    QNN time = {qnn_time:.1f}s"
            )


        # ====================================================
        # 2. OOF META-LEARNER
        # ====================================================

        meta_X = np.column_stack([
            oof_qnn,
            oof_rf
        ])

        ridge = Ridge(alpha=1.0)

        ridge.fit(
            meta_X,
            y_train_target
        )

        pred_stack_oof = ridge.predict(meta_X)

        print("\n  OOF meta-model:")
        print(
            f"    QNN OOF R2   = "
            f"{r2_score(y_train_target, oof_qnn):.4f}"
        )

        print(
            f"    RF OOF R2    = "
            f"{r2_score(y_train_target, oof_rf):.4f}"
        )

        print(
            f"    STACK OOF R2 = "
            f"{r2_score(y_train_target, pred_stack_oof):.4f}"
        )

        print(
            f"    Ridge QNN coefficient = "
            f"{ridge.coef_[0]:.6f}"
        )

        print(
            f"    Ridge RF coefficient  = "
            f"{ridge.coef_[1]:.6f}"
        )

        print(
            f"    Ridge intercept       = "
            f"{ridge.intercept_:.6f}"
        )


        # ====================================================
        # 3. FINAL QNN
        #
        # Train on ALL 60% training data.
        # Existing validation set is retained only for
        # validation-loss monitoring.
        # ====================================================

        print(
            f"\n  Training final {ansatz_name} QNN "
            f"on complete training partition..."
        )

        final_qnn, final_stats = train_stack_qnn(
            X_train,
            y_train,
            X_val,
            y_val,
            target_idx,
            ansatz_name,
            seed=STACK_SEED
        )

        pred_qnn_test = predict_qnn(
            final_qnn,
            X_test
        )


        # ====================================================
        # 4. FINAL RF
        # ====================================================

        print(
            "  Training final Random Forest..."
        )

        final_rf = make_stack_rf()

        final_rf.fit(
            X_train,
            y_train_target
        )

        pred_rf_test = final_rf.predict(
            X_test
        )


        # ====================================================
        # 5. FINAL STACK
        # ====================================================

        test_meta = np.column_stack([
            pred_qnn_test,
            pred_rf_test
        ])

        pred_stack_test = ridge.predict(
            test_meta
        )


        # ====================================================
        # 6. FINAL TEST METRICS
        # ====================================================

        m_qnn = stack_metrics(
            y_test_target,
            pred_qnn_test
        )

        m_rf = stack_metrics(
            y_test_target,
            pred_rf_test
        )

        m_stack = stack_metrics(
            y_test_target,
            pred_stack_test
        )

        gain_rf = (
            m_stack["R2"] -
            m_rf["R2"]
        )

        gain_qnn = (
            m_stack["R2"] -
            m_qnn["R2"]
        )


        # ====================================================
        # PRINT FINAL RESULTS
        # ====================================================

        print("\n  FINAL TEST RESULTS")
        print("  " + "=" * 70)

        print(
            f"  QNN   : "
            f"R2={m_qnn['R2']:.4f} | "
            f"RMSE={m_qnn['RMSE']:.6f} | "
            f"MAE={m_qnn['MAE']:.6f}"
        )

        print(
            f"  RF    : "
            f"R2={m_rf['R2']:.4f} | "
            f"RMSE={m_rf['RMSE']:.6f} | "
            f"MAE={m_rf['MAE']:.6f}"
        )

        print(
            f"  STACK : "
            f"R2={m_stack['R2']:.4f} | "
            f"RMSE={m_stack['RMSE']:.6f} | "
            f"MAE={m_stack['MAE']:.6f}"
        )

        print(
            f"\n  Stack gain vs RF  = "
            f"{gain_rf:+.6f}"
        )

        print(
            f"  Stack gain vs QNN = "
            f"{gain_qnn:+.6f}"
        )

        print(
            f"\n  Ridge:"
            f" QNN={ridge.coef_[0]:.6f},"
            f" RF={ridge.coef_[1]:.6f},"
            f" intercept={ridge.intercept_:.6f}"
        )


        # ====================================================
        # SAVE
        # ====================================================

        stack_results.append({

            "Condition": condition,
            "Target": target_short,
            "Target_Name": target_name,
            "Ansatz": ansatz_name,

            "QNN_R2": m_qnn["R2"],
            "QNN_RMSE": m_qnn["RMSE"],
            "QNN_MAE": m_qnn["MAE"],

            "RF_R2": m_rf["R2"],
            "RF_RMSE": m_rf["RMSE"],
            "RF_MAE": m_rf["MAE"],

            "Stack_R2": m_stack["R2"],
            "Stack_RMSE": m_stack["RMSE"],
            "Stack_MAE": m_stack["MAE"],

            "Stack_Gain_vs_RF": gain_rf,
            "Stack_Gain_vs_QNN": gain_qnn,

            "Ridge_QNN": ridge.coef_[0],
            "Ridge_RF": ridge.coef_[1],
            "Ridge_Intercept": ridge.intercept_
        })


        stack_oof_results[
            (condition, target_short)
        ] = {
            "oof_qnn": oof_qnn,
            "oof_rf": oof_rf,
            "oof_stack": pred_stack_oof,
            "y_train": y_train_target
        }


        stack_models[
            (condition, target_short)
        ] = {
            "qnn": final_qnn,
            "rf": final_rf,
            "ridge": ridge,
            "qnn_test": pred_qnn_test,
            "rf_test": pred_rf_test,
            "stack_test": pred_stack_test,
            "y_test": y_test_target
        }


# ============================================================
# FINAL SUMMARY TABLE
# ============================================================

stack_results_df = pd.DataFrame(
    stack_results
)

print("\n\n")
print("=" * 110)
print("FINAL CLEAN QNN + RF + RIDGE STACKING RESULTS — ALL 8 TARGETS")
print("=" * 110)

display(
    stack_results_df[
        [
            "Condition",
            "Target",
            "Ansatz",
            "QNN_R2",
            "RF_R2",
            "Stack_R2",
            "Stack_Gain_vs_RF",
            "Ridge_QNN",
            "Ridge_RF"
        ]
    ].round(6)
)

# Save
stack_results_df.to_csv(
    "QNN_RF_Ridge_Stacking_All8.csv",
    index=False
)

print(
    "\nSaved: QNN_RF_Ridge_Stacking_All8.csv"
)

# ================================================================
# RECOVERY CELL
# FINAL COMMON-IDENTITY TPS + PS SCREENING
# Loads data -> cleans columns -> aligns MOFs -> common split
# -> prepares standardized arrays for screening
# ================================================================

from pathlib import Path
import numpy as np
import pandas as pd
import random
import torch

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

print("=" * 80)
print("RECOVERY: COMMON-IDENTITY MOF SCREENING")
print("=" * 80)

# ------------------------------------------------
# 1. DATA PATHS
# ------------------------------------------------

DATA_DIR = Path("/home/ashok/SASMITA/Datasets")

TPS_FILE = DATA_DIR / "tps_usable_hydrogen_storage_capacity_gcmc.xlsx"
PS_FILE  = DATA_DIR / "ps_usable_hydrogen_storage_capacity_gcmc.xlsx"

print("\nChecking files...")

print("TPS:", TPS_FILE)
print("    exists =", TPS_FILE.exists())

print("PS :", PS_FILE)
print("    exists =", PS_FILE.exists())

if not TPS_FILE.exists():
    raise FileNotFoundError(f"TPS file not found: {TPS_FILE}")

if not PS_FILE.exists():
    raise FileNotFoundError(f"PS file not found: {PS_FILE}")


# ------------------------------------------------
# 2. LOAD ORIGINAL DATA
# ------------------------------------------------

print("\nLoading Excel files...")

df_tps = pd.read_excel(TPS_FILE)
df_ps  = pd.read_excel(PS_FILE)

print("Raw TPS shape:", df_tps.shape)
print("Raw PS shape :", df_ps.shape)


# ------------------------------------------------
# 3. CLEAN COLUMN NAMES
# ------------------------------------------------
# Your files contain names such as:
# 'Name ', 'Density ', 'UG at TPS ', etc.
# Strip all accidental leading/trailing whitespace.

df_tps.columns = df_tps.columns.astype(str).str.strip()
df_ps.columns  = df_ps.columns.astype(str).str.strip()

print("\nCleaned TPS columns:")
print(df_tps.columns.tolist())

print("\nCleaned PS columns:")
print(df_ps.columns.tolist())


# ------------------------------------------------
# 4. EXPECTED COLUMNS
# ------------------------------------------------

NAME_COL = "Name"

FEATURE_COLS = [
    "Density",
    "VF",
    "PV",
    "LCD",
    "PLD"
]

TPS_TARGET = "UG at TPS"
PS_TARGET  = "UG at PS"

required_tps = [NAME_COL] + FEATURE_COLS + [TPS_TARGET]
required_ps  = [NAME_COL] + FEATURE_COLS + [PS_TARGET]

missing_tps = [c for c in required_tps if c not in df_tps.columns]
missing_ps  = [c for c in required_ps if c not in df_ps.columns]

if missing_tps:
    raise ValueError(f"Missing TPS columns: {missing_tps}")

if missing_ps:
    raise ValueError(f"Missing PS columns: {missing_ps}")

print("\nRequired columns: VERIFIED")


# ------------------------------------------------
# 5. CLEAN MOF IDENTITIES
# ------------------------------------------------

df_tps = df_tps.dropna(subset=[NAME_COL]).copy()
df_ps  = df_ps.dropna(subset=[NAME_COL]).copy()

df_tps[NAME_COL] = (
    df_tps[NAME_COL]
    .astype(str)
    .str.strip()
)

df_ps[NAME_COL] = (
    df_ps[NAME_COL]
    .astype(str)
    .str.strip()
)

# Remove duplicate identities if any
n_tps_before = len(df_tps)
n_ps_before  = len(df_ps)

df_tps = df_tps.drop_duplicates(
    subset=[NAME_COL],
    keep="first"
)

df_ps = df_ps.drop_duplicates(
    subset=[NAME_COL],
    keep="first"
)

print("\nDuplicate handling:")
print("TPS:", n_tps_before, "->", len(df_tps))
print("PS :", n_ps_before,  "->", len(df_ps))


# ------------------------------------------------
# 6. COMMON MOF IDENTITY SET
# ------------------------------------------------

common_names = sorted(
    set(df_tps[NAME_COL]).intersection(
        set(df_ps[NAME_COL])
    )
)

print("\nCommon MOF identities:", len(common_names))

if len(common_names) == 0:
    raise RuntimeError(
        "No common MOF identities found between TPS and PS."
    )

# Align both datasets using EXACTLY the same MOF order
tps_common = (
    df_tps[df_tps[NAME_COL].isin(common_names)]
    .set_index(NAME_COL)
    .loc[common_names]
    .copy()
)

ps_common = (
    df_ps[df_ps[NAME_COL].isin(common_names)]
    .set_index(NAME_COL)
    .loc[common_names]
    .copy()
)

assert list(tps_common.index) == list(ps_common.index)

print("TPS/PS identity alignment: VERIFIED")


# ------------------------------------------------
# 7. REMOVE INCOMPLETE MOFs
# ------------------------------------------------

valid_mask = (
    tps_common[FEATURE_COLS + [TPS_TARGET]]
    .notna()
    .all(axis=1)
    &
    ps_common[FEATURE_COLS + [PS_TARGET]]
    .notna()
    .all(axis=1)
)

n_before = len(tps_common)

tps_common = tps_common.loc[valid_mask].copy()
ps_common  = ps_common.loc[valid_mask].copy()

print("\nComplete-data filtering:")
print("Before:", n_before)
print("After :", len(tps_common))
print("Removed:", n_before - len(tps_common))


# ------------------------------------------------
# 8. FINAL COMMON IDENTITY ARRAY
# ------------------------------------------------

screen_names = np.array(tps_common.index)

assert np.array_equal(
    screen_names,
    np.array(ps_common.index)
)

print("\nFinal common MOFs:", len(screen_names))


# ------------------------------------------------
# 9. RAW FEATURES AND TARGETS
# ------------------------------------------------

X_tps_raw = (
    tps_common[FEATURE_COLS]
    .values
    .astype(np.float32)
)

X_ps_raw = (
    ps_common[FEATURE_COLS]
    .values
    .astype(np.float32)
)

y_tps_raw = (
    tps_common[TPS_TARGET]
    .values
    .astype(np.float32)
)

y_ps_raw = (
    ps_common[PS_TARGET]
    .values
    .astype(np.float32)
)

print("\nArrays:")
print("X TPS:", X_tps_raw.shape)
print("X PS :", X_ps_raw.shape)
print("y TPS:", y_tps_raw.shape)
print("y PS :", y_ps_raw.shape)


# ------------------------------------------------
# 10. COMMON 60 / 20 / 20 IDENTITY SPLIT
# ------------------------------------------------
# IMPORTANT:
# Exactly the same indices are used for TPS and PS.

all_idx = np.arange(len(screen_names))

train_idx, temp_idx = train_test_split(
    all_idx,
    test_size=0.40,
    random_state=42,
    shuffle=True
)

val_idx, test_idx = train_test_split(
    temp_idx,
    test_size=0.50,
    random_state=42,
    shuffle=True
)

print("\nCOMMON IDENTITY SPLIT")
print("-" * 40)
print("Training   :", len(train_idx))
print("Validation :", len(val_idx))
print("Test       :", len(test_idx))
print("Total      :", len(screen_names))

assert len(train_idx) + len(val_idx) + len(test_idx) == len(screen_names)

assert len(set(train_idx) & set(val_idx)) == 0
assert len(set(train_idx) & set(test_idx)) == 0
assert len(set(val_idx) & set(test_idx)) == 0


# ------------------------------------------------
# 11. STANDARDIZATION
# ------------------------------------------------
# Fit scalers ONLY on the common training partition.

xscaler_tps = StandardScaler()
xscaler_ps  = StandardScaler()

yscaler_tps = StandardScaler()
yscaler_ps  = StandardScaler()


X_tps = np.empty_like(X_tps_raw)
X_ps  = np.empty_like(X_ps_raw)

y_tps = np.empty_like(y_tps_raw)
y_ps  = np.empty_like(y_ps_raw)


# TPS features
X_tps[train_idx] = xscaler_tps.fit_transform(
    X_tps_raw[train_idx]
)

X_tps[val_idx] = xscaler_tps.transform(
    X_tps_raw[val_idx]
)

X_tps[test_idx] = xscaler_tps.transform(
    X_tps_raw[test_idx]
)


# PS features
X_ps[train_idx] = xscaler_ps.fit_transform(
    X_ps_raw[train_idx]
)

X_ps[val_idx] = xscaler_ps.transform(
    X_ps_raw[val_idx]
)

X_ps[test_idx] = xscaler_ps.transform(
    X_ps_raw[test_idx]
)


# TPS UG
y_tps[train_idx] = yscaler_tps.fit_transform(
    y_tps_raw[train_idx].reshape(-1, 1)
).ravel()

y_tps[val_idx] = yscaler_tps.transform(
    y_tps_raw[val_idx].reshape(-1, 1)
).ravel()

y_tps[test_idx] = yscaler_tps.transform(
    y_tps_raw[test_idx].reshape(-1, 1)
).ravel()


# PS UG
y_ps[train_idx] = yscaler_ps.fit_transform(
    y_ps_raw[train_idx].reshape(-1, 1)
).ravel()

y_ps[val_idx] = yscaler_ps.transform(
    y_ps_raw[val_idx].reshape(-1, 1)
).ravel()

y_ps[test_idx] = yscaler_ps.transform(
    y_ps_raw[test_idx].reshape(-1, 1)
).ravel()


# ------------------------------------------------
# 12. SANITY CHECK
# ------------------------------------------------

print("\n" + "=" * 80)
print("RECOVERY CHECK")
print("=" * 80)

print("Common identities aligned :", 
      np.array_equal(
          np.array(tps_common.index),
          np.array(ps_common.index)
      ))

print("Feature count              :", len(FEATURE_COLS))

print("TPS features               :", X_tps.shape)
print("PS features                :", X_ps.shape)

print("TPS UG target              :", y_tps.shape)
print("PS UG target               :", y_ps.shape)

print("\nSelected QNN models:")
print("TPS UG -> Ansatz3")
print("PS UG  -> Ansatz3")

print("\nSplit:")
print(f"Train = {len(train_idx)}")
print(f"Val   = {len(val_idx)}")
print(f"Test  = {len(test_idx)}")

print("\n" + "=" * 80)
print("RECOVERY COMPLETE — READY FOR SCREENING")
print("=" * 80)

# ================================================================
# FINAL COMMON-IDENTITY MOF SCREENING
# EXACT NOTEBOOK TRAINING FUNCTION
# TPS + PS | UG | ANSATZ 3 | 5 SEEDS
# ================================================================

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

SEEDS_SCREEN = [42, 43, 44, 45, 46]

print("=" * 80)
print("FINAL COMMON-IDENTITY MOF SCREENING")
print("=" * 80)

# ----------------------------------------------------------------
# 1. BASIC CHECKS
# ----------------------------------------------------------------

print("\nRecovery:")
print("-" * 80)
print("X TPS:", X_tps.shape)
print("X PS :", X_ps.shape)
print("y TPS:", y_tps.shape)
print("y PS :", y_ps.shape)

print("\nSplit:")
print("Train:", len(train_idx))
print("Val  :", len(val_idx))
print("Test :", len(test_idx))

print("\nSelected ansatz:")
print("TPS UG:", UG_TPS_ANSATZ)
print("PS UG :", UG_PS_ANSATZ)

# Your notebook uses "Ansatz 3" in the selection variable,
# while ANSATZES uses "Ansatz3".
TPS_ANSATZ = "Ansatz3"
PS_ANSATZ  = "Ansatz3"

assert TPS_ANSATZ in ANSATZES
assert PS_ANSATZ in ANSATZES

# ----------------------------------------------------------------
# 2. CRITICAL FIX:
#    train_screening_qnn() expects y to be 2-D:
#
#        y_tr[:, target_idx]
#
#    Therefore use (N,1), not (N,).
# ----------------------------------------------------------------

y_tps_2d = np.asarray(
    y_tps_scaled
).reshape(-1, 1)

y_ps_2d = np.asarray(
    y_ps_scaled
).reshape(-1, 1)

print("\nTarget arrays passed to train_screening_qnn:")
print("TPS:", y_tps_2d.shape)
print("PS :", y_ps_2d.shape)

assert y_tps_2d.ndim == 2
assert y_ps_2d.ndim == 2

# ----------------------------------------------------------------
# 3. TRAINING ARRAYS
# ----------------------------------------------------------------

X_tps_train = X_tps_scaled[train_idx]
X_ps_train  = X_ps_scaled[train_idx]

y_tps_train = y_tps_2d[train_idx]
y_ps_train  = y_ps_2d[train_idx]

X_tps_test = X_tps_scaled[test_idx]
X_ps_test  = X_ps_scaled[test_idx]

print("\nTraining arrays:")
print("TPS X:", X_tps_train.shape)
print("TPS y:", y_tps_train.shape)
print("PS X :", X_ps_train.shape)
print("PS y :", y_ps_train.shape)

# ----------------------------------------------------------------
# 4. GET COMMON TEST NAMES
#
# IMPORTANT:
# test_idx belongs to the aligned recovery arrays.
# We therefore construct the identity vector from the same
# canonical common-name order rather than independently indexing
# the original TPS/PS dataframes.
# ----------------------------------------------------------------

tps_names = (
    df_tps["Name"]
    .astype(str)
    .str.strip()
    .values
)

ps_names = (
    df_ps["Name"]
    .astype(str)
    .str.strip()
    .values
)

# Find the common identity order.
#
# Since the recovery constructed X_tps/X_ps after identity
# alignment, use TPS name order as the canonical identity list.
#
# Verify that both datasets contain exactly the same identities.

assert set(tps_names) == set(ps_names)

common_name_order = tps_names.copy()

assert len(common_name_order) == len(X_tps)

screen_names = common_name_order[test_idx]

assert len(screen_names) == len(test_idx)

print("\nCommon test identities:", len(screen_names))

# ----------------------------------------------------------------
# 5. GCMC TEST TARGETS
# ----------------------------------------------------------------

gcmc_tps = np.asarray(
    y_tps[test_idx]
)

gcmc_ps = np.asarray(
    y_ps[test_idx]
)

# ----------------------------------------------------------------
# 6. HELPER TO EXTRACT PREDICTION
# ----------------------------------------------------------------

def extract_screen_prediction(result, X_test):

    # ------------------------------------------------------------
    # Direct tensor / numpy prediction
    # ------------------------------------------------------------

    if isinstance(result, torch.Tensor):

        arr = (
            result.detach()
            .cpu()
            .numpy()
            .ravel()
        )

        if len(arr) == len(X_test):
            return arr

    if isinstance(result, np.ndarray):

        arr = result.ravel()

        if len(arr) == len(X_test):
            return arr

    # ------------------------------------------------------------
    # Dictionary
    # ------------------------------------------------------------

    if isinstance(result, dict):

        # First search likely prediction keys
        for key in [
            "pred_test",
            "prediction",
            "predictions",
            "pred",
            "y_pred",
            "pred_qnn_test"
        ]:

            if key in result:

                obj = result[key]

                if isinstance(obj, torch.Tensor):

                    arr = (
                        obj.detach()
                        .cpu()
                        .numpy()
                        .ravel()
                    )

                    if len(arr) == len(X_test):
                        return arr

                try:

                    arr = np.asarray(obj).ravel()

                    if len(arr) == len(X_test):
                        return arr

                except Exception:
                    pass

        # Search for model
        for obj in result.values():

            if isinstance(obj, torch.nn.Module):

                obj.eval()

                with torch.no_grad():

                    pred = obj(
                        torch.tensor(
                            X_test,
                            dtype=torch.float32
                        )
                    )

                return (
                    pred.detach()
                    .cpu()
                    .numpy()
                    .ravel()
                )

    # ------------------------------------------------------------
    # Tuple / list
    # ------------------------------------------------------------

    if isinstance(result, (tuple, list)):

        # First search predictions
        for obj in result:

            if isinstance(obj, torch.Tensor):

                arr = (
                    obj.detach()
                    .cpu()
                    .numpy()
                    .ravel()
                )

                if len(arr) == len(X_test):
                    return arr

            elif isinstance(obj, np.ndarray):

                arr = obj.ravel()

                if len(arr) == len(X_test):
                    return arr

            else:

                try:

                    arr = np.asarray(obj).ravel()

                    if len(arr) == len(X_test):
                        return arr

                except Exception:
                    pass

        # Then search model
        for obj in result:

            if isinstance(obj, torch.nn.Module):

                obj.eval()

                with torch.no_grad():

                    pred = obj(
                        torch.tensor(
                            X_test,
                            dtype=torch.float32
                        )
                    )

                return (
                    pred.detach()
                    .cpu()
                    .numpy()
                    .ravel()
                )

    # ------------------------------------------------------------
    # Direct model
    # ------------------------------------------------------------

    if isinstance(result, torch.nn.Module):

        result.eval()

        with torch.no_grad():

            pred = result(
                torch.tensor(
                    X_test,
                    dtype=torch.float32
                )
            )

        return (
            pred.detach()
            .cpu()
            .numpy()
            .ravel()
        )

    raise RuntimeError(
        "Could not extract predictions from "
        "train_screening_qnn()."
    )

# ----------------------------------------------------------------
# 7. RUN FIVE SEEDS
# ----------------------------------------------------------------

pred_tps_scaled_all = []
pred_ps_scaled_all = []

for seed in SEEDS_SCREEN:

    print("\n" + "=" * 80)
    print(f"SEED = {seed}")
    print("=" * 80)

    # ------------------------------------------------------------
    # TPS UG
    # ------------------------------------------------------------

    print("\nTraining TPS UG — Ansatz 3")

    result_tps = train_screening_qnn(
        X_tps_train,
        y_tps_train,
        target_idx=0,
        ansatz_name=TPS_ANSATZ,
        seed=seed
    )

    pred_tps_scaled = extract_screen_prediction(
        result_tps,
        X_tps_test
    )

    # ------------------------------------------------------------
    # PS UG
    # ------------------------------------------------------------

    print("\nTraining PS UG — Ansatz 3")

    result_ps = train_screening_qnn(
        X_ps_train,
        y_ps_train,
        target_idx=0,
        ansatz_name=PS_ANSATZ,
        seed=seed
    )

    pred_ps_scaled = extract_screen_prediction(
        result_ps,
        X_ps_test
    )

    # ------------------------------------------------------------
    # Check
    # ------------------------------------------------------------

    assert len(pred_tps_scaled) == len(test_idx)
    assert len(pred_ps_scaled) == len(test_idx)

    pred_tps_scaled_all.append(
        pred_tps_scaled
    )

    pred_ps_scaled_all.append(
        pred_ps_scaled
    )

    print(
        "\nTPS prediction length:",
        len(pred_tps_scaled)
    )

    print(
        "PS prediction length :",
        len(pred_ps_scaled)
    )

# ----------------------------------------------------------------
# 8. ARRAY FORMAT
# ----------------------------------------------------------------

pred_tps_scaled_all = np.asarray(
    pred_tps_scaled_all
)

pred_ps_scaled_all = np.asarray(
    pred_ps_scaled_all
)

print("\n" + "=" * 80)
print("PREDICTION ARRAYS")
print("=" * 80)

print(
    "TPS:",
    pred_tps_scaled_all.shape
)

print(
    "PS :",
    pred_ps_scaled_all.shape
)

# Expected:
# (5, 19739)

assert pred_tps_scaled_all.shape == (
    len(SEEDS_SCREEN),
    len(test_idx)
)

assert pred_ps_scaled_all.shape == (
    len(SEEDS_SCREEN),
    len(test_idx)
)

# ----------------------------------------------------------------
# 9. INVERSE TRANSFORM
# ----------------------------------------------------------------

pred_tps_all = np.vstack([
    ysc_tps.inverse_transform(
        p.reshape(-1, 1)
    ).ravel()
    for p in pred_tps_scaled_all
])

pred_ps_all = np.vstack([
    ysc_ps.inverse_transform(
        p.reshape(-1, 1)
    ).ravel()
    for p in pred_ps_scaled_all
])

# ----------------------------------------------------------------
# 10. FIVE-SEED MEAN + STD
# ----------------------------------------------------------------

pred_tps_mean = np.mean(
    pred_tps_all,
    axis=0
)

pred_tps_std = np.std(
    pred_tps_all,
    axis=0,
    ddof=1
)

pred_ps_mean = np.mean(
    pred_ps_all,
    axis=0
)

pred_ps_std = np.std(
    pred_ps_all,
    axis=0,
    ddof=1
)

# ----------------------------------------------------------------
# 11. COMBINED TPS/PS PREDICTION
# ----------------------------------------------------------------

pred_ug_average = (
    pred_tps_mean +
    pred_ps_mean
) / 2.0

pred_ug_average_std = (
    np.sqrt(
        pred_tps_std**2 +
        pred_ps_std**2
    )
    / 2.0
)

# ----------------------------------------------------------------
# 12. ERRORS
# ----------------------------------------------------------------

error_tps = (
    pred_tps_mean -
    gcmc_tps
)

error_ps = (
    pred_ps_mean -
    gcmc_ps
)

abs_error_tps = np.abs(
    error_tps
)

abs_error_ps = np.abs(
    error_ps
)

# ----------------------------------------------------------------
# 13. FINAL SCREENING TABLE
# ----------------------------------------------------------------

screening_df = pd.DataFrame({

    "Name": screen_names,

    "Pred_UG_TPS": pred_tps_mean,
    "Std_UG_TPS": pred_tps_std,

    "Pred_UG_PS": pred_ps_mean,
    "Std_UG_PS": pred_ps_std,

    "Pred_UG_Average": pred_ug_average,
    "Std_UG_Average": pred_ug_average_std,

    "GCMC_UG_TPS": gcmc_tps,
    "GCMC_UG_PS": gcmc_ps,

    "Error_TPS": error_tps,
    "AbsError_TPS": abs_error_tps,

    "Error_PS": error_ps,
    "AbsError_PS": abs_error_ps
})

# ----------------------------------------------------------------
# 14. RANK
# ----------------------------------------------------------------

screening_df = (
    screening_df
    .sort_values(
        "Pred_UG_Average",
        ascending=False
    )
    .reset_index(drop=True)
)

screening_df.insert(
    0,
    "Rank",
    np.arange(
        1,
        len(screening_df) + 1
    )
)

top20 = screening_df.head(20).copy()
top10 = screening_df.head(10).copy()

# ----------------------------------------------------------------
# 15. TOP 20
# ----------------------------------------------------------------

display_cols = [
    "Rank",
    "Name",
    "Pred_UG_TPS",
    "Std_UG_TPS",
    "Pred_UG_PS",
    "Std_UG_PS",
    "Pred_UG_Average",
    "Std_UG_Average",
    "GCMC_UG_TPS",
    "GCMC_UG_PS"
]

print("\n" + "=" * 80)
print("TOP-20 COMMON-IDENTITY MOF SCREENING")
print("=" * 80)

print(
    top20[display_cols]
    .to_string(index=False)
)

# ----------------------------------------------------------------
# 16. TOP 10
# ----------------------------------------------------------------

print("\n" + "=" * 80)
print("TOP-10 COMMON-IDENTITY MOF SCREENING")
print("=" * 80)

print(
    top10[display_cols]
    .to_string(index=False)
)

# ----------------------------------------------------------------
# 17. TEST PERFORMANCE
# ----------------------------------------------------------------

r2_tps = r2_score(
    gcmc_tps,
    pred_tps_mean
)

r2_ps = r2_score(
    gcmc_ps,
    pred_ps_mean
)

rmse_tps = np.sqrt(
    mean_squared_error(
        gcmc_tps,
        pred_tps_mean
    )
)

rmse_ps = np.sqrt(
    mean_squared_error(
        gcmc_ps,
        pred_ps_mean
    )
)

mae_tps = mean_absolute_error(
    gcmc_tps,
    pred_tps_mean
)

mae_ps = mean_absolute_error(
    gcmc_ps,
    pred_ps_mean
)

print("\n" + "=" * 80)
print("SCREENING PERFORMANCE")
print("=" * 80)

print(f"TPS UG: R²   = {r2_tps:.6f}")
print(f"TPS UG: RMSE = {rmse_tps:.6f}")
print(f"TPS UG: MAE  = {mae_tps:.6f}")

print()

print(f"PS UG : R²   = {r2_ps:.6f}")
print(f"PS UG : RMSE = {rmse_ps:.6f}")
print(f"PS UG : MAE  = {mae_ps:.6f}")

print()
print("Common MOFs screened:", len(screening_df))

# ----------------------------------------------------------------
# 18. SAVE
# ----------------------------------------------------------------

screening_df.to_csv(
    "MOF_common_identity_QNN_screening_all_test.csv",
    index=False
)

top20.to_csv(
    "MOF_common_identity_QNN_screening_TOP20.csv",
    index=False
)

top10.to_csv(
    "MOF_common_identity_QNN_screening_TOP10.csv",
    index=False
)

print("\nSaved:")
print("MOF_common_identity_QNN_screening_all_test.csv")
print("MOF_common_identity_QNN_screening_TOP20.csv")
print("MOF_common_identity_QNN_screening_TOP10.csv")

print("\n" + "=" * 80)
print("SCREENING COMPLETE")
print("=" * 80)

"""
MOF QML manuscript figure regeneration
========================================
Figures are numbered to match Manuscript_24_September.docx:

Figure 1  : conceptual MOF schematic (external artwork; no plotting code)
Figure 2  : quantum kernel + three QNN ansatz circuits
Figure 3  : QSVR vs QKRR
Figure 4  : QNN test-R2 distributions
Figure 5  : QLSTM test-R2 distributions
Figure 6  : leakage-controlled QLSTM + RF + Ridge stacking
Figure 7  : native-gate depolarizing noise sweep
Figure 8  : prediction-level Gate-Folding ZNE
Figure 9  : common-identity Top-20 QNN screening

Supplementary:
Figure S1 : classical model comparison
Figure S2 : clean/noisy/ZNE summary

The plotting code intentionally uses the numerical results reported in the
24 September manuscript where complete tabulated values are available.
For Figures 4, 5, 7 and the full screening data, the notebook can read the
result artifacts produced by the training notebook:
    qnn_results.pkl
    qlstm_results.pkl
    Noise_Sweep_AllTargets.csv
    ZNE_AllTargets.csv
    QLSTM_RF_Ridge_Stacking_All8.csv
    MOF_common_identity_QNN_screening_TOP20.csv

No scientific result is silently changed by this script.
"""

from pathlib import Path
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, Circle
import matplotlib.ticker as mticker

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
OUTPUT_DIR = Path("manuscript_figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DPI = 600
FONT = "Times New Roman"

matplotlib.rcParams.update({
    "font.family": "serif",
    "font.serif": [FONT, "Liberation Serif", "DejaVu Serif"],
    "font.weight": "bold",
    "axes.labelsize": 13,
    "axes.labelweight": "bold",
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.linewidth": 1.3,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "xtick.major.width": 1.2,
    "ytick.major.width": 1.2,
    "figure.dpi": 120,
    "savefig.dpi": DPI,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.7,
    "mathtext.fontset": "stix",
})

COLORS = {
    "blue": "#4472C4",
    "green": "#70AD47",
    "orange": "#ED7D31",
    "purple": "#7B4FA0",
    "red": "#C0392B",
    "gold": "#FFC000",
    "gray": "#777777",
}

def savefig(fig, stem):
    """Save PNG, TIFF and vector PDF at publication resolution."""
    stem = OUTPUT_DIR / stem
    fig.savefig(stem.with_suffix(".png"), dpi=DPI, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".tiff"), dpi=DPI, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    print(f"[saved] {stem.name}.png / .tiff / .pdf")
    plt.close(fig)

def bold_ticks(ax):
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontweight("bold")

def load_pickle_if_exists(name):
    path = Path(name)
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)

# ---------------------------------------------------------------------------
# Manuscript-verified numerical values
# ---------------------------------------------------------------------------

TARGETS = ["GSA", "VSA", "UG", "UV"]

CLASSICAL_TPS = {
    "GSA": [0.9806, 0.9816, 0.9842, 0.9853],
    "VSA": [0.9437, 0.9484, 0.9666, 0.9665],
    "UG":  [0.9935, 0.9955, 0.9950, 0.9962],
    "UV":  [0.9549, 0.9576, 0.9599, 0.9613],
}
CLASSICAL_PS = {
    "GSA": [0.9815, 0.9824, 0.9847, 0.9860],
    "VSA": [0.9448, 0.9494, 0.9666, 0.9672],
    "UG":  [0.9945, 0.9966, 0.9957, 0.9971],
    "UV":  [0.9805, 0.9820, 0.9814, 0.9818],
}

# Current manuscript values, not the older values in the obsolete plotting cells.
QK_TPS = {
    "QSVR": [0.8999, 0.9024, 0.7175, 0.9029],
    "QKRR": [0.9062, 0.9058, 0.8136, 0.9163],
}
QK_PS = {
    "QSVR": [0.9252, 0.8833, 0.7611, 0.9725],
    "QKRR": [0.9301, 0.8990, 0.7951, 0.9730],
}

STACKING = pd.DataFrame({
    "Dataset": ["TPS"]*4 + ["PS"]*4,
    "Target": ["GSA", "VSA", "UG", "UV"]*2,
    "QLSTM_R2": [0.9565,0.9124,0.8774,0.9118,0.9568,0.8427,0.8356,0.9487],
    "RF_R2":    [0.9850,0.9673,0.9963,0.9617,0.9857,0.9681,0.9971,0.9825],
    "Stack_R2": [0.9850,0.9673,0.9963,0.9617,0.9857,0.9681,0.9971,0.9825],
})

ZNE = pd.DataFrame({
    "DatasetTarget": [
        "TPS/GSA","TPS/VSA","TPS/UG","TPS/UV",
        "PS/GSA","PS/VSA","PS/UG","PS/UV"
    ],
    "Ansatz": ["Ansatz3","Ansatz3","Ansatz3","Ansatz2",
               "Ansatz2","Ansatz1","Ansatz3","Ansatz1"],
    "BaseGamma": [0.002,0.002,0.002,0.004,0.004,0.008,0.002,0.010],
    "CleanR2": [0.9669,0.9258,0.9818,0.9326,0.9720,0.9227,0.9782,0.9750],
    "NoisyR2": [0.8930,0.8645,0.8787,0.8311,0.9043,0.8144,0.8465,0.8576],
    "ZNER2":   [0.9398,0.9054,0.9449,0.8994,0.9485,0.8760,0.9280,0.9162],
    "Gain":    [0.0468,0.0409,0.0662,0.0683,0.0442,0.0616,0.0815,0.0586],
})

SCREENING = pd.DataFrame({
    "Rank": list(range(1,21)),
    "MOF": [
        "str_m3_o14_o23_f0_nbo.sym.55.out",
        "hypotheticalMOF_5061520_i_2_j_20_k_5_m_4_cat_1",
        "hypotheticalMOF_5078258_i_2_j_27_k_25_m_10",
        "str_m2_o7_o21_f0_pcu.sym.200.out",
        "str_m2_o15_o23_f0_nbo.sym.2.out",
        "str_m3_o12_o20_f0_pcu.sym.105.out",
        "str_m3_o6_o23_f0_pcu.sym.177.out",
        "str_m3_o8_o25_f0_pcu.sym.189.out",
        "str_m9_o7_o27_f0_sra.sym.42.out",
        "hypotheticalMOF_5038622_i_1_j_21_k_1_m_11",
        "hypotheticalMOF_5059681_i_2_j_19_k_7_m_6",
        "str_m3_o12_o29_f0_pcu.sym.93.out",
        "hypotheticalMOF_3000564_i_1_j_25_k_25_m_1_cat_1",
        "EQOGUN_CSD17",
        "str_m2_o14_o22_f0_nbo.sym.113.out",
        "str_m3_o6_o29_f0_pcu.sym.10.out",
        "str_m1_o8_o16_f0_pcu.sym.215.out",
        "str_m1_o11_o22_f0_pcu.sym.88.out",
        "str_m1_o4_o20_f0_pcu.sym.43.out",
        "str_m3_o3_o17_f0_pcu.sym.13.out",
    ],
    "TPS": [5.2819,5.2790,5.2794,5.2802,5.2768,5.2789,5.2771,5.2742,5.2779,5.2769,
            5.2702,5.2729,5.2708,5.2683,5.2620,5.2690,5.2722,5.2626,5.2631,5.2436],
    "PS": [5.7915,5.7923,5.7917,5.7900,5.7905,5.7862,5.7865,5.7887,5.7838,5.7844,
           5.7852,5.7781,5.7766,5.7776,5.7792,5.7714,5.7669,5.7639,5.7599,5.7642],
    "Mean": [5.5367,5.5356,5.5355,5.5351,5.5336,5.5326,5.5318,5.5315,5.5309,5.5307,
             5.5277,5.5255,5.5237,5.5229,5.5206,5.5202,5.5196,5.5133,5.5115,5.5039],
})

# ---------------------------------------------------------------------------
# Figure 2: circuits
# ---------------------------------------------------------------------------

def wire(ax, y, x0, x1):
    ax.plot([x0,x1], [y,y], color="#333333", lw=1.6, zorder=1)

def gate(ax, x, y, label, color, width=0.75, height=0.46, fs=8.5):
    ax.add_patch(FancyBboxPatch(
        (x-width/2, y-height/2), width, height,
        boxstyle="round,pad=0.05", facecolor=color,
        edgecolor="white", lw=1.3, zorder=4))
    ax.text(x, y, label, ha="center", va="center",
            fontsize=fs, color="white", fontweight="bold", zorder=5)

def cnot(ax, x, yc, yt):
    ax.plot([x,x], [yc,yt], color="#333333", lw=1.6, zorder=2)
    ax.add_patch(Circle((x,yc), 0.07, fc="#333333", ec="white", lw=0.8, zorder=5))
    ax.add_patch(Circle((x,yt), 0.13, fc="white", ec="#333333", lw=1.5, zorder=5))
    ax.plot([x,x], [yt-0.13,yt+0.13], color="#333333", lw=1.2, zorder=6)
    ax.plot([x-0.13,x+0.13], [yt,yt], color="#333333", lw=1.2, zorder=6)

def draw_ansatz(ax, title, ansatz):
    ys = np.array([3,2,1,0], dtype=float)
    for y in ys:
        wire(ax, y, -0.25, 6.4)
    for i,y in enumerate(ys):
        ax.text(-0.38,y,rf"$q_{i}$",ha="right",va="center",fontsize=10)
    ax.add_patch(FancyBboxPatch(
        (-0.15,-0.45),0.62,3.9,boxstyle="round,pad=0.08",
        facecolor="#AED6F1",edgecolor="#1B4F72",lw=1.6))
    ax.text(0.16,1.5,"Amplitude\nEmbedding",ha="center",va="center",
            fontsize=8.5,fontweight="bold",color="#1B4F72")
    x=1.05
    if ansatz == 1:
        for i,y in enumerate(ys):
            gate(ax,x,y,r"$R_X$",COLORS["blue"])
        x += 1.0
        for i in range(3):
            cnot(ax,x+i*0.35,ys[i],ys[i+1])
        cnot(ax,x+1.05,ys[3],ys[0])
        x += 1.5
    elif ansatz == 2:
        for i,y in enumerate(ys):
            gate(ax,x,y,r"$Rot$",COLORS["orange"],fs=8)
        x += 1.0
        for i in range(3):
            cnot(ax,x+i*0.35,ys[i],ys[i+1])
        cnot(ax,x+1.05,ys[3],ys[0])
        x += 1.5
    else:
        for i,y in enumerate(ys):
            gate(ax,x,y,r"$Rot_1$",COLORS["green"],fs=7.5)
        x += 0.9
        for i in range(3):
            cnot(ax,x+i*0.35,ys[i],ys[i+1])
        cnot(ax,x+1.05,ys[3],ys[0])
        x += 1.45
        for i,y in enumerate(ys):
            gate(ax,x,y,r"$Rot_2$",COLORS["purple"],fs=7.5)
        x += 1.0
        for i in range(2):
            cnot(ax,x+i*0.4,ys[i],ys[i+2])
        cnot(ax,x+0.85,ys[0],ys[3])
    for y in ys:
        ax.add_patch(FancyBboxPatch(
            (6.0,y-0.23),0.55,0.46,boxstyle="round,pad=0.05",
            facecolor="#C8922A",edgecolor="white",lw=1.2))
        ax.text(6.275,y,"Z",ha="center",va="center",color="white",fontweight="bold",fontsize=9)
    ax.set_xlim(-0.8,6.8); ax.set_ylim(-0.8,4.0)
    ax.axis("off")
    ax.set_title(title, fontsize=12, pad=8)

fig, axes = plt.subplots(2,2,figsize=(14,8))
fig.suptitle("Quantum circuit architectures", fontsize=16, fontweight="bold", y=0.98)

ax=axes[0,0]
# The quantum-kernel feature map uses five qubits, one for each geometric descriptor.
ys=np.array([4,3,2,1,0],dtype=float)
for y in ys: wire(ax,y,-0.25,7.0)
for i,y in enumerate(ys):
    ax.text(-0.38,y,rf"$q_{i}$",ha="right",va="center",fontsize=9.5)
ax.add_patch(FancyBboxPatch((-0.15,-0.45),0.7,4.9,boxstyle="round,pad=0.08",
                            facecolor="#AED6F1",edgecolor="#1B4F72",lw=1.6))
ax.text(0.20,2.0,"Angle\nEmbedding",ha="center",va="center",
        fontsize=8.0,fontweight="bold",color="#1B4F72")
for i,y in enumerate(ys):
    gate(ax,1.2,y,rf"$R_Y(x_{i+1})$",COLORS["blue"],width=0.95,fs=7)
for i in range(4):
    cnot(ax,2.35+i*0.28,ys[i],ys[i+1])
# ring closure
cnot(ax,3.55,ys[4],ys[0])
for i,y in enumerate(ys):
    gate(ax,4.55,y,rf"$R_Y^{{-1}}(x_{i+1})$",COLORS["purple"],width=1.20,fs=6.5)
for y in ys:
    ax.add_patch(FancyBboxPatch((6.0,y-0.23),0.55,0.46,boxstyle="round,pad=0.05",
                                facecolor="#C8922A",edgecolor="white"))
    ax.text(6.275,y,"M",ha="center",va="center",color="white",fontweight="bold")
ax.set_xlim(-0.8,7.0); ax.set_ylim(-0.8,5.0); ax.axis("off")
ax.set_title("(a) 5-qubit kernel: AngleEmbedding + CNOT ring + adjoint",fontsize=11.5)

draw_ansatz(axes[0,1], "(b) Ansatz 1: RX + ring CNOT", 1)
draw_ansatz(axes[1,0], "(c) Ansatz 2: Rot + ring CNOT", 2)
draw_ansatz(axes[1,1], "(d) Ansatz 3: double Rot + skip CNOT", 3)
fig.subplots_adjust(top=0.88,wspace=0.10,hspace=0.25)
savefig(fig,"Figure_2")

# ---------------------------------------------------------------------------
# Figure 3: QSVR/QKRR
# ---------------------------------------------------------------------------

fig, axes = plt.subplots(1,2,figsize=(13,5.8),sharey=True)
for ax,(label,data) in zip(axes,[("TPS",QK_TPS),("PS",QK_PS)]):
    x=np.arange(4); w=0.34
    b1=ax.bar(x-w/2,data["QSVR"],w,label="QSVR",color=COLORS["orange"])
    b2=ax.bar(x+w/2,data["QKRR"],w,label="QKRR",color=COLORS["blue"])
    for bars in [b1,b2]:
        for b in bars:
            ax.text(b.get_x()+b.get_width()/2,b.get_height()+0.008,
                    f"{b.get_height():.4f}",ha="center",va="bottom",fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(TARGETS)
    ax.set_title(f"{label} (500-sample quantum-kernel subset)")
    ax.set_ylabel("Test $R^2$")
    ax.set_ylim(0.65,1.00)
    ax.legend()
    bold_ticks(ax)
fig.suptitle("Quantum kernel regression performance",fontsize=16,fontweight="bold")
fig.subplots_adjust(top=0.84)
savefig(fig,"Figure_3")

# ---------------------------------------------------------------------------
# Figures 4 and 5: QNN/QLSTM boxplots
# ---------------------------------------------------------------------------

qnn_results = load_pickle_if_exists("qnn_results_valsplit.pkl")
qlstm_results = load_pickle_if_exists("qlstm_results_valsplit.pkl")

def boxplot_figure(results, model_name, dataset, target_names, filename):
    if results is None:
        raise FileNotFoundError(
            f"{model_name} results are required for the 20-run boxplots. "
            f"Expected {model_name.lower()}_results.pkl in the working directory."
        )
    fig, axes = plt.subplots(1,4,figsize=(17,5.5),sharey=True)
    ansatze=["Ansatz1","Ansatz2","Ansatz3"]
    ansatz_colors=[COLORS["blue"],COLORS["orange"],COLORS["green"]]
    for j,tname in enumerate(target_names):
        vals=[]
        for a in ansatze:
            arr=results.get((dataset,a,tname),{}).get("R2",[])
            vals.append(np.asarray(arr,dtype=float))
        bp=axes[j].boxplot(vals,positions=[1,2,3],widths=0.45,patch_artist=True,
                           showfliers=True,medianprops={"color":"black","lw":2})
        for patch,color in zip(bp["boxes"],ansatz_colors):
            patch.set_facecolor(color); patch.set_alpha(0.70)
        axes[j].set_title(tname.replace(" at TPS","").replace(" at PS",""))
        axes[j].set_xticks([1,2,3]); axes[j].set_xticklabels(ansatze)
        axes[j].grid(axis="y",alpha=0.25)
        axes[j].set_ylim(0.75,1.01)
        if j==0: axes[j].set_ylabel("Test $R^2$")
        bold_ticks(axes[j])
    fig.suptitle(f"{model_name} test $R^2$ — {dataset} (20 independent runs)",
                 fontsize=15,fontweight="bold")
    fig.subplots_adjust(top=0.82,wspace=0.12)
    savefig(fig,filename)

boxplot_figure(qnn_results,"QNN","TPS",
               ["GSA","VSA","UG at TPS","UV at TPS"],"Figure_4_TPS")
boxplot_figure(qnn_results,"QNN","PS",
               ["GSA","VSA","UG at PS","UV at PS"],"Figure_4_PS")
boxplot_figure(qlstm_results,"QLSTM","TPS",
               ["GSA","VSA","UG at TPS","UV at TPS"],"Figure_5_TPS")
boxplot_figure(qlstm_results,"QLSTM","PS",
               ["GSA","VSA","UG at PS","UV at PS"],"Figure_5_PS")

# ---------------------------------------------------------------------------
# Figure 6: stacking
# ---------------------------------------------------------------------------

fig, axes = plt.subplots(1,2,figsize=(14,5.5),sharey=True)
for ax,(ds,sub) in zip(axes,STACKING.groupby("Dataset",sort=False)):
    x=np.arange(4); w=0.25
    ax.bar(x-w,sub["QLSTM_R2"],w,label="QLSTM",color=COLORS["orange"])
    ax.bar(x,sub["RF_R2"],w,label="Random Forest",color=COLORS["blue"])
    ax.bar(x+w,sub["Stack_R2"],w,label="QLSTM + RF + Ridge",color=COLORS["green"])
    ax.set_xticks(x); ax.set_xticklabels(sub["Target"])
    ax.set_title(ds)
    ax.set_ylim(0.80,1.01)
    ax.set_ylabel("Test $R^2$")
    ax.legend(fontsize=8)
    bold_ticks(ax)
fig.suptitle("Leakage-controlled QLSTM + Random Forest + Ridge stacking",
             fontsize=15,fontweight="bold")
fig.subplots_adjust(top=0.82)
savefig(fig,"Figure_6")

# ---------------------------------------------------------------------------
# Figure 7: native-gate noise sweep
# ---------------------------------------------------------------------------

noise_csv=Path("Noise_Sweep_AllTargets.csv")
if noise_csv.exists():
    noise=pd.read_csv(noise_csv)
    # Normalize common column names from the training notebook.
    if "Test_R2" not in noise.columns and "R2" in noise.columns:
        noise=noise.rename(columns={"R2":"Test_R2"})
    fig,ax=plt.subplots(figsize=(10.5,6.5))
    for (ds,target),sub in noise.groupby(["Dataset","Target"],sort=False):
        sub=sub.sort_values("gamma")
        label=f"{ds}/{target.replace(' at TPS','').replace(' at PS','')}"
        ax.plot(sub["gamma"],sub["Test_R2"],marker="o",lw=1.8,ms=4,label=label)
    ax.set_xlabel("Per-gate depolarizing probability $\\gamma$")
    ax.set_ylabel("Test $R^2$")
    ax.set_title("Native-gate depolarizing-noise sensitivity")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=min(-0.05,noise["Test_R2"].min()-0.02),top=1.01)
    ax.legend(ncol=2,fontsize=8,frameon=True)
    bold_ticks(ax)
    savefig(fig,"Figure_7")
else:
    print("[skip] Figure 7: Noise_Sweep_AllTargets.csv not found.")

# ---------------------------------------------------------------------------
# Figure 8: Gate-Folding ZNE
# ---------------------------------------------------------------------------

fig,ax=plt.subplots(figsize=(12,6.5))
x=np.arange(len(ZNE))
w=0.25
ax.bar(x-w,ZNE["CleanR2"],w,label="Clean",color=COLORS["gray"])
ax.bar(x,ZNE["NoisyR2"],w,label="Noisy",color=COLORS["red"])
ax.bar(x+w,ZNE["ZNER2"],w,label="Prediction-level ZNE",color=COLORS["blue"])
for i,g in enumerate(ZNE["Gain"]):
    ax.text(i+w,ZNE.loc[i,"ZNER2"]+0.008,f"+{g:.4f}",
            ha="center",va="bottom",fontsize=8,fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels(ZNE["DatasetTarget"],rotation=35,ha="right")
ax.set_ylabel("Test $R^2$")
ax.set_ylim(0.75,1.01)
ax.set_title("Native-gate Gate-Folding ZNE results")
ax.legend()
bold_ticks(ax)
fig.subplots_adjust(bottom=0.23,top=0.88)
savefig(fig,"Figure_8")

# ---------------------------------------------------------------------------
# Figure 9: common-identity screening
# ---------------------------------------------------------------------------

fig,axes=plt.subplots(1,2,figsize=(15,8),gridspec_kw={"width_ratios":[1,1.25]})
top10=SCREENING.iloc[:10]
x=np.arange(10); w=0.28
axes[0].bar(x-w/2,top10["TPS"],w,label="TPS prediction",color=COLORS["blue"])
axes[0].bar(x+w/2,top10["PS"],w,label="PS prediction",color=COLORS["orange"])
axes[0].set_xticks(x)
axes[0].set_xticklabels([str(r) for r in top10["Rank"]])
axes[0].set_xlabel("Rank")
axes[0].set_ylabel("Predicted usable gravimetric uptake")
axes[0].set_title("Top 10: TPS and PS predictions")
axes[0].legend()

y=np.arange(20)[::-1]
axes[1].barh(y,SCREENING["Mean"],height=0.55,color=COLORS["green"])
axes[1].set_yticks(y)
axes[1].set_yticklabels([f"{r}. {n[:28]}" for r,n in zip(SCREENING["Rank"],SCREENING["MOF"])],fontsize=8)
axes[1].set_xlabel("Mean predicted UG")
axes[1].set_title("Top 20 common-identity screening")
for yi,val in zip(y,SCREENING["Mean"]):
    axes[1].text(val+0.002,yi,f"{val:.4f}",va="center",fontsize=7)
bold_ticks(axes[0]); bold_ticks(axes[1])
fig.suptitle("Common-identity held-out QNN screening of Top-20 MOFs",
             fontsize=15,fontweight="bold")
fig.subplots_adjust(left=0.07,right=0.98,wspace=0.28,top=0.88)
savefig(fig,"Figure_9")

# ---------------------------------------------------------------------------
# Supplementary Figure S1: classical models
# ---------------------------------------------------------------------------

fig,axes=plt.subplots(2,4,figsize=(16,7),sharey=False)
for row,(ds,data) in enumerate([("TPS",CLASSICAL_TPS),("PS",CLASSICAL_PS)]):
    for col,t in enumerate(TARGETS):
        vals=data[t]
        axes[row,col].bar(["SVR","KRR","XGB","RF"],vals,
                           color=[COLORS["blue"],COLORS["green"],COLORS["gold"],COLORS["purple"]])
        axes[row,col].set_title(f"{ds} — {t}")
        axes[row,col].set_ylabel("Test $R^2$")
        axes[row,col].set_ylim(min(vals)-0.01,1.005)
        bold_ticks(axes[row,col])
fig.suptitle("Figure S1 — Classical model comparison",fontsize=15,fontweight="bold")
fig.subplots_adjust(top=0.87,hspace=0.35,wspace=0.25)
savefig(fig,"Figure_S1")

# ---------------------------------------------------------------------------
# Supplementary Figure S2: ZNE summary
# ---------------------------------------------------------------------------

fig,axes=plt.subplots(1,2,figsize=(15,5.5))
x=np.arange(len(ZNE))
axes[0].bar(x-0.22,ZNE["CleanR2"],0.22,label="Clean",color=COLORS["gray"])
axes[0].bar(x,ZNE["NoisyR2"],0.22,label="Noisy",color=COLORS["red"])
axes[0].bar(x+0.22,ZNE["ZNER2"],0.22,label="ZNE",color=COLORS["blue"])
axes[0].set_xticks(x); axes[0].set_xticklabels(ZNE["DatasetTarget"],rotation=35,ha="right")
axes[0].set_ylabel("Test $R^2$"); axes[0].set_title("(a) Clean, noisy and ZNE")
axes[0].legend(fontsize=8)
axes[1].bar(x,ZNE["Gain"],color=COLORS["blue"])
for i,v in enumerate(ZNE["Gain"]):
    axes[1].text(i,v+0.002,f"+{v:.4f}",ha="center",fontsize=8,fontweight="bold")
axes[1].set_xticks(x); axes[1].set_xticklabels(ZNE["DatasetTarget"],rotation=35,ha="right")
axes[1].set_ylabel("$\\Delta R^2 = R^2_{ZNE}-R^2_{noisy}$")
axes[1].set_title("(b) ZNE improvement")
bold_ticks(axes[0]); bold_ticks(axes[1])
fig.suptitle("Figure S2 — Native-gate noise sensitivity and ZNE",
             fontsize=15,fontweight="bold")
fig.subplots_adjust(top=0.84,bottom=0.24,wspace=0.25)
savefig(fig,"Figure_S2")

print("\nDone. Publication figures are in:", OUTPUT_DIR.resolve())
