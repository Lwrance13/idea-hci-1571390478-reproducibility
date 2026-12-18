#!/usr/bin/env python3
"""Generator untuk AVDL_Notebook_B_Model_Training.ipynb (Phase 6).

8 pasang markdown + code cell: setup, konstruksi sequence, scaling, baseline
Random Forest, CNN-1D, CNN+LSTM, CNN+BiLSTM, tabel perbandingan.

Edit file INI, bukan .ipynb-nya, lalu:
    "C:/Users/ASUS/AppData/Local/Programs/Python/Python313/python.exe" build_notebook_B.py
"""

import json
from pathlib import Path

OUT = Path(__file__).with_name('AVDL_Notebook_B_Model_Training.ipynb')

CELLS = []


def md(text):
    CELLS.append(('markdown', text))


def code(text):
    CELLS.append(('code', text))


md(r'''# AVDL — Notebook B: Phase 6 Model Development & Training

Empat model dilatih dan dibandingkan pada sequence hasil Phase 5: **Random Forest** (baseline
tabular), **CNN-1D**, **CNN+LSTM**, **CNN+BiLSTM**. TensorFlow/Keras, seed 42 di semua tempat.

Urutan: Cell 1 → 8. Tiap cell menolak jalan kalau cell sebelumnya belum sukses.

## Satu hal yang harus dibaca sebelum menjalankan

Spesifikasi awal meminta label sequence = `density_label_encoded` dari **interval terakhir di
dalam window**. Kalau itu dipakai apa adanya, hasilnya bocor total: `density_label` diturunkan
dari `density_score` lewat ambang tetap, dan `density_score` **ada di dalam 46 fitur** pada
interval yang sama. Jadi label adalah fungsi deterministik dari salah satu kolom input — model
apa pun akan mencapai akurasi ~100% tanpa mempelajari apa pun, dan angka itu tidak berarti.

Karena itu `TARGET_MODE` default di Cell 2 adalah **`'next_interval'`**: window `t-5..t`
memprediksi label interval `t+1`. Ini juga yang konsisten dengan klaim naskah ("short-term
prediction"), bukan klasifikasi keadaan sekarang.

Untuk menjalankan versi literal permintaan, setel `TARGET_MODE = 'last_in_window'`. Cell 2 akan
tetap jalan, tetapi menghitung dan mencetak **akurasi aturan sepele** (melabeli langsung dari
`density_score` baris terakhir) supaya besarnya kebocoran terukur, bukan tersembunyi.

## Catatan ukuran data

Sequence yang tersedia setelah Phase 3–5 berjumlah ratusan, bukan puluhan ribu, sementara tiap
model punya ribuan parameter. Cell 5–7 mencetak rasio sample : parameter, dan model sengaja
dibuat kecil. Baca hasilnya sebagai eksperimen berskala terbatas; overfitting adalah risiko
utama, bukan kekurangan tuning.

| Cell | Isi |
|------|-----|
| 1 | Setup, muat data, fungsi evaluasi bersama |
| 2 | Sequence sliding-window panjang 6 di dalam episode |
| 3 | StandardScaler di-fit pada interval unik train saja |
| 4 | Baseline Random Forest (fitur interval terakhir) |
| 5 | CNN-1D |
| 6 | CNN + LSTM |
| 7 | CNN + BiLSTM |
| 8 | Tabel perbandingan + simpan model terbaik |
''')

md(r'''## Cell 1 — Setup

Impor TensorFlow/Keras, scikit-learn, pandas, numpy; kunci seed 42 di `random`, `numpy`, dan
`tensorflow`; muat tiga CSV Phase 5; tentukan daftar kolom fitur secara eksplisit (semua kolom
numerik kecuali kolom identitas dan kolom target); cetak bentuk dan distribusi kelas.

Fungsi `evaluate_model()` didefinisikan di sini supaya keempat model dievaluasi dengan kode yang
sama persis — accuracy, macro-F1, weighted-F1, precision/recall/F1 per kelas, dan confusion
matrix — dan hasilnya masuk ke `RESULTS` untuk tabel perbandingan di Cell 8.
''')

code(r'''# ==============================================================================
# CELL 1 — SETUP
# ==============================================================================
import json
import os
import random
import warnings

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_recall_fscore_support)
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras
from tensorflow.keras import layers

# ---------------------------- PARAMETER --------------------------------------
SEED        = 42
IN_DIR      = '/kaggle/working'
OUT_DIR     = '/kaggle/working'
LABEL_COL   = 'density_label_encoded'
LABEL_NAMES = ['low', 'medium', 'high']
ID_COLS     = ['location', 'episode_id', 'interval_start', 'source_files',
               'density_label', 'density_label_encoded', 'split', 'passes_filter',
               'gap_min', 'is_new_episode', 'ep_num']
# -----------------------------------------------------------------------------

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
os.environ['PYTHONHASHSEED'] = str(SEED)
warnings.filterwarnings('ignore', category=UserWarning)


def hdr(text):
    print()
    print('=' * 78)
    print(text)
    print('=' * 78)


hdr('CELL 1 — SETUP')
print('  TensorFlow %s | Keras %s | pandas %s | numpy %s'
      % (tf.__version__, keras.__version__, pd.__version__, np.__version__))
print('  GPU terdeteksi : %s' % (tf.config.list_physical_devices('GPU') or 'tidak ada (CPU)'))
print('  SEED           : %d (random, numpy, tensorflow)' % SEED)

SPLITS = ('train', 'val', 'test')
DATA = {}
for _sp in SPLITS:
    _path = os.path.join(IN_DIR, 'phase5_%s_labeled.csv' % _sp)
    if not os.path.exists(_path):
        raise SystemExit('%s belum ada — jalankan Phase 5 dulu.' % _path)
    _df = pd.read_csv(_path, parse_dates=['interval_start'])
    _df = _df.sort_values(['episode_id', 'interval_start']).reset_index(drop=True)
    DATA[_sp] = _df

# kolom fitur: numerik, bukan identitas, bukan target
_cand = [_c for _c in DATA['train'].columns if _c not in ID_COLS]
FEATURE_COLS = [_c for _c in _cand
                if pd.api.types.is_numeric_dtype(DATA['train'][_c])]
_dropped = [_c for _c in _cand if _c not in FEATURE_COLS]
N_FEATURES = len(FEATURE_COLS)
N_CLASSES = len(LABEL_NAMES)

print()
print('  %-6s %9s %9s %9s   %s' % ('split', 'baris', 'episode', 'lokasi', 'rentang'))
for _sp in SPLITS:
    _d = DATA[_sp]
    print('  %-6s %9s %9s %9d   %s .. %s'
          % (_sp, format(len(_d), ','), format(_d['episode_id'].nunique(), ','),
             _d['location'].nunique(), _d['interval_start'].min().date(),
             _d['interval_start'].max().date()))
print()
print('  kolom fitur : %d' % N_FEATURES)
if _dropped:
    print('  dilewati (non-numerik): %s' % _dropped)
if N_FEATURES != 46:
    print('  CATATAN: jumlah fitur %d, bukan 46 seperti diperkirakan — periksa daftar'
          % N_FEATURES)
    print('  di bawah sebelum melanjutkan.')
for _i in range(0, N_FEATURES, 4):
    print('     ' + ', '.join(FEATURE_COLS[_i:_i + 4]))

print()
print('  DISTRIBUSI KELAS (tingkat interval, sebelum windowing)')
_dist = pd.DataFrame({_sp: DATA[_sp][LABEL_COL].value_counts() for _sp in SPLITS})
_dist = _dist.reindex(range(N_CLASSES)).fillna(0).astype(int).T
_dist.columns = LABEL_NAMES
print(_dist.assign(total=_dist.sum(axis=1)).to_string())
''' + r'''

RESULTS = {}


def evaluate_model(name, y_true, y_pred, split, store=True, show_report=True):
    """Metrik identik untuk keempat model; hasilnya disimpan ke RESULTS."""
    _acc = accuracy_score(y_true, y_pred)
    _macro = f1_score(y_true, y_pred, average='macro', zero_division=0)
    _weighted = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    _p, _r, _f, _sup = precision_recall_fscore_support(
        y_true, y_pred, labels=range(N_CLASSES), zero_division=0)
    print()
    print('  [%s / %s] accuracy %.4f | macro-F1 %.4f | weighted-F1 %.4f'
          % (name, split, _acc, _macro, _weighted))
    if show_report:
        print('    %-8s %9s %9s %9s %8s' % ('kelas', 'precision', 'recall', 'f1', 'support'))
        for _i, _cn in enumerate(LABEL_NAMES):
            print('    %-8s %9.4f %9.4f %9.4f %8d' % (_cn, _p[_i], _r[_i], _f[_i], _sup[_i]))
        _cm = confusion_matrix(y_true, y_pred, labels=range(N_CLASSES))
        print('    confusion matrix (baris = benar, kolom = prediksi):')
        print('      %-8s %s' % ('', '  '.join('%7s' % _c for _c in LABEL_NAMES)))
        for _i, _cn in enumerate(LABEL_NAMES):
            print('      %-8s %s' % (_cn, '  '.join('%7d' % _v for _v in _cm[_i])))
    if store:
        RESULTS.setdefault(name, {})[split] = {
            'accuracy': float(_acc), 'macro_f1': float(_macro),
            'weighted_f1': float(_weighted),
            'per_class_f1': {_cn: float(_f[_i]) for _i, _cn in enumerate(LABEL_NAMES)},
            'per_class_precision': {_cn: float(_p[_i]) for _i, _cn in enumerate(LABEL_NAMES)},
            'per_class_recall': {_cn: float(_r[_i]) for _i, _cn in enumerate(LABEL_NAMES)},
            'support': {_cn: int(_sup[_i]) for _i, _cn in enumerate(LABEL_NAMES)},
        }
    return {'accuracy': _acc, 'macro_f1': _macro, 'weighted_f1': _weighted}


SETUP_OK = True
print()
print('SETUP_OK = True -> lanjut Cell 2')
''')

md(r'''## Cell 2 — Konstruksi Sequence

Sliding window panjang 6 interval (30 menit pada bin 5 menit), stride 1, **hanya di dalam satu
`episode_id`**. Window yang akan melintasi batas episode tidak dibuat, karena batas episode
adalah jeda rekaman nyata.

`TARGET_MODE`:

- `'next_interval'` (default) — window `t-5..t`, label interval `t+1`. Butuh 7 interval per
  sample. Tidak ada fitur di dalam window yang menentukan label.
- `'last_in_window'` — window `t-5..t`, label interval `t` (permintaan literal). Butuh 6 interval.
  **Bocor**: `density_score` pada `t` ada di dalam window dan label adalah hasil ambang atas nilai
  itu. Cell menghitung akurasi aturan sepele sebagai bukti besarnya kebocoran.

Yang dilaporkan per split: jumlah sequence, bentuk tensor, episode yang tidak menyumbang sample
sama sekali (terlalu pendek), baris yang hilang karena windowing, dan distribusi kelas target.
Peringatan muncul kalau lebih dari 40% baris hilang.
''')

code(r'''# ==============================================================================
# CELL 2 — KONSTRUKSI SEQUENCE (tidak melintasi batas episode)
# ==============================================================================
if not globals().get('SETUP_OK'):
    raise RuntimeError('Jalankan Cell 1 dulu.')

# ---------------------------- PARAMETER --------------------------------------
SEQ_LEN     = 6                    # 6 interval x 5 menit = 30 menit
STRIDE      = 1
TARGET_MODE = 'next_interval'      # 'next_interval' (default) | 'last_in_window'
LOST_ROW_WARN = 0.40               # peringatan kalau >40% baris hilang
# -----------------------------------------------------------------------------

hdr('CELL 2 — SEQUENCE PANJANG %d, STRIDE %d, TARGET %r'
    % (SEQ_LEN, STRIDE, TARGET_MODE))
_OFFSET = SEQ_LEN if TARGET_MODE == 'next_interval' else SEQ_LEN - 1
print('  window  : interval i .. i+%d' % (SEQ_LEN - 1))
print('  label   : interval i+%d' % _OFFSET)
print('  minimum panjang episode agar menyumbang sample: %d interval' % (_OFFSET + 1))


def build_sequences(df, feature_cols=None, seq_len=SEQ_LEN, stride=STRIDE,
                    offset=None, label_col=LABEL_COL):
    """Bangun (X, y, meta) untuk satu split. Window tidak pernah lintas episode."""
    feature_cols = FEATURE_COLS if feature_cols is None else feature_cols
    offset = _OFFSET if offset is None else offset
    _X, _y, _meta = [], [], []
    _eps_used, _eps_short = 0, 0
    _rows_used = set()
    for _eid, _grp in df.groupby('episode_id', sort=False):
        _g = _grp.sort_values('interval_start')
        _F = _g[feature_cols].to_numpy(dtype=np.float32)
        _L = _g[label_col].to_numpy(dtype=np.int64)
        _t = _g['interval_start'].to_numpy()
        _loc = _g['location'].iloc[0]
        _n = len(_g)
        _last_start = _n - offset - 1
        if _last_start < 0:
            _eps_short += 1
            continue
        _eps_used += 1
        for _i in range(0, _last_start + 1, stride):
            _X.append(_F[_i:_i + seq_len])
            _y.append(_L[_i + offset])
            _meta.append((_loc, _eid, str(_t[_i]), str(_t[_i + offset])))
            _rows_used.update(range(_i, _i + seq_len))
    if not _X:
        return (np.zeros((0, seq_len, len(feature_cols)), np.float32),
                np.zeros((0,), np.int64), pd.DataFrame(), {'eps_used': 0,
                'eps_short': _eps_short, 'rows_covered': 0})
    _meta_df = pd.DataFrame(_meta, columns=['location', 'episode_id',
                                            'window_start', 'target_time'])
    return (np.stack(_X), np.asarray(_y, dtype=np.int64), _meta_df,
            {'eps_used': _eps_used, 'eps_short': _eps_short})


SEQ = {}
for _sp in SPLITS:
    _X, _y, _meta, _info = build_sequences(DATA[_sp])
    SEQ[_sp] = {'X': _X, 'y': _y, 'meta': _meta}
    _rows = len(DATA[_sp])
    _lost = 1.0 - (len(_y) / _rows if _rows else 0)
    print()
    print('  [%s] sequence %s | bentuk X %s | y %s'
          % (_sp, format(len(_y), ','), _X.shape, _y.shape))
    print('       episode menyumbang %d, terlalu pendek %d'
          % (_info['eps_used'], _info['eps_short']))
    print('       baris interval %s -> sample %s (rasio %.2f)'
          % (format(_rows, ','), format(len(_y), ','), (len(_y) / _rows) if _rows else 0.0))
    if _rows and (len(_y) / _rows) < (1.0 - LOST_ROW_WARN):
        print('       PERINGATAN: lebih dari %.0f%% baris tidak menghasilkan sample.'
              % (100 * LOST_ROW_WARN))
        print('       Penyebab: banyak episode lebih pendek dari %d interval.' % (_OFFSET + 1))
    if len(_y):
        _c = np.bincount(_y, minlength=N_CLASSES)
        print('       distribusi target: %s'
              % ', '.join('%s=%d (%.1f%%)' % (LABEL_NAMES[_i], _c[_i], 100.0 * _c[_i] / len(_y))
                          for _i in range(N_CLASSES)))
''' + r'''

for _sp in SPLITS:
    if len(SEQ[_sp]['y']) == 0:
        raise SystemExit('Split %s tidak menghasilkan sequence — perpendek SEQ_LEN atau '
                         'longgarkan filter episode di Phase 3.' % _sp)

# ---- probe kebocoran kalau memakai label interval terakhir -------------------
if TARGET_MODE == 'last_in_window':
    hdr('PROBE KEBOCORAN LABEL')
    _ds_idx = FEATURE_COLS.index('density_score') if 'density_score' in FEATURE_COLS else None
    if _ds_idx is None:
        print('  density_score tidak ada di daftar fitur, probe dilewati.')
    else:
        _thr_path = os.path.join(IN_DIR, 'phase5_thresholds.json')
        _thr = None
        if os.path.exists(_thr_path):
            with open(_thr_path, encoding='utf-8') as _fh:
                _thr = json.load(_fh).get('thresholds')
        if _thr:
            for _sp in SPLITS:
                _score = SEQ[_sp]['X'][:, -1, _ds_idx]
                _pred = np.digitize(_score, _thr, right=True)
                _acc = accuracy_score(SEQ[_sp]['y'], _pred)
                print('  [%s] label ditebak HANYA dari density_score baris terakhir: '
                      'accuracy %.4f' % (_sp, _acc))
            print()
            print('  Akurasi mendekati 1.0 berarti label memang fungsi dari salah satu kolom')
            print('  input, jadi metrik model apa pun pada setelan ini tidak mengukur')
            print('  kemampuan prediksi. Pakai TARGET_MODE = "next_interval", atau buang')
            print('  density_score dan seluruh count/rasio dari fitur.')
        else:
            print('  phase5_thresholds.json tidak ditemukan, probe dilewati.')

X_train_seq, y_train = SEQ['train']['X'], SEQ['train']['y']
X_val_seq, y_val = SEQ['val']['X'], SEQ['val']['y']
X_test_seq, y_test = SEQ['test']['X'], SEQ['test']['y']
print()
print('SEQUENCE_OK -> lanjut Cell 3')
SEQUENCE_OK = True
''')

md(r'''## Cell 3 — Feature Scaling

`StandardScaler` di-fit **hanya pada data train**, lalu dipakai untuk mentransformasi val dan test.

Satu detail yang berbeda dari cara biasa: scaler di-fit pada **interval unik** di dataframe train,
bukan pada sequence yang sudah di-flatten. Dengan stride 1, satu interval muncul di sampai 6
window, jadi fitting pada sequence yang di-flatten memberi bobot lebih besar pada interval di
tengah episode dan menggeser mean/std. Statistiknya kemudian diterapkan ke tensor sequence.

**Soal fitur yang sudah terbatas rentangnya.** Dari 46 fitur, sebagian sudah berada di skala
tetap: one-hot lokasi (0/1), `is_weekend`, `has_lag*`, `has_roll3`, `lag1_is_contiguous` (biner),
pasangan sin/cos (−1..1), dan `*_ratio` (0..1). Menstandardisasi kolom biner mengubahnya menjadi
dua nilai asimetris — tidak salah, tetapi tidak menambah apa pun, dan untuk kolom yang hampir
konstan bisa memperbesar derau karena dibagi standar deviasi yang sangat kecil. Di sini dipilih
**scaling seragam untuk semua kolom** demi kesederhanaan dan agar identik di ketiga split; kolom
dengan `std` mendekati nol dilaporkan supaya efeknya terlihat. `SCALE_ONLY_UNBOUNDED = True`
mengubahnya menjadi scaling selektif kalau Anda ingin membandingkan.

Random Forest di Cell 4 memakai fitur **tanpa scaling** — model berbasis pohon tidak terpengaruh
skala, dan importance lebih mudah dibaca pada satuan aslinya.
''')

code(r'''# ==============================================================================
# CELL 3 — FEATURE SCALING (fit pada train saja)
# ==============================================================================
if not globals().get('SEQUENCE_OK'):
    raise RuntimeError('Jalankan Cell 2 dulu.')

# ---------------------------- PARAMETER --------------------------------------
SCALE_ONLY_UNBOUNDED = False    # True = hanya kolom tak terbatas yang diskalakan
NEAR_ZERO_STD = 1e-8
# -----------------------------------------------------------------------------

hdr('CELL 3 — STANDARDISASI FITUR')

_BOUNDED_PREFIX = ('location_',)
_BOUNDED_EXACT = {'is_weekend', 'lag1_is_contiguous', 'hour_sin', 'hour_cos',
                  'dow_sin', 'dow_cos'}
BOUNDED_COLS = [_c for _c in FEATURE_COLS
                if _c.startswith(_BOUNDED_PREFIX) or _c in _BOUNDED_EXACT
                or _c.endswith('_ratio') or _c.startswith('has_lag')
                or _c.startswith('has_roll')]
UNBOUNDED_COLS = [_c for _c in FEATURE_COLS if _c not in BOUNDED_COLS]
print('  fitur sudah terbatas rentangnya : %d' % len(BOUNDED_COLS))
for _i in range(0, len(BOUNDED_COLS), 5):
    print('     ' + ', '.join(BOUNDED_COLS[_i:_i + 5]))
print('  fitur tak terbatas              : %d' % len(UNBOUNDED_COLS))
for _i in range(0, len(UNBOUNDED_COLS), 5):
    print('     ' + ', '.join(UNBOUNDED_COLS[_i:_i + 5]))
print('  mode: %s' % ('hanya fitur tak terbatas yang diskalakan' if SCALE_ONLY_UNBOUNDED
                      else 'SERAGAM, semua kolom diskalakan'))

# fit pada interval unik train, bukan pada sequence yang di-flatten
_fit_matrix = DATA['train'][FEATURE_COLS].to_numpy(dtype=np.float64)
SCALER = StandardScaler().fit(_fit_matrix)
print()
print('  scaler di-fit pada %s baris interval unik (bukan %s window yang tumpang tindih)'
      % (format(_fit_matrix.shape[0], ','), format(len(y_train), ',')))

_near_zero = [(_c, float(_s)) for _c, _s in zip(FEATURE_COLS, SCALER.scale_)
              if _s <= 1e-6]
if _near_zero:
    print('  kolom dengan std sangat kecil (hasil skala bisa berderau):')
    for _c, _s in _near_zero:
        print('     %-28s std=%.3g' % (_c, _s))
else:
    print('  tidak ada kolom dengan std mendekati nol.')

_mask = np.ones(len(FEATURE_COLS), dtype=bool)
if SCALE_ONLY_UNBOUNDED:
    _mask = np.array([_c in UNBOUNDED_COLS for _c in FEATURE_COLS])


def scale_sequences(X):
    """Terapkan statistik train ke tensor (n, SEQ_LEN, n_features)."""
    if len(X) == 0:
        return X
    _flat = X.reshape(-1, X.shape[-1]).astype(np.float64)
    _out = _flat.copy()
    _center = SCALER.mean_[_mask]
    _scale = np.where(SCALER.scale_[_mask] < NEAR_ZERO_STD, 1.0, SCALER.scale_[_mask])
    _out[:, _mask] = (_flat[:, _mask] - _center) / _scale
    return _out.reshape(X.shape).astype(np.float32)


X_train = scale_sequences(SEQ['train']['X'])
X_val = scale_sequences(SEQ['val']['X'])
X_test = scale_sequences(SEQ['test']['X'])

print()
print('  %-7s %-24s %10s %10s %10s' % ('split', 'bentuk', 'mean', 'std', 'maks |x|'))
for _sp, _X in (('train', X_train), ('val', X_val), ('test', X_test)):
    print('  %-7s %-24s %10.4f %10.4f %10.2f'
          % (_sp, str(_X.shape), float(_X.mean()), float(_X.std()), float(np.abs(_X).max())))
if not np.isfinite(X_train).all() or not np.isfinite(X_val).all() or not np.isfinite(X_test).all():
    raise SystemExit('Ada NaN/inf setelah scaling — periksa kolom berstd nol.')
print('  tidak ada NaN/inf setelah scaling.')

# matriks tabular (interval terakhir window) untuk Random Forest, TANPA scaling
X_train_tab = SEQ['train']['X'][:, -1, :]
X_val_tab = SEQ['val']['X'][:, -1, :]
X_test_tab = SEQ['test']['X'][:, -1, :]
print()
print('  matriks tabular untuk Random Forest (fitur interval terakhir, tanpa scaling):')
print('     train %s | val %s | test %s'
      % (X_train_tab.shape, X_val_tab.shape, X_test_tab.shape))

# class weight dari train saja
_classes = np.arange(N_CLASSES)
_present = np.unique(y_train)
if len(_present) == N_CLASSES:
    _cw = compute_class_weight('balanced', classes=_classes, y=y_train)
else:
    _cw = np.ones(N_CLASSES)
    _bal = compute_class_weight('balanced', classes=_present, y=y_train)
    for _c, _w in zip(_present, _bal):
        _cw[_c] = _w
    print('  CATATAN: kelas %s tidak ada di train; bobotnya diset 1.0'
          % [LABEL_NAMES[_i] for _i in _classes if _i not in _present])
CLASS_WEIGHT = {int(_i): float(_w) for _i, _w in enumerate(_cw)}
print()
print('  class_weight (dari train): %s'
      % {LABEL_NAMES[_k]: round(_v, 3) for _k, _v in CLASS_WEIGHT.items()})
SCALING_OK = True
print()
print('SCALING_OK -> lanjut Cell 4')
''')

md(r'''## Cell 4 — Baseline: Random Forest

Versi tabular: hanya fitur **interval terakhir** di setiap window, dengan label yang sama seperti
model sequence. Ini baseline yang jujur — kalau model deep learning tidak mengalahkan angka ini,
struktur temporal 6 interval tidak memberi tambahan apa pun.

Fitur tidak diskalakan (pohon tidak peduli skala), `class_weight='balanced'` untuk mengimbangi
kelas, `random_state=42`. Selain metrik, dicetak 15 fitur paling berpengaruh — berguna untuk
memeriksa apakah model bersandar pada fitur yang masuk akal atau pada kolom pembukuan seperti
`pos_in_episode`.
''')

code(r'''# ==============================================================================
# CELL 4 — BASELINE RANDOM FOREST (fitur interval terakhir)
# ==============================================================================
if not globals().get('SCALING_OK'):
    raise RuntimeError('Jalankan Cell 3 dulu.')

# ---------------------------- PARAMETER --------------------------------------
RF_PARAMS = dict(n_estimators=300, max_depth=None, min_samples_leaf=2,
                 class_weight='balanced', random_state=SEED, n_jobs=-1)
# -----------------------------------------------------------------------------

hdr('CELL 4 — RANDOM FOREST')
print('  parameter: %s' % RF_PARAMS)
print('  input    : %s (fitur interval terakhir, tanpa scaling)' % (X_train_tab.shape,))

MODELS = globals().get('MODELS', {})
rf = RandomForestClassifier(**RF_PARAMS)
rf.fit(X_train_tab, y_train)
MODELS['Random Forest'] = rf
print('  selesai dilatih: %d pohon, kedalaman rata-rata %.1f'
      % (len(rf.estimators_), float(np.mean([_e.get_depth() for _e in rf.estimators_]))))

_ = evaluate_model('Random Forest', y_val, rf.predict(X_val_tab), 'val')
_ = evaluate_model('Random Forest', y_test, rf.predict(X_test_tab), 'test')
_ = evaluate_model('Random Forest', y_train, rf.predict(X_train_tab), 'train',
                   show_report=False)

print()
print('  15 FITUR PALING BERPENGARUH')
_imp = (pd.Series(rf.feature_importances_, index=FEATURE_COLS)
        .sort_values(ascending=False))
for _rank, (_name, _val) in enumerate(_imp.head(15).items(), 1):
    print('    %2d. %-30s %.4f  %s' % (_rank, _name, _val, '#' * int(_val * 200)))
print('    (jumlah importance seluruh fitur = %.3f)' % float(_imp.sum()))
_bookkeeping = [_c for _c in ['pos_in_episode', 'gap_to_prev_min', 'n_frames',
                              'n_source_files', 'n_sessions'] if _c in _imp.index]
if _bookkeeping:
    print()
    print('    Porsi importance kolom pembukuan (bukan lalu lintas):')
    for _c in _bookkeeping:
        print('      %-24s %.4f' % (_c, float(_imp[_c])))
    print('      total %.4f — kalau angka ini besar, model belajar dari struktur'
          % float(_imp[_bookkeeping].sum()))
    print('      perekaman, bukan dari pola lalu lintas.')

_gap = (RESULTS['Random Forest']['train']['macro_f1']
        - RESULTS['Random Forest']['test']['macro_f1'])
print()
print('  macro-F1 train %.4f vs test %.4f (selisih %.4f)'
      % (RESULTS['Random Forest']['train']['macro_f1'],
         RESULTS['Random Forest']['test']['macro_f1'], _gap))
if _gap > 0.25:
    print('  Selisih besar = overfitting; wajar untuk %s sample dengan %d fitur.'
          % (format(len(y_train), ','), N_FEATURES))
RF_OK = True
print()
print('RF_OK -> lanjut Cell 5')
''')

md(r'''## Cell 5 — CNN-1D

Conv1D di atas sequence `(6, n_features)`, lalu GlobalAveragePooling1D, Dense, Dropout, softmax
3 kelas. `sparse_categorical_crossentropy`, Adam, EarlyStopping pada `val_loss` dengan
`patience=10` dan `restore_best_weights=True`, batch 32, maksimum 100 epoch.

Cell ini juga mendefinisikan `fit_and_eval()` yang dipakai ulang oleh Cell 6 dan 7, supaya ketiga
model deep learning dilatih dan dievaluasi dengan prosedur yang identik — satu-satunya yang
berbeda adalah arsitekturnya.

Rasio sample : parameter dicetak sebelum pelatihan. Kalau parameternya jauh lebih banyak daripada
sample (kemungkinan besar begitu di sini), angka test harus dibaca sebagai indikatif, dan model
kecil lebih dipercaya daripada model besar yang kebetulan lebih tinggi satu-dua poin.
''')

code(r'''# ==============================================================================
# CELL 5 — CNN-1D
# ==============================================================================
if not globals().get('RF_OK'):
    raise RuntimeError('Jalankan Cell 4 dulu.')

# ---------------------------- PARAMETER --------------------------------------
EPOCHS      = 100
BATCH_SIZE  = 32
PATIENCE    = 10
LR          = 1e-3
DROPOUT     = 0.3
USE_CLASS_WEIGHT = True
# -----------------------------------------------------------------------------

INPUT_SHAPE = (SEQ_LEN, N_FEATURES)
HISTORIES = globals().get('HISTORIES', {})


def fit_and_eval(name, model, epochs=EPOCHS, batch_size=BATCH_SIZE, patience=PATIENCE,
                 use_class_weight=USE_CLASS_WEIGHT, verbose=0):
    """Latih model Keras dengan prosedur identik, lalu evaluasi val + test."""
    _n_par = model.count_params()
    print('  parameter model : %s' % format(_n_par, ','))
    print('  sample train    : %s  -> rasio sample:parameter = 1 : %.1f'
          % (format(len(y_train), ','), _n_par / max(1, len(y_train))))
    if _n_par > 5 * len(y_train):
        print('  CATATAN: parameter jauh melebihi jumlah sample; overfitting sangat mungkin.')
    model.summary(print_fn=lambda _l: print('    ' + _l))

    _cb = [keras.callbacks.EarlyStopping(monitor='val_loss', patience=patience,
                                        restore_best_weights=True, verbose=0)]
    _hist = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs, batch_size=batch_size, shuffle=True, verbose=verbose,
        class_weight=(CLASS_WEIGHT if use_class_weight else None),
        callbacks=_cb)
    HISTORIES[name] = _hist.history
    _ep_run = len(_hist.history['loss'])
    _best_ep = int(np.argmin(_hist.history['val_loss'])) + 1
    print()
    print('  epoch dijalankan : %d dari %d (early stopping)' % (_ep_run, epochs))
    print('  epoch terbaik    : %d  (val_loss %.4f, val_accuracy %.4f)'
          % (_best_ep, _hist.history['val_loss'][_best_ep - 1],
             _hist.history.get('accuracy' if 'val_accuracy' not in _hist.history
                               else 'val_accuracy', [float('nan')])[_best_ep - 1]))
    print('  loss train akhir : %.4f | loss val akhir : %.4f'
          % (_hist.history['loss'][-1], _hist.history['val_loss'][-1]))

    _pv = np.argmax(model.predict(X_val, verbose=0), axis=1)
    _pt = np.argmax(model.predict(X_test, verbose=0), axis=1)
    _pr = np.argmax(model.predict(X_train, verbose=0), axis=1)
    evaluate_model(name, y_val, _pv, 'val')
    evaluate_model(name, y_test, _pt, 'test')
    evaluate_model(name, y_train, _pr, 'train', show_report=False)
    MODELS[name] = model
    return model


def build_cnn(input_shape=INPUT_SHAPE, n_classes=N_CLASSES, dropout=DROPOUT):
    keras.utils.set_random_seed(SEED)
    return keras.Sequential([
        layers.Input(shape=input_shape, name='sequence'),
        layers.Conv1D(64, 3, padding='same', activation='relu', name='conv1'),
        layers.BatchNormalization(name='bn1'),
        layers.Conv1D(32, 3, padding='same', activation='relu', name='conv2'),
        layers.GlobalAveragePooling1D(name='gap'),
        layers.Dense(32, activation='relu', name='dense1'),
        layers.Dropout(dropout, name='drop1'),
        layers.Dense(n_classes, activation='softmax', name='output'),
    ], name='CNN1D')


hdr('CELL 5 — CNN-1D')
print('  input shape : %s | kelas: %d' % (INPUT_SHAPE, N_CLASSES))
print('  optimizer Adam(lr=%s), loss sparse_categorical_crossentropy' % LR)
print('  EarlyStopping(val_loss, patience=%d, restore_best_weights=True)' % PATIENCE)
print('  class_weight dipakai: %s' % USE_CLASS_WEIGHT)
print()
cnn = build_cnn()
cnn.compile(optimizer=keras.optimizers.Adam(learning_rate=LR),
            loss='sparse_categorical_crossentropy', metrics=['accuracy'])
fit_and_eval('CNN', cnn)
CNN_OK = True
print()
print('CNN_OK -> lanjut Cell 6')
''')

md(r'''## Cell 6 — CNN + LSTM

Conv1D dulu sebagai ekstraktor fitur per timestep, lalu LSTM membaca urutan hasil konvolusi,
diikuti Dense + Dropout + softmax. Prosedur pelatihan dan evaluasi sama persis dengan Cell 5
(`fit_and_eval`), jadi perbandingan antar model hanya mencerminkan arsitektur.

Catatan: dengan sequence hanya 6 langkah, keuntungan LSTM atas pooling sederhana biasanya kecil.
Kalau CNN-1D dan CNN+LSTM hampir sama, itu temuan yang layak dilaporkan, bukan kegagalan tuning.
''')

code(r'''# ==============================================================================
# CELL 6 — CNN + LSTM
# ==============================================================================
if not globals().get('CNN_OK'):
    raise RuntimeError('Jalankan Cell 5 dulu.')

LSTM_UNITS = 32


def build_cnn_lstm(input_shape=INPUT_SHAPE, n_classes=N_CLASSES, dropout=DROPOUT,
                   units=LSTM_UNITS):
    keras.utils.set_random_seed(SEED)
    return keras.Sequential([
        layers.Input(shape=input_shape, name='sequence'),
        layers.Conv1D(64, 3, padding='same', activation='relu', name='conv1'),
        layers.BatchNormalization(name='bn1'),
        layers.LSTM(units, name='lstm'),
        layers.Dense(32, activation='relu', name='dense1'),
        layers.Dropout(dropout, name='drop1'),
        layers.Dense(n_classes, activation='softmax', name='output'),
    ], name='CNN_LSTM')


hdr('CELL 6 — CNN + LSTM')
print('  Conv1D(64,3) -> BatchNorm -> LSTM(%d) -> Dense(32) -> Dropout(%.1f) -> softmax'
      % (LSTM_UNITS, DROPOUT))
print()
cnn_lstm = build_cnn_lstm()
cnn_lstm.compile(optimizer=keras.optimizers.Adam(learning_rate=LR),
                 loss='sparse_categorical_crossentropy', metrics=['accuracy'])
fit_and_eval('CNN+LSTM', cnn_lstm)
CNN_LSTM_OK = True
print()
print('CNN_LSTM_OK -> lanjut Cell 7')
''')

md(r'''## Cell 7 — CNN + BiLSTM

Sama dengan Cell 6, hanya LSTM diganti `Bidirectional(LSTM(...))` sehingga sequence dibaca dari
dua arah. Parameter rekuren menjadi dua kali lipat — pada dataset sekecil ini itu menambah risiko
overfitting, jadi bandingkan bukan hanya macro-F1 test tetapi juga selisih train–test yang
dicetak di Cell 8.

Perlu diingat: membaca dari arah belakang berarti memakai informasi dari langkah waktu setelahnya
**di dalam window**. Karena window seluruhnya berada di masa lalu relatif terhadap target (mode
`next_interval`), ini tetap sah dan bukan kebocoran.
''')

code(r'''# ==============================================================================
# CELL 7 — CNN + BiLSTM
# ==============================================================================
if not globals().get('CNN_LSTM_OK'):
    raise RuntimeError('Jalankan Cell 6 dulu.')


def build_cnn_bilstm(input_shape=INPUT_SHAPE, n_classes=N_CLASSES, dropout=DROPOUT,
                     units=LSTM_UNITS):
    keras.utils.set_random_seed(SEED)
    return keras.Sequential([
        layers.Input(shape=input_shape, name='sequence'),
        layers.Conv1D(64, 3, padding='same', activation='relu', name='conv1'),
        layers.BatchNormalization(name='bn1'),
        layers.Bidirectional(layers.LSTM(units), name='bilstm'),
        layers.Dense(32, activation='relu', name='dense1'),
        layers.Dropout(dropout, name='drop1'),
        layers.Dense(n_classes, activation='softmax', name='output'),
    ], name='CNN_BiLSTM')


hdr('CELL 7 — CNN + BiLSTM')
print('  Conv1D(64,3) -> BatchNorm -> Bidirectional(LSTM(%d)) -> Dense(32) -> softmax'
      % LSTM_UNITS)
print()
cnn_bilstm = build_cnn_bilstm()
cnn_bilstm.compile(optimizer=keras.optimizers.Adam(learning_rate=LR),
                   loss='sparse_categorical_crossentropy', metrics=['accuracy'])
fit_and_eval('CNN+BiLSTM', cnn_bilstm)
CNN_BILSTM_OK = True
print()
print('CNN_BILSTM_OK -> lanjut Cell 8')
''')

md(r'''## Cell 8 — Tabel Perbandingan & Simpan Model Terbaik

Menyusun satu DataFrame berisi accuracy, macro-F1, weighted-F1, dan F1 per kelas untuk keempat
model pada val dan test, plus kolom `macro_f1_train_test_gap` sebagai indikator overfitting.
Model terbaik dipilih berdasarkan **macro-F1 test**.

Yang disimpan ke `/kaggle/working/`:

- `phase6_model_comparison.csv` — tabel perbandingan
- `phase6_best_model/` — model terbaik (`model.keras` untuk Keras, `model.joblib` untuk Random
  Forest), ditambah `scaler.joblib`, `feature_columns.json`, dan `metadata.json` berisi seed,
  `SEQ_LEN`, `TARGET_MODE`, nama kelas, serta metrik model terbaik

Tanpa scaler dan daftar kolom, bobot model tidak bisa dipakai ulang — itu sebabnya keduanya ikut
disimpan, bukan hanya modelnya.
''')

code(r'''# ==============================================================================
# CELL 8 — TABEL PERBANDINGAN + SIMPAN MODEL TERBAIK
# ==============================================================================
if not globals().get('CNN_BILSTM_OK'):
    raise RuntimeError('Jalankan Cell 7 dulu.')

import joblib

MODEL_ORDER = ['Random Forest', 'CNN', 'CNN+LSTM', 'CNN+BiLSTM']
hdr('CELL 8 — PERBANDINGAN MODEL')

_rows = []
for _name in MODEL_ORDER:
    if _name not in RESULTS:
        print('  %s belum dievaluasi, dilewati.' % _name)
        continue
    for _split in ('val', 'test'):
        _r = RESULTS[_name].get(_split)
        if _r is None:
            continue
        _row = {'model': _name, 'split': _split,
                'accuracy': round(_r['accuracy'], 4),
                'macro_f1': round(_r['macro_f1'], 4),
                'weighted_f1': round(_r['weighted_f1'], 4)}
        for _cn in LABEL_NAMES:
            _row['f1_' + _cn] = round(_r['per_class_f1'][_cn], 4)
        _tr = RESULTS[_name].get('train')
        _row['macro_f1_train_test_gap'] = (
            round(_tr['macro_f1'] - RESULTS[_name]['test']['macro_f1'], 4)
            if _tr and 'test' in RESULTS[_name] else np.nan)
        _rows.append(_row)

df_cmp = pd.DataFrame(_rows)
print()
print(df_cmp.to_string(index=False))

print()
print('  RINGKAS — hanya split test, diurutkan macro-F1:')
_test_only = (df_cmp[df_cmp['split'] == 'test']
              .sort_values('macro_f1', ascending=False)
              .set_index('model'))
print(_test_only[['accuracy', 'macro_f1', 'weighted_f1']
                 + ['f1_' + _c for _c in LABEL_NAMES]
                 + ['macro_f1_train_test_gap']].to_string())

BEST_MODEL_NAME = _test_only.index[0]
_best_macro = float(_test_only.loc[BEST_MODEL_NAME, 'macro_f1'])
print()
print('  MODEL TERBAIK (macro-F1 test) : %s  (%.4f)' % (BEST_MODEL_NAME, _best_macro))
_rf_macro = float(_test_only.loc['Random Forest', 'macro_f1']) \
    if 'Random Forest' in _test_only.index else float('nan')
if BEST_MODEL_NAME != 'Random Forest' and np.isfinite(_rf_macro):
    print('  selisih terhadap baseline Random Forest : %+.4f' % (_best_macro - _rf_macro))
    if _best_macro - _rf_macro < 0.02:
        print('  Selisih di bawah 0,02 pada %s sample test: perbedaan sebesar ini'
              % format(len(y_test), ','))
        print('  tidak bisa dianggap bermakna tanpa pengulangan multi-seed.')
elif BEST_MODEL_NAME == 'Random Forest':
    print('  Baseline tabular mengalahkan ketiga model sequence — laporkan apa adanya;')
    print('  itu berarti struktur temporal 6 interval tidak memberi tambahan di data ini.')
''' + r'''

_cmp_path = os.path.join(OUT_DIR, 'phase6_model_comparison.csv')
df_cmp.to_csv(_cmp_path, index=False)
print()
print('  Tersimpan: %s (%s baris)' % (_cmp_path, format(len(df_cmp), ',')))

# ---- simpan model terbaik + artefak pendukung -------------------------------
_best_dir = os.path.join(OUT_DIR, 'phase6_best_model')
os.makedirs(_best_dir, exist_ok=True)
_best = MODELS[BEST_MODEL_NAME]
_saved_as = None
if isinstance(_best, keras.Model):
    _saved_as = os.path.join(_best_dir, 'model.keras')
    _best.save(_saved_as)
    _best.save_weights(os.path.join(_best_dir, 'weights.weights.h5'))
else:
    _saved_as = os.path.join(_best_dir, 'model.joblib')
    joblib.dump(_best, _saved_as)

joblib.dump(SCALER, os.path.join(_best_dir, 'scaler.joblib'))
with open(os.path.join(_best_dir, 'feature_columns.json'), 'w', encoding='utf-8') as _fh:
    json.dump(FEATURE_COLS, _fh, indent=2)
with open(os.path.join(_best_dir, 'metadata.json'), 'w', encoding='utf-8') as _fh:
    json.dump({
        'best_model': BEST_MODEL_NAME,
        'selection_metric': 'test macro_f1',
        'test_macro_f1': _best_macro,
        'seed': SEED,
        'seq_len': SEQ_LEN,
        'stride': STRIDE,
        'target_mode': TARGET_MODE,
        'n_features': N_FEATURES,
        'label_names': LABEL_NAMES,
        'label_column': LABEL_COL,
        'scaling': ('uniform StandardScaler on all features'
                    if not SCALE_ONLY_UNBOUNDED else 'StandardScaler on unbounded features only'),
        'scaler_fitted_on': 'unique train intervals',
        'class_weight': CLASS_WEIGHT,
        'train_val_test_sequences': [int(len(y_train)), int(len(y_val)), int(len(y_test))],
        'metrics': RESULTS[BEST_MODEL_NAME],
        'model_file': os.path.basename(_saved_as),
    }, _fh, indent=2)

print('  Tersimpan di %s/' % _best_dir)
for _f in sorted(os.listdir(_best_dir)):
    _p = os.path.join(_best_dir, _f)
    print('     %-28s %8.1f KB' % (_f, os.path.getsize(_p) / 1024.0))

hdr('CATATAN UNTUK BAB 4')
print('  1. Sequence: %s train / %s val / %s test — kecil. Selisih beberapa poin antar'
      % (format(len(y_train), ','), format(len(y_val), ','), format(len(y_test), ',')))
print('     model belum tentu berarti; ulangi dengan beberapa seed sebelum menyebut ada')
print('     model yang menang.')
print('  2. TARGET_MODE = %r. Kalau ini "last_in_window", angka di atas tidak valid'
      % TARGET_MODE)
print('     sebagai hasil prediksi — lihat probe kebocoran di Cell 2.')
print('  3. Kolom macro_f1_train_test_gap menunjukkan besarnya overfitting per model.')
print('  4. Skema di notebook ini (bin 5 menit, window 6, 3 kelas) belum sama dengan')
print('     Bab 3 (bin 15 menit, window 2, 4 kelas). Selaraskan dulu sebelum angkanya')
print('     masuk TABLE IV/V.')
print()
print('SELESAI.')
''')


md(r'''---

## Cell 9 — Uji Kekokohan Multi-Seed

Hasil satu seed (42): Random Forest test macro-F1 **0,7201** mengalahkan CNN 0,5328,
CNN+LSTM 0,6393, dan CNN+BiLSTM 0,6081. Dengan hanya **1.734 train / 114 val / 267 test**
sequence, selisih sebesar itu bisa berasal dari inisialisasi, bukan dari kemampuan model. Cell ini
melatih ulang keempat model pada 5 seed (42, 123, 7, 2024, 999) dan memeriksa apakah keunggulan
Random Forest bertahan.

Sequence **tidak dibangun ulang** — `X_train/X_val/X_test` dan versi tabularnya dipakai apa adanya
dari Cell 2–3, jadi satu-satunya yang berubah antar iterasi adalah seed.

Dua hal yang perlu diingat saat membaca hasilnya:

1. **Val hanya 114 sequence.** EarlyStopping memilih epoch terbaik berdasarkan `val_loss` di 114
   sample, jadi pemilihan model itu sendiri berderau. Sebagian selisih antar seed pada model deep
   learning berasal dari sini, bukan dari arsitektur.
2. **Random Forest hanya melihat fitur interval terakhir**, sementara ketiga model lain melihat 6
   langkah waktu. Kalau Random Forest tetap menang, artinya window 6 interval tidak menyumbang
   informasi tambahan pada data ini — itu temuan yang layak dilaporkan, bukan kegagalan tuning.

Selain uji non-overlap yang Anda minta (RF mean − std vs DL mean + std), cell ini juga melakukan
**perbandingan berpasangan**: karena kelima seed sama untuk semua model, selisih per seed bisa
dihitung langsung, dan jumlah seed yang dimenangkan Random Forest dilaporkan. Perbandingan
berpasangan lebih sensitif daripada non-overlap ketika jumlah seed sedikit.

**Perkiraan waktu:** 5 seed × (1 Random Forest + 3 model Keras) = 20 pelatihan. Pada GPU Kaggle
T4 dengan dataset sekecil ini biasanya 1–3 menit per model Keras (EarlyStopping aktif), jadi
sekitar 15–45 menit total. Cell mencetak waktu tiap seed dan estimasi sisa setelah seed pertama.
Setel `SEEDS = [42, 123, 7]` kalau ingin lebih cepat, atau `SKIP_DEEP = True` untuk hanya menguji
Random Forest.
''')

code(r'''# ==============================================================================
# CELL 9 — UJI KEKOKOHAN MULTI-SEED (memakai ulang sequence dari Cell 2-3)
# ==============================================================================
import time

if not globals().get('CNN_BILSTM_OK'):
    raise RuntimeError('Jalankan Cell 1-8 dulu; cell ini memakai ulang datanya.')
for _needed in ('build_cnn', 'build_cnn_lstm', 'build_cnn_bilstm'):
    if _needed not in globals():
        raise RuntimeError('Fungsi %s belum ada — jalankan Cell 5-7 dulu.' % _needed)

# ---------------------------- PARAMETER --------------------------------------
SEEDS      = [42, 123, 7, 2024, 999]
SKIP_DEEP  = False          # True = hanya Random Forest (cepat)
DEEP_MODELS = [('CNN', build_cnn), ('CNN+LSTM', build_cnn_lstm),
               ('CNN+BiLSTM', build_cnn_bilstm)]
# -----------------------------------------------------------------------------

hdr('CELL 9 — MULTI-SEED ROBUSTNESS (%d seed)' % len(SEEDS))
print('  seed            : %s' % SEEDS)
print('  data dipakai ulang dari Cell 2-3, tidak dibangun ulang:')
print('    sequence train/val/test : %s / %s / %s'
      % (format(len(y_train), ','), format(len(y_val), ','), format(len(y_test), ',')))
print('    tabular (interval akhir): %s' % (X_train_tab.shape,))
print('  hyperparameter identik dengan Cell 4-7 (RF %d pohon, EarlyStopping patience %d,'
      % (RF_PARAMS['n_estimators'], PATIENCE))
print('  batch %d, maks %d epoch, class_weight %s)' % (BATCH_SIZE, EPOCHS, USE_CLASS_WEIGHT))
print('  perkiraan: %d pelatihan (%d RF + %d Keras)'
      % (len(SEEDS) * (1 + (0 if SKIP_DEEP else len(DEEP_MODELS))), len(SEEDS),
         0 if SKIP_DEEP else len(SEEDS) * len(DEEP_MODELS)))


def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    keras.utils.set_random_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)


def test_metrics(y_true, y_pred):
    return {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'macro_f1': float(f1_score(y_true, y_pred, average='macro', zero_division=0)),
        'weighted_f1': float(f1_score(y_true, y_pred, average='weighted', zero_division=0)),
    }


def train_keras_quiet(model):
    """Latih dengan konfigurasi sama seperti Cell 5-7, tanpa mencetak per-epoch."""
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=LR),
                  loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    _cb = [keras.callbacks.EarlyStopping(monitor='val_loss', patience=PATIENCE,
                                        restore_best_weights=True, verbose=0)]
    _h = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                   epochs=EPOCHS, batch_size=BATCH_SIZE, shuffle=True, verbose=0,
                   class_weight=(CLASS_WEIGHT if USE_CLASS_WEIGHT else None),
                   callbacks=_cb)
    return model, len(_h.history['loss'])


_ORIG_SEED = SEED
_rows = []
_t_start = time.time()
for _si, _seed in enumerate(SEEDS, 1):
    _t_seed = time.time()
    print()
    print('-' * 78)
    print('SEED %d  (%d/%d)' % (_seed, _si, len(SEEDS)))
    print('-' * 78)

    # --- Random Forest ---
    set_all_seeds(_seed)
    _rf_params = dict(RF_PARAMS)
    _rf_params['random_state'] = _seed
    _rf = RandomForestClassifier(**_rf_params)
    _rf.fit(X_train_tab, y_train)
    _m = test_metrics(y_test, _rf.predict(X_test_tab))
    _rows.append(dict(seed=_seed, model='Random Forest', epochs_run=np.nan, **_m))
    print('  %-12s accuracy %.4f | macro-F1 %.4f | weighted-F1 %.4f'
          % ('Random Forest', _m['accuracy'], _m['macro_f1'], _m['weighted_f1']))

    # --- model Keras ---
    if not SKIP_DEEP:
        for _name, _builder in DEEP_MODELS:
            set_all_seeds(_seed)
            # build_* memanggil keras.utils.set_random_seed(SEED) dari variabel global,
            # jadi SEED digeser sementara supaya arsitektur & inisialisasi memakai seed ini
            globals()['SEED'] = _seed
            _model = _builder()
            _model, _ep = train_keras_quiet(_model)
            _pred = np.argmax(_model.predict(X_test, verbose=0), axis=1)
            _m = test_metrics(y_test, _pred)
            _rows.append(dict(seed=_seed, model=_name, epochs_run=int(_ep), **_m))
            print('  %-12s accuracy %.4f | macro-F1 %.4f | weighted-F1 %.4f  (%d epoch)'
                  % (_name, _m['accuracy'], _m['macro_f1'], _m['weighted_f1'], _ep))
            keras.backend.clear_session()

    _el = time.time() - _t_seed
    _avg = (time.time() - _t_start) / _si
    print('  waktu seed ini %.1f detik | rata-rata %.1f detik | estimasi sisa %.1f menit'
          % (_el, _avg, _avg * (len(SEEDS) - _si) / 60.0))

globals()['SEED'] = _ORIG_SEED
print()
print('  total waktu: %.1f menit' % ((time.time() - _t_start) / 60.0))
''' + r'''

# ---- agregasi per model -----------------------------------------------------
hdr('AGREGASI 5 SEED (split test)')
df_seed = pd.DataFrame(_rows)
_agg = (df_seed.groupby('model')
        .agg(n_seed=('macro_f1', 'size'),
             mean_macro_f1=('macro_f1', 'mean'),
             std_macro_f1=('macro_f1', 'std'),
             min_macro_f1=('macro_f1', 'min'),
             max_macro_f1=('macro_f1', 'max'),
             mean_accuracy=('accuracy', 'mean'),
             std_accuracy=('accuracy', 'std'),
             min_accuracy=('accuracy', 'min'),
             max_accuracy=('accuracy', 'max'),
             mean_weighted_f1=('weighted_f1', 'mean'))
        .sort_values('mean_macro_f1', ascending=False)
        .round(4))
print(_agg.to_string())
print()
print('  std memakai ddof=1 (std sampel) atas %d seed.' % len(SEEDS))
print()
print('  Nilai per seed (macro-F1 test):')
_pivot = df_seed.pivot(index='seed', columns='model', values='macro_f1').round(4)
_pivot = _pivot[[_c for _c in ['Random Forest', 'CNN', 'CNN+LSTM', 'CNN+BiLSTM']
                 if _c in _pivot.columns]]
print(_pivot.to_string())

# ---- uji non-overlap RF vs tiap model deep learning -------------------------
hdr('UJI NON-OVERLAP: RF (mean - std) vs DL (mean + std)')
_RF = 'Random Forest'
if _RF not in _agg.index:
    print('  Random Forest tidak ada di hasil, uji dilewati.')
    _holds_all = False
else:
    _rf_mean = float(_agg.loc[_RF, 'mean_macro_f1'])
    _rf_std = float(_agg.loc[_RF, 'std_macro_f1'])
    _rf_low = _rf_mean - _rf_std
    print('  Random Forest : mean %.4f - std %.4f = batas bawah %.4f'
          % (_rf_mean, _rf_std, _rf_low))
    print()
    print('  %-12s %10s %10s %12s   %s'
          % ('model', 'mean', 'std', 'mean+std', 'RF batas bawah > DL batas atas?'))
    _holds_all = True
    for _name in _agg.index:
        if _name == _RF:
            continue
        _mu = float(_agg.loc[_name, 'mean_macro_f1'])
        _sd = float(_agg.loc[_name, 'std_macro_f1'])
        _hi = _mu + _sd
        _ok = _rf_low > _hi
        _holds_all = _holds_all and _ok
        print('  %-12s %10.4f %10.4f %12.4f   %s (selisih %+.4f)'
              % (_name, _mu, _sd, _hi, 'YA' if _ok else 'TIDAK', _rf_low - _hi))

# ---- perbandingan berpasangan (seed identik untuk semua model) --------------
hdr('PERBANDINGAN BERPASANGAN PER SEED')
print('  Kelima seed sama untuk semua model, jadi selisihnya bisa dipasangkan.')
print('  %-12s %12s %12s %10s' % ('model', 'RF menang', 'rata2 selisih', 'std selisih'))
_paired_ok = True
if _RF in _pivot.columns:
    for _name in _pivot.columns:
        if _name == _RF:
            continue
        _diff = _pivot[_RF] - _pivot[_name]
        _wins = int((_diff > 0).sum())
        print('  %-12s %6d / %-3d %12.4f %10.4f'
              % (_name, _wins, len(_diff), float(_diff.mean()), float(_diff.std())))
        if _wins < len(_diff):
            _paired_ok = False
else:
    _paired_ok = False
    print('  Random Forest tidak ada di tabel pivot.')

# ---- simpan -----------------------------------------------------------------
_out_csv = os.path.join(OUT_DIR, 'phase6_multiseed_results.csv')
df_seed[['seed', 'model', 'accuracy', 'macro_f1', 'weighted_f1', 'epochs_run']] \
    .sort_values(['seed', 'model']).to_csv(_out_csv, index=False)
print()
print('  Tersimpan: %s (%s baris, format panjang)' % (_out_csv, format(len(df_seed), ',')))
_agg_csv = os.path.join(OUT_DIR, 'phase6_multiseed_summary.csv')
_agg.to_csv(_agg_csv)
print('  Tersimpan: %s (ringkasan per model)' % _agg_csv)

# ---- kesimpulan bahasa biasa ------------------------------------------------
hdr('KESIMPULAN')
_best = _agg.index[0]
_second = _agg.index[1] if len(_agg.index) > 1 else None
print('  Rata-rata macro-F1 test tertinggi: %s (%.4f +/- %.4f, rentang %.4f-%.4f)'
      % (_best, _agg.loc[_best, 'mean_macro_f1'], _agg.loc[_best, 'std_macro_f1'],
         _agg.loc[_best, 'min_macro_f1'], _agg.loc[_best, 'max_macro_f1']))
if _second is not None:
    print('  Peringkat kedua: %s (%.4f +/- %.4f)'
          % (_second, _agg.loc[_second, 'mean_macro_f1'], _agg.loc[_second, 'std_macro_f1']))
print()
if _best == _RF and _holds_all and _paired_ok:
    print('  Keunggulan Random Forest BERTAHAN. Batas bawah RF (mean - std) masih di atas')
    print('  batas atas (mean + std) setiap model deep learning, dan RF menang di seluruh')
    print('  %d seed. Kesimpulan run seed tunggal sebelumnya sah untuk dilaporkan:' % len(SEEDS))
    print('  pada data sekecil ini, baseline tabular pada interval terakhir mengalahkan')
    print('  ketiga model sequence. Laporkan mean +/- std lintas seed, bukan angka satu seed.')
elif _best == _RF and (_paired_ok or _holds_all):
    print('  Random Forest tetap terbaik rata-rata, tetapi buktinya tidak penuh:')
    print('    uji non-overlap  : %s' % ('lolos' if _holds_all else 'TIDAK lolos'))
    print('    menang di semua seed: %s' % ('ya' if _paired_ok else 'tidak'))
    print('  Laporkan sebagai kecenderungan dengan mean +/- std, bukan klaim tegas, dan')
    print('  sebutkan jumlah seed serta ukuran test (%s sequence).' % format(len(y_test), ','))
elif _best == _RF:
    print('  Random Forest unggul rata-rata, tetapi sebaran antar seed saling tumpang tindih')
    print('  dan tidak menang di semua seed. Dengan %s sequence test, selisih sebesar ini'
          % format(len(y_test), ','))
    print('  belum bisa disebut nyata. Perbanyak seed atau pakai cross-validation.')
else:
    print('  Kesimpulan seed tunggal TIDAK bertahan: rata-rata lintas seed menempatkan')
    print('  %s di posisi teratas, bukan Random Forest. Angka 0,7201 dari seed 42' % _best)
    print('  ternyata bukan gambaran umum. Pakai hasil rata-rata lintas seed.')
print()
print('  Catatan tetap: val hanya %s sequence, jadi pemilihan epoch oleh EarlyStopping'
      % format(len(y_val), ','))
print('  ikut berderau; dan RF hanya melihat interval terakhir sementara model sequence')
print('  melihat %d langkah waktu.' % SEQ_LEN)
print()
print('SELESAI.')
''')

md(r'''---

## Cell 10 — Uji Kekokohan Multi-Seed, Random Forest Saja (cepat)

Versi ringan dari Cell 9: hanya Random Forest, 5 seed, memakai ulang matriks tabular
interval-terakhir (46 fitur, tanpa scaling) dari Cell 3. Selesai dalam hitungan detik, jadi bisa
dijalankan lebih dulu sebelum memutuskan apakah perlu melatih ketiga model Keras × 5 seed.

Nama variabel: matriks tabular di notebook ini bernama `X_train_tab` / `X_val_tab` / `X_test_tab`
(`X_train` sendiri adalah tensor sequence `(n, 6, 46)` yang sudah diskalakan). Cell ini memakai
yang bernama `*_tab`, dan tetap jalan kalau yang tersedia hanya array 2D bernama `X_train`.

**Batas dari uji ini:** std lintas seed hanya mengukur derau dari bootstrap dan pemilihan fitur
acak di dalam Random Forest. Test set-nya tetap 267 sequence yang sama pada semua seed, jadi angka
ini **tidak** menjawab apakah selisih 0,72 versus 0,64 terhadap model deep learning bermakna
secara statistik — untuk itu perlu test set yang berbeda-beda (cross-validation atau bootstrap
pada test).
''')

code(r'''# ==============================================================================
# CELL 10 — MULTI-SEED RANDOM FOREST SAJA (cepat, < 30 detik)
# ==============================================================================
import time

# ---------------------------- PARAMETER --------------------------------------
SEEDS_RF = [42, 123, 7, 2024, 999]
RF_BASE = dict(n_estimators=300, min_samples_leaf=2, class_weight='balanced', n_jobs=-1)
# -----------------------------------------------------------------------------

hdr('CELL 10 — RANDOM FOREST, %d SEED' % len(SEEDS_RF))

# pakai matriks tabular dari Cell 3; toleran terhadap penamaan
def _pick_tab(name_tab, name_alt):
    if name_tab in globals():
        return globals()[name_tab]
    _alt = globals().get(name_alt)
    if _alt is not None and getattr(_alt, 'ndim', 0) == 2:
        return _alt
    raise RuntimeError('Matriks tabular %s belum ada — jalankan Cell 3 dulu.' % name_tab)


Xtr = _pick_tab('X_train_tab', 'X_train')
Xva = _pick_tab('X_val_tab', 'X_val')
Xte = _pick_tab('X_test_tab', 'X_test')
for _n, _y in (('y_train', 'y_train'), ('y_val', 'y_val'), ('y_test', 'y_test')):
    if _y not in globals():
        raise RuntimeError('%s belum ada — jalankan Cell 2 dulu.' % _y)

print('  input tabular (interval terakhir, tanpa scaling):')
print('    train %s | val %s | test %s' % (Xtr.shape, Xva.shape, Xte.shape))
print('  kelas: %s' % LABEL_NAMES)
print('  hyperparameter tetap: %s' % RF_BASE)
print('  seed: %s' % SEEDS_RF)

_rows = []
_t0 = time.time()
for _seed in SEEDS_RF:
    _rf = RandomForestClassifier(random_state=_seed, **RF_BASE)
    _rf.fit(Xtr, y_train)
    _pt = _rf.predict(Xte)
    _pv = _rf.predict(Xva)
    _row = {
        'seed': _seed,
        'accuracy': float(accuracy_score(y_test, _pt)),
        'macro_f1': float(f1_score(y_test, _pt, average='macro', zero_division=0)),
        'weighted_f1': float(f1_score(y_test, _pt, average='weighted', zero_division=0)),
        'val_macro_f1': float(f1_score(y_val, _pv, average='macro', zero_division=0)),
    }
    _rows.append(_row)
    print('  seed %-5d test: accuracy %.4f | macro-F1 %.4f | weighted-F1 %.4f   (val macro-F1 %.4f)'
          % (_seed, _row['accuracy'], _row['macro_f1'], _row['weighted_f1'],
             _row['val_macro_f1']))
print('  waktu total: %.1f detik' % (time.time() - _t0))

df_rf_seed = pd.DataFrame(_rows)

hdr('AGREGASI LINTAS SEED (split test)')
_summary = df_rf_seed[['accuracy', 'macro_f1', 'weighted_f1']].agg(
    ['mean', 'std', 'min', 'max']).round(4)
print(_summary.to_string())
_mu = float(df_rf_seed['macro_f1'].mean())
_sd = float(df_rf_seed['macro_f1'].std())
_rng = float(df_rf_seed['macro_f1'].max() - df_rf_seed['macro_f1'].min())
print()
print('  macro-F1 test : %.4f +/- %.4f  (rentang %.4f, %d seed, std ddof=1)'
      % (_mu, _sd, _rng, len(SEEDS_RF)))
print('  accuracy test : %.4f +/- %.4f'
      % (float(df_rf_seed['accuracy'].mean()), float(df_rf_seed['accuracy'].std())))
print('  seed tunggal 42 sebelumnya: macro-F1 0.7201 -> selisih terhadap rata-rata %+.4f'
      % (float(df_rf_seed.loc[df_rf_seed['seed'] == 42, 'macro_f1'].iloc[0]) - _mu
         if (df_rf_seed['seed'] == 42).any() else float('nan')))

_out = os.path.join(OUT_DIR, 'phase6_rf_multiseed.csv')
df_rf_seed[['seed', 'accuracy', 'macro_f1', 'weighted_f1']].to_csv(_out, index=False)
print()
print('  Tersimpan: %s (%d baris)' % (_out, len(df_rf_seed)))

hdr('KESIMPULAN')
if _sd < 0.01:
    print('  Random Forest SANGAT STABIL lintas seed (std %.4f < 0,01). Angka macro-F1' % _sd)
    print('  praktis tidak bergantung pada seed, jadi %.4f bisa dilaporkan sebagai' % _mu)
    print('  hasil Random Forest — sertakan std-nya.')
elif _sd < 0.02:
    print('  Random Forest STABIL lintas seed (std %.4f). Laporkan %.4f +/- %.4f;'
          % (_sd, _mu, _sd))
    print('  memilih satu seed saja tidak mengubah kesimpulan.')
elif _sd < 0.05:
    print('  Random Forest CUKUP BERVARIASI (std %.4f, rentang %.4f). Jangan mengutip'
          % (_sd, _rng))
    print('  angka satu seed; laporkan rata-rata lintas seed beserta std.')
else:
    print('  Random Forest SANGAT BERVARIASI lintas seed (std %.4f, rentang %.4f).'
          % (_sd, _rng))
    print('  Angka 0,7201 dari seed 42 tidak mewakili; kesimpulan apa pun harus memakai')
    print('  rata-rata lintas seed, dan sebaiknya cross-validation.')
print()
print('  Ingat batas uji ini: test set sama (%s sequence) di semua seed, jadi std di atas'
      % format(len(y_test), ','))
print('  hanya mengukur derau internal Random Forest, bukan ketidakpastian akibat')
print('  pilihan data test. Untuk membandingkan dengan model deep learning secara sah,')
print('  jalankan Cell 9 (multi-seed keempat model) atau cross-validation.')
print()
print('SELESAI.')
''')

def make_cell(idx, kind, source):

    src = source.rstrip('\n') + '\n'
    cell = {'cell_type': kind, 'id': 'cell-%02d' % idx, 'metadata': {},
            'source': src.splitlines(keepends=True)}
    if kind == 'code':
        cell['execution_count'] = None
        cell['outputs'] = []
    return cell


def main():
    nb = {
        'cells': [make_cell(i, k, s) for i, (k, s) in enumerate(CELLS)],
        'metadata': {
            'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
            'language_info': {'name': 'python', 'version': '3.12.13',
                              'mimetype': 'text/x-python', 'file_extension': '.py',
                              'pygments_lexer': 'ipython3'},
        },
        'nbformat': 4,
        'nbformat_minor': 5,
    }
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding='utf-8')

    check = json.loads(OUT.read_text(encoding='utf-8'))
    n_md = sum(1 for c in check['cells'] if c['cell_type'] == 'markdown')
    n_code = sum(1 for c in check['cells'] if c['cell_type'] == 'code')
    print('File   : %s' % OUT)
    print('Ukuran : %.1f KB' % (OUT.stat().st_size / 1024.0))
    print('Cell   : %d total = %d markdown + %d code' % (len(check['cells']), n_md, n_code))
    ok = True
    for i, c in enumerate(check['cells']):
        src = ''.join(c['source'])
        status = 'OK'
        if not src.strip():
            status, ok = 'KOSONG!', False
        elif c['cell_type'] == 'code':
            try:
                compile(src, '<cell %d>' % i, 'exec')
            except SyntaxError as exc:
                status, ok = 'SYNTAX ERROR baris %s: %s' % (exc.lineno, exc.msg), False
        print('  cell %2d  %-8s %4d baris  %s' % (i, c['cell_type'],
                                                  len(src.splitlines()), status))
    if n_code != 10 or n_md != 11:
        ok = False
        print('GAGAL: diharapkan 11 markdown (judul + 10) + 10 code cell.')
    print('HASIL  :', 'SEMUA CELL VALID' if ok else 'ADA MASALAH — jangan dipakai')
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
