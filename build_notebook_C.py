#!/usr/bin/env python3
"""Generator untuk AVDL_Notebook_C_SHAP.ipynb (Phase 7).

7 pasang markdown + code cell: setup & muat model, nilai SHAP global, plot
importance global + per kelas, uji fitur pembukuan vs sinyal lalu lintas,
dependence plot, contoh penjelasan lokal, ringkasan untuk naskah.

Edit file INI, bukan .ipynb-nya, lalu:
    "C:/Users/ASUS/AppData/Local/Programs/Python/Python313/python.exe" build_notebook_C.py
"""

import json
from pathlib import Path

OUT = Path(__file__).with_name('AVDL_Notebook_C_SHAP.ipynb')

CELLS = []


def md(text):
    CELLS.append(('markdown', text))


def code(text):
    CELLS.append(('code', text))


md(r'''# AVDL — Notebook C: Phase 7 SHAP Explainability

Menjelaskan model final **Random Forest** (46 fitur tabular interval-terakhir, 3 kelas
low/medium/high, test macro-F1 0,7223 ± 0,0075 lintas 5 seed) dengan SHAP.

Urutan: Cell 1 → 7. Tiap cell menolak jalan kalau cell sebelumnya belum sukses.

| Cell | Isi |
|------|-----|
| 1 | Muat model, daftar fitur, metadata, dan susun ulang matriks test yang identik dengan saat pelatihan |
| 2 | `shap.TreeExplainer` → nilai SHAP per kelas, pemeriksaan bentuk dan aditivitas |
| 3 | Bar plot importance global (rata-rata 3 kelas) + rincian per kelas |
| 4 | Fitur pembukuan vs sinyal lalu lintas, dibandingkan dengan angka 10,66% dari `feature_importances_` |
| 5 | Dependence plot 5 fitur sinyal lalu lintas teratas |
| 6 | Tiga contoh penjelasan lokal (satu per kelas, prediksi benar & percaya diri) |
| 7 | Ringkasan siap dipakai di Bab 4 + `phase7_shap_summary.json` |

## Dua hal teknis yang menentukan kebenaran hasil

**Matriks test harus sama persis dengan yang dipakai saat pelatihan.** Random Forest di Notebook B
dilatih pada fitur **interval terakhir dari setiap window**, bukan pada semua baris interval. Cell 1
menyusun ulang matriks itu memakai `seq_len` dan `target_mode` dari `metadata.json`, lalu
menghitung ulang macro-F1 test dan membandingkannya dengan 0,7223 ± 0,0075. Kalau angkanya tidak
cocok, berarti rekonstruksinya berbeda dan cell berhenti dengan peringatan — menjelaskan model
memakai data yang salah lebih buruk daripada tidak menjelaskan sama sekali.

**Random Forest memakai fitur TANPA scaling.** `scaler.joblib` di folder model hanya dipakai jalur
Keras. Menerapkannya di sini akan menggeser semua nilai fitur sehingga dependence plot dan sumbu
nilai fitur menjadi tidak terbaca. Cell 1 memuat scaler hanya untuk dicatat, tidak dipakai.

## Catatan tentang perbandingan 10,66%

Angka 10,66% berasal dari `feature_importances_` berbasis penurunan impurity, yang cenderung
memihak fitur berkardinalitas tinggi dan tidak punya arah. Pangsa SHAP di Cell 4 mengukur hal yang
berbeda (kontribusi rata-rata terhadap keluaran model pada data test), jadi kedua angka **tidak
harus sama**. Yang penting adalah keduanya sama-sama kecil atau sama-sama besar; selisih beberapa
poin persen bukan pertanda kesalahan.
''')

md(r'''## Cell 1 — Setup & Load

Memuat `model.joblib`, `feature_columns.json`, `metadata.json`, dan `scaler.joblib` dari
`/kaggle/working/phase6_best_model/`, lalu menyusun ulang matriks test tabular yang identik dengan
input pelatihan Random Forest.

`shap` diimpor; kalau belum ada di environment, dipasang lewat `pip` (bukan magic `%pip`, supaya
cell tetap Python yang sah).

Pemeriksaan yang dijalankan sebelum lanjut: jumlah kolom cocok dengan `feature_columns.json`,
model memang `RandomForestClassifier`, dan macro-F1 test hasil rekonstruksi berada dalam
toleransi terhadap 0,7223 ± 0,0075.
''')

code(r'''# ==============================================================================
# CELL 1 — SETUP & LOAD
# ==============================================================================
import json
import os
import random
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

try:
    import shap
except ImportError:
    import subprocess
    print('shap belum ada, memasang...')
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'shap'], check=True)
    import shap

import matplotlib
import matplotlib.pyplot as plt

# ---------------------------- PARAMETER --------------------------------------
SEED         = 42
MODEL_DIR    = '/kaggle/working/phase6_best_model'
DATA_DIR     = '/kaggle/working'
OUT_DIR      = '/kaggle/working'
EXPECTED_MACRO_F1 = 0.7223        # rata-rata 5 seed
EXPECTED_TOL      = 0.03          # toleransi rekonstruksi
BOOKKEEPING_COLS = ['pos_in_episode', 'gap_to_prev_min', 'n_frames',
                    'n_source_files', 'n_sessions']
RF_IMPORTANCE_BOOKKEEPING = 0.1066   # 10,66% dari feature_importances_
LABEL_NAMES  = ['low', 'medium', 'high']
LABEL_COL    = 'density_label_encoded'
# -----------------------------------------------------------------------------

random.seed(SEED)
np.random.seed(SEED)
warnings.filterwarnings('ignore')
plt.rcParams.update({'figure.dpi': 110, 'font.size': 11, 'savefig.bbox': 'tight'})


def hdr(text):
    print()
    print('=' * 78)
    print(text)
    print('=' * 78)


hdr('CELL 1 — SETUP & LOAD')
print('  shap %s | numpy %s | pandas %s | matplotlib %s'
      % (shap.__version__, np.__version__, pd.__version__, matplotlib.__version__))

_need = ['model.joblib', 'feature_columns.json', 'metadata.json']
for _f in _need:
    if not os.path.exists(os.path.join(MODEL_DIR, _f)):
        raise SystemExit('%s tidak ada di %s — jalankan Cell 8 Notebook B dulu.'
                         % (_f, MODEL_DIR))

MODEL = joblib.load(os.path.join(MODEL_DIR, 'model.joblib'))
with open(os.path.join(MODEL_DIR, 'feature_columns.json'), encoding='utf-8') as _fh:
    FEATURE_COLS = json.load(_fh)
with open(os.path.join(MODEL_DIR, 'metadata.json'), encoding='utf-8') as _fh:
    META = json.load(_fh)
SCALER = None
_scaler_path = os.path.join(MODEL_DIR, 'scaler.joblib')
if os.path.exists(_scaler_path):
    SCALER = joblib.load(_scaler_path)

N_FEATURES = len(FEATURE_COLS)
N_CLASSES = len(LABEL_NAMES)
SEQ_LEN = int(META.get('seq_len', 6))
TARGET_MODE = META.get('target_mode', 'next_interval')

print()
print('  model            : %s' % type(MODEL).__name__)
print('  n_estimators     : %s' % getattr(MODEL, 'n_estimators', '?'))
print('  kelas model      : %s' % list(getattr(MODEL, 'classes_', [])))
print('  fitur            : %d' % N_FEATURES)
print('  seq_len          : %d   target_mode: %s' % (SEQ_LEN, TARGET_MODE))
print('  metadata best    : %s (test macro-F1 %.4f)'
      % (META.get('best_model'), META.get('test_macro_f1', float('nan'))))
print('  scaler dimuat    : %s (TIDAK diterapkan — Random Forest dilatih tanpa scaling)'
      % (SCALER is not None))
if type(MODEL).__name__ != 'RandomForestClassifier':
    print('  PERINGATAN: model bukan RandomForestClassifier; TreeExplainer mungkin tidak cocok.')
''' + r'''

# ---- susun ulang matriks tabular test seperti di Notebook B ------------------
_OFFSET = SEQ_LEN if TARGET_MODE == 'next_interval' else SEQ_LEN - 1


def build_tabular(df):
    """Fitur interval TERAKHIR tiap window + label sesuai target_mode."""
    _X, _y, _meta = [], [], []
    for _eid, _grp in df.groupby('episode_id', sort=False):
        _g = _grp.sort_values('interval_start')
        _F = _g[FEATURE_COLS].to_numpy(dtype=np.float64)
        _L = _g[LABEL_COL].to_numpy(dtype=np.int64)
        _t = _g['interval_start'].to_numpy()
        _loc = _g['location'].iloc[0]
        _last_start = len(_g) - _OFFSET - 1
        for _i in range(0, max(0, _last_start + 1)):
            _X.append(_F[_i + SEQ_LEN - 1])
            _y.append(_L[_i + _OFFSET])
            _meta.append((_loc, _eid, str(_t[_i + SEQ_LEN - 1]), str(_t[_i + _OFFSET])))
    if not _X:
        return (np.zeros((0, N_FEATURES)), np.zeros((0,), np.int64), pd.DataFrame())
    return (np.asarray(_X), np.asarray(_y, dtype=np.int64),
            pd.DataFrame(_meta, columns=['location', 'episode_id',
                                         'feature_time', 'target_time']))


DATA = {}
for _sp in ('train', 'val', 'test'):
    _path = os.path.join(DATA_DIR, 'phase5_%s_labeled.csv' % _sp)
    if not os.path.exists(_path):
        raise SystemExit('%s belum ada.' % _path)
    _df = pd.read_csv(_path, parse_dates=['interval_start'])
    _df = _df.sort_values(['episode_id', 'interval_start']).reset_index(drop=True)
    _missing = [_c for _c in FEATURE_COLS if _c not in _df.columns]
    if _missing:
        raise SystemExit('Kolom fitur hilang di %s: %s' % (_sp, _missing[:5]))
    DATA[_sp] = _df

X_test, y_test, META_TEST = build_tabular(DATA['test'])
X_train, y_train, _ = build_tabular(DATA['train'])
print()
print('  matriks tabular hasil rekonstruksi:')
print('    train %s | test %s' % (X_train.shape, X_test.shape))
print('    distribusi kelas test: %s'
      % ', '.join('%s=%d' % (LABEL_NAMES[_i], int((y_test == _i).sum()))
                  for _i in range(N_CLASSES)))

# ---- verifikasi: metrik harus mendekati angka yang dilaporkan ----------------
_pred = MODEL.predict(X_test)
_acc = accuracy_score(y_test, _pred)
_macro = f1_score(y_test, _pred, average='macro', zero_division=0)
print()
print('  VERIFIKASI REKONSTRUKSI')
print('    accuracy test  : %.4f' % _acc)
print('    macro-F1 test  : %.4f  (dilaporkan %.4f +/- 0.0075)'
      % (_macro, EXPECTED_MACRO_F1))
if abs(_macro - EXPECTED_MACRO_F1) > EXPECTED_TOL:
    raise SystemExit(
        'macro-F1 rekonstruksi %.4f jauh dari %.4f (toleransi %.2f). Matriks test tidak '
        'identik dengan saat pelatihan — periksa seq_len/target_mode di metadata.json '
        'sebelum menafsirkan SHAP.' % (_macro, EXPECTED_MACRO_F1, EXPECTED_TOL))
print('    cocok dalam toleransi -> matriks test sah untuk dijelaskan.')

SETUP_OK = True
print()
print('SETUP_OK -> lanjut Cell 2')
''')

md(r'''## Cell 2 — Nilai SHAP Global

`shap.TreeExplainer` adalah penjelas eksak untuk model berbasis pohon, jadi tidak perlu background
sampling seperti KernelExplainer. Untuk Random Forest 3 kelas, keluarannya adalah **satu matriks
`(n_sample, n_fitur)` per kelas**.

Bentuk keluaran `shap_values()` berbeda antar versi shap: versi lama memberi `list` berisi 3 array,
versi baru memberi satu array `(n, 46, 3)`. Cell ini menormalkan keduanya ke daftar per kelas dan
mencetak bentuk hasilnya, jadi tidak ada dugaan.

Diperiksa juga **aditivitas**: `base_value[k] + Σ SHAP[k]` harus sama dengan probabilitas kelas `k`
yang diprediksi model. Kalau selisihnya besar, nilai SHAP tidak bisa dipercaya dan sisa notebook
tidak ada gunanya.
''')

code(r'''# ==============================================================================
# CELL 2 — NILAI SHAP GLOBAL (TreeExplainer)
# ==============================================================================
if not globals().get('SETUP_OK'):
    raise RuntimeError('Jalankan Cell 1 dulu.')

hdr('CELL 2 — HITUNG NILAI SHAP')
print('  explainer : shap.TreeExplainer (eksak untuk model berbasis pohon)')
print('  data      : X_test %s' % (X_test.shape,))

EXPLAINER = shap.TreeExplainer(MODEL)
_raw = EXPLAINER.shap_values(X_test, check_additivity=False)

# --- normalkan bentuk ke daftar per kelas ------------------------------------
if isinstance(_raw, list):
    SHAP_PER_CLASS = [np.asarray(_a) for _a in _raw]
    _form = 'list panjang %d (versi shap lama)' % len(_raw)
else:
    _arr = np.asarray(_raw)
    if _arr.ndim == 3:
        SHAP_PER_CLASS = [_arr[:, :, _k] for _k in range(_arr.shape[2])]
        _form = 'array %s (versi shap baru)' % (_arr.shape,)
    else:
        SHAP_PER_CLASS = [_arr]
        _form = 'array %s (satu keluaran)' % (_arr.shape,)

BASE_VALUES = np.atleast_1d(np.asarray(EXPLAINER.expected_value, dtype=np.float64))
print()
print('  bentuk mentah      : %s' % _form)
print('  kelas terdeteksi   : %d (diharapkan %d)' % (len(SHAP_PER_CLASS), N_CLASSES))
for _k, _sv in enumerate(SHAP_PER_CLASS):
    _nm = LABEL_NAMES[_k] if _k < len(LABEL_NAMES) else 'kelas%d' % _k
    print('    %-8s shap %s | base_value %.6f | mean|SHAP| %.6f'
          % (_nm, _sv.shape, BASE_VALUES[_k] if _k < len(BASE_VALUES) else float('nan'),
             float(np.abs(_sv).mean())))
if len(SHAP_PER_CLASS) != N_CLASSES:
    raise SystemExit('Jumlah kelas SHAP (%d) != %d — periksa model.'
                     % (len(SHAP_PER_CLASS), N_CLASSES))
for _sv in SHAP_PER_CLASS:
    if _sv.shape != (X_test.shape[0], N_FEATURES):
        raise SystemExit('Bentuk SHAP %s tidak cocok dengan X_test %s.'
                         % (_sv.shape, X_test.shape))
print('  bentuk semua kelas cocok dengan X_test.')

# --- uji aditivitas ----------------------------------------------------------
_proba = MODEL.predict_proba(X_test)
_recon = np.column_stack([BASE_VALUES[_k] + SHAP_PER_CLASS[_k].sum(axis=1)
                          for _k in range(N_CLASSES)])
_err = np.abs(_recon - _proba)
print()
print('  UJI ADITIVITAS  base_value + sum(SHAP) vs predict_proba')
print('    selisih maks %.2e | rata-rata %.2e' % (_err.max(), _err.mean()))
if _err.max() > 1e-3:
    print('    PERINGATAN: selisih di atas 1e-3. Nilai SHAP mungkin tidak eksak;')
    print('    tafsirkan dengan hati-hati dan laporkan angka ini.')
else:
    print('    lolos: rekonstruksi cocok, nilai SHAP eksak.')
print('    jumlah SHAP lintas kelas per sample (harus ~0): maks %.2e'
      % float(np.abs(sum(SHAP_PER_CLASS).sum(axis=1)).max()))

# --- mean |SHAP| per fitur ---------------------------------------------------
MEAN_ABS_PER_CLASS = np.stack([np.abs(_sv).mean(axis=0) for _sv in SHAP_PER_CLASS])
MEAN_ABS_OVERALL = MEAN_ABS_PER_CLASS.mean(axis=0)
MEAN_SIGNED_PER_CLASS = np.stack([_sv.mean(axis=0) for _sv in SHAP_PER_CLASS])
IMP = (pd.Series(MEAN_ABS_OVERALL, index=FEATURE_COLS)
       .sort_values(ascending=False))
print()
print('  10 fitur teratas (mean |SHAP| rata-rata 3 kelas):')
for _r, (_n, _v) in enumerate(IMP.head(10).items(), 1):
    print('    %2d. %-30s %.6f' % (_r, _n, _v))
SHAP_OK = True
print()
print('SHAP_OK -> lanjut Cell 3')
''')

md(r'''## Cell 3 — Plot Importance Global & Per Kelas

Dua gambar:

1. `shap_summary_global.png` — bar `mean |SHAP|` dirata-ratakan atas 3 kelas, 20 fitur teratas.
   Dipakai `shap.summary_plot(..., plot_type='bar')` kalau tersedia; kalau versi shap menolak
   bentuk multi-kelas, cell jatuh ke bar matplotlib dari nilai yang sudah dihitung di Cell 2 —
   angkanya sama, hanya penggambarnya berbeda.
2. `shap_summary_perclass.png` — tiga panel, masing-masing 10 fitur teratas untuk kelas low /
   medium / high, memakai **mean SHAP bertanda** sehingga arahnya terlihat: bar positif berarti
   fitur itu mendorong prediksi **ke** kelas tersebut, bar negatif menjauhkan.

Perlu diperhatikan: `mean |SHAP|` mengukur besar pengaruh, `mean SHAP` bertanda mengukur arah
rata-rata. Fitur bisa berpengaruh besar tetapi mean bertandanya mendekati nol kalau ia mendorong
ke atas pada sebagian sample dan ke bawah pada sebagian lain — panel per kelas mencetak keduanya.
''')

code(r'''# ==============================================================================
# CELL 3 — PLOT IMPORTANCE GLOBAL & PER KELAS
# ==============================================================================
if not globals().get('SHAP_OK'):
    raise RuntimeError('Jalankan Cell 2 dulu.')

TOP_GLOBAL = 20
TOP_PER_CLASS = 10

hdr('CELL 3 — PLOT IMPORTANCE')

# ---------------- 1. global bar ----------------------------------------------
_path_global = os.path.join(OUT_DIR, 'shap_summary_global.png')
_used_shap_api = False
try:
    plt.figure(figsize=(9, 7))
    shap.summary_plot(SHAP_PER_CLASS, X_test, feature_names=FEATURE_COLS,
                      plot_type='bar', max_display=TOP_GLOBAL, show=False,
                      class_names=LABEL_NAMES)
    plt.title('SHAP global — mean |SHAP| per kelas (top %d)' % TOP_GLOBAL)
    plt.tight_layout()
    plt.savefig(_path_global)
    plt.show()
    _used_shap_api = True
except Exception as _exc:
    plt.close('all')
    print('  shap.summary_plot gagal (%s: %s) -> memakai bar matplotlib.'
          % (type(_exc).__name__, _exc))
    _top = IMP.head(TOP_GLOBAL)[::-1]
    plt.figure(figsize=(9, 0.36 * len(_top) + 1.5))
    plt.barh(_top.index, _top.values, color='#3b6ea5')
    plt.xlabel('mean |SHAP| (rata-rata %d kelas)' % N_CLASSES)
    plt.title('SHAP global — %d fitur teratas' % TOP_GLOBAL)
    plt.tight_layout()
    plt.savefig(_path_global)
    plt.show()
print('  Tersimpan: %s (%s)' % (_path_global,
                                'shap.summary_plot' if _used_shap_api else 'bar matplotlib'))

print()
print('  %d FITUR TERATAS (mean |SHAP| rata-rata kelas)' % TOP_GLOBAL)
print('  %-32s %12s %12s' % ('fitur', 'mean|SHAP|', 'pangsa'))
_total_abs = float(MEAN_ABS_OVERALL.sum())
for _r, (_n, _v) in enumerate(IMP.head(TOP_GLOBAL).items(), 1):
    print('  %2d. %-28s %12.6f %11.2f%%' % (_r, _n, _v, 100.0 * _v / _total_abs))

# ---------------- 2. per kelas ------------------------------------------------
_signed = pd.DataFrame(MEAN_SIGNED_PER_CLASS.T, index=FEATURE_COLS, columns=LABEL_NAMES)
_absol = pd.DataFrame(MEAN_ABS_PER_CLASS.T, index=FEATURE_COLS, columns=LABEL_NAMES)

_fig, _axes = plt.subplots(1, N_CLASSES, figsize=(5.2 * N_CLASSES, 6), sharex=False)
if N_CLASSES == 1:
    _axes = [_axes]
PER_CLASS_TOP = {}
for _k, _cls in enumerate(LABEL_NAMES):
    _ord = _absol[_cls].sort_values(ascending=False).head(TOP_PER_CLASS).index[::-1]
    _vals = _signed.loc[_ord, _cls]
    _colors = ['#c0392b' if _v > 0 else '#2c6fbb' for _v in _vals]
    _axes[_k].barh(list(_ord), _vals.values, color=_colors)
    _axes[_k].axvline(0, color='0.4', lw=0.8)
    _axes[_k].set_title('kelas "%s"' % _cls)
    _axes[_k].set_xlabel('mean SHAP bertanda')
    _axes[_k].tick_params(axis='y', labelsize=9)
    PER_CLASS_TOP[_cls] = [
        {'feature': _f, 'mean_abs_shap': float(_absol.loc[_f, _cls]),
         'mean_signed_shap': float(_signed.loc[_f, _cls]),
         'direction': ('mendorong ke %s' % _cls) if _signed.loc[_f, _cls] > 0
                      else ('menjauhkan dari %s' % _cls)}
        for _f in list(_ord)[::-1]]
_fig.suptitle('SHAP per kelas — %d fitur teratas (merah = mendorong ke kelas itu)'
              % TOP_PER_CLASS)
_fig.tight_layout()
_path_pc = os.path.join(OUT_DIR, 'shap_summary_perclass.png')
_fig.savefig(_path_pc)
plt.show()
print()
print('  Tersimpan: %s' % _path_pc)

for _cls in LABEL_NAMES:
    print()
    print('  KELAS "%s" — %d fitur teratas' % (_cls, TOP_PER_CLASS))
    print('    %-30s %12s %12s  %s' % ('fitur', 'mean|SHAP|', 'mean SHAP', 'arah'))
    for _d in PER_CLASS_TOP[_cls]:
        print('    %-30s %12.6f %12.6f  %s'
              % (_d['feature'], _d['mean_abs_shap'], _d['mean_signed_shap'],
                 'ke kelas ini' if _d['mean_signed_shap'] > 0 else 'menjauh'))
PLOT_OK = True
print()
print('PLOT_OK -> lanjut Cell 4')
''')

md(r'''## Cell 4 — Fitur Pembukuan vs Sinyal Lalu Lintas

Lima kolom pembukuan (`pos_in_episode`, `gap_to_prev_min`, `n_frames`, `n_source_files`,
`n_sessions`) menggambarkan **cara data terekam**, bukan keadaan lalu lintas. Kalau model bersandar
padanya, akurasinya sebagian berasal dari artefak perekaman dan tidak akan bertahan di kamera lain.

Yang dihitung: pangsa `mean |SHAP|` kelompok pembukuan terhadap total seluruh fitur, keseluruhan
dan per kelas, lalu dibandingkan dengan 10,66% dari `feature_importances_`. Kedua ukuran tidak
harus sama — impurity importance memihak fitur berkardinalitas tinggi dan tanpa arah, sementara
SHAP mengukur kontribusi pada keluaran di data test.

Ambang putusan yang dipakai: < 15% aman, 15–20% perlu dicatat sebagai keterbatasan, > 20%
mengkhawatirkan dan sebaiknya diuji dengan melatih ulang tanpa kolom pembukuan (cell mencetak
saran itu, tidak menjalankannya).
''')

code(r'''# ==============================================================================
# CELL 4 — PANGSA FITUR PEMBUKUAN VS SINYAL LALU LINTAS
# ==============================================================================
if not globals().get('PLOT_OK'):
    raise RuntimeError('Jalankan Cell 3 dulu.')

hdr('CELL 4 — PEMBUKUAN VS SINYAL LALU LINTAS')

BOOK_PRESENT = [_c for _c in BOOKKEEPING_COLS if _c in FEATURE_COLS]
BOOK_MISSING = [_c for _c in BOOKKEEPING_COLS if _c not in FEATURE_COLS]
SIGNAL_COLS = [_c for _c in FEATURE_COLS if _c not in BOOK_PRESENT]
print('  kolom pembukuan ditemukan : %d -> %s' % (len(BOOK_PRESENT), BOOK_PRESENT))
if BOOK_MISSING:
    print('  tidak ada di daftar fitur : %s' % BOOK_MISSING)
print('  kolom sinyal lalu lintas  : %d' % len(SIGNAL_COLS))

_imp_all = pd.Series(MEAN_ABS_OVERALL, index=FEATURE_COLS)
_total = float(_imp_all.sum())
_book_sum = float(_imp_all[BOOK_PRESENT].sum()) if BOOK_PRESENT else 0.0
_sig_sum = float(_imp_all[SIGNAL_COLS].sum())
BOOK_SHARE = _book_sum / _total if _total else 0.0
SIGNAL_SHARE = _sig_sum / _total if _total else 0.0

print()
print('  PANGSA mean |SHAP| (rata-rata 3 kelas)')
print('    sinyal lalu lintas : %.4f  (%.2f%%)' % (_sig_sum, 100.0 * SIGNAL_SHARE))
print('    pembukuan          : %.4f  (%.2f%%)' % (_book_sum, 100.0 * BOOK_SHARE))
print()
print('    rincian per kolom pembukuan:')
for _c in BOOK_PRESENT:
    print('      %-20s %.6f  (%.2f%% dari total)'
          % (_c, float(_imp_all[_c]), 100.0 * float(_imp_all[_c]) / _total))

print()
print('  PANGSA PEMBUKUAN PER KELAS')
_book_share_class = {}
for _k, _cls in enumerate(LABEL_NAMES):
    _tk = float(MEAN_ABS_PER_CLASS[_k].sum())
    _bk = float(pd.Series(MEAN_ABS_PER_CLASS[_k], index=FEATURE_COLS)[BOOK_PRESENT].sum()) \
        if BOOK_PRESENT else 0.0
    _book_share_class[_cls] = (_bk / _tk) if _tk else 0.0
    print('    %-8s %.2f%%' % (_cls, 100.0 * _book_share_class[_cls]))

print()
print('  PERBANDINGAN DENGAN feature_importances_')
print('    impurity importance (dilaporkan sebelumnya) : %.2f%%'
      % (100.0 * RF_IMPORTANCE_BOOKKEEPING))
print('    pangsa SHAP (cell ini)                      : %.2f%%' % (100.0 * BOOK_SHARE))
print('    selisih                                     : %+.2f poin persen'
      % (100.0 * (BOOK_SHARE - RF_IMPORTANCE_BOOKKEEPING)))
if hasattr(MODEL, 'feature_importances_'):
    _fi = pd.Series(MODEL.feature_importances_, index=FEATURE_COLS)
    _fi_book = float(_fi[BOOK_PRESENT].sum()) if BOOK_PRESENT else 0.0
    print('    dihitung ulang dari model yang dimuat        : %.2f%%' % (100.0 * _fi_book))
print('    Kedua ukuran mengukur hal berbeda, jadi selisih beberapa poin wajar.')
print('    Yang penting: keduanya berada di sisi yang sama terhadap ambang.')

print()
print('  VERDIKT')
if BOOK_SHARE < 0.15:
    print('    AMAN. Pangsa pembukuan %.2f%% di bawah 15%%, dan %.2f%% atribusi berasal'
          % (100.0 * BOOK_SHARE, 100.0 * SIGNAL_SHARE))
    print('    dari fitur sinyal lalu lintas. Model belajar terutama dari lalu lintas,')
    print('    bukan dari artefak perekaman. Tetap sebutkan angka ini di Bab 4 sebagai')
    print('    bukti, bukan diasumsikan.')
elif BOOK_SHARE < 0.20:
    print('    PERLU DICATAT. Pangsa pembukuan %.2f%% berada di 15-20%%. Model masih'
          % (100.0 * BOOK_SHARE))
    print('    didominasi sinyal lalu lintas, tetapi kontribusi struktur perekaman cukup')
    print('    besar untuk ditulis sebagai keterbatasan di Bab 5.')
else:
    print('    MENGKHAWATIRKAN. Pangsa pembukuan %.2f%% di atas 20%%: sebagian akurasi'
          % (100.0 * BOOK_SHARE))
    print('    berasal dari cara data terekam, bukan dari lalu lintas, dan kemungkinan')
    print('    tidak bertahan di kamera atau periode lain.')
    print('    Uji yang disarankan (tidak dijalankan di sini): latih ulang Random Forest')
    print('    tanpa kolom %s lalu bandingkan macro-F1 test.' % BOOK_PRESENT)
    print('    Kalau turunnya kecil, kolom itu memang bisa dibuang; kalau turunnya besar,')
    print('    itu justru bukti model bergantung pada artefak.')
_worst = max(_book_share_class, key=_book_share_class.get) if _book_share_class else None
if _worst is not None and _book_share_class[_worst] > BOOK_SHARE * 1.3:
    print()
    print('    Catatan per kelas: kelas "%s" paling bergantung pada pembukuan (%.2f%%),'
          % (_worst, 100.0 * _book_share_class[_worst]))
    print('    jauh di atas rata-rata %.2f%%.' % (100.0 * BOOK_SHARE))
BOOK_OK = True
print()
print('BOOK_OK -> lanjut Cell 5')
''')

md(r'''## Cell 5 — Dependence Plot

Untuk 5 fitur **sinyal lalu lintas** teratas (kolom pembukuan dikeluarkan), digambar hubungan
antara nilai fitur dan nilai SHAP-nya. Tiap gambar berisi tiga panel — satu per kelas — sehingga
terlihat, misalnya, apakah `total_count` yang tinggi mendorong ke `high` sekaligus menjauhkan dari
`low`.

Scatter digambar langsung dengan matplotlib alih-alih `shap.dependence_plot`, karena API itu
berubah antar versi dan memilih sendiri fitur interaksi untuk pewarnaan. Di sini pewarnaan memakai
nilai fitur itu sendiri dan garis tren biner (median SHAP per bin nilai fitur) ditambahkan supaya
polanya terbaca meski titiknya bertumpuk.

Nama file: `shap_dependence_<nama_fitur>.png` (karakter non-alfanumerik diganti `_`).
''')

code(r'''# ==============================================================================
# CELL 5 — DEPENDENCE PLOT 5 FITUR SINYAL TERATAS
# ==============================================================================
if not globals().get('BOOK_OK'):
    raise RuntimeError('Jalankan Cell 4 dulu.')

TOP_DEPENDENCE = 5
N_BINS_TREND = 10

hdr('CELL 5 — DEPENDENCE PLOT')
_signal_imp = (pd.Series(MEAN_ABS_OVERALL, index=FEATURE_COLS)[SIGNAL_COLS]
               .sort_values(ascending=False))
TOP_SIGNAL = list(_signal_imp.head(TOP_DEPENDENCE).index)
print('  %d fitur sinyal teratas: %s' % (TOP_DEPENDENCE, TOP_SIGNAL))

DEPENDENCE_FILES = {}
DEPENDENCE_STATS = {}
for _feat in TOP_SIGNAL:
    _j = FEATURE_COLS.index(_feat)
    _x = X_test[:, _j]
    _fig, _axes = plt.subplots(1, N_CLASSES, figsize=(4.6 * N_CLASSES, 3.8), sharex=True)
    if N_CLASSES == 1:
        _axes = [_axes]
    _stats = {}
    for _k, _cls in enumerate(LABEL_NAMES):
        _yv = SHAP_PER_CLASS[_k][:, _j]
        _ax = _axes[_k]
        _ax.scatter(_x, _yv, s=14, alpha=0.5, c=_x, cmap='viridis')
        _ax.axhline(0, color='0.5', lw=0.8)
        # garis tren: median SHAP per bin nilai fitur
        if np.unique(_x).size > 2:
            try:
                _edges = np.quantile(_x, np.linspace(0, 1, N_BINS_TREND + 1))
                _edges = np.unique(_edges)
                if len(_edges) > 2:
                    _idx = np.clip(np.digitize(_x, _edges[1:-1]), 0, len(_edges) - 2)
                    _cx, _cy = [], []
                    for _b in range(len(_edges) - 1):
                        _m = _idx == _b
                        if _m.sum() >= 3:
                            _cx.append(float(np.median(_x[_m])))
                            _cy.append(float(np.median(_yv[_m])))
                    if len(_cx) > 1:
                        _ax.plot(_cx, _cy, color='#c0392b', lw=1.8, marker='o', ms=3)
            except Exception:
                pass
        _corr = float(np.corrcoef(_x, _yv)[0, 1]) if np.std(_x) > 0 and np.std(_yv) > 0 else float('nan')
        _stats[_cls] = {'pearson_r': _corr,
                        'shap_min': float(_yv.min()), 'shap_max': float(_yv.max())}
        _ax.set_title('%s  (r=%.2f)' % (_cls, _corr))
        _ax.set_xlabel(_feat)
        if _k == 0:
            _ax.set_ylabel('nilai SHAP')
    _fig.suptitle('Dependence: %s' % _feat)
    _fig.tight_layout()
    _safe = ''.join(_ch if _ch.isalnum() else '_' for _ch in _feat)
    _p = os.path.join(OUT_DIR, 'shap_dependence_%s.png' % _safe)
    _fig.savefig(_p)
    plt.show()
    DEPENDENCE_FILES[_feat] = _p
    DEPENDENCE_STATS[_feat] = _stats
    print()
    print('  %s -> %s' % (_feat, os.path.basename(_p)))
    print('    rentang nilai fitur di test: %.4f .. %.4f' % (float(_x.min()), float(_x.max())))
    for _cls, _s in _stats.items():
        _arah = ('nilai tinggi -> mendorong ke %s' % _cls) if _s['pearson_r'] > 0.1 else \
                ('nilai tinggi -> menjauhkan dari %s' % _cls) if _s['pearson_r'] < -0.1 else \
                'hubungan tidak monoton / lemah'
        print('    %-8s r=%+.2f  %s' % (_cls, _s['pearson_r'], _arah))

print()
print('  Catatan: r adalah korelasi linear antara nilai fitur dan SHAP-nya. r kecil')
print('  bukan berarti fitur tidak penting — bisa berarti hubungannya tidak monoton,')
print('  dan justru itu yang terlihat pada garis tren merah.')
DEP_OK = True
print()
print('DEP_OK -> lanjut Cell 6')
''')

md(r'''## Cell 6 — Contoh Penjelasan Lokal

Untuk masing-masing kelas dipilih **satu sample test yang diprediksi benar dengan keyakinan
tertinggi**, lalu dijelaskan kontribusi fitur pada prediksi itu. Digambar `shap.plots.waterfall`
kalau versi shap mendukung; kalau tidak, cell jatuh ke bar horizontal kontribusi 12 fitur terbesar
yang isinya sama.

Setiap gambar dilengkapi nilai `base_value` (probabilitas dasar kelas itu) dan `f(x)` (probabilitas
akhir), jadi bisa diperiksa bahwa penjumlahan kontribusinya konsisten. Lokasi, waktu fitur, dan
waktu target sample dicetak supaya contohnya bisa dilacak kembali ke datanya.

Kalau suatu kelas tidak punya sample test yang diprediksi benar, cell mengatakannya dan melanjut —
itu informasi, bukan error.
''')

code(r'''# ==============================================================================
# CELL 6 — PENJELASAN LOKAL PER KELAS
# ==============================================================================
if not globals().get('DEP_OK'):
    raise RuntimeError('Jalankan Cell 5 dulu.')

TOP_LOCAL = 12

hdr('CELL 6 — CONTOH PENJELASAN LOKAL')
_proba_all = MODEL.predict_proba(X_test)
_pred_all = _proba_all.argmax(axis=1)
LOCAL_FILES = {}
LOCAL_INFO = {}

for _k, _cls in enumerate(LABEL_NAMES):
    _ok = np.flatnonzero((_pred_all == _k) & (y_test == _k))
    if _ok.size == 0:
        print()
        print('  kelas "%s": tidak ada sample test yang diprediksi benar — dilewati.' % _cls)
        continue
    _i = int(_ok[np.argmax(_proba_all[_ok, _k])])
    _conf = float(_proba_all[_i, _k])
    _sv = SHAP_PER_CLASS[_k][_i]
    _base = float(BASE_VALUES[_k])
    _row = META_TEST.iloc[_i] if len(META_TEST) > _i else None

    print()
    print('  KELAS "%s" — sample index %d, keyakinan %.4f' % (_cls, _i, _conf))
    if _row is not None:
        print('    lokasi %s | episode %s' % (_row['location'], _row['episode_id']))
        print('    waktu fitur %s -> target %s' % (_row['feature_time'], _row['target_time']))
    print('    base_value %.4f + sum(SHAP) %.4f = %.4f  (predict_proba %.4f)'
          % (_base, float(_sv.sum()), _base + float(_sv.sum()), _conf))

    _order = np.argsort(np.abs(_sv))[::-1][:TOP_LOCAL]
    print('    %d kontribusi terbesar:' % TOP_LOCAL)
    for _j in _order:
        print('      %-30s nilai %10.4f  SHAP %+.4f' % (FEATURE_COLS[_j], X_test[_i, _j], _sv[_j]))

    _path = os.path.join(OUT_DIR, 'shap_local_%s.png' % _cls)
    _drawn = False
    try:
        _exp = shap.Explanation(values=_sv, base_values=_base, data=X_test[_i],
                                feature_names=FEATURE_COLS)
        plt.figure(figsize=(9, 6))
        shap.plots.waterfall(_exp, max_display=TOP_LOCAL, show=False)
        plt.title('Penjelasan lokal — kelas "%s" (p=%.3f)' % (_cls, _conf))
        plt.tight_layout()
        plt.savefig(_path)
        plt.show()
        _drawn = True
    except Exception as _exc:
        plt.close('all')
        print('    shap.plots.waterfall gagal (%s) -> bar matplotlib.' % type(_exc).__name__)
    if not _drawn:
        _sel = _order[::-1]
        _names = ['%s = %.3g' % (FEATURE_COLS[_j], X_test[_i, _j]) for _j in _sel]
        _vals = [_sv[_j] for _j in _sel]
        plt.figure(figsize=(9, 0.42 * len(_sel) + 1.6))
        plt.barh(_names, _vals,
                 color=['#c0392b' if _v > 0 else '#2c6fbb' for _v in _vals])
        plt.axvline(0, color='0.4', lw=0.8)
        plt.xlabel('kontribusi SHAP terhadap p(%s)' % _cls)
        plt.title('Kelas "%s": base %.3f -> f(x) %.3f' % (_cls, _base, _conf))
        plt.tight_layout()
        plt.savefig(_path)
        plt.show()
    LOCAL_FILES[_cls] = _path
    LOCAL_INFO[_cls] = {
        'test_index': _i, 'confidence': _conf, 'base_value': _base,
        'sum_shap': float(_sv.sum()),
        'location': (str(_row['location']) if _row is not None else None),
        'target_time': (str(_row['target_time']) if _row is not None else None),
        'top_contributions': [
            {'feature': FEATURE_COLS[_j], 'value': float(X_test[_i, _j]),
             'shap': float(_sv[_j])} for _j in _order],
    }
    print('    Tersimpan: %s' % _path)

print()
print('  gambar lokal tersimpan: %d dari %d kelas' % (len(LOCAL_FILES), N_CLASSES))
LOCAL_OK = True
print()
print('LOCAL_OK -> lanjut Cell 7')
''')

md(r'''## Cell 7 — Ringkasan untuk Naskah

Mencetak ringkasan yang bisa langsung diadaptasi ke Bab 4 dan menyimpan seluruh angkanya ke
`phase7_shap_summary.json`:

- 10 fitur terpenting secara global dengan **arah**-nya per kelas (nilai tinggi mendorong ke
  kepadatan tinggi atau rendah), diturunkan dari korelasi nilai fitur terhadap SHAP-nya, bukan
  dari dugaan
- verdikt pembukuan vs sinyal lalu lintas beserta kedua angka pembanding
- perbedaan mencolok antar kelas: fitur yang masuk 10 teratas hanya pada satu kelas
- daftar berkas gambar yang dihasilkan

Kalimat yang dicetak sudah dijaga agar tidak melampaui data: arah dilaporkan sebagai teramati pada
test set model ini, bukan sebagai hukum lalu lintas umum.
''')

code(r'''# ==============================================================================
# CELL 7 — RINGKASAN UNTUK NASKAH
# ==============================================================================
if not globals().get('LOCAL_OK'):
    raise RuntimeError('Jalankan Cell 6 dulu.')

TOP_SUMMARY = 10

hdr('CELL 7 — RINGKASAN SHAP UNTUK BAB 4')

_top_feats = list(IMP.head(TOP_SUMMARY).index)
_dir_rows = []
for _f in _top_feats:
    _j = FEATURE_COLS.index(_f)
    _x = X_test[:, _j]
    _entry = {'feature': _f, 'mean_abs_shap': float(IMP[_f]),
              'share_pct': round(100.0 * float(IMP[_f]) / float(MEAN_ABS_OVERALL.sum()), 2),
              'group': 'bookkeeping' if _f in BOOK_PRESENT else 'traffic_signal',
              'per_class': {}}
    for _k, _cls in enumerate(LABEL_NAMES):
        _yv = SHAP_PER_CLASS[_k][:, _j]
        _r = float(np.corrcoef(_x, _yv)[0, 1]) if np.std(_x) > 0 and np.std(_yv) > 0 else float('nan')
        _entry['per_class'][_cls] = {
            'mean_abs_shap': float(MEAN_ABS_PER_CLASS[_k][_j]),
            'mean_signed_shap': float(MEAN_SIGNED_PER_CLASS[_k][_j]),
            'pearson_r_value_vs_shap': _r,
        }
    _dir_rows.append(_entry)

print('  %d FITUR PALING BERPENGARUH (mean |SHAP|, rata-rata 3 kelas)' % TOP_SUMMARY)
print('  %-30s %9s %8s %-14s %s'
      % ('fitur', 'pangsa', 'kelompok', 'arah ke "high"', 'arah ke "low"'))
for _e in _dir_rows:
    _rh = _e['per_class']['high']['pearson_r_value_vs_shap']
    _rl = _e['per_class']['low']['pearson_r_value_vs_shap']


    def _arrow(_r):
        if not np.isfinite(_r):
            return 'tidak jelas'
        if _r > 0.1:
            return 'nilai naik -> naik'
        if _r < -0.1:
            return 'nilai naik -> turun'
        return 'tidak monoton'


    print('  %-30s %8.2f%% %8s %-14s %s'
          % (_e['feature'], _e['share_pct'],
             'buku' if _e['group'] == 'bookkeeping' else 'sinyal',
             _arrow(_rh), _arrow(_rl)))

# perbedaan antar kelas: fitur yang hanya masuk top-10 di satu kelas
_sets = {_cls: set(_d['feature'] for _d in PER_CLASS_TOP[_cls]) for _cls in LABEL_NAMES}
_unique_per_class = {}
for _cls in LABEL_NAMES:
    _others = set().union(*[_sets[_c] for _c in LABEL_NAMES if _c != _cls])
    _unique_per_class[_cls] = sorted(_sets[_cls] - _others)
print()
print('  PERBEDAAN ANTAR KELAS (fitur yang hanya masuk 10 teratas di satu kelas)')
for _cls in LABEL_NAMES:
    print('    %-8s %s' % (_cls, _unique_per_class[_cls] or '(tidak ada, ketiga kelas serupa)'))

_verdict = ('aman (<15%)' if BOOK_SHARE < 0.15 else
            'perlu dicatat (15-20%)' if BOOK_SHARE < 0.20 else 'mengkhawatirkan (>20%)')
print()
print('  PEMBUKUAN VS SINYAL LALU LINTAS')
print('    sinyal lalu lintas %.2f%% | pembukuan %.2f%% -> %s'
      % (100.0 * SIGNAL_SHARE, 100.0 * BOOK_SHARE, _verdict))
print('    pembanding impurity importance: %.2f%%' % (100.0 * RF_IMPORTANCE_BOOKKEEPING))

print()
print('  KALIMAT SIAP ADAPTASI UNTUK BAB 4')
print('  ' + '-' * 74)
print('  SHAP attribution over the %s test instances shows that %.1f%% of the total mean'
      % (format(X_test.shape[0], ','), 100.0 * SIGNAL_SHARE))
print('  absolute attribution comes from traffic-signal features, while the five')
print('  recording-bookkeeping columns account for %.1f%%. The most influential feature'
      % (100.0 * BOOK_SHARE))
print('  is %s (%.1f%% of total attribution), followed by %s and %s.'
      % (_dir_rows[0]['feature'], _dir_rows[0]['share_pct'],
         _dir_rows[1]['feature'] if len(_dir_rows) > 1 else '-',
         _dir_rows[2]['feature'] if len(_dir_rows) > 2 else '-'))
print('  Direction of effect is reported as observed on this test set, not as a general law.')
print('  ' + '-' * 74)
''' + r'''

SUMMARY = {
    'model': {
        'type': type(MODEL).__name__,
        'n_features': N_FEATURES,
        'classes': LABEL_NAMES,
        'seq_len': SEQ_LEN,
        'target_mode': TARGET_MODE,
        'reported_test_macro_f1': EXPECTED_MACRO_F1,
        'reconstructed_test_macro_f1': float(_macro),
        'reconstructed_test_accuracy': float(_acc),
        'seed': SEED,
    },
    'shap': {
        'explainer': 'TreeExplainer',
        'n_test_instances': int(X_test.shape[0]),
        'base_values': [float(_v) for _v in BASE_VALUES[:N_CLASSES]],
        'additivity_max_error': float(_err.max()),
    },
    'top_features': _dir_rows,
    'per_class_top': PER_CLASS_TOP,
    'class_unique_top_features': _unique_per_class,
    'group_shares': {
        'traffic_signal_pct': round(100.0 * SIGNAL_SHARE, 2),
        'bookkeeping_pct': round(100.0 * BOOK_SHARE, 2),
        'bookkeeping_columns': BOOK_PRESENT,
        'bookkeeping_pct_per_class': {_c: round(100.0 * _v, 2)
                                      for _c, _v in _book_share_class.items()},
        'rf_impurity_bookkeeping_pct': round(100.0 * RF_IMPORTANCE_BOOKKEEPING, 2),
        'verdict': _verdict,
    },
    'dependence': {
        'features': TOP_SIGNAL,
        'stats': DEPENDENCE_STATS,
        'files': {_k: os.path.basename(_v) for _k, _v in DEPENDENCE_FILES.items()},
    },
    'local_examples': LOCAL_INFO,
    'figures': {
        'global': os.path.basename(_path_global),
        'per_class': os.path.basename(_path_pc),
        'dependence': [os.path.basename(_v) for _v in DEPENDENCE_FILES.values()],
        'local': {_k: os.path.basename(_v) for _k, _v in LOCAL_FILES.items()},
    },
}

_out_json = os.path.join(OUT_DIR, 'phase7_shap_summary.json')
with open(_out_json, 'w', encoding='utf-8') as _fh:
    json.dump(SUMMARY, _fh, indent=2)
_out_txt = os.path.join(OUT_DIR, 'phase7_shap_summary.txt')
with open(_out_txt, 'w', encoding='utf-8') as _fh:
    _fh.write('SHAP summary — %s, %d test instances\n'
              % (type(MODEL).__name__, X_test.shape[0]))
    _fh.write('traffic-signal share %.2f%% | bookkeeping share %.2f%% -> %s\n\n'
              % (100.0 * SIGNAL_SHARE, 100.0 * BOOK_SHARE, _verdict))
    for _e in _dir_rows:
        _fh.write('%-30s %6.2f%%  %s\n' % (_e['feature'], _e['share_pct'], _e['group']))

print()
print('  Tersimpan: %s' % _out_json)
print('  Tersimpan: %s' % _out_txt)
print()
print('  Berkas gambar:')
for _f in [_path_global, _path_pc] + list(DEPENDENCE_FILES.values()) + list(LOCAL_FILES.values()):
    if os.path.exists(_f):
        print('    %-46s %8.1f KB' % (os.path.basename(_f), os.path.getsize(_f) / 1024.0))

hdr('CATATAN')
print('  1. Arah pengaruh dilaporkan sebagai teramati pada test set model ini. Jangan')
print('     menuliskannya sebagai hubungan sebab-akibat lalu lintas.')
print('  2. Pangsa SHAP dan impurity importance mengukur hal berbeda; laporkan keduanya')
print('     kalau angkanya berbeda jauh, jangan pilih yang lebih menguntungkan.')
print('  3. SHAP menjelaskan model, bukan kebenaran. Model ini macro-F1 %.4f, jadi'
      % float(_macro))
print('     penjelasan ini juga menjelaskan kesalahannya.')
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
    if n_code != 7 or n_md != 8:
        ok = False
        print('GAGAL: diharapkan 8 markdown (judul + 7) + 7 code cell.')
    print('HASIL  :', 'SEMUA CELL VALID' if ok else 'ADA MASALAH — jangan dipakai')
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
