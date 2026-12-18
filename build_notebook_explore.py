#!/usr/bin/env python3
"""Generator untuk AVDL_Notebook_0_Explore_Dataset.ipynb.

Notebook eksplorasi struktur dataset AVDL di Kaggle: pohon direktori, sensus
ekstensi, identifikasi lokasi kamera dari nama file, struktur folder Labels +
contoh isi label, hitung file per folder top-level, isi README/metadata, dan
ringkasan pasangan data-label.

Edit file INI, bukan .ipynb-nya, lalu:
    "C:/Users/ASUS/AppData/Local/Programs/Python/Python313/python.exe" build_notebook_explore.py
"""

import json
from pathlib import Path

OUT = Path(__file__).with_name('AVDL_Notebook_0_Explore_Dataset.ipynb')

CELLS = []

CELLS.append(('markdown', r'''# AVDL — Notebook 0: Eksplorasi Struktur Dataset

Satu cell mandiri untuk memetakan isi dataset AVDL di Kaggle sebelum Notebook A dijalankan.
Tidak mengubah apa pun, hanya membaca.

Yang dicetak, per bagian:

1. **Pohon direktori** sampai `MAX_DEPTH` level (default 3), maksimal `SHOW_FILES` contoh nama per folder
2. **Sensus ekstensi** seluruh pohon: jumlah file dan total MB per tipe
3. **Jumlah file per folder top-level** (rekursif)
4. **Lokasi kamera** — dataset AVDL datar, tidak ada subfolder per kamera, jadi lokasi diambil
   dari nama file (Format B) lalu token mentah seperti `Mapuche10`, `Roja - Autoosta_0`,
   `VK 31 #61_0` dinormalisasi ke nama lokasi; disertai 5 contoh nama file per lokasi
5. **Folder `Labels/`** — struktur terpisah + isi 3 file label contoh: shape, dtype, nilai unik,
   jumlah per kelas, dan 8 baris pertama. Label berbentuk array `(N_frames, 6)`, bukan file teks,
   jadi "baris" di sini berarti baris array. Kalau `Labels/` ternyata ada di dataset Kaggle
   terpisah, bagian ini melaporkannya dan tidak error
6. **README / metadata** — isi penuh file `.md/.txt/.json/.yaml/README/LICENSE/CITATION` kalau ada
7. **Ringkasan pasangan data↔label**, termasuk file yang hanya cocok setelah tanda `#` dibuang

Kalau `ROOT` salah, cell mencetak daftar kandidat folder di `/kaggle/input` lalu berhenti.
Ubah `ROOT` sesuai daftar itu dan jalankan ulang.
'''))

CODE = r'''# ==============================================================================
# EKSPLORASI STRUKTUR DATASET AVDL  (cell mandiri, tidak butuh cell lain)
# ==============================================================================
import os
import re
import glob
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT           = Path('/kaggle/input/datasets/muhyahyaalqadri/avdl-raw-dataset')
MAX_DEPTH      = 3        # kedalaman pohon direktori yang dicetak
SHOW_FILES     = 5        # contoh nama file per folder / per lokasi
SAMPLE_LABELS  = 3        # berapa file label dibuka isinya
MAX_TEXT_CHARS = 20000    # batas cetak isi README/metadata
CLASS_NAMES    = ['Vehicles', 'Trucks', 'Pedestrians', 'Bicycles', 'Motorcycles', 'Scooters']


def hdr(text):
    print()
    print('=' * 78)
    print(text)
    print('=' * 78)

# --------------------------------------------------------------- 0. path ------
if not ROOT.exists():
    hdr('PATH TIDAK DITEMUKAN: %s' % ROOT)
    print('Kandidat folder di /kaggle/input:')
    for _c in sorted(glob.glob('/kaggle/input/*') + glob.glob('/kaggle/input/*/*')):
        if os.path.isdir(_c):
            print('  ', _c)
    raise SystemExit('Set ROOT ke salah satu path di atas, jalankan ulang cell ini.')

# ------------------------------------------------------- 1. pohon direktori ---
hdr('1. STRUKTUR DIREKTORI (maks %d level)' % MAX_DEPTH)
for _dirpath, _dirnames, _filenames in os.walk(ROOT):
    _rel = Path(_dirpath).relative_to(ROOT)
    _depth = 0 if str(_rel) == '.' else len(_rel.parts)
    if _depth > MAX_DEPTH:
        _dirnames[:] = []
        continue
    _dirnames.sort()
    _pad = '  ' * _depth
    _name = ROOT.name if _depth == 0 else _rel.parts[-1]
    print('%s[%s]  %s file, %d subfolder'
          % (_pad, _name, format(len(_filenames), ','), len(_dirnames)))
    for _f in sorted(_filenames)[:SHOW_FILES]:
        print('%s   - %s' % (_pad, _f))
    if len(_filenames) > SHOW_FILES:
        print('%s   ... %s file lain' % (_pad, format(len(_filenames) - SHOW_FILES, ',')))

# ------------------------------------------------------------- 2. ekstensi ----
hdr('2. TIPE FILE / EKSTENSI (seluruh pohon)')
_ext_n, _ext_b, _total = Counter(), Counter(), 0
for _dirpath, _dirnames, _filenames in os.walk(ROOT):
    for _f in _filenames:
        _e = (Path(_f).suffix or '(tanpa ekstensi)').lower()
        _ext_n[_e] += 1
        try:
            _ext_b[_e] += (Path(_dirpath) / _f).stat().st_size
        except OSError:
            pass
        _total += 1
for _e, _n in _ext_n.most_common():
    print('  %-20s %9s file   %10.1f MB' % (_e, format(_n, ','), _ext_b[_e] / 1024 ** 2))
print('  %-20s %9s file   %10.1f MB' % ('TOTAL', format(_total, ','),
                                        sum(_ext_b.values()) / 1024 ** 2))

# ------------------------------------------------- 3. per folder top-level ----
hdr('3. JUMLAH FILE PER FOLDER TOP-LEVEL')
_root_files = len([f for f in os.listdir(ROOT) if (ROOT / f).is_file()])
print('  %-28s %9s file (langsung di root)' % ('.', format(_root_files, ',')))
for _entry in sorted(os.listdir(ROOT)):
    _p = ROOT / _entry
    if not _p.is_dir():
        continue
    _n = sum(len(fs) for _, _, fs in os.walk(_p))
    print('  %-28s %9s file (rekursif)' % (_entry + '/', format(_n, ',')))

# ---------------------------------------------------------- 4. lokasi kamera --
hdr('4. LOKASI KAMERA')
print('Dataset AVDL datar: tidak ada subfolder per kamera, identitas lokasi ada di')
print('NAMA FILE. Dua pola nama:')
print('  Format B : "YYYY-MM-DD HH-MM-SS <lokasi>_line_x<a>-<b>_y<c>-<d>.npy"  (ada timestamp)')
print('  Format A : "<seq>-<subseq>_line_x<a>-<b>_y<c>-<d>.npy"                (tanpa lokasi/waktu)')

FMT_B = re.compile(r'^(?P<date>\d{4}-\d{2}-\d{2}) (?P<time>\d{2}-\d{2}-\d{2}) '
                   r'(?P<loc>.+?)_line_(?P<line>x\d+-\d+_y\d+-\d+)\.npy$')
FMT_A = re.compile(r'^(?P<seq>\d+)-(?P<sub>\d+)_line_(?P<line>x\d+-\d+_y\d+-\d+)\.npy$')
SITE_RULES = [
    (re.compile(r'^Roja\s*-\s*Autoosta', re.I), 'Roja - Autoosta'),
    (re.compile(r'^Roja\s*-\s*Maxima',   re.I), 'Roja - Maxima'),
    (re.compile(r'^Mapuche',             re.I), 'Mapuche'),
    (re.compile(r'^Gaitenis',            re.I), 'Gaitenis'),
    (re.compile(r'^VK',                  re.I), 'VK'),
    (re.compile(r'^Preili',              re.I), 'Preili'),
]


def site_of(token):
    for _pat, _site in SITE_RULES:
        if _pat.match(token):
            return _site
    return '(tidak dikenali)'


_data_names = sorted(f for f in os.listdir(ROOT)
                     if f.endswith('.npy') and not f.endswith('_labels.npy'))
_tok_count, _site_count = Counter(), Counter()
_site_examples = defaultdict(list)
_n_fmt_a, _n_other = 0, 0
for _f in _data_names:
    _m = FMT_B.match(_f)
    if _m is None:
        if FMT_A.match(_f):
            _n_fmt_a += 1
        else:
            _n_other += 1
        continue
    _tok = re.sub(r'\s+', ' ', _m.group('loc').strip())
    _tok_count[_tok] += 1
    _site = site_of(_tok)
    _site_count[_site] += 1
    if len(_site_examples[_site]) < SHOW_FILES:
        _site_examples[_site].append(_f)

print()
print('  file .npy data di root      : %s' % format(len(_data_names), ','))
print('  Format B (lokasi + waktu)   : %s' % format(sum(_tok_count.values()), ','))
print('  Format A (seq-subseq)       : %s' % format(_n_fmt_a, ','))
print('  pola lain                   : %s' % format(_n_other, ','))
print('  token lokasi mentah unik    : %s (contoh: %s)'
      % (format(len(_tok_count), ','), [t for t, _ in _tok_count.most_common(4)]))
print()
print('  Token mentah membawa indeks kamera/garis, jadi dinormalisasi ke lokasi:')
print('  %-22s %9s %9s' % ('Lokasi', 'file', 'token'))
for _site, _n in _site_count.most_common():
    _ntok = sum(1 for t in _tok_count if site_of(t) == _site)
    print('  %-22s %9s %9s' % (_site, format(_n, ','), format(_ntok, ',')))
print('  Jumlah lokasi kamera        : %d'
      % len([s for s in _site_count if s != '(tidak dikenali)']))
print()
for _site in _site_count:
    print('  %s — contoh nama file:' % _site)
    for _f in _site_examples[_site]:
        print('     %s' % _f)

# ----------------------------------------------------------- 5. folder Labels -
hdr('5. FOLDER LABELS')
_label_dirs = [Path(d) for d, _, _ in os.walk(ROOT) if Path(d).name.lower() == 'labels']
_label_files = []
if not _label_dirs:
    print('Tidak ada subfolder bernama "Labels" di dalam %s' % ROOT)
    _loose = sorted(f for f in os.listdir(ROOT) if f.endswith('_labels.npy'))
    print('File *_labels.npy langsung di root: %s' % format(len(_loose), ','))
    print('Kalau 0, folder Labels ada di dataset Kaggle terpisah — cek daftar /kaggle/input.')
    _label_files = [ROOT / f for f in _loose]
else:
    for _ld in _label_dirs:
        _inside = sorted(p for p in _ld.rglob('*') if p.is_file())
        _label_files.extend(_inside)
        _ext = Counter((p.suffix or '(tanpa ekstensi)').lower() for p in _inside)
        print('%s' % _ld)
        print('  total file : %s' % format(len(_inside), ','))
        print('  ekstensi   : %s' % dict(_ext))
        print('  subfolder  : %s' % [p.name for p in _ld.iterdir() if p.is_dir()][:10])
        print('  contoh nama:')
        for _p in _inside[:SHOW_FILES]:
            print('     %s' % _p.name)

print()
print('CONTOH ISI FILE LABEL')
print('Urutan kelas menurut publikasi AVDL (Data, MDPI, DOI 10.3390/data7040040):')
print('  %s' % CLASS_NAMES)
for _p in _label_files[:SAMPLE_LABELS]:
    print()
    print('  FILE: %s' % _p.name)
    if _p.suffix.lower() == '.npy':
        _y = np.load(_p, allow_pickle=True)
        print('    shape=%s  dtype=%s  min=%s  max=%s  nilai unik=%s'
              % (_y.shape, _y.dtype, _y.min(), _y.max(), np.unique(_y)[:10]))
        if _y.ndim == 2 and _y.shape[1] == len(CLASS_NAMES):
            print('    jumlah per kelas (sum tiap kolom):')
            for _i, _c in enumerate(CLASS_NAMES):
                print('      %-12s %s' % (_c, format(int(_y[:, _i].sum()), ',')))
            print('    8 baris pertama (1 baris = 1 frame):')
            print('      idx  ' + '  '.join('%-11s' % _c[:11] for _c in CLASS_NAMES))
            for _r in range(min(8, _y.shape[0])):
                print('      %3d  ' % _r + '  '.join('%-11d' % _v for _v in _y[_r]))
            _nz = np.nonzero(_y.sum(axis=1))[0]
            print('    frame dengan minimal 1 objek: %s / %s (contoh idx: %s)'
                  % (format(len(_nz), ','), format(_y.shape[0], ','), _nz[:8]))
            if _y.max() > 1:
                print('    CATATAN: ada nilai > 1, jadi label adalah COUNT per frame,')
                print('    bukan flag biner murni.')
        else:
            print('    PERINGATAN: bentuk bukan (N_frames, 6) — cek ulang folder label.')
    else:
        try:
            _txt = _p.read_text(errors='replace').splitlines()
            print('    5 baris pertama:')
            for _l in _txt[:5]:
                print('      %s' % _l[:200])
        except Exception as _exc:
            print('    tidak bisa dibaca sebagai teks: %s' % _exc)

# ------------------------------------------------------ 6. metadata / README --
hdr('6. METADATA / README')
_META_EXT = {'.md', '.txt', '.json', '.yaml', '.yml', '.rst', '.cfg', '.ini'}
_meta = [Path(_d) / _f for _d, _, _fs in os.walk(ROOT) for _f in _fs
         if Path(_f).suffix.lower() in _META_EXT
         or _f.lower().startswith('readme')
         or _f.lower() in ('license', 'citation')]
if not _meta:
    print('Tidak ada file README/metadata di dalam dataset.')
else:
    print('Ditemukan %s file metadata/README.' % format(len(_meta), ','))
    for _p in sorted(_meta):
        print()
        print('-' * 78)
        print('FILE: %s   (%s byte)' % (_p, format(_p.stat().st_size, ',')))
        print('-' * 78)
        try:
            _content = _p.read_text(errors='replace')
        except Exception as _exc:
            print('  tidak bisa dibaca (%s): %s' % (type(_exc).__name__, _exc))
            continue
        print(_content[:MAX_TEXT_CHARS])
        if len(_content) > MAX_TEXT_CHARS:
            print('... [dipotong pada %s karakter, total %s karakter]'
                  % (format(MAX_TEXT_CHARS, ','), format(len(_content), ',')))

# --------------------------------------------- 7. cek pasangan data <-> label -
hdr('7. CEK PASANGAN DATA <-> LABEL')
# Konvensi nama: file data "<stem>.npy" berpasangan dengan "<stem>_labels.npy".
# 36 file yang namanya memuat '#' pernah di-rename di sisi label (tanda '#' dibuang),
# jadi kandidat kedua dicoba tanpa '#'.
_label_names = set(_p.name for _p in _label_files)
_direct = 0
_hashfix = 0
_missing = 0
_missing_examples = []
for _f in _data_names:
    _cand = _f[:-4] + '_labels.npy'
    if _cand in _label_names:
        _direct += 1
    elif _cand.replace('#', '') in _label_names:
        _hashfix += 1
    else:
        _missing += 1
        if len(_missing_examples) < SHOW_FILES:
            _missing_examples.append(_f)
print('  file data                     : %s' % format(len(_data_names), ','))
print('  file label                    : %s' % format(len(_label_names), ','))
print('  cocok langsung (_labels)      : %s' % format(_direct, ','))
print('  cocok setelah tanda # dibuang : %s' % format(_hashfix, ','))
print('  tanpa pasangan                : %s' % format(_missing, ','))
if _missing_examples:
    print('  contoh tanpa pasangan:')
    for _f in _missing_examples:
        print('     %s' % _f)
print()
print('SELESAI.')
'''

CELLS.append(('code', CODE))

CELLS.append(('markdown', r'''---

# Cell 2 — Eksplorasi Dataset LABEL (dataset Kaggle terpisah)

Folder label AVDL biasanya di-upload sebagai dataset Kaggle sendiri, bukan di dalam dataset raw.
Cell ini memeriksanya di `/kaggle/input/datasets/muhyahyaalqadri/avdl-labels-dataset/Labels` dan
**menentukan konvensi penamaan secara empiris**, bukan mengandaikannya.

1. Pohon direktori folder label sampai 3 level
2. Total file + sensus ekstensi
3. 10 contoh nama file
4. Uji beberapa aturan pemetaan nama data→label (`<stem>_labels.npy`, versi tanpa `#`, nama
   identik, `<stem>_label.npy`, `labels_<stem>.npy`, `<stem>-labels.npy`), cetak tingkat
   kecocokan tiap aturan, lalu pilih yang tertinggi. Ditampilkan juga 3 pasang nyata
   data↔label berdampingan
5. Buka 3 file label: shape, dtype, min/max, nilai unik, jumlah per kelas; menyesuaikan diri
   kalau bentuknya bukan `(N_frames, 6)`
6. Cek pasangan penuh untuk seluruh file data (target 17.470): berapa yang punya label, sampai
   10 contoh yang tidak punya, plus jumlah label yatim (tanpa file data)

Kalau salah satu path tidak ada, cell mencari otomatis di `/kaggle/input` dan melaporkan
kandidatnya.
'''))

CODE_LABELS = r'''# ==============================================================================
# EKSPLORASI DATASET LABEL AVDL  (cell mandiri, tidak butuh cell lain)
# ==============================================================================
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np

LABELS_ROOT         = Path('/kaggle/input/datasets/muhyahyaalqadri/avdl-labels-dataset/Labels')
RAW_ROOT            = Path('/kaggle/input/datasets/muhyahyaalqadri/avdl-raw-dataset')
MAX_DEPTH           = 3
SHOW                = 10
SAMPLE_N            = 3
EXPECTED_DATA_FILES = 17470
CLASS_NAMES         = ['Vehicles', 'Trucks', 'Pedestrians', 'Bicycles',
                       'Motorcycles', 'Scooters']


def hdr(text):
    print()
    print('=' * 78)
    print(text)
    print('=' * 78)


def npy_names(dirpath):
    try:
        return sorted(f for f in os.listdir(dirpath) if f.endswith('.npy'))
    except OSError:
        return []

# ------------------------------------------------- 0. resolusi path ----------
_census = {}
for _dp, _dn, _fs in os.walk('/kaggle/input'):
    _n_npy = sum(1 for f in _fs if f.endswith('.npy'))
    if _n_npy:
        _n_lab = sum(1 for f in _fs if f.endswith('_labels.npy'))
        _census[_dp] = (_n_npy, _n_lab)

if not LABELS_ROOT.exists() or not npy_names(LABELS_ROOT):
    _cand = sorted((d for d, (n, l) in _census.items() if l > 0),
                   key=lambda d: -_census[d][1])
    hdr('LABELS_ROOT TIDAK VALID: %s' % LABELS_ROOT)
    print('Folder yang memuat *_labels.npy di /kaggle/input:')
    for _d in _cand[:10]:
        print('  %9s label  %s' % (format(_census[_d][1], ','), _d))
    if _cand:
        LABELS_ROOT = Path(_cand[0])
        print('-> memakai %s' % LABELS_ROOT)
    else:
        raise SystemExit('Dataset label belum di-Add Input. Upload dulu, jalankan ulang.')

if not RAW_ROOT.exists() or not npy_names(RAW_ROOT):
    _cand = sorted((d for d, (n, l) in _census.items() if n - l > 0),
                   key=lambda d: -(_census[d][0] - _census[d][1]))
    hdr('RAW_ROOT TIDAK VALID: %s' % RAW_ROOT)
    print('Folder yang memuat .npy non-label:')
    for _d in _cand[:10]:
        print('  %9s file  %s' % (format(_census[_d][0] - _census[_d][1], ','), _d))
    if _cand:
        RAW_ROOT = Path(_cand[0])
        print('-> memakai %s' % RAW_ROOT)
    else:
        raise SystemExit('Dataset raw belum di-Add Input.')

print()
print('LABELS_ROOT = %s' % LABELS_ROOT)
print('RAW_ROOT    = %s' % RAW_ROOT)

# ------------------------------------------------- 1. pohon direktori --------
hdr('1. STRUKTUR FOLDER LABEL (maks %d level)' % MAX_DEPTH)
for _dirpath, _dirnames, _filenames in os.walk(LABELS_ROOT):
    _rel = Path(_dirpath).relative_to(LABELS_ROOT)
    _depth = 0 if str(_rel) == '.' else len(_rel.parts)
    if _depth > MAX_DEPTH:
        _dirnames[:] = []
        continue
    _dirnames.sort()
    _pad = '  ' * _depth
    _name = LABELS_ROOT.name if _depth == 0 else _rel.parts[-1]
    print('%s[%s]  %s file, %d subfolder'
          % (_pad, _name, format(len(_filenames), ','), len(_dirnames)))
    for _f in sorted(_filenames)[:5]:
        print('%s   - %s' % (_pad, _f))
    if len(_filenames) > 5:
        print('%s   ... %s file lain' % (_pad, format(len(_filenames) - 5, ',')))
if not any(True for _, _dn, _ in os.walk(LABELS_ROOT) if _dn):
    print()
    print('Tidak ada subfolder: seluruh file label berada datar di folder ini.')

# ------------------------------------------------- 2. jumlah & ekstensi ------
hdr('2. JUMLAH FILE & EKSTENSI (rekursif)')
_lab_all = []
_ext_n, _ext_b = Counter(), Counter()
for _dirpath, _dirnames, _filenames in os.walk(LABELS_ROOT):
    for _f in _filenames:
        _p = Path(_dirpath) / _f
        _lab_all.append(_p)
        _e = (_p.suffix or '(tanpa ekstensi)').lower()
        _ext_n[_e] += 1
        try:
            _ext_b[_e] += _p.stat().st_size
        except OSError:
            pass
print('  total file : %s' % format(len(_lab_all), ','))
for _e, _n in _ext_n.most_common():
    print('  %-20s %9s file   %10.1f MB' % (_e, format(_n, ','), _ext_b[_e] / 1024 ** 2))

# ------------------------------------------------- 3. contoh nama ------------
hdr('3. %d CONTOH NAMA FILE LABEL' % SHOW)
_lab_names = sorted(_p.name for _p in _lab_all if _p.suffix.lower() == '.npy')
for _f in _lab_names[:SHOW]:
    print('  %s' % _f)
print('  ... total %s file .npy' % format(len(_lab_names), ','))

# ------------------------------------------------- 4. konvensi penamaan ------
hdr('4. KONVENSI PENAMAAN DATA -> LABEL (diuji, bukan diasumsikan)')
_data_names = [f for f in npy_names(RAW_ROOT) if not f.endswith('_labels.npy')]
_label_set = set(_lab_names)
print('  file data (.npy non-label) : %s' % format(len(_data_names), ','))
print('  file label (.npy)          : %s' % format(len(_label_set), ','))

RULES = [
    ('<stem>_labels.npy',            lambda s: s + '_labels.npy'),
    ('<stem>_labels.npy tanpa "#"',  lambda s: (s + '_labels.npy').replace('#', '')),
    ('nama identik <stem>.npy',      lambda s: s + '.npy'),
    ('<stem>_label.npy',             lambda s: s + '_label.npy'),
    ('<stem>-labels.npy',            lambda s: s + '-labels.npy'),
    ('labels_<stem>.npy',            lambda s: 'labels_' + s + '.npy'),
]
_stems = [f[:-4] for f in _data_names]
_scores = []
for _desc, _fn in RULES:
    _hit = sum(1 for _s in _stems if _fn(_s) in _label_set)
    _scores.append((_hit, _desc, _fn))
    print('  %-30s %9s cocok  (%5.1f%%)'
          % (_desc, format(_hit, ','), 100.0 * _hit / max(1, len(_stems))))
_scores.sort(key=lambda t: -t[0])
_best_hit, _best_desc, _best_fn = _scores[0]
print()
print('  ATURAN TERPILIH : %s  (%s / %s cocok)'
      % (_best_desc, format(_best_hit, ','), format(len(_stems), ',')))

print()
print('  3 pasang nyata data <-> label:')
_shown = 0
for _s in _stems:
    _cand = _best_fn(_s)
    if _cand in _label_set:
        print('    data  : %s.npy' % _s)
        print('    label : %s' % _cand)
        _shown += 1
        if _shown >= 3:
            break
print()
print('  Arah balik (label -> data), 3 contoh:')
for _f in _lab_names[:3]:
    print('    label : %s' % _f)
    print('    data  : %s' % re.sub(r'_labels\.npy$', '.npy', _f))

# ------------------------------------------------- 5. isi file label ---------
hdr('5. ISI %d FILE LABEL CONTOH' % SAMPLE_N)
print('Kelas yang diharapkan: %s' % CLASS_NAMES)
_npy_paths = [_p for _p in _lab_all if _p.suffix.lower() == '.npy']
for _p in _npy_paths[:SAMPLE_N]:
    print()
    print('  FILE: %s' % _p.name)
    try:
        _y = np.load(_p, allow_pickle=True)
    except Exception as _exc:
        print('    gagal dimuat (%s): %s' % (type(_exc).__name__, _exc))
        continue
    print('    shape = %s' % (_y.shape,))
    print('    dtype = %s' % _y.dtype)
    if _y.size == 0:
        print('    array kosong')
        continue
    try:
        print('    min = %s   max = %s' % (_y.min(), _y.max()))
        _uniq = np.unique(_y)
        print('    nilai unik (maks 12) = %s%s'
              % (_uniq[:12], ' ...' if _uniq.size > 12 else ''))
    except TypeError:
        print('    tipe tidak numerik, ringkasan min/max dilewati')
        continue
    if _y.ndim == 2 and _y.shape[1] == len(CLASS_NAMES):
        print('    BENTUK SESUAI (N_frames, 6). Jumlah per kelas:')
        for _i, _c in enumerate(CLASS_NAMES):
            print('      %-12s %s' % (_c, format(int(_y[:, _i].sum()), ',')))
        _nz = int((_y.sum(axis=1) > 0).sum())
        print('    frame dengan minimal 1 objek : %s / %s'
              % (format(_nz, ','), format(_y.shape[0], ',')))
        if _y.max() > 1:
            print('    CATATAN: ada nilai > 1 -> label adalah COUNT per frame,')
            print('    bukan flag biner murni.')
    elif _y.ndim == 2:
        print('    BENTUK BERBEDA: %d kolom, bukan %d. Kolom mungkin bukan 6 kelas itu.'
              % (_y.shape[1], len(CLASS_NAMES)))
        print('    3 baris pertama: %s' % _y[:3].tolist())
    else:
        print('    BUKAN array 2D. 10 elemen pertama: %s' % _y.ravel()[:10].tolist())

# ------------------------------------------------- 6. cek pasangan penuh -----
hdr('6. CEK PASANGAN PENUH SEMUA FILE DATA')
_matched = 0
_matched_hashfix = 0
_unmatched = []
for _f in _data_names:
    _stem = _f[:-4]
    if _best_fn(_stem) in _label_set:
        _matched += 1
    elif _best_fn(_stem).replace('#', '') in _label_set:
        _matched_hashfix += 1
    else:
        _unmatched.append(_f)
_total_ok = _matched + _matched_hashfix
print('  aturan dipakai                 : %s' % _best_desc)
print('  file data diperiksa            : %s (target %s)'
      % (format(len(_data_names), ','), format(EXPECTED_DATA_FILES, ',')))
if len(_data_names) != EXPECTED_DATA_FILES:
    print('    CATATAN: jumlah file data tidak sama dengan %s — cek apakah dataset'
          % format(EXPECTED_DATA_FILES, ','))
    print('    yang di-Add Input sudah lengkap.')
print('  punya label (aturan langsung)  : %s' % format(_matched, ','))
print('  punya label setelah "#" dibuang: %s' % format(_matched_hashfix, ','))
print('  TOTAL punya label              : %s (%.2f%%)'
      % (format(_total_ok, ','), 100.0 * _total_ok / max(1, len(_data_names))))
print('  TANPA label                    : %s' % format(len(_unmatched), ','))
if _unmatched:
    print('  sampai %d contoh tanpa label:' % SHOW)
    for _f in _unmatched[:SHOW]:
        print('     %s' % _f)
else:
    print('  Semua file data punya pasangan label.')

_used = set()
for _f in _data_names:
    _stem = _f[:-4]
    _c1 = _best_fn(_stem)
    if _c1 in _label_set:
        _used.add(_c1)
    else:
        _c2 = _c1.replace('#', '')
        if _c2 in _label_set:
            _used.add(_c2)
_orphan = sorted(_label_set - _used)
print('  label yatim (tanpa file data)  : %s' % format(len(_orphan), ','))
for _f in _orphan[:5]:
    print('     %s' % _f)
print()
print('SELESAI.')
'''

CELLS.append(('code', CODE_LABELS))

CELLS.append(('markdown', r'''---

# Cell 3 — Investigasi 1.102 File Nama Tak Dikenali

Dari 17.470 file di dataset raw: **14.236 Format B** (ada timestamp + lokasi), **2.132 Format A**
(`seq-subseq`), sisanya **1.102 file tidak cocok keduanya**. Cell ini membedah 1.102 file itu.

1. Rescan seluruh root, buang yang cocok Format A/B, kumpulkan sisanya
2. Cetak totalnya untuk dibandingkan dengan angka 1.102
3. Cetak 50 nama pertama; daftar penuh disimpan ke `/kaggle/working/unmatched_filenames.txt`
4. Pengelompokan sub-pola dua lapis: (a) tanda tangan struktural otomatis — semua angka
   diganti `#` — dan (b) regex bernama per keluarga nama
5. 3–5 contoh nama per sub-pola
6. Cek pasangan label `<stem>_labels.npy` di dataset label: berapa punya label, berapa yatim
7. Percobaan pemetaan ke 6 lokasi kamera (Roja-Autoosta, Roja-Maxima, Mapuche, Gaitenis, VK,
   Preili), plus pencarian kata kunci lokasi di seluruh nama file. Kalau nol, file ditandai
   *unclassified* dan cell mencetak alasannya

Yang perlu diperhatikan saat membaca output: nama-nama ini membawa string perangkat/kamera
(`SK`, `camN`, `NK`, `Live_ Geovision GV-MFDC...`), bukan nama lokasi Latvia, dan **tidak punya
timestamp** — jadi tidak bisa dipakai untuk time-series apa pun tanpa sumber waktu eksternal.
'''))

CODE_UNMATCHED = r'''# ==============================================================================
# INVESTIGASI FILE DENGAN NAMA TAK DIKENALI  (cell mandiri)
# ==============================================================================
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

RAW_ROOT    = Path('/kaggle/input/datasets/muhyahyaalqadri/avdl-raw-dataset')
LABELS_ROOT = Path('/kaggle/input/datasets/muhyahyaalqadri/avdl-labels-dataset/Labels')
OUT_DIR     = '/kaggle/working'
EXPECTED_UNMATCHED = 1102
SHOW_NAMES  = 50
SHOW_EX     = 5

FMT_B = re.compile(r'^(?P<date>\d{4}-\d{2}-\d{2}) (?P<time>\d{2}-\d{2}-\d{2}) '
                   r'(?P<loc>.+?)_line_(?P<line>x\d+-\d+_y\d+-\d+)\.npy$')
FMT_A = re.compile(r'^(?P<seq>\d+)-(?P<sub>\d+)_line_(?P<line>x\d+-\d+_y\d+-\d+)\.npy$')


def hdr(text):
    print()
    print('=' * 78)
    print(text)
    print('=' * 78)

# ------------------------------------------------- 1 & 2. rescan + hitung ----
hdr('1-2. RESCAN & JUMLAH FILE TAK DIKENALI')
if not RAW_ROOT.exists():
    raise SystemExit('RAW_ROOT tidak ada: %s — perbaiki path lalu jalankan ulang.' % RAW_ROOT)

_all = sorted(f for f in os.listdir(RAW_ROOT) if f.endswith('.npy'))
_data = [f for f in _all if not f.endswith('_labels.npy')]
_n_b = sum(1 for f in _data if FMT_B.match(f))
_n_a = sum(1 for f in _data if FMT_A.match(f))
UNMATCHED = [f for f in _data if not FMT_B.match(f) and not FMT_A.match(f)]

print('  file .npy di root      : %s' % format(len(_all), ','))
print('  file data (non-label)  : %s' % format(len(_data), ','))
print('  cocok Format B         : %s' % format(_n_b, ','))
print('  cocok Format A         : %s' % format(_n_a, ','))
print('  TIDAK cocok keduanya   : %s  (ekspektasi %s)'
      % (format(len(UNMATCHED), ','), format(EXPECTED_UNMATCHED, ',')))
print('  %s' % ('SESUAI ekspektasi.' if len(UNMATCHED) == EXPECTED_UNMATCHED
                else 'BEDA dari ekspektasi — cek kelengkapan dataset yang di-Add Input.'))
print('  penjumlahan silang     : %s + %s + %s = %s'
      % (format(_n_b, ','), format(_n_a, ','), format(len(UNMATCHED), ','),
         format(_n_b + _n_a + len(UNMATCHED), ',')))

# ------------------------------------------------- 3. daftar nama ------------
hdr('3. %d NAMA PERTAMA (daftar penuh disimpan ke file)' % SHOW_NAMES)
for _f in UNMATCHED[:SHOW_NAMES]:
    print('  %s' % _f)
if len(UNMATCHED) > SHOW_NAMES:
    print('  ... %s nama lain' % format(len(UNMATCHED) - SHOW_NAMES, ','))
try:
    os.makedirs(OUT_DIR, exist_ok=True)
    _dump = os.path.join(OUT_DIR, 'unmatched_filenames.txt')
    with open(_dump, 'w', encoding='utf-8') as _fh:
        _fh.write('\n'.join(UNMATCHED) + '\n')
    print()
    print('  Daftar penuh: %s (%s baris)' % (_dump, format(len(UNMATCHED), ',')))
except Exception as _exc:
    print('  gagal menyimpan daftar (%s): %s' % (type(_exc).__name__, _exc))

# ------------------------------------------------- 4a. tanda tangan struktur -
hdr('4a. TANDA TANGAN STRUKTURAL (semua angka -> #)')


def signature(name):
    return re.sub(r'\d+', '#', name)


_sig = Counter(signature(f) for f in UNMATCHED)
print('  tanda tangan unik: %d' % len(_sig))
print()
print('  %8s  %s' % ('jumlah', 'pola'))
for _s, _n in _sig.most_common(25):
    print('  %8s  %s' % (format(_n, ','), _s))
if len(_sig) > 25:
    print('  ... %d tanda tangan lain' % (len(_sig) - 25))

# ------------------------------------------------- 4b & 5. sub-pola bernama --
hdr('4b-5. SUB-POLA BERNAMA + CONTOH')
_TAIL = r'_line_x\d+-\d+_y\d+-\d+\.npy$'
SUB_PATTERNS = [
    ('numerik tunggal   <n>',                 r'^\d+' + _TAIL),
    ('numerik ganda     <n>_<n>',             r'^\d+_\d+' + _TAIL),
    ('SK  <n>-<n>_<n>',                       r'^SK\d+-\d+_\d+' + _TAIL),
    ('SK  <n>-<n>',                           r'^SK\d+-\d+' + _TAIL),
    ('SK  <n>_<n>_<n>',                       r'^SK\d+_\d+_\d+' + _TAIL),
    ('SK  <n>_<n>',                           r'^SK\d+_\d+' + _TAIL),
    ('SK  <n>',                               r'^SK\d+' + _TAIL),
    ('NK  <n>',                               r'^NK\d+' + _TAIL),
    ('camN <n>_<n>_<n>',                      r'^camN\d+_\d+_\d+' + _TAIL),
    ('camN <n>_<n>',                          r'^camN\d+_\d+' + _TAIL),
    ('camN <n>',                              r'^camN\d+' + _TAIL),
    ('Geovision live + " (copy)"',
     r'^Live_ Geovision GV-MFDC\d+ Cloud Camera \(\d+\)\d* \(copy\)' + _TAIL),
    ('Geovision live + _<n>',
     r'^Live_ Geovision GV-MFDC\d+ Cloud Camera \(\d+\)_\d+' + _TAIL),
    ('Geovision live',
     r'^Live_ Geovision GV-MFDC\d+ Cloud Camera \(\d+\)\d*' + _TAIL),
    ('Geovision Sofia (nama kota eksplisit)',
     r'^Geovision Cloud Cam, Sofia, Rakovsky Str' + _TAIL),
]
_COMPILED = [(_d, re.compile(_p)) for _d, _p in SUB_PATTERNS]

_groups = defaultdict(list)
for _f in UNMATCHED:
    _hit = next((_d for _d, _rx in _COMPILED if _rx.match(_f)), '(tidak terkelompokkan)')
    _groups[_hit].append(_f)

_order = sorted(_groups.items(), key=lambda kv: -len(kv[1]))
print('  %8s  %s' % ('jumlah', 'sub-pola'))
for _d, _fs in _order:
    print('  %8s  %s' % (format(len(_fs), ','), _d))
print('  %8s  %s' % (format(sum(len(v) for v in _groups.values()), ','), 'TOTAL'))
print()
for _d, _fs in _order:
    print('  [%s]  %s file' % (_d, format(len(_fs), ',')))
    for _f in _fs[:SHOW_EX]:
        print('     %s' % _f)
    print()

_unclustered = _groups.get('(tidak terkelompokkan)', [])
if _unclustered:
    print('  %s file belum masuk sub-pola mana pun; tanda tangannya:'
          % format(len(_unclustered), ','))
    for _s, _n in Counter(signature(f) for f in _unclustered).most_common(10):
        print('     %6s  %s' % (format(_n, ','), _s))

# ------------------------------------------------- 6. cek label --------------
hdr('6. CEK PASANGAN LABEL <stem>_labels.npy')
if not LABELS_ROOT.exists():
    print('LABELS_ROOT tidak ada: %s' % LABELS_ROOT)
    print('Add Input dataset label dulu, lalu jalankan ulang cell ini.')
else:
    _label_set = set(f for f in os.listdir(LABELS_ROOT) if f.endswith('.npy'))
    print('  file label tersedia : %s' % format(len(_label_set), ','))
    _have = _have_hashfix = 0
    _orphan = []
    for _f in UNMATCHED:
        _cand = _f[:-4] + '_labels.npy'
        if _cand in _label_set:
            _have += 1
        elif _cand.replace('#', '') in _label_set:
            _have_hashfix += 1
        else:
            _orphan.append(_f)
    _ok = _have + _have_hashfix
    print('  punya label langsung          : %s' % format(_have, ','))
    print('  punya label setelah "#" dibuang: %s' % format(_have_hashfix, ','))
    print('  TOTAL punya label             : %s / %s (%.2f%%)'
          % (format(_ok, ','), format(len(UNMATCHED), ','),
             100.0 * _ok / max(1, len(UNMATCHED))))
    print('  yatim (tanpa label)           : %s' % format(len(_orphan), ','))
    for _f in _orphan[:10]:
        print('     %s' % _f)
    print()
    print('  Punya label bukan berarti bisa dipakai: pipeline time-series butuh timestamp,')
    print('  dan nama-nama ini tidak punya. Lihat bagian 7.')
    print('  Rincian per sub-pola:')
    print('  %-40s %8s %8s' % ('sub-pola', 'label', 'yatim'))
    for _d, _fs in _order:
        _o = sum(1 for _f in _fs
                 if (_f[:-4] + '_labels.npy') not in _label_set
                 and (_f[:-4] + '_labels.npy').replace('#', '') not in _label_set)
        print('  %-40s %8s %8s' % (_d[:40], format(len(_fs) - _o, ','), format(_o, ',')))

# ------------------------------------------------- 7. pemetaan ke 6 lokasi ---
hdr('7. BISA DIPETAKAN KE 6 LOKASI KAMERA?')
SITE_RULES = [
    (re.compile(r'Roja\s*-?\s*Autoosta', re.I), 'Roja - Autoosta'),
    (re.compile(r'Roja\s*-?\s*Maxima',   re.I), 'Roja - Maxima'),
    (re.compile(r'Mapuche',              re.I), 'Mapuche'),
    (re.compile(r'Gaitenis',             re.I), 'Gaitenis'),
    (re.compile(r'\bVK\b',               re.I), 'VK'),
    (re.compile(r'Preili',               re.I), 'Preili'),
]
_prefix_of = re.compile(r'^(?P<prefix>.*?)_line_x\d+-\d+_y\d+-\d+\.npy$')

_mapped = Counter()
_unclassified = []
_prefixes = Counter()
for _f in UNMATCHED:
    _m = _prefix_of.match(_f)
    _prefix = _m.group('prefix') if _m else _f
    _prefixes[re.sub(r'\d+', '#', _prefix)] += 1
    _site = next((_s for _rx, _s in SITE_RULES if _rx.search(_f)), None)
    if _site:
        _mapped[_site] += 1
    else:
        _unclassified.append(_f)

print('  Pencarian nama 6 lokasi di seluruh nama file (bukan hanya prefix):')
if _mapped:
    for _s, _n in _mapped.most_common():
        print('     %-18s %s file' % (_s, format(_n, ',')))
else:
    print('     nol kecocokan — tidak satu pun dari 1.102 nama memuat')
    print('     Roja-Autoosta / Roja-Maxima / Mapuche / Gaitenis / VK / Preili')
print('  tidak terklasifikasi : %s / %s'
      % (format(len(_unclassified), ','), format(len(UNMATCHED), ',')))

print()
print('  Prefiks unik (sebelum "_line_"), angka -> #:')
for _p, _n in _prefixes.most_common(15):
    print('     %6s  %r' % (format(_n, ','), _p))

print()
print('  KESIMPULAN & USULAN')
if not _mapped:
    print('  Prefiks yang ada adalah identitas PERANGKAT/kamera, bukan nama lokasi:')
    print('    SK<n>, NK<n>, camN<n>  -> penanda kamera, tanpa kota/jalan')
    print('    Live_ Geovision GV-MFDC<n> Cloud Camera (<n>)  -> judul stream perangkat')
    print('    Geovision Cloud Cam, Sofia, Rakovsky Str       -> Sofia, BULGARIA')
    print('  Satu nama menyebut Sofia (Rakovsky Str), di luar keenam lokasi Latvia, jadi')
    print('  file-file ini kemungkinan berasal dari kamera lain di rilis AVDL penuh.')
    print('  Tidak ada aturan regex yang bisa memetakannya ke 6 lokasi tanpa metadata')
    print('  tambahan: informasinya memang tidak ada di nama file.')
    print()
    print('  Yang lebih menentukan: semua nama ini TIDAK punya timestamp, sedangkan')
    print('  Phase 3 butuh urutan waktu untuk episode segmentation. Jadi status yang')
    print('  tepat adalah UNCLASSIFIED dan dikeluarkan dari pipeline time-series,')
    print('  sama seperti 2.132 file Format A. Notebook A memang sudah hanya memakai')
    print('  Format B, jadi tidak ada perubahan kode yang perlu — cukup dicatat sebagai')
    print('  keterbatasan data di naskah.')
    print()
    print('  Kalau suatu saat mau dipakai, satu-satunya jalan adalah tabel pemetaan')
    print('  manual prefiks -> lokasi, misalnya:')
    print('     PREFIX_TO_SITE = {"SK": "?", "NK": "?", "camN": "?"}   # butuh sumber luar')
    print('  dan waktu perekaman diambil dari mtime file atau metadata rilis asli, bukan nama.')
else:
    print('  Sebagian nama memuat nama lokasi. Aturan yang bisa dipakai:')
    print('     SITE_RULES di atas, dicocokkan dengan re.search() ke seluruh nama file.')
    print('  Sisanya tetap UNCLASSIFIED dan dikeluarkan dari pipeline time-series')
    print('  karena tidak punya timestamp.')

print()
print('SELESAI.')
'''

CELLS.append(('code', CODE_UNMATCHED))

CELLS.append(('markdown', r'''---

# Cell 4 — Phase 2: Frame-to-Interval Aggregation

Agregasi count per-frame dari 14.236 file Format B menjadi tabel interval per lokasi kamera.
Dijalankan setelah cell eksplorasi di atas.

**Dua parameter yang harus dikonfirmasi sebelum angka ini dipakai di naskah:**

| Parameter | Nilai di cell ini | Catatan |
|-----------|-------------------|---------|
| `FPS_ASSUMED` | `10` | **BELUM TERVERIFIKASI.** Frame rate asli rekaman VDL tidak tercantum di dataset. Nilai ini hanya menentukan sebaran frame dalam waktu. |
| `INTERVAL_MINUTES` | `5` | Bab 3 naskah memakai **15 menit** (konvensi settled). Ubah ke 15 kalau hasilnya untuk TABLE I. |

Soal `FPS_ASSUMED`: pada 10 fps, file 1.000 frame hanya membentang 100 detik, jadi hampir semua
frame jatuh di **satu** bin 5 menit dan nilai fps praktis tidak mengubah hasil. fps baru
berpengaruh kalau `N_frames / FPS > INTERVAL_MINUTES × 60` — cell ini menghitung rentang waktu
per file dan melaporkan berapa file yang benar-benar melintasi batas bin, sehingga sensitivitas
terhadap asumsi fps terukur, bukan ditebak.

Soal tabrakan bin (item 5): satu timestamp di AVDL sering punya **beberapa file = beberapa garis
VDL** pada scene yang sama. Semua kontribusi dijumlahkan sesuai permintaan, dan jumlah tabrakan
dilaporkan — dipisah antara tabrakan akibat garis VDL berbeda pada timestamp sama dan tabrakan
akibat timestamp berbeda yang masuk bin sama. Perlu diingat penjumlahan antar garis yang saling
tumpang tindih akan menghitung kendaraan yang sama lebih dari sekali.
'''))

CODE_PHASE2 = r'''# ==============================================================================
# PHASE 2 — FRAME-TO-INTERVAL AGGREGATION  (cell mandiri)
# ==============================================================================
import os
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------- PARAMETER --------------------------------------
# !!! FPS_ASSUMED BELUM TERVERIFIKASI !!!
# Frame rate asli rekaman VDL tidak tercantum di dataset AVDL. Nilai ini hanya
# menentukan penyebaran frame di dalam waktu; harus dikonfirmasi (publikasi
# Zenodo / kontak penulis dataset) sebelum angka apa pun masuk naskah.
FPS_ASSUMED      = 10        # TO BE CONFIRMED
INTERVAL_MINUTES = 5         # Bab 3 memakai 15 menit; 5 hanya untuk eksplorasi
# -----------------------------------------------------------------------------

RAW_ROOT    = Path('/kaggle/input/datasets/muhyahyaalqadri/avdl-raw-dataset')
LABELS_ROOT = Path('/kaggle/input/datasets/muhyahyaalqadri/avdl-labels-dataset/Labels')
OUT_CSV     = '/kaggle/working/phase2_intervals.csv'
PROGRESS_EVERY = 2000

CLASS_NAMES = ['Vehicles', 'Trucks', 'Pedestrians', 'Bicycles', 'Motorcycles', 'Scooters']
EPOCH       = datetime(2019, 1, 1)      # acuan bin, selaras dengan jam dinding

FMT_B = re.compile(r'^(?P<date>\d{4}-\d{2}-\d{2}) (?P<time>\d{2}-\d{2}-\d{2}) '
                   r'(?P<loc>.+?)_line_(?P<line>x\d+-\d+_y\d+-\d+)\.npy$')
SITE_RULES = [
    (re.compile(r'^Roja\s*-\s*Autoosta', re.I), 'Roja - Autoosta'),
    (re.compile(r'^Roja\s*-\s*Maxima',   re.I), 'Roja - Maxima'),
    (re.compile(r'^Mapuche',             re.I), 'Mapuche'),
    (re.compile(r'^Gaitenis',            re.I), 'Gaitenis'),
    (re.compile(r'^VK',                  re.I), 'VK'),
    (re.compile(r'^Preili',              re.I), 'Preili'),
]


def hdr(text):
    print()
    print('=' * 78)
    print(text)
    print('=' * 78)


def site_of(token):
    for _pat, _site in SITE_RULES:
        if _pat.match(token):
            return _site
    return None

# ---- Langkah 1: indeks file Format B + normalisasi lokasi --------------------
hdr('LANGKAH 1 — INDEKS FILE FORMAT B')
INTERVAL_SEC = INTERVAL_MINUTES * 60
print('  FPS_ASSUMED      = %s   (BELUM TERVERIFIKASI)' % FPS_ASSUMED)
print('  INTERVAL_MINUTES = %s   (%d detik per bin)' % (INTERVAL_MINUTES, INTERVAL_SEC))
if INTERVAL_MINUTES != 15:
    print('  CATATAN: Bab 3 naskah memakai bin 15 menit. Hasil cell ini tidak')
    print('  sebanding dengan TABLE I sampai INTERVAL_MINUTES diubah ke 15.')

_files = []
_n_skip_format = _n_skip_site = 0
for _name in sorted(os.listdir(RAW_ROOT)):
    if not _name.endswith('.npy') or _name.endswith('_labels.npy'):
        continue
    _m = FMT_B.match(_name)
    if _m is None:
        _n_skip_format += 1
        continue
    _site = site_of(re.sub(r'\s+', ' ', _m.group('loc').strip()))
    if _site is None:
        _n_skip_site += 1
        continue
    _files.append((_name, _site, _m.group('line'),
                   datetime.strptime(_m.group('date') + ' ' + _m.group('time'),
                                     '%Y-%m-%d %H-%M-%S')))
print('  file Format B dipakai   : %s' % format(len(_files), ','))
print('  bukan Format B (skip)   : %s' % format(_n_skip_format, ','))
print('  lokasi di luar 6 (skip) : %s' % format(_n_skip_site, ','))
if not _files:
    raise SystemExit('Tidak ada file Format B — cek RAW_ROOT.')

# ---- Langkah 2: agregasi per file ke bin absolut -----------------------------
hdr('LANGKAH 2 — AGREGASI FRAME -> BIN %d MENIT' % INTERVAL_MINUTES)
# Untuk tiap file: offset frame ke-i = i / FPS_ASSUMED detik dari timestamp awal.
# Bin absolut = floor((detik_sejak_EPOCH) / INTERVAL_SEC), jadi selaras jam dinding.
# Penjumlahan per bin memakai np.add.reduceat pada batas perubahan bin (frame
# sudah urut waktu), jadi tidak perlu membuat 14 juta baris per-frame.

_acc = {}                     # (site, bin_index) -> dict akumulator
_files_per_bin = defaultdict(list)
_stat = Counter()
_span_sec = []
_t0 = datetime.now()

for _i, (_name, _site, _line, _start) in enumerate(_files, 1):
    _lp = LABELS_ROOT / (_name[:-4] + '_labels.npy')
    if not _lp.exists():
        _alt = LABELS_ROOT / _lp.name.replace('#', '')
        if _alt.exists():
            _lp = _alt
            _stat['label_hashfix'] += 1
        else:
            _stat['label_missing'] += 1
            continue
    try:
        _y = np.load(_lp, allow_pickle=True)
    except Exception:
        _stat['label_unreadable'] += 1
        continue
    if _y.ndim != 2 or _y.shape[1] != len(CLASS_NAMES):
        _stat['label_badshape'] += 1
        continue
    _y = _y.astype(np.int64)
    _n = _y.shape[0]
    _stat['files_ok'] += 1
    _stat['frames'] += _n

    _start_sec = (_start - EPOCH).total_seconds()
    _span_sec.append(_n / float(FPS_ASSUMED))
    _abs_sec = _start_sec + np.arange(_n, dtype=np.float64) / float(FPS_ASSUMED)
    _bin_idx = np.floor_divide(_abs_sec.astype(np.int64), INTERVAL_SEC)

    _change = np.flatnonzero(np.diff(_bin_idx)) + 1
    _starts = np.concatenate(([0], _change))
    _sums = np.add.reduceat(_y, _starts, axis=0)
    _counts = np.diff(np.concatenate((_starts, [_n])))
    if len(_starts) > 1:
        _stat['files_straddling_bins'] += 1

    for _k, _b in enumerate(_bin_idx[_starts]):
        _key = (_site, int(_b))
        _slot = _acc.get(_key)
        if _slot is None:
            _slot = {'counts': np.zeros(len(CLASS_NAMES), dtype=np.int64),
                     'n_frames': 0, 'files': [], 'timestamps': set()}
            _acc[_key] = _slot
        _slot['counts'] += _sums[_k]
        _slot['n_frames'] += int(_counts[_k])
        _slot['files'].append(_name)
        _slot['timestamps'].add(_start)

    if _i % PROGRESS_EVERY == 0 or _i == len(_files):
        print('  %s/%s file (%.0f detik, %s bin terbentuk)'
              % (format(_i, ','), format(len(_files), ','),
                 (datetime.now() - _t0).total_seconds(), format(len(_acc), ',')))

# ---- Langkah 3: DataFrame interval + deteksi tabrakan ------------------------
hdr('LANGKAH 3 — DATAFRAME INTERVAL & TABRAKAN BIN')
_rows = []
_collision_same_ts = 0
_collision_diff_ts = 0
for (_site, _b), _slot in _acc.items():
    _n_files = len(_slot['files'])
    if _n_files > 1:
        if len(_slot['timestamps']) == 1:
            _collision_same_ts += 1
        else:
            _collision_diff_ts += 1
    _uniq_files = sorted(set(_slot['files']))
    _shown = '; '.join(_uniq_files[:3])
    if len(_uniq_files) > 3:
        _shown += ' ; ...+%d' % (len(_uniq_files) - 3)
    _row = {
        'location': _site,
        'interval_start': EPOCH + timedelta(seconds=int(_b) * INTERVAL_SEC),
        'n_source_files': len(_uniq_files),
        'n_sessions': len(_slot['timestamps']),
        'n_frames': _slot['n_frames'],
        'source_files': _shown,
    }
    for _ci, _cn in enumerate(CLASS_NAMES):
        _row[_cn] = int(_slot['counts'][_ci])
    _rows.append(_row)

df_intervals = (pd.DataFrame(_rows)
                .sort_values(['location', 'interval_start'])
                .reset_index(drop=True))
_collisions = _collision_same_ts + _collision_diff_ts

print('  baris interval terbentuk : %s' % format(len(df_intervals), ','))
print('  file label hilang        : %s' % format(_stat['label_missing'], ','))
print('  label lewat "#" dibuang  : %s' % format(_stat['label_hashfix'], ','))
print('  label tak terbaca / aneh : %s'
      % format(_stat['label_unreadable'] + _stat['label_badshape'], ','))
print()
if _collisions:
    print('  PERINGATAN — TABRAKAN BIN: %s bin menerima kontribusi dari >1 file.'
          % format(_collisions, ','))
    print('    %s bin  : file berbeda pada TIMESTAMP SAMA (beberapa garis VDL satu scene)'
          % format(_collision_same_ts, ','))
    print('    %s bin  : file dari timestamp berbeda yang jatuh di bin sama'
          % format(_collision_diff_ts, ','))
    print('    Semua kontribusi DIJUMLAHKAN sesuai spesifikasi. Ingat: menjumlahkan')
    print('    garis VDL yang saling tumpang tindih menghitung kendaraan yang sama')
    print('    lebih dari sekali. Kalau ini tidak diinginkan, rata-ratakan antar garis')
    print('    pada timestamp yang sama sebelum dimasukkan ke bin.')
    _top = df_intervals.nlargest(5, 'n_source_files')[
        ['location', 'interval_start', 'n_source_files', 'n_sessions', 'n_frames']]
    print()
    print('  5 bin dengan file terbanyak:')
    print(_top.to_string(index=False))
else:
    print('  Tidak ada tabrakan bin: setiap bin berasal dari satu file saja.')

# ---- Langkah 4: sensitivitas asumsi fps -------------------------------------
hdr('LANGKAH 4 — SENSITIVITAS TERHADAP FPS_ASSUMED')
_span = np.array(_span_sec) if _span_sec else np.array([0.0])
print('  rentang waktu per file pada %s fps (detik): min %.1f  median %.1f  maks %.1f'
      % (FPS_ASSUMED, _span.min(), float(np.median(_span)), _span.max()))
print('  file yang melintasi batas bin : %s / %s'
      % (format(_stat['files_straddling_bins'], ','), format(_stat['files_ok'], ',')))
_need_fps = _stat['frames'] / max(1, _stat['files_ok']) / INTERVAL_SEC
print('  rata-rata %s frame per file; supaya satu file membentang lebih dari satu bin,'
      % format(int(_stat['frames'] / max(1, _stat['files_ok'])), ','))
print('  fps harus di bawah %.2f. Selama fps sebenarnya di atas itu, penempatan bin' % _need_fps)
print('  tidak berubah dan hasil cell ini tahan terhadap kesalahan asumsi fps.')
print('  Yang TETAP terpengaruh fps: interpretasi durasi rekaman dan laju kejadian')
print('  per satuan waktu — jadi angka fps tetap wajib dikonfirmasi sebelum dipakai.')

# ---- Langkah 5: ringkasan + simpan ------------------------------------------
hdr('LANGKAH 5 — RINGKASAN PER LOKASI')
_summary = (df_intervals.groupby('location')
            .agg(intervals=('interval_start', 'size'),
                 first_interval=('interval_start', 'min'),
                 last_interval=('interval_start', 'max'),
                 frames=('n_frames', 'sum'),
                 source_files=('n_source_files', 'sum'))
            .reset_index())
_summary['span_days'] = ((_summary['last_interval'] - _summary['first_interval'])
                         .dt.total_seconds() / 86400.0).round(1)
print(_summary.to_string(index=False))
print()
print('  total interval        : %s' % format(len(df_intervals), ','))
print('  total frame teragregasi: %s' % format(int(df_intervals['n_frames'].sum()), ','))
print('  tabrakan bin           : %s' % format(_collisions, ','))
print()
print('  Total count per kelas:')
for _cn in CLASS_NAMES:
    print('    %-12s %12s' % (_cn, format(int(df_intervals[_cn].sum()), ',')))
print()
print('  Interval dengan seluruh kelas nol : %s / %s'
      % (format(int((df_intervals[CLASS_NAMES].sum(axis=1) == 0).sum()), ','),
         format(len(df_intervals), ',')))
print()
print('  8 baris pertama:')
print(df_intervals.head(8).to_string(index=False))

df_intervals.to_csv(OUT_CSV, index=False)
print()
print('  Tersimpan: %s  (%.1f KB, %s baris x %d kolom)'
      % (OUT_CSV, os.path.getsize(OUT_CSV) / 1024.0,
         format(len(df_intervals), ','), df_intervals.shape[1]))
print()
print('  Kolom: location, interval_start, n_source_files, n_sessions, n_frames,')
print('         source_files, ' + ', '.join(CLASS_NAMES))
print()
print('SELESAI. Sebelum angka ini dipakai di naskah: konfirmasi FPS_ASSUMED dan')
print('ubah INTERVAL_MINUTES ke 15 sesuai konvensi Bab 3.')
'''

CELLS.append(('code', CODE_PHASE2))

CELLS.append(('markdown', r'''---

# Cell 5 — Analisis Sebaran Jeda Waktu (dasar parameter Phase 3)

Membaca `/kaggle/working/phase2_intervals.csv` dari cell sebelumnya, lalu mengukur jeda antar
interval berurutan di dalam tiap lokasi. Tujuannya menurunkan `GAP_THRESHOLD` dari sebaran data,
bukan menyalin angka default.

1. Muat CSV, `interval_start` diparse sebagai datetime
2. Per lokasi: urutkan, hitung jeda ke interval berikutnya (menit)
3. Statistik jeda per lokasi: min, median, mean, maks, plus persentil 25/75/90/95/99
4. Histogram ember: ≤5, 5–30, 30–60, 60–120, 120–360, 360–1440, >1440 menit — total dan per lokasi
5. Usulan `GAP_THRESHOLD` dari **titik putus alami**: dicari lompatan rasio terbesar antar nilai
   jeda berurutan yang teramati, lalu dibulatkan ke nilai wajar. Ember dengan kepadatan terendah
   dicetak sebagai pemeriksaan silang
6. Untuk kandidat 30/60/120/360 menit: jumlah episode per lokasi, sebaran durasi episode
   (min/median/maks), berapa episode berisi satu interval saja, dan berapa yang lolos filter
   settled (durasi ≥ 60 menit **dan** ≥ 5 interval)

Catatan pembacaan: durasi episode dihitung `interval_terakhir − interval_pertama + satu lebar
interval`, supaya episode berisi satu interval tidak tercatat berdurasi 0. Lebar interval
disimpulkan dari data (jeda yang paling sering muncul), jadi tetap benar kalau
`INTERVAL_MINUTES` di cell Phase 2 diubah.
'''))

CODE_GAPS = r'''# ==============================================================================
# ANALISIS SEBARAN JEDA WAKTU -> PARAMETER PHASE 3  (cell mandiri)
# ==============================================================================
import os

import numpy as np
import pandas as pd

CSV_PATH   = '/kaggle/working/phase2_intervals.csv'
CANDIDATES = [30, 60, 120, 360]          # kandidat GAP_THRESHOLD (menit)
BUCKETS    = [0, 5, 30, 60, 120, 360, 1440, np.inf]
BUCKET_LBL = ['<=5m', '5-30m', '30-60m', '60-120m', '120-360m', '360m-1d', '>1d']
FILTER_MIN_DURATION = 60                 # filter settled Phase 3
FILTER_MIN_SESSIONS = 5                  # filter settled Phase 3


def hdr(text):
    print()
    print('=' * 78)
    print(text)
    print('=' * 78)


# ---- 1. muat CSV -------------------------------------------------------------
hdr('1. MUAT DATA INTERVAL')
if not os.path.exists(CSV_PATH):
    raise SystemExit('%s belum ada — jalankan cell Phase 2 dulu.' % CSV_PATH)
df = pd.read_csv(CSV_PATH, parse_dates=['interval_start'])
df = df.sort_values(['location', 'interval_start']).reset_index(drop=True)
print('  baris   : %s' % format(len(df), ','))
print('  lokasi  : %d -> %s' % (df['location'].nunique(), sorted(df['location'].unique())))
print('  rentang : %s .. %s' % (df['interval_start'].min(), df['interval_start'].max()))

# ---- 2. jeda antar interval dalam satu lokasi -------------------------------
hdr('2. JEDA ANTAR INTERVAL (per lokasi)')
df['gap_min'] = (df.groupby('location')['interval_start'].diff()
                 .dt.total_seconds() / 60.0)
_gaps = df['gap_min'].dropna()
print('  jeda terhitung : %s (baris pertama tiap lokasi tidak punya jeda)'
      % format(len(_gaps), ','))
if _gaps.empty:
    raise SystemExit('Tidak ada jeda untuk dianalisis.')

# lebar interval disimpulkan dari jeda yang paling sering muncul
INTERVAL_INFERRED = float(_gaps.mode().iloc[0])
print('  lebar interval tersimpulkan : %.0f menit (jeda paling sering muncul)'
      % INTERVAL_INFERRED)
print('  jeda == lebar interval      : %s (%.1f%%) -> perekaman bersambung'
      % (format(int((_gaps == INTERVAL_INFERRED).sum()), ','),
         100.0 * float((_gaps == INTERVAL_INFERRED).mean())))

# ---- 3. statistik jeda per lokasi -------------------------------------------
hdr('3. STATISTIK JEDA PER LOKASI (menit)')
_g = df.dropna(subset=['gap_min']).groupby('location')['gap_min']
_stats = pd.DataFrame({
    'n_gap': _g.size(),
    'min': _g.min().round(1),
    'p25': _g.quantile(0.25).round(1),
    'median': _g.median().round(1),
    'mean': _g.mean().round(1),
    'p75': _g.quantile(0.75).round(1),
    'p90': _g.quantile(0.90).round(1),
    'p95': _g.quantile(0.95).round(1),
    'p99': _g.quantile(0.99).round(1),
    'max': _g.max().round(1),
})
print(_stats.to_string())
print()
print('  GABUNGAN semua lokasi:')
print('    n=%s  min=%.1f  p25=%.1f  median=%.1f  mean=%.1f'
      % (format(len(_gaps), ','), _gaps.min(), _gaps.quantile(0.25),
         _gaps.median(), _gaps.mean()))
print('    p75=%.1f  p90=%.1f  p95=%.1f  p99=%.1f  max=%.1f'
      % (_gaps.quantile(0.75), _gaps.quantile(0.90), _gaps.quantile(0.95),
         _gaps.quantile(0.99), _gaps.max()))

# ---- 4. histogram ember ------------------------------------------------------
hdr('4. HISTOGRAM UKURAN JEDA')
df['bucket'] = pd.cut(df['gap_min'], bins=BUCKETS, labels=BUCKET_LBL,
                      right=True, include_lowest=True)
_overall = df['bucket'].value_counts().reindex(BUCKET_LBL).fillna(0).astype(int)
print('  TOTAL')
print('  %-10s %9s %8s  %s' % ('ember', 'jumlah', 'persen', 'bar'))
for _lbl in BUCKET_LBL:
    _n = int(_overall[_lbl])
    _pct = 100.0 * _n / max(1, len(_gaps))
    print('  %-10s %9s %7.2f%%  %s' % (_lbl, format(_n, ','), _pct, '#' * int(_pct / 2)))
print()
print('  PER LOKASI')
_ct = pd.crosstab(df['location'], df['bucket']).reindex(columns=BUCKET_LBL).fillna(0).astype(int)
print(_ct.to_string())

# ---- 5. usulan GAP_THRESHOLD dari titik putus alami --------------------------
hdr('5. USULAN GAP_THRESHOLD (dari titik putus, bukan default)')
_uniq = np.sort(_gaps.unique())
_lo, _hi = max(INTERVAL_INFERRED, 10.0), 2880.0     # cari di 10 menit .. 2 hari
_cand_pairs = [(_uniq[_i], _uniq[_i + 1]) for _i in range(len(_uniq) - 1)
               if _uniq[_i] >= _lo and _uniq[_i + 1] <= _hi]
_NICE = [15, 20, 30, 45, 60, 90, 120, 180, 240, 300, 360, 480, 720]
if _cand_pairs:
    _best = max(_cand_pairs, key=lambda ab: ab[1] / max(ab[0], 1e-9))
    _a, _b = _best
    _geo = float(np.sqrt(_a * _b))
    _suggest = min(_NICE, key=lambda v: abs(v - _geo))
    print('  Lompatan rasio terbesar antar nilai jeda teramati:')
    print('    %.0f menit -> %.0f menit   (rasio %.2fx, tidak ada jeda teramati di antaranya)'
          % (_a, _b, _b / max(_a, 1e-9)))
    print('    rata-rata geometrik %.1f menit -> dibulatkan ke %d menit' % (_geo, _suggest))
else:
    _suggest = 120
    print('  Tidak ada celah yang jelas di rentang pencarian; jatuh ke 120 menit.')

_dens = []
for _i, _lbl in enumerate(BUCKET_LBL):
    _width = (BUCKETS[_i + 1] - BUCKETS[_i]) if np.isfinite(BUCKETS[_i + 1]) else np.inf
    if np.isfinite(_width) and _width > 0:
        _dens.append((int(_overall[_lbl]) / _width, _lbl, int(_overall[_lbl]), _width))
if _dens:
    _dens.sort()
    print()
    print('  Kepadatan per ember (jumlah / menit lebar ember), terendah = lembah:')
    for _d, _lbl, _n, _w in _dens[:3]:
        print('    %-10s %8s jeda / %5.0f menit = %.3f per menit' % (_lbl, format(_n, ','), _w, _d))

print()
print('  USULAN GAP_THRESHOLD = %d menit' % _suggest)
print('    jeda di bawah ambang ini : %s (%.2f%%) -> dianggap masih satu sesi'
      % (format(int((_gaps <= _suggest).sum()), ','),
         100.0 * float((_gaps <= _suggest).mean())))
print('    jeda di atas ambang ini  : %s (%.2f%%) -> dianggap putus rekaman'
      % (format(int((_gaps > _suggest).sum()), ','),
         100.0 * float((_gaps > _suggest).mean())))
print('    (Bab 3 memakai 120 menit. Kalau usulan di atas jauh berbeda, jangan langsung')
print('     ganti konvensi — laporkan dulu, karena TABLE I dan split ikut berubah.)')

# ---- 6. simulasi episode untuk beberapa kandidat -----------------------------
hdr('6. SIMULASI EPISODE UNTUK KANDIDAT GAP_THRESHOLD')
_cands = sorted(set(CANDIDATES + [_suggest]))
_rows_all = []
for _T in _cands:
    _new_ep = df['gap_min'].isna() | (df['gap_min'] > _T)
    _ep_id = _new_ep.cumsum()
    _grp = df.groupby([df['location'], _ep_id])['interval_start']
    _ep = pd.DataFrame({'first': _grp.min(), 'last': _grp.max(), 'n_intervals': _grp.size()})
    _ep.index.names = ['location', 'ep']
    _ep = _ep.reset_index()
    _ep['duration_min'] = ((_ep['last'] - _ep['first']).dt.total_seconds() / 60.0
                           + INTERVAL_INFERRED)
    _ep['passes'] = ((_ep['duration_min'] >= FILTER_MIN_DURATION)
                     & (_ep['n_intervals'] >= FILTER_MIN_SESSIONS))
    _per_loc = (_ep.groupby('location')
                .agg(episodes=('ep', 'size'),
                     single_interval=('n_intervals', lambda s: int((s == 1).sum())),
                     dur_min=('duration_min', 'min'),
                     dur_median=('duration_min', 'median'),
                     dur_max=('duration_min', 'max'),
                     passes=('passes', 'sum'))
                .round(1))
    print()
    print('  GAP_THRESHOLD = %d menit%s' % (_T, '   <- usulan cell ini' if _T == _suggest else ''))
    print(_per_loc.to_string())
    print('    TOTAL episode %s | berisi 1 interval %s | lolos filter (>=%d mnt & >=%d interval) %s'
          % (format(int(_per_loc['episodes'].sum()), ','),
             format(int(_per_loc['single_interval'].sum()), ','),
             FILTER_MIN_DURATION, FILTER_MIN_SESSIONS,
             format(int(_per_loc['passes'].sum()), ',')))
    _rows_all.append({
        'gap_threshold_min': _T,
        'episodes': int(_per_loc['episodes'].sum()),
        'single_interval': int(_per_loc['single_interval'].sum()),
        'passes_filter': int(_per_loc['passes'].sum()),
        'dur_median_min': float(_ep['duration_min'].median()),
        'dur_max_min': float(_ep['duration_min'].max()),
        'intervals_in_passing': int(_ep.loc[_ep['passes'], 'n_intervals'].sum()),
    })

hdr('RINGKASAN PERBANDINGAN KANDIDAT')
_cmp = pd.DataFrame(_rows_all).set_index('gap_threshold_min').round(1)
print(_cmp.to_string())
print()
print('Cara membaca: ambang lebih besar -> episode lebih sedikit tapi lebih panjang,')
print('jadi lebih banyak yang lolos filter durasi, sekaligus lebih besar risiko satu')
print('episode menyambung dua sesi rekaman yang sebenarnya terpisah. Kolom')
print('intervals_in_passing menunjukkan berapa banyak data yang benar-benar terpakai.')
print()
print('Angka yang menentukan keputusan: kolom passes_filter dan intervals_in_passing,')
print('bukan jumlah episode mentah.')
print()
print('SELESAI.')
'''

CELLS.append(('code', CODE_GAPS))

CELLS.append(('markdown', r'''---

# Cell 6 — Phase 3: Episode-Based Segmentation + Split per Lokasi

Masukan `/kaggle/working/phase2_intervals.csv`. Parameter yang dipakai di cell ini:
`GAP_THRESHOLD = 60` menit, filter episode = durasi ≥ 60 menit **dan** ≥ 5 interval.

**Dua hal yang berbeda dari Bab 3 naskah — sengaja, ikut permintaan, tapi jangan lupa:**

| Hal | Cell ini | Bab 3 / TABLE I |
|-----|----------|-----------------|
| `GAP_THRESHOLD` | 60 menit | 120 menit |
| Batas split | **antar episode** (satu episode utuh masuk satu split) | kronologis **di dalam** tiap episode |

Split antar episode sebenarnya uji generalisasi yang lebih ketat: tidak ada satu pun window
train yang bertetangga langsung dengan window test. Konsekuensinya jumlah sample per split
ditentukan oleh jumlah episode, jadi lokasi dengan sedikit episode bisa kehabisan data di val
atau test — itulah yang diperiksa item 9. Kalau angka dari cell ini mau dipakai di naskah,
konvensi #5 dan #6 di blueprint harus diperbarui dulu, bukan sebaliknya.

Yang dihasilkan:

- `phase3_train.csv`, `phase3_val.csv`, `phase3_test.csv` — tingkat interval, sudah membawa
  `episode_id` dan `split`
- `phase3_episode_summary.csv` — seluruh episode (lolos maupun gagal) dengan statistik dan flag
'''))

CODE_PHASE3 = r'''# ==============================================================================
# PHASE 3 — EPISODE-BASED SEGMENTATION + SPLIT KRONOLOGIS PER LOKASI
# ==============================================================================
import os

import numpy as np
import pandas as pd

# ---------------------------- PARAMETER --------------------------------------
GAP_THRESHOLD_MIN   = 60      # jeda > nilai ini memulai episode baru
MIN_DURATION_MIN    = 60      # filter episode layak
MIN_INTERVALS       = 5       # filter episode layak
TRAIN_FRAC, VAL_FRAC = 0.70, 0.15    # sisanya test; dipotong di BATAS EPISODE
# Durasi episode dihitung sebagai (interval terakhir - interval pertama).
# Setel True kalau ingin ditambah satu lebar interval (cakupan waktu, bukan rentang).
DURATION_INCLUDES_LAST_INTERVAL = False
# -----------------------------------------------------------------------------

CSV_IN   = '/kaggle/working/phase2_intervals.csv'
OUT_DIR  = '/kaggle/working'
CLASS_NAMES = ['Vehicles', 'Trucks', 'Pedestrians', 'Bicycles', 'Motorcycles', 'Scooters']


def hdr(text):
    print()
    print('=' * 78)
    print(text)
    print('=' * 78)


# ---- 1. muat & urutkan -------------------------------------------------------
hdr('1. MUAT phase2_intervals.csv')
if not os.path.exists(CSV_IN):
    raise SystemExit('%s belum ada — jalankan cell Phase 2 dulu.' % CSV_IN)
df = pd.read_csv(CSV_IN, parse_dates=['interval_start'])
df = df.sort_values(['location', 'interval_start']).reset_index(drop=True)
print('  baris interval : %s' % format(len(df), ','))
print('  lokasi         : %d -> %s' % (df['location'].nunique(),
                                       sorted(df['location'].unique())))
print('  rentang waktu  : %s .. %s' % (df['interval_start'].min(), df['interval_start'].max()))
print('  parameter      : GAP=%d mnt, filter durasi>=%d mnt & interval>=%d'
      % (GAP_THRESHOLD_MIN, MIN_DURATION_MIN, MIN_INTERVALS))

# ---- 2. jeda -> batas episode ------------------------------------------------
hdr('2. PENANDAAN EPISODE (gap > %d menit = episode baru)' % GAP_THRESHOLD_MIN)
df['gap_min'] = (df.groupby('location')['interval_start'].diff()
                 .dt.total_seconds() / 60.0)
_pos = df['gap_min'].dropna()
INTERVAL_INFERRED = float(_pos.mode().iloc[0]) if len(_pos) else 5.0
print('  lebar interval tersimpulkan : %.0f menit' % INTERVAL_INFERRED)

df['is_new_episode'] = df['gap_min'].isna() | (df['gap_min'] > GAP_THRESHOLD_MIN)
print('  interval pembuka episode    : %s' % format(int(df['is_new_episode'].sum()), ','))
print('  jeda > ambang               : %s'
      % format(int((df['gap_min'] > GAP_THRESHOLD_MIN).sum()), ','))

# ---- 3. episode_id -----------------------------------------------------------
hdr('3. PEMBERIAN episode_id')
df['ep_num'] = df.groupby('location')['is_new_episode'].cumsum().astype(int)
df['episode_id'] = df['location'] + '_ep' + df['ep_num'].astype(str)
print('  episode terbentuk : %s' % format(df['episode_id'].nunique(), ','))
print('  per lokasi:')
print(df.groupby('location')['episode_id'].nunique().to_string())
print()
print('  contoh 5 baris:')
print(df[['location', 'interval_start', 'gap_min', 'episode_id']].head(5).to_string(index=False))

# ---- 4. statistik per episode ------------------------------------------------
hdr('4. STATISTIK PER EPISODE')
_agg = {'interval_start': ['min', 'max', 'size']}
_extra = {c: 'sum' for c in ['n_source_files', 'n_sessions', 'n_frames'] if c in df.columns}
_ep = df.groupby(['location', 'episode_id']).agg(
    start_time=('interval_start', 'min'),
    end_time=('interval_start', 'max'),
    n_intervals=('interval_start', 'size'),
).reset_index()
for _c, _how in _extra.items():
    _ep = _ep.merge(df.groupby('episode_id')[_c].agg(_how).rename('total_' + _c),
                    left_on='episode_id', right_index=True, how='left')
for _c in CLASS_NAMES:
    if _c in df.columns:
        _ep = _ep.merge(df.groupby('episode_id')[_c].sum().rename('sum_' + _c),
                        left_on='episode_id', right_index=True, how='left')

_ep['span_min'] = (_ep['end_time'] - _ep['start_time']).dt.total_seconds() / 60.0
_ep['coverage_min'] = _ep['span_min'] + INTERVAL_INFERRED
_ep['duration_min'] = _ep['coverage_min'] if DURATION_INCLUDES_LAST_INTERVAL else _ep['span_min']
_ep = _ep.sort_values(['location', 'start_time']).reset_index(drop=True)

print('  total episode : %s' % format(len(_ep), ','))
print('  durasi (menit, definisi %s):'
      % ('coverage = span + 1 interval' if DURATION_INCLUDES_LAST_INTERVAL else 'span = akhir - awal'))
print('    min %.0f | median %.0f | mean %.0f | max %.0f'
      % (_ep['duration_min'].min(), _ep['duration_min'].median(),
         _ep['duration_min'].mean(), _ep['duration_min'].max()))
print('  interval per episode: min %d | median %.0f | max %d'
      % (_ep['n_intervals'].min(), _ep['n_intervals'].median(), _ep['n_intervals'].max()))

# ---- 5. filter episode layak -------------------------------------------------
hdr('5. FILTER EPISODE LAYAK')
_ep['passes_filter'] = ((_ep['duration_min'] >= MIN_DURATION_MIN)
                        & (_ep['n_intervals'] >= MIN_INTERVALS))
_ep['fail_reason'] = np.where(
    _ep['passes_filter'], '',
    np.where((_ep['duration_min'] < MIN_DURATION_MIN) & (_ep['n_intervals'] < MIN_INTERVALS),
             'durasi & interval kurang',
             np.where(_ep['duration_min'] < MIN_DURATION_MIN, 'durasi kurang', 'interval kurang')))

_n_pass = int(_ep['passes_filter'].sum())
_n_fail = len(_ep) - _n_pass
_pass_ids = set(_ep.loc[_ep['passes_filter'], 'episode_id'])
df['passes_filter'] = df['episode_id'].isin(_pass_ids)
_iv_keep = int(df['passes_filter'].sum())
_iv_drop = len(df) - _iv_keep

print('  episode lolos  : %s' % format(_n_pass, ','))
print('  episode gagal  : %s' % format(_n_fail, ','))
print('  alasan gagal:')
for _r, _n in _ep.loc[~_ep['passes_filter'], 'fail_reason'].value_counts().items():
    print('    %-28s %s' % (_r, format(int(_n), ',')))
print('  interval dipertahankan : %s (%.1f%%)'
      % (format(_iv_keep, ','), 100.0 * _iv_keep / max(1, len(df))))
print('  interval dibuang       : %s (%.1f%%)'
      % (format(_iv_drop, ','), 100.0 * _iv_drop / max(1, len(df))))
print()
print('  per lokasi (episode lolos / total episode, interval dipertahankan / total):')
_by_loc = _ep.groupby('location').agg(ep_total=('episode_id', 'size'),
                                     ep_pass=('passes_filter', 'sum'))
_by_loc['iv_total'] = df.groupby('location').size()
_by_loc['iv_keep'] = df[df['passes_filter']].groupby('location').size().reindex(
    _by_loc.index).fillna(0).astype(int)
print(_by_loc.to_string())
if _n_pass == 0:
    raise SystemExit('Tidak ada episode yang lolos filter — longgarkan parameter.')

# ---- 6. split kronologis per lokasi, dipotong di batas episode ---------------
hdr('6. SPLIT KRONOLOGIS PER LOKASI (potong di batas episode)')
_pass_ep = _ep[_ep['passes_filter']].sort_values(['location', 'start_time']).copy()
_split_of = {}
print('  %-18s %7s %7s %7s %7s   %s'
      % ('lokasi', 'eps', 'train', 'val', 'test', 'catatan'))
for _loc, _grp in _pass_ep.groupby('location'):
    _ids = _grp['episode_id'].tolist()          # sudah urut waktu
    _n = len(_ids)
    _c1 = int(np.floor(_n * TRAIN_FRAC))
    _c2 = int(np.floor(_n * (TRAIN_FRAC + VAL_FRAC)))
    for _i, _eid in enumerate(_ids):
        _split_of[_eid] = 'train' if _i < _c1 else ('val' if _i < _c2 else 'test')
    _note = ''
    if _n < 3:
        _note = 'episode < 3, split tidak bisa lengkap'
    elif _c1 == 0 or _c2 == _c1 or _c2 == _n:
        _note = 'ada split kosong akibat pembulatan'
    print('  %-18s %7d %7d %7d %7d   %s'
          % (_loc, _n, _c1, _c2 - _c1, _n - _c2, _note))

_pass_ep['split'] = _pass_ep['episode_id'].map(_split_of)
_ep['split'] = _ep['episode_id'].map(_split_of).fillna('(gagal filter)')
df['split'] = df['episode_id'].map(_split_of)
_kept = df[df['passes_filter']].copy()

# ---- 7. ringkasan split ------------------------------------------------------
hdr('7. RINGKASAN SPLIT')
print('  %-7s %9s %10s %9s   %s' % ('split', 'episode', 'interval', 'lokasi', 'rentang tanggal'))
for _sp in ('train', 'val', 'test'):
    _d = _kept[_kept['split'] == _sp]
    _neps = _d['episode_id'].nunique()
    if len(_d):
        _rng = '%s .. %s' % (_d['interval_start'].min().date(), _d['interval_start'].max().date())
    else:
        _rng = '(kosong)'
    print('  %-7s %9s %10s %9d   %s'
          % (_sp, format(_neps, ','), format(len(_d), ','), _d['location'].nunique(), _rng))
print('  %-7s %9s %10s %9d'
      % ('TOTAL', format(_kept['episode_id'].nunique(), ','), format(len(_kept), ','),
         _kept['location'].nunique()))
print()
print('  Episode per lokasi x split:')
_ct_ep = (_pass_ep.groupby(['location', 'split'])['episode_id'].nunique()
          .unstack(fill_value=0).reindex(columns=['train', 'val', 'test'], fill_value=0))
print(_ct_ep.to_string())
print()
print('  Interval per lokasi x split:')
_ct_iv = (_kept.groupby(['location', 'split']).size()
          .unstack(fill_value=0).reindex(columns=['train', 'val', 'test'], fill_value=0))
print(_ct_iv.to_string())
print()
print('  Total count kelas per split:')
_cls = [_c for _c in CLASS_NAMES if _c in _kept.columns]
if _cls:
    print(_kept.groupby('split')[_cls].sum().reindex(['train', 'val', 'test'])
          .fillna(0).astype(int).to_string())

# ---- 9. peringatan split kosong ---------------------------------------------
hdr('9. PEMERIKSAAN LOKASI DENGAN SPLIT KOSONG')
_empty = []
for _loc in _ct_ep.index:
    for _sp in ('train', 'val', 'test'):
        if int(_ct_ep.loc[_loc, _sp]) == 0:
            _empty.append((_loc, _sp))
if _empty:
    print('  PERLU PERHATIAN — %d kombinasi lokasi/split kosong:' % len(_empty))
    for _loc, _sp in _empty:
        print('    %-18s tidak punya episode di split %s' % (_loc, _sp))
    print()
    print('  Akibatnya lokasi itu tidak bisa dievaluasi pada split tersebut, dan metrik')
    print('  per lokasi jadi tidak lengkap. Penyebab paling umum: episode lolos filter')
    print('  terlalu sedikit sehingga pembulatan 70/15/15 menghabiskannya. Pilihan:')
    print('    - longgarkan filter (durasi/interval minimum lebih kecil)')
    print('    - naikkan GAP_THRESHOLD supaya episode lebih panjang dan lebih banyak lolos')
    print('    - split di dalam episode (skema Bab 3) alih-alih antar episode')
    print('    - gabungkan lokasi kecil ke pooled training dan laporkan sebagai limitation')
else:
    print('  Semua lokasi punya episode di train, val, dan test.')

# ---- 8. simpan file ----------------------------------------------------------
hdr('8. SIMPAN FILE KELUARAN')
_drop_cols = ['is_new_episode', 'ep_num']
for _sp in ('train', 'val', 'test'):
    _out = os.path.join(OUT_DIR, 'phase3_%s.csv' % _sp)
    _d = (_kept[_kept['split'] == _sp]
          .drop(columns=[_c for _c in _drop_cols if _c in _kept.columns])
          .sort_values(['location', 'interval_start']))
    _d.to_csv(_out, index=False)
    print('  %-38s %8s baris  %8.1f KB'
          % (_out, format(len(_d), ','), os.path.getsize(_out) / 1024.0))

_ep_out = os.path.join(OUT_DIR, 'phase3_episode_summary.csv')
_ep_cols = ['location', 'episode_id', 'start_time', 'end_time', 'n_intervals',
            'span_min', 'coverage_min', 'duration_min', 'passes_filter',
            'fail_reason', 'split']
_ep_cols += [_c for _c in _ep.columns if _c.startswith('total_') or _c.startswith('sum_')]
_ep[[_c for _c in _ep_cols if _c in _ep.columns]].to_csv(_ep_out, index=False)
print('  %-38s %8s baris  %8.1f KB'
      % (_ep_out, format(len(_ep), ','), os.path.getsize(_ep_out) / 1024.0))
print()
print('  phase3_episode_summary.csv memuat SEMUA episode (lolos maupun gagal) dengan')
print('  kolom passes_filter, fail_reason, dan split.')

hdr('RINGKASAN AKHIR PHASE 3')
print('  GAP_THRESHOLD          : %d menit  (Bab 3 memakai 120)' % GAP_THRESHOLD_MIN)
print('  filter                 : durasi >= %d menit & interval >= %d'
      % (MIN_DURATION_MIN, MIN_INTERVALS))
print('  episode total / lolos  : %s / %s' % (format(len(_ep), ','), format(_n_pass, ',')))
print('  interval dipakai       : %s dari %s' % (format(_iv_keep, ','), format(len(df), ',')))
print('  split (episode)        : train %s | val %s | test %s'
      % (format(int(_ct_ep['train'].sum()), ','), format(int(_ct_ep['val'].sum()), ','),
         format(int(_ct_ep['test'].sum()), ',')))
print('  split (interval)       : train %s | val %s | test %s'
      % (format(int(_ct_iv['train'].sum()), ','), format(int(_ct_iv['val'].sum()), ','),
         format(int(_ct_iv['test'].sum()), ',')))
print('  batas split            : antar episode, tidak ada episode terbelah')
print()
print('  Angka ini BELUM sebanding dengan TABLE I: bin 5 menit dan GAP 60 menit,')
print('  sementara naskah memakai bin 15 menit dan GAP 120 menit. Interval di sini')
print('  juga belum berbentuk window 2-bin, itu langkah Phase 4-6.')
print()
print('SELESAI.')
'''

CELLS.append(('code', CODE_PHASE3))

CELLS.append(('markdown', r'''---

# Cell 7 — Phase 4: Multivariate Feature Construction

Membaca `phase3_train.csv` / `phase3_val.csv` / `phase3_test.csv`, lalu membangun fitur lewat
**satu fungsi `build_features(df)` yang dipakai identik untuk ketiga split**. Tidak ada statistik
yang di-fit di sini (tidak ada scaler, tidak ada encoder yang belajar), jadi tidak ada jalur
kebocoran antar split. Normalisasi dilakukan nanti di notebook model dengan statistik train saja.

Kelompok fitur: count 6 kelas + `total_count`, rasio per kelas, fitur temporal (termasuk pasangan
sin/cos untuk jam dan hari), one-hot 6 lokasi, lag 1/2/3 di dalam episode, rolling mean/std 3
interval di dalam episode, dan kolom kualitas data (`n_source_files`, `n_frames`).

Tiga keputusan yang perlu Anda ketahui:

1. **Lag/rolling diisi 0 + flag**, bukan NaN diam-diam — sesuai rekomendasi Anda. Setiap fitur
   riwayat punya pendamping `has_lag_1/2/3` dan `has_roll3`, jadi model bisa membedakan
   "nilai sebelumnya nol" dari "belum ada nilai sebelumnya".
2. **One-hot lokasi memakai daftar 6 kolom tetap**, bukan hasil `get_dummies` per split. Kalau
   suatu lokasi tidak muncul di val atau test, kolomnya tetap ada dan berisi 0 — tanpa ini,
   matriks fitur ketiga split akan punya jumlah kolom berbeda dan model gagal saat evaluasi.
3. **"Interval sebelumnya" belum tentu 5 menit sebelumnya.** Phase 3 membolehkan jeda sampai
   `GAP_THRESHOLD` di dalam satu episode, jadi lag-1 bisa berjarak 5 menit atau 60 menit. Cell
   ini menambahkan `gap_to_prev_min` dan `lag1_is_contiguous` supaya jarak itu terlihat, bukan
   tersembunyi di dalam fitur lag.

Tambahan di luar daftar Anda: `density_score` (PCE 1.0/2.0/0.5/0.4) ikut dihitung karena Phase 5
melabeli kepadatan dari kolom itu dan itulah definisi TABLE II di naskah. Setel
`ADD_DENSITY_SCORE = False` kalau tidak diinginkan.
'''))

CODE_PHASE4 = r'''# ==============================================================================
# PHASE 4 — MULTIVARIATE FEATURE CONSTRUCTION
# ==============================================================================
import os

import numpy as np
import pandas as pd

# ---------------------------- PARAMETER --------------------------------------
INTERVAL_MINUTES  = 5           # lebar bin dari Phase 2
LAGS              = (1, 2, 3)   # lag di dalam episode
ROLL_WINDOW       = 3           # jendela rolling di dalam episode
MISSING_STRATEGY  = 'zero_fill_with_flag'   # 0-fill + kolom has_lag_N / has_roll3
ADD_DENSITY_SCORE = True        # density_score berbobot PCE (TABLE II)
PCE_WEIGHTS       = {'Vehicles': 1.0, 'Trucks': 2.0, 'Motorcycles': 0.5, 'Scooters': 0.4}
# -----------------------------------------------------------------------------

IN_DIR  = '/kaggle/working'
OUT_DIR = '/kaggle/working'
CLASS_NAMES = ['Vehicles', 'Trucks', 'Pedestrians', 'Bicycles', 'Motorcycles', 'Scooters']
# Daftar lokasi TETAP supaya kolom one-hot identik di train/val/test
LOCATIONS = ['Gaitenis', 'Mapuche', 'Preili', 'Roja - Autoosta', 'Roja - Maxima', 'VK']
LOC_COLUMN = {'Gaitenis': 'location_Gaitenis',
              'Mapuche': 'location_Mapuche',
              'Preili': 'location_Preili',
              'Roja - Autoosta': 'location_RojaAutoosta',
              'Roja - Maxima': 'location_RojaMaxima',
              'VK': 'location_VK'}
QUALITY_COLS = ['n_source_files', 'n_sessions', 'n_frames']


def hdr(text):
    print()
    print('=' * 78)
    print(text)
    print('=' * 78)


def build_features(df, interval_minutes=INTERVAL_MINUTES):
    """Bangun seluruh fitur untuk satu split. Tidak memakai statistik split lain."""
    out = df.copy()
    out['interval_start'] = pd.to_datetime(out['interval_start'])
    out = out.sort_values(['episode_id', 'interval_start']).reset_index(drop=True)

    # -- 1. count kelas + total ------------------------------------------------
    for _c in CLASS_NAMES:
        if _c not in out.columns:
            out[_c] = 0
        out[_c] = out[_c].fillna(0).astype(np.int64)
    out['total_count'] = out[CLASS_NAMES].sum(axis=1)

    # -- 2. rasio per kelas (total 0 -> rasio 0) ------------------------------
    _den = out['total_count'].replace(0, np.nan)
    for _c in CLASS_NAMES:
        out[_c + '_ratio'] = (out[_c] / _den).fillna(0.0)

    if ADD_DENSITY_SCORE:
        out['density_score'] = sum(_w * out[_c] for _c, _w in PCE_WEIGHTS.items()).astype(float)

    # -- 3. fitur temporal ----------------------------------------------------
    _ts = out['interval_start']
    out['hour_of_day'] = _ts.dt.hour.astype(np.int16)
    out['day_of_week'] = _ts.dt.dayofweek.astype(np.int16)
    out['is_weekend'] = (out['day_of_week'] >= 5).astype(np.int8)
    out['minute_of_day'] = (_ts.dt.hour * 60 + _ts.dt.minute).astype(np.int16)
    out['hour_sin'] = np.sin(2 * np.pi * out['minute_of_day'] / 1440.0)
    out['hour_cos'] = np.cos(2 * np.pi * out['minute_of_day'] / 1440.0)
    out['dow_sin'] = np.sin(2 * np.pi * out['day_of_week'] / 7.0)
    out['dow_cos'] = np.cos(2 * np.pi * out['day_of_week'] / 7.0)

    # -- 4. one-hot lokasi (kolom tetap) --------------------------------------
    for _loc, _col in LOC_COLUMN.items():
        out[_col] = (out['location'] == _loc).astype(np.int8)

    # -- 5. lag di dalam episode ----------------------------------------------
    # Semua operasi riwayat memakai groupby('episode_id'), jadi tidak ada jendela
    # yang melintasi batas episode (yang berarti melintasi jeda rekaman nyata).
    _grp = out.groupby('episode_id', sort=False)
    out['pos_in_episode'] = _grp.cumcount().astype(np.int32)
    out['gap_to_prev_min'] = (_grp['interval_start'].diff()
                              .dt.total_seconds() / 60.0)
    out['lag1_is_contiguous'] = (out['gap_to_prev_min'] == interval_minutes).astype(np.int8)
    out['gap_to_prev_min'] = out['gap_to_prev_min'].fillna(0.0)

    for _k in LAGS:
        for _src in ('total_count', 'Vehicles'):
            _lag = _grp[_src].shift(_k)
            out['%s_lag%d' % (_src, _k)] = _lag.fillna(0.0)
        out['has_lag%d' % _k] = (out['pos_in_episode'] >= _k).astype(np.int8)

    # -- 6. rolling di dalam episode (riwayat t-1 .. t-ROLL_WINDOW) -----------
    _roll_mean = _grp['total_count'].transform(
        lambda s: s.shift(1).rolling(ROLL_WINDOW, min_periods=1).mean())
    _roll_std = _grp['total_count'].transform(
        lambda s: s.shift(1).rolling(ROLL_WINDOW, min_periods=2).std())
    out['total_count_roll%d_mean' % ROLL_WINDOW] = _roll_mean.fillna(0.0)
    out['total_count_roll%d_std' % ROLL_WINDOW] = _roll_std.fillna(0.0)
    out['has_roll%d' % ROLL_WINDOW] = (out['pos_in_episode'] >= ROLL_WINDOW).astype(np.int8)

    # -- 7. kolom kualitas data ----------------------------------------------
    for _c in QUALITY_COLS:
        if _c not in out.columns:
            out[_c] = 0
        out[_c] = out[_c].fillna(0)

    return out.sort_values(['location', 'interval_start']).reset_index(drop=True)


def feature_columns():
    """Urutan kolom fitur, deterministik dan identik untuk semua split."""
    cols = list(CLASS_NAMES) + ['total_count']
    if ADD_DENSITY_SCORE:
        cols += ['density_score']
    cols += [_c + '_ratio' for _c in CLASS_NAMES]
    cols += ['hour_of_day', 'day_of_week', 'is_weekend', 'minute_of_day',
             'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos']
    cols += [LOC_COLUMN[_l] for _l in LOCATIONS]
    for _k in LAGS:
        cols += ['total_count_lag%d' % _k, 'Vehicles_lag%d' % _k, 'has_lag%d' % _k]
    cols += ['total_count_roll%d_mean' % ROLL_WINDOW,
             'total_count_roll%d_std' % ROLL_WINDOW,
             'has_roll%d' % ROLL_WINDOW]
    cols += ['gap_to_prev_min', 'lag1_is_contiguous', 'pos_in_episode']
    cols += QUALITY_COLS
    return cols


ID_COLS = ['location', 'episode_id', 'interval_start']

# ---- jalankan untuk train/val/test ------------------------------------------
hdr('PHASE 4 — BANGUN FITUR UNTUK TIAP SPLIT')
print('  strategi riwayat kurang : %s' % MISSING_STRATEGY)
print('  lag                     : %s   rolling: %d interval'
      % (list(LAGS), ROLL_WINDOW))
print('  density_score disertakan: %s' % ADD_DENSITY_SCORE)

FEATURES = {}
for _sp in ('train', 'val', 'test'):
    _path = os.path.join(IN_DIR, 'phase3_%s.csv' % _sp)
    if not os.path.exists(_path):
        raise SystemExit('%s belum ada — jalankan cell Phase 3 dulu.' % _path)
    _raw = pd.read_csv(_path)
    _feat = build_features(_raw)
    FEATURES[_sp] = _feat
    _missing_loc = [_l for _l in LOCATIONS if _l not in set(_feat['location'])]
    print()
    print('  [%s] %s baris, %s episode, %d lokasi'
          % (_sp, format(len(_feat), ','), format(_feat['episode_id'].nunique(), ','),
             _feat['location'].nunique()))
    if _missing_loc:
        print('      lokasi tanpa data (kolom one-hot tetap ada, isi 0): %s' % _missing_loc)
    _inferred = _feat.loc[_feat['gap_to_prev_min'] > 0, 'gap_to_prev_min']
    if len(_inferred):
        print('      jeda antar interval: median %.0f menit, maks %.0f menit'
              % (_inferred.median(), _inferred.max()))
    print('      lag1 benar-benar bersambung (%d menit): %s / %s baris'
          % (INTERVAL_MINUTES, format(int(_feat['lag1_is_contiguous'].sum()), ','),
             format(len(_feat), ',')))
    print('      punya riwayat penuh: has_lag3=%s  has_roll%d=%s'
          % (format(int(_feat['has_lag3'].sum()), ','), ROLL_WINDOW,
             format(int(_feat['has_roll%d' % ROLL_WINDOW].sum()), ',')))

# ---- 8. daftar fitur ---------------------------------------------------------
hdr('8. DAFTAR FITUR')
FEAT_COLS = feature_columns()
_missing_any = [_c for _c in FEAT_COLS if _c not in FEATURES['train'].columns]
if _missing_any:
    raise SystemExit('Kolom fitur tidak terbentuk: %s' % _missing_any)
print('  total fitur : %d' % len(FEAT_COLS))
_groups = [
    ('count kelas + total', list(CLASS_NAMES) + ['total_count']
     + (['density_score'] if ADD_DENSITY_SCORE else [])),
    ('rasio kelas', [_c + '_ratio' for _c in CLASS_NAMES]),
    ('temporal', ['hour_of_day', 'day_of_week', 'is_weekend', 'minute_of_day',
                  'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos']),
    ('one-hot lokasi', [LOC_COLUMN[_l] for _l in LOCATIONS]),
    ('lag dalam episode', [_c for _c in FEAT_COLS if '_lag' in _c or _c.startswith('has_lag')]),
    ('rolling dalam episode', [_c for _c in FEAT_COLS if 'roll%d' % ROLL_WINDOW in _c]),
    ('konteks jeda', ['gap_to_prev_min', 'lag1_is_contiguous', 'pos_in_episode']),
    ('kualitas data', QUALITY_COLS),
]
for _name, _cols in _groups:
    print()
    print('  %s (%d):' % (_name, len(_cols)))
    for _i in range(0, len(_cols), 4):
        print('     ' + ', '.join(_cols[_i:_i + 4]))

# ---- 9. bentuk matriks ------------------------------------------------------
hdr('9. BENTUK MATRIKS FITUR')
print('  %-7s %12s %10s %10s' % ('split', 'baris', 'fitur', 'episode'))
for _sp in ('train', 'val', 'test'):
    _f = FEATURES[_sp]
    print('  %-7s %12s %10d %10s'
          % (_sp, format(len(_f), ','), len(FEAT_COLS),
             format(_f['episode_id'].nunique(), ',')))
_tot = sum(len(FEATURES[_sp]) for _sp in ('train', 'val', 'test'))
print('  %-7s %12s' % ('TOTAL', format(_tot, ',')))

# ---- 10. pemeriksaan NaN / inf ----------------------------------------------
hdr('10. PEMERIKSAAN NaN / INF')
_problem = False
for _sp in ('train', 'val', 'test'):
    _X = FEATURES[_sp][FEAT_COLS]
    _num = _X.select_dtypes(include=[np.number])
    _nan = _num.isna().sum()
    _inf = np.isinf(_num.to_numpy(dtype=np.float64, na_value=0.0)).sum(axis=0)
    _inf = pd.Series(_inf, index=_num.columns)
    _bad = pd.DataFrame({'nan': _nan, 'inf': _inf})
    _bad = _bad[(_bad['nan'] > 0) | (_bad['inf'] > 0)]
    _non_num = [_c for _c in FEAT_COLS if _c not in _num.columns]
    print('  [%s] kolom numerik %d / %d' % (_sp, _num.shape[1], len(FEAT_COLS)))
    if _non_num:
        print('      kolom non-numerik: %s' % _non_num)
    if len(_bad):
        _problem = True
        print('      MASALAH:')
        print(_bad.to_string())
    else:
        print('      bersih: tidak ada NaN, tidak ada inf')
print()
print('  %s' % ('ADA MASALAH — periksa daftar di atas sebelum lanjut.' if _problem
                else 'Semua split bersih.'))
print()
print('  Ringkasan statistik beberapa fitur kunci (split train):')
_key = ['total_count', 'Vehicles', 'Trucks_ratio', 'total_count_lag1',
        'total_count_roll%d_mean' % ROLL_WINDOW, 'total_count_roll%d_std' % ROLL_WINDOW]
if ADD_DENSITY_SCORE:
    _key.insert(1, 'density_score')
print(FEATURES['train'][[_c for _c in _key if _c in FEATURES['train'].columns]]
      .describe().round(3).to_string())

# ---- 11. simpan --------------------------------------------------------------
hdr('11. SIMPAN FILE FITUR')
_SAVE_COLS = ID_COLS + FEAT_COLS
for _sp in ('train', 'val', 'test'):
    _out = os.path.join(OUT_DIR, 'phase4_%s_features.csv' % _sp)
    FEATURES[_sp][_SAVE_COLS].to_csv(_out, index=False)
    print('  %-46s %8s baris x %d kolom  %8.1f KB'
          % (_out, format(len(FEATURES[_sp]), ','), len(_SAVE_COLS),
             os.path.getsize(_out) / 1024.0))
print()
print('  Kolom identitas yang ikut disimpan: %s' % ID_COLS)
print('  Urutan kolom fitur identik di ketiga file (lihat feature_columns()).')

hdr('CATATAN SEBELUM PHASE 5')
print('  1. Belum ada normalisasi/standardisasi. Lakukan di notebook model dengan')
print('     statistik yang di-fit HANYA pada train (konvensi anti data-leakage).')
print('  2. Belum ada variabel target. Phase 5 membuat label kepadatan dari')
print('     density_score memakai ambang persentil dari training saja.')
print('  3. Fitur riwayat memakai 0-fill + flag; jangan hapus kolom has_lag*/has_roll*,')
print('     tanpa itu nilai 0 tidak bisa dibedakan dari "riwayat belum ada".')
print('  4. gap_to_prev_min menunjukkan lag-1 tidak selalu berjarak %d menit.'
      % INTERVAL_MINUTES)
print('     Kalau model temporal mengandaikan langkah waktu seragam, pertimbangkan')
print('     memakai hanya baris dengan lag1_is_contiguous == 1.')
print()
print('SELESAI.')
'''

CELLS.append(('code', CODE_PHASE4))

CELLS.append(('markdown', r'''---

# Cell 8 — Phase 5: Traffic Density Labeling (3 kelas, tertile)

Membaca `phase4_*_features.csv`, menghitung ambang **tertile (P33 dan P67) dari `density_score`
split train saja**, lalu menerapkan ambang yang sama apa adanya ke val dan test. Tidak ada
statistik val/test yang ikut menentukan ambang.

**Berbeda dari Bab 3 naskah** — sengaja, ikut permintaan:

| Hal | Cell ini | Bab 3 / §3.6 |
|-----|----------|--------------|
| Jumlah kelas | 3 (low / medium / high) | 4 (Low / Medium / High / Congested) |
| Ambang | P33, P67 | P25, P50, P75 |

Kalau nanti mau balik ke skema naskah, cukup ubah `PERCENTILES` dan `LABEL_NAMES` di kepala cell.

Dua hal yang diperiksa dan dilaporkan cell ini, karena keduanya bisa membuat label tidak
bermakna tanpa terlihat:

1. **Ambang kembar.** Banyak bin punya `density_score = 0`, dan kalau porsi nol melebihi 33%,
   P33 dan P67 bisa bernilai sama sehingga satu atau dua kelas jadi kosong. Cell mencetak porsi
   nol, jumlah nilai unik, dan berhenti-memperingatkan kalau ambangnya tidak naik ketat.
2. **Kemiringan per lokasi.** Kalau satu lokasi seluruhnya jatuh ke satu kelas, metrik per lokasi
   tidak bisa dibaca. Lokasi seperti itu didaftar eksplisit.

Catatan pembacaan: label di sini menempel pada interval **yang sama** dengan fiturnya — ini
pelabelan, bukan penyusunan target ramalan. Target "kelas bin berikutnya" dibentuk saat
window disusun di tahap model.
'''))

CODE_PHASE5 = r'''# ==============================================================================
# PHASE 5 — TRAFFIC DENSITY LABELING (tertile dari TRAIN saja)
# ==============================================================================
import json
import os

import numpy as np
import pandas as pd

# ---------------------------- PARAMETER --------------------------------------
PERCENTILES  = (33, 67)                        # tertile; Bab 3 memakai (25, 50, 75)
LABEL_NAMES  = ['low', 'medium', 'high']       # harus len(PERCENTILES) + 1
SCORE_COL    = 'density_score'
MIN_CLASS_WARN = 5                             # ambang peringatan kelas terlalu kecil
# -----------------------------------------------------------------------------

IN_DIR  = '/kaggle/working'
OUT_DIR = '/kaggle/working'
SPLITS  = ('train', 'val', 'test')
LABEL_CODE = {_n: _i for _i, _n in enumerate(LABEL_NAMES)}


def hdr(text):
    print()
    print('=' * 78)
    print(text)
    print('=' * 78)


assert len(LABEL_NAMES) == len(PERCENTILES) + 1, 'jumlah label harus jumlah ambang + 1'

# ---- 1. muat tiga file fitur -------------------------------------------------
hdr('1. MUAT FILE FITUR PHASE 4')
DATA = {}
for _sp in SPLITS:
    _path = os.path.join(IN_DIR, 'phase4_%s_features.csv' % _sp)
    if not os.path.exists(_path):
        raise SystemExit('%s belum ada — jalankan cell Phase 4 dulu.' % _path)
    _df = pd.read_csv(_path, parse_dates=['interval_start'])
    if SCORE_COL not in _df.columns:
        raise SystemExit('Kolom %r tidak ada di %s. Pastikan ADD_DENSITY_SCORE=True di Phase 4.'
                         % (SCORE_COL, _path))
    DATA[_sp] = _df
    print('  %-6s %8s baris x %3d kolom   %s .. %s'
          % (_sp, format(len(_df), ','), _df.shape[1],
             _df['interval_start'].min(), _df['interval_start'].max()))

# ---- 2. ambang dari train saja ----------------------------------------------
hdr('2. AMBANG TERTILE DARI SPLIT TRAIN SAJA')
_train_score = DATA['train'][SCORE_COL].astype(float)
if _train_score.empty:
    raise SystemExit('Split train kosong.')
THRESHOLDS = tuple(float(np.percentile(_train_score, _q)) for _q in PERCENTILES)

print('  n train              : %s' % format(len(_train_score), ','))
print('  density_score train  : min %.4f | mean %.4f | median %.4f | max %.4f'
      % (_train_score.min(), _train_score.mean(), _train_score.median(), _train_score.max()))
for _q, _t in zip(PERCENTILES, THRESHOLDS):
    print('  P%-3d                 : %.6f' % (_q, _t))
print('  nilai unik            : %s' % format(int(_train_score.nunique()), ','))
_zero_share = float((_train_score == 0).mean())
print('  density_score == 0    : %s (%.1f%%)'
      % (format(int((_train_score == 0).sum()), ','), 100.0 * _zero_share))

_degenerate = not all(THRESHOLDS[_i] < THRESHOLDS[_i + 1] for _i in range(len(THRESHOLDS) - 1))
if _degenerate:
    print()
    print('  PERINGATAN: ambang TIDAK naik ketat -> %s' % (THRESHOLDS,))
    print('  Artinya sebagian kelas akan kosong atau hampir kosong, karena terlalu')
    print('  banyak bin bernilai nol (%.1f%% dari train).' % (100.0 * _zero_share))
    print('  Pilihan sebelum angka ini dipakai:')
    print('    - hanya melabeli bin yang benar-benar terekam (observed / n_frames > 0)')
    print('    - memakai ambang absolut, bukan persentil')
    print('    - memperlebar interval bin supaya count per bin tidak nol')
    print('    - mengurangi jumlah kelas')
    print('  Cell tetap lanjut supaya distribusinya bisa dilihat, tetapi JANGAN dipakai')
    print('  di naskah sebelum ini diputuskan.')

# ---- 3. fungsi pelabelan dengan ambang beku ---------------------------------
hdr('3. FUNGSI PELABELAN')


def label_density(score, thresholds=THRESHOLDS, names=LABEL_NAMES):
    """score <= P33 -> low ; P33 < score <= P67 -> medium ; score > P67 -> high."""
    for _i, _t in enumerate(thresholds):
        if score <= _t:
            return names[_i]
    return names[-1]


print('  aturan yang dipakai:')
print('    %s <= %.6f            -> %s' % (SCORE_COL, THRESHOLDS[0], LABEL_NAMES[0]))
for _i in range(1, len(THRESHOLDS)):
    print('    %.6f < %s <= %.6f -> %s'
          % (THRESHOLDS[_i - 1], SCORE_COL, THRESHOLDS[_i], LABEL_NAMES[_i]))
print('    %s > %.6f             -> %s' % (SCORE_COL, THRESHOLDS[-1], LABEL_NAMES[-1]))
print('  ambang dibekukan dari train dan dipakai identik untuk val dan test.')

# ---- 4. terapkan ke tiga split ----------------------------------------------
hdr('4. TERAPKAN LABEL')
for _sp in SPLITS:
    _df = DATA[_sp]
    _df['density_label'] = _df[SCORE_COL].astype(float).apply(label_density)
    _df['density_label_encoded'] = _df['density_label'].map(LABEL_CODE).astype(np.int8)
    _at_bound = int(_df[SCORE_COL].isin(THRESHOLDS).sum())
    print('  %-6s label terisi %s baris | tepat di nilai ambang: %s'
          % (_sp, format(len(_df), ','), format(_at_bound, ',')))
print('  encoding: %s' % LABEL_CODE)

# ---- 5. distribusi kelas per split ------------------------------------------
hdr('5. DISTRIBUSI KELAS PER SPLIT')
_dist = pd.DataFrame({_sp: DATA[_sp]['density_label'].value_counts() for _sp in SPLITS})
_dist = _dist.reindex(LABEL_NAMES).fillna(0).astype(int).T
_dist['total'] = _dist.sum(axis=1)
print('  Jumlah:')
print(_dist.to_string())
print()
print('  Persen:')
_pct = _dist[LABEL_NAMES].div(_dist['total'], axis=0).mul(100).round(1)
print(_pct.to_string())
print()
print('  Rasio kelas terbanyak : terkecil per split (1.0 = seimbang sempurna):')
for _sp in SPLITS:
    _row = _dist.loc[_sp, LABEL_NAMES]
    _mn = int(_row.min())
    _ratio = (int(_row.max()) / _mn) if _mn > 0 else float('inf')
    print('    %-6s %.2f' % (_sp, _ratio))
print()
print('  Distribusi train tidak harus tepat 33/33/33 kalau banyak nilai kembar,')
print('  dan val/test memang boleh bergeser — ambang sengaja dibekukan dari train,')
print('  jadi pergeseran itu temuan, bukan bug.')

# ---- 6. distribusi kelas per lokasi dalam tiap split ------------------------
hdr('6. DISTRIBUSI KELAS PER LOKASI')
_skewed = []
for _sp in SPLITS:
    _df = DATA[_sp]
    print()
    print('  [%s]' % _sp)
    if _df.empty:
        print('    (kosong)')
        continue
    _ct = pd.crosstab(_df['location'], _df['density_label'])
    _ct = _ct.reindex(columns=LABEL_NAMES, fill_value=0)
    _ct['total'] = _ct.sum(axis=1)
    print(_ct.to_string())
    for _loc in _ct.index:
        _nz = [_c for _c in LABEL_NAMES if int(_ct.loc[_loc, _c]) > 0]
        if len(_nz) == 1:
            _skewed.append((_sp, _loc, _nz[0], int(_ct.loc[_loc, 'total'])))
if _skewed:
    print()
    print('  LOKASI YANG SELURUHNYA SATU KELAS:')
    for _sp, _loc, _cls, _n in _skewed:
        print('    %-6s %-18s semua %s (%s baris)' % (_sp, _loc, _cls, format(_n, ',')))
    print('  Metrik per lokasi untuk kombinasi itu tidak bisa dibaca sebagai')
    print('  klasifikasi multi-kelas; laporkan apa adanya, jangan disembunyikan.')
else:
    print()
    print('  Tidak ada lokasi yang seluruhnya jatuh ke satu kelas.')

# ---- 7. peringatan kelas kosong / terlalu kecil -----------------------------
hdr('7. PEMERIKSAAN KELAS KOSONG ATAU TERLALU KECIL (< %d)' % MIN_CLASS_WARN)
_issues = []
for _sp in SPLITS:
    for _cls in LABEL_NAMES:
        _n = int(_dist.loc[_sp, _cls])
        if _n == 0:
            _issues.append((_sp, _cls, _n, 'KOSONG'))
        elif _n < MIN_CLASS_WARN:
            _issues.append((_sp, _cls, _n, 'terlalu sedikit'))
if _issues:
    print('  PERLU PERHATIAN:')
    for _sp, _cls, _n, _kind in _issues:
        print('    %-6s kelas %-7s = %s baris  (%s)' % (_sp, _cls, format(_n, ','), _kind))
    print()
    print('  Dampaknya: evaluasi berstrata dan macro-average jadi tidak stabil —')
    print('  satu kesalahan pada kelas berisi 3 baris mengubah recall-nya 33 poin.')
    print('  Pilihan: gabungkan kelas, ubah ambang, perlebar interval bin, atau')
    print('  laporkan kelas itu sebagai tidak terevaluasi.')
else:
    print('  Semua kelas di semua split punya >= %d baris.' % MIN_CLASS_WARN)

# ---- 8. simpan ---------------------------------------------------------------
hdr('8. SIMPAN DATA BERLABEL')
for _sp in SPLITS:
    _out = os.path.join(OUT_DIR, 'phase5_%s_labeled.csv' % _sp)
    DATA[_sp].to_csv(_out, index=False)
    print('  %-46s %8s baris x %3d kolom  %8.1f KB'
          % (_out, format(len(DATA[_sp]), ','), DATA[_sp].shape[1],
             os.path.getsize(_out) / 1024.0))

_meta_path = os.path.join(OUT_DIR, 'phase5_thresholds.json')
with open(_meta_path, 'w', encoding='utf-8') as _fh:
    json.dump({
        'score_column': SCORE_COL,
        'percentiles': list(PERCENTILES),
        'thresholds': list(THRESHOLDS),
        'label_names': LABEL_NAMES,
        'label_encoding': LABEL_CODE,
        'fitted_on': 'train split only',
        'n_train_rows': int(len(_train_score)),
        'train_zero_share': _zero_share,
        'degenerate_thresholds': bool(_degenerate),
        'class_counts': {_sp: {_c: int(_dist.loc[_sp, _c]) for _c in LABEL_NAMES}
                         for _sp in SPLITS},
    }, _fh, indent=2)
print('  %-46s (ambang beku, untuk dikutip di naskah & dipakai ulang)' % _meta_path)

hdr('RINGKASAN PHASE 5')
print('  ambang        : ' + ', '.join('P%d=%.4f' % (_q, _t)
                                       for _q, _t in zip(PERCENTILES, THRESHOLDS)))
print('  kelas         : %s (encoding %s)' % (LABEL_NAMES, LABEL_CODE))
print('  train/val/test: %s / %s / %s baris'
      % (format(len(DATA['train']), ','), format(len(DATA['val']), ','),
         format(len(DATA['test']), ',')))
print('  status        : %s'
      % ('ADA MASALAH — baca bagian 2 dan 7 sebelum lanjut' if (_degenerate or _issues)
         else 'lolos pemeriksaan'))
print()
print('  Ingat: skema naskah adalah 4 kelas dengan P25/P50/P75. Kalau hasil 3 kelas')
print('  ini yang dipakai, §3.6 dan TABLE III harus diperbarui lebih dulu.')
print()
print('SELESAI.')
'''

CELLS.append(('code', CODE_PHASE5))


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
        print('  cell %d  %-8s %4d baris  %s' % (i, c['cell_type'], len(src.splitlines()), status))
    if n_code != 8 or n_md != 8:
        ok = False
        print('GAGAL: diharapkan 8 markdown + 8 code cell.')
    print('HASIL  :', 'SEMUA CELL VALID' if ok else 'ADA MASALAH — jangan dipakai')
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
