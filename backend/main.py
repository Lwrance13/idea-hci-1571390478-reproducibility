"""FastAPI backend untuk melayani classifier kepadatan lalu lintas AVDL.

Model: Random Forest 3 kelas (low / medium / high) yang dilatih pada 46 fitur
tabular interval-terakhir (Phase 6 / Notebook B).

Menjalankan secara lokal
------------------------
1. Unduh artefak dari Kaggle ke satu folder lokal:
       phase6_best_model/model.joblib
       phase6_best_model/scaler.joblib          (dimuat, TIDAK dipakai — lihat catatan)
       phase6_best_model/feature_columns.json
       phase6_best_model/metadata.json
   dan file data uji:
       phase5_test_labeled.csv
2. pip install -r requirements.txt
3. python main.py           (atau: uvicorn main:app --reload --port 8000)
4. Dokumentasi interaktif: http://localhost:8000/docs

Path bisa diarahkan lewat variabel lingkungan MODEL_DIR dan TEST_CSV.

Autentikasi
-----------
Semua endpoint kecuali ``GET /health`` mewajibkan header ``X-API-Key``. Ada DUA
kunci yang sah dan keduanya memberi akses yang sama ke seluruh endpoint:

* ``API_KEY``          — kunci admin, tanpa rate limit.
* ``REVIEWER_API_KEY`` — kunci reviewer, dibatasi lajunya di ``POST /predict``
                         (lihat REVIEWER_RATE_LIMIT). Dibuat untuk dibagikan ke
                         reviewer jurnal tanpa menyerahkan kunci admin.

Tidak ada endpoint yang mengubah data, jadi "read-only" di sini berarti kunci
reviewer memang tidak punya kemampuan lebih sedikit — bedanya hanya rate limit
dan fakta bahwa kunci itu bisa dicabut sendiri tanpa mengganggu APK.

* Lokal   : buat ``backend/.env`` berisi ``API_KEY=...`` (dibaca kalau
            python-dotenv terpasang), atau ``export API_KEY=...`` sebelum uvicorn.
* Hosting : setel ``API_KEY`` di dashboard environment variables.

Kalau KEDUA kunci tidak diset, server sengaja menolak semua endpoint terproteksi
dengan 503 — bukan membuka akses. ``GET /health`` dibiarkan terbuka supaya health
check platform hosting dan layar status aplikasi Flutter tetap jalan tanpa kunci.

Dua catatan yang menentukan kebenaran hasil
-------------------------------------------
* ``scaler.joblib`` **tidak diterapkan**. Random Forest dilatih pada fitur mentah
  tanpa scaling; scaler itu hanya dipakai jalur model Keras. Menerapkannya di sini
  akan menghasilkan prediksi yang salah.
* Versi scikit-learn di server sebaiknya sama dengan versi yang memakai pickle
  model di Kaggle. Kalau berbeda, unpickle bisa gagal atau memberi peringatan
  ketidakcocokan versi; endpoint /health menampilkan versi yang sedang dipakai.
"""

from __future__ import annotations

import json
import os
import secrets
import sys
import threading
import time
import warnings
from collections import deque
from contextlib import asynccontextmanager
from typing import Any, Deque, Dict, List, Optional

from fastapi import Depends, FastAPI, HTTPException, Query, Security, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field, model_validator

# python-dotenv opsional: kalau terpasang, backend/.env ikut dibaca untuk
# pengembangan lokal. Di hosting, API_KEY diisi lewat dashboard environment
# variables, jadi paket ini tidak wajib ada — import dijaga agar server tetap
# hidup tanpa paketnya.
try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - jalur tanpa python-dotenv
    def load_dotenv(*_args: Any, **_kwargs: Any) -> bool:
        return False

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

# --------------------------------------------------------------------------- #
# Konfigurasi
# --------------------------------------------------------------------------- #

# --- Autentikasi ----------------------------------------------------------- #
# Kunci dibaca dari env var API_KEY / REVIEWER_API_KEY (lihat _expected_*_key()).
# Jangan pernah menaruh nilai kunci di file ini — file ini masuk git.
API_KEY_HEADER_NAME = "X-API-Key"
API_KEY_ENV_VAR = "API_KEY"
REVIEWER_API_KEY_ENV_VAR = "REVIEWER_API_KEY"

# Peran yang dikembalikan require_api_key(). Dipakai enforce_reviewer_rate_limit().
ROLE_ADMIN = "admin"
ROLE_REVIEWER = "reviewer"

# --- Rate limit kunci reviewer --------------------------------------------- #
# Hanya kunci reviewer yang dibatasi; kunci admin (dipakai APK) tidak pernah
# dibatasi supaya demo tidak pernah tersendat.
#
# PERINGATAN: ini peredam penyalahgunaan, BUKAN batas keamanan. Hitungannya ada
# di memori proses, jadi hilang setiap redeploy dan tidak dibagi antar instance
# kalau platform hosting menjalankan lebih dari satu. Cukup untuk menahan skrip
# yang menghajar /predict dengan kunci reviewer yang tersebar; bukan pengganti
# WAF atau rate limit di sisi platform.
REVIEWER_RATE_LIMIT_ENV_VAR = "REVIEWER_RATE_LIMIT"
REVIEWER_RATE_LIMIT_DEFAULT = 60        # permintaan per jendela; <= 0 = tanpa batas
REVIEWER_RATE_WINDOW_SECONDS = 60.0

# Endpoint sync FastAPI dijalankan di threadpool, jadi bucket ini benar-benar
# diakses banyak thread — perlu lock.
_rate_lock = threading.Lock()
_RATE_BUCKETS: Dict[str, Deque[float]] = {}

# --- CORS ------------------------------------------------------------------ #
# Daftar putih eksplisit, menggantikan allow_origins=["*"] yang dipakai selama
# pengembangan.
#
# TODO SETELAH DEPLOY: ganti entri placeholder di bawah dengan origin nyata dan
# hapus entri yang tidak dipakai. Bentuk yang benar = skema + host (+ port),
# TANPA garis miring di akhir dan tanpa path:
#     "https://avdl-dashboard.web.app"      -> Flutter Web di Firebase Hosting
#     "https://avdl-dashboard.vercel.app"   -> Flutter Web di Vercel
#     "http://localhost:5000"               -> `flutter run -d chrome` (port acak,
#                                              pakai --web-port agar tetap)
#
# CATATAN: CORS hanya berlaku untuk klien browser. APK Flutter di perangkat fisik
# tidak mengirim header Origin sehingga daftar ini TIDAK membatasi APK sama
# sekali — pembatas untuk APK adalah X-API-Key di bawah. Jangan kembalikan nilai
# ini ke ["*"].
ALLOWED_ORIGINS = [
    "https://REPLACE-ME-flutter-web-origin.example",  # placeholder, ganti setelah deploy
    "http://localhost:8000",    # Swagger UI /docs saat pengembangan lokal
    "http://127.0.0.1:8000",
]

# --- Artefak --------------------------------------------------------------- #
MODEL_DIR_CANDIDATES = [
    os.environ.get("MODEL_DIR"),
    "phase6_best_model",
    "./artifacts/phase6_best_model",
    "/kaggle/working/phase6_best_model",
]
TEST_CSV_CANDIDATES = [
    os.environ.get("TEST_CSV"),
    "phase5_test_labeled.csv",
    "./artifacts/phase5_test_labeled.csv",
    "/kaggle/working/phase5_test_labeled.csv",
]
DEFAULT_LABEL_NAMES = ["low", "medium", "high"]
ID_COLUMNS = ["location", "episode_id", "interval_start"]
LABEL_COLUMN = "density_label"
LABEL_ENCODED_COLUMN = "density_label_encoded"

# --- Target prediksi: interval BERIKUTNYA ----------------------------------- #
# Model dilatih dengan target_mode='next_interval' (phase6_best_model/
# metadata.json): fitur interval t memprediksi kelas kepadatan interval t+1.
# Ground truth sebuah prediksi karena itu ADA DI BARIS LAIN, bukan di baris yang
# fiturnya dipakai. Sampai 2026-09-05 endpoint ini membandingkan prediksi ke
# label baris itu sendiri, sehingga penanda benar/salah bergeser satu interval.
EPISODE_COLUMN = "episode_id"
INTERVAL_START_COLUMN = "interval_start"
POS_IN_EPISODE_COLUMN = "pos_in_episode"
# Window Phase 6 = 6 interval (30 menit) dan tidak pernah melompati batas
# episode, jadi sebuah baris baru masuk himpunan 267 sequence yang dievaluasi
# kalau posisinya >= 5 DAN punya interval berikutnya di episode yang sama.
EVAL_MIN_POS_IN_EPISODE = 5

# --- Statistik per kelas kendaraan ----------------------------------------- #
# Enam kolom hitungan mentah dari label AVDL, urutan sesuai array label
# (N_frames, 6). Semuanya termasuk 46 fitur model, jadi dijamin ada di data uji.
CLASS_COLUMNS = ["Vehicles", "Trucks", "Pedestrians", "Bicycles", "Motorcycles", "Scooters"]

# --- Ringkasan SHAP (statis) ------------------------------------------------ #
# Disalin dari phase7_shap_summary.json (Notebook C, TreeExplainer atas 267
# instance test, seed 42). TIDAK dihitung ulang di sini — SHAP tidak pernah
# dijalankan di server. Kelima nama fitur sudah dicek ada di
# feature_columns.json; jangan menambah nama yang belum diverifikasi ke sini.
SHAP_TOP_FEATURES = [
    {"feature": "total_count_roll3_mean", "importance_pct": 12.32},
    {"feature": "total_count_lag2", "importance_pct": 11.59},
    {"feature": "Vehicles_lag2", "importance_pct": 11.36},
    {"feature": "minute_of_day", "importance_pct": 6.54},
    {"feature": "hour_cos", "importance_pct": 6.44},
]
SHAP_TRAFFIC_SIGNAL_PCT = 91.46
SHAP_BOOKKEEPING_PCT = 8.54
SHAP_NOTE = (
    "Nilai statis dari phase7_shap_summary.json (TreeExplainer, 267 instance test, "
    "seed 42). Server tidak menghitung SHAP. traffic_signal_pct + bookkeeping_pct "
    "membagi total mean |SHAP| antara 41 fitur sinyal lalu lintas dan 5 kolom "
    "bookkeeping; cross-check impurity memberi 10,66% untuk bookkeeping."
)

# Diisi saat startup oleh load_artifacts().
STATE: Dict[str, Any] = {
    "model": None,
    "scaler": None,
    "feature_columns": [],
    "label_names": list(DEFAULT_LABEL_NAMES),
    "metadata": {},
    "samples": None,          # DataFrame data uji
    "model_dir": None,
    "test_csv": None,
    "load_error": None,
}


def _first_existing(candidates: List[Optional[str]], must_be_dir: bool) -> Optional[str]:
    """Path pertama yang benar-benar ada dari daftar kandidat."""
    for path in candidates:
        if not path:
            continue
        if must_be_dir and os.path.isdir(path):
            return path
        if not must_be_dir and os.path.isfile(path):
            return path
    return None


def load_artifacts() -> None:
    """Muat model, daftar fitur, metadata, dan data uji satu kali saat startup.

    Kesalahan tidak melempar exception supaya server tetap hidup dan /health bisa
    melaporkan apa yang kurang; endpoint lain akan menjawab 503.
    """
    import joblib
    import pandas as pd

    model_dir = _first_existing(MODEL_DIR_CANDIDATES, must_be_dir=True)
    test_csv = _first_existing(TEST_CSV_CANDIDATES, must_be_dir=False)
    STATE["model_dir"] = model_dir
    STATE["test_csv"] = test_csv

    if model_dir is None:
        STATE["load_error"] = (
            "Folder model tidak ditemukan. Setel MODEL_DIR atau letakkan "
            "phase6_best_model/ di samping main.py."
        )
        return

    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            STATE["model"] = joblib.load(os.path.join(model_dir, "model.joblib"))
            version_warnings = [str(w.message) for w in caught
                                if "version" in str(w.message).lower()]
        if version_warnings:
            print("[startup] PERINGATAN versi scikit-learn saat unpickle:")
            for msg in version_warnings:
                print("          " + msg)

        scaler_path = os.path.join(model_dir, "scaler.joblib")
        if os.path.isfile(scaler_path):
            # Dimuat hanya untuk kelengkapan/inspeksi; TIDAK diterapkan ke input
            # karena Random Forest dilatih pada fitur mentah.
            STATE["scaler"] = joblib.load(scaler_path)

        with open(os.path.join(model_dir, "feature_columns.json"), encoding="utf-8") as fh:
            STATE["feature_columns"] = json.load(fh)

        meta_path = os.path.join(model_dir, "metadata.json")
        if os.path.isfile(meta_path):
            with open(meta_path, encoding="utf-8") as fh:
                STATE["metadata"] = json.load(fh)
            names = STATE["metadata"].get("label_names")
            if isinstance(names, list) and names:
                STATE["label_names"] = names
    except Exception as exc:  # noqa: BLE001 - dilaporkan lewat /health
        STATE["load_error"] = f"Gagal memuat artefak model: {type(exc).__name__}: {exc}"
        return

    if test_csv is None:
        STATE["load_error"] = (
            "phase5_test_labeled.csv tidak ditemukan. Setel TEST_CSV. Endpoint "
            "/predict dengan features manual tetap bisa dipakai."
        )
        return

    try:
        df = pd.read_csv(test_csv)
        missing = [c for c in STATE["feature_columns"] if c not in df.columns]
        if missing:
            STATE["load_error"] = (
                f"{len(missing)} kolom fitur tidak ada di data uji, contoh: {missing[:5]}"
            )
            return
        df = df.reset_index(drop=True)
        STATE["samples"] = df
    except Exception as exc:  # noqa: BLE001
        STATE["load_error"] = f"Gagal memuat data uji: {type(exc).__name__}: {exc}"

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Muat artefak sekali sebelum server menerima permintaan."""
    load_artifacts()
    print("[startup] model_dir      :", STATE["model_dir"])
    print("[startup] test_csv       :", STATE["test_csv"])
    print("[startup] model dimuat   :", STATE["model"] is not None)
    print("[startup] jumlah fitur   :", len(STATE["feature_columns"]))
    print("[startup] kelas          :", STATE["label_names"])
    print("[startup] sample uji     :",
          0 if STATE["samples"] is None else len(STATE["samples"]))
    print("[startup] CORS origins   :", ALLOWED_ORIGINS)
    print("[startup] API_KEY diset  :", bool(_expected_api_key()))
    print("[startup] REVIEWER diset :", bool(_expected_reviewer_key()))
    print("[startup] rate reviewer  :", _reviewer_rate_limit(), "req/menit (<=0 = tanpa batas)")
    if not _expected_api_key() and not _expected_reviewer_key():
        print(f"[startup] MASALAH        : {API_KEY_ENV_VAR} dan {REVIEWER_API_KEY_ENV_VAR} "
              "sama-sama belum diset — semua endpoint kecuali /health akan menjawab 503.")
    elif not _expected_api_key():
        print(f"[startup] CATATAN        : {API_KEY_ENV_VAR} kosong; hanya kunci reviewer "
              "yang berlaku, dan APK yang memakai kunci admin akan menerima 401.")
    if STATE["load_error"]:
        print("[startup] MASALAH        :", STATE["load_error"])
    yield


app = FastAPI(
    title="AVDL Traffic Density API",
    description=(
        "Melayani classifier Random Forest 3 kelas (low/medium/high) untuk prototipe "
        "dashboard Flutter. Fitur dikirim tanpa scaling — model dilatih pada nilai mentah."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS dibatasi ke ALLOWED_ORIGINS (lihat blok TODO di bagian Konfigurasi).
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],   # OPTIONS untuk preflight browser
    allow_headers=["Content-Type", API_KEY_HEADER_NAME],
)


# --------------------------------------------------------------------------- #
# Autentikasi
# --------------------------------------------------------------------------- #
api_key_header = APIKeyHeader(
    name=API_KEY_HEADER_NAME,
    auto_error=False,   # 401 disusun sendiri; auto_error bawaan bisa memberi 403
    description=f"Kunci API; harus sama dengan env var {API_KEY_ENV_VAR} di server.",
)


def _expected_api_key() -> str:
    """Kunci admin yang diharapkan server. String kosong = belum dikonfigurasi.

    Dibaca per permintaan, bukan dibekukan saat import, supaya nilainya selalu
    yang terbaru. ``.strip()`` menahan spasi/newline yang sering terbawa saat
    menempelkan nilai di dashboard hosting atau menulis .env.
    """
    return os.environ.get(API_KEY_ENV_VAR, "").strip()


def _expected_reviewer_key() -> str:
    """Kunci reviewer yang diharapkan server. String kosong = belum dikonfigurasi.

    Sama perlakuannya dengan kunci admin (dibaca per permintaan lalu di-strip).
    Boleh kosong: kalau tidak diset, hanya kunci admin yang berlaku.
    """
    return os.environ.get(REVIEWER_API_KEY_ENV_VAR, "").strip()


def _reviewer_rate_limit() -> int:
    """Batas permintaan reviewer per jendela. <= 0 berarti tanpa batas.

    Nilai tak terbaca dianggap default, bukan error, supaya salah tulis di
    dashboard hosting tidak mematikan endpoint.
    """
    raw = os.environ.get(REVIEWER_RATE_LIMIT_ENV_VAR, "").strip()
    if not raw:
        return REVIEWER_RATE_LIMIT_DEFAULT
    try:
        return int(raw)
    except ValueError:
        return REVIEWER_RATE_LIMIT_DEFAULT


def require_api_key(provided: Optional[str] = Security(api_key_header)) -> str:
    """Dependency: header X-API-Key wajib cocok salah satu kunci; kembalikan perannya.

    Nilai kembalinya ``ROLE_ADMIN`` atau ``ROLE_REVIEWER``. Keduanya memberi akses
    penuh ke seluruh endpoint; peran hanya dipakai untuk memutuskan rate limit di
    ``POST /predict``. Kalau header tidak ada atau tidak cocok -> 401.

    Dipasang per endpoint lewat ``dependencies=PROTECTED``. ``GET /health``
    sengaja dibiarkan terbuka. Endpoint baru WAJIB menambahkan PROTECTED —
    tidak ada penjagaan global yang otomatis menutupinya. Ini berlaku juga untuk
    endpoint /stats dan /shap yang direncanakan.
    """
    admin = _expected_api_key()
    reviewer = _expected_reviewer_key()
    if not admin and not reviewer:
        # Gagal tertutup: lebih baik menolak dengan 503 daripada tanpa sengaja
        # melayani API terbuka karena env var lupa diset.
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(f"Server belum dikonfigurasi: {API_KEY_ENV_VAR} dan "
                    f"{REVIEWER_API_KEY_ENV_VAR} sama-sama kosong. Setel minimal satu "
                    f"di hosting, atau di backend/.env untuk lokal."),
        )
    # Dibandingkan sebagai bytes: waktu-konstan dan aman untuk karakter non-ASCII
    # (compare_digest melempar TypeError untuk str non-ASCII). Header kosong atau
    # tidak ada menghasilkan b"" sehingga otomatis tidak cocok.
    supplied = (provided or "").strip().encode("utf-8")
    # KEDUA perbandingan selalu dijalankan — jangan diubah jadi `or` yang
    # short-circuit, supaya lama respons tidak membocorkan kunci mana yang cocok.
    is_admin = bool(admin) and secrets.compare_digest(supplied, admin.encode("utf-8"))
    is_reviewer = bool(reviewer) and secrets.compare_digest(supplied, reviewer.encode("utf-8"))
    if is_admin:
        # Kalau kedua env var diisi nilai yang sama, admin menang -> tanpa rate limit.
        return ROLE_ADMIN
    if is_reviewer:
        return ROLE_REVIEWER
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=f"Header {API_KEY_HEADER_NAME} tidak ada atau salah.",
        headers={"WWW-Authenticate": "ApiKey"},
    )


def enforce_reviewer_rate_limit(role: str = Depends(require_api_key)) -> str:
    """Dependency: batasi laju permintaan kunci reviewer. Kunci admin dilewati.

    Jendela geser sederhana di memori. Dipasang lewat ``PROTECTED_RATE_LIMITED``
    pada endpoint yang benar-benar menjalankan inferensi. ``require_api_key``
    di-cache FastAPI per permintaan, jadi memakainya di sini tidak membuat
    pemeriksaan kunci berjalan dua kali.
    """
    if role != ROLE_REVIEWER:
        return role
    limit = _reviewer_rate_limit()
    if limit <= 0:                      # sengaja dimatikan lewat env var
        return role
    now = time.monotonic()
    cutoff = now - REVIEWER_RATE_WINDOW_SECONDS
    with _rate_lock:
        bucket = _RATE_BUCKETS.setdefault(role, deque())
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if len(bucket) >= limit:
            retry_after = max(1, int(bucket[0] + REVIEWER_RATE_WINDOW_SECONDS - now) + 1)
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=(f"Batas {limit} permintaan per "
                        f"{int(REVIEWER_RATE_WINDOW_SECONDS)} detik untuk kunci reviewer "
                        f"terlampaui. Coba lagi dalam {retry_after} detik."),
                headers={"Retry-After": str(retry_after)},
            )
        bucket.append(now)
    return role


# Dipakai di dekorator setiap endpoint terproteksi: dependencies=PROTECTED
PROTECTED = [Depends(require_api_key)]

# Untuk endpoint yang menjalankan inferensi: auth + rate limit khusus reviewer.
# PROTECTED tetap disertakan supaya konvensi "cari PROTECTED untuk tahu endpoint
# ini dijaga" tetap berlaku saat membaca cepat.
PROTECTED_RATE_LIMITED = PROTECTED + [Depends(enforce_reviewer_rate_limit)]


# --------------------------------------------------------------------------- #
# Skema
# --------------------------------------------------------------------------- #
class SampleSummary(BaseModel):
    """Baris ringkas untuk daftar di aplikasi."""

    id: int = Field(..., description="Indeks baris pada data uji")
    location: Optional[str] = None
    interval_start: Optional[str] = None
    true_label: Optional[str] = None


class SampleListResponse(BaseModel):
    total: int = Field(..., description="Jumlah sample setelah filter")
    count: int = Field(..., description="Jumlah sample yang dikembalikan")
    samples: List[SampleSummary]


class SampleDetail(BaseModel):
    """Detail lengkap satu sample, termasuk 46 nilai fitur mentah."""

    id: int
    location: Optional[str] = None
    episode_id: Optional[str] = None
    interval_start: Optional[str] = None
    true_label: Optional[str] = None
    true_label_encoded: Optional[int] = None
    features: Dict[str, float]


class PredictRequest(BaseModel):
    """Kirim salah satu: sample_id ATAU features (46 pasang nama:nilai)."""

    sample_id: Optional[int] = Field(None, description="Indeks sample data uji")
    features: Optional[Dict[str, float]] = Field(
        None, description="Nilai fitur mentah, kunci sesuai feature_columns.json")

    @model_validator(mode="after")
    def _exactly_one(self) -> "PredictRequest":
        if (self.sample_id is None) == (self.features is None):
            raise ValueError("kirim tepat satu dari 'sample_id' atau 'features'")
        return self


class PredictResponse(BaseModel):
    predicted_label: str
    predicted_index: int
    probabilities: Dict[str, float]
    source: str = Field(..., description="'sample_id' atau 'features'")
    sample_id: Optional[int] = None
    interval_start: Optional[str] = Field(
        None, description="Waktu mulai interval yang fiturnya dipakai (t)")
    observed_label: Optional[str] = Field(
        None, description="Kelas kepadatan interval t itu sendiri — BUKAN ground truth prediksi")
    target_sample_id: Optional[int] = Field(
        None, description="Indeks interval t+1 dalam episode yang sama; null di interval terakhir")
    target_interval_start: Optional[str] = None
    target_label: Optional[str] = Field(
        None, description="Ground truth prediksi = kelas kepadatan interval t+1")
    target_gap_min: Optional[float] = Field(
        None, description="Jarak nyata t -> t+1 dalam menit; 5 di 80,1% baris, bisa sampai 60")
    true_label: Optional[str] = Field(
        None, description="Alias eksplisit dari target_label, untuk klien lama")
    correct: Optional[bool] = Field(
        None, description="predicted_label == target_label; null kalau tidak ada target")
    in_evaluation_window: Optional[bool] = Field(
        None, description="True kalau baris ini salah satu dari 267 sequence yang dievaluasi Phase 6")
    ignored_features: List[str] = Field(default_factory=list)


class LocationClassCounts(BaseModel):
    """Hitungan per kelas untuk satu lokasi kamera."""

    location: str
    n_intervals: int
    counts: Dict[str, int]


class StatsCountsResponse(BaseModel):
    """Total per kelas kendaraan, plus rincian per lokasi."""

    location: Optional[str] = Field(
        None, description="Lokasi yang difilter; null berarti seluruh lokasi")
    n_intervals: int = Field(..., description="Jumlah interval yang diagregasi")
    classes: List[str] = Field(..., description="Urutan kelas yang dilaporkan")
    counts: Dict[str, int] = Field(..., description="Total per kelas setelah filter")
    per_location: List[LocationClassCounts] = Field(
        default_factory=list,
        description="Rincian per lokasi. Kalau difilter, berisi tepat satu entri.")


class TrendPoint(BaseModel):
    """Satu titik waktu pada tren per kelas."""

    interval_start: Optional[str] = None
    episode_id: Optional[str] = Field(
        None, description="Untuk memutus garis grafik di batas episode, bukan menyambungnya")
    counts: Dict[str, int]


class StatsTrendResponse(BaseModel):
    location: str
    n_points: int
    classes: List[str]
    points: List[TrendPoint]


class ShapFeature(BaseModel):
    feature: str
    importance_pct: float


class ShapTopFeaturesResponse(BaseModel):
    top_features: List[ShapFeature]
    traffic_signal_pct: float
    bookkeeping_pct: float
    note: str

# --------------------------------------------------------------------------- #
# Utilitas internal
# --------------------------------------------------------------------------- #
def _sklearn_version() -> Optional[str]:
    """Versi scikit-learn yang benar-benar dipakai proses ini, kalau sudah diimpor.

    Dibaca dari ``sys.modules``, bukan lewat ``import sklearn``, supaya
    ``GET /health`` yang terbuka tanpa kunci tidak pernah memicu impor berat
    sendiri. ``joblib.load()`` menarik sklearn saat model dimuat, jadi begitu
    ``model_loaded`` bernilai true field ini terisi — dan justru saat itulah
    nilainya berguna, yaitu untuk memastikan server memakai versi yang sama
    dengan versi yang memicu pickle model di Kaggle.
    """
    module = sys.modules.get("sklearn")
    if module is None:
        return None
    version = getattr(module, "__version__", None)
    return str(version) if version is not None else None


def _require_model() -> Any:
    """Model siap pakai, atau 503 dengan alasan yang jelas."""
    if STATE["model"] is None:
        load_artifacts()
    if STATE["model"] is None:
        raise HTTPException(status_code=503,
                            detail=STATE["load_error"] or "Model belum dimuat.")
    return STATE["model"]


def _require_samples() -> pd.DataFrame:
    """Data uji siap pakai, atau 503."""
    if STATE["samples"] is None:
        load_artifacts()
    if STATE["samples"] is None:
        raise HTTPException(
            status_code=503,
            detail=STATE["load_error"] or "Data uji belum dimuat; pakai /predict dengan features.")
    return STATE["samples"]


def _as_str(value: Any) -> Optional[str]:
    """Nilai pandas -> str yang aman untuk JSON (NaN menjadi None)."""
    import math

    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return str(value)


def _row_label(row: pd.Series) -> Optional[str]:
    """Label sebenarnya, dari kolom teks kalau ada, kalau tidak dari kode angka."""
    if LABEL_COLUMN in row.index:
        label = _as_str(row[LABEL_COLUMN])
        if label is not None:
            return label
    if LABEL_ENCODED_COLUMN in row.index:
        try:
            idx = int(row[LABEL_ENCODED_COLUMN])
            names = STATE["label_names"]
            if 0 <= idx < len(names):
                return names[idx]
        except (TypeError, ValueError):
            return None
    return None


def _target_index(df: pd.DataFrame, sid: int) -> Optional[int]:
    """Indeks baris yang jadi ground truth prediksi dari baris ``sid``.

    Model memprediksi kelas kepadatan **interval berikutnya**, jadi jawabannya
    bukan label baris ``sid`` melainkan label baris sesudahnya. Data uji sudah
    di-``reset_index`` dan terverifikasi urut: kedelapan episode menempati blok
    baris yang kontigu, ``pos_in_episode`` selalu naik tepat 1, dan
    ``interval_start`` selalu bertambah. Kandidatnya karena itu selalu
    ``sid + 1`` — tapi hanya sah kalau ``episode_id``-nya sama, karena window
    Phase 6 tidak pernah melompati batas episode.

    Mengembalikan ``None`` untuk interval terakhir setiap episode (8 baris dari
    314): baris-baris itu memang tidak punya ground truth, dan memaksakan satu
    akan mengambil label episode lain.

    Catatan yang jangan dihapus: ``pos_in_episode + 1`` berarti interval
    **terekam** berikutnya, bukan selalu 5 menit kemudian — bin 5 menit yang
    kosong tidak muncul sebagai baris. Di 267 baris yang dievaluasi, 214 (80,1%)
    berjarak tepat 5 menit dan sisanya sampai 60 menit. Karena itu
    ``target_gap_min`` ikut dikembalikan, supaya horizon nyata tiap prediksi
    terlihat dan tidak perlu diasumsikan.
    """
    nxt = sid + 1
    if nxt >= len(df):
        return None
    if EPISODE_COLUMN in df.columns:
        if _as_str(df.iloc[sid][EPISODE_COLUMN]) != _as_str(df.iloc[nxt][EPISODE_COLUMN]):
            return None
    return nxt


def _gap_minutes(df: pd.DataFrame, sid: int, target: int) -> Optional[float]:
    """Jarak waktu nyata ke interval target, dalam menit. None kalau tak terbaca."""
    import pandas as pd

    if INTERVAL_START_COLUMN not in df.columns:
        return None
    try:
        a = pd.to_datetime(df.iloc[sid][INTERVAL_START_COLUMN])
        b = pd.to_datetime(df.iloc[target][INTERVAL_START_COLUMN])
        return round((b - a).total_seconds() / 60.0, 1)
    except Exception:  # noqa: BLE001
        return None


def _in_evaluation_window(df: pd.DataFrame, sid: int, has_target: bool) -> Optional[bool]:
    """Apakah baris ini salah satu dari 267 sequence yang dievaluasi di Phase 6.

    Aplikasi menyajikan seluruh 314 interval uji, sedangkan perbandingan model di
    naskah hanya memakai 267 di antaranya — sisanya belum genap satu window 6
    interval atau tidak punya target. Model tidak pernah dilatih pada baris tanpa
    riwayat penuh, dan di 39 baris ``pos_in_episode < 5`` yang punya target
    akurasinya memang lebih rendah (0,564 vs 0,730). Field ini membuat perbedaan
    itu terbaca klien, bukan tersembunyi.
    """
    if POS_IN_EPISODE_COLUMN not in df.columns:
        return None
    try:
        pos = int(df.iloc[sid][POS_IN_EPISODE_COLUMN])
    except (TypeError, ValueError):
        return None
    return bool(has_target and pos >= EVAL_MIN_POS_IN_EPISODE)


def _subset_by_location(df: pd.DataFrame, location: Optional[str]) -> pd.DataFrame:
    """Filter data uji per lokasi, dengan pola error yang sama di semua endpoint.

    Diekstrak dari ``list_samples()`` supaya `/samples`, `/stats/counts` dan
    `/stats/trend` memberi 422/404 yang identik — termasuk daftar
    ``available_locations``, yang jadi satu-satunya cara klien tahu ejaan lokasi
    yang benar (nilai aslinya memuat spasi, mis. ``"Roja - Autoosta"``).
    """
    if location is None:
        return df
    if "location" not in df.columns:
        raise HTTPException(status_code=422, detail="Data uji tidak punya kolom 'location'.")
    subset = df[df["location"].astype(str) == location]
    if subset.empty:
        available = sorted(str(v) for v in df["location"].dropna().unique())
        raise HTTPException(
            status_code=404,
            detail={"error": f"Tidak ada sample untuk lokasi '{location}'",
                    "available_locations": available})
    return subset


def _require_class_columns(df: pd.DataFrame) -> None:
    """422 kalau data uji tidak memuat keenam kolom kelas."""
    missing = [c for c in CLASS_COLUMNS if c not in df.columns]
    if missing:
        raise HTTPException(
            status_code=422,
            detail={"error": "kolom kelas kendaraan tidak lengkap di data uji",
                    "missing": missing})


def _to_count(value: Any) -> int:
    """Nilai pandas -> hitungan bulat. NaN / non-numerik menjadi 0."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0
    if number != number:            # NaN
        return 0
    return int(round(number))


def _class_counts(rows: pd.DataFrame) -> Dict[str, int]:
    """Jumlah per kelas untuk sekumpulan interval."""
    return {name: _to_count(rows[name].sum()) if name in rows.columns else 0
            for name in CLASS_COLUMNS}


def _row_class_counts(row: pd.Series) -> Dict[str, int]:
    """Jumlah per kelas untuk satu interval."""
    return {name: _to_count(row.get(name)) for name in CLASS_COLUMNS}


def _feature_vector(values: Dict[str, float]) -> np.ndarray:
    """Susun vektor fitur mengikuti urutan feature_columns.json.

    Fitur yang kurang -> 422. Nilai non-numerik -> 422. Kunci asing diabaikan dan
    dilaporkan lewat 'ignored_features'.
    """
    import numpy as np

    columns = STATE["feature_columns"]
    missing = [c for c in columns if c not in values]
    if missing:
        raise HTTPException(
            status_code=422,
            detail={"error": "fitur tidak lengkap",
                    "n_missing": len(missing),
                    "missing": missing[:20],
                    "n_expected": len(columns)},
        )
    row, bad = [], []
    for name in columns:
        try:
            row.append(float(values[name]))
        except (TypeError, ValueError):
            bad.append(name)
    if bad:
        raise HTTPException(status_code=422,
                            detail={"error": "nilai fitur bukan angka", "features": bad[:20]})
    vector = np.asarray(row, dtype=np.float64).reshape(1, -1)
    if not np.isfinite(vector).all():
        raise HTTPException(status_code=422,
                            detail={"error": "nilai fitur memuat NaN atau inf"})
    return vector


def _predict_vector(vector: np.ndarray) -> Dict[str, Any]:
    """Prediksi satu baris. Scaler TIDAK diterapkan (model dilatih tanpa scaling)."""
    import numpy as np

    model = _require_model()
    names = STATE["label_names"]
    try:
        proba = model.predict_proba(vector)[0]
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500,
                            detail=f"Model gagal memprediksi: {type(exc).__name__}: {exc}")
    classes = [int(c) for c in getattr(model, "classes_", range(len(proba)))]
    probabilities = {
        (names[c] if 0 <= c < len(names) else f"class_{c}"): round(float(p), 6)
        for c, p in zip(classes, proba)
    }
    best_pos = int(np.argmax(proba))
    best_class = classes[best_pos]
    return {
        "predicted_index": best_class,
        "predicted_label": (names[best_class] if 0 <= best_class < len(names)
                            else f"class_{best_class}"),
        "probabilities": probabilities,
    }

# --------------------------------------------------------------------------- #
# Endpoint
# --------------------------------------------------------------------------- #
# Catatan: /health adalah SATU-SATUNYA endpoint tanpa dependencies=PROTECTED.
@app.get("/health", summary="Health check (tanpa API key)")
def health() -> Dict[str, Any]:
    """Status server dan artefak yang berhasil dimuat.

    Terbuka tanpa API key supaya health check platform hosting dan layar status
    aplikasi Flutter tetap bisa jalan. Tidak membocorkan nilai kunci — hanya
    melaporkan sudah diset atau belum.
    """
    return {
        "status": "ok",
        "model_loaded": STATE["model"] is not None,
        "samples_loaded": STATE["samples"] is not None,
        "n_samples": 0 if STATE["samples"] is None else int(len(STATE["samples"])),
        "n_features": len(STATE["feature_columns"]),
        "label_names": STATE["label_names"],
        "model_type": type(STATE["model"]).__name__ if STATE["model"] is not None else None,
        "sklearn_version": _sklearn_version(),
        "scaler_loaded_but_unused": STATE["scaler"] is not None,
        "api_key_configured": bool(_expected_api_key()),
        "reviewer_key_configured": bool(_expected_reviewer_key()),
        "reviewer_rate_limit_per_min": _reviewer_rate_limit(),
        "model_dir": STATE["model_dir"],
        "test_csv": STATE["test_csv"],
        "load_error": STATE["load_error"],
    }


@app.get("/features", response_model=List[str], summary="Urutan nama fitur",
         dependencies=PROTECTED)
def feature_names() -> List[str]:
    """Daftar 46 nama fitur dalam urutan yang diharapkan model."""
    if not STATE["feature_columns"]:
        raise HTTPException(status_code=503, detail=STATE["load_error"] or "Fitur belum dimuat.")
    return STATE["feature_columns"]


@app.get("/locations", response_model=List[str], summary="Daftar lokasi kamera",
         dependencies=PROTECTED)
def locations() -> List[str]:
    """Nilai unik kolom location pada data uji, untuk dropdown di aplikasi."""
    df = _require_samples()
    if "location" not in df.columns:
        return []
    return sorted(str(v) for v in df["location"].dropna().unique())


@app.get("/samples", response_model=SampleListResponse, summary="Daftar sample uji",
         dependencies=PROTECTED)
def list_samples(
    location: Optional[str] = Query(None, description="Filter tepat sama dengan nama lokasi"),
    limit: int = Query(20, ge=1, le=500, description="Jumlah maksimum sample"),
    offset: int = Query(0, ge=0, description="Lewati sejumlah sample pertama"),
) -> SampleListResponse:
    """Ringkasan sample (tanpa 46 fitur) supaya payload tetap kecil."""
    df = _require_samples()
    subset = _subset_by_location(df, location)

    window = subset.iloc[offset:offset + limit]
    items = [
        SampleSummary(
            id=int(idx),
            location=_as_str(row.get("location")),
            interval_start=_as_str(row.get("interval_start")),
            true_label=_row_label(row),
        )
        for idx, row in window.iterrows()
    ]
    return SampleListResponse(total=int(len(subset)), count=len(items), samples=items)


@app.get("/samples/{sample_id}", response_model=SampleDetail, summary="Detail satu sample",
         dependencies=PROTECTED)
def get_sample(sample_id: int) -> SampleDetail:
    """Seluruh 46 nilai fitur mentah (belum diskalakan) untuk satu sample."""
    # pandas diimpor lokal: di modul ini impor berat memang ditaruh di dalam
    # fungsi. Tanpa baris ini `pd.notna` di bawah melempar NameError karena
    # `import pandas as pd` hanya ada di dalam load_artifacts(). Murah, sebab
    # pandas sudah ada di sys.modules begitu data uji dimuat.
    import pandas as pd

    df = _require_samples()
    if sample_id < 0 or sample_id >= len(df):
        raise HTTPException(
            status_code=404,
            detail={"error": f"sample_id {sample_id} tidak ada",
                    "valid_range": [0, int(len(df)) - 1]})
    row = df.iloc[sample_id]
    features = {}
    for name in STATE["feature_columns"]:
        try:
            features[name] = float(row[name])
        except (TypeError, ValueError):
            features[name] = float("nan")
    return SampleDetail(
        id=int(sample_id),
        location=_as_str(row.get("location")),
        episode_id=_as_str(row.get("episode_id")),
        interval_start=_as_str(row.get("interval_start")),
        true_label=_row_label(row),
        true_label_encoded=(int(row[LABEL_ENCODED_COLUMN])
                            if LABEL_ENCODED_COLUMN in row.index
                            and pd.notna(row[LABEL_ENCODED_COLUMN]) else None),
        features=features,
    )

@app.post("/predict", response_model=PredictResponse, summary="Prediksi kepadatan",
          dependencies=PROTECTED_RATE_LIMITED)
def predict(request: PredictRequest) -> PredictResponse:
    """Prediksi dari sample uji yang sudah ada, atau dari fitur yang dikirim manual.

    Kirim ``{"sample_id": 12}`` atau ``{"features": {... 46 pasang ...}}``.

    Kalau memakai ``sample_id``, respons memuat **dua** label yang berbeda dan
    jangan sampai tertukar:

    * ``observed_label`` — kelas kepadatan interval yang fiturnya dipakai (t).
    * ``target_label`` — kelas kepadatan interval **berikutnya** (t+1), yaitu
      ground truth prediksi ini, karena model dilatih dengan
      ``target_mode='next_interval'``. ``correct`` dan ``true_label`` mengacu ke
      label ini.

    Di interval terakhir sebuah episode tidak ada t+1, jadi ``target_label``,
    ``true_label`` dan ``correct`` semuanya ``null`` — prediksinya tetap
    dikembalikan, hanya tidak bisa dinilai.
    """
    _require_model()

    if request.sample_id is not None:
        df = _require_samples()
        sid = request.sample_id
        if sid < 0 or sid >= len(df):
            raise HTTPException(
                status_code=404,
                detail={"error": f"sample_id {sid} tidak ada",
                        "valid_range": [0, int(len(df)) - 1]})
        row = df.iloc[sid]
        values = {name: row[name] for name in STATE["feature_columns"]}
        vector = _feature_vector(values)
        result = _predict_vector(vector)

        target = _target_index(df, int(sid))
        target_label = None if target is None else _row_label(df.iloc[target])
        return PredictResponse(
            source="sample_id",
            sample_id=int(sid),
            interval_start=(_as_str(row[INTERVAL_START_COLUMN])
                            if INTERVAL_START_COLUMN in row.index else None),
            observed_label=_row_label(row),
            target_sample_id=(None if target is None else int(target)),
            target_interval_start=(
                None if target is None or INTERVAL_START_COLUMN not in df.columns
                else _as_str(df.iloc[target][INTERVAL_START_COLUMN])),
            target_label=target_label,
            target_gap_min=(None if target is None else _gap_minutes(df, int(sid), target)),
            true_label=target_label,
            correct=(None if target_label is None
                     else bool(target_label == result["predicted_label"])),
            in_evaluation_window=_in_evaluation_window(df, int(sid), target is not None),
            **result,
        )

    supplied = request.features or {}
    ignored = sorted(set(supplied) - set(STATE["feature_columns"]))
    vector = _feature_vector(supplied)
    result = _predict_vector(vector)
    return PredictResponse(source="features", ignored_features=ignored, **result)


@app.get("/stats/counts", response_model=StatsCountsResponse,
         summary="Total kendaraan per kelas", dependencies=PROTECTED)
def stats_counts(
    location: Optional[str] = Query(None, description="Filter tepat sama dengan nama lokasi"),
) -> StatsCountsResponse:
    """Agregasi hitungan per kelas atas data uji yang sedang dilayani.

    Sumbernya sama dengan ``/samples``: **314 interval split test**, bukan seluruh
    2.490 interval dataset — `phase2_intervals.csv` tidak ikut di-deploy. Angka di
    sini karena itu menggambarkan split test saja, dan jangan disebut statistik
    keseluruhan dataset.

    Tanpa parameter ``location`` respons memuat total seluruh lokasi **dan**
    rincian per lokasi, supaya klien bisa membandingkan antar kamera. Dengan
    filter, ``per_location`` berisi tepat satu entri.
    """
    df = _require_samples()
    _require_class_columns(df)
    subset = _subset_by_location(df, location)

    per_location: List[LocationClassCounts] = []
    if "location" in subset.columns:
        for name, rows in subset.groupby(subset["location"].astype(str), sort=True):
            per_location.append(LocationClassCounts(
                location=str(name),
                n_intervals=int(len(rows)),
                counts=_class_counts(rows),
            ))

    return StatsCountsResponse(
        location=location,
        n_intervals=int(len(subset)),
        classes=list(CLASS_COLUMNS),
        counts=_class_counts(subset),
        per_location=per_location,
    )


@app.get("/stats/trend", response_model=StatsTrendResponse,
         summary="Tren hitungan per kelas terhadap waktu", dependencies=PROTECTED)
def stats_trend(
    location: str = Query(..., description="Wajib; ejaan tepat seperti di /locations"),
) -> StatsTrendResponse:
    """Deret waktu hitungan per kelas untuk satu lokasi, urut menaik.

    ``episode_id`` disertakan pada setiap titik supaya klien bisa **memutus** garis
    grafik di batas episode. Rekaman AVDL terputus-putus; menyambung dua episode
    yang berjarak berjam-jam menjadi satu garis kontinu akan menyesatkan, dan
    seluruh pipeline ini memang dibangun episode-aware.
    """
    df = _require_samples()
    _require_class_columns(df)
    subset = _subset_by_location(df, location)

    if "interval_start" in subset.columns:
        # interval_start berformat "YYYY-MM-DD HH:MM:SS", jadi urutan leksikografis
        # sama dengan urutan kronologis. Nilai kosong ditaruh di belakang.
        subset = subset.sort_values("interval_start", kind="stable", na_position="last")

    points = [
        TrendPoint(
            interval_start=_as_str(row.get("interval_start")),
            episode_id=_as_str(row.get("episode_id")),
            counts=_row_class_counts(row),
        )
        for _, row in subset.iterrows()
    ]
    return StatsTrendResponse(
        location=location,
        n_points=len(points),
        classes=list(CLASS_COLUMNS),
        points=points,
    )


@app.get("/shap/top-features", response_model=ShapTopFeaturesResponse,
         summary="Fitur SHAP teratas (statis)", dependencies=PROTECTED)
def shap_top_features() -> ShapTopFeaturesResponse:
    """Ringkasan SHAP yang sudah terverifikasi. Tidak menghitung apa pun.

    Tidak menyentuh model maupun data uji, jadi tetap 200 walaupun artefak gagal
    dimuat — satu-satunya endpoint terproteksi yang berperilaku begitu.
    """
    return ShapTopFeaturesResponse(
        top_features=[ShapFeature(**item) for item in SHAP_TOP_FEATURES],
        traffic_signal_pct=SHAP_TRAFFIC_SIGNAL_PCT,
        bookkeeping_pct=SHAP_BOOKKEEPING_PCT,
        note=SHAP_NOTE,
    )


@app.get("/", summary="Ringkasan API", dependencies=PROTECTED)
def root() -> Dict[str, Any]:
    """Daftar endpoint, supaya pembukaan root tidak menghasilkan 404."""
    return {
        "service": "AVDL Traffic Density API",
        "docs": "/docs",
        "endpoints": ["/health", "/features", "/locations", "/samples",
                      "/samples/{sample_id}", "/predict", "/stats/counts",
                      "/stats/trend", "/shap/top-features"],
        "auth": (f"Semua endpoint kecuali GET /health butuh header "
                 f"{API_KEY_HEADER_NAME}. Dua kunci berlaku: {API_KEY_ENV_VAR} "
                 f"(admin, tanpa rate limit) dan {REVIEWER_API_KEY_ENV_VAR} "
                 f"(reviewer, POST /predict dibatasi lajunya)."),
        "note": "Fitur dikirim tanpa scaling; Random Forest dilatih pada nilai mentah.",
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
