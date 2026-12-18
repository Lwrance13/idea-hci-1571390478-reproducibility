"""Model sekuens dijalankan lokal menembus tiga uji generalisasi yang sama dengan RF.

Arsitektur, optimiser, early stopping, class weight, dan scaler disalin persis dari
build_notebook_B.py (Cell 5-7 dan Cell 9). Lingkungan lokal CPU berbeda dari Kaggle T4,
jadi Blok 0 melatih ulang baseline t+1 di sini dan MELAPORKAN selisihnya terhadap angka
beku; seluruh perbandingan berikutnya dibuat di dalam lingkungan yang sama sehingga tetap
sah meski nilai absolutnya bergeser.

Keluaran: artifacts/deep_local_baseline.csv, artifacts/deep_generalisation.csv
"""
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras import layers

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

WINDOW, SEEDS = 6, [42, 123, 7, 2024, 999]
PCTL = (33, 67)
EPOCHS, BATCH, PATIENCE, LR, DROPOUT = 100, 32, 10, 1e-3, 0.3
FEAT = json.loads(Path("backend/phase6_best_model/feature_columns.json").read_text())
NF = len(FEAT)
RF_PARAMS = dict(n_estimators=300, min_samples_leaf=2, max_depth=None,
                 class_weight="balanced", n_jobs=-1)
BEKU = {"CNN": 0.5748, "CNN+LSTM": 0.5809, "CNN+BiLSTM": 0.5989, "RF": 0.7223}


def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    keras.utils.set_random_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def build_cnn(shape):
    return keras.Sequential([
        layers.Input(shape=shape), layers.Conv1D(64, 3, padding="same", activation="relu"),
        layers.BatchNormalization(), layers.Conv1D(32, 3, padding="same", activation="relu"),
        layers.GlobalAveragePooling1D(), layers.Dense(32, activation="relu"),
        layers.Dropout(DROPOUT), layers.Dense(3, activation="softmax")], name="CNN1D")


def build_cnn_lstm(shape):
    return keras.Sequential([
        layers.Input(shape=shape), layers.Conv1D(64, 3, padding="same", activation="relu"),
        layers.BatchNormalization(), layers.LSTM(32),
        layers.Dense(32, activation="relu"), layers.Dropout(DROPOUT),
        layers.Dense(3, activation="softmax")], name="CNN_LSTM")


def build_cnn_bilstm(shape):
    return keras.Sequential([
        layers.Input(shape=shape), layers.Conv1D(64, 3, padding="same", activation="relu"),
        layers.BatchNormalization(), layers.Bidirectional(layers.LSTM(32)),
        layers.Dense(32, activation="relu"), layers.Dropout(DROPOUT),
        layers.Dense(3, activation="softmax")], name="CNN_BiLSTM")


ARCH = {"CNN": build_cnn, "CNN+LSTM": build_cnn_lstm, "CNN+BiLSTM": build_cnn_bilstm}


def muat():
    parts = [pd.read_csv(f"artifacts/phase5_{s}_labeled.csv").assign(split=s)
             for s in ("train", "val", "test")]
    df = pd.concat(parts, ignore_index=True)
    df["interval_start"] = pd.to_datetime(df["interval_start"])
    return df.sort_values(["episode_id", "interval_start"]).reset_index(drop=True)


def relabel(df, train_mask):
    """Setiap selang kelas tertutup di kanan; diverifikasi ke density_label_encoded."""
    lo, hi = np.percentile(df.loc[train_mask, "density_score"], PCTL)
    y = np.where(df["density_score"] <= lo, 0, np.where(df["density_score"] <= hi, 1, 2))
    return y.astype(np.int64), lo, hi


def jendela(df, y, horizon):
    """Kembalikan sekuens 6x46, vektor interval terakhir, target t+horizon, dan persistence."""
    S, V, yt, yp = [], [], [], []
    for _, ep in df.groupby("episode_id", sort=False):
        pos = ep.index.to_numpy()
        M = ep[FEAT].to_numpy(dtype=np.float32)
        lab = y[pos]
        for i in range(WINDOW, len(ep) - horizon + 1):
            tgt = i + horizon - 1
            S.append(M[i - WINDOW:i])
            V.append(M[i - 1])
            yt.append(lab[tgt])
            yp.append(lab[i - 1])
    return np.array(S), np.array(V), np.array(yt), np.array(yp)


def skala(Str, Sva, Ste):
    """StandardScaler dipasang hanya pada data latih, persis seperti Cell 3."""
    sc = StandardScaler().fit(Str.reshape(-1, NF))
    f = lambda A: sc.transform(A.reshape(-1, NF)).reshape(A.shape).astype(np.float32)
    return f(Str), (f(Sva) if len(Sva) else Sva), f(Ste)


def bobot_kelas(y):
    n = np.bincount(y, minlength=3)
    return {i: float(len(y) / (3 * max(c, 1))) for i, c in enumerate(n)}


def latih_keras(nama, Str, ytr, Sva, yva, Ste, seed):
    set_all_seeds(seed)
    m = ARCH[nama]((Str.shape[1], Str.shape[2]))
    m.compile(optimizer=keras.optimizers.Adam(learning_rate=LR),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    cb = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE,
                                        restore_best_weights=True, verbose=0)]
    h = m.fit(Str, ytr, validation_data=(Sva, yva), epochs=EPOCHS, batch_size=BATCH,
              shuffle=True, verbose=0, class_weight=bobot_kelas(ytr), callbacks=cb)
    p = np.argmax(m.predict(Ste, verbose=0), axis=1)
    keras.backend.clear_session()
    return p, len(h.history["loss"])


def rf(Vtr, ytr, Vte, seed):
    return RandomForestClassifier(random_state=seed, **RF_PARAMS).fit(Vtr, ytr).predict(Vte)


DF = muat()
IS_TR, IS_VA, IS_TE = (DF.split == s for s in ("train", "val", "test"))
Y, LO, HI = relabel(DF, IS_TR)
assert (LO, HI) == (2.5, 12.0)

# ============================================================ 0. BASELINE LOKAL t+1
print("=" * 90)
print("0. BASELINE LOKAL t+1  -  melatih ulang di CPU ini untuk mengukur pergeseran lingkungan")
print("=" * 90)
Str, Vtr, ytr, _ = jendela(DF[IS_TR], Y, 1)
Sva, Vva, yva, _ = jendela(DF[IS_VA], Y, 1)
Ste, Vte, yte, yprev = jendela(DF[IS_TE], Y, 1)
assert (len(ytr), len(yva), len(yte)) == (1734, 114, 267)
Str_s, Sva_s, Ste_s = skala(Str, Sva, Ste)

rows, t0 = [], time.time()
f1_rf = [f1_score(yte, rf(Vtr, ytr, Vte, s), average="macro") for s in SEEDS]
print(f"   {'RF':<12} {np.mean(f1_rf):.4f} \u00b1 {np.std(f1_rf, ddof=1):.4f}"
      f"   beku {BEKU['RF']:.4f}   selisih {np.mean(f1_rf) - BEKU['RF']:+.4f}")
assert abs(np.mean(f1_rf) - BEKU["RF"]) < 0.005, "RF tidak reproduksi - hentikan"
rows.append(dict(model="RF", local=np.mean(f1_rf), sd=np.std(f1_rf, ddof=1),
                 kaggle=BEKU["RF"]))

for nama in ARCH:
    f1s, eps = [], []
    for s in SEEDS:
        p, e = latih_keras(nama, Str_s, ytr, Sva_s, yva, Ste_s, s)
        f1s.append(f1_score(yte, p, average="macro"))
        eps.append(e)
    print(f"   {nama:<12} {np.mean(f1s):.4f} \u00b1 {np.std(f1s, ddof=1):.4f}"
          f"   beku {BEKU[nama]:.4f}   selisih {np.mean(f1s) - BEKU[nama]:+.4f}"
          f"   epoch {int(np.mean(eps))}")
    rows.append(dict(model=nama, local=np.mean(f1s), sd=np.std(f1s, ddof=1),
                     kaggle=BEKU[nama], mean_epochs=float(np.mean(eps))))
pd.DataFrame(rows).to_csv("artifacts/deep_local_baseline.csv", index=False)
pers = f1_score(yte, yprev, average="macro")
print(f"   {'persistence':<12} {pers:.4f}   (tanpa pelatihan)")
print(f"   waktu {time.time() - t0:.0f} s")

# ============================================================ UJI GENERALISASI
print("\n" + "=" * 90)
print("UJI GENERALISASI UNTUK MODEL SEKUENS  (lingkungan lokal, seluruh arm dilatih di sini)")
print("=" * 90)
hasil = []


def satu_evaluasi(tag, sub, tr_mask, va_mask, te_mask, y_use, horizon=1, seeds=SEEDS):
    Str, Vtr, ytr, _ = jendela(sub[tr_mask], y_use, horizon)
    Sva, Vva, yva, _ = jendela(sub[va_mask], y_use, horizon)
    Ste, Vte, yte, yprev = jendela(sub[te_mask], y_use, horizon)
    if len(yte) < 20 or len(np.unique(ytr)) < 3 or len(yva) < 10:
        print(f"   {tag:<34} dilewati (train {len(ytr)}, val {len(yva)}, test {len(yte)})")
        return
    Str_s, Sva_s, Ste_s = skala(Str, Sva, Ste)
    out = dict(evaluation=tag, n_train=len(ytr), n_test=len(yte),
               persistence=f1_score(yte, yprev, average="macro"))
    f1_rf = [f1_score(yte, rf(Vtr, ytr, Vte, s), average="macro") for s in seeds]
    out["RF"] = float(np.mean(f1_rf))
    for nama in ARCH:
        f1s = [f1_score(yte, latih_keras(nama, Str_s, ytr, Sva_s, yva, Ste_s, s)[0],
                        average="macro") for s in seeds]
        out[nama] = float(np.mean(f1s))
    hasil.append(out)
    print(f"   {tag:<34} n={out['n_test']:>5}  RF {out['RF']:.4f}  "
          f"CNN {out['CNN']:.4f}  LSTM {out['CNN+LSTM']:.4f}  "
          f"BiLSTM {out['CNN+BiLSTM']:.4f}  persist {out['persistence']:.4f}")


print("\n-- A. horizon (split kronologis asli)")
for h in (2, 3, 6):
    satu_evaluasi(f"horizon t+{h}", DF, IS_TR, IS_VA, IS_TE, Y, horizon=h, seeds=SEEDS[:3])

print("\n-- B. leave-one-location-out (val diambil 15% episode terakhir dari porsi latih)")
for L in DF["location"].unique():
    te = DF["location"] == L
    if te.sum() < 100:
        continue
    y_l, _, _ = relabel(DF, ~te)
    eps_tr = DF.loc[~te, "episode_id"].unique()
    n_va = max(1, int(round(0.15 * len(eps_tr))))
    va_eps = set(eps_tr[-n_va:])
    va = DF["episode_id"].isin(va_eps) & ~te
    satu_evaluasi(f"LOLO {L}", DF, (~te) & (~va), va, te, y_l, seeds=SEEDS[:3])

print("\n-- C. validasi silang per episode, 5 lipatan")
eps = DF["episode_id"].unique()
folds = np.array_split(np.random.default_rng(42).permutation(eps), 5)
for k, fold in enumerate(folds, 1):
    te = DF["episode_id"].isin(fold)
    y_k, _, _ = relabel(DF, ~te)
    eps_tr = DF.loc[~te, "episode_id"].unique()
    va_eps = set(eps_tr[-max(1, int(round(0.15 * len(eps_tr)))):])
    va = DF["episode_id"].isin(va_eps) & ~te
    satu_evaluasi(f"CV lipatan {k}", DF, (~te) & (~va), va, te, y_k, seeds=SEEDS[:3])

pd.DataFrame(hasil).to_csv("artifacts/deep_generalisation.csv", index=False)
print(f"\nditulis artifacts/deep_generalisation.csv  ({len(hasil)} baris)")
