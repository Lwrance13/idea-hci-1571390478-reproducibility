"""Uji McNemar berpasangan RF vs tiap model sekuens pada 267 sekuens uji.

Section 5.2 menyatakan uji ini tidak tersedia karena prediksi per-run tidak disimpan.
Dengan TensorFlow tersedia lokal, prediksi bisa dihasilkan ulang, jadi keberatan itu
dapat dihapus. Protokol identik dengan deep_local_experiments.py, seed 42.
"""
import json
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import pandas as pd
import tensorflow as tf
from scipy.stats import binomtest
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras import layers

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
WINDOW, SEED, PCTL = 6, 42, (33, 67)
FEAT = json.loads(Path("backend/phase6_best_model/feature_columns.json").read_text())
NF = len(FEAT)


def seeds(s):
    random.seed(s)
    np.random.seed(s)
    tf.random.set_seed(s)
    keras.utils.set_random_seed(s)


def head(x):
    return [layers.Dense(32, activation="relu"), layers.Dropout(0.3),
            layers.Dense(3, activation="softmax")]


ARCH = {
    "CNN-1D": lambda sh: keras.Sequential([
        layers.Input(shape=sh), layers.Conv1D(64, 3, padding="same", activation="relu"),
        layers.BatchNormalization(), layers.Conv1D(32, 3, padding="same", activation="relu"),
        layers.GlobalAveragePooling1D(), *head(None)]),
    "CNN+LSTM": lambda sh: keras.Sequential([
        layers.Input(shape=sh), layers.Conv1D(64, 3, padding="same", activation="relu"),
        layers.BatchNormalization(), layers.LSTM(32), *head(None)]),
    "CNN+BiLSTM": lambda sh: keras.Sequential([
        layers.Input(shape=sh), layers.Conv1D(64, 3, padding="same", activation="relu"),
        layers.BatchNormalization(), layers.Bidirectional(layers.LSTM(32)), *head(None)]),
}


def muat():
    p = [pd.read_csv(f"artifacts/phase5_{s}_labeled.csv").assign(split=s)
         for s in ("train", "val", "test")]
    d = pd.concat(p, ignore_index=True)
    d["interval_start"] = pd.to_datetime(d.interval_start)
    return d.sort_values(["episode_id", "interval_start"]).reset_index(drop=True)


def jendela(df, y):
    S, V, yt, yp = [], [], [], []
    for _, e in df.groupby("episode_id", sort=False):
        M = e[FEAT].to_numpy(dtype=np.float32)
        lab = y[e.index.to_numpy()]
        for i in range(WINDOW, len(e)):
            S.append(M[i - WINDOW:i])
            V.append(M[i - 1])
            yt.append(lab[i])
            yp.append(lab[i - 1])
    return np.array(S), np.array(V), np.array(yt), np.array(yp)


DF = muat()
lo, hi = np.percentile(DF.loc[DF.split == "train", "density_score"], PCTL)
Y = np.where(DF.density_score <= lo, 0, np.where(DF.density_score <= hi, 1, 2)).astype(np.int64)
Str, Vtr, ytr, _ = jendela(DF[DF.split == "train"], Y)
Sva, _, yva, _ = jendela(DF[DF.split == "val"], Y)
Ste, Vte, yte, yprev = jendela(DF[DF.split == "test"], Y)
assert (len(ytr), len(yva), len(yte)) == (1734, 114, 267)

sc = StandardScaler().fit(Str.reshape(-1, NF))
f = lambda A: sc.transform(A.reshape(-1, NF)).reshape(A.shape).astype(np.float32)
Str_s, Sva_s, Ste_s = f(Str), f(Sva), f(Ste)

rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, max_depth=None,
                            class_weight="balanced", random_state=SEED,
                            n_jobs=-1).fit(Vtr, ytr).predict(Vte)
assert abs(f1_score(yte, rf, average="macro") - 0.7201) < 0.005, "RF seed-42 tidak reproduksi"
print(f"RF seed-42 macro-F1 {f1_score(yte, rf, average='macro'):.4f}  (gerbang lulus)\n")

cw = {i: float(len(ytr) / (3 * max(c, 1)))
      for i, c in enumerate(np.bincount(ytr, minlength=3))}
print(f"{'perbandingan':<28}{'macro-F1':>10}{'hanya A':>9}{'hanya B':>9}{'McNemar p':>12}")
hasil = []
for nama, bikin in ARCH.items():
    seeds(SEED)
    m = bikin((WINDOW, NF))
    m.compile(optimizer=keras.optimizers.Adam(1e-3),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    m.fit(Str_s, ytr, validation_data=(Sva_s, yva), epochs=100, batch_size=32, shuffle=True,
          verbose=0, class_weight=cw,
          callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=10,
                                                   restore_best_weights=True)])
    p = np.argmax(m.predict(Ste_s, verbose=0), axis=1)
    keras.backend.clear_session()
    a, b = rf == yte, p == yte
    n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
    pv = binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    print(f"{'RF vs ' + nama:<28}{f1_score(yte, p, average='macro'):>10.4f}"
          f"{n01:>9}{n10:>9}{pv:>12.3g}")
    hasil.append(dict(comparison=f"RF vs {nama}", other_macro_f1=f1_score(yte, p, average="macro"),
                      only_rf_correct=n01, only_other_correct=n10, mcnemar_p=pv))

a, b = rf == yte, yprev == yte
n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
pv = binomtest(min(n01, n10), n01 + n10, 0.5).pvalue
print(f"{'RF vs persistence':<28}{f1_score(yte, yprev, average='macro'):>10.4f}"
      f"{n01:>9}{n10:>9}{pv:>12.3g}")
hasil.append(dict(comparison="RF vs persistence",
                  other_macro_f1=f1_score(yte, yprev, average="macro"),
                  only_rf_correct=n01, only_other_correct=n10, mcnemar_p=pv))
pd.DataFrame(hasil).to_csv("artifacts/mcnemar_seed42.csv", index=False)
print("\nditulis artifacts/mcnemar_seed42.csv")
