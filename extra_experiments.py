"""Tiga eksperimen tambahan untuk memperkuat naskah, semuanya dari data yang sudah ada.

A. MULTI-HORIZON       - apakah RF memisahkan diri dari persistence saat horizon memanjang?
                         Ini pertanyaan ilmiah terpenting yang belum dijawab naskah.
B. LEAVE-ONE-LOCATION  - transfer spasial, keterbatasan utama yang dinyatakan Section 5.2.
C. CV PER EPISODE      - menjawab keberatan "hanya satu split".

Semua memakai RF dengan hyperparameter identik Table 3, float32, dan ambang tertil dihitung
ulang pada porsi latih tiap lipatan (bebas kebocoran). Digerbangi reproduksi angka beku.
Keluaran: artifacts/experiment_horizon.csv, _lolo.csv, _cv.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

WINDOW, SEEDS = 6, [42, 123, 7, 2024, 999]
PCTL = (33, 67)
FEAT = json.loads(Path("backend/phase6_best_model/feature_columns.json").read_text())
RF = dict(n_estimators=300, min_samples_leaf=2, max_depth=None,
          class_weight="balanced", n_jobs=-1)


def muat_semua():
    parts = [pd.read_csv(f"artifacts/phase5_{s}_labeled.csv").assign(split=s)
             for s in ("train", "val", "test")]
    df = pd.concat(parts, ignore_index=True)
    df["interval_start"] = pd.to_datetime(df["interval_start"])
    return df.sort_values(["episode_id", "interval_start"]).reset_index(drop=True)


def relabel(df, train_mask):
    """Tertil dihitung hanya pada baris latih, lalu dibekukan (aturan Section 3.4).

    Tiap selang kelas tertutup di kanan: skor tepat di ambang masuk kelas yang lebih rendah.
    Diverifikasi terhadap density_label_encoded pada seluruh 2.324 baris.
    """
    lo, hi = np.percentile(df.loc[train_mask, "density_score"], PCTL)
    y = np.where(df["density_score"] <= lo, 0, np.where(df["density_score"] <= hi, 1, 2))
    return y.astype(np.int64), lo, hi


def jendela(df, y, horizon):
    """Jendela WINDOW interval; target = horizon langkah setelah interval terakhir teramati."""
    X, yt, yp, gap, idx = [], [], [], [], []
    for _, ep in df.groupby("episode_id", sort=False):
        pos = ep.index.to_numpy()
        M = ep[FEAT].to_numpy(dtype=np.float32)
        lab = y[pos]
        t = ep["interval_start"].to_numpy()
        for i in range(WINDOW, len(ep) - horizon + 1):
            tgt = i + horizon - 1
            X.append(M[i - 1])
            yt.append(lab[tgt])
            yp.append(lab[i - 1])
            gap.append((t[tgt] - t[i - 1]) / np.timedelta64(1, "m"))
            idx.append(pos[tgt])
    return (np.array(X), np.array(yt), np.array(yp), np.array(gap), np.array(idx))


def rf_skor(Xtr, ytr, Xte, yte, seeds=SEEDS):
    f1s, accs, pred42 = [], [], None
    for sd in seeds:
        m = RandomForestClassifier(random_state=sd, **RF).fit(Xtr, ytr)
        p = m.predict(Xte)
        if sd == seeds[0]:
            pred42 = p
        f1s.append(f1_score(yte, p, average="macro"))
        accs.append(accuracy_score(yte, p))
    return np.array(f1s), np.array(accs), pred42


def mcnemar(y, a, b):
    ok_a, ok_b = a == y, b == y
    n01 = int((ok_a & ~ok_b).sum())
    n10 = int((~ok_a & ok_b).sum())
    if n01 + n10 == 0:
        return n01, n10, 1.0
    from scipy.stats import binomtest
    return n01, n10, binomtest(min(n01, n10), n01 + n10, 0.5).pvalue


DF = muat_semua()
IS_TRAIN = DF["split"] == "train"
Y, LO, HI = relabel(DF, IS_TRAIN)
print(f"ambang tertil dari split latih: {LO} / {HI}  (beku: 2.5 / 12.0)")
assert (LO, HI) == (2.5, 12.0), "ambang tidak cocok dengan phase5_thresholds.json"

# ---------------------------------------------------------------- gerbang reproduksi
Xa, ya, ypa, _, idxa = jendela(DF[IS_TRAIN], Y, 1)
Xb, yb, ypb, _, idxb = jendela(DF[DF.split == "test"], Y, 1)
assert len(ya) == 1734 and len(yb) == 267, f"windowing salah: {len(ya)} / {len(yb)}"
f1s, _, _ = rf_skor(Xa, ya, Xb, yb)
print(f"gerbang RF-1: macro-F1 {f1s.mean():.4f} \u00b1 {f1s.std(ddof=1):.4f}  seed42 {f1s[0]:.4f}")
assert abs(f1s.mean() - 0.7223) < 0.005 and abs(f1s[0] - 0.7201) < 0.005
print("OK - angka beku tereproduksi\n")

# ================================================================ A. MULTI-HORIZON
print("=" * 88)
print("A. MULTI-HORIZON  (latih pada split latih, uji pada split uji, protokol asli)")
print("=" * 88)
print(f"{'h':>2} {'menit (median)':>14} {'n uji':>6} {'RF macro-F1':>18} {'persist':>9} "
      f"{'selisih':>9} {'McNemar p':>10}")
rows = []
for h in (1, 2, 3, 6):
    Xtr, ytr, _, _, _ = jendela(DF[IS_TRAIN], Y, h)
    Xte, yte, yprev, gap, _ = jendela(DF[DF.split == "test"], Y, h)
    f1s, accs, p42 = rf_skor(Xtr, ytr, Xte, yte)
    pf1 = f1_score(yte, yprev, average="macro")
    _, _, pval = mcnemar(yte, p42, yprev)
    print(f"{h:>2} {np.median(gap):>14.0f} {len(yte):>6} "
          f"{f1s.mean():>10.4f} \u00b1 {f1s.std(ddof=1):.4f} {pf1:>9.4f} "
          f"{f1s.mean() - pf1:>+9.4f} {pval:>10.3g}")
    rows.append(dict(horizon_steps=h, median_gap_min=float(np.median(gap)), n_test=len(yte),
                     rf_macro_f1=f1s.mean(), rf_std=f1s.std(ddof=1), rf_acc=accs.mean(),
                     persistence_macro_f1=pf1, delta=f1s.mean() - pf1, mcnemar_p=pval))
pd.DataFrame(rows).to_csv("artifacts/experiment_horizon.csv", index=False)

# ================================================================ B. LEAVE-ONE-LOCATION-OUT
print("\n" + "=" * 88)
print("B. LEAVE-ONE-LOCATION-OUT  (ambang dihitung ulang pada lokasi latih saja)")
print("=" * 88)
print(f"{'lokasi diuji':<18} {'n latih':>8} {'n uji':>6} {'RF macro-F1':>18} {'persist':>9} "
      f"{'selisih':>9}")
rows = []
for L in DF["location"].unique():
    te_mask = DF["location"] == L
    if te_mask.sum() < 30:
        print(f"{L:<18} dilewati (hanya {te_mask.sum()} interval)")
        continue
    y_l, lo_l, hi_l = relabel(DF, ~te_mask)
    Xtr, ytr, _, _, _ = jendela(DF[~te_mask], y_l, 1)
    Xte, yte, yprev, _, _ = jendela(DF[te_mask], y_l, 1)
    if len(yte) < 20 or len(np.unique(ytr)) < 3:
        print(f"{L:<18} dilewati ({len(yte)} sekuens uji)")
        continue
    f1s, accs, p42 = rf_skor(Xtr, ytr, Xte, yte)
    pf1 = f1_score(yte, yprev, average="macro")
    print(f"{L:<18} {len(ytr):>8} {len(yte):>6} "
          f"{f1s.mean():>10.4f} \u00b1 {f1s.std(ddof=1):.4f} {pf1:>9.4f} {f1s.mean() - pf1:>+9.4f}")
    rows.append(dict(held_out_location=L, n_train_seq=len(ytr), n_test_seq=len(yte),
                     thr_low=lo_l, thr_high=hi_l, rf_macro_f1=f1s.mean(),
                     rf_std=f1s.std(ddof=1), rf_acc=accs.mean(), persistence_macro_f1=pf1,
                     delta=f1s.mean() - pf1))
pd.DataFrame(rows).to_csv("artifacts/experiment_lolo.csv", index=False)

# ================================================================ C. CV PER EPISODE
print("\n" + "=" * 88)
print("C. VALIDASI SILANG PER EPISODE, 5 lipatan  (ambang dihitung ulang tiap lipatan)")
print("=" * 88)
eps = DF["episode_id"].unique()
rng = np.random.default_rng(42)
folds = np.array_split(rng.permutation(eps), 5)
print(f"{'lipatan':>8} {'n latih':>8} {'n uji':>6} {'RF macro-F1':>12} {'persist':>9} {'selisih':>9}")
rows = []
for k, fold in enumerate(folds, 1):
    te_mask = DF["episode_id"].isin(fold)
    y_k, lo_k, hi_k = relabel(DF, ~te_mask)
    Xtr, ytr, _, _, _ = jendela(DF[~te_mask], y_k, 1)
    Xte, yte, yprev, _, _ = jendela(DF[te_mask], y_k, 1)
    if len(yte) < 20:
        continue
    f1s, accs, _ = rf_skor(Xtr, ytr, Xte, yte, seeds=[42])
    pf1 = f1_score(yte, yprev, average="macro")
    print(f"{k:>8} {len(ytr):>8} {len(yte):>6} {f1s[0]:>12.4f} {pf1:>9.4f} {f1s[0] - pf1:>+9.4f}")
    rows.append(dict(fold=k, n_train_seq=len(ytr), n_test_seq=len(yte), thr_low=lo_k,
                     thr_high=hi_k, rf_macro_f1=f1s[0], rf_acc=accs[0],
                     persistence_macro_f1=pf1, delta=f1s[0] - pf1))
cv = pd.DataFrame(rows)
cv.to_csv("artifacts/experiment_cv.csv", index=False)
print(f"\n   RF          {cv.rf_macro_f1.mean():.4f} \u00b1 {cv.rf_macro_f1.std(ddof=1):.4f}"
      f"   [{cv.rf_macro_f1.min():.4f}-{cv.rf_macro_f1.max():.4f}]")
print(f"   Persistence {cv.persistence_macro_f1.mean():.4f} "
      f"\u00b1 {cv.persistence_macro_f1.std(ddof=1):.4f}")
print(f"   Selisih     {cv.delta.mean():+.4f} \u00b1 {cv.delta.std(ddof=1):.4f}"
      f"   RF menang di {int((cv.delta > 0).sum())}/{len(cv)} lipatan")
