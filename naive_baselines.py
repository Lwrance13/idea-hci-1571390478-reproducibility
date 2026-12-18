"""Baseline naif untuk tugas t+1: persistence, majority, stratified, prior.

Reviewer akan menanyakan ini lebih dulu: 0.7223 macro-F1 itu bagus dibanding apa?
Tanpa baseline persistence (ulangi kelas interval t untuk t+1) angka itu tidak
bisa ditafsirkan. Dijalankan pada 267 sekuens uji yang SAMA dengan Tabel 4,
memakai windowing identik dengan rf_ablation.py, lalu diuji McNemar melawan RF.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

WINDOW, SEEDS = 6, [42, 123, 7, 2024, 999]
FEAT = json.loads(Path("backend/phase6_best_model/feature_columns.json").read_text())
NAMES = ["low", "medium", "high"]


def muat(split):
    df = pd.read_csv(f"artifacts/phase5_{split}_labeled.csv")
    return df.sort_values(["episode_id", "interval_start"]).reset_index(drop=True)


def jendela(df):
    """Kembalikan fitur interval t, label t+1, dan label t (untuk persistence)."""
    X1, y_next, y_prev = [], [], []
    for _, ep in df.groupby("episode_id", sort=False):
        M = ep[FEAT].to_numpy(dtype=np.float32)
        lab = ep["density_label_encoded"].to_numpy(dtype=np.int64)
        for i in range(WINDOW, len(ep)):
            X1.append(M[i - 1])
            y_next.append(lab[i])
            y_prev.append(lab[i - 1])       # kelas interval terakhir yang diamati
    return np.array(X1), np.array(y_next), np.array(y_prev)


def lapor(nama, y, p):
    f1 = f1_score(y, p, average="macro")
    acc = accuracy_score(y, p)
    per = f1_score(y, p, average=None, labels=[0, 1, 2], zero_division=0)
    print(f"   {nama:<34} macro-F1 {f1:.4f}   acc {acc:.4f}   "
          f"per-kelas {per[0]:.3f} / {per[1]:.3f} / {per[2]:.3f}")
    return f1, acc


print("=" * 78, "\n1. WINDOWING (harus 1,734 / 114 / 267)\n", "=" * 78, sep="")
W = {s: jendela(muat(s)) for s in ("train", "val", "test")}
for s, n in (("train", 1734), ("val", 114), ("test", 267)):
    got = len(W[s][1])
    print(f"   {s:<6} {got:>5}   {'OK' if got == n else 'GAGAL harus ' + str(n)}")
assert all(len(W[s][1]) == n for s, n in (("train", 1734), ("val", 114), ("test", 267)))

Xtr, ytr, _ = W["train"]
Xte, yte, yprev = W["test"]

print("\n" + "=" * 78, "\n2. BASELINE NAIF pada 267 sekuens uji\n", "=" * 78, sep="")
lapor("Persistence (kelas t -> t+1)", yte, yprev)

maj = np.bincount(ytr, minlength=3).argmax()
lapor(f"Majority train ({NAMES[maj]})", yte, np.full_like(yte, maj))

prior = np.bincount(ytr, minlength=3) / len(ytr)
rng = np.random.default_rng(42)
strat = [f1_score(yte, rng.choice(3, size=len(yte), p=prior), average="macro")
         for _ in range(1000)]
print(f"   {'Stratified acak (1000x, prior train)':<34} macro-F1 "
      f"{np.mean(strat):.4f} \u00b1 {np.std(strat, ddof=1):.4f}")

print("\n" + "=" * 78, "\n3. RF-1 (harus mereproduksi 0.7223 / seed42 0.7201)\n", "=" * 78, sep="")
f1s, preds42 = [], None
for sd in SEEDS:
    m = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, max_depth=None,
                               class_weight="balanced", random_state=sd, n_jobs=-1)
    m.fit(Xtr, ytr)
    p = m.predict(Xte)
    if sd == 42:
        preds42 = p
    f1s.append(f1_score(yte, p, average="macro"))
f1s = np.array(f1s)
print(f"   RF-1 macro-F1 {f1s.mean():.4f} \u00b1 {f1s.std(ddof=1):.4f}   seed42 {f1s[0]:.4f}")
assert abs(f1s.mean() - 0.7223) < 0.005 and abs(f1s[0] - 0.7201) < 0.005, "RF-1 tidak reproduksi"
print("   OK - angka beku tereproduksi, baseline di atas sah dibandingkan")

print("\n" + "=" * 78, "\n4. McNEMAR: RF seed-42 vs persistence (267 pasangan)\n", "=" * 78, sep="")
rf_ok, pe_ok = preds42 == yte, yprev == yte
b = int((rf_ok & ~pe_ok).sum())      # RF benar, persistence salah
c = int((~rf_ok & pe_ok).sum())      # persistence benar, RF salah
print(f"   keduanya benar {int((rf_ok & pe_ok).sum()):>4}   keduanya salah "
      f"{int((~rf_ok & ~pe_ok).sum()):>4}")
print(f"   hanya RF benar {b:>4}   hanya persistence benar {c:>4}")
try:
    from scipy.stats import binomtest
    p = binomtest(min(b, c), b + c, 0.5).pvalue
    print(f"   McNemar eksak (binomial dua sisi): p = {p:.3g}")
except ImportError:
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    print(f"   McNemar chi2 dengan koreksi kontinuitas = {chi2:.3f}, df=1")

print("\n   Rincian per kelas, persistence:")
print(classification_report(yte, yprev, labels=[0, 1, 2], target_names=NAMES,
                            digits=3, zero_division=0))
