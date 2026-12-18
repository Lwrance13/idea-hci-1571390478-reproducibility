"""Bootstrap CI berpasangan RF vs persistence, dan verifikasi korelasi density_score.

Melengkapi naive_baselines.py: selisih 0.0101 macro-F1 itu perlu selang kepercayaan,
bukan hanya uji McNemar. Bootstrap pada 267 sekuens uji, berpasangan (indeks sama).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
WINDOW = 6
FEAT = json.loads(Path("backend/phase6_best_model/feature_columns.json").read_text())


def muat(split):
    return (pd.read_csv(f"artifacts/phase5_{split}_labeled.csv")
            .sort_values(["episode_id", "interval_start"]).reset_index(drop=True))


def jendela(df):
    X, yn, yp = [], [], []
    for _, ep in df.groupby("episode_id", sort=False):
        M = ep[FEAT].to_numpy(dtype=np.float32)
        lab = ep["density_label_encoded"].to_numpy(dtype=np.int64)
        for i in range(WINDOW, len(ep)):
            X.append(M[i - 1])
            yn.append(lab[i])
            yp.append(lab[i - 1])
    return np.array(X), np.array(yn), np.array(yp)


Xtr, ytr, _ = jendela(muat("train"))
Xte, yte, yprev = jendela(muat("test"))
m = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, max_depth=None,
                           class_weight="balanced", random_state=42, n_jobs=-1).fit(Xtr, ytr)
rf = m.predict(Xte)
assert abs(f1_score(yte, rf, average="macro") - 0.7201) < 0.005, "RF seed-42 tidak reproduksi"

rng = np.random.default_rng(42)
B = 10000
d_rf, d_pe, d_diff = [], [], []
for _ in range(B):
    idx = rng.integers(0, len(yte), len(yte))
    if len(np.unique(yte[idx])) < 3:
        continue
    a = f1_score(yte[idx], rf[idx], average="macro")
    b = f1_score(yte[idx], yprev[idx], average="macro")
    d_rf.append(a)
    d_pe.append(b)
    d_diff.append(a - b)
d_rf, d_pe, d_diff = map(np.array, (d_rf, d_pe, d_diff))


def ci(v):
    return np.percentile(v, 2.5), np.percentile(v, 97.5)


print("=" * 78)
print(f"BOOTSTRAP BERPASANGAN, {len(d_rf)} resample sah dari {B}")
print("=" * 78)
print(f"   RF seed-42   macro-F1 {f1_score(yte, rf, average='macro'):.4f}  "
      f"95% CI [{ci(d_rf)[0]:.4f}, {ci(d_rf)[1]:.4f}]")
print(f"   Persistence  macro-F1 {f1_score(yte, yprev, average='macro'):.4f}  "
      f"95% CI [{ci(d_pe)[0]:.4f}, {ci(d_pe)[1]:.4f}]")
lo, hi = ci(d_diff)
print(f"   Selisih      {d_diff.mean():+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  "
      f"-> {'TIDAK signifikan (CI memuat 0)' if lo < 0 < hi else 'signifikan'}")
print(f"   P(RF > persistence) = {(d_diff > 0).mean():.3f}")

print("\n" + "=" * 78)
print("KORELASI density_score PADA SPLIT UJI (klaim Section 4.3)")
print("=" * 78)
te = muat("test")
for c, klaim in (("total_count", 0.94), ("Vehicles", 0.915), ("Trucks", 0.582)):
    r = te["density_score"].corr(te[c])
    print(f"   density_score vs {c:<12} r = {r:.4f}   klaim naskah {klaim}   "
          f"{'OK' if abs(r - klaim) < 0.006 else 'TIDAK COCOK'}")

print("\n" + "=" * 78)
print("PERSISTENCE PER LOKASI (267 sekuens)")
print("=" * 78)
loc = []
for _, ep in muat("test").groupby("episode_id", sort=False):
    lk = ep["location"].to_numpy()
    loc += [lk[i] for i in range(WINDOW, len(ep))]
loc = np.array(loc)
for L in pd.unique(loc):
    k = loc == L
    print(f"   {L:<16} n={k.sum():>4}  persistence {f1_score(yte[k], yprev[k], average='macro'):.4f}"
          f"   RF {f1_score(yte[k], rf[k], average='macro'):.4f}")
