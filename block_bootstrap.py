"""Episode-block bootstrap: does the RF-vs-persistence interval survive dependence?

The i.i.d. bootstrap of bootstrap_ci.py resamples the 267 test sequences individually,
but stride-1 windows share five of their six intervals, so those sequences are not
independent draws. This script repeats the interval with whole episodes as the resampling
unit, which respects the dependence, and reports the design effect between the two.

Re-analysis only: no model is retrained beyond reproducing the frozen seed-42 fit.
Run with backend/.venv.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
WINDOW, B = 6, 10000
FEAT = json.loads(Path("backend/phase6_best_model/feature_columns.json").read_text())


def load(split):
    return (pd.read_csv(f"artifacts/phase5_{split}_labeled.csv")
            .sort_values(["episode_id", "interval_start"]).reset_index(drop=True))


def window(df):
    X, y, prev, epi = [], [], [], []
    for name, ep in df.groupby("episode_id", sort=False):
        M = ep[FEAT].to_numpy(dtype=np.float32)
        lab = ep["density_label_encoded"].to_numpy(dtype=np.int64)
        for i in range(WINDOW, len(ep)):
            X.append(M[i - 1])
            y.append(lab[i])
            prev.append(lab[i - 1])
            epi.append(name)
    return np.array(X), np.array(y), np.array(prev), np.array(epi)


Xtr, ytr, _, _ = window(load("train"))
Xte, yte, yprev, epi = window(load("test"))
model = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, max_depth=None,
                               class_weight="balanced", random_state=42, n_jobs=-1).fit(Xtr, ytr)
rf = model.predict(Xte)
point_rf = f1_score(yte, rf, average="macro")
assert abs(point_rf - 0.7201) < 0.005, f"RF seed-42 tidak reproduksi: {point_rf:.4f}"
point_pe = f1_score(yte, yprev, average="macro")
print(f"gerbang lulus: RF {point_rf:.4f}, persistence {point_pe:.4f}, "
      f"selisih {point_rf - point_pe:+.4f}")

blocks = [np.flatnonzero(epi == e) for e in pd.unique(epi)]
sizes = sorted(len(b) for b in blocks)
print(f"{len(yte)} sekuens uji dalam {len(blocks)} episode; "
      f"ukuran blok {sizes[0]}-{sizes[-1]}, median {int(np.median(sizes))}")


def resample(rng, unit):
    if unit == "sequence":
        return rng.integers(0, len(yte), len(yte))
    picked = rng.integers(0, len(blocks), len(blocks))
    return np.concatenate([blocks[i] for i in picked])


results = {}
for unit in ("sequence", "episode"):
    rng = np.random.default_rng(42)
    diff = []
    for _ in range(B):
        idx = resample(rng, unit)
        if len(np.unique(yte[idx])) < 3:
            continue
        diff.append(f1_score(yte[idx], rf[idx], average="macro")
                    - f1_score(yte[idx], yprev[idx], average="macro"))
    diff = np.array(diff)
    lo, hi = np.percentile(diff, [2.5, 97.5])
    results[unit] = (len(diff), lo, hi, (diff > 0).mean(), diff.std(ddof=1))
    print(f"\n[{unit:>8} sebagai unit]  {len(diff)} resample sah dari {B}")
    print(f"   selisih RF - persistence  95% CI [{lo:+.4f}, {hi:+.4f}]   lebar {hi - lo:.4f}")
    print(f"   P(RF > persistence) = {(diff > 0).mean():.3f}   SE {diff.std(ddof=1):.4f}")
    print(f"   -> {'TIDAK signifikan (CI memuat 0)' if lo < 0 < hi else 'signifikan'}")

deff = (results["episode"][4] / results["sequence"][4]) ** 2
print(f"\ndesign effect (var episode / var sekuens) = {deff:.2f}")
print(f"effective sample size = {len(yte)} / {deff:.2f} = {len(yte) / deff:.0f} sekuens")

pd.DataFrame([{"unit": u, "n_resamples": v[0], "ci_low": v[1], "ci_high": v[2],
               "p_rf_better": v[3], "se": v[4]} for u, v in results.items()]
             ).to_csv("artifacts/block_bootstrap.csv", index=False)
print("\nditulis artifacts/block_bootstrap.csv")
