"""Ablasi RF: 1 timestep vs 6 timestep vs tanpa fitur lag/rolling.

Menjawab confound yang diangkat reviewer: kelas model (pohon vs neural) saat ini
terikat dengan ukuran jendela (1 vs 6). RF-1 harus mereproduksi angka beku dulu,
kalau tidak windowing-nya salah dan sisa hasilnya tidak sah.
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
FEAT = json.loads(Path("backend/phase6_best_model/feature_columns.json").read_text())
LAGISH = [c for c in FEAT if "lag" in c.lower() or "roll" in c.lower()]
NOLAG = [c for c in FEAT if c not in LAGISH]


def muat(split):
    df = pd.read_csv(f"artifacts/phase5_{split}_labeled.csv")
    return df.sort_values(["episode_id", "interval_start"]).reset_index(drop=True)


def jendela(df):
    """Per episode: window WINDOW interval berturut-turut, target = interval berikutnya."""
    X1, X6, y, loc = [], [], [], []
    for _, ep in df.groupby("episode_id", sort=False):
        # float32 wajib: build_notebook_B.py memakainya, dan presisi menggeser ambang split.
        M = ep[FEAT].to_numpy(dtype=np.float32)
        lab = ep["density_label_encoded"].to_numpy(dtype=np.int64)
        lk = ep["location"].to_numpy()
        for i in range(WINDOW, len(ep)):
            X1.append(M[i - 1])                    # interval terakhir saja
            X6.append(M[i - WINDOW:i].ravel())     # enam timestep, diratakan
            y.append(lab[i])
            loc.append(lk[i])
    return np.array(X1), np.array(X6), np.array(y), np.array(loc)


print("=" * 74, "\n1. WINDOWING  -  harus persis 1,734 / 114 / 267\n", "=" * 74, sep="")
D = {s: muat(s) for s in ("train", "val", "test")}
W = {s: jendela(D[s]) for s in D}
HARUS = {"train": 1734, "val": 114, "test": 267}
for s in D:
    n = len(W[s][2])
    print(f"   {s:<6} interval {len(D[s]):>5}  episode {D[s].episode_id.nunique():>3}  "
          f"sekuens {n:>5}   {'OK' if n == HARUS[s] else 'GAGAL, harus ' + str(HARUS[s])}")
assert all(len(W[s][2]) == HARUS[s] for s in D), "windowing tidak cocok - berhenti"

Xtr1, Xtr6, ytr, _ = W["train"]
Xte1, Xte6, yte, loc_te = W["test"]
idx_nolag = [FEAT.index(c) for c in NOLAG]
print(f"\n   fitur lag/rolling yang dibuang ({len(LAGISH)}): {', '.join(LAGISH)}")
print(f"   RF-nolag memakai {len(NOLAG)} fitur")


def jalankan(nama, Xtr, Xte):
    f1s, accs = [], []
    for sd in SEEDS:
        m = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, max_depth=None,
                                   class_weight="balanced", random_state=sd, n_jobs=-1)
        m.fit(Xtr, ytr)
        p = m.predict(Xte)
        f1s.append(f1_score(yte, p, average="macro"))
        accs.append(accuracy_score(yte, p))
    f1s, accs = np.array(f1s), np.array(accs)
    print(f"   {nama:<10} {Xtr.shape[1]:>4} fitur   macro-F1 {f1s.mean():.4f} \u00b1 {f1s.std(ddof=1):.4f}"
          f"   [{f1s.min():.4f}-{f1s.max():.4f}]   acc {accs.mean():.4f}   seed42 {f1s[0]:.4f}")
    return {"nama": nama, "f1": f1s, "acc": accs, "n_fitur": Xtr.shape[1]}


print("\n" + "=" * 74, "\n2. RF-1 HARUS MEREPRODUKSI ANGKA BEKU\n", "=" * 74, sep="")
r1 = jalankan("RF-1", Xtr1, Xte1)
ok_mean = abs(r1["f1"].mean() - 0.7223) < 0.005
ok_s42 = abs(r1["f1"][0] - 0.7201) < 0.005
print(f"\n   mean 0.7223  -> {r1['f1'].mean():.4f}  {'COCOK' if ok_mean else 'TIDAK COCOK'}")
print(f"   seed42 0.7201-> {r1['f1'][0]:.4f}  {'COCOK' if ok_s42 else 'TIDAK COCOK'}")
if not (ok_mean and ok_s42):
    print("\n   >>> RF-1 tidak mereproduksi baseline. Hasil arm lain TIDAK SAH. Berhenti.")
    sys.exit(1)

print("\n" + "=" * 74, "\n3. ARM PEMBANDING\n", "=" * 74, sep="")
r6 = jalankan("RF-6", Xtr6, Xte6)
rn = jalankan("RF-nolag", Xtr1[:, idx_nolag], Xte1[:, idx_nolag])

print("\n" + "=" * 74, "\n4. RINGKASAN\n", "=" * 74, sep="")
print(f"   {'arm':<10}{'fitur':>7}{'macro-F1':>20}{'vs RF-1':>11}{'menang/5':>10}")
for r in (r1, r6, rn):
    d = r["f1"].mean() - r1["f1"].mean()
    menang = int((r["f1"] > r1["f1"]).sum())
    print(f"   {r['nama']:<10}{r['n_fitur']:>7}   {r['f1'].mean():.4f} \u00b1 {r['f1'].std(ddof=1):.4f}"
          f"   {d:+.4f}{menang:>10}")
print("\n   per-seed (42, 123, 7, 2024, 999):")
for r in (r1, r6, rn):
    print(f"     {r['nama']:<10} " + "  ".join(f"{v:.4f}" for v in r["f1"]))

print("\n" + "=" * 74, "\n5. RF-1 PER LOKASI (test)\n", "=" * 74, sep="")
m = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, max_depth=None,
                           class_weight="balanced", random_state=42, n_jobs=-1)
m.fit(Xtr1, ytr)
p42 = m.predict(Xte1)
print(f"   {'lokasi':<16}{'n':>5}{'akurasi':>10}{'macro-F1':>11}   kelas hadir")
NAMA_KELAS = {0: "low", 1: "medium", 2: "high"}
for lk in sorted(set(loc_te)):
    sel = loc_te == lk
    kls = sorted(set(yte[sel]))
    f1 = f1_score(yte[sel], p42[sel], average="macro") if len(kls) > 1 else float("nan")
    nama = ", ".join(NAMA_KELAS.get(int(k), str(k)) for k in kls)
    print(f"   {lk:<16}{sel.sum():>5}{accuracy_score(yte[sel], p42[sel]):>10.4f}"
          f"{f1:>11.4f}   {len(kls)} ({nama})")
print("\n   CATATAN: macro-F1 pada n kecil tidak bermakna; angka n wajib dilaporkan bersamanya.")

Path("artifacts").mkdir(exist_ok=True)
pd.DataFrame([{"arm": r["nama"], "n_features": r["n_fitur"], "seed": s,
               "macro_f1": f, "accuracy": a}
              for r in (r1, r6, rn)
              for s, f, a in zip(SEEDS, r["f1"], r["acc"])]
             ).to_csv("artifacts/rf_ablation_multiseed.csv", index=False)
pd.DataFrame([{"location": lk, "n_sequences": int((loc_te == lk).sum()),
               "accuracy": accuracy_score(yte[loc_te == lk], p42[loc_te == lk]),
               "macro_f1": (f1_score(yte[loc_te == lk], p42[loc_te == lk], average="macro")
                            if len(set(yte[loc_te == lk])) > 1 else np.nan),
               "classes_present": len(set(yte[loc_te == lk]))}
              for lk in sorted(set(loc_te))]
             ).to_csv("artifacts/rf_per_location_seed42.csv", index=False)
print("\n   artefak ditulis: artifacts/rf_ablation_multiseed.csv, rf_per_location_seed42.csv")
