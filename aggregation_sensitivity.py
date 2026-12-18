"""Uji sensitivitas agregasi: menjumlahkan vs merata-ratakan rekaman serentak.

Geometri garis (rasio sebaran/panjang 0.007-0.09 di lima dari enam lokasi) menunjukkan
rekaman serentak adalah garis nyaris berimpit, bukan lajur berbeda. Kalau begitu,
menjumlahkan menghitung kendaraan yang sama berkali-kali dan density_score ikut naik
bersama jumlah anotasi.

Skrip ini membangun ulang seluruh vektor fitur dari phase2 di bawah dua aturan agregasi,
memverifikasi jalur JUMLAH mereproduksi angka beku, lalu melaporkan apakah kesimpulan
utama (RF vs persistence vs model sekuens) bertahan di bawah RATA-RATA.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

WINDOW, SEEDS, PCTL = 6, [42, 123, 7, 2024, 999], (33, 67)
KLS = ["Vehicles", "Trucks", "Pedestrians", "Bicycles", "Motorcycles", "Scooters"]
PCE = {"Vehicles": 1.0, "Trucks": 2.0, "Motorcycles": 0.5, "Scooters": 0.4}
FEAT = json.loads(Path("backend/phase6_best_model/feature_columns.json").read_text())
RF_PARAMS = dict(n_estimators=300, min_samples_leaf=2, max_depth=None,
                 class_weight="balanced", n_jobs=-1)
LOK = ["Gaitenis", "Mapuche", "Preili", "RojaAutoosta", "RojaMaxima", "VK"]


def bangun(agregasi):
    """Bangun ulang 46 fitur dari phase2 + phase3 di bawah aturan agregasi tertentu."""
    iv = pd.read_csv("artifacts/phase2_intervals.csv")
    ep = pd.read_csv("artifacts/phase3_episode_summary.csv")
    ep = ep[ep.passes_filter]

    iv["interval_start"] = pd.to_datetime(iv.interval_start)
    ep["start_time"] = pd.to_datetime(ep.start_time)
    ep["end_time"] = pd.to_datetime(ep.end_time)

    # petakan tiap interval ke episode yang lolos filter
    baris = []
    for _, e in ep.iterrows():
        m = ((iv.location == e.location) & (iv.interval_start >= e.start_time)
             & (iv.interval_start <= e.end_time))
        sub = iv[m].copy()
        sub["episode_id"] = e.episode_id
        sub["split"] = e.split
        baris.append(sub)
    df = pd.concat(baris, ignore_index=True)
    df = df.sort_values(["episode_id", "interval_start"]).reset_index(drop=True)

    if agregasi == "mean":
        for c in KLS:
            df[c] = df[c] / df.n_source_files

    df["total_count"] = df[KLS].sum(axis=1)
    df["density_score"] = sum(w * df[c] for c, w in PCE.items())
    den = df.total_count.replace(0, np.nan)
    for c in KLS:
        df[f"{c}_ratio"] = (df[c] / den).fillna(0.0)

    t = df.interval_start
    df["hour_of_day"] = t.dt.hour
    df["day_of_week"] = t.dt.dayofweek
    df["is_weekend"] = (df.day_of_week >= 5).astype(int)
    df["minute_of_day"] = t.dt.hour * 60 + t.dt.minute
    df["hour_sin"] = np.sin(2 * np.pi * df.minute_of_day / 1440)
    df["hour_cos"] = np.cos(2 * np.pi * df.minute_of_day / 1440)
    df["dow_sin"] = np.sin(2 * np.pi * df.day_of_week / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df.day_of_week / 7)

    kunci = df.location.str.replace(" ", "", regex=False).str.replace("-", "", regex=False)
    for L in LOK:
        df[f"location_{L}"] = (kunci == L).astype(int)

    grp = df.groupby("episode_id", sort=False)
    df["pos_in_episode"] = grp.cumcount().astype(np.int32)
    gap = grp.interval_start.diff().dt.total_seconds() / 60.0
    df["lag1_is_contiguous"] = (gap == 5).astype(np.int8)
    df["gap_to_prev_min"] = gap.fillna(0.0)
    for k in (1, 2, 3):
        for src in ("total_count", "Vehicles"):
            df[f"{src}_lag{k}"] = grp[src].shift(k).fillna(0.0)
        df[f"has_lag{k}"] = (df.pos_in_episode >= k).astype(np.int8)
    rm = grp.total_count.transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    rs = grp.total_count.transform(lambda s: s.shift(1).rolling(3, min_periods=2).std())
    df["total_count_roll3_mean"] = rm.fillna(0.0)
    df["total_count_roll3_std"] = rs.fillna(0.0)
    df["has_roll3"] = (df.pos_in_episode >= 3).astype(np.int8)

    tr = df.split == "train"
    lo, hi = np.percentile(df.loc[tr, "density_score"], PCTL)
    df["y"] = np.where(df.density_score <= lo, 0,
                       np.where(df.density_score <= hi, 1, 2)).astype(np.int64)
    return df, lo, hi


def jendela(df):
    X, yt, yp = [], [], []
    for _, e in df.groupby("episode_id", sort=False):
        M = e[FEAT].to_numpy(dtype=np.float32)
        lab = e["y"].to_numpy()
        for i in range(WINDOW, len(e)):
            X.append(M[i - 1])
            yt.append(lab[i])
            yp.append(lab[i - 1])
    return np.array(X), np.array(yt), np.array(yp)


for agregasi in ("sum", "mean"):
    df, lo, hi = bangun(agregasi)
    n = df.groupby("split").size().to_dict()
    tr, te = df[df.split == "train"], df[df.split == "test"]
    Xtr, ytr, _ = jendela(tr)
    Xte, yte, yprev = jendela(te)
    f1s = []
    for s in SEEDS:
        p = RandomForestClassifier(random_state=s, **RF_PARAMS).fit(Xtr, ytr).predict(Xte)
        f1s.append(f1_score(yte, p, average="macro"))
    f1s = np.array(f1s)
    pers = f1_score(yte, yprev, average="macro")
    maj = np.bincount(ytr, minlength=3).argmax()
    majf1 = f1_score(yte, np.full_like(yte, maj), average="macro")

    print("=" * 84)
    print(f"AGREGASI = {agregasi.upper()}")
    print("=" * 84)
    print(f"   interval {n}   sekuens latih {len(ytr)}  uji {len(yte)}")
    print(f"   ambang tertil    {lo:.4f} / {hi:.4f}")
    print(f"   kelas uji        {np.bincount(yte, minlength=3).tolist()}")
    print(f"   RF macro-F1      {f1s.mean():.4f} \u00b1 {f1s.std(ddof=1):.4f}")
    print(f"   persistence      {pers:.4f}")
    print(f"   majority         {majf1:.4f}")
    print(f"   RF - persistence {f1s.mean() - pers:+.4f}")
    if agregasi == "sum":
        ok = abs(f1s.mean() - 0.7223) < 0.01 and len(yte) == 267
        print(f"   gerbang reproduksi: {'LULUS' if ok else 'GAGAL'} "
              f"(target 0.7223 / 267 sekuens)")
    print()
