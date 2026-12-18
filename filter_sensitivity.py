"""Seberapa banyak data yang sebenarnya bisa dipakai kalau filter episode dilonggarkan.

Keterbatasan terbesar naskah adalah 35 episode / 4 lokasi / 267 sekuens uji. Filter berjalan
(durasi >= 60 menit DAN >= 5 interval) membuang 63 dari 98 episode. Skrip ini memetakan
berapa episode, interval, lokasi, dan sekuens yang tersedia pada beberapa filter alternatif,
supaya bisa dinilai apakah pelonggaran benar-benar menambah bukti atau hanya menambah noise.
Tidak mengubah apa pun; hanya menghitung.
"""
import sys

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
WINDOW = 6

ep = pd.read_csv("artifacts/phase3_episode_summary.csv")
iv = pd.read_csv("artifacts/phase2_intervals.csv")
print(f"episode terbentuk (gap 60 menit): {len(ep)}   interval: {ep.n_intervals.sum()}")
print(f"lolos filter berjalan           : {int(ep.passes_filter.sum())} episode, "
      f"{int(ep.loc[ep.passes_filter, 'n_intervals'].sum())} interval\n")

print("alasan kegagalan:")
print(ep.loc[~ep.passes_filter, "fail_reason"].value_counts().to_string(), "\n")

print("sebaran panjang episode yang GAGAL filter:")
gagal = ep[~ep.passes_filter]
print(gagal.n_intervals.value_counts().sort_index().head(12).to_string(), "\n")


def ringkas(nama, mask):
    sub = ep[mask]
    # satu sekuens butuh WINDOW interval riwayat + 1 target
    seq = (sub.n_intervals - WINDOW).clip(lower=0).sum()
    print(f"   {nama:<42} {len(sub):>3} ep  {int(sub.n_intervals.sum()):>5} int  "
          f"{sub.location.nunique()} lok  ~{int(seq):>5} sekuens")


print("=" * 84)
print("KANDIDAT FILTER  (episode -> interval -> lokasi -> perkiraan sekuens)")
print("=" * 84)
ringkas("berjalan: durasi>=60 DAN interval>=5", ep.passes_filter)
ringkas("interval >= 5 saja", ep.n_intervals >= 5)
ringkas("interval >= 7 (cukup untuk 1 sekuens)", ep.n_intervals >= 7)
ringkas("interval >= 10", ep.n_intervals >= 10)
ringkas("interval >= 12", ep.n_intervals >= 12)
ringkas("durasi >= 30 DAN interval >= 7", (ep.span_min >= 30) & (ep.n_intervals >= 7))
ringkas("tanpa filter sama sekali", ep.n_intervals >= 1)

print("\n" + "=" * 84)
print("PER LOKASI pada filter 'interval >= 7'")
print("=" * 84)
kand = ep[ep.n_intervals >= 7].copy()
kand["seq"] = (kand.n_intervals - WINDOW).clip(lower=0)
tab = kand.groupby("location").agg(episode=("episode_id", "size"),
                                   interval=("n_intervals", "sum"),
                                   sekuens=("seq", "sum"))
now = ep[ep.passes_filter].copy()
now["seq"] = (now.n_intervals - WINDOW).clip(lower=0)
tab_now = now.groupby("location").agg(ep_now=("episode_id", "size"),
                                      int_now=("n_intervals", "sum"),
                                      seq_now=("seq", "sum"))
print(tab.join(tab_now, how="outer").fillna(0).astype(int).to_string())

print("\n" + "=" * 84)
print("EPISODE YANG GAGAL TAPI PUNYA >= 7 INTERVAL  (kandidat paling berharga)")
print("=" * 84)
tambahan = ep[(~ep.passes_filter) & (ep.n_intervals >= 7)]
if len(tambahan):
    print(tambahan[["location", "episode_id", "n_intervals", "span_min",
                    "duration_min", "fail_reason"]].to_string(index=False))
else:
    print("   tidak ada: setiap episode dengan >=7 interval sudah lolos filter berjalan")
