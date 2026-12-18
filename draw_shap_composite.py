"""Gabungkan gambar SHAP untuk naskah 17 halaman.

1. Figure2_SHAP_Composite.png  - digambar ULANG dari artifacts/phase7_shap_summary.json:
   (a) global top-10 mean |SHAP| ditumpuk per kelas, (b)-(d) top-10 signed mean SHAP per kelas.
   Angka identik dengan shap_summary_global.png / shap_summary_perclass.png (sumber JSON yang sama).
2. Figure3_SHAP_Dependence_Composite.png - lima PNG dependence asli ditumpuk vertikal, piksel
   tidak diubah, hanya diberi label panel (a)-(e).

Kanvas 16 cm lebar = lebar cetak generate_docx.py, sehingga ukuran font di skrip = di kertas.
Jalankan dengan root .venv (matplotlib + PIL).
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from PIL import Image, ImageDraw, ImageFont

W_CM = 16.0
CM = 1 / 2.54
RAMP = {"low": "#86B6EF", "medium": "#2A78D6", "high": "#0D366B"}
POS, NEG = "#0D366B", "#B8B8B8"

plt.rcParams.update({"font.family": "Arial", "font.size": 7.5, "axes.titlesize": 8.5,
                     "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7.5})


def composite_summary(summary):
    top = summary["top_features"]
    per_class = summary["per_class_top"]
    fig, axes = plt.subplots(2, 2, figsize=(W_CM * CM, 9.0 * CM))
    ax = axes[0, 0]
    names = [t["feature"] for t in top][::-1]
    left = [0.0] * len(names)
    for cls in ("low", "medium", "high"):
        vals = [t["per_class"][cls]["mean_abs_shap"] for t in top][::-1]
        ax.barh(names, vals, left=left, color=RAMP[cls], height=0.7)
        left = [a + b for a, b in zip(left, vals)]
    for y, (name, total) in enumerate(zip(names, left)):
        share = next(t["share_pct"] for t in top if t["feature"] == name)
        ax.text(total + 0.002, y, f"{share:.2f}%", va="center", fontsize=6.5)
    ax.set_xlim(0, max(left) * 1.22)
    ax.set_title("(a) Global, top 10", loc="left")
    ax.set_xlabel("mean |SHAP| (stacked by class)")
    ax.legend(handles=[Patch(color=RAMP[c], label=c) for c in ("low", "medium", "high")],
              loc="lower right", frameon=False, fontsize=7)
    for letter, cls, ax in zip("bcd", ("low", "medium", "high"),
                               (axes[0, 1], axes[1, 0], axes[1, 1])):
        rows = per_class[cls][::-1]
        vals = [r["mean_signed_shap"] for r in rows]
        ax.barh([r["feature"] for r in rows], vals,
                color=[POS if v >= 0 else NEG for v in vals], height=0.7)
        ax.axvline(0, color="#444444", lw=0.6)
        ax.set_title(f'({letter}) Class "{cls}", top 10', loc="left")
        ax.set_xlabel("signed mean SHAP (dark \u2265 0, grey < 0)")
        lim = max(abs(v) for v in vals) * 1.15
        ax.set_xlim(-lim, lim)
    for ax in axes.ravel():
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=2)
    fig.tight_layout(w_pad=1.2, h_pad=1.0)
    fig.savefig("Figure2_SHAP_Composite.png", dpi=600)
    fig.savefig("Figure2_SHAP_Composite.pdf")
    plt.close(fig)


def composite_dependence(summary):
    """Lima panel dependence asli, tata letak 2 kolom (3 kiri, 2 kanan).

    Ditumpuk vertikal rasio tinggi/lebar 1.41 dan menyisakan hampir satu halaman kosong
    di Word; dua kolom memangkasnya ke sekitar 0.6 tanpa mengubah piksel panel.
    """
    files = ["artifacts/" + f for f in summary["figures"]["dependence"]]
    panels = [Image.open(f).convert("RGB") for f in files]
    pw = max(p.width for p in panels)
    ph = max(p.height for p in panels)
    gap_x, gap_y = 26, 16
    rows = 3
    canvas = Image.new("RGB", (pw * 2 + gap_x, ph * rows + gap_y * (rows - 1)), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("arial.ttf", 26)
    for i, panel in enumerate(panels):
        col, row = divmod(i, rows)
        x = col * (pw + gap_x) + (pw - panel.width) // 2
        y = row * (ph + gap_y)
        canvas.paste(panel, (x, y))
        draw.text((col * (pw + gap_x) + 6, y + 4), f"({'abcde'[i]})", fill="black", font=font)
    canvas.save("Figure3_SHAP_Dependence_Composite.png", dpi=(300, 300))
    print("dependence composite", canvas.size, f"ratio {canvas.height / canvas.width:.2f}")


if __name__ == "__main__":
    data = json.load(open("artifacts/phase7_shap_summary.json", encoding="utf-8"))
    composite_summary(data)
    composite_dependence(data)
    img = Image.open("Figure2_SHAP_Composite.png")
    print("summary composite", img.size, f"-> {W_CM} x {W_CM * img.height / img.width:.1f} cm")
