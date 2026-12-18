"""Figure 1 dalam gaya panel bertahap (referensi ResearchGate, 28-9-2026).

Setiap tahap adalah panel berbingkai hitam: banner HIJAU berisi nama tahap, kotak KUNING
berisi langkah, dan banner MERAH berisi keluaran tahap itu. Isinya sengaja ringkas --
hanya angka yang menentukan -- sesuai gaya referensi.

Versi kartu lama tetap ada di draw_structured_figures.py dan tidak diubah.
Kanvas 453.54 pt = 16 cm lebar cetak, jadi ukuran font di skrip = di kertas.
Keluaran: SVG teks hidup, PDF vektor, PNG 600 DPI. Jalankan dengan root .venv.
"""
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw, ImageFont

REG, BLD = "C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf"
_probe = ImageDraw.Draw(Image.new("RGB", (8, 8)))
_S = 16

INK, WHITE = "#000000", "#FFFFFF"
GREEN, GREEN_EDGE = "#00B050", "#00602C"
YELLOW, YELLOW_EDGE = "#FFF32B", "#8A7C00"
RED, RED_EDGE = "#E8112D", "#8C0A1B"
HUB = "#00B050"
# Kelas kepadatan memakai ramp biru ordinal yang sama dengan naskah, bukan hijau/kuning/merah.
RAMP = [("Low", "#86B6EF", INK), ("Medium", "#2A78D6", WHITE), ("High", "#0D366B", WHITE)]

W, M, GAP = 453.54, 5.0, 16.0
F_HEAD, F_STEP, F_OUT, F_HUB, F_TAG = 7.4, 6.3, 6.6, 6.9, 6.3
FS_MIN = 6.2
PAD, LEAD = 4.5, 7.5

el = []


def font(sz, b=False):
    return ImageFont.truetype(BLD if b else REG, max(1, round(sz * _S)))


def tw(s, sz, b=False):
    return _probe.textlength(s, font=font(sz, b)) / _S


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, s, sz, b=False, fill=INK, anchor="start"):
    assert sz >= FS_MIN, (s, sz)
    if anchor == "middle":
        x -= tw(s, sz, b) / 2
    elif anchor == "end":
        x -= tw(s, sz, b)
    wt = ' font-weight="700"' if b else ""
    el.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{sz}" fill="{fill}" '
              f'font-family="Arial, Helvetica, sans-serif"{wt}>{esc(s)}</text>')


def wrap(s, sz, width, b=False):
    out, cur = [], ""
    for w in s.split():
        t = f"{cur} {w}".strip()
        if tw(t, sz, b) <= width or not cur:
            cur = t
        else:
            out.append(cur)
            cur = w
    if cur:
        out.append(cur)
    for r in out:
        assert tw(r, sz, b) <= width + 0.4, f"meluber {width:.1f}pt: {r!r}"
    return out


def rect(x, y, w, h, fill, stroke=INK, r=0.0, sw=0.8):
    st = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ""
    el.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{r}" '
              f'fill="{fill}"{st}/>')


def circle(cx, cy, r, fill, stroke=INK, sw=0.8):
    el.append(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" fill="{fill}" '
              f'stroke="{stroke}" stroke-width="{sw}"/>')


def line(pts, sw=1.0, dash=None):
    d = " ".join(f"{'M' if i == 0 else 'L'}{x:.2f},{y:.2f}" for i, (x, y) in enumerate(pts))
    da = f' stroke-dasharray="{dash}"' if dash else ""
    el.append(f'<path d="{d}" fill="none" stroke="{INK}" stroke-width="{sw}" '
              f'stroke-linejoin="round"{da}/>')


def arrow(pts, sw=1.1, hd=3.6):
    line(pts, sw)
    (x1, y1), (x2, y2) = pts[-2], pts[-1]
    if abs(x2 - x1) >= abs(y2 - y1):
        s = 1 if x2 > x1 else -1
        p = [(x2, y2), (x2 - s * hd, y2 - hd * 0.62), (x2 - s * hd, y2 + hd * 0.62)]
    else:
        s = 1 if y2 > y1 else -1
        p = [(x2, y2), (x2 - hd * 0.62, y2 - s * hd), (x2 + hd * 0.62, y2 - s * hd)]
    el.append('<polygon points="' + " ".join(f"{x:.2f},{y:.2f}" for x, y in p) +
              f'" fill="{INK}"/>')


def tag(x, y, s):
    """Label kecil berlatar putih di atas panah, seperti pada referensi."""
    w = tw(s, F_TAG) + 3
    rect(x - w / 2, y - 4.6, w, 6.4, WHITE, None)
    text(x, y, s, F_TAG, anchor="middle")


# ------------------------------------------------------------------ elemen panel
def banner(x, y, w, s, fill, edge, fg, sz):
    lines = wrap(s, sz, w - 2 * PAD, True)
    h = len(lines) * (sz + 1.6) + 4.2
    rect(x, y, w, h, fill, edge, r=1.5)
    for i, ln in enumerate(lines):
        text(x + w / 2, y + 3.0 + (i + 1) * (sz + 1.6) - 2.2, ln, sz, True, fg, "middle")
    return h


def step(x, y, w, s, num=None):
    """Kotak kuning. Jika num diberikan, cakram nomor digambar di tepi kiri."""
    ind = 9.0 if num else 0.0
    lines = wrap(s, F_STEP, w - 2 * PAD - ind)
    h = max(len(lines) * LEAD + 3.4, 10.5)
    rect(x, y, w, h, YELLOW, YELLOW_EDGE, r=1.2)
    if num:
        circle(x + 5.6, y + h / 2, 3.5, WHITE)
        text(x + 5.6, y + h / 2 + 2.0, str(num), F_STEP, True, anchor="middle")
    for i, ln in enumerate(lines):
        text(x + PAD + ind, y + 2.0 + (i + 1) * LEAD - 1.6, ln, F_STEP)
    return h


def ramp_row(x, y, w):
    n = len(RAMP)
    bw = (w - (n - 1) * 3.0) / n
    for i, (lab, fill, fg) in enumerate(RAMP):
        bx = x + i * (bw + 3.0)
        rect(bx, y, bw, 11.0, fill, INK, r=1.2)
        text(bx + bw / 2, y + 7.4, lab, F_STEP, True, fg, "middle")
    return 11.0


def panel(x, y, w, head, steps, out, numbered=False, hub=None, ramp=False):
    """Gambar satu tahap. Mengembalikan tinggi total panel."""
    inner = w - 2 * PAD
    cy = y + PAD
    cy += banner(x + PAD, cy, inner, head, GREEN, GREEN_EDGE, INK, F_HEAD) + 4.0

    if hub:
        r = 21.0
        hub_w = 2 * r + 5.0
        sx, sw_ = x + PAD + hub_w, inner - hub_w
        top = cy
        for i, s in enumerate(steps):
            cy += step(sx, cy, sw_, s) + 3.0
        cy -= 3.0
        hcx, hcy = x + PAD + r, (top + cy) / 2
        circle(hcx, hcy, r, HUB)
        rows = wrap(hub, F_HUB, 2 * r - 4, True)
        for i, ln in enumerate(rows):
            text(hcx, hcy - (len(rows) - 1) * 4.1 + i * 8.2 + 2.3,
                 ln, F_HUB, True, WHITE, "middle")
        cy += 4.0
    else:
        for i, s in enumerate(steps):
            cy += step(x + PAD, cy, inner, s, num=(i + 1) if numbered else None) + 3.0
        cy += 1.0

    if ramp:
        cy += ramp_row(x + PAD, cy, inner) + 3.0

    cy += banner(x + PAD, cy, inner, out, RED, RED_EDGE, WHITE, F_OUT)
    h = cy + PAD - y
    rect(x, y, w, h, "none", INK, r=2.0, sw=1.2)
    return h


# ================================================================== isi tahap
COL_A = [
    dict(head="1. DATA PREPARATION",
         steps=["17,470 VDL pixel-strip recordings",
                "14,236 timestamped; 3,234 excluded",
                "5-min bins; concurrent lines summed"],
         out="2,490 intervals, 6 locations"),
    dict(head="2. EPISODE SEGMENTATION", numbered=True,
         steps=["Gap swept: 30 / 60 / 120 / 360 / 720 min",
                "Adopted 60 min",
                "Keep: span 60 min+ and 5+ intervals",
                "Chronological split on episode edges"],
         out="35 episodes, 2,324 intervals; 1,866 / 144 / 314"),
]

COL_B = [
    dict(head="3. FEATURE ENGINEERING", hub="46 FEATURES",
         steps=["Per-class counts and ratios",
                "PCE-weighted density score",
                "Cyclical time encodings",
                "Within-episode lags, rolling",
                "Location one-hot; bookkeeping"],
         out="46 features in 8 categories"),
    dict(head="4. DENSITY LABELLING", hub="TARGET t+1", ramp=True,
         steps=["d = 1.0 V + 2.0 T + 0.5 M + 0.4 S",
                "Tertiles from training split only",
                "P33 = 2.5, P67 = 12.0, frozen"],
         out="3 ordinal classes; 1,734 / 114 / 267 sequences"),
]

COL_C = [
    dict(head="5. MODEL COMPARISON",
         steps=["RF reads the 46 features of interval t",
                "3 CNN variants read a 6 x 46 window",
                "5 seeds; 2 ablations; 2 free baselines"],
         out="RF 0.7223 +/- 0.0075; persistence 0.7122"),
    dict(head="6. GENERALISATION CHECKS",
         steps=["Horizons t+2, t+3, t+6",
                "Leave-one-location-out; 5-fold CV",
                "Mean instead of sum aggregation"],
         out="RF beats persistence in 6 of 11; each sequence model in 1"),
    dict(head="7. ATTRIBUTION AND DELIVERY",
         steps=["SHAP TreeExplainer, seed-42 RF",
                "Traffic-signal 91.46% vs 8.54%",
                "FastAPI + Flutter, 314 intervals"],
         out="density_score outside the top 10; service reproduces 0.7303"),
]


def build(stem):
    el.clear()
    colw = (W - 2 * M - 2 * GAP) / 3
    xs = [M + i * (colw + GAP) for i in range(3)]
    boxes = {}
    bottom = 0.0
    for ci, col in enumerate((COL_A, COL_B, COL_C)):
        y = M
        for si, spec in enumerate(col):
            h = panel(xs[ci], y, colw, spec["head"], spec["steps"], spec["out"],
                      numbered=spec.get("numbered", False), hub=spec.get("hub"),
                      ramp=spec.get("ramp", False))
            boxes[(ci, si)] = (xs[ci], y, colw, h)
            y += h + GAP + 6.0
        bottom = max(bottom, y - GAP - 6.0)

    def down(a, b, label):
        xa, ya, wa, ha = boxes[a]
        xb, yb, _, _ = boxes[b]
        arrow([(xa + wa / 2, ya + ha + 1.0), (xb + wa / 2, yb - 1.5)])
        tag(xa + wa / 2, (ya + ha + yb) / 2 + 1.6, label)

    def elbow(a, b):
        """Column hand-off: leave the last panel, rise through the gutter, enter the next.
        Unlabelled on purpose -- the quantity passed on is already in the red output."""
        xa, ya, wa, ha = boxes[a]
        xb, yb, _, hb = boxes[b]
        y0, y1 = ya + ha / 2, yb + hb / 2
        xm = (xa + wa + xb) / 2
        arrow([(xa + wa + 1.0, y0), (xm, y0), (xm, y1), (xb - 1.5, y1)])

    down((0, 0), (0, 1), "episode-aware")
    elbow((0, 1), (1, 0))
    down((1, 0), (1, 1), "anti-leakage")
    elbow((1, 1), (2, 0))
    down((2, 0), (2, 1), "same protocol, retrained")
    down((2, 1), (2, 2), "seed 42")

    _save(stem, bottom + M)

def _save(stem, H):
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W / 72 * 25.4:.2f}mm" '
           f'height="{H / 72 * 25.4:.2f}mm" viewBox="0 0 {W:.2f} {H:.2f}" version="1.1">'
           f'<rect width="{W:.2f}" height="{H:.2f}" fill="{WHITE}"/>'
           + "".join(el) + "</svg>")
    p = Path(stem)
    p.with_suffix(".svg").write_text(svg, encoding="utf-8")
    doc = pymupdf.open(str(p.with_suffix(".svg")))
    pymupdf.open("pdf", doc.convert_to_pdf()).save(str(p.with_suffix(".pdf")))
    DPI = 600
    doc[0].get_pixmap(matrix=pymupdf.Matrix(DPI / 72, DPI / 72)).save(str(p.with_suffix(".png")))
    im = Image.open(p.with_suffix(".png"))
    im.save(p.with_suffix(".png"), dpi=(DPI, DPI))
    print(f"{stem}: {W:.0f} x {H:.0f} pt = {W / 72 * 25.4:.0f} x {H / 72 * 25.4:.0f} mm, "
          f"PNG {im.size[0]} x {im.size[1]} px, {svg.count('<text')} teks hidup")


# ================================================================== FIGURE 2: PENYAJIAN
# Sengaja hanya satu baris: yang dijual bukan rekayasanya, melainkan kontrak penilaian
# t versus t+1 yang menjadi dasar setiap angka pada naskah.
SERVE = [
    dict(head="OFFLINE BUILD",
         steps=["Kaggle training run, seed 42",
                "model.joblib + 46-column schema"],
         out="scaler shipped but never applied"),
    dict(head="SERVICE",
         steps=["FastAPI over authenticated HTTPS",
                "admin + reviewer keys; 60 req/min"],
         out="314 pre-recorded test intervals"),
    dict(head="CLIENT",
         steps=["Flutter release build, Android 11",
                "prediction, counts, trends, SHAP"],
         out="test-split statistics only"),
]
CONTRACT = ["observed_label\nqueried interval t", "target_label\nnext interval t+1",
            "target_gap_min\nminutes between them", "in_evaluation_window\nscored or flagged"]


def chips(x, y, w, items):
    """Satu baris kotak kuning berdampingan; baris kedua tiap kotak dicetak biasa."""
    n = len(items)
    bw = (w - (n - 1) * 4.0) / n
    rows = [s.split("\n") for s in items]
    h = max(len(wrap(r[0], F_STEP, bw - 2 * PAD, True)) +
            len(wrap(r[1], F_STEP, bw - 2 * PAD)) for r in rows) * LEAD + 3.4
    for i, r in enumerate(rows):
        bx = x + i * (bw + 4.0)
        rect(bx, y, bw, h, YELLOW, YELLOW_EDGE, r=1.2)
        ly = y + 2.0
        for ln in wrap(r[0], F_STEP, bw - 2 * PAD, True):
            ly += LEAD
            text(bx + bw / 2, ly - 1.6, ln, F_STEP, True, anchor="middle")
        for ln in wrap(r[1], F_STEP, bw - 2 * PAD):
            ly += LEAD
            text(bx + bw / 2, ly - 1.6, ln, F_STEP, anchor="middle")
    return h


def build_architecture(stem):
    el.clear()
    colw = (W - 2 * M - 2 * GAP) / 3
    xs = [M + i * (colw + GAP) for i in range(3)]
    tops = []
    for i, spec in enumerate(SERVE):
        tops.append(panel(xs[i], M, colw, spec["head"], spec["steps"], spec["out"]))
    row_h = max(tops)
    for i in range(2):
        y = M + tops[i] / 2
        arrow([(xs[i] + colw + 1.0, y), (xs[i + 1] - 1.5, y)])

    y = M + row_h + 20.0
    arrow([(W / 2, M + row_h + 1.0), (W / 2, y - 1.5)])
    tag(W / 2 + 33.0, M + row_h + 12.0, "one request")

    inner = W - 2 * M - 2 * PAD
    cy = y + PAD
    cy += banner(M + PAD, cy, inner, "RESPONSE CONTRACT", GREEN, GREEN_EDGE, INK, F_HEAD) + 4.0
    cy += chips(M + PAD, cy, inner, CONTRACT) + 4.0
    cy += banner(M + PAD, cy, inner,
                 "Correctness scored only against t+1; the 267 in-window sequences "
                 "reproduce accuracy 0.7303 and macro-F1 0.7201",
                 RED, RED_EDGE, WHITE, F_OUT)
    h = cy + PAD - y
    rect(M, y, W - 2 * M, h, "none", INK, r=2.0, sw=1.2)
    _save(stem, y + h + M)


if __name__ == "__main__":
    build("figure1_workflow_stageflow")
    build_architecture("figure2_delivery_compact")
