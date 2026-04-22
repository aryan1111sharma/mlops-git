"""Generate SenTrade architecture diagram → docs/architecture.svg + .png.

Usage:
    python scripts/generate_architecture_diagram.py
"""
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

# ── output paths ──────────────────────────────────────────────────────────────
_ROOT = Path(__file__).parent.parent
DOCS_DIR = _ROOT / "docs"
DOCS_DIR.mkdir(exist_ok=True)
SVG_PATH = DOCS_DIR / "architecture.svg"
PNG_PATH = DOCS_DIR / "architecture.png"

# ── colour palette ────────────────────────────────────────────────────────────
C = {
    "bg":        "#F8F9FA",
    "band":      "#E9ECEF",
    "feed":      "#ADB5BD",
    "pipeline":  "#4361EE",
    "storage":   "#2A9D8F",
    "serving":   "#E76F51",
    "mlops":     "#9B5DE5",
    "infra":     "#F4A261",
    "arrow":     "#495057",
    "text_dark": "#212529",
    "text_light":"#FFFFFF",
    "border":    "#DEE2E6",
    "dvc_badge": "#2A9D8F",
}

FIG_W, FIG_H = 18, 10


# ── helpers ───────────────────────────────────────────────────────────────────

def box(ax, x, y, w, h, label, sublabel=None, color=C["pipeline"],
        fontsize=9, radius=0.012, alpha=1.0, text_color=C["text_light"]):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        linewidth=0,
        facecolor=color,
        alpha=alpha,
        zorder=3,
    )
    ax.add_patch(patch)
    ty = y + h / 2 + (0.015 if sublabel else 0)
    ax.text(x + w / 2, ty, label,
            ha="center", va="center", fontsize=fontsize, fontweight="bold",
            color=text_color, zorder=4, linespacing=1.3)
    if sublabel:
        ax.text(x + w / 2, y + h / 2 - 0.022, sublabel,
                ha="center", va="center", fontsize=7, color=text_color,
                alpha=0.85, zorder=4)


def band(ax, x, y, w, h, label, color=C["band"], lw=1.2):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0,rounding_size=0.015",
        linewidth=lw,
        edgecolor=C["border"],
        facecolor=color,
        alpha=0.45,
        zorder=1,
    )
    ax.add_patch(patch)
    ax.text(x + 0.008, y + h - 0.022, label,
            ha="left", va="top", fontsize=7.5, fontweight="bold",
            color=C["text_dark"], alpha=0.65, zorder=2)


def arrow(ax, x0, y0, x1, y1, color=C["arrow"], lw=1.6, style="->"):
    ax.annotate(
        "", xy=(x1, y1), xytext=(x0, y0),
        arrowprops=dict(
            arrowstyle=style,
            color=color,
            lw=lw,
            connectionstyle="arc3,rad=0.0",
        ),
        zorder=5,
    )


def v_dots(ax, x, y):
    for dy in [0, 0.025, 0.05]:
        ax.plot(x, y + dy, "o", color=C["feed"], markersize=2.5, zorder=4)


# ── figure setup ─────────────────────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")
fig.patch.set_facecolor(C["bg"])
ax.set_facecolor(C["bg"])

# title
ax.text(0.5, 0.965, "SenTrade — MLOps Architecture",
        ha="center", va="center", fontsize=15, fontweight="bold",
        color=C["text_dark"])
ax.text(0.5, 0.938, "FinBERT Sentiment  ·  DVC Pipeline  ·  FastAPI  ·  MLflow  ·  Evidently  ·  GCP Cloud Run",
        ha="center", va="center", fontsize=8.5, color="#6C757D")

# ── Band backgrounds ──────────────────────────────────────────────────────────
band(ax, 0.01, 0.56, 0.145, 0.345, "Data Sources",    color="#E3F2FD")
band(ax, 0.17, 0.56, 0.50,  0.345, "DVC Pipeline  (4 stages)",  color="#EDE7F6")
band(ax, 0.69, 0.56, 0.30,  0.345, "Serving Layer",  color="#FBE9E7")
band(ax, 0.01, 0.08, 0.455, 0.44,  "Storage",        color="#E0F2F1")
band(ax, 0.48, 0.08, 0.51,  0.44,  "MLOps Tooling",  color="#F3E5F5")
band(ax, 0.01, 0.01, 0.98,  0.065, "Infrastructure", color="#FFF8E1")

# ── RSS Feeds (left column) ───────────────────────────────────────────────────
feeds = [
    "Economic Times", "Moneycontrol", "CNBC Markets",
    "Yahoo Finance",  "ET Tech",      "MarketWatch",
    "Livemint", "NDTV Profit",
]
feed_x, feed_y_top = 0.018, 0.865
feed_h, feed_gap = 0.048, 0.010
for i, name in enumerate(feeds[:7]):
    fy = feed_y_top - i * (feed_h + feed_gap)
    box(ax, feed_x, fy, 0.125, feed_h, name,
        color=C["feed"], fontsize=7.2, radius=0.008)
# dots for "more"
v_dots(ax, feed_x + 0.0625, feed_y_top - 7 * (feed_h + feed_gap) + 0.01)

# arrow from feeds to ingest
arrow(ax, 0.143, 0.73, 0.178, 0.73, lw=1.8)

# ── DVC Pipeline stages ───────────────────────────────────────────────────────
stage_y   = 0.665
stage_h   = 0.095
stage_w   = 0.100
stage_gap = 0.025
stages = [
    ("Ingest",   "feedparser · requests"),
    ("Extract",  "regex · watchlist"),
    ("Score",    "FinBERT\nProsusAI"),
    ("Signal",   "classify_signal()"),
]
stage_xs = []
sx = 0.182
for label, sub in stages:
    box(ax, sx, stage_y, stage_w, stage_h, label, sublabel=sub,
        color=C["pipeline"], fontsize=9.5, radius=0.010)
    stage_xs.append(sx)
    sx += stage_w + stage_gap

# arrows between stages
for i in range(len(stages) - 1):
    x0 = stage_xs[i] + stage_w
    x1 = stage_xs[i + 1]
    arrow(ax, x0, stage_y + stage_h / 2, x1, stage_y + stage_h / 2, lw=2.0)

# DVC parquet badges below each stage
for i, (label, _) in enumerate(stages):
    bx = stage_xs[i] + stage_w / 2
    by = stage_y - 0.025
    parquet_labels = [
        "articles.parquet", "mentions.parquet",
        "buzz_scores.parquet", "signals.parquet",
    ]
    ax.text(bx, by, f"▼  {parquet_labels[i]}",
            ha="center", va="top", fontsize=6.5,
            color=C["dvc_badge"], style="italic", zorder=4)

ax.text(0.418, stage_y - 0.085, "DVC-tracked Parquet artifacts",
        ha="center", va="top", fontsize=7, color=C["dvc_badge"],
        fontweight="bold")

# ── Serving layer (right) ─────────────────────────────────────────────────────
serve_x = 0.700
last_stage_right = stage_xs[-1] + stage_w  # right edge of Signal stage

# arrow from signal to serving
arrow(ax, last_stage_right, stage_y + stage_h / 2,
      serve_x, stage_y + stage_h / 2, lw=1.8)

serve_items = [
    ("FastAPI /score\n/signals/latest", C["serving"]),
    ("Streamlit\nDashboard", C["serving"]),
    ("Telegram\nAlerts", "#E63946"),
]
svy = 0.875
svy_step = 0.100
for label, col in serve_items:
    box(ax, serve_x, svy, 0.265, 0.075, label,
        color=col, fontsize=8.5, radius=0.010)
    svy -= svy_step

ax.text(serve_x + 0.132, 0.605, "Port 8000\nPort 8501\nBot token",
        ha="center", va="top", fontsize=6.5, color="#6C757D")

# ── Storage (lower left band) ─────────────────────────────────────────────────
# Parquet box
box(ax, 0.025, 0.250, 0.185, 0.230,
    "Parquet Snapshots",
    sublabel="data/raw  ·  data/processed\nDVC-versioned  ·  dvc push/pull",
    color=C["storage"], fontsize=8.5, radius=0.012)

# SQLite box
box(ax, 0.240, 0.250, 0.185, 0.230,
    "SQLite DB",
    sublabel="buzz_scores  ·  signals\nmentions  ·  sentrade.db",
    color=C["storage"], fontsize=8.5, radius=0.012)

# arrows from pipeline down to storage
arrow(ax, stage_xs[0] + stage_w / 2, stage_y,
      0.117, 0.480, color=C["storage"], lw=1.4)
arrow(ax, stage_xs[3] + stage_w / 2, stage_y,
      0.333, 0.480, color=C["storage"], lw=1.4)

# ── MLOps tooling (lower right band) ─────────────────────────────────────────
mlops = [
    ("MLflow\nExperiment\nTracking",   C["mlops"]),
    ("Evidently\nDrift\nMonitoring",   C["mlops"]),
]
mx = 0.495
for label, col in mlops:
    box(ax, mx, 0.250, 0.195, 0.230, label,
        color=col, fontsize=8.5, radius=0.012)
    mx += 0.215

# arrow from pipeline to MLflow
arrow(ax, stage_xs[3] + stage_w / 2, stage_y,
      0.588, 0.480, color=C["mlops"], lw=1.4)

# ── Infrastructure bar (bottom) ───────────────────────────────────────────────
infra_items = [
    "GitHub Actions\nCI/CD",
    "Docker\nDockerfile.api\nDockerfile.pipeline\nDockerfile.dashboard",
    "AWS App Runner\nap-south-1",
    "AWS ECR\nContainer Registry",
]
ix = 0.020
iw = [0.195, 0.295, 0.220, 0.220]
for label, w in zip(infra_items, iw):
    box(ax, ix, 0.018, w, 0.052, label,
        color=C["infra"], fontsize=7.5, radius=0.008, text_color=C["text_dark"])
    ix += w + 0.020

# ── Legend ────────────────────────────────────────────────────────────────────
legend_items = [
    (C["feed"],     "Data Sources"),
    (C["pipeline"], "DVC Pipeline"),
    (C["storage"],  "Storage"),
    (C["serving"],  "Serving"),
    (C["mlops"],    "MLOps"),
    (C["infra"],    "Infrastructure"),
]
lx, ly = 0.018, 0.532
for col, label in legend_items:
    p = mpatches.Patch(facecolor=col, label=label, linewidth=0)
    ax.add_patch(FancyBboxPatch((lx, ly), 0.016, 0.016,
                                boxstyle="round,pad=0,rounding_size=0.003",
                                facecolor=col, linewidth=0, zorder=6))
    ax.text(lx + 0.020, ly + 0.008, label,
            va="center", fontsize=7, color=C["text_dark"])
    lx += 0.145

# ── Save ──────────────────────────────────────────────────────────────────────
plt.tight_layout(pad=0)
fig.savefig(SVG_PATH, format="svg", bbox_inches="tight", dpi=150,
            facecolor=C["bg"])
fig.savefig(PNG_PATH, format="png", bbox_inches="tight", dpi=150,
            facecolor=C["bg"])
plt.close(fig)

print(f"SVG : {SVG_PATH}")
print(f"PNG : {PNG_PATH}")
print(f"PNG size: {PNG_PATH.stat().st_size // 1024} KB")
