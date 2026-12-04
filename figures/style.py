"""Shared matplotlib style for the manuscript figures.

Design constraints, all deliberate for a two-column Elsevier paper:
  * vector PDF output, no rasterization, fonts embedded as Type 42
  * serif text, to match the body font
  * Okabe-Ito palette: colourblind-safe, and every series also carries a
    distinct marker and line style so the figure survives greyscale printing
  * recessive grid and axes, thin marks, no chartjunk
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Two-column Elsevier widths, in inches.
COLUMN_W = 3.40
TEXT_W = 7.10

# Okabe-Ito, with its weak yellow replaced by an indigo that clears the
# lightness band. Validated with the dataviz palette checker in this legend
# order: lightness band PASS, chroma floor PASS, normal-vision floor PASS
# (worst adjacent dE 20.0). One CVD warning remains, pink <-> green at
# dE 7.6 under deuteranopia, which is legal in the 6-8 band because every
# series also carries a distinct marker and the rank panel is directly
# labelled, so no reading depends on separating those two hues.
OKABE = {
    "blue":   "#0072B2",
    "orange": "#E69F00",
    "green":  "#009E73",
    "red":    "#D55E00",
    "pink":   "#CC79A7",
    "cyan":   "#56B4E9",
    "indigo": "#4A3CB0",
}

# One fixed assignment, used in every figure so a method keeps its colour,
# marker and line style throughout the paper.
METHOD_STYLE = {
    "HyperIQA":      dict(color=OKABE["cyan"],   marker="o", ls="-"),
    "CLIP-IQA+":     dict(color=OKABE["indigo"], marker="^", ls="-"),
    "DBCNN":         dict(color=OKABE["green"],  marker="s", ls="-"),
    "TOPIQ":         dict(color=OKABE["pink"],   marker="D", ls="-"),
    "StairIQA":      dict(color=OKABE["red"],    marker="v", ls="-"),
    "SigLIP frozen": dict(color=OKABE["orange"], marker="P", ls="--"),
    "SigLIP + LoRA": dict(color=OKABE["blue"],   marker="*", ls="-"),
    "BRISQUE":       dict(color="#8C8C8C",       marker="x", ls=":"),
    "NIQE":          dict(color="#8C8C8C",       marker="+", ls=":"),
    "IL-NIQE":       dict(color="#8C8C8C",       marker="d", ls=":"),
}

# Short names for direct labelling inside narrow panels.
SHORT = {
    "HyperIQA": "HyperIQA", "CLIP-IQA+": "CLIP-IQA+", "DBCNN": "DBCNN",
    "TOPIQ": "TOPIQ", "StairIQA": "StairIQA",
    "SigLIP frozen": "frozen", "SigLIP + LoRA": "LoRA",
}

GRID = dict(color="#CCCCCC", lw=0.4, alpha=0.9)
INK = "#1A1A1A"
MUTED = "#666666"


def apply():
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Nimbus Roman"],
        "mathtext.fontset": "dejavuserif",
        "font.size": 7.5,
        "axes.labelsize": 7.5,
        "axes.titlesize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.linewidth": 0.6,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "lines.linewidth": 1.0,
        "lines.markersize": 4,
        "legend.frameon": False,
        "legend.handlelength": 1.8,
        "legend.columnspacing": 1.0,
        "legend.handletextpad": 0.5,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })


def despine(ax, keep=("left", "bottom")):
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(side in keep)


def save(fig, stem):
    """Write the vector PDF for LaTeX and a PNG at 2x for on-screen review."""
    fig.savefig(f"{stem}.pdf")
    fig.savefig(f"{stem}.png", dpi=300)
    plt.close(fig)
    print(f"wrote {stem}.pdf and {stem}.png")
