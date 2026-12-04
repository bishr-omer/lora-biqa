#!/usr/bin/env python
"""The protocol-sensitivity figure.

Top row: SROCC for each method under reference-level then image-level splits, one
panel per synthetic database. Every trained method rises; the training-free metrics
do not, which is the control.
Bottom row: the same methods' RANK under each protocol, where the reorderings are
visible (a 0.006 difference in SROCC cannot be seen in a plot, a rank change can).

  python fig_protocol.py            -> figures/protocol_sensitivity.pdf (+ .png)
"""
import glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats

DSETS = ["tid2013", "csiq", "kadid10k", "pipal"]
NICE = {"tid2013": "TID2013", "csiq": "CSIQ", "kadid10k": "KADID-10k", "pipal": "PIPAL"}
FREE = ["brisque", "niqe", "ilniqe"]
LABEL = {"brisque": "BRISQUE", "niqe": "NIQE", "ilniqe": "IL-NIQE",
         "hyperiqa": "HyperIQA", "clipiqa+": "CLIP-IQA+", "dbcnn": "DBCNN",
         "topiq": "TOPIQ", "stairiqa": "StairIQA",
         "SigLIP frozen": "SigLIP frozen", "SigLIP LoRA": "SigLIP + LoRA"}
# two identity colours (validated: CVD dE 22.9 protan, 29.4 tritan, both >= 3:1 on white);
# everything else recedes to ink greys, so identity is never carried by hue alone --
# every line is also directly labelled at its right-hand end.
C_OURS, C_FROZEN = "#2f6fb5", "#d2690a"
C_BASE, C_FREE = "#6b6b6b", "#b8b8b8"
# StairIQA is the largest mover in the study (rank 6 to rank 1 on TID2013) and has to
# stand out. A third identity hue is not available: every candidate collided with the
# blue or the orange under colour-vision simulation (dE 3.0-3.2 against a floor of 8),
# so it is emphasised by weight and a bold label instead, which the direct labelling
# makes unambiguous.
C_STAIR = "#3f3f3f"

def style(m):
    if m == "SigLIP LoRA":  return dict(color=C_OURS, lw=2.0, zorder=5, ls="-")
    if m == "SigLIP frozen": return dict(color=C_FROZEN, lw=1.6, zorder=4, ls="-")
    if m == "stairiqa":     return dict(color=C_STAIR, lw=1.9, zorder=4, ls="-")
    if m in FREE:           return dict(color=C_FREE, lw=1.1, zorder=2, ls=(0, (2, 2)))
    return dict(color=C_BASE, lw=1.1, zorder=3, ls="-")

def fmt(v):
    """-0.0004 must not print as '-0.000'."""
    return f"{0.0 if abs(v) < 5e-4 else v:+.3f}".replace("+0.000", " 0.000")

# ----------------------------------------------------------------- data
def proto_of(sf):
    s = str(sf)
    return "reference" if "_reference" in s else ("image" if "_image" in s else None)

def load():
    out = {}
    def add(k, i, v):
        if v is not None and np.isfinite(v):
            out.setdefault(k, {})[i] = float(v)
    for p in glob.glob("results_bl/*.json"):
        try: d = json.load(open(p))
        except Exception: continue
        pr = proto_of(d.get("split_file", ""))
        m = d.get("method") or ("stairiqa" if "stairiqa" in os.path.basename(p) else None)
        if pr and m: add((d["dataset"], pr, m), d["split_idx"], d.get("test_srocc"))
    for p in glob.glob("results/*.json"):
        try: d = json.load(open(p))
        except Exception: continue
        pr = proto_of(d.get("split_file", ""))
        if not pr or d.get("model") != "siglip" or d.get("xeval"): continue
        if d.get("select") == "last" or d.get("loss") != "full" or d.get("crops", 1) != 1: continue
        if (d.get("backbone") or "siglip") != "siglip": continue
        if d.get("frozen"):
            m = "SigLIP frozen"
        else:
            if d.get("full_ft") or (d.get("peft") or "lora") != "lora": continue
            if int(d.get("rank", 8)) != 8 or d.get("targets", "q_proj,v_proj") != "q_proj,v_proj": continue
            m = "SigLIP LoRA"
        add((d["dataset"], pr, m), d["split_idx"], d.get("test_srocc"))
    # training-free: one score per image, so fold SROCC is computed here
    import pandas as pd
    for f in glob.glob("nrfree/*.npz"):
        b = os.path.basename(f)[:-4]
        ds = next((x for x in sorted(DSETS, key=len, reverse=True) if b.startswith(x + "_")), None)
        if ds is None: continue
        me = b[len(ds) + 1:]
        if me not in FREE: continue
        z = np.load(f, allow_pickle=True)
        s = dict(zip([str(x) for x in z["names"]], z["scores"]))
        man = pd.read_csv(f"manifests/{ds}.csv").set_index("image")["mos"]
        sm = -1.0; sl = -1.0 if ds == "csiq" else 1.0
        for pr in ("reference", "image"):
            sp = f"splits/{ds}_{pr}.json"
            if not os.path.exists(sp): continue
            for i, fold in enumerate(json.load(open(sp))):
                t = [n for n in fold["test"] if np.isfinite(s.get(n, np.nan))]
                if len(t) < 20: continue
                add((ds, pr, me), i,
                    stats.spearmanr(sm * np.array([s[n] for n in t]), sl * man.loc[t].values).correlation)
    return out

def mean(D, ds, pr, m):
    v = D.get((ds, pr, m))
    return float(np.mean(list(v.values()))) if v else None

# ----------------------------------------------------------------- figure
def main():
    D = load()
    order = ["brisque", "niqe", "ilniqe", "hyperiqa", "clipiqa+", "dbcnn",
             "topiq", "stairiqa", "SigLIP frozen", "SigLIP LoRA"]
    plt.rcParams.update({"font.size": 7, "font.family": "sans-serif",
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                         "ytick.major.width": 0.6, "pdf.fonttype": 42,
                         "ps.fonttype": 42, "savefig.bbox": "tight"})
    fig, axes = plt.subplots(2, len(DSETS), figsize=(7.2, 4.1),
                             gridspec_kw={"height_ratios": [1.55, 1.0], "hspace": 0.38,
                                          "wspace": 0.42})
    X = [0.0, 1.0]

    for col, ds in enumerate(DSETS):
        present = [m for m in order
                   if mean(D, ds, "reference", m) is not None and mean(D, ds, "image", m) is not None]
        # ---- top: SROCC slopes
        ax = axes[0, col]
        tips = {}
        for m in present:
            y = [mean(D, ds, "reference", m), mean(D, ds, "image", m)]
            st = style(m)
            ax.plot(X, y, marker="o", ms=3.2, mew=0, **st)
            if m in ("SigLIP LoRA", "SigLIP frozen"):
                tips[m] = y[1]
        # the two labelled lines can finish within a label height of each other
        # (CSIQ: 0.969 and 0.954); nudge them apart rather than let them overlap
        if len(tips) == 2:
            hi, lo = sorted(tips, key=lambda k: -tips[k])
            if tips[hi] - tips[lo] < 0.035:
                mid = 0.5 * (tips[hi] + tips[lo])
                tips[hi], tips[lo] = mid + 0.0175, mid - 0.0175
        for m, yt in tips.items():
            ax.annotate(LABEL[m], (X[1], yt), xytext=(4, 0), textcoords="offset points",
                        va="center", ha="left", fontsize=6, color=style(m)["color"])
        ax.set_xlim(-0.18, 1.62); ax.set_xticks(X)
        ax.set_xticklabels(["reference", "image"], fontsize=6.5)
        ax.set_ylim(0.05, 1.03)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.grid(axis="y", lw=0.4, color="#e6e6e6", zorder=0)
        ax.set_axisbelow(True)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        ax.set_title(NICE[ds], fontsize=7.5, pad=4)
        if col == 0: ax.set_ylabel("SROCC", fontsize=7)
        else: ax.set_yticklabels([])
        # the control, stated on the panel
        gaps = [mean(D, ds, "image", m) - mean(D, ds, "reference", m)
                for m in present if m in FREE]
        if gaps:
            ax.text(0.03, 0.03, f"control: {fmt(min(gaps))} to {fmt(max(gaps))}",
                    transform=ax.transAxes, fontsize=5.6, color="#777777")

        # ---- bottom: rank among trained methods
        ax = axes[1, col]
        trained = [m for m in present if m not in FREE]
        rk = {}
        for pr in ("reference", "image"):
            vals = np.array([mean(D, ds, pr, m) for m in trained])
            rk[pr] = stats.rankdata(-vals, method="ordinal")
        for i, m in enumerate(trained):
            y = [rk["reference"][i], rk["image"][i]]
            st = style(m)
            ax.plot(X, y, marker="o", ms=3.2, mew=0, **st)
            ax.annotate(LABEL[m], (X[1], y[1]), xytext=(4, 0), textcoords="offset points",
                        va="center", ha="left", fontsize=5.6, color=st["color"],
                        fontweight="bold" if m in ("stairiqa", "SigLIP LoRA") else "normal")
        ax.set_xlim(-0.18, 1.62); ax.set_xticks(X)
        ax.set_xticklabels(["reference", "image"], fontsize=6.5)
        ax.set_ylim(len(trained) + 0.5, 0.5)
        ax.set_yticks(range(1, len(trained) + 1))
        ax.grid(axis="y", lw=0.4, color="#e6e6e6", zorder=0)
        ax.set_axisbelow(True)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        if col == 0: ax.set_ylabel("rank", fontsize=7)
        else: ax.set_yticklabels([])

    handles = [Line2D([], [], label="SigLIP + LoRA", **style("SigLIP LoRA")),
               Line2D([], [], label="SigLIP frozen", **style("SigLIP frozen")),
               Line2D([], [], label="StairIQA", **style("stairiqa")),
               Line2D([], [], label="other trained baselines", **style("dbcnn")),
               Line2D([], [], label="training-free metrics", **style("niqe"))]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False,
               fontsize=6.5, bbox_to_anchor=(0.5, -0.035))
    os.makedirs("figures", exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"figures/protocol_sensitivity.{ext}", dpi=400)
    print("wrote figures/protocol_sensitivity.pdf and .png")

if __name__ == "__main__":
    main()
