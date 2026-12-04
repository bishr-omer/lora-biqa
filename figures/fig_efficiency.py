"""Figure: cost of each configuration, all measured in one process on one
NVIDIA RTX 3090.

(a) Peak training memory, against the capacity of the single card used. Full
    fine-tuning fits, which is the measurement that answers the claim that
    adapting a vision-language backbone needs several GPUs.
(b) Stored weights per database, log scale. This is where parameter-efficient
    adaptation pays: a factor of 250.
(c) Throughput. Adaptation costs training speed, not inference speed, because
    the low-rank update merges into the frozen weights.
"""
import numpy as np
import matplotlib.pyplot as plt
import figdata as D
import style as S

S.apply()

ORDER = ["Frozen", "LoRA (ours)", "LoRA, 5-crop",
         "Full fine-tune", "SigLIP2 + LoRA"]
BATCH = {"Frozen": 16, "LoRA (ours)": 16, "LoRA, 5-crop": 4,
         "Full fine-tune": 8, "SigLIP2 + LoRA": 8}
# Short tick labels; the caption carries the full configuration names.
TICK = {"Frozen": "frozen", "LoRA (ours)": "LoRA", "LoRA, 5-crop": "5-crop",
        "Full fine-tune": "full FT", "SigLIP2 + LoRA": "SigLIP2"}
OURS = "LoRA (ours)"

# One configuration is the method; the rest are reference points. Highlight
# rather than categorical colour.
def bar_colours(labels):
    return [S.OKABE["blue"] if l == OURS else "#BFBFBF" for l in labels]


tr_rate = [D.EFFICIENCY[k][0] for k in ORDER]
tr_mem = [D.EFFICIENCY[k][1] for k in ORDER]
inf_rate = [D.EFFICIENCY[k][2] for k in ORDER]
store = [D.EFFICIENCY[k][3] for k in ORDER]

labels = [f"{TICK[k]} ({BATCH[k]})" for k in ORDER]
x = np.arange(len(ORDER))

fig, axes = plt.subplots(1, 3, figsize=(S.TEXT_W, 2.45),
                         gridspec_kw=dict(wspace=0.34))

# --------------------------------------------------------- (a) memory ------
ax = axes[0]
ax.bar(x, tr_mem, width=0.62, color=bar_colours(ORDER), zorder=3)
ax.axhline(24.0, color=S.OKABE["red"], lw=0.9, ls="--", zorder=4)
ax.text(-0.45, 22.9, "one RTX 3090, 24 GB", ha="left", va="top",
        fontsize=6.5, color=S.OKABE["red"])
for xi, v in zip(x, tr_mem):
    ax.text(xi, v + 0.5, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5)
ax.set_ylim(0, 26)
ax.set_ylabel("peak training memory (GB)")
ax.set_title("(a) training memory", loc="left", fontsize=7.5, pad=3)

# -------------------------------------------------------- (b) storage ------
ax = axes[1]
ax.bar(x, store, width=0.62, color=bar_colours(ORDER), zorder=3)
ax.set_yscale("log")
for xi, v in zip(x, store):
    ax.text(xi, v * 1.25, f"{v:g}", ha="center", va="bottom", fontsize=6.5)
ax.set_ylim(1, 1e4)
ax.set_ylabel("stored weights per database (MB)")
ax.set_title("(b) storage", loc="left", fontsize=7.5, pad=3)

# ----------------------------------------------------- (c) throughput ------
ax = axes[2]
w = 0.36
ax.bar(x - w / 2, tr_rate, width=w, color=S.OKABE["orange"],
       label="training", zorder=3)
ax.bar(x + w / 2, inf_rate, width=w, color=S.OKABE["blue"],
       label="inference", zorder=3)
ax.set_ylim(0, 62)
ax.set_ylabel("images per second")
ax.set_title("(c) throughput", loc="left", fontsize=7.5, pad=3)
ax.legend(loc="upper right", fontsize=6.5, handlelength=1.2)

for ax in axes:
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.3, rotation=30, ha="right",
                       rotation_mode="anchor")
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", **S.GRID)
    ax.set_axisbelow(True)
    S.despine(ax, keep=("left",))
    ax.spines["left"].set_visible(True)

S.save(fig, "efficiency")
