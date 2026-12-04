"""Figure: ablations on KADID-10k and KonIQ-10k, reference-level.

Each configuration is plotted against the main configuration, with a band at
one between-fold standard deviation of the main configuration. Almost every
variant falls inside that band, which is the claim the table is making: the
method is insensitive to rank, target modules, loss weighting and adapter
variant. The two differences that survive Holm correction are marked.
"""
import matplotlib.pyplot as plt
import figdata as D
import style as S

S.apply()

# Configuration label -> (KADID, KonIQ), in plotting order (top to bottom).
# Configuration label -> ((KADID, KonIQ), trainable parameters). The
# parameter column moved here when the ablation table was cut in favour of
# this figure, so no number from that table is lost.
ROWS = [
    ("Five-crop pooling",          (0.937, 0.953), "995,328"),
    ("MSE + PLCC",                 (0.930, 0.949), "995,328"),
    ("MSE only",                   (0.923, 0.948), "995,328"),
    (r"AdaLoRA, $12\!\to\!8$",     (0.903, 0.943), "1,543,428"),
    (r"DoRA, $r=8$",               (0.929, 0.950), "1,057,536"),
    ("LoRA on MLP (fc1/fc2)",      (0.935, 0.944), "2,444,288"),
    ("LoRA on q/k/v/out",          (0.934, 0.950), "2,009,088"),
    (r"LoRA $r=32$",               (0.937, 0.951), "3,981,312"),
    (r"LoRA $r=16$",               (0.933, 0.950), "1,990,656"),
    (r"LoRA $r=8$, q/v (main)",    (0.926, 0.950), "995,328"),
    (r"LoRA $r=4$",                (0.921, 0.949), "497,664"),
    ("Full fine-tuning",           (0.925, 0.946), "428,225,600"),
]

# Differences that survive Holm correction on the corrected resampled test.
SIGNIFICANT = {("KonIQ-10k", r"AdaLoRA, $12\!\to\!8$"),
               ("KonIQ-10k", "LoRA on MLP (fc1/fc2)")}

MAIN = r"LoRA $r=8$, q/v (main)"
DBS = [("KADID-10k", 0), ("KonIQ-10k", 1)]

fig, axes = plt.subplots(1, 2, figsize=(S.TEXT_W, 2.95),
                         sharey=True, gridspec_kw=dict(wspace=0.08))

ypos = list(range(len(ROWS)))

for ax, (db, k) in zip(axes, DBS):
    main_v = {lab: v for lab, v, _ in ROWS}[MAIN][k]
    sd = D.MAIN_STD[db]

    ax.axvspan(main_v - sd, main_v + sd, color=S.OKABE["blue"],
               alpha=0.10, lw=0, zorder=1)
    ax.axvline(main_v, color=S.OKABE["blue"], lw=0.9, ls="-", zorder=2)

    for y, (label, vals, _n) in zip(ypos, ROWS):
        v = vals[k]
        sig = (db, label) in SIGNIFICANT
        is_main = label == MAIN
        colour = S.OKABE["red"] if sig else (
            S.OKABE["blue"] if is_main else S.INK)
        ax.plot([main_v, v], [y, y], color="#C4C4C4", lw=0.7, zorder=2)
        ax.plot([v], [y], marker="D" if sig else "o",
                ms=5 if sig else 4, color=colour, zorder=4,
                mec="white", mew=0.6)
        if sig:
            ax.annotate("*", (v, y), textcoords="offset points",
                        xytext=(-1, 3.5), ha="center", fontsize=9,
                        color=S.OKABE["red"])

    ax.set_ylim(-0.8, len(ROWS) - 0.2)
    ax.set_yticks(ypos)
    ax.grid(axis="x", **S.GRID)
    ax.set_axisbelow(True)
    S.despine(ax)
    ax.set_title(db, pad=4)
    ax.set_xlabel("SROCC")

axes[0].set_yticklabels([lab for lab, _, _ in ROWS], fontsize=7)

# Trainable-parameter column, in the right margin of the second panel.
tr = axes[1].get_yaxis_transform()
for y, (_lab, _v, n) in zip(ypos, ROWS):
    axes[1].text(1.025, y, n, transform=tr, ha="left", va="center",
                 fontsize=6, color=S.MUTED, clip_on=False)
axes[1].text(1.025, len(ROWS) - 0.45, "trainable", transform=tr,
             ha="left", va="center", fontsize=6.5, color=S.INK,
             clip_on=False)

# Both panels span the same width in SROCC units, so the visibly tighter
# clustering on KonIQ-10k is a real difference and not an axis choice.
axes[0].set_xlim(0.898, 0.948)
axes[1].set_xlim(0.925, 0.975)
axes[0].set_xticks([0.90, 0.91, 0.92, 0.93, 0.94])
axes[1].set_xticks([0.93, 0.94, 0.95, 0.96, 0.97])

S.save(fig, "ablation")
