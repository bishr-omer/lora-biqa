"""Figure: the adaptation gain only looks difficulty-dependent before
headroom is accounted for.

Top panel   : frozen SROCC against raw gain. The relation is strongly
              negative, which is the basis of the "gains are largest where
              frozen features are weakest" reading.
Bottom panel: the same gain divided by available headroom, 1 - frozen. The
              correlation reverses sign, so the apparent scaling is an
              artifact of how much room was left above the frozen score.
"""
import matplotlib.pyplot as plt
import figdata as D
import style as S

S.apply()

ABBR = {"TID2013": "TID2013", "CSIQ": "CSIQ", "KADID-10k": "KADID",
        "PIPAL": "PIPAL", "LIVE-itW": "LIVE-itW", "KonIQ-10k": "KonIQ"}

frozen = D.FROZEN6
gain = D.GAIN6
headroom = [round(1 - f, 3) for f in frozen]
norm = [g / h for g, h in zip(gain, headroom)]

fig, axes = plt.subplots(2, 1, figsize=(S.COLUMN_W, 3.55),
                         sharex=True, gridspec_kw=dict(hspace=0.16))

# Label offsets in points, placed by hand so nothing collides.
OFF_A = {"TID2013": (0, -9, "center"), "CSIQ": (0, -9, "center"),
         "KADID-10k": (-7, 1, "right"), "PIPAL": (7, -1, "left"),
         "LIVE-itW": (7, -1, "left"), "KonIQ-10k": (7, 0, "left")}
OFF_B = {"TID2013": (7, -2, "left"), "CSIQ": (0, -9, "center"),
         "KADID-10k": (0, 7, "center"), "PIPAL": (7, -1, "left"),
         "LIVE-itW": (-6, 3, "right"), "KonIQ-10k": (-7, 0, "right")}

PANELS = [
    (gain, r"gain $\Delta$", "(a) raw gain", OFF_A, (0.03, 0.06), "left"),
    (norm, r"$\Delta\,/\,(1-\mathrm{frozen})$", "(b) gain per unit headroom",
     OFF_B, (0.97, 0.06), "right"),
]

for ax, (y, ylab, title, off, anchor, ha_note) in zip(axes, PANELS):
    order = sorted(range(6), key=lambda i: frozen[i])
    ax.plot([frozen[i] for i in order], [y[i] for i in order],
            color="#B0B0B0", lw=0.8, zorder=1)
    ax.scatter(frozen, y, s=26, color=S.OKABE["blue"], zorder=3,
               edgecolor="white", linewidth=0.6)

    for i, db in enumerate(D.ALL6):
        dx, dy, ha = off[db]
        ax.annotate(ABBR[db], (frozen[i], y[i]), textcoords="offset points",
                    xytext=(dx, dy), ha=ha, fontsize=6, color=S.MUTED)

    rho, p = D.spearman(frozen, y)
    ax.text(anchor[0], anchor[1],
            rf"$\rho = {rho:+.3f}$,  $p = {p:.3f}$",
            transform=ax.transAxes, ha=ha_note, va="bottom", fontsize=7)
    ax.set_ylabel(ylab)
    ax.set_title(title, loc="left", fontsize=7.5, pad=3)
    ax.grid(**S.GRID)
    ax.set_axisbelow(True)
    S.despine(ax)

axes[0].set_ylim(0.045, 0.133)
axes[1].set_ylim(0.19, 0.66)
axes[1].set_xlabel("frozen-backbone SROCC (reference-level)")
axes[1].set_xlim(0.51, 0.93)

S.save(fig, "headroom")

print("gain      ", gain)
print("headroom  ", headroom)
print("normalized", [round(v, 3) for v in norm])
print("raw  rho, p:", D.spearman(frozen, gain))
print("norm rho, p:", D.spearman(frozen, norm))
