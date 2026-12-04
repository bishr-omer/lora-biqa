"""Figure: protocol sensitivity on the four synthetic databases.

Top row   : SROCC under reference-level and image-level splitting. Every
            trained method rises; the three training-free metrics, which are
            not fitted to the folds, stay flat.
Bottom row: the rank of each trained method under each protocol, directly
            labelled, where a difference too small to see above becomes a
            visible reordering.
"""
import matplotlib.pyplot as plt
import figdata as D
import style as S

S.apply()

fig, axes = plt.subplots(
    2, 4, figsize=(S.TEXT_W, 3.95),
    gridspec_kw=dict(height_ratios=[1.0, 1.15], hspace=0.38, wspace=0.26),
)

XR, XI = 0.0, 1.0

# ---------------------------------------------------------------- top row ---
for j, db in enumerate(D.SYNTH):
    ax = axes[0, j]
    for m in D.FREE + D.TRAINED:          # control drawn first, sits behind
        r, i = D.REF[m][j], D.IMG[m][j]
        if r is None or i is None:
            continue
        st = S.METHOD_STYLE[m]
        trained = m in D.TRAINED
        ax.plot([XR, XI], [r, i], color=st["color"], ls=st["ls"],
                marker=st["marker"], lw=1.1 if trained else 0.9, ms=4,
                mec=st["color"], mew=0.8, mfc=st["color"],
                zorder=3 if trained else 2, alpha=1.0 if trained else 0.8)
    ax.set_xlim(-0.28, 1.28)
    ax.set_xticks([XR, XI])
    ax.set_xticklabels(["ref.", "img."])
    ax.set_ylim(0.10, 1.03)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.grid(axis="y", **S.GRID)
    ax.set_axisbelow(True)
    S.despine(ax)
    ax.set_title(db, pad=5)
    if j == 0:
        ax.set_ylabel("SROCC")
    else:
        ax.set_yticklabels([])

# ------------------------------------------------------------- bottom row ---
for j, db in enumerate(D.SYNTH):
    ax = axes[1, j]
    rv = [D.REF[m][j] for m in D.TRAINED]
    iv = [D.IMG[m][j] for m in D.TRAINED]
    rr, ir = D.ranks(rv), D.ranks(iv)
    for k, m in enumerate(D.TRAINED):
        st = S.METHOD_STYLE[m]
        move = abs(rr[k] - ir[k])
        ax.plot([XR, XI], [rr[k], ir[k]], color=st["color"], ls=st["ls"],
                marker=st["marker"], lw=0.9 + 0.30 * move, ms=4,
                mec=st["color"], mew=0.8, zorder=3 + move,
                clip_on=False)
        # Direct label at the image-level end: identity never depends on hue.
        ax.text(1.14, ir[k], S.SHORT[m], color=st["color"],
                fontsize=6.0, va="center", ha="left",
                fontweight="bold" if move >= 3 else "normal")
    ax.set_xlim(-0.22, 2.30)
    ax.set_xticks([XR, XI])
    ax.set_xticklabels(["ref.", "img."])
    ax.set_ylim(7.7, 0.3)                      # rank 1 at the top
    ax.set_yticks(range(1, 8))
    ax.grid(axis="y", **S.GRID)
    ax.set_axisbelow(True)
    S.despine(ax)
    rho = D.spearman(rr, ir).statistic
    ax.set_xlabel(rf"$\rho = {rho:+.3f}$", labelpad=2)
    if j == 0:
        ax.set_ylabel("rank")
    else:
        ax.set_yticklabels([])

# ------------------------------------------- legend, for the top row only ---
handles, labels = [], []
for m in D.TRAINED + D.FREE:
    st = S.METHOD_STYLE[m]
    h, = axes[0, 0].plot([], [], color=st["color"], ls=st["ls"],
                         marker=st["marker"], lw=1.1, ms=4)
    handles.append(h)
    labels.append(m + ("$^\\ast$" if m in D.FREE else ""))

fig.legend(handles, labels, loc="upper center", ncol=5,
           bbox_to_anchor=(0.5, 0.015))

S.save(fig, "protocol_sensitivity")
