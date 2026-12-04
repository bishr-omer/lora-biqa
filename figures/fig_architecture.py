"""Figure 1: the architecture.

Two stacked panels, with no connector between them. The crossing dashed
callout lines of the earlier drafts are replaced by a plain panel reference,
which is what made those versions hard to read.

(a) the pipeline, left to right: image, frozen encoder, regression head, score
(b) one self-attention block, showing which projections carry an adapter

Every number in the figure is derived, not quoted:
    head      1152*512+512 + 512*256+256 + 256*1+1          =     721,921
    adapters  27 layers * 2 modules * (8*1152 + 1152*8)     =     995,328
    fraction  995,328 / 428,225,600                         =       0.23 %
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, Arc, Polygon
import style as S

S.apply()

BLUE = S.OKABE["blue"]
BLUE_FILL = "#DCE9F5"
GREY_EDGE = "#9A9A9A"
GREY_FILL = "#EBEBEB"
ARROW = "#7A7A7A"

# ---- derived counts, so the drawing cannot drift from the text -------------
D_MODEL, R, LAYERS, MODULES = 1152, 8, 27, 2
HEAD = (1152 * 512 + 512) + (512 * 256 + 256) + (256 * 1 + 1)
ADAPT = LAYERS * MODULES * (R * D_MODEL + D_MODEL * R)
BACKBONE = 428_225_600
assert HEAD == 721_921, HEAD
assert ADAPT == 995_328, ADAPT

fig, ax = plt.subplots(figsize=(S.TEXT_W, 4.05))
ax.set_xlim(0, 71)
ax.set_ylim(0, 41)
ax.set_aspect("equal")
ax.axis("off")


def box(x, y, w, h, fill, edge, r=0.6, lw=0.8, z=3, ls="-"):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                       facecolor=fill, edgecolor=edge, linewidth=lw,
                       zorder=z, linestyle=ls)
    ax.add_patch(p)
    return p


def arrow(x1, y1, x2, y2, color=ARROW, lw=0.9, z=2, ls="-"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                                linestyle=ls, shrinkA=0, shrinkB=0,
                                mutation_scale=7), zorder=z)


def line(xs, ys, color=ARROW, lw=0.9, z=2, ls="-"):
    ax.plot(xs, ys, color=color, lw=lw, linestyle=ls, zorder=z,
            solid_capstyle="round")


def txt(x, y, s, size=6.5, color=S.INK, ha="center", va="center", weight=None):
    ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va,
            zorder=6, fontweight=weight)


# ===========================================================================
# PANEL (a): the pipeline
# ===========================================================================
CY = 32
txt(1.5, 40.0, "(a)", size=8, ha="left", weight="bold")

# --- input image -----------------------------------------------------------
box(3, CY - 3.6, 7.2, 7.2, "white", GREY_EDGE)
ax.add_patch(Polygon([[4.3, CY - 2.2], [6.2, CY + 1.2], [8.1, CY - 2.2]],
                     closed=True, facecolor="#D8D8D8", edgecolor=GREY_EDGE,
                     lw=0.6, zorder=4))
ax.add_patch(Polygon([[6.6, CY - 2.2], [8.0, CY - 0.1], [9.4, CY - 2.2]],
                     closed=True, facecolor="#E8E8E8", edgecolor=GREY_EDGE,
                     lw=0.6, zorder=4))
ax.add_patch(Circle((8.4, CY + 1.4), 0.75, facecolor="#F2F2F2",
                    edgecolor=GREY_EDGE, lw=0.6, zorder=4))
txt(6.6, CY - 5.3, "Input image", size=6.5)
txt(6.6, CY - 6.9, r"$384 \times 384$", size=6.5, color=S.MUTED)

arrow(10.9, CY, 14.4, CY)

# --- frozen encoder stack --------------------------------------------------
N, H, PITCH = 8, 1.95, 1.46
stack_x, stack_w = 15, 12
y0 = CY - (N - 1) * PITCH / 2 - H / 2
for i in range(N):
    box(stack_x, y0 + i * PITCH, stack_w, H, GREY_FILL, GREY_EDGE,
        r=0.35, lw=0.7, z=3 + i)

# padlock, top-right of the stack
lx, ly = stack_x + stack_w - 1.3, y0 + (N - 1) * PITCH + H + 0.9
ax.add_patch(Rectangle((lx - 0.85, ly - 0.75), 1.7, 1.35, facecolor="white",
                       edgecolor=GREY_EDGE, lw=0.8, zorder=12))
ax.add_patch(Arc((lx, ly + 0.6), 1.15, 1.25, theta1=0, theta2=180,
                 edgecolor=GREY_EDGE, lw=0.8, zorder=12))

txt(stack_x + stack_w / 2, CY - 7.6, "SigLIP ViT-SO400M-14-384", size=6.5)
txt(stack_x + stack_w / 2, CY - 9.2, "27 layers, 428.2M parameters, frozen",
    size=6.5, color=S.MUTED)

arrow(stack_x + stack_w + 0.4, CY, stack_x + stack_w + 3.9, CY)

# --- regression head -------------------------------------------------------
HEAD_BOXES = [(31.3, 10.2, r"$1152 \rightarrow 512$"),
              (39.1, 7.6, r"$512 \rightarrow 256$"),
              (46.9, 5.0, r"$256 \rightarrow 1$")]
BW = 6.4
for i, (bx, bh, lab) in enumerate(HEAD_BOXES):
    box(bx, CY - bh / 2, BW, bh, BLUE_FILL, BLUE, r=0.5)
    txt(bx + BW / 2, CY, lab, size=6.2, color="#14466E")
    if i:
        prev = HEAD_BOXES[i - 1]
        arrow(prev[0] + BW, CY, bx, CY, color=BLUE)

txt(38.5, CY - 6.9, "GELU + dropout", size=6, color=S.MUTED)
txt(42.0, CY - 9.2, f"{HEAD:,} trainable", size=6.5, color=S.MUTED)

arrow(46.9 + BW, CY, 55.9, CY, color=BLUE)
ax.add_patch(Circle((58.2, CY), 2.3, facecolor=BLUE, edgecolor=BLUE,
                    lw=0.8, zorder=4))
txt(58.2, CY - 5.3, "Predicted MOS", size=6.5)

# ===========================================================================
# PANEL (b): one self-attention block
# ===========================================================================
box(3, 1.4, 65, 19.0, "white", GREY_EDGE, r=0.8, lw=0.7, ls=(0, (3, 2)), z=1)
txt(1.5, 21.6, "(b)", size=8, ha="left", weight="bold")
txt(4.6, 18.8, "One self-attention block", size=7, ha="left")

MODS = [("Q", 10.5, True), ("K", 27.0, False),
        ("V", 43.5, True), ("O", 60.0, False)]
MW, MH, MY = 4.6, 3.6, 8.0          # grey projection box
AW, AH = 3.9, 1.7                   # adapter boxes

for name, cx, adapted in MODS:
    # main projection
    box(cx - MW / 2, MY, MW, MH, GREY_FILL, GREY_EDGE, r=0.4)
    txt(cx, MY + MH / 2, f"${name}$", size=7.5)

    if not adapted:
        arrow(cx, 4.8, cx, MY)
        arrow(cx, MY + MH, cx, 15.3)
        continue

    # split below, bypass to the right, merge above
    ax_l = cx + 2.6                 # left edge of the adapter column
    line([cx, cx], [4.8, 5.9])
    line([cx, ax_l + AW / 2], [5.9, 5.9])
    arrow(cx, 5.9, cx, MY)
    arrow(ax_l + AW / 2, 5.9, ax_l + AW / 2, MY - 1.0)

    box(ax_l, MY - 1.0, AW, AH, BLUE_FILL, BLUE, r=0.35)
    txt(ax_l + AW / 2, MY - 1.0 + AH / 2, "$A$", size=7, color="#14466E")
    arrow(ax_l + AW / 2, MY - 1.0 + AH, ax_l + AW / 2, MY + 2.1, color=BLUE)
    box(ax_l, MY + 2.1, AW, AH, BLUE_FILL, BLUE, r=0.35)
    txt(ax_l + AW / 2, MY + 2.1 + AH / 2, "$B$", size=7, color="#14466E")

    # merge at the circled plus
    py = 13.2
    line([cx, cx], [MY + MH, py])
    line([ax_l + AW / 2, ax_l + AW / 2], [MY + 2.1 + AH, py], color=BLUE)
    line([ax_l + AW / 2, cx + 0.95], [py, py], color=BLUE)
    ax.add_patch(Circle((cx, py), 0.95, facecolor="white", edgecolor=S.INK,
                        lw=0.8, zorder=5))
    txt(cx, py, "+", size=8)
    arrow(cx, py + 0.95, cx, 15.3)

txt(35.5, 16.7, r"LoRA adapters on $Q$ and $V$,  $r = 8$,  $\alpha = 16$",
    size=6.8)
txt(35.5, 2.8,
    f"{ADAPT:,} trainable, {100 * ADAPT / BACKBONE:.2f}% of backbone"
    "      ·      merged after training, no inference cost",
    size=6.2, color=S.MUTED)

# ===========================================================================
# legend
# ===========================================================================
lx0, ly0 = 3.0, 0.1
box(lx0, ly0, 2.0, 1.1, GREY_FILL, GREY_EDGE, r=0.25)
txt(lx0 + 2.6, ly0 + 0.55, "frozen", size=6.5, ha="left", color=S.MUTED)
box(lx0 + 8.4, ly0, 2.0, 1.1, BLUE_FILL, BLUE, r=0.25)
txt(lx0 + 11.0, ly0 + 0.55, "trained", size=6.5, ha="left", color=S.MUTED)

S.save(fig, "architecture")
print(f"head {HEAD:,} | adapters {ADAPT:,} | "
      f"{100 * ADAPT / BACKBONE:.4f}% of {BACKBONE:,}")
