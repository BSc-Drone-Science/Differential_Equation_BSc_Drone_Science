"""Three explanatory illustrations for Practical 2.

Drawn programmatically with Matplotlib (no AI image model was available).
Output: 300 dpi PNG.
"""
import sys
from pathlib import Path
import numpy as np
from style import *
from matplotlib.patches import (FancyBboxPatch, FancyArrowPatch, Ellipse, Rectangle,
                                Circle, Polygon)
from matplotlib.transforms import Affine2D
import matplotlib.colors as mcolors

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "figures"); OUT.mkdir(exist_ok=True, parents=True)
plt.rcParams["axes.grid"] = False


def sky(ax, x0, x1, y0, y1, top="#cfe3f7", bottom="#f7fbff"):
    grad = np.linspace(0, 1, 256).reshape(-1, 1)
    cmap = mcolors.LinearSegmentedColormap.from_list("s", [bottom, top])
    ax.imshow(grad, extent=[x0, x1, y0, y1], origin="lower", cmap=cmap, aspect="auto", zorder=0)


def drone(ax, x, y, s=1.0, ang=0.0, alpha=1.0, z=10, body=NAVY):
    """Side view of a quadcopter centred at (x, y); s = half-span, ang in degrees."""
    tr = Affine2D().rotate_deg(ang).scale(s).translate(x, y) + ax.transData
    def add(p): p.set_transform(tr); p.set_alpha(alpha); p.set_zorder(z); ax.add_patch(p)
    add(Rectangle((-1.0, -0.04), 2.0, 0.08, fc="#34495e", ec="none"))              # arms
    add(FancyBboxPatch((-0.38, -0.16), 0.76, 0.3, boxstyle="round,pad=0.02,rounding_size=0.1",
                       fc=body, ec="white", lw=0.8))                              # body
    add(Rectangle((-0.12, -0.22), 0.24, 0.07, fc=ORANGE, ec="none"))             # camera
    for sx in (-0.9, 0.9):
        add(Rectangle((sx - 0.07, 0.04), 0.14, 0.16, fc="#2c3e50", ec="none"))   # motor
        add(Ellipse((sx, 0.24), 0.7, 0.07, fc="#85c1e9", ec="#1f618d", lw=0.8))   # rotor disc
        add(Rectangle((sx - 0.02, -0.34), 0.04, 0.3, fc="#566573", ec="none"))    # leg
        add(Rectangle((sx - 0.14, -0.36), 0.28, 0.04, fc="#566573", ec="none"))   # skid


def arrow(ax, p, q, color, lw=3, ms=22, z=20, style="-|>", ls="-"):
    a = FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, lw=lw, color=color,
                        zorder=z, linestyle=ls, shrinkA=0, shrinkB=0)
    ax.add_patch(a); return a


def label(ax, x, y, s, color="k", size=12, **kw):
    ax.text(x, y, s, color=color, fontsize=size, zorder=30,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=color, lw=1.0, alpha=0.95), **kw)


# --------------------------------------------------------------------------
# (a) continuous flight vs discrete time stepping
# --------------------------------------------------------------------------
def path(t):  # a climbing, gently weaving flight path (altitude vs time)
    return 1.0 + 4.2 * np.tanh(0.33 * t) + 0.35 * np.sin(0.9 * t)

fig, axs = plt.subplots(1, 2, figsize=(15, 6.2))
fig.subplots_adjust(wspace=0.06)
for k, ax in enumerate(axs):
    ax.set_xlim(-0.4, 10.6); ax.set_ylim(-0.6, 7.6); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(True); sp.set_color(GREY)
    sky(ax, -0.4, 10.6, -0.6, 7.6)
    ax.add_patch(Rectangle((-0.4, -0.6), 11, 0.6, fc="#a9cf8f", ec="none", zorder=1))
    ax.add_patch(Rectangle((-0.4, -0.02), 11, 0.04, fc="#6e9b4f", ec="none", zorder=1))
    for cx, cy, r in [(2.0, 6.7, 0.35), (2.5, 6.8, 0.45), (3.0, 6.7, 0.32), (7.8, 6.3, 0.3), (8.3, 6.45, 0.42), (8.8, 6.3, 0.3)]:
        ax.add_patch(Circle((cx, cy), r, fc="white", ec="none", alpha=0.9, zorder=1))
tt = np.linspace(0, 10, 600); yy = path(tt)

# left: continuous
ax = axs[0]
from matplotlib.collections import LineCollection
pts = np.array([tt, yy]).T.reshape(-1, 1, 2); segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
lc = LineCollection(segs, cmap=mcolors.LinearSegmentedColormap.from_list("c", ["#9ad0e6", NAVY]),
                    linewidths=5, zorder=5); lc.set_array(tt); ax.add_collection(lc)
for tg, al in [(1.6, 0.18), (3.3, 0.3), (5.0, 0.45), (6.7, 0.65)]:
    drone(ax, tg, path(tg) + 0.55, s=0.42, alpha=al, ang=-6, z=6)
drone(ax, 9.0, path(9.0) + 0.55, s=0.55, ang=-6)
ax.set_title("Continuous real-world flight", fontsize=17, color=NAVY, weight="bold", pad=10)
label(ax, 0.2, 6.75, r"state $y(t)$ exists at  every  instant $t$", NAVY, 13)
label(ax, 3.9, 0.45, r"exact law: $\dfrac{dy}{dt}=f(t,y)$", TEAL, 13)
arrow(ax, (0.2, 0.45 - 0.75), (2.0, -0.3), GREY, lw=0, ms=1)
ax.text(10.4, -0.38, "time $t$ →", ha="right", fontsize=12, color="#2d4a1f", zorder=30)

# right: discrete
ax = axs[1]
ax.plot(tt, yy, color=NAVY, lw=2, ls=(0, (4, 3)), alpha=0.55, zorder=4)
h = 1.25; tn = np.arange(0, 10.01, h)
# simulated RK-like numerical points (tiny deliberate offset) joined by chords
yn = path(tn) + np.r_[0, 0.04 * np.arange(1, len(tn))]
for t0 in tn:
    ax.plot([t0, t0], [0, 7.2], color=GREY, lw=0.8, alpha=0.5, zorder=2)
ax.plot(tn, yn, "-", color=ORANGE, lw=2.2, zorder=6)
ax.plot(tn, yn, "o", ms=11, mfc=ORANGE, mec="white", mew=2, zorder=7)
for i, t0 in enumerate(tn):
    if i % 2 == 0:
        drone(ax, t0, yn[i] + 0.55, s=0.33, alpha=0.9, z=8)
    ax.text(t0, 7.25, f"$t_{{{i}}}$", ha="center", fontsize=12, color=NAVY, zorder=30)
# step bracket
i = 3
ax.annotate("", (tn[i], 6.85), (tn[i + 1], 6.85), arrowprops=dict(arrowstyle="<->", color=RED, lw=2), zorder=30)
ax.text((tn[i] + tn[i + 1]) / 2, 6.45, "$h$", color=RED, ha="center", fontsize=15, weight="bold", zorder=30)
ax.set_title("Discrete time-stepping approximation", fontsize=17, color=NAVY, weight="bold", pad=10)
label(ax, 4.6, 0.45, r"computer stores only $y_n\approx y(t_n)$,  $t_n=t_0+nh$", ORANGE, 13)
label(ax, 5.95, 2.4, "next value from current value\n" + r"$y_{n+1}=y_n+h\,\Phi(t_n,y_n,h)$", NAVY, 12)
ax.text(10.4, -0.38, "time $t$ →", ha="right", fontsize=12, color="#2d4a1f", zorder=30)
# big arrow between panels
fig.patches.append(FancyArrowPatch((0.487, 0.5), (0.523, 0.5), transform=fig.transFigure, arrowstyle="simple",
                                   mutation_scale=40, color=ORANGE, zorder=50))
fig.text(0.505, 0.57, "discretise", ha="center", fontsize=12, color=ORANGE, weight="bold")
fig.savefig(OUT / "ill_continuous_vs_discrete.png", dpi=300); plt.close(fig)

# --------------------------------------------------------------------------
# (b) RK4 four slopes vs Euler drift
# --------------------------------------------------------------------------
lam = 1.0
Y = lambda t: 0.5 * np.exp(lam * t)          # true solution of y' = y, y(0)=0.5
F = lambda t, y: lam * y
fig = plt.figure(figsize=(15, 6.6))
ax = fig.add_axes([0.04, 0.08, 0.5, 0.82]); bx = fig.add_axes([0.60, 0.08, 0.38, 0.82])
for a in (ax, bx):
    for sp in ["top", "right"]: a.spines[sp].set_visible(False)

# left: anatomy of a single RK4 step on [t_n, t_n+h]
t0, y0, h = 0.0, 0.5, 1.2
k1 = F(t0, y0); p2 = y0 + h / 2 * k1; k2 = F(t0 + h / 2, p2)
p3 = y0 + h / 2 * k2; k3 = F(t0 + h / 2, p3); p4 = y0 + h * k3; k4 = F(t0 + h, p4)
yrk = y0 + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4); yeu = y0 + h * k1
tt = np.linspace(-0.1, 1.38, 300)
ax.plot(tt, Y(tt), color=NAVY, lw=3, label="true solution $y(t)$", zorder=3)
ax.axvspan(t0, t0 + h, color=LIGHT, zorder=0)
def seg(tc, yc, k, L, col, lab=None, lw=3):
    d = np.array([1, k]); d = d / np.linalg.norm(d) * L
    arrow(ax, (tc - 0.0 * d[0], yc), (tc + d[0], yc + d[1]), col, lw=lw, ms=18, z=12)
seg(t0, y0, k1, 0.42, RED); seg(t0 + h / 2, p2, k2, 0.42, ORANGE)
seg(t0 + h / 2, p3, k3, 0.42, PURPLE); seg(t0 + h, p4, k4, 0.36, GREEN)
ax.plot([t0, t0 + h / 2], [y0, p2], ":", color=RED, lw=1.6)
ax.plot([t0, t0 + h / 2], [y0, p3], ":", color=ORANGE, lw=1.6)
ax.plot([t0, t0 + h], [y0, p4], ":", color=PURPLE, lw=1.6)
for (tp, yp, c) in [(t0, y0, RED), (t0 + h / 2, p2, ORANGE), (t0 + h / 2, p3, PURPLE), (t0 + h, p4, GREEN)]:
    ax.plot(tp, yp, "o", ms=10, color=c, mec="white", mew=1.5, zorder=14)
ax.plot([t0, t0 + h], [y0, yeu], "--", color=RED, lw=2, alpha=0.8, zorder=4)
ax.plot(t0 + h, yeu, "s", ms=11, color=RED, mec="white", zorder=15)
ax.plot([t0, t0 + h], [y0, yrk], "-", color=TEAL, lw=2.5, zorder=4)
ax.plot(t0 + h, yrk, "*", ms=20, color=TEAL, mec="white", zorder=16)
ax.plot(t0 + h, Y(t0 + h), "o", ms=8, mfc="none", mec=NAVY, mew=2, zorder=17)
label(ax, 0.02, y0 - 0.14, r"$k_1$: slope at the start", RED, 12)
label(ax, 0.62, p2 - 0.2, r"$k_2$: midpoint slope (using $k_1$)", ORANGE, 12)
label(ax, 0.08, p3 + 0.2, r"$k_3$: midpoint slope (using $k_2$)", PURPLE, 12)
label(ax, 0.62, p4 + 0.28, r"$k_4$: end slope (using $k_3$)", GREEN, 12)
label(ax, 1.23, yeu - 0.05, f"Euler $y_{{n+1}}$\nerror {Y(t0+h)-yeu:.3f}", RED, 11)
label(ax, 1.23, yrk - 0.08, f"RK4 $y_{{n+1}}$\nerror {Y(t0+h)-yrk:.4f}", TEAL, 11)
ax.set_xticks([t0, t0 + h / 2, t0 + h]); ax.set_xticklabels(["$t_n$", "$t_n+h/2$", "$t_n+h$"], fontsize=13)
ax.set_yticks([]); ax.set_xlim(-0.12, 1.62); ax.set_ylim(0.25, 2.25)
ax.set_title("One RK4 step: sample four slopes, then average", fontsize=16, color=NAVY, weight="bold")
ax.legend(loc="upper left", fontsize=11, frameon=False)
# weights inset
ix = fig.add_axes([0.42, 0.13, 0.1, 0.15])
ix.bar([1, 2, 3, 4], [1, 2, 2, 1], color=[RED, ORANGE, PURPLE, GREEN], width=0.65)
ix.set_xticks([1, 2, 3, 4]); ix.set_xticklabels(["$k_1$", "$k_2$", "$k_3$", "$k_4$"])
ix.set_yticks([1, 2]); ix.set_title(r"weights $\frac{1}{6}(1,2,2,1)$", fontsize=11)
for sp in ["top", "right"]: ix.spines[sp].set_visible(False)

# right: several steps -> Euler drifts, RK4 stays on curve
H = 0.5; n = 6; tn = np.arange(n + 1) * H
ye = [0.5]; yr = [0.5]
for i in range(n):
    ye.append(ye[-1] + H * F(0, ye[-1]))
    y = yr[-1]; a1 = F(0, y); a2 = F(0, y + H / 2 * a1); a3 = F(0, y + H / 2 * a2); a4 = F(0, y + H * a3)
    yr.append(y + H / 6 * (a1 + 2 * a2 + 2 * a3 + a4))
ttt = np.linspace(0, 3.05, 300)
bx.fill_between(ttt, Y(ttt), np.interp(ttt, tn, ye), color=RED, alpha=0.08)
bx.plot(ttt, Y(ttt), color=NAVY, lw=3, label="true curve")
bx.plot(tn, ye, "s--", color=RED, ms=9, lw=2, label="Euler (1 slope / step)")
bx.plot(tn, yr, "*", color=TEAL, ms=17, mec="white", label="RK4 (4 slopes / step)")
for i in range(n):
    bx.plot([tn[i], tn[i + 1]], [ye[i], ye[i] + H * F(0, ye[i])], color=RED, lw=1)
bx.annotate("Euler drifts off:\nerror grows every step", (tn[-1], ye[-1]), (1.7, 1.2), fontsize=12, color=RED,
            arrowprops=dict(arrowstyle="->", color=RED, lw=1.5))
bx.annotate("RK4 stays on the curve", (tn[-1], yr[-1]), (0.6, 8.2), fontsize=12, color=TEAL,
            arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.5))
bx.set_xticks(tn); bx.set_xticklabels([f"$t_{i}$" for i in range(n + 1)], fontsize=12)
bx.set_yticks([]); bx.set_xlabel("time", fontsize=12)
bx.set_title("Many steps: drift vs accuracy", fontsize=16, color=NAVY, weight="bold")
bx.legend(loc="center left", fontsize=11, frameon=False)
fig.savefig(OUT / "ill_rk4_slopes.png", dpi=300); plt.close(fig)
print("rk4 ill: euler err", Y(h)-yeu, "rk4 err", Y(h)-yrk)

# --------------------------------------------------------------------------
# (c) UAV in flight: thrust, gravity, quadratic drag
# --------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(13, 8.2))
ax.set_xlim(0, 13); ax.set_ylim(0, 8.2); ax.set_aspect("equal"); ax.axis("off")
sky(ax, 0, 13, 0, 8.2, top="#b9d8f2")
# hills
xs = np.linspace(0, 13, 300)
ax.fill_between(xs, 0, 0.9 + 0.35 * np.sin(xs * 0.7) + 0.2 * np.sin(xs * 1.9), color="#9cc58a", zorder=1)
ax.fill_between(xs, 0, 0.55 + 0.2 * np.sin(xs * 1.1 + 1), color="#7fb06d", zorder=1)
# streamlines (relative airflow, coming from upper-right towards lower-left because drone moves up-right)
cx, cy = 5.6, 4.3; pitch = -15
vdir = np.array([np.cos(np.radians(32)), np.sin(np.radians(32))])
nrm = np.array([-vdir[1], vdir[0]])
for off in np.linspace(-2.6, 2.6, 9):
    s = np.linspace(-6, 6, 300)
    pts = np.array([cx, cy]) + np.outer(s, -vdir) + off * nrm
    bulge = 0.55 * np.exp(-(s / 1.3) ** 2) * np.sign(off) * np.exp(-abs(off) / 1.6)
    pts += np.outer(bulge, nrm)
    ax.plot(pts[:, 0], pts[:, 1], color="white", lw=1.6, alpha=0.75, zorder=2)
    j = 80; arrow(ax, tuple(pts[j]), tuple(pts[j + 6]), "white", lw=1.4, ms=12, z=2)
# motion trail
for i, a in enumerate([0.12, 0.2, 0.3]):
    p = np.array([cx, cy]) - (3 - i) * 1.05 * vdir
    drone(ax, *p, s=0.75, ang=pitch, alpha=a, z=3)
drone(ax, cx, cy, s=1.25, ang=pitch, z=10)
# forces from centre of mass
th = np.radians(90 + pitch)
T_end = (cx + 2.7 * np.cos(th), cy + 2.7 * np.sin(th))
arrow(ax, (cx, cy), T_end, GREEN, lw=5, ms=34)
arrow(ax, (cx, cy), (cx, cy - 2.4), RED, lw=5, ms=34)
D_end = (cx - 1.9 * vdir[0], cy - 1.9 * vdir[1])
arrow(ax, (cx, cy), D_end, ORANGE, lw=5, ms=34)
arrow(ax, (cx + 0.3, cy + 0.15), (cx + 0.3 + 2.4 * vdir[0], cy + 0.15 + 2.4 * vdir[1]), NAVY, lw=2.5, ms=22, ls="--")
ax.plot(cx, cy, "o", ms=9, color="white", mec="k", zorder=25)
label(ax, T_end[0] - 1.9, T_end[1] + 0.1, r"Thrust $\mathbf{T}$  (rotors)", GREEN, 15)
label(ax, cx + 0.25, cy - 2.65, r"Weight $m\mathbf{g}$", RED, 15)
label(ax, 0.35, 1.55, "Drag $\\mathbf{D}=-k\\,|\\mathbf{v}|\\,\\mathbf{v}$\nopposes motion, grows as $v^2$", ORANGE, 14)
label(ax, cx + 2.15 * vdir[0] + 0.5, cy + 2.4 * vdir[1] + 0.2, r"velocity $\mathbf{v}$", NAVY, 14)
ax.text(1.0, 7.3, "relative airflow", color="white", fontsize=13, style="italic", zorder=5,
        bbox=dict(boxstyle="round", fc=SKY, ec="none", alpha=0.8))
# equation card
card = FancyBboxPatch((8.65, 4.95), 4.1, 2.95, boxstyle="round,pad=0.1,rounding_size=0.25", fc="white", ec=NAVY, lw=2, zorder=20)
ax.add_patch(card)
ax.text(10.7, 7.55, "Newton's second law", ha="center", fontsize=15, color=NAVY, weight="bold", zorder=21)
ax.text(10.7, 6.85, r"$m\,\dfrac{d\mathbf{v}}{dt}=\mathbf{T}+m\mathbf{g}-k\,|\mathbf{v}|\,\mathbf{v}$", ha="center", fontsize=16, zorder=21)
ax.text(10.7, 6.05, r"$\dfrac{d\mathbf{r}}{dt}=\mathbf{v}$", ha="center", fontsize=16, zorder=21)
ax.text(10.7, 5.25, "nonlinear in $\\mathbf{v}$  →  solve with RK4", ha="center", fontsize=12.5, color=TEAL, zorder=21, style="italic")
# inset drag law
ix = fig.add_axes([0.655, 0.14, 0.2, 0.19])
v = np.linspace(0, 15, 100)
ix.plot(v, 0.05 * v**2, color=ORANGE, lw=2.5, label="$kv^2$ (quadratic)")
ix.plot(v, 0.5 * v, color=GREY, lw=1.5, ls="--", label="$cv$ (linear)")
ix.set_xlabel("speed (m/s)", fontsize=10); ix.set_ylabel("drag (N)", fontsize=10); ix.tick_params(labelsize=9)
ix.legend(fontsize=9, frameon=False); ix.set_facecolor("white"); ix.patch.set_alpha(1.0)
for sp in ["top", "right"]: ix.spines[sp].set_visible(False)
fig.savefig(OUT / "ill_uav_forces.png", dpi=300); plt.close(fig)
print("done illustrations")
