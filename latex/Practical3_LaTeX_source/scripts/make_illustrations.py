"""Three explanatory illustrations for Practical 3 (Simple Harmonic Motion).

Drawn programmatically with Matplotlib: no AI image generator was available, so these are
NOT AI-generated images. Output: 300 dpi PNG files in the folder given on the command line.
  ill_gimbal_isolator.png   (a) cutaway of a camera gimbal on elastomeric isolation balls
  ill_slung_load.png        (b) cargo drone with a swinging slung load (small-angle geometry)
  ill_energy_exchange.png   (c) kinetic <-> potential energy exchange over one cycle
"""
import sys
from pathlib import Path
import numpy as np
from style import *
from matplotlib.patches import (FancyBboxPatch, FancyArrowPatch, Ellipse, Rectangle, Circle,
                                Polygon, Arc, Wedge)
import matplotlib.colors as mcolors

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "../figures"); OUT.mkdir(exist_ok=True, parents=True)
plt.rcParams["axes.grid"] = False
RUBBER = "#3d4f5f"; METAL = "#aab7c4"; DARK = "#2c3e50"; YELLOW = "#f4d03f"


def sky(ax, x0, x1, y0, y1, top="#cfe3f7", bottom="#f7fbff"):
    grad = np.linspace(0, 1, 256).reshape(-1, 1)
    cmap = mcolors.LinearSegmentedColormap.from_list("s", [bottom, top])
    ax.imshow(grad, extent=[x0, x1, y0, y1], origin="lower", cmap=cmap, aspect="auto", zorder=0)


def arrow(ax, p, q, color, lw=3, ms=22, z=20, style="-|>", ls="-"):
    a = FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, lw=lw, color=color,
                        zorder=z, linestyle=ls, shrinkA=0, shrinkB=0)
    ax.add_patch(a); return a


def label(ax, x, y, s, color="k", size=12, ha="left", va="center", **kw):
    ax.text(x, y, s, color=color, fontsize=size, zorder=40, ha=ha, va=va,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=color, lw=1.0, alpha=0.96), **kw)


def spring(ax, x, y0, y1, n=7, w=0.25, color=DARK, lw=2.0, z=15):
    """Vertical zig-zag spring from (x, y0) to (x, y1)."""
    ys = np.linspace(y0, y1, 2 * n + 3)
    xs = np.full_like(ys, x)
    xs[2:-2:2] = x - w; xs[3:-2:2] = x + w
    ax.plot(xs, ys, color=color, lw=lw, zorder=z, solid_joinstyle="round")


# ===================================================================================
# (a) camera gimbal on elastomeric vibration-isolation balls (cutaway)
# ===================================================================================
def gimbal():
    fig = plt.figure(figsize=(15, 9.2))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 15); ax.set_ylim(0, 9.2); ax.axis("off")
    sky(ax, 0, 15, 0, 9.2)

    # ---- drone body (front section, cut) -------------------------------------------
    ax.add_patch(FancyBboxPatch((1.2, 6.55), 8.0, 1.25, boxstyle="round,pad=0.05,rounding_size=0.35",
                                fc=NAVY, ec="white", lw=1.5, zorder=5))
    ax.text(5.2, 7.18, "drone airframe (bottom plate)", color="white", ha="center", va="center",
            fontsize=13, zorder=6, fontweight="bold")
    for xa, s in [(0.25, -1), (10.15, 1)]:  # arms going to the motors
        ax.add_patch(Rectangle((min(xa, xa + 0.0), 7.05), 1.0, 0.3, fc="#34495e", zorder=4))
    for xm in (0.6, 10.7):
        ax.add_patch(Rectangle((xm - 0.2, 7.35), 0.4, 0.45, fc=DARK, zorder=5))
        ax.add_patch(Ellipse((xm, 7.92), 2.2, 0.16, fc="#85c1e9", ec="#1f618d", lw=1, zorder=6))
    # propeller vibration symbols
    for xm in (0.6, 10.7):
        for r in (0.35, 0.6, 0.85):
            ax.add_patch(Arc((xm, 8.4), 2 * r, 2 * r * 0.55, theta1=20, theta2=160, color=RED,
                             lw=1.6, zorder=6, alpha=0.75))
    label(ax, 11.6, 8.55, "propeller vibration\n(blade-pass 100–200 Hz)", RED, 12)

    # ---- upper (drone-side) mounting plate -----------------------------------------
    ax.add_patch(Rectangle((2.0, 6.15), 6.4, 0.35, fc=METAL, ec=DARK, lw=1.2, zorder=7))
    ax.add_patch(Rectangle((2.0, 6.15), 6.4, 0.35, fill=False, hatch="////", ec="#7f8c8d", lw=0, zorder=8))

    # ---- lower (gimbal-side) plate, displaced slightly downward (moving mass) ---------
    yl = 4.55
    # ghost positions of the isolated plate (oscillation)
    for dy, al in [(0.32, 0.18), (-0.32, 0.18)]:
        ax.add_patch(Rectangle((2.0, yl + dy), 6.4, 0.35, fc=TEAL, ec="none", alpha=al, zorder=6))
    ax.add_patch(Rectangle((2.0, yl), 6.4, 0.35, fc="#b8d8dc", ec=DARK, lw=1.2, zorder=9))
    ax.add_patch(Rectangle((2.0, yl), 6.4, 0.35, fill=False, hatch="\\\\\\\\", ec="#7f9fa4", lw=0, zorder=9))

    # ---- elastomeric balls (cut in half to show the rubber) -----------------------
    for xb in (2.9, 7.5):
        ax.add_patch(Rectangle((xb - 0.08, yl + 0.35), 0.16, 1.45, fc="#7f8c8d", zorder=8))  # pin
        ax.add_patch(Ellipse((xb, 5.52), 1.25, 1.32, fc=RUBBER, ec="black", lw=1.2, zorder=10))
        ax.add_patch(Ellipse((xb, 5.52), 0.70, 0.78, fc="#5d7488", ec="none", zorder=11))
        ax.add_patch(Wedge((xb, 5.52), 0.66, 90, 270, fc="#f0b27a", ec="black", lw=0.8, zorder=12,
                           alpha=0.95))  # cutaway face
        for k in range(5):
            yy = 5.0 + 0.22 * k
            ax.plot([xb - 0.55, xb - 0.05], [yy, yy + 0.08], color="#c0803f", lw=0.8, zorder=13)
    label(ax, 0.25, 5.35, "elastomeric\nisolation ball\n(cutaway)", RUBBER, 12)
    arrow(ax, (1.65, 5.4), (2.25, 5.45), RUBBER, lw=1.8, ms=14)

    # ---- gimbal yoke, motors and camera hanging from lower plate ---------------------
    ax.add_patch(Rectangle((4.95, 3.65), 0.5, 0.9, fc=DARK, zorder=9))                  # yaw motor
    ax.add_patch(Circle((5.2, 3.6), 0.38, fc="#566573", ec="black", zorder=10))
    ax.add_patch(Polygon([[4.0, 3.45], [6.4, 3.45], [6.4, 2.0], [6.1, 2.0], [6.1, 3.15],
                          [4.3, 3.15], [4.3, 2.0], [4.0, 2.0]], fc="#566573", ec="black", zorder=9))
    ax.add_patch(Circle((6.25, 2.25), 0.3, fc=DARK, ec="black", zorder=11))           # pitch motor
    ax.add_patch(FancyBboxPatch((4.55, 1.55), 1.35, 1.2, boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc="#1c2833", ec="black", zorder=10))                 # camera body
    ax.add_patch(Circle((5.22, 2.15), 0.42, fc="#34495e", ec="#aeb6bf", lw=2, zorder=11))
    ax.add_patch(Circle((5.22, 2.15), 0.2, fc="#5dade2", ec="black", zorder=12))
    label(ax, 6.9, 2.3, "3-axis gimbal + camera\n(isolated mass $m$)", TEAL, 12)

    # ---- displacement x and restoring force ---------------------------------------
    ax.plot([8.6, 9.6], [yl + 0.175, yl + 0.175], color=GREY, lw=1, ls="--", zorder=8)
    ax.plot([8.6, 9.6], [yl + 0.175 - 0.32, yl + 0.175 - 0.32], color=GREY, lw=1, ls=":", zorder=8)
    arrow(ax, (9.3, yl + 0.175), (9.3, yl - 0.15), NAVY, lw=2, ms=14, style="<|-|>")
    ax.text(9.45, yl + 0.02, "$x$", fontsize=15, color=NAVY, va="center")
    arrow(ax, (8.9, yl - 0.6), (8.9, yl + 0.55), GREEN, lw=4, ms=24)
    label(ax, 9.75, 3.85, "restoring force\n$F=-kx$ pulls the plate\nback to equilibrium", GREEN, 12)
    ax.text(9.7, yl + 0.175, "equilibrium", fontsize=11, color=GREY, va="center")
    ax.text(9.7, yl - 0.145, "displaced", fontsize=11, color=GREY, va="center")

    # ---- inset: equivalent spring-mass model ----------------------------------------
    ins = fig.add_axes([0.735, 0.03, 0.24, 0.34]); ins.set_xlim(0, 4); ins.set_ylim(0, 5.2); ins.axis("off")
    ins.add_patch(FancyBboxPatch((0.05, 0.05), 3.9, 5.05, boxstyle="round,pad=0.02,rounding_size=0.2",
                                 fc="white", ec=NAVY, lw=1.6))
    ins.text(2.0, 4.75, "Equivalent model", ha="center", fontsize=13, color=NAVY, fontweight="bold")
    ins.add_patch(Rectangle((0.6, 4.05), 2.8, 0.22, fc=METAL, ec=DARK))
    ins.add_patch(Rectangle((0.6, 4.05), 2.8, 0.22, fill=False, hatch="////", ec="#7f8c8d", lw=0))
    for xs in (1.3, 2.7):
        spring(ins, xs, 4.05, 2.55, n=6, w=0.18, lw=1.8)
    ins.add_patch(Rectangle((0.9, 1.75), 2.2, 0.8, fc=TEAL, ec=DARK, lw=1.2))
    ins.text(2.0, 2.15, "$m$", color="white", ha="center", va="center", fontsize=16)
    ins.text(3.25, 3.3, "$k$", fontsize=15, color=DARK, va="center")
    ins.text(2.0, 1.0, r"$m\ddot{x}+kx=0$", ha="center", fontsize=15, color=NAVY)
    ins.text(2.0, 0.42, r"$\omega_0=\sqrt{k/m}$", ha="center", fontsize=14, color=TEAL)

    ax.text(0.25, 0.35, "Programmatic illustration (Python/Matplotlib), not AI-generated.",
            fontsize=10, color=GREY, style="italic")
    fig.savefig(OUT / "ill_gimbal_isolator.png", dpi=300); plt.close(fig)


# ===================================================================================
# (b) cargo drone with slung load, small-angle geometry
# ===================================================================================
def drone_front(ax, x, y, s=1.0, z=10):
    ax.add_patch(Rectangle((x - 2.6 * s, y - 0.06 * s), 5.2 * s, 0.14 * s, fc="#34495e", zorder=z))
    ax.add_patch(FancyBboxPatch((x - 0.95 * s, y - 0.35 * s), 1.9 * s, 0.62 * s,
                                boxstyle="round,pad=0.02,rounding_size=0.2", fc=NAVY, ec="white",
                                lw=1.2, zorder=z + 1))
    for sx in (-2.35, 2.35):
        ax.add_patch(Rectangle((x + (sx - 0.12) * s, y + 0.08 * s), 0.24 * s, 0.3 * s, fc=DARK, zorder=z))
        ax.add_patch(Ellipse((x + sx * s, y + 0.45 * s), 1.9 * s, 0.13 * s, fc="#85c1e9", ec="#1f618d",
                             lw=1, zorder=z + 1))
        ax.add_patch(Rectangle((x + (sx * 0.55 - 0.04) * s, y - 0.75 * s), 0.08 * s, 0.45 * s,
                               fc="#566573", zorder=z))
        ax.add_patch(Rectangle((x + (sx * 0.55 - 0.3) * s, y - 0.8 * s), 0.6 * s, 0.07 * s,
                               fc="#566573", zorder=z))
    ax.add_patch(Circle((x, y - 0.45 * s), 0.13 * s, fc=ORANGE, ec="black", zorder=z + 2))  # hook


def slung():
    fig = plt.figure(figsize=(15, 9.6))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 15); ax.set_ylim(0, 9.6); ax.axis("off")
    sky(ax, 0, 15, 0, 9.6)
    # ground and delivery zone
    ax.add_patch(Rectangle((0, 0), 15, 0.7, fc="#7fb069", zorder=1))
    ax.add_patch(Ellipse((5.0, 0.62), 3.2, 0.3, fc="white", ec=ORANGE, lw=2, zorder=2))
    ax.text(5.0, 0.25, "drop zone", ha="center", color="white", fontsize=11, zorder=3)
    px, py = 5.0, 8.0                     # pivot (hook)
    drone_front(ax, px, py + 0.45, 1.0)
    label(ax, 8.5, 8.85, "cargo drone hovering (pivot fixed)", NAVY, 12)
    L = 5.2; th0 = np.radians(16)          # drawn angle exaggerated for clarity
    # vertical reference and arc
    ax.plot([px, px], [py, py - L - 0.6], color=GREY, ls="--", lw=1.3, zorder=4)
    tt = np.linspace(-th0, th0, 100)
    ax.plot(px + L * np.sin(tt), py - L * np.cos(tt), color=ORANGE, lw=2.2, ls=(0, (6, 3)), zorder=4)
    # ghost payloads at the turning points and the centre
    for th, al in [(-th0, 0.25)]:
        bx, by = px + L * np.sin(th), py - L * np.cos(th)
        ax.plot([px, bx], [py, by], color="#566573", lw=1.5, alpha=al + 0.2, zorder=5)
        ax.add_patch(FancyBboxPatch((bx - 0.55, by - 0.95), 1.1, 0.95, boxstyle="round,pad=0.02",
                                    fc="#d4a373", ec="#7f5539", alpha=al, zorder=5))
    # current payload at +theta
    th = th0; bx, by = px + L * np.sin(th), py - L * np.cos(th)
    ax.plot([px, bx], [py, by], color="#2c3e50", lw=2.5, zorder=8)
    box = Polygon([[bx - 0.55, by], [bx + 0.55, by], [bx + 0.55, by - 0.95], [bx - 0.55, by - 0.95]],
                  fc="#d4a373", ec="#7f5539", lw=1.5, zorder=9)
    ax.add_patch(box)
    ax.text(bx + 0.7, by - 0.25, "payload $m$", ha="left", va="center", fontsize=12, zorder=10)
    # length label
    ax.text(px + 0.5 * L * np.sin(th) + 0.25, py - 0.5 * L * np.cos(th), "$L$", fontsize=18,
            color=DARK, zorder=10)
    # angle arc
    ax.add_patch(Arc((px, py), 2.6, 2.6, theta1=-90, theta2=-90 + np.degrees(th), color=RED, lw=2,
                     zorder=10))
    ax.text(px + 0.3, py - 1.7, r"$\theta$", fontsize=18, color=RED, zorder=10)
    # forces on the payload
    cx, cy = bx, by - 0.48
    arrow(ax, (cx, cy), (cx, cy - 1.25), RED, lw=3)
    ax.text(cx + 0.15, cy - 1.15, "$mg$", fontsize=15, color=RED, zorder=30)
    ux, uy = -np.sin(th), np.cos(th)
    arrow(ax, (bx, by), (bx + 1.4 * ux, by + 1.4 * uy), GREEN, lw=3)
    ax.text(bx + 1.4 * ux - 0.55, by + 1.4 * uy, "$T$", fontsize=15, color=GREEN, zorder=30)
    tx, ty = -np.cos(th), -np.sin(th)       # restoring tangential direction
    arrow(ax, (cx, cy), (cx + 1.5 * tx, cy + 1.5 * ty), PURPLE, lw=3)
    ax.text(cx + 1.5 * tx - 0.1, cy + 1.5 * ty + 0.4, r"$-mg\sin\theta$", ha="center", fontsize=14,
            color=PURPLE, zorder=30)
    # arc length s and horizontal offset
    ax.annotate("", xy=(bx, 1.75), xytext=(px, 1.75),
                arrowprops=dict(arrowstyle="<|-|>", color=NAVY, lw=1.6))
    ax.text(px - 0.15, 1.75, r"$x = L\sin\theta \approx L\theta$", ha="right", va="center", fontsize=13,
            color=NAVY)
    label(ax, 1.0, 3.7, "swing arc\n$s=L\\theta$", ORANGE, 12)
    # equation panel
    ax.add_patch(FancyBboxPatch((9.6, 4.35), 5.05, 3.55, boxstyle="round,pad=0.05,rounding_size=0.25",
                                fc="white", ec=NAVY, lw=2, zorder=20))
    ax.text(12.12, 7.45, "Slung-load pendulum", ha="center", fontsize=15, color=NAVY,
            fontweight="bold", zorder=21)
    ax.text(12.12, 6.65, r"$\ddot{\theta}+\dfrac{g}{L}\sin\theta=0$", ha="center", fontsize=16, zorder=21)
    ax.text(12.12, 5.85, r"small angle: $\sin\theta\approx\theta$", ha="center", fontsize=13,
            color=TEAL, zorder=21)
    ax.text(12.12, 5.15, r"$\ddot{\theta}+\omega_0^2\,\theta=0,\quad \omega_0=\sqrt{g/L}$",
            ha="center", fontsize=15, zorder=21)
    ax.text(12.12, 4.6, r"$T_0 = 2\pi\sqrt{L/g}$ (independent of $m$)", ha="center", fontsize=12.5,
            color=GREY, zorder=21)
    # inset: sin(theta) vs theta
    ins = fig.add_axes([0.665, 0.10, 0.30, 0.30])
    thd = np.linspace(0, 60, 200); thr = np.radians(thd)
    ins.plot(thd, thr, color=TEAL, lw=2, label=r"$\theta$ (rad)")
    ins.plot(thd, np.sin(thr), color=ORANGE, lw=2, label=r"$\sin\theta$")
    ins.axvspan(0, 10, color=GREEN, alpha=0.12)
    ins.text(1, 0.8, "error < 0.6 %\nfor $\\theta<10^\\circ$", fontsize=10, color=GREEN)
    ins.set_xlabel(r"angle $\theta$ (degrees)", fontsize=10); ins.tick_params(labelsize=9)
    ins.legend(fontsize=9, loc="lower right"); ins.grid(alpha=0.3)
    ax.text(0.25, 9.25, "Programmatic illustration (Python/Matplotlib), not AI-generated. "
            "Angle exaggerated for clarity.", fontsize=10, color=GREY, style="italic")
    fig.savefig(OUT / "ill_slung_load.png", dpi=300); plt.close(fig)


# ===================================================================================
# (c) KE <-> PE exchange across one full cycle
# ===================================================================================
def energy():
    fig = plt.figure(figsize=(15, 9.4))
    top = fig.add_axes([0.03, 0.40, 0.94, 0.56]); top.set_xlim(-0.6, 16.6); top.set_ylim(-1.3, 6.2)
    top.axis("off")
    phases = np.arange(9) / 8                      # t/T = 0, 1/8, ..., 1
    A = 0.9
    for i, p in enumerate(phases):
        xc = 2.0 * i                               # column centre
        x = A * np.cos(2 * np.pi * p)
        v = -np.sin(2 * np.pi * p)                 # normalised velocity
        ke, pe = np.sin(2 * np.pi * p)**2, np.cos(2 * np.pi * p)**2
        # wall and horizontal spring (vertical layout per column: wall on top)
        top.add_patch(Rectangle((xc - 0.8, 5.55), 1.6, 0.18, fc=METAL, ec=DARK))
        top.add_patch(Rectangle((xc - 0.8, 5.55), 1.6, 0.18, fill=False, hatch="////", ec="#7f8c8d", lw=0))
        ym = 3.6 - x                               # mass position (down = +x displayed downward)
        spring(top, xc, 5.55, ym + 0.32, n=6, w=0.22, lw=1.5)
        top.add_patch(FancyBboxPatch((xc - 0.42, ym - 0.32), 0.84, 0.64, boxstyle="round,pad=0.02",
                                     fc=TEAL, ec=DARK, zorder=10))
        top.plot([xc - 0.9, xc + 0.9], [3.6, 3.6], color=GREY, ls=":", lw=1)   # equilibrium
        if abs(v) > 0.05:
            arrow(top, (xc + 0.62, ym), (xc + 0.62, ym - 0.75 * v), NAVY, lw=2, ms=13)
        # energy bars
        top.add_patch(Rectangle((xc - 0.55, -0.9), 0.45, 2.2 * ke, fc=ORANGE, ec="none"))
        top.add_patch(Rectangle((xc + 0.1, -0.9), 0.45, 2.2 * pe, fc=PURPLE, ec="none"))
        top.add_patch(Rectangle((xc - 0.6, -0.9), 1.2, 2.2, fill=False, ec=GREY, lw=0.6, ls="--"))
        top.text(xc - 0.325, 1.42, "$K$", ha="center", fontsize=11, color=ORANGE)
        top.text(xc + 0.325, 1.42, "$U$", ha="center", fontsize=11, color=PURPLE)
        frac = ["0", "T/8", "T/4", "3T/8", "T/2", "5T/8", "3T/4", "7T/8", "T"][i]
        top.text(xc, -1.25, f"$t={frac}$", ha="center", fontsize=12)
    top.text(-0.55, 3.6, "equilibrium", fontsize=9, color=GREY, rotation=90, va="center")
    top.text(8.0, 6.05, "One full oscillation: the mass, its velocity (blue arrow) and the energy bars",
             ha="center", fontsize=14, color=NAVY, fontweight="bold")
    # bottom: energy curves
    ax = fig.add_axes([0.08, 0.13, 0.86, 0.23])
    tt = np.linspace(0, 1, 400)
    ax.fill_between(tt, 0, np.cos(2 * np.pi * tt)**2, color=PURPLE, alpha=0.25)
    ax.fill_between(tt, np.cos(2 * np.pi * tt)**2, 1, color=ORANGE, alpha=0.25)
    ax.plot(tt, np.sin(2 * np.pi * tt)**2, color=ORANGE, lw=2.4, label=r"kinetic $K=\frac{1}{2}mv^2$")
    ax.plot(tt, np.cos(2 * np.pi * tt)**2, color=PURPLE, lw=2.4, label=r"potential $U=\frac{1}{2}kx^2$")
    ax.plot(tt, np.ones_like(tt), color=NAVY, lw=2.4, ls="--", label=r"total $E=K+U=\frac{1}{2}kA^2$")
    for p in phases:
        ax.axvline(p, color=GREY, lw=0.6, ls=":")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.12)
    ax.set_xticks(phases); ax.set_xticklabels(["0", "T/8", "T/4", "3T/8", "T/2", "5T/8", "3T/4", "7T/8", "T"])
    ax.set_ylabel("energy / $E$"); ax.set_xlabel("time")
    ax.legend(loc="upper center", ncol=3, fontsize=11, bbox_to_anchor=(0.5, -0.32), frameon=False)
    fig.text(0.99, 0.005, "Energy changes form twice per period; the total never changes.",
             ha="right", fontsize=10.5, color=GREY, style="italic")
    fig.text(0.01, 0.005, "Programmatic illustration (Python/Matplotlib), not AI-generated.",
             fontsize=10, color=GREY, style="italic")
    fig.savefig(OUT / "ill_energy_exchange.png", dpi=300); plt.close(fig)


if __name__ == "__main__":
    gimbal(); slung(); energy()
    print("illustrations written to", OUT)
