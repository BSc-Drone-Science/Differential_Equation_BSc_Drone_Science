"""Render the three explanatory illustrations for Practical 1.

These are drawn programmatically with Matplotlib (and schemdraw for the
circuit), not produced by an AI image model.  Output: 300 dpi PNG files.
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import (FancyBboxPatch, FancyArrowPatch, Ellipse,
                                Rectangle, Circle, Polygon)
import schemdraw
import schemdraw.elements as elm

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "figures")
OUT.mkdir(parents=True, exist_ok=True)

from matplotlib import font_manager
import glob as _glob
for _f in _glob.glob("/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyrepagella-*.otf"):
    font_manager.fontManager.addfont(_f)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["TeX Gyre Pagella", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 11,
})

NAVY = "#12355b"
TEAL = "#0f7c8c"
ORANGE = "#e07a1f"
RED = "#c0392b"
GREEN = "#2e8b57"
SKY = "#4a90d9"
LIGHT = "#eef4fa"
GREY = "#5d6d7e"


# ---------------------------------------------------------------------------
# (a) Integrating-factor infographic
# ---------------------------------------------------------------------------
def card(ax, x, y, w, h, title, num, color, face):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.18",
                                fc=face, ec=color, lw=2.2, zorder=1))
    ax.add_patch(FancyBboxPatch((x, y + h - 0.55), w, 0.55,
                                boxstyle="round,pad=0.02,rounding_size=0.18",
                                fc=color, ec=color, lw=2.2, zorder=2))
    ax.add_patch(Circle((x + 0.38, y + h - 0.275), 0.2, fc="white", ec="none", zorder=3))
    ax.text(x + 0.38, y + h - 0.28, str(num), ha="center", va="center", color=color,
            fontsize=13, weight="bold", zorder=4)
    ax.text(x + 0.72, y + h - 0.28, title, ha="left", va="center", color="white",
            fontsize=12.5, weight="bold", zorder=4)


def arrow(ax, p, q, color=GREY, lw=2.5, rad=0.0, ms=22):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, lw=lw,
                                 color=color, connectionstyle=f"arc3,rad={rad}", zorder=5))


def illustration_if():
    fig = plt.figure(figsize=(11, 7.6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 7.6)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(5.5, 7.25, "How the Integrating Factor Works", ha="center", va="center",
            fontsize=19, weight="bold", color=NAVY)
    ax.text(5.5, 6.85, "Multiply once by  $\\mu(x)=e^{\\int P(x)\\,dx}$  and the left side collapses into ONE derivative",
            ha="center", va="center", fontsize=12, color=GREY, style="italic")

    # Card 1 ------------------------------------------------------------
    card(ax, 0.3, 3.75, 4.9, 2.8, "The 'messy' linear ODE", 1, RED, "#fdf0ee")
    ax.text(2.75, 5.35, "$\\dfrac{dy}{dx}+P(x)\\,y=Q(x)$", ha="center", va="center", fontsize=20)
    ax.text(2.75, 4.5, "Two unlike terms on the left:\n$y'$ and $P\\,y$ are not the derivative of\nanything obvious, so we cannot integrate yet.",
            ha="center", va="center", fontsize=10.5, color="#5b2c25")

    # Card 2 ------------------------------------------------------------
    card(ax, 5.8, 3.75, 4.9, 2.8, "Multiply by the magic factor", 2, ORANGE, "#fef5ea")
    ax.text(8.25, 5.55, "$\\mu=e^{\\int P\\,dx}\\;\\;\\Rightarrow\\;\\;\\mu' = P\\,\\mu$",
            ha="center", va="center", fontsize=16, color="#7a3e06")
    ax.text(8.25, 4.8, "$\\mu\\,y' \\;+\\; \\mu P\\,y \\;=\\; \\mu\\,Q$", ha="center", va="center", fontsize=18)
    ax.text(8.25, 4.15, "Key property: the derivative of $\\mu$\nis exactly $P\\mu$, the coefficient of $y$.",
            ha="center", va="center", fontsize=10.5, color="#7a3e06")

    # Card 3 ------------------------------------------------------------
    card(ax, 0.3, 0.35, 4.9, 2.95, "Spot the product rule", 3, TEAL, "#ebf7f8")
    # puzzle pieces
    ax.add_patch(FancyBboxPatch((0.65, 1.95), 1.35, 0.6, boxstyle="round,pad=0.03,rounding_size=0.12",
                                fc=SKY, ec="none", alpha=0.9, zorder=3))
    ax.text(1.325, 2.25, "$\\mu\\,y'$", ha="center", va="center", fontsize=17, color="white", zorder=4)
    ax.text(2.2, 2.25, "+", ha="center", va="center", fontsize=20, color=NAVY, zorder=4)
    ax.add_patch(FancyBboxPatch((2.4, 1.95), 1.35, 0.6, boxstyle="round,pad=0.03,rounding_size=0.12",
                                fc=ORANGE, ec="none", alpha=0.9, zorder=3))
    ax.text(3.075, 2.25, "$\\mu'\\,y$", ha="center", va="center", fontsize=17, color="white", zorder=4)
    ax.text(4.45, 2.25, "= ?", ha="center", va="center", fontsize=15, color=TEAL, weight="bold")
    ax.add_patch(FancyBboxPatch((1.0, 0.65), 3.5, 0.75, boxstyle="round,pad=0.03,rounding_size=0.15",
                                fc=TEAL, ec="none", zorder=3))
    ax.text(2.75, 1.02, "$\\dfrac{d}{dx}[\\mu\\,y]$", ha="center", va="center", fontsize=19,
            color="white", zorder=4)
    arrow(ax, (1.325, 1.9), (2.1, 1.45), color=SKY, ms=16, lw=2)
    arrow(ax, (3.075, 1.9), (3.4, 1.45), color=ORANGE, ms=16, lw=2)

    # Card 4 ------------------------------------------------------------
    card(ax, 5.8, 0.35, 4.9, 2.95, "Integrate and divide", 4, GREEN, "#edf7f1")
    ax.text(8.25, 2.25, "$\\mu\\,y = \\int \\mu\\,Q\\,dx + C$",
            ha="center", va="center", fontsize=17)
    ax.add_patch(FancyBboxPatch((6.25, 0.6), 4.0, 0.95, boxstyle="round,pad=0.03,rounding_size=0.15",
                                fc="white", ec=GREEN, lw=2, zorder=3))
    ax.text(8.25, 1.07, "$y(x)=\\dfrac{1}{\\mu(x)}[\\int \\mu Q\\,dx + C]$",
            ha="center", va="center", fontsize=17, color="#1d5236", zorder=4)

    # flow arrows between cards
    arrow(ax, (5.22, 5.15), (5.78, 5.15), color=NAVY, ms=26, lw=3)
    arrow(ax, (8.2, 3.72), (2.9, 3.33), color=NAVY, ms=26, lw=3, rad=-0.08)
    arrow(ax, (5.22, 1.8), (5.78, 1.8), color=NAVY, ms=26, lw=3)
    ax.text(9.55, 3.52, "rewrite the left side using $\\mu' = P\\mu$", ha="center", va="center", fontsize=10,
            color=NAVY, style="italic", bbox=dict(fc="white", ec="none", pad=1))

    fig.savefig(OUT / "ai_if_infographic.png", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# (b) Quadcopter ascending through air with linear-drag streamlines
# ---------------------------------------------------------------------------
def ellipse_streamfunction(X, Y, A=2.35, B=0.75, U=1.0):
    """Stream function of uniform flow in the -y direction past an ellipse
    (semi-axes A horizontally, B vertically), via the Joukowski map."""
    R = 0.5 * (A + B)
    c2 = 0.5 * (A - B) * R
    z = X + 1j * Y
    s = np.sqrt(z * z - 4 * c2 + 0j)
    z1 = 0.5 * (z + s)
    z2 = 0.5 * (z - s)
    zeta = np.where(np.abs(z1) >= np.abs(z2), z1, z2)
    alpha = -np.pi / 2               # free stream pointing down (drone frame)
    F = U * (zeta * np.exp(-1j * alpha) + R ** 2 * np.exp(1j * alpha) / zeta)
    psi = F.imag
    inside = (X / A) ** 2 + (Y / B) ** 2 < 1.0
    return np.ma.array(psi, mask=inside)


def draw_quadcopter(ax, x0=0.0, y0=0.0):
    z = 10
    # arms
    ax.add_patch(Rectangle((x0 - 2.05, y0 + 0.05), 4.1, 0.16, fc="#2c3e50", ec="#1b2631", lw=1, zorder=z))
    # motors
    for sx in (-1, 1):
        mx = x0 + sx * 1.95
        ax.add_patch(FancyBboxPatch((mx - 0.13, y0 + 0.2), 0.26, 0.28,
                                    boxstyle="round,pad=0.01,rounding_size=0.05",
                                    fc="#7f8c8d", ec="#34495e", lw=1, zorder=z + 1))
        ax.add_patch(Rectangle((mx - 0.025, y0 + 0.48), 0.05, 0.1, fc="#34495e", zorder=z + 1))
        # spinning rotor disc
        ax.add_patch(Ellipse((mx, y0 + 0.6), 1.5, 0.16, fc="#aed6f1", ec="#2e86c1",
                             lw=1.2, alpha=0.75, zorder=z + 2))
        ax.plot([mx - 0.72, mx + 0.72], [y0 + 0.6, y0 + 0.6], color="#1b4f72", lw=2.2,
                solid_capstyle="round", zorder=z + 3)
        # rotor wash curls
        for k in (-1, 1):
            ax.annotate("", xy=(mx + k * 0.55, y0 + 0.78), xytext=(mx + k * 0.15, y0 + 0.78),
                        arrowprops=dict(arrowstyle="->", color="#2e86c1", lw=1,
                                        connectionstyle=f"arc3,rad={0.5 * k}"), zorder=z + 3)
        # landing legs
        ax.plot([mx - 0.25 * sx, mx - 0.45 * sx], [y0 + 0.05, y0 - 0.5], color="#2c3e50", lw=2.2, zorder=z)
    # central body
    ax.add_patch(FancyBboxPatch((x0 - 0.62, y0 - 0.12), 1.24, 0.5,
                                boxstyle="round,pad=0.02,rounding_size=0.18",
                                fc="#e67e22", ec="#a04000", lw=1.5, zorder=z + 2))
    ax.add_patch(FancyBboxPatch((x0 - 0.42, y0 + 0.36), 0.84, 0.14,
                                boxstyle="round,pad=0.01,rounding_size=0.06",
                                fc="#34495e", ec="none", zorder=z + 2))  # battery
    ax.text(x0, y0 + 0.12, "UAV", ha="center", va="center", color="white", fontsize=9,
            weight="bold", zorder=z + 3)
    # camera gimbal
    ax.add_patch(Rectangle((x0 - 0.06, y0 - 0.28), 0.12, 0.16, fc="#2c3e50", zorder=z + 1))
    ax.add_patch(Circle((x0, y0 - 0.38), 0.14, fc="#1b2631", ec="#5d6d7e", zorder=z + 2))
    ax.add_patch(Circle((x0, y0 - 0.38), 0.06, fc="#5dade2", zorder=z + 3))
    # skid bars
    for sx in (-1, 1):
        ax.plot([x0 + sx * 1.35, x0 + sx * 1.75], [y0 - 0.5, y0 - 0.5], color="#2c3e50", lw=2.4,
                solid_capstyle="round", zorder=z)


def illustration_drone():
    fig = plt.figure(figsize=(10, 8.2))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    xmin, xmax, ymin, ymax = -5.2, 5.2, -4.6, 4.0
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal")
    ax.axis("off")

    # sky gradient background
    grad = np.linspace(0, 1, 256)[:, None]
    ax.imshow(grad, extent=[xmin, xmax, ymin, ymax], origin="lower",
              cmap=matplotlib.colors.LinearSegmentedColormap.from_list("sky", ["#f4f9fd", "#d6e9f8"]),
              aspect="auto", zorder=0)

    # streamlines of relative airflow (contours of stream function)
    xs = np.linspace(xmin, xmax, 600)
    ys = np.linspace(ymin + 0.9, ymax - 0.55, 600)
    X, Y = np.meshgrid(xs, ys)
    psi = ellipse_streamfunction(X, Y - 0.15)
    levels = np.linspace(-4.75, 4.75, 20)
    ax.contour(X, Y, psi, levels=levels, colors="#5b8db8", linewidths=1.1, linestyles="solid", alpha=0.85, zorder=2)
    # direction arrows on streamlines (air moves DOWN relative to an ascending drone)
    for xa in (-4.3, -3.35, -2.6, 2.6, 3.35, 4.3):
        for ya in (2.6, -2.7):
            ax.annotate("", xy=(xa, ya - 0.25), xytext=(xa, ya + 0.15),
                        arrowprops=dict(arrowstyle="-|>", color="#2f6690", lw=1.2, mutation_scale=13),
                        zorder=3)

    draw_quadcopter(ax, 0, 0)

    # force & motion arrows
    def force(p, q, color, label, lx, ly, ha="left"):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="simple,head_width=0.9,head_length=0.9,tail_width=0.35",
                                     mutation_scale=22, fc=color, ec="white", lw=1.0, zorder=20))
        ax.text(lx, ly, label, color=color, fontsize=13.5, weight="bold", ha=ha, va="center", zorder=21,
                bbox=dict(fc="white", ec=color, lw=1.2, boxstyle="round,pad=0.25", alpha=0.95))

    force((0, 0.75), (0, 2.75), GREEN, "Thrust  $T$", 0.25, 2.55)
    force((0.35, -0.55), (0.35, -2.4), RED, "Weight  $mg$", 0.6, -2.25)
    force((-0.35, -0.55), (-0.35, -1.9), ORANGE, "Drag  $F_D=c\\,v$", -0.6, -1.75, ha="right")
    # velocity arrow at the side
    ax.add_patch(FancyArrowPatch((-4.55, -0.9), (-4.55, 1.2), arrowstyle="-|>", mutation_scale=28,
                                 lw=3.5, color=NAVY, zorder=20))
    ax.text(-4.35, 0.15, "climb\nvelocity\n$v(t)$", color=NAVY, fontsize=12, ha="left", va="center",
            weight="bold", zorder=21)

    # ground
    ax.add_patch(Rectangle((xmin, ymin), xmax - xmin, 0.75, fc="#7d9d5a", ec="none", zorder=4))
    ax.add_patch(Rectangle((xmin, ymin + 0.75), xmax - xmin, 0.08, fc="#5b7a3a", ec="none", zorder=4))
    ax.text(0, ymin + 0.38, "ground  (altitude  $h = 0$)", ha="center", va="center", color="white",
            fontsize=11, zorder=5)

    # title / caption boxes
    ax.text(0, ymax - 0.25, "Quadcopter in Vertical Climb: Linear Aerodynamic Drag",
            ha="center", va="center", fontsize=16, weight="bold", color=NAVY, zorder=30)
    ax.text(3.0, 1.55, "relative airflow\n(drone's frame)\nstreams past the\nairframe",
            ha="center", va="center", fontsize=10, color="#2f6690", style="italic", zorder=30,
            bbox=dict(fc="white", ec="#5b8db8", boxstyle="round,pad=0.3", alpha=0.9))
    ax.text(0, -3.35,
            "$m\\,\\dfrac{dv}{dt} = T - mg - c\\,v$     (drag always opposes motion)",
            ha="center", va="center", fontsize=14, color="#1b2631", zorder=30,
            bbox=dict(fc="white", ec=NAVY, lw=1.5, boxstyle="round,pad=0.4"))

    fig.savefig(OUT / "ai_drone_drag.png", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# (c) ESC capacitor charging / discharging illustration
# ---------------------------------------------------------------------------
def illustration_esc():
    fig = plt.figure(figsize=(12, 7.4))
    fig.patch.set_facecolor("white")
    fig.text(0.5, 0.965, "Inside the ESC: How the Bulk Capacitor Charges and Discharges",
             ha="center", va="center", fontsize=17, weight="bold", color=NAVY)

    # --- circuit (schemdraw) -------------------------------------------------
    axc = fig.add_axes([0.01, 0.30, 0.43, 0.6])
    axc.axis("off")
    with schemdraw.Drawing(show=False) as d:
        d.config(fontsize=13, unit=2.6, lw=1.8)
        bat = d.add(elm.BatteryCell().up().label("4S LiPo\n$V_s=16.8$ V", loc="bottom", ofst=0.3)
                    .color("#1b4f72"))
        d.add(elm.Line().up(0.6))
        d.add(elm.Switch(action="close").right().label("S (plug in)", loc="top").color("#7d3c98"))
        d.add(elm.Resistor().right().label("$R$ (anti-spark)", loc="top").color("#b9770e"))
        d.add(elm.Line().right(0.8))
        d.add(elm.Dot())
        d.push()
        cap = d.add(elm.Capacitor().down().toy(bat.start)
                    .label(["+", "$v_C(t)$", "−"], loc="bottom", ofst=0.35)
                    .label("$C$", loc="top", ofst=0.25).color("#117a65"))
        d.add(elm.Dot())
        d.add(elm.Line().left().tox(bat.start))
        d.pop()
        d.add(elm.Line().right(2.2))
        load = d.add(elm.RBox().down().toy(bat.start).label("ESC +\nmotor", loc="bottom", ofst=0.35)
                     .color("#34495e"))
        d.add(elm.Line().left().tox(cap.end))
        d.save(str(OUT / "_circuit_tmp.png"), dpi=300)
    img = plt.imread(str(OUT / "_circuit_tmp.png"))
    axc.imshow(img)
    (OUT / "_circuit_tmp.png").unlink()

    # current-flow annotation
    fig.text(0.22, 0.30, "$i(t)=\\dfrac{V_s-v_C}{R}$ : large when the capacitor is empty,\n"
             "shrinks to zero as $v_C\\to V_s$",
             ha="center", va="center", fontsize=11.5, color="#784212",
             bbox=dict(fc="#fef5e7", ec="#b9770e", boxstyle="round,pad=0.4"))

    # --- response curve ------------------------------------------------------
    axr = fig.add_axes([0.53, 0.3, 0.44, 0.58])
    t = np.linspace(0, 10, 800)
    toff = 5.0
    v = np.where(t < toff, 1 - np.exp(-t), (1 - np.exp(-toff)) * np.exp(-(t - toff)))
    axr.fill_between(t[t <= toff], 0, v[t <= toff], color="#a3e4d7", alpha=0.55)
    axr.fill_between(t[t >= toff], 0, v[t >= toff], color="#f5cba7", alpha=0.55)
    axr.plot(t, v, color="#0e6655", lw=3)
    axr.axhline(1.0, ls="--", color="#555", lw=1)
    axr.axvline(toff, ls=":", color="#7d3c98", lw=1.5)
    # tau markers
    axr.plot([1, 1], [0, 1 - np.exp(-1)], color=TEAL, lw=1.2, ls="--")
    axr.plot([0, 1], [1 - np.exp(-1)] * 2, color=TEAL, lw=1.2, ls="--")
    axr.plot(1, 1 - np.exp(-1), "o", color=TEAL, ms=8)
    axr.annotate("63.2% after one\ntime constant $\\tau=RC$", xy=(1, 0.632), xytext=(1.6, 0.35),
                 fontsize=11, color=TEAL, arrowprops=dict(arrowstyle="->", color=TEAL))
    v_end = 1 - np.exp(-toff)
    axr.plot(toff + 1, v_end * np.exp(-1), "o", color=ORANGE, ms=8)
    axr.annotate("36.8% left after\none time constant", xy=(toff + 1, v_end * np.exp(-1)),
                 xytext=(6.6, 0.62), fontsize=11, color="#a04000",
                 arrowprops=dict(arrowstyle="->", color="#a04000"))
    axr.text(2.5, 1.06, "CHARGING:  $v_C=V_s(1-e^{-t/\\tau})$", ha="center", fontsize=11.5,
             color="#0e6655", weight="bold")
    axr.text(7.5, 1.06, "DISCHARGING:  $v_C=V_0e^{-t/\\tau}$", ha="center", fontsize=11.5,
             color="#a04000", weight="bold")
    axr.text(toff + 0.1, 0.06, "battery\nunplugged", color="#7d3c98", fontsize=10)
    axr.set_xlim(0, 10)
    axr.set_ylim(0, 1.15)
    axr.set_xticks(range(0, 11))
    axr.set_xticklabels(["0"] + [f"{k}$\\tau$" for k in range(1, 6)] + [f"+{k}$\\tau$" for k in range(1, 6)])
    axr.set_yticks([0, 0.25, 0.5, 0.632, 0.75, 1.0])
    axr.set_yticklabels(["0", "0.25", "0.5", "0.632", "0.75", "$V_s$"])
    axr.set_xlabel("time")
    axr.set_ylabel("capacitor voltage  $v_C(t)/V_s$")
    axr.grid(alpha=0.3)
    for s in ("top", "right"):
        axr.spines[s].set_visible(False)

    # --- "fuel gauge" strip --------------------------------------------------
    axs = fig.add_axes([0.04, 0.02, 0.92, 0.2])
    axs.set_xlim(0, 12)
    axs.set_ylim(0, 2)
    axs.axis("off")
    axs.text(0.0, 1.85, "Exponential intuition: each time constant closes 63% of the REMAINING gap",
             fontsize=12.5, weight="bold", color=NAVY, va="center")
    for k, n in enumerate([0, 1, 2, 3, 4, 5]):
        frac = 1 - np.exp(-n)
        x = 0.4 + 2.0 * k
        axs.add_patch(FancyBboxPatch((x, 0.25), 0.7, 1.25, boxstyle="round,pad=0.02,rounding_size=0.08",
                                     fc="white", ec="#117a65", lw=1.8))
        axs.add_patch(Rectangle((x + 0.04, 0.29), 0.62, 1.17 * frac, fc="#48c9b0", ec="none"))
        axs.text(x + 1.0, 1.05, f"$t={n}\\tau$" if n else "$t=0$", fontsize=12, va="center")
        axs.text(x + 1.0, 0.6, f"{100 * frac:.1f}%", fontsize=12, va="center", color="#117a65",
                 weight="bold")
        if k < 5:
            axs.annotate("", xy=(x + 1.95, 0.85), xytext=(x + 1.65, 0.85),
                         arrowprops=dict(arrowstyle="-|>", color=GREY))

    fig.savefig(OUT / "ai_esc_rc.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    illustration_if()
    illustration_drone()
    illustration_esc()
    print("illustrations written to", OUT)
