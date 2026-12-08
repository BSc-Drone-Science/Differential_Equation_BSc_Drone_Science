"""Three explanatory illustrations for Practical 4 (Damped Oscillations).

Drawn programmatically with Matplotlib: no AI image generator was available, so these are
NOT AI-generated images. The tilt angles, curves and energy bars are computed from the
same model (dampedlib.py, illustrative example parameters) that is used in the manual.
Output: 300 dpi PNG files in the folder given on the command line.
  ill_gust_storyboard.png   (a) quadcopter hit by a gust: under-, critically and overdamped
  ill_landing_gear.png      (b) landing-gear shock absorber dissipating touchdown energy
  ill_zeta_concept.png      (c) how the damping ratio zeta moves behaviour from oscillation to decay
"""
import sys
from pathlib import Path
import numpy as np
from style import *
from matplotlib.patches import (FancyBboxPatch, FancyArrowPatch, Ellipse, Rectangle, Circle,
                                Polygon)
import matplotlib.colors as mcolors
import matplotlib.transforms as mtrans
from dampedlib import exact, PITCH, GEAR, c_for_zeta

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "../figures"); OUT.mkdir(exist_ok=True, parents=True)
plt.rcParams["axes.grid"] = False
DARK = "#2c3e50"; METAL = "#aab7c4"; YELLOW = "#f4d03f"
REG_COL = {0.2: RED, 1.0: GREEN, 2.0: PURPLE}
NOTE = "Drawn programmatically with Python/Matplotlib from the model equations; not AI-generated."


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


def quad_side(ax, cx, cy, ang_deg, s=1.0, body=NAVY, z=10):
    """Side view of a quadcopter centred at (cx, cy), pitched by ang_deg (nose-up positive)."""
    tr = mtrans.Affine2D().scale(s).rotate_deg(ang_deg).translate(cx, cy) + ax.transData
    parts = [
        Rectangle((-1.9, -0.07), 3.8, 0.14, fc="#34495e", ec="none"),                 # arms
        FancyBboxPatch((-0.7, -0.22), 1.4, 0.44, boxstyle="round,pad=0.02,rounding_size=0.15",
                       fc=body, ec="white", lw=1.0),                                    # body
        Rectangle((-1.95, 0.07), 0.22, 0.28, fc=DARK, ec="none"),                      # motors
        Rectangle((1.73, 0.07), 0.22, 0.28, fc=DARK, ec="none"),
        Ellipse((-1.84, 0.40), 1.3, 0.10, fc="#85c1e9", ec="#1f618d", lw=0.8),          # props
        Ellipse((1.84, 0.40), 1.3, 0.10, fc="#85c1e9", ec="#1f618d", lw=0.8),
        Rectangle((-0.65, -0.55), 0.08, 0.35, fc=DARK, ec="none"),                     # skids
        Rectangle((0.57, -0.55), 0.08, 0.35, fc=DARK, ec="none"),
        Rectangle((-0.85, -0.62), 1.7, 0.08, fc=DARK, ec="none"),
        Circle((0.62, -0.05), 0.13, fc=ORANGE, ec="white", lw=0.8),                    # camera/nose
    ]
    for p in parts:
        p.set_transform(tr); p.set_zorder(z); ax.add_patch(p)
    # body axis line
    ax.plot([cx - 2.3 * s * np.cos(np.radians(ang_deg)), cx + 2.3 * s * np.cos(np.radians(ang_deg))],
            [cy - 2.3 * s * np.sin(np.radians(ang_deg)), cy + 2.3 * s * np.sin(np.radians(ang_deg))],
            color=ORANGE, lw=1.0, ls="--", zorder=z + 1)


# ===================================================================================
# (a) 3-panel storyboard: gust recovery
# ===================================================================================
def storyboard():
    J, k, th0 = PITCH["J"], PITCH["k"], PITCH["theta0_deg"]
    wn = np.sqrt(k / J)
    times = [0.0, 0.27, 0.53, 1.0, 2.0]
    rows = [(0.2, "UNDERDAMPED  ($\\zeta = 0.2$)", "wobbles: overshoots to the other side, rings for ~3 s"),
            (1.0, "CRITICALLY DAMPED  ($\\zeta = 1$)", "crisp: fastest return without crossing level"),
            (2.0, "OVERDAMPED  ($\\zeta = 2$)", "sluggish: creeps back slowly, no overshoot")]
    fig = plt.figure(figsize=(16, 13.2))
    for r, (z, title, sub) in enumerate(rows):
        y0 = 1 - (r + 1) * 0.322
        ax = fig.add_axes([0.0, y0 + 0.004, 0.70, 0.30])
        ax.set_xlim(0, 25); ax.set_ylim(0, 7.2); ax.axis("off")
        sky(ax, 0, 25, 0, 7.2)
        col = REG_COL[z]
        ax.add_patch(FancyBboxPatch((0.25, 0.15), 24.5, 6.9, boxstyle="round,pad=0,rounding_size=0.3",
                                    fill=False, ec=col, lw=3, zorder=30))
        ax.text(0.7, 6.55, title, fontsize=17, fontweight="bold", color=col, va="center", zorder=31)
        ax.text(0.7, 5.85, sub, fontsize=13, color=DARK, va="center", style="italic", zorder=31)
        th, _ = exact(np.array(times), wn, z, np.radians(th0), 0.0)
        for i, (tt, a) in enumerate(zip(times, np.degrees(th))):
            cx = 2.6 + i * 4.9
            ax.plot([cx - 2.2, cx + 2.2], [3.1, 3.1], color=GREY, lw=1, ls=":", zorder=2)
            quad_side(ax, cx, 3.1, a, s=1.0)
            ax.text(cx, 1.45, f"t = {tt:.2f} s", ha="center", fontsize=12.5, color=DARK, zorder=31)
            ax.text(cx, 0.8, f"$\\theta$ = {a:+.1f}°", ha="center", fontsize=13.5, color=col,
                    fontweight="bold", zorder=31)
            if i == 0:
                for yy in (2.4, 3.1, 3.8):  # gust arrows
                    arrow(ax, (cx - 2.35, yy - 1.0), (cx - 1.35, yy - 0.55), SKY, lw=2.5, ms=16, z=25)
                ax.text(cx - 2.0, 4.85, "gust!", color=SKY, fontsize=13, fontweight="bold", zorder=31)
            if i < len(times) - 1:
                arrow(ax, (cx + 2.15, 5.0), (cx + 2.75, 5.0), GREY, lw=1.5, ms=12, z=25)
        # time history inset
        axp = fig.add_axes([0.735, y0 + 0.045, 0.25, 0.235])
        axp.grid(True, alpha=0.25)
        tt = np.linspace(0, 3, 600)
        thc, _ = exact(tt, wn, z, np.radians(th0), 0.0)
        axp.axhspan(-0.3, 0.3, color=GREEN, alpha=0.12)
        axp.axhline(0, color=GREY, lw=0.8)
        axp.plot(tt, np.degrees(thc), color=col, lw=2.6)
        axp.plot(times, np.degrees(th), "o", color=col, ms=7, mec="white")
        if z < 1:
            env = th0 / np.sqrt(1 - z**2) * np.exp(-z * wn * tt)
            axp.plot(tt, env, "--", color=GREY, lw=1.2); axp.plot(tt, -env, "--", color=GREY, lw=1.2)
        axp.set_ylim(-10, 16.5); axp.set_xlim(0, 3)
        axp.set_ylabel("pitch $\\theta$ (deg)"); axp.set_xlabel("time $t$ (s)")
        axp.set_title("pitch angle after the gust", fontsize=12)
    fig.text(0.5, 0.012, "Same aircraft, same 15° gust; only the damping coefficient $c$ differs "
             "($J = 0.030$ kg m², $k = 1.08$ N m/rad, $\\omega_n = 6$ rad/s; illustrative values).   "
             + NOTE, ha="center", fontsize=10.5, color=GREY)
    fig.savefig(OUT / "ill_gust_storyboard.png", dpi=300)
    plt.close(fig)


# ===================================================================================
# (b) landing-gear shock absorber
# ===================================================================================
def coil(ax, x, y0, y1, n=9, w=0.55, color=DARK, lw=3.0, z=15):
    ys = np.linspace(y0, y1, 2 * n + 1)
    xs = np.full_like(ys, x); xs[1::2] = x + w; xs[2::2] = x - w; xs[0] = x; xs[-1] = x
    ax.plot(xs, ys, color=color, lw=lw, zorder=z, solid_joinstyle="round")


def landing_gear():
    m, k, v0 = GEAR["m"], GEAR["k"], GEAR["v0"]
    wn = np.sqrt(k / m); z = 0.3; c = c_for_zeta(m, k, z)
    fig = plt.figure(figsize=(16, 9.6))
    ax = fig.add_axes([0, 0.045, 0.62, 0.955]); ax.set_xlim(0, 16); ax.set_ylim(0, 15.5); ax.axis("off")
    sky(ax, 0, 16, 0, 15.5)
    # ground
    ax.add_patch(Rectangle((0, 0), 16, 1.2, fc="#8d6e63", ec="none", zorder=2))
    ax.add_patch(Rectangle((0, 1.2), 16, 0.18, fc="#6d4c41", ec="none", zorder=2))
    # --- left: drone descending ---------------------------------------------------
    quad_side(ax, 2.6, 9.6, 0, s=0.95)
    arrow(ax, (2.6, 12.6), (2.6, 11.0), RED, lw=4, ms=26)
    label(ax, 0.35, 13.55, "touchdown\n$v_0 = 1.5$ m/s", RED, 13)
    ax.text(2.6, 7.2, "kinetic energy\n$\\frac{1}{2}mv_0^2$ per leg\n= 0.675 J", ha="center", fontsize=12.5,
            color=DARK, zorder=31)
    arrow(ax, (4.6, 8.0), (6.2, 8.0), GREY, lw=2, ms=18)
    # --- middle: cut-away oleo/spring-damper strut ---------------------------------
    X = 9.6
    ax.add_patch(FancyBboxPatch((X - 2.6, 13.0), 5.2, 1.1, boxstyle="round,pad=0,rounding_size=0.25",
                                fc=NAVY, ec="white", lw=1.5, zorder=8))
    ax.text(X, 13.55, "airframe (mass $m$ per leg)", color="white", ha="center", va="center", fontsize=12.5,
            fontweight="bold", zorder=9)
    # piston rod from airframe
    ax.add_patch(Rectangle((X - 0.18, 8.2), 0.36, 4.8, fc=METAL, ec=DARK, lw=1.2, zorder=12))
    # cylinder (cut)
    ax.add_patch(Rectangle((X - 1.0, 3.2), 2.0, 6.6, fc="#fdebd0", ec=DARK, lw=2.0, zorder=10))
    ax.add_patch(Rectangle((X - 1.0, 3.2), 2.0, 5.0, fc="#f5cba7", ec="none", zorder=10.5))  # oil
    ax.text(X, 4.3, "oil", ha="center", fontsize=12, color="#784212", zorder=13, style="italic")
    # piston head with orifices
    ax.add_patch(Rectangle((X - 0.95, 8.0), 1.9, 0.38, fc=DARK, ec="none", zorder=13))
    for xo in (X - 0.45, X + 0.45):
        ax.add_patch(Rectangle((xo - 0.07, 8.0), 0.14, 0.38, fc="#f5cba7", ec="none", zorder=14))
        arrow(ax, (xo, 7.3), (xo, 9.1), ORANGE, lw=2.2, ms=14, z=15)
    # heat wiggles
    for xh in (X - 0.6, X, X + 0.6):
        yy = np.linspace(9.9, 11.3, 40)
        ax.plot(xh + 0.12 * np.sin(14 * yy), yy, color=RED, lw=1.6, alpha=0.8, zorder=15)
    # coil spring outside
    coil(ax, X - 1.6, 3.0, 13.0, n=11, w=0.32, color=TEAL, lw=3.2)
    coil(ax, X + 1.6, 3.0, 13.0, n=11, w=0.32, color=TEAL, lw=3.2)
    # foot
    ax.add_patch(Rectangle((X - 1.4, 2.5), 2.8, 0.7, fc=DARK, ec="none", zorder=12))
    ax.add_patch(Ellipse((X, 1.75), 3.2, 1.0, fc="#1c2833", ec="none", zorder=11))
    # labels
    label(ax, X + 2.35, 11.6, "spring $k$: stores energy\n$\\frac{1}{2}kx^2$, pushes back", TEAL, 12.5)
    label(ax, X + 2.35, 8.3, "piston forces oil\nthrough orifices:\ndamper force $-c\\dot x$", ORANGE, 12.5)
    label(ax, X - 6.35, 11.0, "energy leaves\nas heat\n$\\dot E = -c\\dot x^2$", RED, 12.5)
    arrow(ax, (X - 3.9, 11.0), (X - 0.8, 10.7), RED, lw=1.8, ms=14)
    ax.annotate("", xy=(X + 2.0, 3.2), xytext=(X + 2.0, 8.2),
                arrowprops=dict(arrowstyle="<->", color=GREY, lw=1.5), zorder=20)
    ax.text(X + 2.15, 5.7, "stroke\n$x$", color=GREY, fontsize=12, zorder=20)
    ax.text(8, 0.55, "ground", color="white", ha="center", fontsize=12, zorder=5)
    # --- right: energy budget from the model ---------------------------------------
    t = np.linspace(0, 0.18, 2000)
    x, v = exact(t, wn, z, 0.0, v0)
    K = 0.5 * m * v**2; U = 0.5 * k * x**2
    D = 0.5 * m * v0**2 - K - U
    a1 = fig.add_axes([0.665, 0.56, 0.31, 0.36])
    a1.stackplot(t * 1000, K, U, D, colors=[RED, TEAL, ORANGE], alpha=0.85,
                 labels=["kinetic $\\frac{1}{2}m\\dot x^2$", "spring $\\frac{1}{2}kx^2$", "dissipated (heat)"])
    a1.set_xlim(0, 180); a1.set_ylim(0, 0.70)
    a1.set_xlabel("time after touchdown (ms)"); a1.set_ylabel("energy per leg (J)")
    a1.set_title(f"Energy budget, $\\zeta = {z}$ ($c = {c:.0f}$ N s/m)", fontsize=12.5)
    a1.legend(loc="center right", fontsize=10.5, framealpha=0.95); a1.grid(True, alpha=0.25)
    a2 = fig.add_axes([0.665, 0.10, 0.31, 0.33])
    a2.plot(t * 1000, -1000 * x, color=NAVY, lw=2.4, label="damped, $\\zeta = 0.3$")
    xu, _ = exact(t, wn, 0.0, 0.0, v0)
    a2.plot(t * 1000, -1000 * xu, color=GREY, lw=1.4, ls="--", label="no damper ($\\zeta = 0$)")
    a2.axhline(0, color=GREY, lw=0.8)
    a2.set_xlim(0, 180); a2.set_xlabel("time after touchdown (ms)"); a2.set_ylabel("compression (mm)")
    a2.set_title("Leg compression: the damper stops the bounce", fontsize=12.5)
    a2.legend(fontsize=10.5, loc="upper right"); a2.grid(True, alpha=0.25)
    fig.text(0.5, 0.012, "One leg of a 2.4 kg drone: $m = 0.6$ kg, $k = 6000$ N/m, $v_0 = 1.5$ m/s "
             "(illustrative values).   " + NOTE, ha="center", fontsize=10.5, color=GREY)
    fig.savefig(OUT / "ill_landing_gear.png", dpi=300)
    plt.close(fig)


# ===================================================================================
# (c) damping ratio concept graphic
# ===================================================================================
def zeta_concept():
    zs = [0.0, 0.2, 0.5, 1.0, 2.0, 4.0]
    names = ["undamped", "lightly\nunderdamped", "underdamped", "critically\ndamped", "overdamped",
             "heavily\noverdamped"]
    cmap = mcolors.LinearSegmentedColormap.from_list("z", [RED, ORANGE, GREEN, SKY, PURPLE])
    def zc(z):
        return cmap(min(np.log1p(z) / np.log1p(4.0), 1))
    fig = plt.figure(figsize=(16, 9.4))
    fig.text(0.5, 0.955, "Turning up the damping ratio $\\zeta$: from oscillation to decay",
             ha="center", fontsize=20, fontweight="bold", color=NAVY)
    W = 0.145; gap = (0.96 - 6 * W) / 5
    tt = np.linspace(0, 12, 800)
    for i, (z, nm) in enumerate(zip(zs, names)):
        x0 = 0.02 + i * (W + gap)
        ax = fig.add_axes([x0, 0.60, W, 0.26])
        x, _ = exact(tt, 1.0, z, 1.0, 0.0)
        ax.axhline(0, color=GREY, lw=0.8)
        ax.plot(tt, x, color=zc(z), lw=2.6)
        if 0 < z < 1:
            env = np.exp(-z * tt) / np.sqrt(1 - z**2)
            ax.plot(tt, env, "--", color=GREY, lw=1); ax.plot(tt, -env, "--", color=GREY, lw=1)
        ax.set_ylim(-1.15, 1.15); ax.set_xlim(0, 12); ax.set_xticks([0, 6, 12]); ax.set_yticks([-1, 0, 1])
        ax.grid(True, alpha=0.25)
        ax.set_title(f"$\\zeta = {z:g}$", fontsize=15, color=zc(z), fontweight="bold")
        ax.set_xlabel("$\\omega_n t$", fontsize=11)
        if i == 0: ax.set_ylabel("$x / x_0$")
        fig.text(x0 + W / 2, 0.525, nm, ha="center", va="top", fontsize=12.5, color=DARK)
        # pole plot
        ap = fig.add_axes([x0 + 0.02, 0.10, W - 0.04, 0.22])
        th = np.linspace(0, 2 * np.pi, 200)
        ap.plot(np.cos(th), np.sin(th), color=GREY, lw=0.8, ls=":")
        ap.axhline(0, color=GREY, lw=0.8); ap.axvline(0, color=GREY, lw=0.8)
        ap.axvspan(-8, 0, color=GREEN, alpha=0.06)
        r = np.roots([1, 2 * z, 1])
        ap.plot(r.real, r.imag, "x", color=zc(z), ms=13, mew=3.2)
        lim = max(1.4, -r.real.min() * 1.12)
        ap.set_xlim(-lim, 0.5); ap.set_ylim(-1.4, 1.4)
        ap.set_xticks([]); ap.set_yticks([])
        ap.set_title("poles in the $s$-plane", fontsize=10.5, color=GREY)
        ap.text(0.35, 1.05, "Im", fontsize=9, color=GREY, ha="right"); ap.text(0.45, -0.25, "Re", fontsize=9, color=GREY, ha="right")
    # colour bar of zeta
    cb = fig.add_axes([0.06, 0.385, 0.88, 0.035])
    grad = np.linspace(0, 1, 512).reshape(1, -1)
    cb.imshow(grad, aspect="auto", cmap=cmap, extent=[0, 1, 0, 1])
    cb.set_yticks([]); cb.set_xticks([])
    for z in zs:
        p = np.log1p(z) / np.log1p(4.0)
        cb.plot([p, p], [0, 1], color="white", lw=2)
        cb.text(p, -0.55, f"{z:g}", ha="center", va="top", fontsize=12, color=DARK, transform=cb.transAxes)
    cb.text(-0.01, 0.5, "$\\zeta$", ha="right", va="center", fontsize=17, color=DARK, transform=cb.transAxes)
    p1 = np.log1p(1) / np.log1p(4.0)
    fig.text(0.06 + 0.88 * p1 / 2, 0.44, "complex poles: OSCILLATION inside a decaying envelope",
             ha="center", fontsize=12.5, color=RED, fontweight="bold")
    fig.text(0.06 + 0.88 * (1 + p1) / 2, 0.44, "real poles: pure DECAY, slower as $\\zeta$ grows",
             ha="center", fontsize=12.5, color=PURPLE, fontweight="bold")
    fig.text(0.5, 0.025, "All panels: $\\ddot x + 2\\zeta\\omega_n\\dot x + \\omega_n^2x = 0$, "
             "$x(0)=x_0$, $\\dot x(0)=0$, $\\omega_n = 1$.   " + NOTE, ha="center", fontsize=10.5, color=GREY)
    fig.savefig(OUT / "ill_zeta_concept.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    storyboard(); landing_gear(); zeta_concept()
    print("illustrations written to", OUT)
