"""Three explanatory illustrations for Practical 7 (trajectory simulation of a drone).

Drawn programmatically with Matplotlib: no AI image generator was available, so these are
NOT AI-generated images. Every trajectory in them is computed with the model of p7lib.py
(illustrative example parameters of a 1.5 kg delivery quadcopter).
Output: 300 dpi PNG files in the folder given on the command line.
  ill_thrust_decomposition.png (a) pitched quadcopter: tilted thrust -> lift + propulsion vs weight, drag
  ill_mission_profile.png      (b) scenic multi-phase mission: takeoff -> cruise -> hover -> landing
  ill_vacuum_vs_drag.png       (c) ideal vacuum trajectory vs realistic drag-affected flight
"""
import sys
from pathlib import Path
import numpy as np
from style import *
from matplotlib.patches import FancyArrowPatch, Rectangle, Circle, Polygon, Ellipse, FancyBboxPatch
from matplotlib.transforms import Affine2D
import matplotlib.colors as mcolors
from p7lib import *

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "../figures"); OUT.mkdir(exist_ok=True, parents=True)
plt.rcParams["axes.grid"] = False
NOTE = "Drawn programmatically with Python/Matplotlib from the model equations; not AI-generated."
DARK = "#1b2631"; BODY = "#34495e"; ARMC = "#566573"


def arrow(ax, p, q, color, lw=3, ms=22, z=20, style="-|>", rad=0.0, alpha=1.0, ls="-"):
    a = FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, lw=lw, color=color, zorder=z,
                        shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}", alpha=alpha, linestyle=ls)
    ax.add_patch(a); return a


def label(ax, x, y, text, fc="white", ec=NAVY, tc=NAVY, size=12, z=40, ha="center", alpha=0.95, bold=False):
    ax.text(x, y, text, ha=ha, va="center", fontsize=size, color=tc, zorder=z,
            fontweight="bold" if bold else "normal",
            bbox=dict(boxstyle="round,pad=0.35", fc=fc, ec=ec, lw=1.4, alpha=alpha))


def sky(ax, x0, x1, y0, y1, top="#9cc9ee", bottom="#eaf4fb", z=0):
    grad = np.linspace(0, 1, 256)[:, None]
    cmap = mcolors.LinearSegmentedColormap.from_list("sky", [bottom, top])
    ax.imshow(grad, extent=[x0, x1, y0, y1], origin="lower", cmap=cmap, aspect="auto", zorder=z)


def quad_side(ax, cx, cy, s=1.0, theta_deg=0.0, z=30, prop_alpha=0.35, color=BODY, payload=False, aspect=1.0):
    """Side view of a quadcopter centred at (cx, cy), pitched nose-down by theta (forward = +x).
    Positive theta tilts the thrust axis toward +x (clockwise rotation in the x-z plane)."""
    tr = Affine2D().rotate_deg(-theta_deg).scale(s * aspect, s).translate(cx, cy) + ax.transData
    parts = []
    parts.append(FancyBboxPatch((-0.55, -0.16), 1.10, 0.32, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=color, ec=DARK, lw=1.4))                            # body
    parts.append(FancyBboxPatch((-0.30, 0.13), 0.60, 0.12, boxstyle="round,pad=0.01,rounding_size=0.05",
                                fc="#5d6d7e", ec=DARK, lw=1.0))                        # top shell / GPS
    parts.append(Rectangle((-1.55, -0.04), 3.10, 0.08, fc=ARMC, ec=DARK, lw=1.0))        # arms
    for sx in (-1.45, 1.45):
        parts.append(Rectangle((sx - 0.11, 0.04), 0.22, 0.20, fc="#283747", ec=DARK, lw=1.0))   # motor
        parts.append(Rectangle((sx - 0.03, 0.24), 0.06, 0.07, fc="#bdc3c7", ec=DARK, lw=0.8))   # shaft
        parts.append(Ellipse((sx, 0.32), 1.25, 0.10, fc="#d6eaf8", ec="#5d6d7e", lw=0.9, alpha=prop_alpha))
        parts.append(Rectangle((sx - 0.55, 0.30), 1.10, 0.035, fc="#2c3e50", ec="none", alpha=0.75))  # blade
    parts.append(Circle((0.62, -0.02), 0.07, fc="#85c1e9", ec=DARK, lw=0.8))           # camera / nose
    for sx in (-0.45, 0.45):                                                            # landing legs
        parts.append(Polygon([(sx * 0.8, -0.16), (sx, -0.50), (sx + 0.04, -0.50), (sx * 0.8 + 0.06, -0.16)],
                             closed=True, fc="#7f8c8d", ec=DARK, lw=0.8))
    parts.append(Rectangle((-0.62, -0.53), 1.24, 0.05, fc="#7f8c8d", ec=DARK, lw=0.8))
    if payload:
        parts.append(FancyBboxPatch((-0.25, -0.46), 0.5, 0.26, boxstyle="round,pad=0.01,rounding_size=0.03",
                                    fc="#d4a373", ec="#7f5539", lw=1.0))
    for p in parts:
        p.set_transform(tr); p.set_zorder(z); ax.add_patch(p)


def to_world(theta_deg, vx, vz):
    """Rotate a body-frame vector (forward vx, up vz) by the pitch angle into world axes."""
    th = np.radians(theta_deg)
    return vx * np.cos(th) + vz * np.sin(th), -vx * np.sin(th) + vz * np.cos(th)


# ===================================================================================
# (a) tilted thrust decomposition
# ===================================================================================
def thrust_decomposition():
    th = 25.0; W = DRONE["W"]; T = W / np.cos(np.radians(th))
    v = trim_speed(th); D = DRONE["k"] * v**2
    fig = plt.figure(figsize=(16, 10.5))
    ax = fig.add_axes([0.0, 0.035, 0.62, 0.905]); ax.set_xlim(-6, 6.4); ax.set_ylim(-5.6, 6.4); ax.axis("off")
    sky(ax, -6, 6.4, -5.6, 6.4)
    # ground strip, distant hills
    xs = np.linspace(-6, 6.4, 300)
    ax.fill_between(xs, -5.6, -4.6 + 0.35 * np.sin(xs * 0.9) + 0.2 * np.sin(xs * 2.3), color="#a9cf9a", zorder=1)
    ax.fill_between(xs, -5.6, -5.0 + 0.15 * np.sin(xs * 1.7 + 1), color="#7fb77e", zorder=2)
    # airflow streaks (relative wind comes from the front -> streaks behind)
    rng = np.random.default_rng(3)
    for _ in range(26):
        y = rng.uniform(-4.0, 5.8); x = rng.uniform(-5.8, 4.5); L = rng.uniform(0.6, 1.6)
        ax.plot([x, x + L], [y, y], color="white", lw=rng.uniform(1.0, 2.2), alpha=0.65, zorder=3,
                solid_capstyle="round")
    cx, cy, s = 0.0, 0.0, 1.55
    quad_side(ax, cx, cy, s, th, z=30, payload=True)
    # vectors (scale: 0.21 units per newton)
    sc = 0.205
    ux, uz = to_world(th, 0.0, 1.0)                       # thrust axis
    Tx, Tz = T * np.sin(np.radians(th)) * sc, T * np.cos(np.radians(th)) * sc
    arrow(ax, (cx, cy), (cx + Tx, cy + Tz), RED, lw=4.5, ms=34, z=50)
    ax.plot([cx, cx], [cy, cy + Tz], color=GREEN, lw=0)   # anchor
    arrow(ax, (cx, cy), (cx, cy + Tz), GREEN, lw=3.5, ms=28, z=45)
    arrow(ax, (cx, cy), (cx + Tx, cy), ORANGE, lw=3.5, ms=28, z=45)
    ax.plot([cx + Tx, cx + Tx], [cy, cy + Tz], color=GREY, lw=1.5, ls="--", zorder=44)
    ax.plot([cx, cx + Tx], [cy + Tz, cy + Tz], color=GREY, lw=1.5, ls="--", zorder=44)
    arrow(ax, (cx, cy), (cx, cy - W * sc), NAVY, lw=4.5, ms=34, z=50)
    arrow(ax, (cx - 0.1, cy - 0.1), (cx - 0.1 - D * sc * 1.0, cy - 0.1), PURPLE, lw=3.5, ms=28, z=46)
    # pitch angle arc between vertical and thrust axis
    a = np.linspace(90, 90 - th, 40); r = 2.1
    ax.plot(cx + r * np.cos(np.radians(a)), cy + r * np.sin(np.radians(a)), color=DARK, lw=2, zorder=55)
    ax.plot([cx, cx], [cy, cy + 2.6], color=DARK, lw=1.2, ls=":", zorder=55)
    ax.text(cx + 0.55, cy + 2.45, r"$\theta$", fontsize=26, color=DARK, zorder=56)
    label(ax, cx + Tx + 0.2, cy + Tz + 0.45, r"thrust $T$ (along rotor axis)", ec=RED, tc=RED, size=14)
    label(ax, cx - 1.35, cy + Tz * 0.62, "vertical lift\n" + r"$T\cos\theta$", ec=GREEN, tc=GREEN, size=14)
    label(ax, cx + Tx * 0.75 + 0.9, cy - 1.75, "forward propulsion\n" + r"$T\sin\theta$", ec=ORANGE, tc=ORANGE, size=14)
    label(ax, cx + 1.25, cy - W * sc + 0.15, r"weight $mg$", ec=NAVY, tc=NAVY, size=14)
    label(ax, cx - D * sc - 1.35, cy - 0.15, "air drag $D$\n(opposes motion)", ec=PURPLE, tc=PURPLE, size=14)
    arrow(ax, (3.6, -3.6), (5.6, -3.6), DARK, lw=2.5, ms=24, z=60)
    ax.text(4.6, -3.25, "direction of flight", ha="center", fontsize=13, color=DARK, zorder=60)
    # world axes
    arrow(ax, (-5.5, -3.9), (-4.3, -3.9), DARK, lw=2, ms=18, z=60); ax.text(-4.2, -4.05, "$x$", fontsize=16, zorder=60)
    arrow(ax, (-5.5, -3.9), (-5.5, -2.7), DARK, lw=2, ms=18, z=60); ax.text(-5.62, -2.55, "$z$", fontsize=16, zorder=60)
    fig.text(0.31, 0.965, "A pitched multirotor: one tilted thrust vector does two jobs",
             ha="center", fontsize=20, color=NAVY, fontweight="bold")
    # right panel: the force balance in numbers + vector polygon
    bx = fig.add_axes([0.645, 0.50, 0.335, 0.42]); bx.axis("off"); bx.set_xlim(0, 1); bx.set_ylim(0, 1)
    bx.add_patch(FancyBboxPatch((0.01, 0.01), 0.98, 0.98, boxstyle="round,pad=0.0,rounding_size=0.04",
                                fc=LIGHT, ec=NAVY, lw=2))
    bx.text(0.5, 0.90, "Resolving the thrust", ha="center", fontsize=17, color=NAVY, fontweight="bold")
    lines = [r"$T_x = T\sin\theta$  (horizontal, propulsion)",
             r"$T_z = T\cos\theta$  (vertical, lift)",
             r"Level flight:  $T\cos\theta = mg$,  $T\sin\theta = D$",
             rf"Example: $m = {DRONE['m']}$ kg, $\theta = {th:.0f}^\circ$",
             rf"$T = mg/\cos\theta = {T:.2f}$ N",
             rf"$T\sin\theta = {T*np.sin(np.radians(th)):.2f}$ N,  $T\cos\theta = {W:.2f}$ N",
             rf"steady speed $v = \sqrt{{mg\tan\theta/k}} = {v:.1f}$ m/s"]
    for i, L in enumerate(lines):
        bx.text(0.06, 0.76 - i * 0.108, L, fontsize=14, color=DARK)
    # vector triangle
    cx2 = fig.add_axes([0.66, 0.06, 0.31, 0.40]); cx2.set_aspect("equal"); cx2.axis("off")
    Tx2, Tz2 = T * np.sin(np.radians(th)), T * np.cos(np.radians(th))
    arrow(cx2, (0, 0), (Tx2, Tz2), RED, lw=3.5, ms=26)
    arrow(cx2, (Tx2, Tz2), (Tx2, Tz2 - W), NAVY, lw=3.5, ms=26)
    arrow(cx2, (Tx2, Tz2 - W), (Tx2 - D, Tz2 - W), PURPLE, lw=3.5, ms=26)
    cx2.plot(0, 0, "o", color=DARK, ms=6)
    cx2.text(Tx2 * 0.35 - 2.0, Tz2 * 0.55, "$T$", fontsize=18, color=RED)
    cx2.text(Tx2 + 0.5, Tz2 - W / 2, "$mg$", fontsize=18, color=NAVY)
    cx2.text(Tx2 - D / 2 - 0.6, -1.4, "$D$", fontsize=18, color=PURPLE)
    cx2.set_xlim(-4, 12); cx2.set_ylim(-3, 18)
    cx2.text(4.0, 17.0, "force polygon closes:\nnet force = 0 (steady flight)", ha="center", fontsize=13, color=DARK)
    fig.text(0.5, 0.008, "Schematic, not to scale; drone and numbers are the illustrative 1.5 kg quadcopter of this manual.   " + NOTE,
             ha="center", fontsize=10.5, color=GREY)
    fig.savefig(OUT / "ill_thrust_decomposition.png", dpi=300); plt.close(fig)


# ===================================================================================
# (b) scenic mission profile
# ===================================================================================
def mission_profile():
    t, Y = run_mission(h=0.01)
    x, z = Y[:, 0], Y[:, 1]
    fig = plt.figure(figsize=(17, 9.6))
    ax = fig.add_axes([0.03, 0.08, 0.94, 0.82])
    X0, X1, Z0, Z1 = -25, 235, -9, 44
    ax.set_xlim(X0, X1); ax.set_ylim(Z0, Z1)
    sky(ax, X0, X1, 0, Z1, top="#7fb3e0", bottom="#f4f9fd")
    # sun and clouds
    asp0 = ((X1 - X0) / (0.94 * 17)) / ((Z1 - Z0) / (0.82 * 9.6))
    ax.add_patch(Ellipse((222, 39), 6.4 * asp0, 6.4, fc="#fdebd0", ec="none", zorder=1, alpha=0.9))
    ax.add_patch(Ellipse((222, 39), 4.4 * asp0, 4.4, fc="#f9e79f", ec="none", zorder=1))
    for (cx0, cy0, sc) in [(40, 39, 1.0), (120, 41, 1.3), (165, 36.5, 0.8), (-5, 35, 0.7)]:
        for dx, dy, r in [(0, 0, 2.2), (2.6, 0.6, 2.6), (5.2, 0, 2.0), (2.4, -0.9, 2.0)]:
            ax.add_patch(Ellipse((cx0 + dx * sc * 1.6, cy0 + dy * sc), 2 * r * sc * 1.9, 2 * r * sc * 0.55 * 1.6,
                                 fc="white", ec="none", alpha=0.85, zorder=2))
    # hills
    xs = np.linspace(X0, X1, 600)
    ax.fill_between(xs, 0, 6 + 3 * np.sin(xs / 23) + 2 * np.sin(xs / 9 + 1), color="#b8d8b0", zorder=3)
    ax.fill_between(xs, 0, 2.5 + 1.5 * np.sin(xs / 15 + 2), color="#9cc58f", zorder=4)
    ax.fill_between(xs, Z0, 0, color="#6aa05e", zorder=5)
    ax.fill_between(xs, Z0, -6.5, color="#8d6e63", zorder=5, alpha=0.5)
    # trees
    rng = np.random.default_rng(11)
    for xt in rng.uniform(25, 180, 22):
        h = rng.uniform(3, 5.5)
        ax.add_patch(Rectangle((xt - 0.35, 0), 0.7, h * 0.35, fc="#6e4b3a", zorder=6))
        ax.add_patch(Ellipse((xt, h * 0.6), 3.4, h * 0.75, fc=rng.choice(["#3f7f45", "#2e6b3a", "#4f9a55"]), zorder=6))
    # depot (warehouse) at x = 0
    ax.add_patch(Rectangle((-21, 0), 16, 8, fc="#d5d8dc", ec=DARK, lw=1.2, zorder=7))
    ax.add_patch(Polygon([(-22, 8), (-13, 12), (-4, 8)], fc="#a93226", ec=DARK, lw=1.2, zorder=7))
    ax.add_patch(Rectangle((-16, 0), 6, 5, fc="#808b96", ec=DARK, lw=1, zorder=8))
    ax.text(-13, 9.4, "DEPOT", ha="center", fontsize=11, color="white", fontweight="bold", zorder=9)
    # landing pads
    for xp, col in [(0, NAVY), (200, ORANGE)]:
        ax.add_patch(Ellipse((xp, 0.1), 12, 1.6, fc="#f2f3f4", ec=col, lw=2.5, zorder=9))
        ax.text(xp, 0.05, "H", ha="center", va="center", fontsize=12, color=col, fontweight="bold", zorder=10)
    # house at target
    ax.add_patch(Rectangle((210, 0), 13, 9, fc="#f5cba7", ec=DARK, lw=1.2, zorder=7))
    ax.add_patch(Polygon([(208.5, 9), (216.5, 14.5), (224.5, 9)], fc="#784212", ec=DARK, lw=1.2, zorder=7))
    ax.add_patch(Rectangle((214.5, 0), 3.5, 5, fc="#6e2c00", zorder=8))
    ax.add_patch(Rectangle((219, 5), 2.6, 2.4, fc="#aed6f1", ec=DARK, lw=0.8, zorder=8))
    ax.text(216.5, -3.2, "delivery point", ha="center", fontsize=12, color=DARK, zorder=10)
    ax.text(-13, -3.2, "take-off pad", ha="center", fontsize=12, color=DARK, zorder=10)
    # trajectory, coloured by phase
    for i, (name, t0, t1, _, _) in enumerate(MISSION):
        msk = (t >= t0 - 1e-9) & (t <= t1 + 1e-9)
        if msk.sum() < 2: continue
        ax.plot(x[msk], z[msk], color="white", lw=9, zorder=11, solid_capstyle="round")
        ax.plot(x[msk], z[msk], color=PHASE_COLORS[i], lw=5, zorder=12, solid_capstyle="round")
    # drones along the path
    asp = ((X1 - X0) / (0.94 * 17)) / ((Z1 - Z0) / (0.82 * 9.6))   # data units per inch, x over z
    snaps = [(2.0, 0, True), (8.6, 25, True), (17.5, 12, True), (31.0, 0, True), (37.0, 0, True)]
    for ts, th, pay in snaps:
        j = np.searchsorted(t, ts)
        quad_side(ax, x[j], z[j] + 1.9, 2.0, th, z=20, payload=pay, aspect=asp)
    # phase labels
    tags = [(1.95, "1  TAKEOFF\nvertical climb\n$T = 1.3\\,mg$", (14, 12), GREEN),
            (5.0, "2  CLIMB BRAKE\n$T = 0.7\\,mg$", (24, 24.5), "#5b8f5a"),
            (8.0, "3  ACCELERATE\npitch $\\theta = 25^\\circ$", (50, 25.5), ORANGE),
            (18.0, "4  CRUISE   $\\theta = 12^\\circ$,  $v \\approx 10$ m/s\n$T\\cos\\theta = mg$ holds altitude", (95, 21.5), TEAL),
            (27.5, "5  BRAKE\n$\\theta = -25^\\circ$", (160, 21.5), RED),
            (31.0, "6  HOVER\n$T = mg$, 5 s", (178, 38.0), PURPLE),
            (38.0, "7-9  DESCENT, FLARE\n& TOUCHDOWN", (175, 12), SKY)]
    for ts, txt, (lx, lz), col in tags:
        j = np.searchsorted(t, ts)
        ax.annotate("", xy=(x[j], z[j]), xytext=(lx, lz), zorder=25,
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.6, shrinkA=8, shrinkB=4))
        label(ax, lx, lz, txt, ec=col, tc=DARK, size=12)
    # axes-like scale
    ax.set_xticks(np.arange(0, 201, 25)); ax.set_yticks(np.arange(0, 41, 10))
    ax.tick_params(labelsize=12)
    ax.set_xlabel("horizontal distance $x$  [m]", fontsize=14); ax.set_ylabel("altitude $z$  [m]", fontsize=14)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.axhline(30.5, xmin=0.08, xmax=0.9, color="white", lw=1.2, ls="--", zorder=10)
    ax.text(62, 31.6, "cruise altitude 30 m", color="white", fontsize=12, ha="center", zorder=10, fontweight="bold")
    fig.text(0.5, 0.955, "Mission profile of a delivery quadcopter:  Takeoff  →  Cruise  →  Hover  →  Landing",
             ha="center", fontsize=21, color=NAVY, fontweight="bold")
    fig.text(0.5, 0.008, "Flight path computed with the RK4 trajectory model of this manual (1.5 kg quadcopter, quadratic drag); "
             "drone icons enlarged ~15x and scenery schematic.   " + NOTE, ha="center", fontsize=10.5, color=GREY)
    fig.savefig(OUT / "ill_mission_profile.png", dpi=300); plt.close(fig)


# ===================================================================================
# (c) vacuum vs drag
# ===================================================================================
def vacuum_vs_drag():
    # power-loss scenario: at 60 m altitude, 15 m/s forward, motors stop (T = 0)
    y0 = np.array([0.0, 60.0, 15.0, 0.0]); off = lambda t: (0.0, 0.0)
    tv, Yv = simulate(make_rhs(off, model="none"), y0, 20, 0.005)
    tq, Yq = simulate(make_rhs(off, model="quad"), y0, 30, 0.005)
    # powered flight: from hover, constant pitch 20 deg with altitude-hold thrust
    th = 20.0; Th = DRONE["W"] / np.cos(np.radians(th))
    ctl = lambda t: (Th, np.radians(th))
    tpv, Ypv = simulate(make_rhs(ctl, model="none"), np.array([0, 30, 0, 0.0]), 12, 0.005, stop_on_landing=False)
    tpq, Ypq = simulate(make_rhs(ctl, model="quad"), np.array([0, 30, 0, 0.0]), 12, 0.005, stop_on_landing=False)

    fig = plt.figure(figsize=(17, 10))
    fig.text(0.5, 0.955, "Ideal vacuum trajectory  vs  realistic flight through air (drag)",
             ha="center", fontsize=21, color=NAVY, fontweight="bold")
    # left: vacuum (dark, "space") ; right: air (sky)
    ASP = (85 / (0.44 * 17)) / (74 / (0.43 * 10))
    axL = fig.add_axes([0.04, 0.47, 0.44, 0.43]); axR = fig.add_axes([0.53, 0.47, 0.44, 0.43])
    for ax, title, bg in [(axL, "IN A VACUUM:  only gravity (and thrust) act", "dark"),
                          (axR, "IN AIR:  drag $D = k|v|v$ opposes the motion", "sky")]:
        ax.set_xlim(-5, 80); ax.set_ylim(-4, 70)
        if bg == "dark":
            g = np.linspace(0, 1, 256)[:, None]
            ax.imshow(g, extent=[-5, 80, -4, 70], origin="lower", aspect="auto", zorder=0,
                      cmap=mcolors.LinearSegmentedColormap.from_list("vac", ["#34495e", "#0b1622"]))
            rng = np.random.default_rng(1)
            ax.scatter(rng.uniform(-5, 80, 90), rng.uniform(8, 70, 90), s=rng.uniform(1, 8, 90), c="white",
                       alpha=0.6, zorder=1)
            tc = "white"
        else:
            sky(ax, -5, 80, -4, 70); tc = DARK
            rng = np.random.default_rng(5)
            for _ in range(30):
                yy = rng.uniform(5, 68); xx = rng.uniform(-3, 75)
                ax.plot([xx, xx + 3], [yy, yy], color="white", lw=1.6, alpha=0.7, zorder=1)
        ax.fill_between([-5, 80], -4, 0, color="#6aa05e" if bg == "sky" else "#566573", zorder=2)
        ax.set_title(title, fontsize=15, color=NAVY, pad=8)
        ax.set_xlabel("$x$  [m]", fontsize=12); ax.set_ylabel("$z$  [m]", fontsize=12)
    # vacuum panel: ballistic parabola + equally spaced time dots
    axL.plot(Yv[:, 0], Yv[:, 1], color="#f9e79f", lw=3.5, zorder=5, label="vacuum (no drag)")
    for tm in np.arange(0, tv[-1], 0.5):
        j = np.searchsorted(tv, tm); axL.plot(Yv[j, 0], Yv[j, 1], "o", color="#f9e79f", ms=6, zorder=6)
    quad_side(axL, 1, 62.6, 2.3, 0, z=20, prop_alpha=0.3, color="#d5dbdb", aspect=ASP)
    axL.text(57, 67, "motors stop at 60 m, moving forward at 15 m/s\n"
             "horizontal speed stays 15 m/s for ever,\nvertical speed grows by 9.81 m/s every second",
             color="white", fontsize=12.5, ha="center", va="top", zorder=10)
    axL.text(Yv[-1, 0] + 3, 8, f"hits ground at x = {Yv[-1,0]:.1f} m\nafter {tv[-1]:.2f} s, speed {np.hypot(*Yv[-2,2:]):.1f} m/s",
             color="#f9e79f", fontsize=12, ha="left", zorder=10)
    # air panel: drag trajectory + vacuum ghost
    axR.plot(Yv[:, 0], Yv[:, 1], color=GREY, lw=2.2, ls="--", zorder=5, label="vacuum (for comparison)")
    axR.plot(Yq[:, 0], Yq[:, 1], color=RED, lw=3.5, zorder=6, label="with quadratic drag")
    for tm in np.arange(0, tq[-1], 0.5):
        j = np.searchsorted(tq, tm); axR.plot(Yq[j, 0], Yq[j, 1], "o", color=RED, ms=6, zorder=7)
    quad_side(axR, 1, 62.6, 2.3, 0, z=20, prop_alpha=0.3, aspect=ASP)
    vt = np.sqrt(DRONE["W"] / DRONE["k"])
    axR.text(57, 67, f"drag slows the forward motion and caps\nthe fall speed near the terminal\nvelocity "
             f"$\\sqrt{{mg/k}} = {vt:.1f}$ m/s", color=DARK, fontsize=12.5, ha="center", va="top", zorder=10)
    axR.text(Yq[-1, 0] + 2, 6.5, f"lands at x = {Yq[-1,0]:.1f} m\nafter {tq[-1]:.2f} s,\nspeed {np.hypot(*Yq[-2,2:]):.1f} m/s",
             color=RED, fontsize=12, ha="left", zorder=10)
    axR.legend(loc="center right", fontsize=11, framealpha=0.9)
    # bottom: powered flight at constant pitch
    axB = fig.add_axes([0.06, 0.07, 0.42, 0.30]); axC = fig.add_axes([0.56, 0.07, 0.41, 0.30])
    axB.plot(tpv, np.hypot(Ypv[:, 2], Ypv[:, 3]), color=NAVY, lw=3, ls="--", label="vacuum: $v = g\\tan\\theta\\; t$ (no limit)")
    axB.plot(tpq, np.hypot(Ypq[:, 2], Ypq[:, 3]), color=RED, lw=3, label="with drag: levels off at the trim speed")
    axB.axhline(trim_speed(th), color=RED, lw=1.2, ls=":")
    axB.text(0.3, trim_speed(th) + 1.0, f"trim speed {trim_speed(th):.1f} m/s", color=RED, fontsize=12)
    axB.set_xlabel("time $t$  [s]", fontsize=12); axB.set_ylabel("speed  [m/s]", fontsize=12)
    axB.set_title(f"Powered flight at a fixed pitch $\\theta = {th:.0f}^\\circ$ with $T\\cos\\theta = mg$", fontsize=14, color=NAVY)
    axB.legend(fontsize=11, loc="upper left"); axB.grid(alpha=0.25)
    axC.plot(tpv, Ypv[:, 0], color=NAVY, lw=3, ls="--", label="vacuum: $x = \\frac{1}{2}g\\tan\\theta\\,t^2$")
    axC.plot(tpq, Ypq[:, 0], color=RED, lw=3, label="with drag")
    axC.set_ylabel("distance flown $x$  [m]", fontsize=12); axC.set_xlabel("time $t$  [s]", fontsize=12)
    axC.set_title("Distance covered in the same 12 s", fontsize=14, color=NAVY)
    axC.text(11.8, Ypv[-1, 0], f"{Ypv[-1,0]:.0f} m", color=NAVY, fontsize=12, ha="right", va="bottom")
    axC.text(11.8, Ypq[-1, 0] + 6, f"{Ypq[-1,0]:.0f} m", color=RED, fontsize=12, ha="right", va="bottom")
    axC.legend(fontsize=11, loc="upper left"); axC.grid(alpha=0.25)
    fig.text(0.5, 0.008, "Curves computed with the RK4 model of this manual (1.5 kg quadcopter, $C_DA = 0.05$ m$^2$, "
             "sea-level air); dots every 0.5 s; drone icons enlarged.   " + NOTE, ha="center", fontsize=10.5, color=GREY)
    fig.savefig(OUT / "ill_vacuum_vs_drag.png", dpi=300); plt.close(fig)


if __name__ == "__main__":
    thrust_decomposition(); mission_profile(); vacuum_vs_drag()
    print("illustrations written to", OUT)
