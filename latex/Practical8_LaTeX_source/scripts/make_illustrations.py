"""Three explanatory illustrations for Practical 8 (PID-controlled altitude hold of a quadcopter).

Drawn programmatically with Matplotlib: no AI image generator was available, so these are
NOT AI-generated images. All curves in them are computed with the model of p8lib.py
(illustrative 1.5 kg quadcopter, target hover altitude 10 m).
Output: 300 dpi PNG files in the folder given on the command line.
  ill_pid_roles.png       (a) P = present error (spring), I = past error (gravity-offset fixer),
                              D = future trend (shock absorber / brake)
  ill_autopilot_loop.png  (b) onboard autopilot loop: sensor -> flight controller -> ESC/motors -> altitude
  ill_step_metrics.png    (c) rise time, peak/overshoot, settling time and steady-state error on a step response
"""
import sys
from pathlib import Path
import numpy as np
from style import *
from matplotlib.patches import FancyArrowPatch, Rectangle, Circle, Polygon, Ellipse, FancyBboxPatch
from matplotlib.transforms import Affine2D
import matplotlib.colors as mcolors
from p8lib import *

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



def ruler(ax, x, y0, y1, step=2, size=10):
    ax.plot([x, x], [y0, y1], color=DARK, lw=1.4, zorder=25)
    for yy in np.arange(y0, y1 + 1e-9, step):
        ax.plot([x, x + 0.18], [yy, yy], color=DARK, lw=1.2, zorder=25)
        ax.text(x - 0.12, yy, f"{yy:g} m", ha="right", va="center", fontsize=size, color=DARK, zorder=25)


def spring(ax, x, y_top, y_bot, n=9, w=0.35, color=RED, lw=2.6, z=35):
    ys = np.linspace(y_top, y_bot, 2 * n + 1)
    xs = [x] + [x + (w if i % 2 else -w) for i in range(1, 2 * n)] + [x]
    ax.plot(xs, ys, color=color, lw=lw, zorder=z, solid_joinstyle="round")


def dashpot(ax, x, y_bot, y_top, color=ORANGE, z=35):
    # cylinder fixed to the ground, piston rod attached to the drone
    ax.add_patch(Rectangle((x - 0.45, y_bot), 0.9, 2.2, fc="#fdebd0", ec=color, lw=2.5, zorder=z))
    ax.add_patch(Rectangle((x - 0.45, y_bot), 0.9, 1.3, fc="#f5cba7", ec="none", zorder=z, alpha=0.9))  # oil
    ax.add_patch(Rectangle((x - 0.36, y_bot + 1.25), 0.72, 0.14, fc=color, ec=DARK, lw=1, zorder=z + 1))  # piston
    ax.plot([x, x], [y_bot + 1.39, y_top], color=DARK, lw=3, zorder=z + 1)                                   # rod
    for k in range(4):
        ax.add_patch(Circle((x - 0.2 + 0.13 * k, y_bot + 0.4 + 0.18 * (k % 2)), 0.05, fc="white", ec="none", zorder=z + 1))


def sky_panel(ax, title, col):
    ax.set_xlim(0, 10); ax.set_ylim(0, 14); ax.axis("off")
    sky(ax, 0, 10, 0.6, 14, top="#8fc1ea", bottom="#f2f8fd")
    xs = np.linspace(0, 10, 200)
    ax.fill_between(xs, 0, 0.6 + 0.12 * np.sin(xs * 2.1), color="#7fb77e", zorder=2)
    ax.fill_between(xs, 0, 0.3, color="#6aa05e", zorder=3)
    ax.plot([0.9, 9.8], [10, 10], color=NAVY, lw=1.8, ls="--", zorder=10)
    ax.text(9.75, 10.25, "target  $r = 10$ m", ha="right", fontsize=12, color=NAVY, zorder=10, fontweight="bold")
    ruler(ax, 0.9, 0, 12, size=9.5)
    ax.add_patch(FancyBboxPatch((0.2, 12.55), 9.6, 1.3, boxstyle="round,pad=0.02,rounding_size=0.25", fc=col, ec="none", zorder=40))
    ax.text(5.0, 13.2, title, ha="center", va="center", fontsize=17, color="white", fontweight="bold", zorder=41)


# ===================================================================================
# (a) roles of P, I and D
# ===================================================================================
def pid_roles():
    fig = plt.figure(figsize=(18, 11))
    fig.text(0.5, 0.962, "P, I and D: three ways of looking at the same altitude error  $e(t) = r - z(t)$",
             ha="center", fontsize=22, color=NAVY, fontweight="bold")
    W = ALT["W"]
    axw, axh, y0 = 0.31, 0.56, 0.355
    asp = (10 / (axw * 18)) / (14 / (axh * 11))
    # ---------------- P
    ax = fig.add_axes([0.02, y0, axw, axh]); sky_panel(ax, "P  =  PRESENT error   (a spring)", RED)
    zP = R_ALT - W / 6
    quad_side(ax, 5.0, zP, 0.95, 0, z=30, aspect=asp)
    ax.plot([4.2, 5.8], [10.0, 10.0], color=DARK, lw=4, zorder=34)        # anchor bar at the target
    for k in range(6):
        ax.plot([4.25 + 0.27 * k, 4.45 + 0.27 * k], [10.0, 10.35], color=DARK, lw=1.4, zorder=34)
    spring(ax, 5.0, 10.0, zP + 0.35, n=8, w=0.32)
    arrow(ax, (6.5, zP), (6.5, zP + 1.9), RED, lw=3.5, ms=26, z=45)
    label(ax, 7.9, zP + 1.3, "pull $K_p e$", ec=RED, tc=RED, size=13)
    arrow(ax, (3.5, zP - 0.2), (3.5, zP - 2.2), NAVY, lw=3.5, ms=26, z=45)
    label(ax, 2.35, zP - 1.6, "weight\n$mg$", ec=NAVY, tc=NAVY, size=12)
    ax.annotate("", xy=(8.9, 10.0), xytext=(8.9, zP), arrowprops=dict(arrowstyle="<->", color=DARK, lw=1.8), zorder=45)
    ax.text(9.05, (10 + zP) / 2 - 0.2, f"$e_{{ss}}$\n{W/6:.2f} m", fontsize=12, color=DARK, zorder=45, va="center")
    label(ax, 5.0, -2.6, "$u_P = K_p\\,e(t)$\nreacts to how far off the drone is NOW.\n"
          "Bigger $K_p$ = stiffer spring, faster climb.\nAlone it hangs below the target:\n"
          "$K_p e_{ss} = mg$  so  $e_{ss} = mg/K_p$.", ec=RED, tc=DARK, size=12.5)
    # ---------------- I
    ax = fig.add_axes([0.345, y0, axw, axh]); sky_panel(ax, "I  =  PAST error   (gravity-offset fixer)", PURPLE)
    quad_side(ax, 4.6, 10.0, 0.95, 0, z=30, aspect=asp)
    arrow(ax, (4.6, 10.6), (4.6, 12.35), PURPLE, lw=3.5, ms=26, z=45)
    label(ax, 3.0, 11.6, r"$K_i\!\int e\,d\tau \to mg$", ec=PURPLE, tc=PURPLE, size=12.5)
    arrow(ax, (4.6, 9.4), (4.6, 7.65), NAVY, lw=3.5, ms=26, z=45)
    label(ax, 3.3, 8.25, "$mg$", ec=NAVY, tc=NAVY, size=12.5)
    # "tank" that fills with accumulated error
    tx, ty, tw, th_ = 7.6, 2.4, 1.3, 4.2
    ax.add_patch(FancyBboxPatch((tx, ty), tw, th_, boxstyle="round,pad=0.02,rounding_size=0.2", fc="white", ec=PURPLE, lw=2.5, zorder=30))
    lev = 0.92 * th_
    ax.add_patch(Rectangle((tx + 0.08, ty + 0.08), tw - 0.16, lev, fc=PURPLE, alpha=0.55, ec="none", zorder=31))
    for k in range(1, 5):
        ax.plot([tx, tx + 0.25], [ty + k * th_ / 5] * 2, color=PURPLE, lw=1.2, zorder=32)
    ax.text(tx + tw / 2, ty + th_ + 0.45, "integral\n\"tank\"", ha="center", fontsize=11.5, color=PURPLE, zorder=33)
    ax.text(tx + tw / 2, ty - 0.45, "fills while $e > 0$", ha="center", fontsize=10.5, color=PURPLE, zorder=33)
    # inset: area under e(t)
    ins = fig.add_axes([0.345 + 0.045, y0 + 0.05, 0.15, 0.15])
    d = simulate_pid(**BASE, t_end=8, h=0.005)
    ins.fill_between(d["t"], 0, d["e"], color=PURPLE, alpha=0.35); ins.plot(d["t"], d["e"], color=PURPLE, lw=1.6)
    ins.axhline(0, color=GREY, lw=0.8); ins.set_xticks([0, 4, 8]); ins.set_yticks([0, 5, 10])
    ins.tick_params(labelsize=8); ins.set_title("shaded area $=\\int_0^t e\\,d\\tau$", fontsize=9.5, color=PURPLE)
    ins.set_xlabel("$t$ [s]", fontsize=8.5, labelpad=1); ins.set_ylabel("$e$ [m]", fontsize=8.5, labelpad=1)
    ins.patch.set_alpha(0.85)
    label(ax, 5.0, -2.6, "$u_I = K_i\\int_0^t e(\\tau)\\,d\\tau$\nremembers the error of the PAST.\n"
          "It keeps growing until it carries the\nweight by itself; then $e = 0$ exactly.", ec=PURPLE, tc=DARK, size=12.5)
    # ---------------- D
    ax = fig.add_axes([0.67, y0, axw, axh]); sky_panel(ax, "D  =  FUTURE trend   (a shock absorber)", ORANGE)
    for yy, al in [(5.2, 0.18), (6.6, 0.3), (7.8, 0.45)]:
        quad_side(ax, 4.6, yy, 0.95, 0, z=20, prop_alpha=0.15 * al, color="#aab7b8", aspect=asp)
        for p in ax.patches[-15:]:
            p.set_alpha(al)
    quad_side(ax, 4.6, 8.9, 0.95, 0, z=30, aspect=asp)
    dashpot(ax, 4.6, 0.8, 8.35)
    arrow(ax, (6.6, 7.4), (6.6, 10.3), GREEN, lw=3, ms=24, z=45, ls="--")
    label(ax, 8.2, 9.2, "climbing fast\n$\\dot z > 0$", ec=GREEN, tc=GREEN, size=12)
    arrow(ax, (2.8, 9.6), (2.8, 7.4), ORANGE, lw=3.5, ms=26, z=45)
    label(ax, 2.6, 6.6, "brake\n$-K_d\\dot z$", ec=ORANGE, tc=ORANGE, size=12.5)
    ax.plot(np.linspace(5.2, 9.6, 50), 10 + 1.0 * np.sin(np.linspace(0, 1.0 * np.pi, 50)) * np.exp(-np.linspace(0, 2, 50)),
            color=RED, ls=":", lw=2, zorder=29)
    ax.text(9.6, 11.15, "overshoot it\nprevents", ha="right", fontsize=10.5, color=RED, zorder=29)
    label(ax, 5.0, -2.6, "$u_D = K_d\\,\\dfrac{de}{dt} = -K_d\\,\\dot z$\npredicts the FUTURE from the trend:\n"
          "it brakes the climb before the target\nis reached and damps oscillations.", ec=ORANGE, tc=DARK, size=12.5)
    # ---------------- bottom banner
    bx = fig.add_axes([0.06, 0.04, 0.88, 0.15]); bx.axis("off"); bx.set_xlim(0, 1); bx.set_ylim(0, 1)
    bx.add_patch(FancyBboxPatch((0.0, 0.05), 1.0, 0.9, boxstyle="round,pad=0.0,rounding_size=0.06", fc=LIGHT, ec=NAVY, lw=2))
    bx.text(0.13, 0.62, r"$u(t) = T(t) =$", ha="center", va="center", fontsize=22, color=NAVY)
    for xc, txt, sub, col in [(0.33, r"$K_p\,e(t)$", "present", RED), (0.56, r"$K_i\int_0^t e(\tau)\,d\tau$", "past", PURPLE),
                              (0.79, r"$K_d\,\dfrac{de}{dt}$", "future", ORANGE)]:
        bx.text(xc, 0.66, txt, ha="center", va="center", fontsize=22, color=col)
        bx.text(xc, 0.40, sub, ha="center", va="center", fontsize=13, color=col, fontweight="bold")
    for xp in (0.445, 0.675):
        bx.text(xp, 0.64, "+", ha="center", va="center", fontsize=24, color=NAVY)
    bx.text(0.5, 0.17, "In the closed loop:  $m\\ddot z + (c + K_d)\\dot z + K_p z = K_p r - mg + K_i\\!\\int e\\,d\\tau$   "
            "->   $K_p$ = stiffness,  $c + K_d$ = damping,  $K_i$ term = cancels the weight.",
            ha="center", va="center", fontsize=14.5, color=DARK)
    fig.text(0.5, 0.012, "Schematic; drone icons enlarged. Positions use the manual's 1.5 kg quadcopter: P-only ($K_p = 6$) settles at 7.55 m; "
             "inset is the computed error of the baseline PID.   " + NOTE, ha="center", fontsize=10.5, color=GREY)
    fig.savefig(OUT / "ill_pid_roles.png", dpi=300); plt.close(fig)


# ===================================================================================
# (b) autopilot feedback loop
# ===================================================================================
def board(ax, cx, cy, w=3.0, h=2.0):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc="#1e8449", ec=DARK, lw=2, zorder=20))
    for k in range(10):
        ax.add_patch(Rectangle((cx - w / 2 + 0.2 + k * (w - 0.4) / 10, cy + h / 2 - 0.02), 0.12, 0.16, fc="#d4ac0d", zorder=19))
        ax.add_patch(Rectangle((cx - w / 2 + 0.2 + k * (w - 0.4) / 10, cy - h / 2 - 0.14), 0.12, 0.16, fc="#d4ac0d", zorder=19))
    ax.add_patch(Rectangle((cx - 0.55, cy - 0.45), 1.1, 0.9, fc="#1b2631", ec="#7f8c8d", lw=1.2, zorder=21))
    ax.text(cx, cy, "MCU", color="white", ha="center", va="center", fontsize=10, zorder=22, fontweight="bold")
    for dx, dy in [(-1.05, 0.5), (-1.05, -0.5), (1.0, 0.45)]:
        ax.add_patch(Rectangle((cx + dx - 0.22, cy + dy - 0.17), 0.44, 0.34, fc="#2c3e50", ec="#95a5a6", lw=0.8, zorder=21))
    ax.add_patch(Circle((cx + 1.0, cy - 0.45), 0.12, fc="#e74c3c", zorder=21))


def motor_icon(ax, cx, cy, s=0.5):
    ax.add_patch(Rectangle((cx - 0.35 * s, cy - 0.5 * s), 0.7 * s, 0.75 * s, fc="#283747", ec=DARK, lw=1, zorder=20))
    ax.add_patch(Rectangle((cx - 0.06 * s, cy + 0.25 * s), 0.12 * s, 0.25 * s, fc="#bdc3c7", ec=DARK, lw=0.8, zorder=20))
    ax.add_patch(Ellipse((cx, cy + 0.52 * s), 1.1 * s, 0.16 * s, fc="#d6eaf8", ec="#5d6d7e", lw=0.9, alpha=0.6, zorder=21))


def autopilot_loop():
    fig = plt.figure(figsize=(18, 9.6))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 18); ax.set_ylim(0, 9.6); ax.axis("off")
    ax.add_patch(Rectangle((0, 0), 18, 9.6, fc="#fbfcfd", zorder=0))
    ax.text(9, 9.05, "Inside the autopilot: the altitude-hold feedback loop of a quadcopter",
            ha="center", fontsize=23, color=NAVY, fontweight="bold")
    Y = 6.0
    # set-point
    ax.add_patch(FancyBboxPatch((0.35, Y - 0.85), 2.4, 1.7, boxstyle="round,pad=0.02,rounding_size=0.2", fc="#eaf2f8", ec=NAVY, lw=2, zorder=10))
    ax.text(1.55, Y + 0.35, "Mission plan /\npilot stick", ha="center", va="center", fontsize=12.5, color=NAVY, zorder=11)
    ax.text(1.55, Y - 0.45, "set-point  $r = 10$ m", ha="center", va="center", fontsize=12, color=DARK, zorder=11, fontweight="bold")
    # summing junction
    sx = 3.75
    ax.add_patch(Circle((sx, Y), 0.42, fc="white", ec=DARK, lw=2.2, zorder=12))
    ax.plot([sx - 0.3, sx + 0.3], [Y + 0.3, Y - 0.3], color=DARK, lw=1.5, zorder=13); ax.plot([sx - 0.3, sx + 0.3], [Y - 0.3, Y + 0.3], color=DARK, lw=1.5, zorder=13)
    ax.text(sx - 0.62, Y + 0.4, "+", fontsize=18, color=DARK); ax.text(sx + 0.12, Y - 0.95, "$-$", fontsize=20, color=DARK)
    arrow(ax, (2.75, Y), (sx - 0.42, Y), DARK, lw=2.4, ms=20); ax.text(3.0, Y + 0.2, "$r$", fontsize=16, color=DARK)
    # flight controller
    fx = 6.95
    board(ax, fx, Y)
    arrow(ax, (sx + 0.42, Y), (fx - 1.55, Y), RED, lw=2.4, ms=20)
    ax.text((sx + 0.42 + fx - 1.55) / 2, Y + 0.3, "$e = r - z_m$", fontsize=13.5, color=RED, ha="center")
    ax.text(fx, Y + 1.55, "Flight Controller", ha="center", fontsize=15, color=NAVY, fontweight="bold")
    ax.text(fx, Y - 1.55, "PID at 500 Hz:\n$u = K_p e + K_i\\int e\\,d\\tau - K_d \\dot z_m$", ha="center", va="top", fontsize=12.5, color=DARK)
    # ESC + motors
    ex = 10.65
    ax.add_patch(FancyBboxPatch((ex - 1.45, Y - 1.0), 2.9, 2.0, boxstyle="round,pad=0.02,rounding_size=0.15", fc="#f8f9f9", ec=ORANGE, lw=2.2, zorder=15))
    for k in range(4):
        ax.add_patch(Rectangle((ex - 1.25 + 0.65 * k, Y - 0.85), 0.45, 0.6, fc="#5d6d7e", ec=DARK, lw=0.8, zorder=17))
        ax.text(ex - 1.025 + 0.65 * k, Y - 0.55, "ESC", fontsize=6.5, color="white", ha="center", va="center", zorder=18)
        motor_icon(ax, ex - 1.025 + 0.65 * k, Y + 0.25, s=0.55)
    arrow(ax, (fx + 1.55, Y), (ex - 1.45, Y), ORANGE, lw=2.4, ms=20)
    ax.text((fx + 1.55 + ex - 1.45) / 2, Y + 0.2, "$u$", fontsize=16, color=ORANGE, ha="center", va="bottom")
    ax.text(ex, Y + 1.55, "ESCs + Motors", ha="center", fontsize=15, color=NAVY, fontweight="bold")
    ax.text(ex, Y - 1.55, "thrust command $u$ (PWM) -> thrust $T$\nlimits $0 \\leq T \\leq T_{\\max}$ (saturation!)", ha="center", va="top", fontsize=12.5, color=DARK)
    # drone in the sky
    dx0, dx1 = 12.9, 17.7
    sky(ax, dx0, dx1, 1.1, 8.4, top="#8fc1ea", bottom="#f2f8fd", z=1)
    ax.add_patch(Rectangle((dx0, 1.1), dx1 - dx0, 7.3, fc="none", ec=NAVY, lw=2, zorder=3))
    ax.add_patch(Rectangle((dx0, 1.1), dx1 - dx0, 0.45, fc="#7fb77e", ec="none", zorder=2))
    asp = 1.0
    quad_side(ax, 15.6, 6.1, 0.62, 0, z=30, aspect=asp)
    arrow(ax, (ex + 1.45, Y), (dx0 + 0.05, Y), GREEN, lw=2.4, ms=20)
    ax.text((ex + 1.45 + dx0) / 2, Y + 0.25, "thrust $T$", fontsize=13, color=GREEN, ha="center")
    arrow(ax, (15.6, 6.45), (15.6, 7.6), GREEN, lw=3, ms=22, z=40)
    arrow(ax, (15.95, 5.75), (15.95, 4.8), NAVY, lw=3, ms=22, z=40); ax.text(16.1, 4.9, "$mg$", fontsize=13, color=NAVY)
    ax.text(15.3, 7.95, "Drone (plant)", ha="center", fontsize=15, color=NAVY, fontweight="bold", zorder=40)
    ax.text(15.3, 2.05, "$m\\ddot z = T - mg - c\\dot z + d(t)$", ha="center", fontsize=12.5, color=DARK, zorder=40,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=NAVY, alpha=0.9))
    for yy in (6.9, 6.3, 5.7):
        arrow(ax, (dx0 + 0.15, yy), (dx0 + 1.1, yy - 0.35), "#5dade2", lw=2.2, ms=16, z=35, rad=-0.2)
    ax.text(dx0 + 0.15, 7.35, "gust $d(t)$", fontsize=12, color="#2471a3", zorder=35)
    # altitude marker and lidar beam
    ax.plot([17.3, 17.3], [1.55, 5.6], color=DARK, lw=1.2, zorder=30)
    ax.annotate("", xy=(17.3, 5.6), xytext=(17.3, 1.55), arrowprops=dict(arrowstyle="<->", color=DARK, lw=1.5), zorder=30)
    ax.text(17.45, 3.5, "$z$", fontsize=16, color=DARK, zorder=30)
    for off in (-0.12, 0.0, 0.12):
        ax.plot([15.6, 15.6 + off * 4], [5.55, 1.55], color=RED, lw=1.0, ls="--", alpha=0.7, zorder=25)
    # sensors
    sy = 2.3; snx = 8.4
    ax.add_patch(FancyBboxPatch((snx - 2.1, sy - 0.9), 4.2, 1.8, boxstyle="round,pad=0.02,rounding_size=0.15", fc="#fef9e7", ec=PURPLE, lw=2.2, zorder=15))
    ax.add_patch(Circle((snx - 1.25, sy), 0.55, fc="white", ec=DARK, lw=1.6, zorder=16))
    for a in np.linspace(200, -20, 9):
        ax.plot([snx - 1.25 + 0.42 * np.cos(np.radians(a)), snx - 1.25 + 0.5 * np.cos(np.radians(a))],
                [sy + 0.42 * np.sin(np.radians(a)), sy + 0.5 * np.sin(np.radians(a))], color=DARK, lw=1, zorder=17)
    ax.plot([snx - 1.25, snx - 1.25 + 0.38 * np.cos(np.radians(50))], [sy, sy + 0.38 * np.sin(np.radians(50))], color=RED, lw=2, zorder=17)
    ax.text(snx - 1.25, sy - 0.75, "barometer", ha="center", fontsize=9.5, color=DARK, zorder=17)
    ax.add_patch(Rectangle((snx + 0.55, sy - 0.3), 0.9, 0.6, fc="#2c3e50", ec=DARK, zorder=16))
    ax.add_patch(Circle((snx + 1.0, sy), 0.17, fc=RED, ec="white", lw=1, zorder=17))
    ax.text(snx + 1.0, sy - 0.75, "LiDAR", ha="center", fontsize=9.5, color=DARK, zorder=17)
    ax.text(snx, sy + 1.2, "Sensors", ha="center", fontsize=15, color=NAVY, fontweight="bold")
    # feedback path
    ax.plot([15.3, 15.3], [1.1, 0.55], color=PURPLE, lw=2.4, zorder=10)
    ax.plot([15.3, snx + 3.2], [0.55, 0.55], color=PURPLE, lw=2.4, zorder=10)
    ax.plot([snx + 3.2, snx + 3.2], [0.55, sy], color=PURPLE, lw=2.4, zorder=10)
    arrow(ax, (snx + 3.2, sy), (snx + 2.1, sy), PURPLE, lw=2.4, ms=20)
    ax.text(snx + 3.35, 1.35, "true altitude $z$", fontsize=12, color=PURPLE)
    ax.plot([snx - 2.1, sx], [sy, sy], color=PURPLE, lw=2.4, zorder=10)
    arrow(ax, (sx, sy), (sx, Y - 0.42), PURPLE, lw=2.4, ms=20)
    ax.text(sx + 0.2, (sy + Y) / 2 - 0.4, "measured\naltitude $z_m$\n(+ noise)", fontsize=12, color=PURPLE)
    ax.text(9.0, 0.12, "Schematic, not to scale; numbers are the illustrative 1.5 kg quadcopter of this manual.   " + NOTE,
            ha="center", fontsize=10.5, color=GREY)
    fig.savefig(OUT / "ill_autopilot_loop.png", dpi=300); plt.close(fig)


# ===================================================================================
# (c) time-domain performance metrics
# ===================================================================================
def step_metrics():
    Kp, Kd = 6.0, 2.0
    d = continuous_pid(Kp, 0, Kd, t_end=8, n=8001)
    t, z = d["t"], d["y"]; zf = R_ALT - ALT["W"] / Kp
    M = metrics(t, z, final=zf); so = second_order(Kp, Kd)
    t10 = t[np.argmax(z >= 0.1 * zf)]; t90 = t[np.argmax(z >= 0.9 * zf)]
    fig = plt.figure(figsize=(17, 9.4))
    fig.text(0.5, 0.955, "Reading a step response: rise time, overshoot, settling time and steady-state error",
             ha="center", fontsize=21, color=NAVY, fontweight="bold")
    ax = fig.add_axes([0.06, 0.11, 0.6, 0.79])
    band = 0.02 * zf
    ax.axhspan(zf - band, zf + band, color=GREEN, alpha=0.18, zorder=1)
    ax.plot(t, z, color=NAVY, lw=3.2, zorder=10)
    ax.axhline(R_ALT, color=GREY, ls="--", lw=1.6); ax.text(7.95, R_ALT + 0.15, "target $r = 10$ m", ha="right", fontsize=13, color=GREY)
    ax.axhline(zf, color=ORANGE, ls=":", lw=1.6); ax.text(7.95, zf - 0.45, f"final value $z_\\infty = {zf:.2f}$ m", ha="right", fontsize=13, color=ORANGE)
    ax.text(7.95, zf + band + 0.08, "$\\pm 2\\%$ band", ha="right", fontsize=11.5, color=GREEN)
    # rise time
    for yy in (0.1 * zf, 0.9 * zf):
        ax.axhline(yy, xmax=0.2, color=TEAL, lw=1, ls=":")
    ax.plot([t10, t10], [0, 0.1 * zf], color=TEAL, lw=1.2, ls="--"); ax.plot([t90, t90], [0, 0.9 * zf], color=TEAL, lw=1.2, ls="--")
    ax.annotate("", xy=(t90, 0.45), xytext=(t10, 0.45), arrowprops=dict(arrowstyle="<->", color=TEAL, lw=2))
    label(ax, (t10 + t90) / 2 + 0.75, 1.35, f"rise time $t_r$ (10-90 %)\n= {M['tr']:.2f} s", ec=TEAL, tc=TEAL, size=12.5)
    ax.text(0.03, 0.1 * zf + 0.12, "10 %", fontsize=10.5, color=TEAL); ax.text(0.03, 0.9 * zf + 0.12, "90 %", fontsize=10.5, color=TEAL)
    # peak and overshoot
    ax.plot(M["tp"], M["ypeak"], "o", color=RED, ms=10, zorder=12)
    ax.plot([M["tp"], M["tp"]], [0, M["ypeak"]], color=RED, ls="--", lw=1.2)
    ax.annotate("", xy=(M["tp"] + 0.12, M["ypeak"]), xytext=(M["tp"] + 0.12, zf), arrowprops=dict(arrowstyle="<->", color=RED, lw=2))
    label(ax, M["tp"] + 1.45, M["ypeak"] + 0.55, f"overshoot $M_p$ = {M['ypeak']-zf:.2f} m\n= {M['OS']:.1f} % of the change", ec=RED, tc=RED, size=12.5)
    label(ax, M["tp"] + 0.05, 3.2, f"peak time\n$t_p$ = {M['tp']:.2f} s", ec=RED, tc=RED, size=12)
    # settling
    ax.plot([M["ts"], M["ts"]], [0, zf - band], color=GREEN, ls="--", lw=1.6)
    label(ax, M["ts"] + 0.05, 4.9, f"settling time $t_s$ (2 %)\n= {M['ts']:.2f} s", ec=GREEN, tc=GREEN, size=12.5)
    # steady-state error
    ax.annotate("", xy=(7.0, R_ALT), xytext=(7.0, zf), arrowprops=dict(arrowstyle="<->", color=PURPLE, lw=2.2))
    label(ax, 6.0, (R_ALT + zf) / 2 + 0.25, f"steady-state error\n$e_{{ss}} = r - z_\\infty$ = {R_ALT-zf:.2f} m", ec=PURPLE, tc=PURPLE, size=12.5)
    ax.set_xlim(0, 8); ax.set_ylim(0, 11.2)
    ax.set_xlabel("time $t$  [s]", fontsize=14); ax.set_ylabel("altitude $z$  [m]", fontsize=14); ax.tick_params(labelsize=12)
    ax.grid(alpha=0.25)
    # drone hovering at the final value
    asp = (8 / (0.6 * 17)) / (11.2 / (0.79 * 9.4))
    quad_side(ax, 7.45, zf - 1.15, 0.28, 0, z=20, aspect=asp)
    # definition card
    bx = fig.add_axes([0.69, 0.11, 0.29, 0.79]); bx.axis("off"); bx.set_xlim(0, 1); bx.set_ylim(0, 1)
    bx.add_patch(FancyBboxPatch((0.01, 0.01), 0.98, 0.98, boxstyle="round,pad=0.0,rounding_size=0.04", fc=LIGHT, ec=NAVY, lw=2))
    bx.text(0.5, 0.95, "This curve: P-D control", ha="center", fontsize=16, color=NAVY, fontweight="bold")
    lines = [(r"$K_p = 6$ N/m,  $K_d = 2$ N s/m,  $K_i = 0$", DARK),
             (r"$m = 1.5$ kg,  $c = 0.5$ N s/m", DARK),
             (rf"$\omega_n = \sqrt{{K_p/m}} = {so['wn']:.2f}$ rad/s", DARK),
             (rf"$\zeta = \dfrac{{c+K_d}}{{2\sqrt{{mK_p}}}} = {so['zeta']:.3f}$", DARK),
             ("Formulas (2nd-order, no zero):", NAVY),
             (rf"$t_p = \pi/\omega_d = {so['Tp']:.3f}$ s", RED),
             (rf"%OS $= 100\,e^{{-\zeta\pi/\sqrt{{1-\zeta^2}}}} = {so['OS']:.1f}$ %", RED),
             (rf"$t_s \approx 4/(\zeta\omega_n) = {so['Ts']:.1f}$ s  (sim. {M['ts']:.2f} s)", GREEN),
             (rf"$e_{{ss}} = mg/K_p = {ALT['W']/Kp:.3f}$ m", PURPLE),
             ("Good hover controller targets:", NAVY),
             ("small $t_r$, %OS < 10 %,", DARK), ("short $t_s$, and $e_{ss} = 0$", DARK),
             ("(add $K_i$ to remove $e_{ss}$)", DARK)]
    yy = 0.87
    for L, col in lines:
        big = "dfrac" in L
        bx.text(0.07, yy, L, fontsize=13.5, color=col, va="center", fontweight="bold" if col == NAVY else "normal")
        yy -= 0.085 if big else 0.062
    fig.text(0.5, 0.012, "Curve computed from the closed-loop ODE $m\\ddot z + (c + K_d)\\dot z + K_p z = K_p r - mg$ (drone icon enlarged).   " + NOTE,
             ha="center", fontsize=10.5, color=GREY)
    fig.savefig(OUT / "ill_step_metrics.png", dpi=300); plt.close(fig)


if __name__ == "__main__":
    pid_roles(); autopilot_loop(); step_metrics()
    print("illustrations written to", OUT)
