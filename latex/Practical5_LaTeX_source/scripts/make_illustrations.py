"""Three explanatory illustrations for Practical 5 (Simultaneous / coupled linear ODEs).

Drawn programmatically with Matplotlib: no AI image generator was available, so these are
NOT AI-generated images. Every curve, arrow field and number in them is computed from the
same models (p5lib.py, illustrative example parameters) that are used in the manual.
Output: 300 dpi PNG files in the folder given on the command line.
  ill_coupled_quad.png    (a) pitch -> forward velocity -> drag / speed-hold -> pitch: a coupled loop
  ill_motor_cutaway.png   (b) cutaway of an outrunner drone motor: electrical <-> mechanical coupling
  ill_phase_poster.png    (c) reference poster of phase portraits: node, saddle, spiral, centre
"""
import sys
from pathlib import Path
import numpy as np
from style import *
from matplotlib.patches import (FancyBboxPatch, FancyArrowPatch, Ellipse, Rectangle, Circle,
                                Polygon, Wedge, Arc)
import matplotlib.colors as mcolors
import matplotlib.transforms as mtrans
from p5lib import *

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "../figures"); OUT.mkdir(exist_ok=True, parents=True)
plt.rcParams["axes.grid"] = False
DARK = "#2c3e50"; METAL = "#aab7c4"; COPPER = "#c8752a"; YELLOW = "#f4d03f"
NOTE = "Drawn programmatically with Python/Matplotlib from the model equations; not AI-generated."


def sky(ax, x0, x1, y0, y1, top="#cfe3f7", bottom="#f7fbff"):
    grad = np.linspace(0, 1, 256).reshape(-1, 1)
    cmap = mcolors.LinearSegmentedColormap.from_list("s", [bottom, top])
    ax.imshow(grad, extent=[x0, x1, y0, y1], origin="lower", cmap=cmap, aspect="auto", zorder=0)


def arrow(ax, p, q, color, lw=3, ms=22, z=20, style="-|>", ls="-", rad=0.0):
    a = FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, lw=lw, color=color, zorder=z,
                        linestyle=ls, shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}")
    ax.add_patch(a); return a


def box(ax, x, y, w, h, text, fc, ec, size=13, tc="k", z=30, bold=True):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.25",
                                fc=fc, ec=ec, lw=2.2, zorder=z))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, color=tc, zorder=z + 1,
            fontweight="bold" if bold else "normal")


def quad_side(ax, cx, cy, ang_deg, s=1.0, body=NAVY, z=10):
    """Side view of a quadcopter (nose to the right), pitched by ang_deg (nose-up positive)."""
    tr = mtrans.Affine2D().scale(s).rotate_deg(ang_deg).translate(cx, cy) + ax.transData
    parts = [Rectangle((-1.9, -0.07), 3.8, 0.14, fc="#34495e", ec="none"),
             FancyBboxPatch((-0.7, -0.22), 1.4, 0.44, boxstyle="round,pad=0.02,rounding_size=0.15",
                            fc=body, ec="white", lw=1.0),
             Rectangle((-1.95, 0.07), 0.22, 0.28, fc=DARK, ec="none"),
             Rectangle((1.73, 0.07), 0.22, 0.28, fc=DARK, ec="none"),
             Ellipse((-1.84, 0.40), 1.3, 0.10, fc="#85c1e9", ec="#1f618d", lw=0.8),
             Ellipse((1.84, 0.40), 1.3, 0.10, fc="#85c1e9", ec="#1f618d", lw=0.8),
             Rectangle((-0.65, -0.55), 0.08, 0.35, fc=DARK, ec="none"),
             Rectangle((0.57, -0.55), 0.08, 0.35, fc=DARK, ec="none"),
             Rectangle((-0.85, -0.62), 1.7, 0.08, fc=DARK, ec="none"),
             Circle((0.62, -0.05), 0.13, fc=ORANGE, ec="white", lw=0.8)]
    for p in parts:
        p.set_transform(tr); p.set_zorder(z); ax.add_patch(p)


# ===================================================================================
# (a) coupled variables in a quadcopter
# ===================================================================================
def coupled_quad():
    fig = plt.figure(figsize=(16, 10.5))
    ax = fig.add_axes([0, 0.08, 0.64, 0.84]); ax.set_xlim(0, 20); ax.set_ylim(0, 14); ax.axis("off")
    sky(ax, 0, 20, 0, 14)
    ax.text(10, 13.3, "Coupled variables: pitch drives speed, speed feeds back on pitch",
            ha="center", fontsize=19, fontweight="bold", color=NAVY, zorder=40)
    # drone, pitched nose-down 12 deg -> accelerates forward (to the right)
    th = -12
    cx, cy = 10, 6.0
    quad_side(ax, cx, cy, th, s=1.55)
    nrm = np.radians(90 + th)
    T0 = np.array([cx, cy]) + 0.4 * np.array([np.cos(nrm), np.sin(nrm)])
    T1 = T0 + 2.8 * np.array([np.cos(nrm), np.sin(nrm)])
    arrow(ax, T0, T1, RED, lw=4, ms=28, z=25)
    ax.text(T1[0] - 0.3, T1[1] + 0.35, "thrust $T$", color=RED, fontsize=14, fontweight="bold", ha="center", zorder=40)
    arrow(ax, T0, (T1[0], T0[1]), ORANGE, lw=3, ms=22, z=25, ls="--")
    ax.text(cx + 2.9, cy + 1.75, "horizontal part\n$T\\sin|\\theta| \\approx mg|\\theta|$:\nforward push", color=ORANGE, fontsize=12.5, zorder=40)
    arrow(ax, (cx, T0[1] - 0.1), (cx, T1[1]), GREY, lw=1.5, ms=14, z=24, ls=":")
    ax.add_patch(Arc((cx, cy), 4.2, 4.2, theta1=90 + th, theta2=90, color=PURPLE, lw=2.2, zorder=26))
    ax.text(cx - 2.6, cy + 2.3, "pitch $\\theta$", color=PURPLE, fontsize=14, fontweight="bold", zorder=40)
    # velocity and drag
    arrow(ax, (cx + 2.6, cy - 1.3), (cx + 5.6, cy - 1.3), NAVY, lw=4, ms=26)
    ax.text(cx + 4.1, cy - 0.85, "velocity $u$", color=NAVY, fontsize=14, fontweight="bold", ha="center", zorder=40)
    arrow(ax, (cx - 2.6, cy - 1.3), (cx - 4.9, cy - 1.3), TEAL, lw=4, ms=26)
    ax.text(cx - 3.75, cy - 0.85, "drag $X_u u$", color=TEAL, fontsize=14, fontweight="bold", ha="center", zorder=40)
    for k in range(5):  # air streaks
        y = 3.0 + 0.3 * k
        ax.plot([5.0 + 0.5 * k, 7.6 + 0.5 * k], [y, y], color=SKY, lw=1.6, alpha=0.6, zorder=3)
    # the loop
    nodes = {"P": (3.4, 10.4, "PITCH  $\\theta$", PURPLE), "F": (16.6, 10.4, "HORIZONTAL FORCE\n$-g\\,\\theta$", ORANGE),
             "U": (16.6, 2.0, "FORWARD SPEED  $u$", NAVY), "D": (3.4, 2.0, "DRAG $+$ SPEED-HOLD\n$X_u u$,  $\\theta_c = k_u u$", TEAL)}
    for k, (x, y, s, c) in nodes.items():
        box(ax, x, y, 5.2, 1.5, s, "white", c, size=12.5, tc=c)
    arrow(ax, (6.1, 10.4), (13.9, 10.4), PURPLE, lw=3, ms=24, z=29)
    ax.text(10, 10.75, "tilt the thrust", fontsize=12, color=PURPLE, ha="center", zorder=40, style="italic")
    arrow(ax, (16.6, 9.6), (16.6, 2.8), ORANGE, lw=3, ms=24, z=29)
    ax.text(17.0, 6.2, "accelerate:\n$\\dot u = X_u u - g\\theta$", fontsize=12, color=ORANGE, zorder=40)
    arrow(ax, (13.9, 2.0), (6.1, 2.0), NAVY, lw=3, ms=24, z=29)
    ax.text(10, 1.15, "faster  $\\Rightarrow$  more drag, and the controller pitches back", fontsize=12, color=NAVY, ha="center", zorder=40, style="italic")
    arrow(ax, (3.4, 2.8), (3.4, 9.6), TEAL, lw=3, ms=24, z=29)
    ax.text(0.25, 6.2, "pitch\nresponds:\n$\\dot\\theta = 0.5u - 3\\theta$", fontsize=12, color=TEAL, zorder=40)
    # right panel: matrix + time histories
    axm = fig.add_axes([0.655, 0.60, 0.33, 0.30]); axm.axis("off"); axm.set_xlim(0, 10); axm.set_ylim(0, 10)
    axm.add_patch(FancyBboxPatch((0.1, 0.2), 9.8, 9.6, boxstyle="round,pad=0,rounding_size=0.4", fc="white", ec=NAVY, lw=2))
    axm.text(5, 8.8, "The loop as ONE matrix equation", ha="center", fontsize=14, fontweight="bold", color=NAVY)
    axm.text(5, 6.6, "$\\frac{d}{dt}\\begin{bmatrix}u\\\\ \\theta\\end{bmatrix}$" if False else "$\\dot u = -1\\,u\\; -10\\,\\theta$", ha="center", fontsize=17, color=DARK)
    axm.text(5, 5.2, "$\\dot\\theta = \\;0.5\\,u\\; - 3\\,\\theta$", ha="center", fontsize=17, color=DARK)
    axm.text(5, 3.4, "$A = [[-1, \\mathbf{-10}], [\\mathbf{0.5}, -3]]$", ha="center", fontsize=15, color=DARK)
    axm.text(5, 1.5, "off-diagonal entries ($-10$, $0.5$) are the COUPLING.\nSet them to zero and the loop is cut.",
             ha="center", fontsize=11.5, color=RED)
    axt = fig.add_axes([0.69, 0.13, 0.29, 0.38])
    t = np.linspace(0, 3.5, 400)
    u = np.exp(-2 * t) * (2 * np.cos(2 * t) + np.sin(2 * t)); thd = np.degrees(np.exp(-2 * t) * np.sin(2 * t) / 2)
    axt.plot(t, u, color=NAVY, lw=2.6, label="speed error $u$ (m/s)")
    axt.plot(t, thd / 5, color=PURPLE, lw=2.6, label="pitch $\\theta$ (deg / 5)")
    axt.axhline(0, color=GREY, lw=0.8); axt.grid(True, alpha=0.25)
    axt.set_xlabel("time $t$ (s)"); axt.legend(fontsize=11)
    axt.set_title("2 m/s gust: both states move together\n$\\lambda = -2 \\pm 2i$ (a damped spiral)", fontsize=12.5)
    fig.text(0.5, 0.02, "Simplified linearised speed-hold model, illustrative gains ($g \\approx 10$ m/s$^2$ rounded).   " + NOTE,
             ha="center", fontsize=11, color=GREY)
    fig.savefig(OUT / "ill_coupled_quad.png", dpi=300); plt.close(fig); print("wrote ill_coupled_quad.png")


# ===================================================================================
# (b) cutaway of an outrunner (BLDC) drone motor
# ===================================================================================
def motor_cutaway():
    fig = plt.figure(figsize=(16, 10.5))
    ax = fig.add_axes([0.0, 0.07, 1.0, 0.86]); ax.set_xlim(0, 32); ax.set_ylim(0, 19); ax.axis("off"); ax.set_aspect("equal")
    ax.text(16, 18.4, "Inside a drone motor: two coupled domains, one state vector $(i,\\ \\omega)$",
            ha="center", fontsize=20, fontweight="bold", color=NAVY)
    C = np.array([16.0, 9.4])
    # rotor bell (outer)
    ax.add_patch(Circle(C, 5.2, fc="#5d6d7e", ec=DARK, lw=2, zorder=2))
    ax.add_patch(Circle(C, 4.75, fc="#d5dbe1", ec=DARK, lw=1, zorder=3))
    # magnets (alternating N/S)
    nmag = 14
    for k in range(nmag):
        a0 = 360 / nmag * k
        ax.add_patch(Wedge(C, 4.75, a0 + 2, a0 + 360 / nmag - 2, width=0.55,
                           fc=RED if k % 2 == 0 else SKY, ec=DARK, lw=0.8, zorder=4))
        am = np.radians(a0 + 180 / nmag)
        ax.text(*(C + 4.47 * np.array([np.cos(am), np.sin(am)])), "N" if k % 2 == 0 else "S",
                ha="center", va="center", fontsize=8, color="white", fontweight="bold", zorder=5)
    # air gap and stator teeth with copper windings
    ax.add_patch(Circle(C, 4.05, fc="white", ec="none", zorder=4))
    ax.add_patch(Circle(C, 2.0, fc="#7f8c8d", ec=DARK, lw=1.2, zorder=5))
    nt = 12
    for k in range(nt):
        a = np.radians(360 / nt * k); d = np.array([np.cos(a), np.sin(a)]); p = np.array([-d[1], d[0]])
        base = C + 1.9 * d; tip = C + 3.9 * d
        tooth = Polygon([base - 0.28 * p, tip - 0.28 * p, tip - 0.6 * p + 0.0 * d, tip + 0.6 * p, tip + 0.28 * p,
                         base + 0.28 * p], closed=True, fc="#95a5a6", ec=DARK, lw=0.8, zorder=6)
        ax.add_patch(tooth)
        coil = Polygon([C + 2.25 * d - 0.55 * p, C + 3.45 * d - 0.55 * p, C + 3.45 * d + 0.55 * p, C + 2.25 * d + 0.55 * p],
                       closed=True, fc=COPPER, ec="#7e4a14", lw=0.8, zorder=7, alpha=0.95)
        ax.add_patch(coil)
        for s in np.linspace(2.35, 3.35, 5):
            q1 = C + s * d - 0.55 * p; q2 = C + s * d + 0.55 * p
            ax.plot([q1[0], q2[0]], [q1[1], q2[1]], color="#7e4a14", lw=0.8, zorder=8)
    ax.add_patch(Circle(C, 0.55, fc=DARK, ec="k", lw=1, zorder=9))
    ax.add_patch(Circle(C, 0.22, fc=METAL, ec="k", lw=0.8, zorder=10))
    # cutaway "slice" marker and rotation arrow
    ax.add_patch(Arc(C, 12.0, 12.0, theta1=20, theta2=110, color=NAVY, lw=3, zorder=11))
    arrow(ax, tuple(C + 6.0 * np.array([np.cos(np.radians(30)), np.sin(np.radians(30))])),
          tuple(C + 6.0 * np.array([np.cos(np.radians(18)), np.sin(np.radians(18))])), NAVY, lw=3, ms=24, rad=-0.15)
    ax.text(C[0] + 1.6, C[1] + 6.7, "rotor speed $\\omega$", color=NAVY, fontsize=14, fontweight="bold")
    # callouts
    def call(pt, txt, xy, col):
        ax.annotate(txt, pt, xytext=xy, fontsize=11.5, color=col, ha="center", va="center", zorder=30,
                    arrowprops=dict(arrowstyle="-", color=col, lw=1.3),
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=col, lw=1.2))
    call(tuple(C + np.array([-2.0, 2.0])), "copper coils (stator)\ncarry current $i$", (11.0, 17.0), COPPER)
    call(tuple(C + np.array([-3.25, -3.25])), "permanent magnets\non the rotating bell", (9.0, 2.2), RED)
    call(tuple(C + np.array([3.7, -3.7])), "rotor bell: inertia $J$\nbearing + air drag $b$", (23.3, 2.2), DARK)
    ax.text(C[0], C[1] - 1.05, "shaft", ha="center", fontsize=10, color="white", fontweight="bold", zorder=12)
    # electrical domain panel
    axe = fig.add_axes([0.005, 0.30, 0.235, 0.42]); axe.set_xlim(0, 10); axe.set_ylim(0, 10); axe.axis("off")
    axe.add_patch(FancyBboxPatch((0.1, 0.1), 9.8, 9.8, boxstyle="round,pad=0,rounding_size=0.4", fc="#fff8f0", ec=ORANGE, lw=2.4))
    axe.text(5, 9.1, "ELECTRICAL DOMAIN", ha="center", fontsize=14, fontweight="bold", color=ORANGE)
    # circuit: battery - R - L - back-emf
    axe.plot([1.2, 1.2, 8.8, 8.8, 1.2], [2.2, 7.2, 7.2, 2.2, 2.2], color=DARK, lw=2)
    axe.add_patch(Rectangle((2.5, 6.85), 1.6, 0.7, fc="white", ec=DARK, lw=2, zorder=3)); axe.text(3.3, 7.95, "$R$", ha="center", fontsize=13)
    for k in range(4):
        axe.add_patch(Arc((5.15 + 0.5 * k, 7.2), 0.5, 0.7, theta1=0, theta2=180, lw=2, color=DARK, zorder=3))
    axe.add_patch(Rectangle((4.85, 6.9), 2.1, 0.28, fc="#fff8f0", ec="none", zorder=2))
    axe.text(6.0, 7.95, "$L$", ha="center", fontsize=13)
    axe.add_patch(Circle((8.8, 4.7), 0.75, fc="white", ec=DARK, lw=2, zorder=3)); axe.text(8.8, 4.7, "$K\\omega$", ha="center", va="center", fontsize=11, zorder=4)
    axe.add_patch(Rectangle((0.75, 4.2), 0.9, 0.18, fc=DARK, zorder=3)); axe.add_patch(Rectangle((0.95, 4.75), 0.5, 0.18, fc=DARK, zorder=3))
    axe.text(0.5, 3.4, "$V$", fontsize=13)
    arrow(axe, (2.2, 7.55), (3.0, 7.55), RED, lw=2, ms=14); axe.text(2.0, 7.75, "$i$", color=RED, fontsize=13)
    axe.text(5, 1.15, "$L\\,\\frac{di}{dt} = V - R\\,i - K\\,\\omega$", ha="center", fontsize=14.5, color=DARK)
    # mechanical domain panel
    axk = fig.add_axes([0.76, 0.30, 0.235, 0.42]); axk.set_xlim(0, 10); axk.set_ylim(0, 10); axk.axis("off")
    axk.add_patch(FancyBboxPatch((0.1, 0.1), 9.8, 9.8, boxstyle="round,pad=0,rounding_size=0.4", fc="#f0f6fb", ec=NAVY, lw=2.4))
    axk.text(5, 9.1, "MECHANICAL DOMAIN", ha="center", fontsize=14, fontweight="bold", color=NAVY)
    axk.add_patch(Ellipse((5, 5.4), 5.2, 1.4, fc="#d5dbe1", ec=DARK, lw=2))
    axk.add_patch(Ellipse((5, 5.4), 7.6, 0.35, fc="#85c1e9", ec="#1f618d", lw=1.2, alpha=0.9))
    axk.add_patch(Rectangle((4.8, 3.2), 0.4, 2.2, fc=METAL, ec=DARK))
    axk.add_patch(Arc((5, 5.4), 8.2, 2.6, theta1=200, theta2=340, color=NAVY, lw=2.2))
    axk.text(5, 3.0 - 0.3, "torque $K i$ spins it up;\ndrag $b\\omega$ + load $\\tau_L$ slow it", ha="center", fontsize=11.5, color=DARK, va="top")
    axk.text(5, 1.15, "$J\\,\\frac{d\\omega}{dt} = K\\,i - b\\,\\omega - \\tau_L$", ha="center", fontsize=14.5, color=DARK)
    # coupling arrows across the motor
    arrow(ax, (7.7, 12.6), (11.2, 11.6), RED, lw=3.4, ms=26, rad=-0.15)
    ax.text(9.6, 15.0, "current makes torque\n$\\tau = K_t\\, i$", color=RED, fontsize=13, fontweight="bold", ha="center")
    arrow(ax, (20.8, 6.2), (24.3, 5.4), NAVY, lw=3.4, ms=26, rad=-0.15)
    arrow(ax, (24.3, 12.4), (20.8, 11.8), PURPLE, lw=3.4, ms=26, rad=0.15)
    ax.text(27.0, 16.0, "spinning magnets make\nback-EMF $e = K_e\\,\\omega$\n(which opposes $V$)", color=PURPLE, fontsize=13, fontweight="bold", ha="center")
    ax.text(22.6, 4.3, "speed $\\omega$ drives\nthe propeller", color=NAVY, fontsize=12.5, fontweight="bold", ha="center")
    # state-space banner
    fig.text(0.5, 0.075, "$\\frac{d}{dt}(i,\\ \\omega) = A\\,(i,\\ \\omega) + B\\,(V,\\ \\tau_L)$  with  "
             "$A = [[-R/L,\\ -K/L],\\ [K/J,\\ -b/J]]$  :  the off-diagonal $K$ terms ARE the electromechanical coupling",
             ha="center", fontsize=14, color=DARK, bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=TEAL, lw=1.8))
    fig.text(0.5, 0.02, "Schematic, not to scale; illustrative 2212-class values $R=0.2\\,\\Omega$, $L=0.5$ mH, $K=0.01$ V s/rad.   " + NOTE,
             ha="center", fontsize=11, color=GREY)
    fig.savefig(OUT / "ill_motor_cutaway.png", dpi=300); plt.close(fig); print("wrote ill_motor_cutaway.png")


# ===================================================================================
# (c) phase-portrait reference poster
# ===================================================================================
POSTER = [("STABLE NODE", [[-3, 0.0], [0.0, -1]], GREEN, "real, both negative", "STABLE",
           "lateral sway after a side gust:\nslides back without rocking"),
          ("SADDLE POINT", [[1, 2], [2, 1]], RED, "real, opposite signs", "UNSTABLE",
           "speed-hold gain with the WRONG sign:\nalmost every start diverges"),
          ("STABLE SPIRAL", [[-0.5, 2], [-2, -0.5]], TEAL, "complex, negative real part", "STABLE",
           "speed-hold drone after a gust:\nrocks a little, then settles"),
          ("CENTRE", [[0, 2], [-2, 0]], PURPLE, "purely imaginary", "NEUTRAL",
           "ideal frictionless gimbal:\noscillates for ever (no damping)")]


def mini_eig(ax, w, col):
    ax.axhline(0, color=GREY, lw=0.8); ax.axvline(0, color=GREY, lw=0.8)
    ax.axvspan(-3.5, 0, color=GREEN, alpha=0.08)
    for z in w:
        ax.plot(z.real, z.imag, "x", color=col, ms=13, mew=3.5)
    ax.set_xlim(-3.5, 3.5); ax.set_ylim(-3.5, 3.5); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("eigenvalues", fontsize=10, color=GREY, pad=2)
    ax.text(3.3, 0.25, "Re", fontsize=8, color=GREY, ha="right"); ax.text(0.2, 3.0, "Im", fontsize=8, color=GREY)


def phase_poster():
    fig = plt.figure(figsize=(16, 12.5))
    fig.patch.set_facecolor("#f7f9fb")
    fig.text(0.5, 0.965, "PHASE-PLANE STABILITY PORTRAITS", ha="center", fontsize=26, fontweight="bold", color=NAVY)
    fig.text(0.5, 0.935, "$\\dot X = AX$ for a $2\\times 2$ matrix $A$:  the eigenvalues decide the picture",
             ha="center", fontsize=15, color=DARK)
    for k, (name, A, col, eig_txt, badge, drone) in enumerate(POSTER):
        r, c = divmod(k, 2)
        x0 = 0.03 + c * 0.485; y0 = 0.50 - r * 0.445
        bg = fig.add_axes([x0, y0, 0.455, 0.415]); bg.set_xlim(0, 1); bg.set_ylim(0, 1); bg.axis("off")
        bg.add_patch(FancyBboxPatch((0.005, 0.005), 0.99, 0.99, boxstyle="round,pad=0,rounding_size=0.03",
                                    fc="white", ec=col, lw=3))
        bg.add_patch(FancyBboxPatch((0.005, 0.885), 0.99, 0.11, boxstyle="round,pad=0,rounding_size=0.03", fc=col, ec=col))
        bg.text(0.04, 0.94, name, fontsize=17, fontweight="bold", color="white", va="center")
        bg.text(0.96, 0.94, badge, fontsize=13, fontweight="bold", color=col, va="center", ha="right",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="white"))
        A = np.array(A, float); w = np.linalg.eigvals(A)
        ax = fig.add_axes([x0 + 0.02, y0 + 0.03, 0.26, 0.33])
        g = np.linspace(-2, 2, 200); X, Y = np.meshgrid(g, g)
        U = A[0, 0] * X + A[0, 1] * Y; V = A[1, 0] * X + A[1, 1] * Y
        spd = np.hypot(U, V)
        ax.streamplot(X, Y, U, V, color=np.log(spd + 0.05), cmap=mcolors.LinearSegmentedColormap.from_list("c", ["#c9d6e3", col]),
                      density=1.25, linewidth=1.4, arrowsize=1.3)
        if np.all(np.abs(w.imag) < 1e-12):
            _, v = np.linalg.eig(A)
            for j in range(2):
                d = v[:, j].real * 3
                ax.plot([-d[0], d[0]], [-d[1], d[1]], "--", color=DARK, lw=1.6)
        ax.plot(0, 0, "o", color=col, ms=10, mec="k")
        ax.set_xlim(-2, 2); ax.set_ylim(-2, 2); ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
        for s in ax.spines.values(): s.set_visible(True); s.set_color("#c9d6e3")
        axe = fig.add_axes([x0 + 0.315, y0 + 0.205, 0.12, 0.14]); mini_eig(axe, w, col)
        ws = ",  ".join(f"{z.real:.3g}" + (f"{z.imag:+.3g}i" if abs(z.imag) > 1e-9 else "") for z in w)
        bg.text(0.635, 0.39, f"$\\lambda$ = {ws}", fontsize=12.5, color=DARK)
        bg.text(0.635, 0.315, eig_txt, fontsize=12, color=col, fontweight="bold")
        bg.text(0.635, 0.245, f"tr = {np.trace(A):.3g},  det = {np.linalg.det(A):.3g}", fontsize=11.5, color=GREY)
        bg.text(0.635, 0.12, "Drone example:\n" + drone, fontsize=11, color=DARK, style="italic", va="center")
    fig.text(0.5, 0.012, "Arrows: direction of motion of the state.  Dashed lines: eigenvector directions (real eigenvalues only).   " + NOTE,
             ha="center", fontsize=11, color=GREY)
    fig.savefig(OUT / "ill_phase_poster.png", dpi=300, facecolor=fig.get_facecolor()); plt.close(fig); print("wrote ill_phase_poster.png")


if __name__ == "__main__":
    coupled_quad(); motor_cutaway(); phase_poster()
