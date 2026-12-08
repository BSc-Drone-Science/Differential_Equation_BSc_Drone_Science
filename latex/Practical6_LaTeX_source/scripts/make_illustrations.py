"""Three explanatory illustrations for Practical 6 (1D heat equation, finite differences).

Drawn programmatically with Matplotlib: no AI image generator was available, so these are
NOT AI-generated images. Every temperature, colour and curve in them is computed from the
same models (p6lib.py, illustrative example parameters) that are used in the manual.
Output: 300 dpi PNG files in the folder given on the command line.
  ill_thermal_arm.png         (a) thermal-camera-style view of a motor arm: heat from motor/ESC to the hub
  ill_node_analogy.png        (b) heat flowing from hot to cool neighbouring nodes on a discrete rod
  ill_boundary_conditions.png (c) Dirichlet (fixed temperature) vs Neumann (insulated, zero flux)
"""
import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
from style import *
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle, Polygon
import matplotlib.colors as mcolors
from p6lib import *

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "../figures"); OUT.mkdir(exist_ok=True, parents=True)
plt.rcParams["axes.grid"] = False
DARK = "#1b2631"; METAL = "#aab7c4"
NOTE = "Drawn programmatically with Python/Matplotlib from the model equations; not AI-generated."
# "iron-bow" style thermal palette (black -> purple -> red -> orange -> yellow -> white)
IRON = mcolors.LinearSegmentedColormap.from_list(
    "iron", ["#000004", "#1d0b44", "#5a167e", "#9c2a6b", "#d2404a", "#f0712a", "#fca636", "#f9e25a", "#fffbe0"])
TMIN, TMAX = 20.0, 90.0


def arrow(ax, p, q, color, lw=3, ms=22, z=20, style="-|>", rad=0.0, alpha=1.0):
    a = FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, lw=lw, color=color, zorder=z,
                        shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}", alpha=alpha)
    ax.add_patch(a); return a


def label(ax, x, y, text, fc="white", ec=NAVY, tc=NAVY, size=12, z=40, ha="center", alpha=0.95, bold=False):
    ax.text(x, y, text, ha=ha, va="center", fontsize=size, color=tc, zorder=z,
            fontweight="bold" if bold else "normal",
            bbox=dict(boxstyle="round,pad=0.35", fc=fc, ec=ec, lw=1.4, alpha=alpha))


# ===================================================================================
# (a) thermal-camera view of a motor arm
# ===================================================================================
def thermal_arm():
    L = ARM["L"]; t_snap = 120.0
    nx, ny = 1500, 640
    X, Y = np.meshgrid(np.linspace(-0.07, 0.33, nx), np.linspace(-0.085, 0.085, ny))
    T = np.full_like(X, 22.0)
    # other two arms leaving the hub at +-60 deg (their motors are out of frame, also warm)
    hub = np.array([0.245, 0.0])
    for ang in (60, -60):
        d = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
        s = (X - hub[0]) * d[0] + (Y - hub[1]) * d[1]
        n = np.abs(-(X - hub[0]) * d[1] + (Y - hub[1]) * d[0])
        m = (s > 0) & (n < 0.008)
        T[m] = 25.0 + 22.0 * np.clip(s[m] / 0.2, 0, 1) ** 1.6
    # main arm (square aluminium tube, 16 mm): temperature from the exact solution at t = 120 s
    arm = (X >= 0) & (X <= L + 0.004) & (np.abs(Y) < 0.008)
    xa = np.clip(X, 0, L)
    T_arm = arm_exact(xa, t_snap, **ARM) + 4.0 * np.exp(-X / 0.01) * (X >= 0)
    T[arm] = T_arm[arm]
    # ESC (MOSFET board) strapped to the arm close to the motor
    esc = (X > 0.030) & (X < 0.075) & (np.abs(Y + 0.0) < 0.013) & (np.abs(Y) > 0.0)
    T[esc] = np.maximum(T[esc], 66.0 + 6 * np.exp(-((X[esc] - 0.05) ** 2 + Y[esc] ** 2) / 2e-4))
    # hub plate (flight controller stack): near ambient, a little warmer at the FC
    hubm = (np.abs(X - hub[0]) < 0.045) & (np.abs(Y - hub[1]) < 0.045)
    T[hubm] = 27.0 + 4.0 * np.exp(-((X[hubm] - hub[0]) ** 2 + Y[hubm] ** 2) / 4e-4)
    # brushless motor bell: hottest, with the stator ring slightly hotter
    R = np.hypot(X, Y)
    mot = R < 0.026
    T[mot] = 83.0 + 5.0 * np.exp(-((R[mot] - 0.017) ** 2) / 2e-5)
    T[R < 0.005] = 79.0
    # propeller blades (cool plastic, warmed slightly by the motor)
    ang = np.arctan2(Y, X)
    blade = (R > 0.026) & (R < 0.068) & (np.abs(np.sin(ang - np.radians(115))) < 0.16 * (1 - R / 0.08) + 0.03)
    T[blade] = 27.0 + 16.0 * np.exp(-(R[blade] - 0.026) / 0.02)
    img = gaussian_filter(T, 2.2) + np.random.default_rng(6).normal(0, 0.25, T.shape)

    fig = plt.figure(figsize=(16, 11))
    ax = fig.add_axes([0.03, 0.40, 0.86, 0.53])
    ax.imshow(img, extent=[-0.07, 0.33, -0.085, 0.085], origin="lower", cmap=IRON, vmin=TMIN, vmax=TMAX,
              aspect="equal", interpolation="bilinear")
    # faint edge overlay (like the visible-light edge blending of real IR cameras)
    for msk in (arm, mot, hubm, esc):
        ax.contour(X, Y, msk.astype(float), levels=[0.5], colors="white", linewidths=0.5, alpha=0.35)
    ax.set_xlim(-0.07, 0.33); ax.set_ylim(-0.085, 0.085); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#111"); s.set_linewidth(3)
    # HUD: corner brackets, crosshair spots, status text
    for (cx, cy, sx, sy) in [(-0.066, 0.081, 1, -1), (0.326, 0.081, -1, -1), (-0.066, -0.081, 1, 1), (0.326, -0.081, -1, 1)]:
        ax.plot([cx, cx + sx * 0.02], [cy, cy], color="white", lw=2.5); ax.plot([cx, cx], [cy, cy + sy * 0.02], color="white", lw=2.5)
    spots = [(0.0, 0.0, "Sp1"), (0.10, 0.0, "Sp2"), (0.19, 0.0, "Sp3")]
    for k, (sx, sy, nm) in enumerate(spots):
        val = 85.0 if sx == 0 else float(arm_exact(sx, t_snap, **ARM))
        ax.plot([sx - 0.008, sx + 0.008], [sy, sy], color="white", lw=1.6)
        ax.plot([sx, sx], [sy - 0.008, sy + 0.008], color="white", lw=1.6)
        ax.add_patch(Circle((sx, sy), 0.004, fc="none", ec="white", lw=1.3))
        ax.text(sx + 0.006, sy - 0.022 - 0.0 * k, f"{nm}  {val:.1f} °C", color="white", fontsize=13, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="black", ec="none", alpha=0.55))
    ax.text(-0.062, 0.072, "IR  ε = 0.95   t = 120 s after take-off", color="white", fontsize=12, family="monospace",
            va="top")
    ax.text(0.322, 0.072, "MAX 88.0 °C\nMIN 22.0 °C", color="white", fontsize=12, family="monospace", va="top", ha="right")
    # annotations
    label(ax, -0.035, -0.07, "hot brushless motor\n(stator copper losses)  ≈ 85 °C", fc="#2b0a3d", ec=ORANGE, tc="white", size=12)
    label(ax, 0.058, 0.052, "ESC (MOSFETs)\nadds heat near the motor", fc="#2b0a3d", ec=ORANGE, tc="white", size=11.5)
    arrow(ax, (0.058, 0.040), (0.052, 0.015), "white", lw=1.5, ms=12)
    label(ax, 0.125, -0.055, "aluminium boom: heat CONDUCTS along x\nq = −k ∂T/∂x  (from hot to cold)",
          fc="#2b0a3d", ec="#fca636", tc="white", size=12)
    label(ax, 0.262, -0.068, "central hub / frame\n≈ ambient (heat sink)", fc="#2b0a3d", ec=SKY, tc="white", size=11.5)
    for x0 in (0.035, 0.085, 0.135):
        arrow(ax, (x0, 0.019), (x0 + 0.035, 0.019), "#fca636", lw=3, ms=20, alpha=0.95)
    ax.text(0.10, 0.03, "heat flow", color="#fca636", fontsize=13, fontweight="bold", ha="center")
    # colour bar
    cax = fig.add_axes([0.905, 0.42, 0.018, 0.49])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=mcolors.Normalize(TMIN, TMAX), cmap=IRON), cax=cax)
    cb.set_label("temperature  [°C]", fontsize=13); cb.ax.tick_params(labelsize=11)
    fig.text(0.47, 0.965, "Thermal view of a drone motor arm: heat conducts from the motor and ESC toward the hub",
             ha="center", fontsize=19, fontweight="bold", color=NAVY)
    # profile panel
    ax2 = fig.add_axes([0.08, 0.075, 0.52, 0.27]); ax2.grid(True, alpha=0.25)
    x = np.linspace(0, L, 300)
    cols = plt.cm.inferno(np.linspace(0.25, 0.85, 5))
    for c, tt in zip(cols, (10, 30, 60, 120, 600)):
        ax2.plot(1000 * x, arm_exact(x, tt, **ARM), color=c, lw=2.4, label=f"t = {tt} s")
    ax2.set_xlabel("distance from motor  x  [mm]", fontsize=12); ax2.set_ylabel("T(x, t)  [°C]", fontsize=12)
    ax2.set_title("Temperature along the boom (exact solution of the 1D heat equation)", fontsize=13, color=NAVY)
    ax2.legend(ncol=2, fontsize=10.5); ax2.set_xlim(0, 200); ax2.set_ylim(20, 90)
    ax2.annotate("motor end fixed\nat 85 °C", xy=(0, 85), xytext=(25, 80), fontsize=10.5, color=RED,
                 arrowprops=dict(arrowstyle="->", color=RED))
    ax2.annotate("hub end ≈ 25 °C", xy=(200, 25), xytext=(120, 21.8), fontsize=10.5, color=SKY,
                 arrowprops=dict(arrowstyle="->", color=SKY))
    ax3 = fig.add_axes([0.66, 0.075, 0.30, 0.27]); ax3.axis("off")
    ax3.add_patch(FancyBboxPatch((0.0, 0.05), 1.0, 0.9, boxstyle="round,pad=0.02,rounding_size=0.05",
                                 fc=LIGHT, ec=NAVY, lw=2, transform=ax3.transAxes))
    ax3.text(0.5, 0.80, "The model behind the picture", ha="center", fontsize=14, fontweight="bold", color=NAVY)
    ax3.text(0.5, 0.60, r"$\dfrac{\partial T}{\partial t}=\alpha\,\dfrac{\partial^2 T}{\partial x^2}$", ha="center",
             fontsize=22, color=NAVY)
    ax3.text(0.5, 0.25, "aluminium: α = k/(ρc) ≈ 6.9×10$^{-5}$ m²/s\nboom length L = 200 mm\n"
             "T(0,t) = 85 °C,  T(L,t) = 25 °C,  T(x,0) = 25 °C", ha="center", fontsize=11.5, color=DARK, linespacing=1.5)
    fig.text(0.5, 0.012, "Schematic thermal rendering, not a photograph and not to scale; temperatures from the illustrative "
             "motor-arm model of this manual.   " + NOTE, ha="center", fontsize=10.5, color=GREY)
    fig.savefig(OUT / "ill_thermal_arm.png", dpi=300); plt.close(fig); print("wrote ill_thermal_arm.png")


# ===================================================================================
# (b) heat flowing between neighbouring nodes
# ===================================================================================
def node_analogy():
    fig = plt.figure(figsize=(16, 11.5))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 20); ax.set_ylim(0, 14.4); ax.axis("off")
    ax.text(10, 13.8, "Discrete rod: every node trades heat with its two neighbours", ha="center",
            fontsize=20, fontweight="bold", color=NAVY)
    vals = np.array([85, 60, 45, 35, 28, 25, 25], float)
    norm = mcolors.Normalize(20, 90); cm = IRON
    xs = np.linspace(2.0, 18.0, len(vals)); yr = 11.0
    # the rod
    ax.add_patch(FancyBboxPatch((1.3, yr - 0.35), 17.4, 0.7, boxstyle="round,pad=0.02,rounding_size=0.3",
                                fc="#d5dbe1", ec=GREY, lw=1.5, zorder=2))
    grad = np.interp(np.linspace(xs[0], xs[-1], 400), xs, vals)
    ax.imshow(grad[None, :], extent=[xs[0], xs[-1], yr - 0.28, yr + 0.28], cmap=cm, norm=norm, aspect="auto", zorder=3, alpha=0.8)
    for i, (x, v) in enumerate(zip(xs, vals)):
        ax.add_patch(Circle((x, yr), 0.62, fc=cm(norm(v)), ec="white", lw=2.5, zorder=6))
        ax.text(x, yr, f"{v:.0f}", ha="center", va="center", fontsize=15, fontweight="bold",
                color="white" if v < 70 else "black", zorder=7)
        ax.text(x, yr - 1.05, f"$u_{{{i}}}$", ha="center", fontsize=15, color=NAVY)
    for i in range(len(vals) - 1):
        d = vals[i] - vals[i + 1]
        if d > 0:
            arrow(ax, (xs[i] + 0.7, yr + 0.95), (xs[i + 1] - 0.7, yr + 0.95), ORANGE, lw=1 + 0.22 * d, ms=14 + 0.4 * d, z=8)
            ax.text((xs[i] + xs[i + 1]) / 2, yr + 1.55, f"Δ={d:.0f}", ha="center", fontsize=12, color=ORANGE)
    ax.text(1.0, yr, "motor\nend", ha="right", va="center", fontsize=12, color=RED, fontweight="bold")
    ax.text(19.0, yr, "hub\nend", ha="left", va="center", fontsize=12, color=SKY, fontweight="bold")
    ax.text(10, 9.0, "Arrow thickness ∝ temperature difference: the heat current between two nodes is "
            "k (u$_i$ − u$_{i+1}$)/Δx (Fourier's law)", ha="center", fontsize=13.5, color=DARK)
    # zoom on one node
    ax.add_patch(FancyBboxPatch((0.8, 0.6), 9.4, 7.6, boxstyle="round,pad=0.02,rounding_size=0.3", fc=LIGHT, ec=NAVY, lw=2))
    ax.text(5.5, 7.65, "One FTCS time step at node i  (r = 0.25)", ha="center", fontsize=15, fontweight="bold", color=NAVY)
    pts = [(2.5, 60, "$u_{i-1}$"), (5.5, 45, "$u_i$"), (8.5, 35, "$u_{i+1}$")]
    for x, v, nm in pts:
        ax.add_patch(Circle((x, 5.6), 0.75, fc=cm(norm(v)), ec="white", lw=2.5, zorder=6))
        ax.text(x, 5.6, f"{v:.0f}", ha="center", va="center", fontsize=16, fontweight="bold", color="white", zorder=7)
        ax.text(x, 4.5, nm, ha="center", fontsize=16, color=NAVY)
    arrow(ax, (3.35, 6.0), (4.65, 6.0), ORANGE, lw=4.5, ms=26)
    arrow(ax, (6.35, 6.0), (7.65, 6.0), ORANGE, lw=3.2, ms=22)
    ax.text(4.0, 6.75, "gain\n0.25×15 = 3.75", ha="center", fontsize=11.5, color=GREEN, fontweight="bold")
    ax.text(7.0, 6.75, "loss\n0.25×10 = 2.50", ha="center", fontsize=11.5, color=RED, fontweight="bold")
    ax.text(5.5, 3.3, r"$u_i^{\,n+1}=u_i^{\,n}+r\,(u_{i-1}^{\,n}-u_i^{\,n})-r\,(u_i^{\,n}-u_{i+1}^{\,n})$",
            ha="center", fontsize=17, color=NAVY)
    ax.text(5.5, 2.2, "= 45 + 3.75 − 2.50 = 46.25", ha="center", fontsize=17, color=DARK, fontweight="bold")
    ax.text(5.5, 1.2, "net gain because 45 is below the average (60+35)/2 = 47.5\n(the profile is curved upward here: ∂²u/∂x² > 0)",
            ha="center", fontsize=11.5, color=GREY)
    # water-tank analogy
    ax.add_patch(FancyBboxPatch((10.8, 0.6), 8.6, 7.6, boxstyle="round,pad=0.02,rounding_size=0.3", fc="#fff8f0", ec=ORANGE, lw=2))
    ax.text(15.1, 7.65, "Analogy: water tanks joined by pipes", ha="center", fontsize=15, fontweight="bold", color=ORANGE)
    tv = [85, 60, 45, 35, 28]; tx = np.linspace(11.9, 18.3, 5); base = 1.6; sc = 0.058
    for i, (x, v) in enumerate(zip(tx, tv)):
        ax.add_patch(Rectangle((x - 0.45, base), 0.9, 5.3, fc="white", ec=GREY, lw=1.5, zorder=3))
        ax.add_patch(Rectangle((x - 0.45, base), 0.9, v * sc, fc=cm(norm(v)), ec="none", alpha=0.9, zorder=4))
        ax.text(x, base - 0.45, f"{v}", ha="center", fontsize=12, color=DARK)
        if i < 4:
            ax.add_patch(Rectangle((x + 0.45, base + 0.15), tx[1] - tx[0] - 0.9, 0.28, fc="#aed6f1", ec=GREY, lw=1, zorder=2))
            arrow(ax, (x + 0.52, base + 0.29), (tx[i + 1] - 0.52, base + 0.29), SKY, lw=1.6, ms=11, z=5)
    ax.text(15.1, 7.05, "level = temperature,  water = heat", ha="center", fontsize=12.5, color=DARK)
    ax.text(15.1, 1.0 - 0.15, "flow through each pipe ∝ level difference;  wider pipes ⇔ larger α;  "
            "levels even out over time", ha="center", fontsize=10.5, color=GREY)
    ax.text(10, 0.15, NOTE, ha="center", fontsize=10.5, color=GREY)
    fig.savefig(OUT / "ill_node_analogy.png", dpi=300); plt.close(fig); print("wrote ill_node_analogy.png")


# ===================================================================================
# (c) Dirichlet vs Neumann boundary conditions
# ===================================================================================
def boundary_conditions():
    L = ARM["L"]; a = ARM["alpha"]
    N = 81; x = np.linspace(0, L, N); dx = x[1] - x[0]; r = 0.4; dt = r * dx ** 2 / a
    u0 = np.full(N, 25.0); u0[0] = 85.0
    snaps = (15, 60, 180, 600)
    store = [int(round(s / dt)) for s in snaps]
    UD = ftcs(u0, r, max(store), left=("D", 85.0), right=("D", 25.0))
    UN = ftcs(u0, r, max(store), left=("D", 85.0), right=("N", 0.0))
    fig = plt.figure(figsize=(16, 11))
    fig.text(0.5, 0.965, "Boundary conditions: what happens at the two ends of the rod", ha="center",
             fontsize=20, fontweight="bold", color=NAVY)
    for col, (kind, U, title, sub) in enumerate([
            ("D", UD, "DIRICHLET  (fixed temperature)", "u(L, t) = 25 °C  — the hub is held at ambient"),
            ("N", UN, "NEUMANN  (insulated, zero flux)", "∂u/∂x (L, t) = 0  — no heat leaves the end")]):
        x0 = 0.04 + 0.49 * col
        ax = fig.add_axes([x0, 0.53, 0.44, 0.38]); ax.set_xlim(0, 10); ax.set_ylim(0, 7); ax.axis("off")
        cframe = NAVY if kind == "D" else PURPLE
        ax.add_patch(FancyBboxPatch((0.05, 0.05), 9.9, 6.9, boxstyle="round,pad=0.02,rounding_size=0.25", fc="white", ec=cframe, lw=2.4))
        ax.text(5, 6.4, title, ha="center", fontsize=16, fontweight="bold", color=cframe)
        ax.text(5, 5.8, sub, ha="center", fontsize=12.5, color=DARK)
        # rod coloured by the late-time profile
        prof = U[store[1]]
        ax.imshow(prof[None, :], extent=[1.6, 8.4, 2.9, 3.6], cmap=IRON, vmin=TMIN, vmax=TMAX, aspect="auto", zorder=3)
        ax.add_patch(Rectangle((1.6, 2.9), 6.8, 0.7, fc="none", ec=DARK, lw=1.5, zorder=4))
        # left end: hot motor block (Dirichlet in both panels)
        ax.add_patch(FancyBboxPatch((0.35, 1.9), 1.25, 2.7, boxstyle="round,pad=0.02,rounding_size=0.15", fc=RED, ec="#7b241c", lw=2, zorder=5))
        ax.text(0.97, 3.25, "motor\n85 °C\n(fixed)", ha="center", va="center", fontsize=11, color="white", fontweight="bold", zorder=6)
        if kind == "D":
            ax.add_patch(FancyBboxPatch((8.4, 1.9), 1.25, 2.7, boxstyle="round,pad=0.02,rounding_size=0.15", fc=SKY, ec=NAVY, lw=2, zorder=5))
            ax.text(9.02, 3.25, "hub\n25 °C\n(fixed)", ha="center", va="center", fontsize=11, color="white", fontweight="bold", zorder=6)
            arrow(ax, (7.0, 4.2), (8.7, 4.2), ORANGE, lw=3.5, ms=22)
            ax.text(7.6, 4.65, "heat exits", fontsize=12, color=ORANGE, ha="center", fontweight="bold")
            ax.text(5, 1.3, "Grid: the end value is simply SET every step,\n$u_N^{\\,n}=25$; it is known, not computed.",
                    ha="center", fontsize=12, color=DARK)
        else:
            ax.add_patch(Rectangle((8.4, 2.2), 1.0, 2.1, fc="#f9e79f", ec="#9a7d0a", lw=2, hatch="xx", zorder=5))
            ax.text(8.9, 4.6, "insulation", ha="center", fontsize=11.5, color="#9a7d0a", fontweight="bold")
            arrow(ax, (6.6, 3.95), (8.25, 3.95), ORANGE, lw=3, ms=20)
            arrow(ax, (8.25, 2.55), (6.6, 2.55), ORANGE, lw=2, ms=16, rad=0.0)
            ax.text(7.3, 2.05, "heat is reflected back", fontsize=11.5, color=ORANGE, ha="center")
            ax.text(5, 1.15, "Grid: ghost node mirrors its neighbour,\n$u_{N+1}=u_{N-1}$  ⇒  zero slope at x = L.",
                    ha="center", fontsize=12, color=DARK)
        # profile plot
        ax2 = fig.add_axes([x0 + 0.04, 0.09, 0.38, 0.36]); ax2.grid(True, alpha=0.25)
        cols = plt.cm.inferno(np.linspace(0.25, 0.8, len(snaps)))
        for c, s, n in zip(cols, snaps, store):
            ax2.plot(1000 * x, U[n], color=c, lw=2.4, label=f"t = {s} s")
        if kind == "D":
            ax2.plot([200], [25], "o", ms=11, color=SKY, zorder=5)
            ax2.annotate("pinned at 25 °C", xy=(200, 25), xytext=(150, 62), fontsize=12, color=NAVY,
                         arrowprops=dict(arrowstyle="->", color=NAVY))
            ax2.text(60, 80, "steady state: straight line", fontsize=11.5, color=GREY)
        else:
            yv = UN[store[-1]][-1]
            yv = UN[store[2]][-1]
            ax2.plot([165, 200], [yv, yv], color=PURPLE, lw=3, ls="--")
            ax2.annotate("flat (zero slope)\nat the insulated end", xy=(198, yv - 1), xytext=(120, 36), fontsize=12, color=PURPLE,
                         arrowprops=dict(arrowstyle="->", color=PURPLE))
            ax2.text(30, 87.3, "steady state: whole rod → 85 °C", fontsize=11.5, color=GREY)
        ax2.set_xlim(0, 205); ax2.set_ylim(20, 90)
        ax2.set_xlabel("x  [mm]", fontsize=12); ax2.set_ylabel("u(x, t)  [°C]", fontsize=12); ax2.legend(fontsize=10.5, loc="upper right" if kind == "D" else "lower left")
    fig.text(0.5, 0.015, "Aluminium boom, L = 200 mm, motor end fixed at 85 °C, start at 25 °C; curves computed with the FTCS solver of "
             "this manual (r = 0.4).   " + NOTE, ha="center", fontsize=10.5, color=GREY)
    fig.savefig(OUT / "ill_boundary_conditions.png", dpi=300); plt.close(fig); print("wrote ill_boundary_conditions.png")


if __name__ == "__main__":
    thermal_arm(); node_analogy(); boundary_conditions()
