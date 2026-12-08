"""All data plots of Practical 4 (vector PDF). Run: python3 make_plots.py ../figures"""
import sys
from pathlib import Path
import numpy as np
from style import *
from dampedlib import (exact, rhs, rk4, roots, c_for_zeta, overshoot, settle_exact,
                       settling_time, log_decrement_to_zeta, PITCH, GEAR, GIMBAL)

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "../figures"); OUT.mkdir(exist_ok=True, parents=True)
RC = {0.2: RED, 1.0: GREEN, 2.0: PURPLE}
RN = {0.2: "underdamped $\\zeta=0.2$", 1.0: "critically damped $\\zeta=1$", 2.0: "overdamped $\\zeta=2$"}


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf"); plt.close(fig); print("  ", name)


# --------------------------------------------------------------------------- prerequisites
def exp_decay():
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    t = np.linspace(0, 5, 500)
    for tau, c in [(0.5, RED), (1.0, NAVY), (2.0, TEAL)]:
        ax[0].plot(t, np.exp(-t / tau), color=c, label=f"$\\tau = {tau}$ s")
    ax[0].set_xlabel("$t$ (s)"); ax[0].set_ylabel("$e^{-t/\\tau}$"); ax[0].legend()
    ax[0].set_title("Exponential decay for three time constants")
    tt = np.arange(0, 6)
    ax[1].plot(t, np.exp(-t), color=NAVY)
    ax[1].plot(tt, np.exp(-tt), "o", color=ORANGE)
    for n in range(1, 6):
        ax[1].annotate(f"{np.exp(-n):.3f}", (n, np.exp(-n)), textcoords="offset points", xytext=(4, 8), fontsize=9)
    ax[1].axhline(0.02, color=GREEN, ls="--", lw=1.2); ax[1].text(3.1, 0.06, "2 % band", color=GREEN)
    ax[1].plot([0, 1], [1, 0], color=GREY, ls=":", lw=1.3); ax[1].text(0.55, 0.5, "initial tangent\nhits 0 at $t=\\tau$", fontsize=9)
    ax[1].set_xlabel("$t/\\tau$"); ax[1].set_title("Values after whole time constants")
    save(fig, "plot_exp_decay")


def discriminant():
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    r = np.linspace(-6, 1, 400)
    for b, c, lab in [(2, RED, "$b=2$: $b^2-4ac<0$, no real roots"), (4, GREEN, "$b=4$: $b^2-4ac=0$, double root"),
                      (6, PURPLE, "$b=6$: $b^2-4ac>0$, two real roots")]:
        ax.plot(r, r**2 + b * r + 4, color=c, label=lab)
        rr = np.roots([1, b, 4]); rr = rr[np.isreal(rr)].real
        ax.plot(rr, 0 * rr, "o", color=c, ms=7)
    ax.axhline(0, color=GREY, lw=1); ax.set_ylim(-6, 12); ax.set_xlim(-6, 1)
    ax.set_xlabel("$r$"); ax.set_ylabel("$p(r) = r^2 + b r + 4$"); ax.legend(loc="upper right", fontsize=9)
    ax.set_title("Where the parabola meets the axis decides the type of roots")
    save(fig, "plot_discriminant")


def shm_review():
    fig, ax = plt.subplots(figsize=(8, 3.2))
    t = np.linspace(0, 4 * np.pi, 600)
    ax.plot(t, np.cos(t), color=NAVY, label="$x = A\\cos\\omega_0 t$")
    ax.plot(t, -np.sin(t), color=ORANGE, ls="--", label="$v/\\omega_0 = -A\\sin\\omega_0 t$")
    ax.set_xlabel("$\\omega_0 t$ (rad)"); ax.legend(loc="upper right", ncol=2); ax.set_ylim(-1.3, 1.5)
    ax.set_title("Undamped SHM (Practical 3): the amplitude never decays")
    save(fig, "plot_shm_review")


# --------------------------------------------------------------------------- theory
def three_regimes():
    J, k, th0 = PITCH["J"], PITCH["k"], PITCH["theta0_deg"]; wn = np.sqrt(k / J)
    t = np.linspace(0, 4, 2000)
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for z in PITCH["zetas"]:
        th, _ = exact(t, wn, z, np.radians(th0), 0)
        ax.plot(t, np.degrees(th), color=RC[z], label=RN[z])
    env = th0 / np.sqrt(1 - 0.04) * np.exp(-0.2 * wn * t)
    ax.plot(t, env, "--", color=RED, lw=1.1, alpha=0.7, label="decay envelope $\\pm\\Theta e^{-\\zeta\\omega_n t}$")
    ax.plot(t, -env, "--", color=RED, lw=1.1, alpha=0.7)
    ax.axhspan(-0.3, 0.3, color=GREEN, alpha=0.12, label="$\\pm 2\\%$ band ($\\pm 0.3^\\circ$)")
    ax.axhline(0, color=GREY, lw=0.8)
    ax.set_xlabel("time $t$ (s)"); ax.set_ylabel("pitch angle $\\theta$ (deg)"); ax.set_ylim(-10, 16)
    ax.legend(fontsize=9); ax.set_title("The three damping regimes ($\\omega_n = 6$ rad/s, $\\theta_0 = 15^\\circ$, $\\dot\\theta_0 = 0$)")
    save(fig, "plot_three_regimes")


def underdamped_anatomy():
    wn, z, x0 = 2 * np.pi, 0.08, 1.0
    t = np.linspace(0, 5, 3000); x, _ = exact(t, wn, z, x0, 0)
    wd = wn * np.sqrt(1 - z**2); Td = 2 * np.pi / wd
    A = x0 / np.sqrt(1 - z**2); env = A * np.exp(-z * wn * t)
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    ax.plot(t, x, color=NAVY, label="$x(t)$")
    ax.plot(t, env, "--", color=ORANGE, label="envelope $\\pm A e^{-\\zeta\\omega_n t}$"); ax.plot(t, -env, "--", color=ORANGE)
    # peaks (velocity zero) at t = n Td
    tp = np.arange(0, 5) * Td; xp = exact(tp, wn, z, x0, 0)[0]
    ax.plot(tp, xp, "o", color=RED, ms=6, zorder=5)
    for i in (1, 2):
        ax.annotate(f"$x_{i}$", (tp[i - 1], xp[i - 1]), textcoords="offset points", xytext=(6, 6), color=RED, fontsize=12)
    ax.annotate("", xy=(tp[0], 1.12), xytext=(tp[1], 1.12), arrowprops=dict(arrowstyle="<->", color=GREEN, lw=1.5))
    ax.text((tp[0] + tp[1]) / 2, 1.17, "$T_d = 2\\pi/\\omega_d$", ha="center", color=GREEN)
    ax.text(2.6, -0.95, "$\\delta = \\ln\\dfrac{x_1}{x_2} = \\zeta\\omega_n T_d = \\dfrac{2\\pi\\zeta}{\\sqrt{1-\\zeta^2}}$",
            fontsize=12, bbox=dict(fc="white", ec=RED, boxstyle="round"))
    ax.axhline(0, color=GREY, lw=0.8); ax.set_ylim(-1.15, 1.3)
    ax.set_xlabel("time $t$ (s)"); ax.set_ylabel("$x/x_0$"); ax.legend(loc="upper right", fontsize=9)
    ax.set_title(f"Anatomy of an underdamped response ($\\omega_n = 2\\pi$ rad/s, $\\zeta = {z}$)")
    save(fig, "plot_underdamped_anatomy")


def zeta_family():
    t = np.linspace(0, 14, 2000)
    zs = [0, 0.1, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0]
    cm = plt.get_cmap("viridis")
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for i, z in enumerate(zs):
        x, _ = exact(t, 1, z, 1, 0)
        ax.plot(t, x, color=cm(i / (len(zs) - 1)), lw=2.6 if z == 1 else 1.6, label=f"$\\zeta = {z:g}$")
    ax.axhline(0, color=GREY, lw=0.8)
    ax.set_xlabel("dimensionless time $\\omega_n t$"); ax.set_ylabel("$x/x_0$")
    ax.legend(ncol=3, fontsize=9); ax.set_title("Release from rest: one curve per damping ratio")
    save(fig, "plot_zeta_family")


def phase_portraits():
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 4.3))
    X, V = np.meshgrid(np.linspace(-1.6, 1.6, 24), np.linspace(-2.4, 2.4, 24))
    for ax, z in zip(axs, (0.2, 1.0, 2.0)):
        dX, dV = V, -2 * z * V - X
        ax.streamplot(X, V, dX, dV, color="#c5cfd8", density=1.0, linewidth=0.8, arrowsize=0.8)
        for x0, v0 in [(1.5, 0), (-1.5, 0), (0, 2.2), (0, -2.2), (1.0, 2.0), (-1.0, -2.0)]:
            t = np.linspace(0, 30, 4000); x, v = exact(t, 1, z, x0, v0)
            ax.plot(x, v, color=RC[z], lw=1.6); ax.plot(x0, v0, "o", color=RC[z], ms=4)
        if z > 1:
            r1, r2 = sorted(np.roots([1, 2 * z, 1]).real)[::-1]
            xs = np.linspace(-1.6, 1.6, 10)
            ax.plot(xs, r1 * xs, "--", color=ORANGE, lw=1.3, label=f"slow line $v = {r1:.3f}x$")
            ax.plot(xs, r2 * xs, ":", color=NAVY, lw=1.3, label=f"fast line $v = {r2:.3f}x$")
            ax.legend(fontsize=8, loc="lower left")
        if z == 1:
            xs = np.linspace(-1.6, 1.6, 10); ax.plot(xs, -xs, "--", color=ORANGE, lw=1.3, label="eigen-line $v=-x$")
            ax.legend(fontsize=8, loc="lower left")
        ax.plot(0, 0, "k*", ms=10)
        ax.set_xlim(-1.6, 1.6); ax.set_ylim(-2.4, 2.4)
        ax.set_xlabel("$x$"); ax.set_title({0.2: "stable spiral (focus), $\\zeta=0.2$", 1.0: "degenerate node, $\\zeta=1$",
                                           2.0: "stable node, $\\zeta=2$"}[z], fontsize=11)
    axs[0].set_ylabel("$v = \\dot x$ ($\\omega_n = 1$)")
    save(fig, "plot_phase_portraits")


def energy_decay():
    m, k, z = 1.0, 1.0, 0.1; wn = 1.0; c = 2 * z
    t = np.linspace(0, 30, 3000); x, v = exact(t, wn, z, 1, 0)
    K, U = 0.5 * m * v**2, 0.5 * k * x**2; E = K + U
    fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    ax[0].plot(t, K, color=RED, lw=1.3, label="kinetic $K$"); ax[0].plot(t, U, color=TEAL, lw=1.3, label="potential $U$")
    ax[0].plot(t, E, color=NAVY, lw=2.4, label="total $E = K + U$")
    ax[0].plot(t, 0.5 * np.exp(-2 * z * wn * t) / (1 - z**2), "--", color=ORANGE, lw=1.3,
               label="$\\frac{1}{2}kA^2 e^{-2\\zeta\\omega_n t}$ (average trend)")
    ax[0].set_ylabel("energy (J)"); ax[0].legend(fontsize=9, ncol=2)
    ax[0].set_title("Energy of a damped oscillator ($m = k = 1$, $\\zeta = 0.1$, $x_0 = 1$): a staircase down")
    ax[1].plot(t, c * v**2, color=RED, label="dissipated power $P = c\\dot x^2 = -\\dot E$")
    ax[1].set_ylabel("power (W)"); ax[1].set_xlabel("time $t$ (s)"); ax[1].legend(fontsize=9)
    save(fig, "plot_energy_decay")


def splane():
    fig, ax = plt.subplots(figsize=(7.4, 5.6))
    wn = 1.0
    zs = np.concatenate([np.linspace(0, 0.999, 300), np.linspace(1.0, 3.0, 300)])
    re1, im1, re2, im2 = [], [], [], []
    for z in zs:
        r = np.roots([1, 2 * z * wn, wn**2]); r = sorted(r, key=lambda q: (q.imag, q.real))
        re1.append(r[0].real); im1.append(r[0].imag); re2.append(r[1].real); im2.append(r[1].imag)
    ax.plot(re1, im1, color=NAVY, lw=1.5); ax.plot(re2, im2, color=NAVY, lw=1.5)
    th = np.linspace(np.pi / 2, 3 * np.pi / 2, 200); ax.plot(np.cos(th), np.sin(th), ":", color=GREY)
    for z, c in [(0, RED), (0.2, RED), (0.5, ORANGE), (0.7071, GREEN), (1.0, GREEN), (2.0, PURPLE)]:
        r = np.roots([1, 2 * z, 1]); ax.plot(r.real, r.imag, "x", color=c, ms=10, mew=2.4)
        lab = f"$\\zeta={z:g}$" if z != 0.7071 else "$\\zeta=1/\\sqrt{2}$"
        p = r[np.argmax(r.imag)] if z < 1 else r.min()
        off = {0: (8, -4), 0.2: (8, 4), 0.5: (-38, 6), 0.7071: (-62, 4), 1.0: (-14, -20), 2.0: (-10, -18)}[z]
        ax.annotate(lab, (p.real, p.imag), textcoords="offset points", xytext=off, color=c, fontsize=10)
        if 0 < z < 1:
            ang = np.arccos(z); ax.plot([0, -1.3 * np.cos(ang)], [0, 1.3 * np.sin(ang)], "--", color=c, lw=0.8, alpha=0.6)
    r2 = np.roots([1, 4, 1]); ax.plot(r2.real, r2.imag, "x", color=PURPLE, ms=10, mew=2.4)
    ax.annotate("double pole\n$s=-\\omega_n$", (-1, 0), textcoords="offset points", xytext=(-15, 22), fontsize=9, color=GREEN)
    ax.axhline(0, color="k", lw=0.8); ax.axvline(0, color="k", lw=0.8)
    ax.axvspan(-4, 0, color=GREEN, alpha=0.05); ax.text(-3.85, 1.15, "stable half-plane\n(Re $s<0$)", color=GREEN, fontsize=9)
    ax.axvspan(0, 0.5, color=RED, alpha=0.06); ax.text(0.05, -1.2, "unstable", color=RED, fontsize=9, rotation=90)
    ax.annotate("", xy=(-0.6, 0.85), xytext=(-0.25, 0.98), arrowprops=dict(arrowstyle="->", color=NAVY))
    ax.text(-0.95, -0.55, "$\\cos\\beta = \\zeta$", fontsize=10, color=GREY)
    ax.set_xlim(-4, 0.5); ax.set_ylim(-1.35, 1.35); ax.set_aspect("equal")
    ax.set_xlabel("Re $s$ (units of $\\omega_n$)"); ax.set_ylabel("Im $s$")
    ax.set_title("Pole paths as $\\zeta$ rises from 0 to 3 ($\\omega_n$ fixed)")
    save(fig, "plot_splane")


def settling_vs_zeta():
    zz = np.linspace(0.05, 3, 600)
    ts = np.array([settle_exact(1.0, z, 1.0, 0.0, t_end=120, n=120001) for z in zz])
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4))
    ax[0].plot(zz, ts, color=NAVY, label="exact (from closed form)")
    ax[0].plot(zz[zz < 1], 4 / zz[zz < 1], "--", color=ORANGE, label="envelope estimate $4/\\zeta$")
    ax[0].axvline(0.78, color=GREEN, ls=":"); ax[0].text(0.8, 30, "fastest\n$\\zeta\\approx0.78$", color=GREEN, fontsize=9)
    ax[0].set_ylim(0, 40); ax[0].set_xlabel("damping ratio $\\zeta$"); ax[0].set_ylabel("$\\omega_n t_s$ (2 % settling)")
    ax[0].legend(fontsize=9); ax[0].set_title("Settling time (release from rest)")
    z1 = zz[zz < 1]
    ax[1].plot(z1, 100 * overshoot(z1), color=RED)
    for z in (0.2, 0.5, 0.7071):
        ax[1].plot(z, 100 * overshoot(z), "o", color=RED); ax[1].annotate(f"{100*overshoot(z):.1f} %", (z, 100 * overshoot(z)), xytext=(6, 4), textcoords="offset points")
    ax[1].set_xlabel("damping ratio $\\zeta$"); ax[1].set_ylabel("first overshoot (%)"); ax[1].set_xlim(0, 1.05)
    ax[1].set_title("Overshoot $100\\,e^{-\\pi\\zeta/\\sqrt{1-\\zeta^2}}$")
    save(fig, "plot_settling_vs_zeta")


def ic_effects():
    t = np.linspace(0, 3, 1000)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
    for v0, c in [(0, NAVY), (6, GREEN), (-4, ORANGE), (-10, RED)]:
        ax[0].plot(t, exact(t, 3, 1.0, 2, v0)[0], color=c, label=f"$x_0 = 2$, $v_0 = {v0}$")
    ax[0].axhline(0, color=GREY, lw=0.8); ax[0].legend(fontsize=9)
    ax[0].set_title("Critical damping $\\ddot x + 6\\dot x + 9x = 0$"); ax[0].set_xlabel("$t$ (s)"); ax[0].set_ylabel("$x$")
    for v0, c in [(0, NAVY), (4, GREEN), (-6, RED)]:
        ax[1].plot(t * 2, exact(t * 2, 2, 1.25, 1, v0)[0], color=c, label=f"$x_0 = 1$, $v_0 = {v0}$")
    ax[1].axhline(0, color=GREY, lw=0.8); ax[1].legend(fontsize=9)
    ax[1].set_title("Overdamped $\\ddot x + 5\\dot x + 4x = 0$"); ax[1].set_xlabel("$t$ (s)")
    save(fig, "plot_ic_effects")


# --------------------------------------------------------------------------- applications
def uav_pitch():
    J, k, th0 = PITCH["J"], PITCH["k"], PITCH["theta0_deg"]; wn = np.sqrt(k / J)
    t = np.linspace(0, 4, 4000)
    fig, ax = plt.subplots(2, 1, figsize=(9.5, 6.6), sharex=True)
    for z in PITCH["zetas"]:
        th, q = exact(t, wn, z, np.radians(th0), 0)
        ts = settle_exact(wn, z, np.radians(th0), 0)
        ax[0].plot(t, np.degrees(th), color=RC[z], label=RN[z] + f", $t_s = {ts:.2f}$ s")
        ax[0].axvline(ts, color=RC[z], ls=":", lw=1)
        ax[1].plot(t, np.degrees(q), color=RC[z])
    ax[0].axhspan(-0.3, 0.3, color=GREEN, alpha=0.12); ax[0].axhline(0, color=GREY, lw=0.8)
    ax[0].set_ylabel("pitch $\\theta$ (deg)"); ax[0].legend(fontsize=9)
    ax[0].set_title("UAV pitch recovery after a $15^\\circ$ gust ($J=0.030$ kg m$^2$, $k=1.08$ N m/rad)")
    ax[1].axhline(0, color=GREY, lw=0.8)
    ax[1].set_ylabel("pitch rate $q = \\dot\\theta$ (deg/s)"); ax[1].set_xlabel("time $t$ (s)")
    save(fig, "plot_uav_pitch")


def uav_torques():
    J, k, th0 = PITCH["J"], PITCH["k"], PITCH["theta0_deg"]; wn = np.sqrt(k / J)
    t = np.linspace(0, 1.5, 2000); z = 0.2; c = c_for_zeta(J, k, z)
    th, q = exact(t, wn, z, np.radians(th0), 0)
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(t, -k * th, color=TEAL, label="restoring torque $-k\\theta$")
    ax.plot(t, -c * q, color=ORANGE, label="damping torque $-c\\dot\\theta$")
    ax.plot(t, -k * th - c * q, color=NAVY, lw=2.4, label="net torque $J\\ddot\\theta$")
    ax.axhline(0, color=GREY, lw=0.8); ax.legend(fontsize=9)
    ax.set_xlabel("time $t$ (s)"); ax.set_ylabel("torque (N m)")
    ax.set_title("Torques on the airframe during recovery ($\\zeta = 0.2$)")
    save(fig, "plot_uav_torques")


def uav_phase():
    J, k, th0 = PITCH["J"], PITCH["k"], PITCH["theta0_deg"]; wn = np.sqrt(k / J)
    t = np.linspace(0, 6, 6000)
    fig, ax = plt.subplots(figsize=(7, 5))
    for z in PITCH["zetas"]:
        th, q = exact(t, wn, z, np.radians(th0), 0)
        ax.plot(np.degrees(th), np.degrees(q), color=RC[z], label=RN[z])
    ax.plot(th0, 0, "ko", ms=6); ax.annotate("gust leaves\n$\\theta = 15^\\circ$", (th0, 0), xytext=(-60, 25), textcoords="offset points", fontsize=9)
    ax.plot(0, 0, "k*", ms=12)
    ax.axhline(0, color=GREY, lw=0.8); ax.axvline(0, color=GREY, lw=0.8)
    ax.set_xlabel("pitch $\\theta$ (deg)"); ax.set_ylabel("pitch rate $\\dot\\theta$ (deg/s)"); ax.legend(fontsize=9, loc="lower left")
    ax.set_title("Phase portrait of the pitch recovery")
    save(fig, "plot_uav_phase")


def landing_gear():
    m, k, v0 = GEAR["m"], GEAR["k"], GEAR["v0"]; wn = np.sqrt(k / m)
    t = np.linspace(0, 0.15, 3000)
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4))
    for z, c in [(0.0, GREY), (0.265, TEAL), (1.0, GREEN), (2.0, PURPLE)]:
        x, v = exact(t, wn, z, 0, v0); cc = c_for_zeta(m, k, z)
        ax[0].plot(t * 1000, -1000 * x, color=c, ls="--" if z == 0 else "-", label=f"$\\zeta = {z:g}$")
        ax[1].plot(t * 1000, -(k * x + cc * v), color=c, ls="--" if z == 0 else "-")
    ax[0].set_xlabel("time (ms)"); ax[0].set_ylabel("compression (mm)"); ax[0].legend(fontsize=9); ax[0].set_title("Leg compression")
    ax[1].set_ylim(-110, 380); ax[1].set_xlabel("time (ms)"); ax[1].set_ylabel("force on airframe $k x + c\\dot x$ (N)"); ax[1].set_title("Transmitted force")
    for a in ax[:2]: a.axhline(0, color=GREY, lw=0.8)
    zz = np.linspace(0.02, 2, 400); Fp = []; Xp = []
    tt = np.linspace(0, 0.3, 30001)
    for z in zz:
        x, v = exact(tt, wn, z, 0, v0); cc = c_for_zeta(m, k, z)
        Fp.append((-(k * x + cc * v)).max()); Xp.append(-1000 * x.min())
    ax[2].plot(zz, Fp, color=NAVY, label="peak force (N)")
    a2 = ax[2].twinx(); a2.plot(zz, Xp, color=ORANGE, ls="--", label="peak compression (mm)"); a2.set_ylabel("peak compression (mm)", color=ORANGE)
    a2.grid(False); a2.spines["right"].set_visible(True)
    ax[2].axvline(0.265, color=TEAL, ls=":"); ax[2].text(0.29, 300, "min force\n$\\zeta\\approx0.265$", color=TEAL, fontsize=9)
    ax[2].set_xlabel("damping ratio $\\zeta$"); ax[2].set_ylabel("peak force (N)", color=NAVY); ax[2].set_title("Design trade-off")
    save(fig, "plot_landing_gear")


def gimbal():
    J, Kp = GIMBAL["J"], GIMBAL["Kp"]; wn = np.sqrt(Kp / J)
    t = np.linspace(0, 0.8, 3000)
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4))
    for z, c in [(0.1, RED), (0.4, ORANGE), (1 / np.sqrt(2), GREEN), (1.0, NAVY), (2.0, PURPLE)]:
        Kd = 2 * z * np.sqrt(Kp * J)
        x, _ = exact(t, wn, z, 1.0, 0)
        ax[0].plot(t, x, color=c, label=f"$K_d = {Kd*1000:.1f}$ mN m s/rad ($\\zeta = {z:.3g}$)")
    ax[0].axhspan(-0.02, 0.02, color=GREEN, alpha=0.12); ax[0].axhline(0, color=GREY, lw=0.8)
    ax[0].set_xlabel("time $t$ (s)"); ax[0].set_ylabel("camera tilt error $\\theta/\\theta_0$"); ax[0].legend(fontsize=8)
    ax[0].set_title("Gimbal tilt after a jolt: tuning $K_d$ ($K_p = 0.5$)")
    zz = np.linspace(0.1, 2.5, 500)
    ts = np.array([settle_exact(wn, z, 1, 0, t_end=6, n=60001) for z in zz])
    ax[1].plot(2 * zz * np.sqrt(Kp * J) * 1000, ts * 1000, color=NAVY)
    ax[1].set_xlabel("derivative gain $K_d$ (mN m s/rad)"); ax[1].set_ylabel("2 % settling time (ms)")
    ax[1].set_title("Settling time against $K_d$"); ax[1].set_ylim(0, 1200)
    save(fig, "plot_gimbal")


def logdec_data():
    """SYNTHETIC roll-angle record (generated from the model + noise) used to practise
    the logarithmic-decrement method. Not measured flight data."""
    rng = np.random.default_rng(4)
    wn_true, z_true, A = 2 * np.pi * 1.2, 0.06, 10.0
    t = np.arange(0, 5, 0.005)
    x = exact(t, wn_true, z_true, A, 0)[0] + rng.normal(0, 0.12, t.size)
    # pick positive peaks
    from scipy.signal import find_peaks
    idx, _ = find_peaks(x, distance=int(0.6 / (1.2 * 0.005)), height=0.8)
    tp, xp = t[idx], x[idx]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(t, x, color=NAVY, lw=1, label="synthetic roll record")
    ax[0].plot(tp, xp, "o", color=RED, label="detected peaks")
    ax[0].set_xlabel("time (s)"); ax[0].set_ylabel("roll angle (deg)"); ax[0].legend(fontsize=9)
    ax[0].set_title("SYNTHETIC test data (model + noise, not measured)")
    n = np.arange(len(xp)); p = np.polyfit(n, np.log(xp), 1)
    ax[1].plot(n, np.log(xp), "o", color=RED); ax[1].plot(n, np.polyval(p, n), color=NAVY,
                                                         label=f"fit slope $= -\\delta = {p[0]:.4f}$")
    d = -p[0]; z = log_decrement_to_zeta(d)
    ax[1].set_xlabel("peak number $n$"); ax[1].set_ylabel("$\\ln x_n$"); ax[1].legend(fontsize=9)
    ax[1].set_title(f"Straight-line fit gives $\\zeta = {z:.4f}$ (true value {z_true})")
    save(fig, "plot_logdec_data")
    with open(OUT.parent / "logdec_fit.txt", "w") as f:
        f.write(f"peaks: {np.round(xp,3).tolist()}\npeak times: {np.round(tp,3).tolist()}\n"
                f"delta fit = {d:.6f}, zeta = {z:.6f}, Td = {np.mean(np.diff(tp)):.6f}\n")


def rk4_check():
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4))
    for z in (0.2, 1.0, 2.0):
        t, y = rk4(rhs(6.0, z), [np.radians(15), 0], 0, 3, 0.01)
        xe = exact(t, 6.0, z, np.radians(15), 0)[0]
        ax[0].semilogy(t[1:], np.abs(np.degrees(y[1:, 0] - xe[1:])) + 1e-16, color=RC[z], label=RN[z])
    ax[0].set_xlabel("time (s)"); ax[0].set_ylabel("|RK4 - exact| (deg)"); ax[0].legend(fontsize=9)
    ax[0].set_title("RK4 error, $h = 0.01$ s")
    hs = np.array([0.1, 0.05, 0.02, 0.01, 0.005])
    for z in (0.2, 1.0, 2.0):
        e = []
        for h in hs:
            t, y = rk4(rhs(6.0, z), [1, 0], 0, 3, h); e.append(np.max(np.abs(y[:, 0] - exact(t, 6.0, z, 1, 0)[0])))
        ax[1].loglog(hs, e, "o-", color=RC[z], label=RN[z])
    ax[1].loglog(hs, 0.5 * hs**4 * 1e2, "k--", lw=1, label="slope 4")
    ax[1].set_xlabel("step $h$ (s)"); ax[1].set_ylabel("max error"); ax[1].legend(fontsize=9)
    ax[1].set_title("Fourth-order convergence")
    save(fig, "plot_rk4_check")


if __name__ == "__main__":
    for f in (exp_decay, discriminant, shm_review, three_regimes, underdamped_anatomy, zeta_family,
              phase_portraits, energy_decay, splane, settling_vs_zeta, ic_effects, uav_pitch, uav_torques,
              uav_phase, landing_gear, gimbal, logdec_data, rk4_check):
        f()
