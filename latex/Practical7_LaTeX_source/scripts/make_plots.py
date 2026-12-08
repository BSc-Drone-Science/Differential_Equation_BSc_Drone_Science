"""All data plots of Practical 7 (vector PDF).  Usage: python3 make_plots.py ../figures"""
import sys
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from style import *
from p7lib import *

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "../figures"); OUT.mkdir(exist_ok=True, parents=True)
W = DRONE["W"]; m = DRONE["m"]; k = DRONE["k"]; c = DRONE["c"]


def save(fig, name):
    fig.savefig(OUT / name); plt.close(fig); print("  ", name)


def shade_phases(ax, mission=MISSION, t_end=None, labels=False, ytext=None):
    for i, (name, t0, t1, _, _) in enumerate(mission):
        if t_end is not None:
            t1 = min(t1, t_end)
        if t1 <= t0: continue
        ax.axvspan(t0, t1, color=PHASE_COLORS[i], alpha=0.10, lw=0)
        if labels:
            ax.text((t0 + t1) / 2, ytext, str(i + 1), ha="center", va="center", fontsize=8.5,
                    color=PHASE_COLORS[i], fontweight="bold")


T_MISSION, Y_MISSION = run_mission(h=0.01)
T_LAND = T_MISSION[-1]


# ----------------------------------------------------------------- prerequisites
def trig_components():
    th = np.linspace(0, 60, 301); r = np.radians(th)
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9))
    T = 20.0
    ax[0].plot(th, T * np.cos(r), color=GREEN, label=r"vertical  $T\cos\theta$")
    ax[0].plot(th, T * np.sin(r), color=ORANGE, label=r"horizontal  $T\sin\theta$")
    ax[0].axhline(W, color=NAVY, ls="--", lw=1.3); ax[0].text(1, W + 0.5, f"weight $mg$ = {W:.2f} N", color=NAVY, fontsize=9)
    ax[0].set_xlabel(r"pitch angle $\theta$ [deg]"); ax[0].set_ylabel("force [N]")
    ax[0].set_title(r"Fixed thrust $T = 20$ N tilted by $\theta$"); ax[0].legend(loc="center left")
    ax[1].plot(th, W / np.cos(r), color=RED, label=r"thrust needed $T = mg/\cos\theta$")
    ax[1].plot(th, W * np.tan(r), color=ORANGE, label=r"propulsion $T\sin\theta = mg\tan\theta$")
    ax[1].axhline(DRONE["Tmax"], color=GREY, ls=":", lw=1.3)
    ax[1].text(25, DRONE["Tmax"] + 0.6, r"$T_{\max}$ (TWR = 2)", color=GREY, fontsize=9)
    ax[1].axvline(60, color=GREY, ls=":", lw=1.3)
    ax[1].set_xlabel(r"pitch angle $\theta$ [deg]"); ax[1].set_ylabel("force [N]")
    ax[1].set_title(r"Altitude hold: $T\cos\theta = mg$  ($m = 1.5$ kg)"); ax[1].legend(loc="upper left")
    save(fig, "plot_trig_components.pdf")


def vertical_vacuum():
    t = np.linspace(0, 4, 200); a = 0.3 * G
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    ax[0].plot(t, np.full_like(t, a), color=RED); ax[0].set_ylim(0, 4); ax[0].set_title(r"acceleration $a = T/m - g$")
    ax[1].plot(t, a * t, color=TEAL); ax[1].set_title(r"velocity $v = at$")
    ax[2].plot(t, 0.5 * a * t**2, color=NAVY); ax[2].set_title(r"altitude $z = \frac{1}{2}at^2$")
    for A, lab in zip(ax, ["[m/s$^2$]", "[m/s]", "[m]"]):
        A.set_xlabel("$t$ [s]"); A.set_ylabel(lab)
    ax[1].plot(3.9, a * 3.9, "o", color=RED); ax[1].annotate(f"{a*3.9:.2f} m/s", (3.9, a * 3.9), (2.0, 10), fontsize=9,
                                                            arrowprops=dict(arrowstyle="->", color=GREY))
    ax[2].plot(3.9, 0.5 * a * 3.9**2, "o", color=RED); ax[2].annotate(f"{0.5*a*3.9**2:.2f} m", (3.9, 0.5 * a * 3.9**2), (1.6, 18),
                                                                      fontsize=9, arrowprops=dict(arrowstyle="->", color=GREY))
    fig.suptitle(r"Vertical takeoff in a vacuum with constant thrust $T = 1.3\,mg$", y=1.03, color=NAVY)
    save(fig, "plot_vertical_vacuum.pdf")


def euler_rk4():
    T = 1.3 * W
    f = lambda t, y: np.array([y[1], (T - m * G - k * abs(y[1]) * y[1]) / m])
    ex = lambda t: vert_quad_climb(t, T)
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9))
    tt = np.linspace(0, 8, 400); ax[0].plot(tt, ex(tt)[1], color="k", lw=2.4, label="exact $v_t\\tanh(at/v_t)$")
    h = 1.0
    for name, col, mk in [("Euler", RED, "s"), ("RK4", TEAL, "o")]:
        y = np.zeros(2); ts = [0]; vs = [0]
        for n in range(8):
            t0 = n * h
            if name == "Euler":
                y = y + h * f(t0, y)
            else:
                k1 = f(t0, y); k2 = f(t0 + h/2, y + h/2*k1); k3 = f(t0 + h/2, y + h/2*k2); k4 = f(t0 + h, y + h*k3)
                y = y + h/6*(k1 + 2*k2 + 2*k3 + k4)
            ts.append(t0 + h); vs.append(y[1])
        ax[0].plot(ts, vs, mk + "--", color=col, ms=6, lw=1.3, label=f"{name}, $h$ = 1 s")
    ax[0].set_xlabel("$t$ [s]"); ax[0].set_ylabel("$v_z$ [m/s]"); ax[0].legend()
    ax[0].set_title(r"Climb at $T = 1.3\,mg$ with quadratic drag")
    hs = np.array([1, 0.5, 0.25, 0.125, 0.0625, 0.03125])
    for name, col, mk in [("Euler", RED, "s"), ("RK2 (midpoint)", ORANGE, "^"), ("RK4", TEAL, "o")]:
        errs = []
        for h in hs:
            y = np.zeros(2); n = int(round(4 / h))
            for i in range(n):
                t0 = i * h
                if name == "Euler":
                    y = y + h * f(t0, y)
                elif name.startswith("RK2"):
                    y = y + h * f(t0 + h/2, y + h/2 * f(t0, y))
                else:
                    k1 = f(t0, y); k2 = f(t0 + h/2, y + h/2*k1); k3 = f(t0 + h/2, y + h/2*k2); k4 = f(t0 + h, y + h*k3)
                    y = y + h/6*(k1 + 2*k2 + 2*k3 + k4)
            errs.append(abs(y[0] - ex(4.0)[0]))
        ax[1].loglog(hs, errs, mk + "-", color=col, label=name)
    ax[1].loglog(hs, 0.3 * hs, ":", color=GREY); ax[1].text(0.06, 0.3 * 0.06 * 1.6, "slope 1", color=GREY, fontsize=9)
    ax[1].loglog(hs, 2e-3 * hs**4, ":", color=GREY); ax[1].text(0.08, 2e-3 * 0.08**4 * 0.25, "slope 4", color=GREY, fontsize=9)
    ax[1].set_xlabel("step size $h$ [s]"); ax[1].set_ylabel(r"error in $z(4\,\mathrm{s})$ [m]")
    ax[1].set_title("Global error vs step size"); ax[1].legend(loc="lower right")
    save(fig, "plot_euler_rk4.pdf")


# ----------------------------------------------------------------- 1D vertical flight
def vertical_phases():
    """The mission thrust schedule with zero pitch: a purely vertical flight."""
    vm = [(n, t0, t1, tw, 0.0) for (n, t0, t1, tw, th) in MISSION]
    vm = [(n, t0, t1, (1.0 if tw is None else tw), 0.0) for (n, t0, t1, tw, th) in vm]
    t, Y = run_mission(mission=vm, h=0.01)
    fig, ax = plt.subplots(3, 1, figsize=(10, 7.4), sharex=True)
    Tc = np.array([schedule(tt + 1e-9, vm)[0] for tt in t]) / W
    for A in ax: shade_phases(A, vm, t_end=t[-1] + 2)
    ax[0].plot(t, Tc, color=RED, drawstyle="steps-post"); ax[0].axhline(1, color=GREY, ls="--", lw=1)
    ax[0].set_ylabel("$T/(mg)$"); ax[0].set_ylim(0.6, 1.4)
    ax[0].set_title("Purely vertical flight: takeoff, climb brake, hover, descent, flare, touchdown")
    ax[1].plot(t, Y[:, 1], color=NAVY); ax[1].set_ylabel("altitude $z$ [m]")
    ax[2].plot(t, Y[:, 3], color=TEAL); ax[2].axhline(0, color=GREY, lw=1)
    ax[2].set_ylabel("$v_z$ [m/s]"); ax[2].set_xlabel("time $t$ [s]")
    names = ["takeoff\nclimb", "climb\nbrake", "", "", "", "", "descent", "flare", "touch-\ndown"]
    ylim = ax[2].get_ylim()
    for i, (n, t0, t1, _, _) in enumerate(vm):
        if names[i]:
            ax[0].text((t0 + min(t1, t[-1])) / 2, 1.30, names[i], ha="center", fontsize=8, color=PHASE_COLORS[i])
    ax[0].text((6.5 + 33.5) / 2, 1.30, "hover (phases 3--6 all at $T = mg$)", ha="center", fontsize=8, color=PURPLE)
    ax[2].set_xlim(0, t[-1] + 2)
    save(fig, "plot_vertical_phases.pdf")


def vertical_drag():
    T = 1.3 * W; t = np.linspace(0, 12, 600)
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9))
    for (z, v), lab, col, ls in [(vert_vacuum(t, T), "vacuum", NAVY, "--"),
                                 (vert_linear(t, T), r"linear drag $c\,v$", ORANGE, "-"),
                                 (vert_quad_climb(t, T), r"quadratic drag $k|v|v$", RED, "-")]:
        ax[0].plot(t, v, color=col, ls=ls, label=lab); ax[1].plot(t, z, color=col, ls=ls, label=lab)
    # RK4 dots on the quadratic case
    ctrl = lambda tt: (T, 0.0)
    tq, Yq = simulate(make_rhs(ctrl, model="quad"), np.zeros(4), 12, 0.5, stop_on_landing=False)
    ax[0].plot(tq, Yq[:, 3], "o", color=RED, ms=4.5, mfc="white", label="RK4, $h = 0.5$ s")
    ax[1].plot(tq, Yq[:, 1], "o", color=RED, ms=4.5, mfc="white")
    ax[0].axhline((T - W) / c, color=ORANGE, ls=":", lw=1.2); ax[0].axhline(np.sqrt((T - W) / k), color=RED, ls=":", lw=1.2)
    ax[0].text(0.2, (T - W) / c + 0.5, f"$v_\\infty = (T-mg)/c$ = {(T-W)/c:.1f} m/s", fontsize=8.5, color=ORANGE)
    ax[0].text(5.2, np.sqrt((T - W) / k) + 0.7, f"$v_t = \\sqrt{{(T-mg)/k}}$ = {np.sqrt((T-W)/k):.1f} m/s", fontsize=8.5, color=RED)
    ax[0].set_ylim(0, 30); ax[0].set_xlabel("$t$ [s]"); ax[0].set_ylabel("climb rate $v_z$ [m/s]"); ax[0].legend(loc="lower right")
    ax[1].set_ylim(0, 160); ax[1].set_xlabel("$t$ [s]"); ax[1].set_ylabel("altitude $z$ [m]"); ax[1].legend(loc="upper left")
    fig.suptitle(r"Vertical climb at $T = 1.3\,mg$: vacuum vs linear vs quadratic drag (lines exact, dots RK4)",
                 y=1.02, color=NAVY)
    save(fig, "plot_vertical_drag.pdf")


def terminal_speeds():
    r = np.linspace(0.5, 2.0, 400)
    vq = np.sign(r - 1) * np.sqrt(np.abs(r - 1) * W / k)
    vl = (r - 1) * W / c
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    ax.plot(r, vq, color=RED, label=r"quadratic drag: $v_t = \pm\sqrt{|T-mg|/k}$")
    ax.plot(r, vl, color=ORANGE, ls="--", label=r"linear drag: $v_\infty = (T-mg)/c$")
    ax.axhline(0, color=GREY, lw=1); ax.axvline(1, color=GREY, lw=1)
    for rr, pos in ((0.9, (0.52, -20)), (0.98, (0.52, 8)), (1.3, (1.42, 4))):
        v = np.sign(rr - 1) * np.sqrt(abs(rr - 1) * W / k); ax.plot(rr, v, "o", color=RED)
        ax.annotate(f"$T/mg$ = {rr}: {v:+.2f} m/s", (rr, v), pos, fontsize=8.5,
                    arrowprops=dict(arrowstyle="->", color=GREY))
    ax.text(1.02, -27, "hover\n$T = mg$", fontsize=9, color=GREY)
    ax.set_ylim(-30, 40); ax.set_xlabel("thrust ratio $T/(mg)$"); ax.set_ylabel("terminal vertical speed [m/s]")
    ax.set_title("Steady climb (+) or descent (-) rate for a fixed thrust"); ax.legend(loc="upper left")
    save(fig, "plot_terminal_speeds.pdf")


# ----------------------------------------------------------------- 2D theory
def trim_plot():
    th = np.linspace(0, 60, 400)
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9))
    ax[0].plot(th, trim_speed(th), color=TEAL)
    for d in (12, 25):
        ax[0].plot(d, trim_speed(d), "o", color=RED)
        ax[0].annotate(f"{d}$^\\circ$: {trim_speed(d):.1f} m/s", (d, trim_speed(d)), (d + 4, trim_speed(d) - 4), fontsize=9,
                       arrowprops=dict(arrowstyle="->", color=GREY))
    ax[0].plot(60, trim_speed(60), "s", color=NAVY)
    ax[0].annotate(f"$\\theta_{{\\max}} = 60^\\circ$ (TWR 2): {trim_speed(60):.1f} m/s", (60, trim_speed(60)), (24, 27), fontsize=9,
                   arrowprops=dict(arrowstyle="->", color=GREY))
    ax[0].set_xlabel(r"pitch $\theta$ [deg]"); ax[0].set_ylabel("level-flight speed [m/s]")
    ax[0].set_title(r"Trim speed $v^* = \sqrt{mg\tan\theta/k}$")
    twr = np.linspace(1.01, 3.5, 300)
    ax[1].plot(twr, max_level_speed(twr), color=RED, label="max level speed")
    ax2 = ax[1].twinx(); ax2.plot(twr, np.degrees(np.arccos(1 / twr)), color=NAVY, ls="--", label=r"max pitch $\arccos(1/\mathrm{TWR})$")
    ax2.set_ylabel("max pitch [deg]", color=NAVY); ax2.spines["right"].set_visible(True); ax2.grid(False)
    ax[1].set_xlabel("thrust-to-weight ratio TWR"); ax[1].set_ylabel("max level speed [m/s]", color=RED)
    ax[1].set_title("What a higher TWR buys")
    h1, l1 = ax[1].get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax[1].legend(h1 + h2, l1 + l2, loc="lower right")
    save(fig, "plot_trim.pdf")


def const_pitch():
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9))
    cols = [GREEN, TEAL, ORANGE, RED, PURPLE]
    for d, col in zip((5, 10, 15, 20, 30), cols):
        th = np.radians(d); T = W / np.cos(th); ctrl = lambda t, T=T, th=th: (T, th)
        t, Y = simulate(make_rhs(ctrl), np.array([0, 30, 0, 0.0]), 15, 0.01, stop_on_landing=False)
        ax[0].plot(t, Y[:, 2], color=col, label=f"$\\theta = {d}^\\circ$")
        ax[0].axhline(trim_speed(d), color=col, ls=":", lw=1)
    ax[0].set_xlabel("$t$ [s]"); ax[0].set_ylabel("$v_x$ [m/s]"); ax[0].legend(ncol=2, loc="lower right")
    ax[0].set_title(r"From hover, $T = mg/\cos\theta$ (altitude hold)")
    for d, col in zip((5, 10, 15, 20, 30), cols):
        th = np.radians(d); ctrl = lambda t, th=th: (W, th)
        t, Y = simulate(make_rhs(ctrl), np.array([0, 30, 0, 0.0]), 15, 0.01)
        ax[1].plot(Y[:, 0], Y[:, 1], color=col, label=f"$\\theta = {d}^\\circ$")
    ax[1].set_xlabel("$x$ [m]"); ax[1].set_ylabel("$z$ [m]"); ax[1].set_ylim(0, 32)
    ax[1].set_title(r"Same tilt but $T = mg$ kept: the drone sinks"); ax[1].legend(loc="lower left", ncol=2)
    save(fig, "plot_const_pitch.pdf")


# ----------------------------------------------------------------- mission
def mission_path():
    t, Y = T_MISSION, Y_MISSION
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    for i, (name, t0, t1, _, _) in enumerate(MISSION):
        msk = (t >= t0 - 1e-9) & (t <= t1 + 1e-9)
        if msk.sum() > 1:
            ax.plot(Y[msk, 0], Y[msk, 1], color=PHASE_COLORS[i], lw=3, label=f"{i+1}. {name}")
    for ts in np.arange(0, t[-1], 2.0):
        j = np.searchsorted(t, ts); ax.plot(Y[j, 0], Y[j, 1], "o", color="k", ms=3)
    ax.plot(0, 0, "^", color=NAVY, ms=10); ax.plot(200, 0, "v", color=ORANGE, ms=10)
    ax.annotate(f"touchdown at $x$ = {Y[-1,0]:.1f} m,\n$t$ = {t[-1]:.2f} s", (Y[-1, 0], 0), (140, 8), fontsize=9,
                arrowprops=dict(arrowstyle="->", color=GREY))
    ax.text(100, 32.3, "black dots every 2 s: wide spacing = fast", ha="center", fontsize=9, color=GREY)
    ax.set_xlabel("horizontal distance $x$ [m]"); ax.set_ylabel("altitude $z$ [m]"); ax.set_ylim(-2, 36); ax.set_xlim(-8, 215)
    ax.set_title("2D flight path of the delivery mission (RK4, $h$ = 0.01 s, quadratic drag)")
    ax.legend(ncol=3, loc="lower center", fontsize=8.5, bbox_to_anchor=(0.5, 0.08))
    ins = ax.inset_axes([0.60, 0.40, 0.15, 0.40])
    for i, (name, t0, t1, _, _) in enumerate(MISSION):
        msk = (t >= t0 - 1e-9) & (t <= t1 + 1e-9)
        if msk.sum() > 1: ins.plot(Y[msk, 0], Y[msk, 1], color=PHASE_COLORS[i], lw=2)
    ins.set_xlim(199.5, 203.5); ins.set_ylim(-1, 32); ins.set_title("zoom: drift", fontsize=8)
    ins.tick_params(labelsize=7)
    save(fig, "plot_mission_path.pdf")


def mission_altitude():
    t, Y = T_MISSION, Y_MISSION
    fig, ax = plt.subplots(2, 1, figsize=(10.5, 5.6), sharex=True)
    for A in ax: shade_phases(A, t_end=t[-1] + 1)
    ax[0].plot(t, Y[:, 1], color=NAVY); ax[0].set_ylabel("altitude $z$ [m]")
    ax[0].set_title("Altitude and horizontal position vs time (shaded bands = flight phases 1-9)")
    for i, (n, t0, t1, _, _) in enumerate(MISSION):
        ax[0].text((t0 + min(t1, t[-1])) / 2, 33.5, str(i + 1), ha="center", fontsize=9, color=PHASE_COLORS[i], fontweight="bold")
    ax[0].set_ylim(-1, 36)
    ax[1].plot(t, Y[:, 0], color=TEAL); ax[1].set_ylabel("distance $x$ [m]"); ax[1].set_xlabel("time $t$ [s]")
    ax[1].set_xlim(0, t[-1] + 1)
    save(fig, "plot_mission_altitude.pdf")


def mission_velocity():
    t, Y = T_MISSION, Y_MISSION
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    shade_phases(ax, t_end=t[-1] + 1, labels=True, ytext=12.2)
    ax.plot(t, Y[:, 2], color=ORANGE, label="horizontal $v_x$")
    ax.plot(t, Y[:, 3], color=TEAL, label="vertical $v_z$")
    ax.plot(t, np.hypot(Y[:, 2], Y[:, 3]), color="k", lw=1.4, ls="--", label=r"speed $|\mathbf{v}| = \sqrt{v_x^2 + v_z^2}$")
    ax.axhline(trim_speed(12), color=ORANGE, ls=":", lw=1)
    ax.text(14, trim_speed(12) - 1.0, f"cruise trim speed {trim_speed(12):.2f} m/s", fontsize=8.5, color=ORANGE)
    ax.axhline(0, color=GREY, lw=0.8)
    ax.set_xlabel("time $t$ [s]"); ax.set_ylabel("velocity [m/s]"); ax.set_xlim(0, t[-1] + 1); ax.set_ylim(-7, 13)
    ax.set_title("Velocity profiles of the delivery mission"); ax.legend(loc="lower left", ncol=3)
    save(fig, "plot_mission_velocity.pdf")


def mission_schedule():
    t = np.arange(0, T_LAND + 1, 0.005)
    TT = np.array([schedule(tt)[0] for tt in t]); TH = np.array([np.degrees(schedule(tt)[1]) for tt in t])
    fig, ax = plt.subplots(2, 1, figsize=(10.5, 5.2), sharex=True)
    for A in ax: shade_phases(A, t_end=T_LAND + 1)
    ax[0].plot(t, TT, color=RED); ax[0].axhline(W, color=GREY, ls="--", lw=1)
    ax[0].text(T_LAND - 6, W + 0.4, "$mg$ = 14.72 N", color=GREY, fontsize=9)
    ax[0].set_ylabel("thrust $T$ [N]"); ax2 = ax[0].secondary_yaxis("right", functions=(lambda x: x / W, lambda x: x * W))
    ax2.set_ylabel("$T/(mg)$")
    ax[0].set_title("Commanded flight schedule: thrust and pitch (piecewise constant)")
    for i, (n, t0, t1, _, _) in enumerate(MISSION):
        ax[0].text((t0 + min(t1, T_LAND)) / 2, 19.8, str(i + 1), ha="center", fontsize=9, color=PHASE_COLORS[i], fontweight="bold")
    ax[0].set_ylim(9.5, 21)
    ax[1].plot(t, TH, color=NAVY); ax[1].axhline(0, color=GREY, lw=0.8)
    ax[1].set_ylabel(r"pitch $\theta$ [deg]"); ax[1].set_xlabel("time $t$ [s]"); ax[1].set_ylim(-30, 30)
    ax[1].set_xlim(0, T_LAND + 1)
    save(fig, "plot_mission_schedule.pdf")


def mission_forces():
    keep = T_MISSION < T_LAND - 0.05
    t, Y = T_MISSION[keep], Y_MISSION[keep]
    TT = np.array([schedule(tt)[0] for tt in t]); TH = np.array([schedule(tt)[1] for tt in t])
    Dx, Dz = drag(Y[:, 2], Y[:, 3])
    fig, ax = plt.subplots(1, 2, figsize=(10.8, 3.9), sharex=True)
    for A in ax: shade_phases(A, t_end=t[-1] + 1)
    ax[0].plot(t, TT * np.sin(TH), color=ORANGE, label=r"$T\sin\theta$")
    ax[0].plot(t, -Dx, color=PURPLE, label=r"$-D_x$")
    ax[0].plot(t, m * np.gradient(Y[:, 2], t), color="k", lw=1, ls="--", label=r"$m\,\dot v_x$ (net)")
    ax[0].set_title("Horizontal forces [N]"); ax[0].legend(fontsize=8.5); ax[0].set_xlabel("$t$ [s]")
    ax[1].plot(t, TT * np.cos(TH) - W, color=GREEN, label=r"$T\cos\theta - mg$")
    ax[1].plot(t, -Dz, color=PURPLE, label=r"$-D_z$")
    ax[1].plot(t, m * np.gradient(Y[:, 3], t), color="k", lw=1, ls="--", label=r"$m\,\dot v_z$ (net)")
    ax[1].set_title("Vertical forces [N]"); ax[1].legend(fontsize=8.5); ax[1].set_xlabel("$t$ [s]")
    ax[1].set_xlim(0, t[-1] + 1)
    save(fig, "plot_mission_forces.pdf")


# ----------------------------------------------------------------- comparisons
def vacuum_vs_drag_mission():
    tq, Yq = T_MISSION, Y_MISSION
    tv, Yv = run_mission(model="none")
    tl, Yl = run_mission(model="linear")
    fig, ax = plt.subplots(1, 2, figsize=(10.8, 4.0))
    cut = 28.5
    for (t, Y), lab, col, ls in [((tv, Yv), "vacuum (no drag)", NAVY, "--"), ((tl, Yl), "linear drag", ORANGE, "-."),
                                 ((tq, Yq), "quadratic drag", RED, "-")]:
        msk = t <= cut
        ax[0].plot(Y[msk, 0], Y[msk, 1], color=col, ls=ls, label=lab)
        ax[1].plot(t[msk], np.hypot(Y[msk, 2], Y[msk, 3]), color=col, ls=ls, label=lab)
    ax[0].set_xlabel("$x$ [m]"); ax[0].set_ylabel("$z$ [m]"); ax[0].set_title(f"Same schedule, first {cut} s: flight path")
    ax[0].legend(loc="upper left")
    ax[1].set_xlabel("$t$ [s]"); ax[1].set_ylabel("speed [m/s]"); ax[1].set_title("Speed")
    ax[1].legend(loc="upper left")
    save(fig, "plot_vacuum_vs_drag_mission.pdf")


def twr_plot():
    fig, ax = plt.subplots(1, 2, figsize=(10.8, 3.9))
    cols = [RED, ORANGE, GREEN, TEAL, NAVY]
    t = np.linspace(0, 8, 800)
    for twr, col in zip((1.2, 1.5, 2.0, 2.5, 3.0), cols):
        z, v = vert_quad_climb(t, twr * W)
        ax[0].plot(t, z, color=col, label=f"TWR = {twr}")
        j = np.searchsorted(z, 30); ax[0].plot(t[j], 30, "o", color=col, ms=5)
    ax[0].axhline(30, color=GREY, ls="--", lw=1); ax[0].set_ylim(0, 60); ax[0].set_xlim(0, 8)
    ax[0].set_xlabel("$t$ [s]"); ax[0].set_ylabel("$z$ [m]"); ax[0].set_title("Full-throttle vertical climb (quadratic drag)")
    ax[0].legend(loc="upper left", fontsize=8.5)
    twrs = np.array([1.2, 1.5, 2.0, 2.5, 3.0])
    tq = []; tv = []
    tt = np.linspace(0, 20, 200001)
    for twr in twrs:
        z, _ = vert_quad_climb(tt, twr * W); tq.append(tt[np.searchsorted(z, 30)])
        tv.append(np.sqrt(60 / ((twr - 1) * G)))
    xx = np.arange(len(twrs))
    ax[1].bar(xx - 0.18, tv, 0.36, color=NAVY, alpha=0.8, label="vacuum")
    ax[1].bar(xx + 0.18, tq, 0.36, color=RED, alpha=0.85, label="with drag")
    for i in range(len(twrs)):
        ax[1].text(xx[i] + 0.18, tq[i] + 0.1, f"{tq[i]:.2f}", ha="center", fontsize=8)
    ax[1].set_xticks(xx, [str(v) for v in twrs]); ax[1].set_xlabel("TWR"); ax[1].set_ylabel("time to reach 30 m [s]")
    ax[1].set_title("Time to cruise altitude"); ax[1].legend()
    save(fig, "plot_twr.pdf")


def wind_plot():
    fig, ax = plt.subplots(1, 2, figsize=(10.8, 4.0))
    for wx, col, lab in [(0.0, "k", "no wind"), (-5.0, RED, "5 m/s headwind"), (5.0, TEAL, "5 m/s tailwind")]:
        t, Y = run_mission(wind=lambda tt, wx=wx: (wx, 0.0))
        ax[0].plot(Y[:, 0], Y[:, 1], color=col, label=f"{lab}: lands at {Y[-1,0]:.0f} m")
    ax[0].axvline(200, color=ORANGE, ls=":", lw=1.2); ax[0].text(203, 2, "target", color=ORANGE, fontsize=9)
    ax[0].set_xlabel("$x$ [m]"); ax[0].set_ylabel("$z$ [m]"); ax[0].set_ylim(0, 37)
    ax[0].set_title("Constant wind, same open-loop schedule"); ax[0].legend(loc="upper center", fontsize=8.5)
    t0, Y0 = T_MISSION, Y_MISSION
    t, Y = run_mission(wind=lambda tt: (0.0, 3.0 if 15 <= tt < 18 else 0.0))
    ax[1].axvspan(15, 18, color=SKY, alpha=0.2); ax[1].text(16.5, 41, "updraft\n3 m/s", ha="center", fontsize=8.5, color=SKY)
    ax[1].plot(t0, Y0[:, 1], color="k", label="calm air")
    ax[1].plot(t, Y[:, 1], color=SKY, label="3 m/s updraft for 3 s")
    ax[1].set_xlabel("$t$ [s]"); ax[1].set_ylabel("$z$ [m]"); ax[1].set_ylim(0, 45)
    ax[1].set_title("Vertical gust during cruise"); ax[1].legend(loc="lower center", fontsize=8.5)
    save(fig, "plot_wind.pdf")


def powerloss():
    hs = np.linspace(5, 120, 24)
    fig, ax = plt.subplots(1, 2, figsize=(10.8, 3.9))
    off = lambda t: (0.0, 0.0)
    for v0, col in [(5, GREEN), (10, TEAL), (15, RED)]:
        rq = []
        for h0 in hs:
            t, Y = simulate(make_rhs(off), np.array([0, h0, v0, 0.0]), 40, 0.005); rq.append(Y[-1, 0])
        ax[0].plot(hs, v0 * np.sqrt(2 * hs / G), color=col, ls="--")
        ax[0].plot(hs, rq, color=col, label=f"$v_0$ = {v0} m/s")
    ax[0].plot([], [], "k--", label="vacuum"); ax[0].plot([], [], "k-", label="with drag")
    ax[0].set_xlabel("altitude at power loss [m]"); ax[0].set_ylabel("horizontal fall distance [m]")
    ax[0].set_title("Ballistic fall zone after motor failure"); ax[0].legend(fontsize=8.5, ncol=2)
    t, Y = simulate(make_rhs(off), np.array([0, 120, 15.0, 0]), 40, 0.005)
    t, Y = t[:-1], Y[:-1]
    ax[1].plot(t, -Y[:, 3], color=RED, label="fall speed $-v_z$ (drag)")
    ax[1].plot(t, G * t, color=NAVY, ls="--", label="vacuum $gt$")
    ax[1].plot(t, Y[:, 2], color=ORANGE, label="forward speed $v_x$ (drag)")
    ax[1].axhline(np.sqrt(W / k), color=RED, ls=":", lw=1)
    ax[1].text(0.2, np.sqrt(W / k) + 1, f"terminal velocity {np.sqrt(W/k):.1f} m/s", color=RED, fontsize=8.5)
    ax[1].set_ylim(0, 40); ax[1].set_xlabel("$t$ [s]"); ax[1].set_ylabel("[m/s]")
    ax[1].set_title("Fall from 120 m at 15 m/s"); ax[1].legend(fontsize=8.5, loc="center right")
    save(fig, "plot_powerloss.pdf")


def stepsize():
    hs = [0.5, 0.25, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005]
    ref_t, ref_Y = run_mission(h=0.001)
    ref = ref_Y[np.searchsorted(ref_t, 26.6 - 1e-9)]
    errs = []
    for h in hs:
        t, Y = run_mission(h=h); j = np.searchsorted(t, 26.6 - 1e-9)
        errs.append(np.hypot(Y[j, 0] - ref[0], Y[j, 1] - ref[1]))
    fig, ax = plt.subplots(1, 2, figsize=(10.8, 3.9))
    aligned = [abs(round(3.9 / h) * h - 3.9) < 1e-9 for h in hs]
    for h, e, a in zip(hs, errs, aligned):
        ax[0].loglog(h, max(e, 1e-12), "o" if a else "x", color=TEAL if a else RED, ms=7, mew=2)
    ax[0].plot([], [], "o", color=TEAL, label="phase switches on the step grid")
    ax[0].plot([], [], "x", color=RED, mew=2, label="switch falls inside a step")
    ax[0].set_xlabel("RK4 step $h$ [s]"); ax[0].set_ylabel("position error at $t = 26.6$ s [m]")
    ax[0].set_title("Step size and phase alignment"); ax[0].legend(fontsize=8.5, loc="upper left")
    # RK4 vs solve_ivp, phase by phase
    from p7lib import mission_ctrl
    ts_all, ys_all = [], []
    y = np.zeros(4)
    for i, (n, t0, t1, tw, th) in enumerate(MISSION):
        T, thr, _ = schedule(t0 + 1e-9)
        f = make_rhs(lambda tt, T=T, thr=thr: (T, thr))
        ev = lambda tt, yy: yy[1] + (1.0 if tt < 1 else 0.0)
        ev.terminal = True; ev.direction = -1
        s = solve_ivp(lambda tt, yy: f(tt, yy), (t0, t1), y, method="RK45", rtol=1e-10, atol=1e-10,
                      dense_output=True, events=ev)
        tt = T_MISSION[(T_MISSION >= t0 - 1e-9) & (T_MISSION <= min(s.t[-1], T_LAND - 0.02))]
        ts_all.append(tt); ys_all.append(s.sol(tt).T); y = s.y[:, -1]
        if s.status == 1: break
    ts_all = np.concatenate(ts_all); ys_all = np.vstack(ys_all)
    tr, Yr = T_MISSION, Y_MISSION
    idx = np.clip(np.round(ts_all / 0.01).astype(int), 0, len(tr) - 1)
    zr = Yr[idx, 1]; xr = Yr[idx, 0]
    ax[1].semilogy(ts_all, np.abs(xr - ys_all[:, 0]) + 1e-12, color=ORANGE, label=r"$|x_{\mathrm{RK4}} - x_{\mathrm{ivp}}|$")
    ax[1].semilogy(ts_all, np.abs(zr - ys_all[:, 1]) + 1e-12, color=NAVY, label=r"$|z_{\mathrm{RK4}} - z_{\mathrm{ivp}}|$")
    ax[1].set_xlabel("$t$ [s]"); ax[1].set_ylabel("difference [m]"); ax[1].set_ylim(1e-12, 1)
    ax[1].set_title("Own RK4 ($h$ = 0.01 s) vs SciPy solve_ivp"); ax[1].legend(fontsize=8.5, loc="lower right")
    save(fig, "plot_stepsize.pdf")
    return s


def ground_constraint():
    ctrl = mission_ctrl()
    f = make_rhs(ctrl)
    t1, Y1 = run_mission(h=0.01)
    # without the constraint: keep integrating past z = 0 with the touchdown thrust
    n = int(round(48 / 0.01)); y = np.zeros(4); tt = [0.0]; zz = [0.0]; vv = [0.0]
    for i in range(n):
        y = rk4_step(f, i * 0.01, y, 0.01, ctrl(i * 0.01 + 0.005)); tt.append((i + 1) * 0.01); zz.append(y[1]); vv.append(y[3])
    tt = np.array(tt); zz = np.array(zz); vv = np.array(vv)
    fig, ax = plt.subplots(1, 2, figsize=(10.8, 3.6))
    msk = tt > 42
    ax[0].plot(tt[msk], zz[msk], color=RED, ls="--", label="no constraint: flies 'underground'")
    m1 = t1 > 42
    ax[0].plot(t1[m1], Y1[m1, 1], color=NAVY, label="with $z \\geq 0$ constraint")
    ax[0].fill_between([42, 48], -3, 0, color="#8d6e63", alpha=0.3); ax[0].text(46.4, -2.2, "ground", fontsize=9)
    ax[0].set_ylim(-3, 3); ax[0].set_xlim(42, 48); ax[0].set_xlabel("$t$ [s]"); ax[0].set_ylabel("$z$ [m]")
    ax[0].set_title("Touchdown: altitude"); ax[0].legend(fontsize=8.5)
    ax[1].plot(tt[msk], vv[msk], color=RED, ls="--", label="no constraint")
    ax[1].plot(t1[m1], Y1[m1, 3], color=NAVY, label="with constraint")
    ax[1].set_xlim(42, 48); ax[1].set_xlabel("$t$ [s]"); ax[1].set_ylabel("$v_z$ [m/s]")
    ax[1].set_title("Touchdown: vertical velocity"); ax[1].legend(fontsize=8.5)
    save(fig, "plot_ground_constraint.pdf")


if __name__ == "__main__":
    for fn in (trig_components, vertical_vacuum, euler_rk4, vertical_phases, vertical_drag, terminal_speeds,
               trim_plot, const_pitch, mission_path, mission_altitude, mission_velocity, mission_schedule,
               mission_forces, vacuum_vs_drag_mission, twr_plot, wind_plot, powerloss, stepsize, ground_constraint):
        fn()
