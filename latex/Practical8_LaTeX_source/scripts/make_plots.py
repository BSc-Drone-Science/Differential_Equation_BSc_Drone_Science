"""All data graphs of Practical 8 (vector PDF). Usage: python3 make_plots.py ../figures"""
import sys
from pathlib import Path
import numpy as np
from style import *
from p8lib import *

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "../figures"); OUT.mkdir(exist_ok=True, parents=True)
H = 0.002                                     # controller sample time (500 Hz)
W, Tm, m, c = ALT["W"], ALT["Tmax"], ALT["m"], ALT["c"]
CC = {"P": RED, "PD": ORANGE, "PI": PURPLE, "PID": TEAL}


def save(fig, name):
    fig.savefig(OUT / name); plt.close(fig); print("wrote", name)


def target(ax, r=R_ALT, x1=None):
    ax.axhline(r, color=GREY, ls="--", lw=1.2, zorder=1)


# ------------------------------------------------------------------ prerequisites
def damped_regimes():
    t = np.linspace(0, 10, 1000)
    fig, ax = plt.subplots(figsize=(8.4, 4.0))
    wn = 2.0
    for zeta, col, lab in [(0.1, RED, r"$\zeta = 0.1$ (lightly damped)"), (0.4, ORANGE, r"$\zeta = 0.4$"),
                           (0.7, TEAL, r"$\zeta = 0.7$"), (1.0, NAVY, r"$\zeta = 1$ (critical)"),
                           (2.0, PURPLE, r"$\zeta = 2$ (overdamped)")]:
        if zeta < 1:
            wd = wn * np.sqrt(1 - zeta**2); ph = np.arccos(zeta)
            y = 1 - np.exp(-zeta * wn * t) * np.sin(wd * t + ph) / np.sqrt(1 - zeta**2)
        elif zeta == 1:
            y = 1 - (1 + wn * t) * np.exp(-wn * t)
        else:
            s1 = -wn * (zeta - np.sqrt(zeta**2 - 1)); s2 = -wn * (zeta + np.sqrt(zeta**2 - 1))
            y = 1 + (s2 * np.exp(s1 * t) - s1 * np.exp(s2 * t)) / (s1 - s2)
        ax.plot(t, y, color=col, label=lab)
    ax.axhline(1, color=GREY, ls="--", lw=1)
    ax.set_xlabel("time $t$ [s]"); ax.set_ylabel("normalised response $y/y_\\infty$")
    ax.set_title(r"Unit-step response of $\ddot y + 2\zeta\omega_n\dot y + \omega_n^2 y = \omega_n^2$, $\omega_n = 2$ rad/s")
    ax.legend(ncol=2, frameon=False); save(fig, "plot_damped_regimes.pdf")


def open_vs_closed():
    t = np.linspace(0, 20, 2001)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
    # open loop: thrust schedule computed for nominal mass, actual mass differs
    for mact, col, lab in [(1.5, NAVY, "nominal mass 1.5 kg"), (1.65, RED, "actual mass 1.65 kg (+10 %)"),
                           (1.35, GREEN, "actual mass 1.35 kg (-10 %)")]:
        # nominal schedule: T = 1.2 mg for 3 s, 0.8 mg until 4.47 s (stops the climb at 9.0 m), then mg
        def Tn(tt):
            return W * (1.2 if tt < 3 else (0.8 if tt < 4.47 else 1.0))
        z = np.zeros_like(t); v = 0.0; zz = 0.0; dt = t[1] - t[0]
        for i in range(1, len(t)):
            a = (Tn(t[i - 1]) - mact * g - c * v) / mact
            v += a * dt; zz += v * dt
            if zz < 0: zz, v = 0.0, 0.0
            z[i] = zz
        ax[0].plot(t, z, color=col, label=lab)
    ax[0].set_title("Open loop: pre-computed thrust schedule"); ax[0].set_xlabel("$t$ [s]"); ax[0].set_ylabel("altitude $z$ [m]")
    ax[0].legend(frameon=False, fontsize=8.5); ax[0].set_ylim(-1, 25)
    for mact, col, lab in [(1.5, NAVY, "1.5 kg"), (1.65, RED, "1.65 kg"), (1.35, GREEN, "1.35 kg")]:
        d = simulate_pid(**BASE, r=9.0, t_end=20, h=0.01, umin=0, umax=Tm, antiwindup=True, mass=mact)
        ax[1].plot(d["t"], d["y"], color=col, label=lab)
    ax[1].axhline(9.0, color=GREY, ls="--", lw=1)
    ax[1].set_title("Closed loop: PID altitude hold, target 9 m"); ax[1].set_xlabel("$t$ [s]")
    ax[1].legend(frameon=False, fontsize=8.5, title="actual mass", title_fontsize=8.5); ax[1].set_ylim(-1, 25)
    fig.tight_layout(); save(fig, "plot_open_vs_closed.pdf")


def error_signals():
    d = simulate_pid(**CONTROLLERS["PD"], t_end=8, h=H)
    t, e = d["t"], d["e"]
    I = np.concatenate([[0], np.cumsum(e[:-1] * H)]); de = np.gradient(e, H)
    fig, ax = plt.subplots(3, 1, figsize=(8.4, 6.0), sharex=True)
    ax[0].plot(t, e, color=RED); ax[0].set_ylabel("$e(t)$ [m]"); ax[0].set_title("Error of the PD altitude loop and the signals a PID builds from it")
    ax[1].plot(t, I, color=PURPLE); ax[1].set_ylabel(r"$\int_0^t e\,d\tau$ [m s]")
    ax[2].plot(t, de, color=ORANGE); ax[2].set_ylabel("$de/dt$ [m/s]"); ax[2].set_xlabel("time $t$ [s]")
    for a in ax: a.axhline(0, color=GREY, lw=0.8)
    ax[0].annotate("present: how far off now", xy=(0.4, e[200]), xytext=(2.5, 7), arrowprops=dict(arrowstyle="->", color=GREY))
    ax[1].annotate("past: keeps growing while $e > 0$", xy=(6, I[3000]), xytext=(3.3, 6), arrowprops=dict(arrowstyle="->", color=GREY))
    ax[2].annotate("future trend: error shrinking fast", xy=(0.8, de[400]), xytext=(2.5, -6), arrowprops=dict(arrowstyle="->", color=GREY))
    fig.tight_layout(); save(fig, "plot_error_signals.pdf")


# ------------------------------------------------------------------ core comparisons
def compare_controllers():
    fig, ax = plt.subplots(figsize=(9.4, 4.8))
    for name, G in CONTROLLERS.items():
        d = simulate_pid(**G, t_end=20, h=H)
        ax.plot(d["t"], d["y"], color=CC[name], label=f"{name}  ($K_p={G['Kp']:g}$, $K_i={G['Ki']:g}$, $K_d={G['Kd']:g}$)",
                lw=2.4 if name == "PID" else 1.8)
    target(ax); ax.axhline(R_ALT - W / 6, color=ORANGE, ls=":", lw=1.2)
    ax.text(19.8, R_ALT - W / 6 - 0.55, "P/PD level: $r - mg/K_p = 7.55$ m", ha="right", color=ORANGE, fontsize=9.5)
    ax.text(19.8, R_ALT + 0.3, "target $r = 10$ m", ha="right", color=GREY, fontsize=9.5)
    ax.set_xlabel("time $t$ [s]"); ax.set_ylabel("altitude $z$ [m]"); ax.set_ylim(0, 17)
    ax.set_title("Quadcopter climbing from 0 to 10 m: P, PD, PI and PID control (ideal actuator)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=9, ncol=2)
    save(fig, "plot_compare_controllers.pdf")


def compare_thrust():
    fig, ax = plt.subplots(2, 1, figsize=(9.4, 6.2))
    for name, G in CONTROLLERS.items():
        d = simulate_pid(**G, t_end=20, h=H)
        ax[0].plot(d["t"], d["u"], color=CC[name], label=name, lw=1.8)
        ax[1].plot(d["t"], d["u"], color=CC[name], label=name, lw=1.8)
    for a in ax:
        a.axhline(W, color=NAVY, ls="--", lw=1.1); a.axhline(Tm, color=RED, ls=":", lw=1.1); a.axhline(0, color=GREY, lw=0.8)
    ax[0].text(19.8, W + 1.5, "hover thrust $mg = 14.7$ N", ha="right", color=NAVY, fontsize=9)
    ax[0].text(19.8, Tm + 1.5, r"real limit $T_{\max} = 2mg = 29.4$ N", ha="right", color=RED, fontsize=9)
    ax[0].set_ylabel("thrust $T$ [N]"); ax[0].legend(frameon=False, ncol=4, loc="upper center")
    ax[0].set_title("Control effort (commanded thrust) of the four controllers")
    ax[1].set_xlim(0, 3); ax[1].set_ylim(-30, 65); ax[1].set_ylabel("thrust $T$ [N]"); ax[1].set_xlabel("time $t$ [s]")
    ax[1].set_title("first 3 s magnified: initial demand $K_p r = 60$ N")
    ax[0].set_xlim(0, 20)
    fig.tight_layout(); save(fig, "plot_compare_thrust.pdf")


def pid_terms():
    d = simulate_pid(**BASE, t_end=12, h=H)
    fig, ax = plt.subplots(figsize=(9.4, 4.3))
    ax.plot(d["t"], d["P"], color=RED, label=r"P term $K_p e$")
    ax.plot(d["t"], d["I"], color=PURPLE, label=r"I term $K_i\int e\,d\tau$")
    ax.plot(d["t"], d["D"], color=ORANGE, label=r"D term $-K_d\,\dot z$")
    ax.plot(d["t"], d["u"], color=NAVY, lw=2.6, label="total thrust $T$")
    ax.axhline(W, color=GREY, ls="--", lw=1.1); ax.text(11.9, W + 1.2, "$mg = 14.715$ N", ha="right", color=GREY, fontsize=9.5)
    ax.axhline(0, color=GREY, lw=0.8)
    ax.set_ylim(-45, 62); ax.set_xlabel("time $t$ [s]"); ax.set_ylabel("force [N]")
    ax.set_title("Anatomy of the PID thrust: the I term slowly takes over the job of carrying the weight")
    ax.legend(frameon=False, ncol=2); save(fig, "plot_pid_terms.pdf")


def sweep(param, values, fname, title):
    fig, ax = plt.subplots(1, 2, figsize=(11.2, 4.1), gridspec_kw=dict(width_ratios=[1.55, 1]))
    cols = plt.cm.viridis(np.linspace(0.05, 0.85, len(values)))
    for v, col in zip(values, cols):
        G = dict(BASE); G[param] = v
        d = simulate_pid(**G, t_end=20, h=H)
        lab = {"Kp": "K_p", "Ki": "K_i", "Kd": "K_d"}[param]
        ax[0].plot(d["t"], d["y"], color=col, label=f"${lab} = {v:g}$", lw=2.4 if v == BASE[param] else 1.6)
        ax[1].plot(d["t"], d["u"], color=col, lw=1.4)
    target(ax[0]); ax[0].set_xlabel("time $t$ [s]"); ax[0].set_ylabel("altitude $z$ [m]")
    ax[0].legend(frameon=False, fontsize=9); ax[0].set_title(title)
    ax[1].axhline(W, color=GREY, ls="--", lw=1); ax[1].set_xlim(0, 8); ax[1].set_ylim(-40, 100)
    ax[1].set_xlabel("time $t$ [s]"); ax[1].set_ylabel("thrust $T$ [N]"); ax[1].set_title("thrust (first 8 s)")
    fig.tight_layout(); save(fig, fname)


def stability_map():
    Kp = BASE["Kp"]
    fig, ax = plt.subplots(1, 2, figsize=(11.2, 4.3))
    kd = np.linspace(0, 10, 200)
    kic = (c + kd) * Kp / m
    ax[0].fill_between(kd, 0, kic, color=TEAL, alpha=0.15, label="stable")
    ax[0].fill_between(kd, kic, 45, color=RED, alpha=0.10, label="unstable")
    ax[0].plot(kd, kic, color=RED, lw=2, label=r"boundary $K_i = (c + K_d)K_p/m$")
    ax[0].plot(BASE["Kd"], BASE["Ki"], "o", color=NAVY, ms=8); ax[0].annotate("baseline PID\n(3.7, 1.5)", (BASE["Kd"], BASE["Ki"]),
                                                                              xytext=(5.2, 3), arrowprops=dict(arrowstyle="->"))
    ax[0].plot(0, 1.5, "s", color=PURPLE, ms=7); ax[0].annotate("PI (0, 1.5):\njust inside", (0, 1.5), xytext=(0.6, 12), arrowprops=dict(arrowstyle="->"))
    ax[0].plot(3.7, 20, "X", color=RED, ms=9); ax[0].annotate("$K_i = 20$: unstable", (3.7, 20), xytext=(4.6, 33), arrowprops=dict(arrowstyle="->"))
    ax[0].set_xlim(0, 10); ax[0].set_ylim(0, 45); ax[0].set_xlabel("$K_d$ [N s/m]"); ax[0].set_ylabel("$K_i$ [N/(m s)]")
    ax[0].set_title(f"Stability region of the PID altitude loop ($K_p = {Kp:g}$)"); ax[0].legend(frameon=False, loc="upper left", fontsize=9)
    # root locus in Ki
    for Ki in np.linspace(0.01, 25, 300):
        r = pid_poles(Kp, Ki, BASE["Kd"])
        ax[1].plot(r.real, r.imag, ".", color=plt.cm.plasma(Ki / 27), ms=2.5)
    for Ki, mk in [(1.5, "o"), (16.8, "s"), (20, "X")]:
        r = pid_poles(Kp, Ki, BASE["Kd"]); ax[1].plot(r.real, r.imag, mk, color="k", ms=7, mfc="none", label=f"$K_i = {Ki:g}$")
    ax[1].axvline(0, color=RED, lw=1.5); ax[1].axhline(0, color=GREY, lw=0.8)
    ax[1].set_xlabel("Re$(s)$ [1/s]"); ax[1].set_ylabel("Im$(s)$ [rad/s]"); ax[1].legend(frameon=False, fontsize=9)
    ax[1].set_title("Closed-loop poles as $K_i$ grows (0 to 25)")
    ax[1].text(0.15, -2.6, "unstable\nhalf-plane", color=RED, fontsize=9)
    fig.tight_layout(); save(fig, "plot_stability_map.pdf")


def unstable():
    fig, ax = plt.subplots(1, 2, figsize=(11.2, 4.1))
    for Ki, col in [(12, TEAL), (16.8, ORANGE), (20, RED)]:
        d = simulate_pid(6, Ki, 3.7, t_end=20, h=H, ground=False)
        ax[0].plot(d["t"], d["y"], color=col, label=f"$K_i = {Ki:g}$" + (" (marginal)" if Ki == 16.8 else (" (unstable)" if Ki == 20 else " (stable)")))
    target(ax[0]); ax[0].set_ylim(-30, 50); ax[0].set_xlabel("time $t$ [s]"); ax[0].set_ylabel("altitude $z$ [m]")
    ax[0].set_title(r"Too much integral gain ($K_p = 6$, $K_d = 3.7$)"); ax[0].legend(frameon=False, fontsize=9, loc="lower left")
    ax[0].text(10, 44, "ideal actuator, no ground:\nmathematical model only", fontsize=8.5, color=GREY, ha="center")
    for Kp, col in [(3.0, TEAL), (5.1667, ORANGE), (7.0, RED)]:
        dd = continuous_pid(Kp, 0, 0, t_end=20, n=2001, tau_m=0.1)
        ax[1].plot(dd["t"], dd["y"], color=col, label=f"$K_p = {Kp:.2f}$" if Kp != 3 else "$K_p = 3$")
    ax[1].set_xlabel("time $t$ [s]"); ax[1].set_ylabel("altitude $z$ [m]"); ax[1].set_ylim(-20, 40)
    ax[1].set_title(r"P-only with motor lag $\tau_m = 0.1$ s: too much $K_p$"); ax[1].legend(frameon=False, fontsize=9, loc="lower left")
    fig.tight_layout(); save(fig, "plot_unstable.pdf")


def metrics_vs_zeta():
    z = np.linspace(0.05, 0.99, 300)
    OS = 100 * np.exp(-z * np.pi / np.sqrt(1 - z**2))
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(z, OS, color=RED); ax[0].set_xlabel(r"damping ratio $\zeta$"); ax[0].set_ylabel("percent overshoot [%]")
    for zz in (0.5, 0.7):
        o = 100 * np.exp(-zz * np.pi / np.sqrt(1 - zz**2)); ax[0].plot(zz, o, "o", color=NAVY); ax[0].annotate(f"$\\zeta={zz}$: {o:.1f} %", (zz, o), xytext=(zz + 0.05, o + 12), arrowprops=dict(arrowstyle="->"))
    ax[0].set_title(r"%OS $= 100\,e^{-\zeta\pi/\sqrt{1-\zeta^2}}$")
    kd = np.linspace(0, 12, 300); zeta = (c + kd) / (2 * np.sqrt(m * 6))
    ax[1].plot(kd, zeta, color=TEAL); ax[1].axhline(1, color=GREY, ls="--", lw=1); ax[1].axhline(0.7, color=ORANGE, ls=":", lw=1)
    ax[1].plot(3.7, 0.7, "o", color=NAVY); ax[1].annotate("baseline $K_d = 3.7$, $\\zeta = 0.70$", (3.7, 0.7), xytext=(5, 0.35), arrowprops=dict(arrowstyle="->"))
    ax[1].plot(5.5, 1.0, "s", color=PURPLE); ax[1].annotate("critical: $K_d = 5.5$", (5.5, 1.0), xytext=(7, 1.35), arrowprops=dict(arrowstyle="->"))
    ax[1].set_xlabel("$K_d$ [N s/m]"); ax[1].set_ylabel(r"$\zeta = (c + K_d)/(2\sqrt{mK_p})$"); ax[1].set_title(r"Derivative gain sets the damping ($K_p = 6$)")
    fig.tight_layout(); save(fig, "plot_metrics_vs_zeta.pdf")


def ziegler_nichols():
    Ku, wu, Pu = ultimate_gain(0.1); zn = zn_pid(Ku, Pu)
    fig, ax = plt.subplots(1, 2, figsize=(11.2, 4.1))
    d = continuous_pid(Ku, 0, 0, t_end=20, n=4001, tau_m=0.1)
    ax[0].plot(d["t"], d["y"], color=ORANGE)
    ax[0].set_title(f"Step 1: P-only at the ultimate gain $K_u = {Ku:.2f}$ N/m")
    ax[0].set_xlabel("time $t$ [s]"); ax[0].set_ylabel("altitude $z$ [m]")
    pk = [i for i in range(1, len(d["y"]) - 1) if d["y"][i] > d["y"][i - 1] and d["y"][i] > d["y"][i + 1]]
    t1, t2 = d["t"][pk[2]], d["t"][pk[3]]
    ax[0].annotate("", xy=(t1, d["y"][pk[2]] + 1.5), xytext=(t2, d["y"][pk[2]] + 1.5), arrowprops=dict(arrowstyle="<->", color=NAVY))
    ax[0].text((t1 + t2) / 2, d["y"][pk[2]] + 2.2, f"$P_u = {Pu:.2f}$ s", ha="center", color=NAVY)
    ax[0].set_ylim(-1, 19.5)
    for (G, col, lab) in [(zn, RED, f"Ziegler-Nichols ($K_p={zn['Kp']:.2f}$, $K_i={zn['Ki']:.2f}$, $K_d={zn['Kd']:.2f}$)"),
                          (BASE, TEAL, "refined by hand ($K_p=6$, $K_i=1.5$, $K_d=3.7$)")]:
        dd = continuous_pid(G["Kp"], G["Ki"], G["Kd"], t_end=25, n=2501, tau_m=0.1)
        ax[1].plot(dd["t"], dd["y"], color=col, label=lab)
    target(ax[1]); ax[1].legend(frameon=False, fontsize=8.5, loc="lower right"); ax[1].set_xlabel("time $t$ [s]")
    ax[1].set_title("Step 2: PID from the Z-N table, then refined"); ax[1].set_ylabel("altitude $z$ [m]")
    fig.tight_layout(); save(fig, "plot_ziegler_nichols.pdf")


def windup():
    fig, ax = plt.subplots(2, 2, figsize=(11.2, 6.4), sharex="col")
    for j, r in enumerate([10.0, 30.0]):
        for (lab, kw, col) in [("ideal actuator (no limits)", dict(), GREY),
                               (r"saturated $0 \leq T \leq 2mg$, no anti-windup", dict(umin=0, umax=Tm), RED),
                               ("saturated + clamping anti-windup", dict(umin=0, umax=Tm, antiwindup=True), TEAL)]:
            d = simulate_pid(**BASE, r=r, t_end=20, h=H, **kw)
            ls = "--" if col == GREY else "-"
            ax[0, j].plot(d["t"], d["y"], color=col, ls=ls, label=lab); ax[1, j].plot(d["t"], d["u"], color=col, ls=ls)
        ax[0, j].axhline(r, color=GREY, ls=":", lw=1); ax[0, j].set_title(f"climb to {r:g} m"); ax[0, j].set_ylabel("altitude $z$ [m]")
        ax[1, j].axhline(Tm, color=RED, ls=":", lw=1); ax[1, j].axhline(W, color=NAVY, ls=":", lw=1)
        ax[1, j].set_ylim(-10, 70 if j == 0 else 70); ax[1, j].set_ylabel("thrust $T$ [N]"); ax[1, j].set_xlabel("time $t$ [s]")
    ax[0, 0].legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.suptitle("Actuator saturation and integral windup (baseline PID gains)", y=1.0, color=NAVY)
    fig.tight_layout(); save(fig, "plot_windup.pdf")


def derivative_noise():
    fig, ax = plt.subplots(2, 1, figsize=(9.4, 5.6), sharex=True)
    for (lab, tf, col) in [("raw derivative", 0.0, RED), (r"filtered D term, $\tau_f = 0.1$ s", 0.1, TEAL)]:
        d = simulate_pid(**BASE, t_end=10, h=H, umin=0, umax=Tm, antiwindup=True, noise=0.02, tau_f=tf, seed=4)
        ax[0].plot(d["t"], d["u"], color=col, lw=0.8 if tf == 0 else 1.4, label=lab, alpha=0.85 if tf == 0 else 1)
        ax[1].plot(d["t"], d["y"], color=col, lw=1.4, label=lab)
    ax[0].set_ylabel("thrust $T$ [N]"); ax[0].legend(frameon=False, ncol=2, loc="upper right")
    ax[0].set_title("Sensor noise (barometer, $\\sigma = 2$ cm) through the D term at 500 Hz")
    ax[1].axhline(R_ALT, color=GREY, ls="--", lw=1); ax[1].set_ylabel("altitude $z$ [m]"); ax[1].set_xlabel("time $t$ [s]")
    fig.tight_layout(); save(fig, "plot_derivative_noise.pdf")


# ------------------------------------------------------------------ applications
def altitude_hold():
    dist = lambda t: (-6.0 if 20 <= t < 22 else 0.0) + (-2.943 if t >= 32 else 0.0)
    fig, ax = plt.subplots(2, 1, figsize=(10, 6.8), sharex=True, gridspec_kw=dict(height_ratios=[1.6, 1]))
    for name, G in CONTROLLERS.items():
        d = simulate_pid(**G, t_end=45, h=H, umin=0, umax=Tm, antiwindup=True, dist=dist)
        ax[0].plot(d["t"], d["y"], color=CC[name], label=name, lw=2.4 if name == "PID" else 1.5)
        ax[1].plot(d["t"], d["u"], color=CC[name], lw=1.6 if name == "PID" else 1.0)
    for a in ax:
        a.axvspan(20, 22, color=SKY, alpha=0.15); a.axvspan(32, 45, color=ORANGE, alpha=0.06)
    ax[0].axhline(R_ALT, color=GREY, ls="--", lw=1)
    ax[0].text(21, 16.3, "downdraft\n$-6$ N, 2 s", ha="center", fontsize=9, color=NAVY)
    ax[0].text(38.5, 16.3, "0.3 kg payload attached\n(extra weight 2.94 N)", ha="center", fontsize=9, color=ORANGE)
    ax[0].set_ylim(0, 18); ax[0].set_ylabel("altitude $z$ [m]"); ax[0].legend(frameon=False, ncol=4, loc="lower right")
    ax[0].set_title("Application 1: altitude hold at 10 m with thrust limits, a gust and a payload change")
    ax[1].axhline(Tm, color=RED, ls=":", lw=1); ax[1].axhline(W, color=NAVY, ls=":", lw=1)
    ax[1].set_ylabel("thrust $T$ [N]"); ax[1].set_xlabel("time $t$ [s]"); ax[1].set_ylim(-1, 31)
    fig.tight_layout(); save(fig, "plot_altitude_hold.pdf")


def gust_zoom():
    dist = gust(20, 2, -6.0)
    fig, ax = plt.subplots(figsize=(9.4, 3.8))
    for name in ["PD", "PID"]:
        G = CONTROLLERS[name]
        d = simulate_pid(**G, t_end=32, h=H, umin=0, umax=Tm, antiwindup=True, dist=dist)
        y0 = d["y"][np.searchsorted(d["t"], 19.99)]
        ax.plot(d["t"], d["y"] - y0, color=CC[name], label=f"{name}")
    ax.axvspan(20, 22, color=SKY, alpha=0.2); ax.axhline(0, color=GREY, lw=0.8)
    ax.set_xlim(18, 32); ax.set_ylim(-1.4, 0.8); ax.set_xlabel("time $t$ [s]"); ax.set_ylabel(r"altitude change $\Delta z$ [m]")
    ax.set_title("Gust rejection: altitude change caused by a 6 N, 2 s downdraft"); ax.legend(frameon=False)
    save(fig, "plot_gust_zoom.pdf")


def attitude():
    th_ref = np.radians(10.0); J, b = ATT["J"], ATT["b"]
    dist = lambda t: -0.04 + (0.2 if 4.0 <= t < 4.1 else 0.0)
    gains = {"P": dict(Kp=0.8, Ki=0, Kd=0), "PD": dict(Kp=0.8, Ki=0, Kd=0.17), "PID": ATT_GAINS}
    fig, ax = plt.subplots(2, 1, figsize=(10, 6.3), sharex=True, gridspec_kw=dict(height_ratios=[1.6, 1]))
    for name, G in gains.items():
        d = simulate_pid(**G, r=th_ref, t_end=7, h=H, plant="att", dist=dist)
        ax[0].plot(d["t"], np.degrees(d["y"]), color=CC[name], label=name, lw=2.3 if name == "PID" else 1.5)
        ax[1].plot(d["t"], d["u"], color=CC[name], lw=1.3)
    ax[0].axhline(10, color=GREY, ls="--", lw=1); ax[0].axvspan(4.0, 4.1, color=RED, alpha=0.2)
    ax[0].text(4.15, 15.5, "gust torque\n0.2 N m for 0.1 s", fontsize=9, color=RED)
    ax[0].axhline(10 - np.degrees(0.04 / 0.8), color=ORANGE, ls=":", lw=1)
    ax[0].text(6.95, 6.2, "PD level $\\theta_r - \\tau_d/K_p$ = 7.14$^\\circ$", ha="right", fontsize=9, color=ORANGE)
    ax[0].set_ylabel(r"pitch angle $\theta$ [deg]"); ax[0].legend(frameon=False, ncol=3, loc="upper right")
    ax[0].set_title(r"Application 2: pitch step to 10$^\circ$ with a CG-offset torque $-0.04$ N m and a gust")
    ax[1].axhline(0.04, color=GREY, ls=":", lw=1)
    ax[1].set_ylabel(r"control torque $\tau$ [N m]"); ax[1].set_xlabel("time $t$ [s]"); ax[1].set_ylim(-0.25, 0.2)
    fig.tight_layout(); save(fig, "plot_attitude.pdf")


def stepsize_check():
    G = CONTROLLERS["PID"]; c0 = continuous_pid(**G, t_end=20, n=4001)
    hs = np.array([0.05, 0.02, 0.01, 0.005, 0.002, 0.001])
    errs = []
    for h in hs:
        d = simulate_pid(**G, t_end=20, h=h)
        errs.append(np.max(np.abs(np.interp(c0["t"], d["t"], d["y"]) - c0["y"])))
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    ax.loglog(hs, errs, "o-", color=NAVY, label="discrete PID + RK4 vs continuous loop")
    ax.loglog(hs, errs[2] * hs / hs[2], "--", color=GREY, label="slope 1 (error $\\propto h$)")
    ax.set_xlabel("controller sample time $h$ [s]"); ax.set_ylabel("max altitude difference [m]")
    ax.set_title("Verification: the sampled controller converges to the continuous one"); ax.legend(frameon=False)
    save(fig, "plot_stepsize.pdf"); return hs, errs


if __name__ == "__main__":
    damped_regimes(); open_vs_closed(); error_signals()
    compare_controllers(); compare_thrust(); pid_terms()
    sweep("Kp", [2, 4, 6, 10, 16], "plot_sweep_kp.pdf", r"Effect of $K_p$ ($K_i = 1.5$, $K_d = 3.7$)")
    sweep("Kd", [0.5, 1.5, 3.7, 7, 12], "plot_sweep_kd.pdf", r"Effect of $K_d$ ($K_p = 6$, $K_i = 1.5$)")
    sweep("Ki", [0, 0.5, 1.5, 3, 6], "plot_sweep_ki.pdf", r"Effect of $K_i$ ($K_p = 6$, $K_d = 3.7$)")
    stability_map(); unstable(); metrics_vs_zeta(); ziegler_nichols(); windup(); derivative_noise()
    altitude_hold(); gust_zoom(); attitude(); stepsize_check()
