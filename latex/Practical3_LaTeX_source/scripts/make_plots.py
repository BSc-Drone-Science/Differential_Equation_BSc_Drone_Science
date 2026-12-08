"""All graphs of Practical 3 (vector PDF), computed from shmlib.py.

Run:  python3 make_plots.py ../figures
"""
import sys
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from style import *
from shmlib import (G, amp_phase, shm_exact, rk4, euler, shm_rhs, pendulum_rhs,
                    pendulum_period_exact, pendulum_period_series, GIMBAL, SLUNG, ARM,
                    arm_model, ROTOR_BAND_RPM, N_BLADES)

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "../figures"); OUT.mkdir(exist_ok=True, parents=True)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf"); plt.close(fig); print("wrote", name)


def quarter_lines(axs, T, n):
    for ax in axs:
        for j in range(4 * n + 1):
            ax.axvline(j * T / 4, color=GREY, lw=0.6, ls=":", zorder=0)


# 1 ---------------------------------------------------------------- generic x, v, a
def xva_generic():
    w, A = 2 * np.pi, 1.0
    t = np.linspace(0, 2, 800)
    x, v, a = shm_exact(t, A, 0, w)
    fig, axs = plt.subplots(3, 1, figsize=(8, 7.2), sharex=True)
    for ax, y, c, lab, pk in zip(axs, [x, v / w, a / w**2], [NAVY, ORANGE, RED],
                                 [r"$x/A$", r"$v/(A\omega_0)$", r"$a/(A\omega_0^2)$"],
                                 ["displacement", "velocity", "acceleration"]):
        ax.plot(t, y, color=c); ax.set_ylabel(lab); ax.set_ylim(-1.3, 1.3)
        ax.axhline(0, color="k", lw=0.6)
        ax.text(1.995, 1.12, pk, ha="right", fontsize=10, color=c)
    quarter_lines(axs, 1.0, 2)
    axs[1].annotate("", xy=(0.25, 1.12), xytext=(0.0, 1.12),
                    arrowprops=dict(arrowstyle="<|-|>", color=GREY))
    axs[1].text(0.125, 1.17, r"$T/4$ = phase lead $\pi/2$", ha="left", fontsize=9, color=GREY)
    axs[2].annotate("", xy=(0.5, -1.12), xytext=(0.0, -1.12),
                    arrowprops=dict(arrowstyle="<|-|>", color=GREY))
    axs[2].text(0.52, -1.2, r"$T/2$ = phase shift $\pi$ ($a=-\omega_0^2x$)", fontsize=9, color=GREY)
    axs[-1].set_xlabel(r"time $t/T$")
    axs[0].set_title(r"Synchronised SHM graphs for $x=A\cos\omega_0 t$")
    save(fig, "plot_xva_generic")


# 2 ---------------------------------------------------------------- gimbal x v a
GW = np.sqrt(GIMBAL["k_ball"] * GIMBAL["n_balls"] / GIMBAL["m"])


def xva_gimbal():
    x0, v0, w = GIMBAL["x0"], GIMBAL["v0"], GW
    T = 2 * np.pi / w
    t = np.linspace(0, 3 * T, 900)
    x, v, a = shm_exact(t, x0, v0, w)
    tn, Y = rk4(shm_rhs(w), 0.0, [x0, v0], T / 20, 60)
    an = -w**2 * Y[:, 0]
    A, ph = amp_phase(x0, v0, w)
    fig, axs = plt.subplots(3, 1, figsize=(8, 7.6), sharex=True)
    data = [(1e3 * x, 1e3 * Y[:, 0], NAVY, r"$x$ (mm)", 1e3 * A),
            (v, Y[:, 1], ORANGE, r"$v$ (m/s)", A * w),
            (a, an, RED, r"$a$ (m/s$^2$)", A * w**2)]
    for ax, (y, yn, c, lab, amp) in zip(axs, data):
        ax.plot(1e3 * t, y, color=c, label="exact")
        ax.plot(1e3 * tn, yn, "o", ms=3.6, mfc="white", mec=c, mew=1.1, label="RK4, $h=T/20$")
        ax.axhline(amp, color=c, ls="--", lw=0.8); ax.axhline(-amp, color=c, ls="--", lw=0.8)
        ax.axhline(0, color="k", lw=0.6); ax.set_ylabel(lab)
        ax.text(1e3 * 3 * T, amp * 1.04, f"±{amp:.4g}", ha="right", va="bottom", fontsize=9, color=c)
        ax.set_ylim(-1.35 * amp, 1.35 * amp)
    axs[0].legend(loc="lower left", ncol=2, fontsize=9)
    axs[-1].set_xlabel("time $t$ (ms)")
    axs[0].set_title(rf"Gimbal isolator: $m={GIMBAL['m']}$ kg, $k={GIMBAL['k_ball']*4:.0f}$ N/m, "
                     rf"$x_0={x0*1e3:.0f}$ mm, $v_0={v0}$ m/s")
    save(fig, "plot_xva_gimbal")


def energy_gimbal():
    x0, v0, w = GIMBAL["x0"], GIMBAL["v0"], GW
    m, k = GIMBAL["m"], GIMBAL["m"] * GW**2
    T = 2 * np.pi / w
    t = np.linspace(0, 3 * T, 900)
    x, v, _ = shm_exact(t, x0, v0, w)
    K, U = 0.5 * m * v**2, 0.5 * k * x**2
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.fill_between(1e3 * t, 0, 1e3 * U, color=PURPLE, alpha=0.18)
    ax.plot(1e3 * t, 1e3 * K, color=ORANGE, label=r"kinetic $K=\frac{1}{2} mv^2$")
    ax.plot(1e3 * t, 1e3 * U, color=PURPLE, label=r"potential $U=\frac{1}{2} kx^2$")
    ax.plot(1e3 * t, 1e3 * (K + U), color=NAVY, ls="--", label=r"total $E=K+U$")
    ax.set_xlabel("time $t$ (ms)"); ax.set_ylabel("energy (mJ)"); ax.set_ylim(0, 40)
    ax.legend(ncol=3, loc="upper center", fontsize=9)
    ax.set_title(f"Energy of the gimbal isolator: E = {1e3*(K+U)[0]:.1f} mJ at every instant")
    save(fig, "plot_energy_gimbal")


def phase_space():
    w = GW
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.6))
    ax = axs[0]
    for A, c in zip([1, 2, 3, 3.606, 4.5], [SKY, TEAL, GREEN, RED, PURPLE]):
        th = np.linspace(0, 2 * np.pi, 300)
        lab = f"A = {A:g} mm" + (" (W9 case)" if abs(A - 3.606) < 1e-3 else "")
        ax.plot(A * np.cos(th), A * w * 1e-3 * (-np.sin(th)), color=c, lw=2 if A != 3.606 else 2.8,
                label=lab)
    A0, ph = amp_phase(GIMBAL["x0"], GIMBAL["v0"], w)
    ax.plot(GIMBAL["x0"] * 1e3, GIMBAL["v0"], "o", color=RED, ms=7, zorder=5)
    ax.annotate("start $(x_0,v_0)$", (2, 0.3), (0.3, 0.42), fontsize=9,
                arrowprops=dict(arrowstyle="->", color=RED))
    for th in [0.6, 2.3, 4.0]:   # clockwise direction arrows on the W9 ellipse
        p = np.array([3.606 * np.cos(th), -3.606 * w * 1e-3 * np.sin(th)])
        q = np.array([3.606 * np.cos(th + 0.15), -3.606 * w * 1e-3 * np.sin(th + 0.15)])
        ax.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.5, mutation_scale=14))
    ax.set_xlabel("displacement $x$ (mm)"); ax.set_ylabel("velocity $v$ (m/s)")
    ax.set_title("Phase portrait: one ellipse per energy")
    ax.legend(fontsize=8, loc="upper right"); ax.set_xlim(-5.2, 7.5); ax.set_ylim(-0.6, 0.6)
    ax = axs[1]
    th = np.linspace(0, 2 * np.pi, 300)
    ax.plot(np.cos(th), -np.sin(th), color=NAVY)
    names = ["0", "T/8", "T/4", "3T/8", "T/2", "5T/8", "3T/4", "7T/8"]
    for j, nm in enumerate(names):
        p = 2 * np.pi * j / 8
        X, V = np.cos(p), -np.sin(p)
        ax.plot(X, V, "o", color=ORANGE, ms=6)
        ax.text(1.2 * X, 1.2 * V, f"${nm}$", ha="center", va="center", fontsize=10)
    ax.annotate("", (np.cos(0.5), -np.sin(0.5)), (np.cos(0.3), -np.sin(0.3)),
                arrowprops=dict(arrowstyle="-|>", color=RED, lw=2, mutation_scale=16))
    ax.text(0.0, 0.0, "clockwise\nmotion", ha="center", va="center", color=RED, fontsize=10)
    ax.set_aspect("equal"); ax.set_xlim(-1.45, 1.45); ax.set_ylim(-1.45, 1.45)
    ax.set_xlabel(r"$x/A$"); ax.set_ylabel(r"$v/(A\omega_0)$")
    ax.set_title("Scaled axes: the ellipse becomes a circle")
    fig.tight_layout(); save(fig, "plot_phase_space")


def superposition():
    t = np.linspace(0, 2 * np.pi, 500)
    a, b = 3 * np.cos(2 * t), 4 * np.sin(2 * t)
    A, ph = amp_phase(3, 8, 2)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(t, a, color=SKY, ls="--", label=r"$3\cos 2t$")
    ax.plot(t, b, color=GREEN, ls="--", label=r"$4\sin 2t$")
    ax.plot(t, a + b, color=NAVY, lw=3, label=r"sum $=5\cos(2t-0.9273)$")
    ax.axhline(5, color=NAVY, lw=0.7, ls=":"); ax.axhline(-5, color=NAVY, lw=0.7, ls=":")
    tp = -ph / 2
    ax.plot(tp, 5, "o", color=RED); ax.annotate(f"first peak at $t=-\\phi/\\omega_0={tp:.4f}$ s",
                                                (tp, 5), (1.2, 5.6), fontsize=9,
                                                arrowprops=dict(arrowstyle="->", color=RED))
    ax.set_ylim(-7.6, 7); ax.set_xlabel("$t$ (s)"); ax.set_ylabel("$x$")
    ax.legend(ncol=3, fontsize=9, loc="lower center")
    ax.set_title(r"Two sinusoids of equal frequency add to one sinusoid")
    save(fig, "plot_superposition")


def parameters():
    t = np.linspace(0, 4, 600)
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
    for A, c in zip([0.5, 1.0, 1.5], [SKY, NAVY, ORANGE]):
        axs[0].plot(t, A * np.cos(np.pi * t), color=c, label=f"$A={A}$")
    for w, c in zip([np.pi / 2, np.pi, 2 * np.pi], [SKY, NAVY, ORANGE]):
        axs[1].plot(t, np.cos(w * t), color=c, label=rf"$\omega_0={w/np.pi:g}\pi$")
    for p, c, s in zip([0, -np.pi / 2, np.pi / 3], [NAVY, SKY, ORANGE], ["0", r"-\pi/2", r"\pi/3"]):
        axs[2].plot(t, np.cos(np.pi * t + p), color=c, label=rf"$\phi={s}$")
    for ax, ti in zip(axs, ["amplitude $A$ (height)", r"angular frequency $\omega_0$ (speed)",
                            r"phase $\phi$ (shift)"]):
        ax.set_title("Changing " + ti, fontsize=11); ax.set_xlabel("$t$ (s)")
        ax.legend(fontsize=8.5, loc="lower left"); ax.set_ylim(-1.9, 1.7)
    axs[0].set_ylabel(r"$x=A\cos(\omega_0 t+\phi)$")
    fig.tight_layout(); save(fig, "plot_parameters")


def pendulum_compare():
    L = SLUNG["L"]; w = np.sqrt(G / L); T0 = 2 * np.pi / w
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw=dict(width_ratios=[1.5, 1]))
    t = np.linspace(0, 3 * T0, 1500)
    for d, c in zip([10, 30, 60], [TEAL, ORANGE, RED]):
        th0 = np.radians(d)
        s = solve_ivp(pendulum_rhs(G, L), [0, t[-1]], [th0, 0], t_eval=t, rtol=1e-10, atol=1e-12)
        axs[0].plot(t, np.degrees(s.y[0]) / d, color=c, label=rf"nonlinear, $\theta_0={d}^\circ$")
    axs[0].plot(t, np.cos(w * t), color="k", ls="--", lw=1.4, label=r"linear (any small $\theta_0$)")
    axs[0].set_xlabel("$t$ (s)"); axs[0].set_ylabel(r"$\theta/\theta_0$")
    axs[0].legend(fontsize=8.5, loc="lower left", ncol=2); axs[0].set_ylim(-1.5, 1.25)
    axs[0].set_title(f"Slung load, $L$ = {L} m: large swings run slow")
    th = np.linspace(0.001, np.radians(90), 300)
    axs[1].plot(np.degrees(th), pendulum_period_exact(L, th) / T0, color=NAVY, label="exact (elliptic $K$)")
    axs[1].plot(np.degrees(th), 1 + th**2 / 16, color=ORANGE, ls="--", label=r"$1+\theta_0^2/16$")
    axs[1].plot(np.degrees(th), pendulum_period_series(L, th) / T0, color=GREEN, ls=":",
                label=r"$1+\theta_0^2/16+11\theta_0^4/3072$")
    axs[1].axhline(1, color="k", lw=0.8); axs[1].axvspan(0, 10, color=GREEN, alpha=0.1)
    axs[1].text(1, 1.15, "small-angle\nzone", fontsize=9, color=GREEN)
    axs[1].set_xlabel(r"release angle $\theta_0$ (deg)"); axs[1].set_ylabel(r"$T/T_0$")
    axs[1].legend(fontsize=8.5, loc="upper left"); axs[1].set_title("Period versus amplitude")
    fig.tight_layout(); save(fig, "plot_pendulum_compare")


def pendulum_phase():
    fig, ax = plt.subplots(figsize=(8, 4.6))
    th = np.linspace(-1.5 * np.pi, 1.5 * np.pi, 600)
    for E, c in zip([0.1, 0.5, 1.0, 1.5], [SKY, TEAL, GREEN, ORANGE]):   # E = w^2 (1 - cos theta0)
        val = 2 * (E - (1 - np.cos(th)))
        m = val >= 0
        om = np.where(m, np.sqrt(np.clip(val, 0, None)), np.nan)
        ax.plot(th, om, color=c); ax.plot(th, -om, color=c)
    sep = 2 * np.cos(th / 2)
    ax.plot(th, sep, color=RED, ls="--", lw=1.6, label="separatrix (just reaches inverted)")
    ax.plot(th, -sep, color=RED, ls="--", lw=1.6)
    for E in [2.6, 3.2]:
        om = np.sqrt(2 * (E - (1 - np.cos(th))))
        ax.plot(th, om, color=PURPLE, lw=1.4); ax.plot(th, -om, color=PURPLE, lw=1.4)
    ax.text(2.9, 2.45, "payload loops\nover (unsafe)", color=PURPLE, fontsize=9)
    ax.text(-0.45, 0.15, "small\nellipses", color=TEAL, fontsize=9)
    ax.set_xlabel(r"$\theta$ (rad)"); ax.set_ylabel(r"$\dot\theta/\omega_0$")
    ax.set_xticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
    ax.set_xticklabels([r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"])
    ax.set_xlim(-1.5 * np.pi, 1.5 * np.pi); ax.set_ylim(-3, 3)
    ax.legend(fontsize=9, loc="lower left")
    ax.set_title(r"Nonlinear pendulum $\ddot\theta+\omega_0^2\sin\theta=0$: phase portrait")
    save(fig, "plot_pendulum_phase")


def slung_xva():
    L = SLUNG["L"]; th0 = np.radians(SLUNG["theta0_deg"]); w = np.sqrt(G / L); T0 = 2 * np.pi / w
    t = np.linspace(0, 3 * T0, 1200)
    th, om, al = shm_exact(t, th0, 0, w)
    s = solve_ivp(pendulum_rhs(G, L), [0, t[-1]], [th0, 0], t_eval=t, rtol=1e-11, atol=1e-13)
    aln = -(G / L) * np.sin(s.y[0])
    fig, axs = plt.subplots(3, 1, figsize=(8, 7.2), sharex=True)
    for ax, y1, y2, c, lab in zip(axs, [np.degrees(th), om, al], [np.degrees(s.y[0]), s.y[1], aln],
                                  [NAVY, ORANGE, RED],
                                  [r"$\theta$ (deg)", r"$\dot\theta$ (rad/s)", r"$\ddot\theta$ (rad/s$^2$)"]):
        ax.plot(t, y1, color=c, label="linear (SHM)")
        ax.plot(t, y2, color="k", ls=":", lw=1.6, label=r"nonlinear $\sin\theta$")
        ax.axhline(0, color="k", lw=0.6); ax.set_ylabel(lab)
    quarter_lines(axs, T0, 3)
    axs[0].legend(fontsize=9, ncol=2, loc="lower left")
    axs[0].set_title(rf"Slung load: $L={L}$ m, $\theta_0={SLUNG['theta0_deg']:.0f}^\circ$, "
                     rf"$T_0={T0:.3f}$ s (curves nearly coincide)")
    axs[-1].set_xlabel("$t$ (s)")
    save(fig, "plot_slung_xva")


def slung_energy():
    L, m = SLUNG["L"], SLUNG["m"]; th0 = np.radians(SLUNG["theta0_deg"]); w = np.sqrt(G / L)
    t = np.linspace(0, 3 * 2 * np.pi / w, 900)
    s = solve_ivp(pendulum_rhs(G, L), [0, t[-1]], [th0, 0], t_eval=t, rtol=1e-11, atol=1e-13)
    K = 0.5 * m * (L * s.y[1])**2; U = m * G * L * (1 - np.cos(s.y[0]))
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw=dict(width_ratios=[1.6, 1]))
    axs[0].plot(t, K, color=ORANGE, label="kinetic"); axs[0].plot(t, U, color=PURPLE, label="potential")
    axs[0].plot(t, K + U, color=NAVY, ls="--", label="total")
    axs[0].set_xlabel("$t$ (s)"); axs[0].set_ylabel("energy (J)"); axs[0].legend(fontsize=9, ncol=3)
    axs[0].set_title(f"Payload {m} kg: E = {(K+U)[0]:.4f} J"); axs[0].set_ylim(0, 0.36)
    axs[1].plot(np.degrees(s.y[0]), s.y[1], color=TEAL)
    axs[1].set_xlabel(r"$\theta$ (deg)"); axs[1].set_ylabel(r"$\dot\theta$ (rad/s)")
    axs[1].set_title("Phase space (closed orbit)")
    fig.tight_layout(); save(fig, "plot_slung_energy")


def campbell():
    rpm = np.linspace(0, 9000, 400)
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.plot(rpm, rpm / 60, color=NAVY, label="1P (shaft rate)")
    ax.plot(rpm, N_BLADES * rpm / 60, color=ORANGE, label=f"{N_BLADES}P (blade-pass)")
    lo, hi = ROTOR_BAND_RPM
    ax.axvspan(lo, hi, color=GREEN, alpha=0.12)
    ax.text((lo + hi) / 2, 285, "operating band\n4800–7200 rpm", ha="center", fontsize=9, color=GREEN)
    for Lr, c, ls in [(0.25, TEAL, "-"), (0.20, RED, "--"), (0.16, PURPLE, ":")]:
        f = arm_model(**{**ARM, "L": Lr})["f"]
        ax.axhline(f, color=c, ls=ls, lw=1.8, label=f"arm $L$={Lr} m: $f_n$={f:.1f} Hz")
        ax.plot([60 * f], [f], "o", color=c, ms=6)
    ax.axhspan(lo / 60, hi / 60, xmin=lo / 9000, xmax=hi / 9000, color=NAVY, alpha=0.15)
    ax.axhspan(N_BLADES * lo / 60, N_BLADES * hi / 60, xmin=lo / 9000, xmax=hi / 9000, color=ORANGE, alpha=0.15)
    ax.set_xlabel("rotor speed (rpm)"); ax.set_ylabel("frequency (Hz)")
    ax.set_xlim(0, 9000); ax.set_ylim(0, 320); ax.legend(fontsize=8.5, loc="upper left")
    ax.set_title("Resonance chart: keep each $f_n$ out of the shaded excitation boxes")
    save(fig, "plot_campbell")


def transmissibility():
    r = np.linspace(0, 6, 1200)
    TR = 1 / np.abs(1 - r**2)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.semilogy(r, TR, color=NAVY)
    ax.axhline(1, color="k", lw=0.8); ax.axvline(np.sqrt(2), color=RED, ls="--", lw=1.2)
    ax.axvspan(np.sqrt(2), 6, color=GREEN, alpha=0.1); ax.axvspan(0.8, 1.2, color=RED, alpha=0.1)
    ax.text(1.0, 40, "resonance\n(avoid)", ha="center", color=RED, fontsize=9)
    ax.text(3.8, 2.5, "isolation zone  $r>\\sqrt{2}$", color=GREEN, fontsize=10)
    ax.plot([5], [1 / 24], "o", color=ORANGE); ax.annotate("W10: $r=5$, TR = 0.042", (5, 1 / 24),
                                                             (3.4, 0.12), fontsize=9,
                                                             arrowprops=dict(arrowstyle="->"))
    ax.set_ylim(0.01, 100); ax.set_xlim(0, 6)
    ax.set_xlabel(r"frequency ratio $r=f_{\mathrm{exc}}/f_n$")
    ax.set_ylabel("transmissibility TR")
    ax.set_title(r"Undamped transmissibility $\mathrm{TR}=1/|1-r^2|$")
    save(fig, "plot_transmissibility")


def euler_vs_rk4():
    w, h, n = 1.0, 0.1, 300
    te, Ye = euler(shm_rhs(w), 0, [1.0, 0.0], h, n)
    tr, Yr = rk4(shm_rhs(w), 0, [1.0, 0.0], h, n)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
    axs[0].plot(Ye[:, 0], Ye[:, 1], color=RED, lw=1.2, label="Euler (spirals out)")
    axs[0].plot(Yr[:, 0], Yr[:, 1], color=NAVY, lw=2, label="RK4")
    th = np.linspace(0, 2 * np.pi, 200)
    axs[0].plot(np.cos(th), -np.sin(th), color="w", lw=0.8, ls="--")
    axs[0].set_aspect("equal"); axs[0].set_xlabel("$x$"); axs[0].set_ylabel("$v$")
    axs[0].legend(fontsize=9, loc="upper right"); axs[0].set_title(r"Phase space, $\omega_0=1$, $h=0.1$, 30 s")
    Ee = Ye[:, 0]**2 + Ye[:, 1]**2; Er = Yr[:, 0]**2 + Yr[:, 1]**2
    axs[1].semilogy(te, Ee, color=RED, label=r"Euler: $(1+h^2\omega_0^2)^n$")
    axs[1].semilogy(tr, Er, color=NAVY, label="RK4")
    axs[1].set_xlabel("$t$"); axs[1].set_ylabel(r"$E(t)/E(0)$")
    axs[1].legend(fontsize=9); axs[1].set_title("Energy drift")
    fig.tight_layout(); save(fig, "plot_euler_vs_rk4")


def convergence():
    w, Tend = 1.0, 10.0
    hs = np.array([0.4, 0.2, 0.1, 0.05, 0.025, 0.0125])
    eE, eR = [], []
    for h in hs:
        n = int(round(Tend / h))
        t, Y = euler(shm_rhs(w), 0, [1.0, 0.0], h, n); eE.append(np.max(np.abs(Y[:, 0] - np.cos(t))))
        t, Y = rk4(shm_rhs(w), 0, [1.0, 0.0], h, n); eR.append(np.max(np.abs(Y[:, 0] - np.cos(t))))
    fig, ax = plt.subplots(figsize=(7, 4.3))
    ax.loglog(hs, eE, "s-", color=RED, label="Euler")
    ax.loglog(hs, eR, "o-", color=NAVY, label="RK4")
    ax.loglog(hs, eE[-1] * (hs / hs[-1]), ":", color=RED, lw=1, label="slope 1")
    ax.loglog(hs, eR[-1] * (hs / hs[-1])**4, ":", color=NAVY, lw=1, label="slope 4")
    ax.set_xlabel("step size $h$"); ax.set_ylabel(r"max $|x_n-\cos t_n|$ on $[0,10]$")
    ax.set_xticks(hs); ax.set_xticklabels([f"{h:g}" for h in hs]); ax.minorticks_off()
    ax.legend(fontsize=9); ax.set_title(r"Convergence on $x''+x=0$")
    save(fig, "plot_convergence")
    np.savetxt(OUT.parent / "convergence_table.txt", np.c_[hs, eE, eR], fmt="%.6e",
               header="h  euler_err  rk4_err")


def sag_frequency():
    d = np.linspace(0.1, 20, 400)  # mm
    f = np.sqrt(G / (d * 1e-3)) / (2 * np.pi)
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.plot(d, f, color=TEAL)
    for dd in [0.981, 1.0, 5.0]:
        ff = np.sqrt(G / (dd * 1e-3)) / (2 * np.pi)
        ax.plot(dd, ff, "o", color=ORANGE)
    ax.annotate("W9 gimbal: 0.981 mm, 15.9 Hz", (0.981, 15.92), (4, 30), fontsize=9,
                arrowprops=dict(arrowstyle="->"))
    ax.set_xlabel(r"static sag $\delta_{st}$ (mm)"); ax.set_ylabel("$f_n$ (Hz)")
    ax.set_ylim(0, 60); ax.set_title(r"$f_n=\frac{1}{2\pi}\sqrt{g/\delta_{st}}$: measure a sag, know the frequency")
    save(fig, "plot_sag_frequency")


def tap_test():
    """Simulated accelerometer log of a tap test on the gimbal plate and its FFT."""
    rng = np.random.default_rng(3)
    fs, dur = 1000.0, 2.0                       # 1 kHz IMU log, 2 s
    t = np.arange(0, dur, 1 / fs)
    w = GW; zeta = 0.03                         # real rubber has a little damping
    wd = w * np.sqrt(1 - zeta**2)
    a = 30 * np.exp(-zeta * w * t) * np.cos(wd * t)          # free response after the tap
    a += 1.5 * np.sin(2 * np.pi * 100 * t)                    # residual 1P vibration (100 Hz)
    a += rng.normal(0, 0.8, t.size)                           # sensor noise
    F = np.abs(np.fft.rfft(a * np.hanning(t.size))); fr = np.fft.rfftfreq(t.size, 1 / fs)
    pk = fr[np.argmax(F * (fr < 60))]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw=dict(width_ratios=[1.4, 1]))
    axs[0].plot(1e3 * t[:500], a[:500], color=NAVY, lw=1)
    axs[0].set_xlabel("time (ms)"); axs[0].set_ylabel("acceleration (m/s$^2$)")
    axs[0].set_title("Simulated IMU log after a tap on the gimbal plate")
    axs[1].semilogy(fr, F, color=TEAL, lw=1.2)
    axs[1].axvline(w / 2 / np.pi, color=ORANGE, ls="--", lw=1.2)
    axs[1].annotate(f"peak {pk:.1f} Hz\n(theory {w/2/np.pi:.2f} Hz)", (pk, F.max()), (35, F.max() / 3),
                    fontsize=9, arrowprops=dict(arrowstyle="->"))
    axs[1].annotate("100 Hz rotor line", (100, F[np.argmin(abs(fr - 100))]), (120, F.max() / 30),
                    fontsize=9, arrowprops=dict(arrowstyle="->"))
    axs[1].set_xlim(0, 200); axs[1].set_xlabel("frequency (Hz)"); axs[1].set_ylabel("|FFT|")
    axs[1].set_title("Spectrum: the natural frequency stands out")
    fig.tight_layout(); save(fig, "plot_tap_test")
    print(f"tap test peak {pk:.3f} Hz, resolution {fr[1]:.3f} Hz")


if __name__ == "__main__":
    xva_generic(); xva_gimbal(); energy_gimbal(); phase_space(); superposition(); parameters()
    pendulum_compare(); pendulum_phase(); slung_xva(); slung_energy(); campbell()
    transmissibility(); euler_vs_rk4(); convergence(); sag_frequency(); tap_test()
