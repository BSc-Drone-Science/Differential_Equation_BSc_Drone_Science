"""Python-generated graphs for Practical 1 (vector PDF output)."""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "savefig.bbox": "tight",
})
PAL = ["#12355b", "#0f7c8c", "#e07a1f", "#c0392b", "#6c3483", "#2e8b57"]

# Shared drone parameters
m, g, T = 1.5, 9.81, 18.0          # kg, m/s^2, N
F_net = T - m * g                  # 3.285 N


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)


# 1. Direction field for the climb-velocity ODE ------------------------------
def direction_field():
    c = 0.5
    a, b = F_net / m, c / m          # dv/dt = a - b v
    vT = a / b
    t = np.linspace(0, 12, 25)
    v = np.linspace(-2, 12, 22)
    Tt, V = np.meshgrid(t, v)
    S = a - b * V
    L = np.sqrt(1 + S ** 2)
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.quiver(Tt, V, 1 / L, S / L, angles="xy", color="#7f8c8d", width=0.0025,
              headwidth=0, headlength=0, headaxislength=0, pivot="mid", scale=40)
    ts = np.linspace(0, 12, 400)
    for k, v0 in enumerate([-2, 0, 3, 9, 12]):
        ax.plot(ts, vT + (v0 - vT) * np.exp(-b * ts), lw=2.2, color=PAL[k % len(PAL)],
                label=f"$v(0)={v0}$ m/s")
    ax.axhline(vT, ls="--", color="k", lw=1)
    ax.text(12.1, vT, f"$v_T={vT:.2f}$", va="center", fontsize=9)
    ax.set_xlim(0, 12)
    ax.set_ylim(-2.5, 12.5)
    ax.set_xlabel("time $t$ (s)")
    ax.set_ylabel("vertical velocity $v$ (m/s)")
    ax.set_title("Direction field of $dv/dt = (T-mg)/m - (c/m)\\,v$")
    ax.legend(loc="lower right", ncol=2, fontsize=8)
    save(fig, "plot_direction_field.pdf")


# 2. Velocity and altitude for different drag coefficients ------------------
def altitude_velocity():
    t = np.linspace(0, 15, 600)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.2))
    for k, c in enumerate([0.25, 0.5, 1.0, 2.0]):
        tau, vT = m / c, F_net / c
        v = vT * (1 - np.exp(-t / tau))
        h = vT * t - vT * tau * (1 - np.exp(-t / tau))
        a1.plot(t, v, color=PAL[k], lw=2, label=f"$c={c}$ N s/m")
        a2.plot(t, h, color=PAL[k], lw=2, label=f"$c={c}$")
    a1.set_xlabel("$t$ (s)")
    a1.set_ylabel("$v(t)$ (m/s)")
    a1.set_title("Climb velocity")
    a2.set_xlabel("$t$ (s)")
    a2.set_ylabel("$h(t)$ (m)")
    a2.set_title("Altitude gained")
    a1.legend(fontsize=8)
    fig.tight_layout()
    save(fig, "plot_altitude_velocity.pdf")


# 3. Motor RPM step response ---------------------------------------------------
def motor_rpm():
    K = 12000.0                     # RPM at full throttle
    t = np.linspace(0, 0.5, 1000)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.2))
    for k, Tm in enumerate([0.02, 0.05, 0.1]):
        w = K * 0.6 * (1 - np.exp(-t / Tm))
        a1.plot(t * 1000, w, lw=2, color=PAL[k], label=f"$T_m={Tm*1000:.0f}$ ms")
        a1.plot(Tm * 1000, K * 0.6 * (1 - np.exp(-1)), "o", color=PAL[k], ms=5)
    a1.axhline(0.6 * K, ls="--", color="k", lw=1)
    a1.set_xlabel("$t$ (ms)")
    a1.set_ylabel("$\\omega$ (RPM)")
    a1.set_title("Step throttle $0\\to 60\\%$")
    a1.legend(fontsize=8)
    # throttle sequence, solved piecewise (exact)
    Tm = 0.05
    t2 = np.linspace(0, 0.8, 1600)
    breaks = [0.0, 0.2, 0.4, 0.6]
    levels = [0.3, 0.8, 0.5, 0.0]
    u = np.zeros_like(t2)
    w = np.zeros_like(t2)
    w_start = 0.0
    for i, t0 in enumerate(breaks):
        t1 = breaks[i + 1] if i + 1 < len(breaks) else t2[-1] + 1
        mask = (t2 >= t0) & (t2 < t1)
        target = K * levels[i]
        w[mask] = target + (w_start - target) * np.exp(-(t2[mask] - t0) / Tm)
        u[mask] = levels[i]
        w_start = target + (w_start - target) * np.exp(-(t1 - t0) / Tm)
    a2.plot(t2, w, color=PAL[1], lw=2, label="motor speed $\\omega(t)$")
    a2.step(t2, u * K, where="post", color=PAL[2], lw=1.4, ls="--", label="command $K\\,u(t)$")
    a2.set_xlabel("$t$ (s)")
    a2.set_ylabel("RPM")
    a2.set_title("Throttle sequence, $T_m=50$ ms")
    a2.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    save(fig, "plot_motor_rpm.pdf")


# 4. Bleeder-resistor discharge, linear and log scale -------------------------
def esc_discharge():
    V0, R, C = 16.8, 10e3, 470e-6
    tau = R * C
    t = np.linspace(0, 25, 500)
    V = V0 * np.exp(-t / tau)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    a1.plot(t, V, color=PAL[3], lw=2)
    a1.axhline(1.0, ls=":", color="k")
    t_safe = tau * np.log(V0 / 1.0)
    a1.axvline(t_safe, ls="--", color=PAL[0], lw=1)
    a1.text(t_safe + 0.4, 8, f"$V<1$ V after\n{t_safe:.1f} s", fontsize=8.5)
    a1.set_xlabel("$t$ (s)")
    a1.set_ylabel("$v_C$ (V)")
    a1.set_title(f"Discharge, $\\tau=RC={tau:.1f}$ s")
    a2.plot(t, np.log(V), color=PAL[3], lw=2)
    a2.set_xlabel("$t$ (s)")
    a2.set_ylabel("$\\ln v_C$")
    a2.set_title("Log scale: a straight line, slope $-1/\\tau$")
    fig.tight_layout()
    save(fig, "plot_esc_discharge.pdf")


# 5. Variable-mass spraying drone ----------------------------------------------
def spray_drone():
    m0, mu, c, Ts = 20.0, 0.1, 4.0, 210.0   # kg, kg/s, N s/m, N
    t = np.linspace(0, 40, 600)
    M = m0 - mu * t
    p = c / mu                               # exponent c/mu = 20
    # closed form (see Chapter 6): v = Ts/c - g M/(c-mu) + C M^p,  v(0)=0
    Cc = -(Ts / c - g * m0 / (c - mu)) / m0 ** p
    v = Ts / c - g * M / (c - mu) + Cc * M ** p
    v_const = (Ts - m0 * g) / c * (1 - np.exp(-c * t / m0))
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    ax.plot(t, v, color=PAL[1], lw=2.2, label="spraying (mass decreasing)")
    ax.plot(t, v_const, color=PAL[2], lw=2, ls="--", label="tank closed (constant mass)")
    ax.set_xlabel("$t$ (s)")
    ax.set_ylabel("$v$ (m/s)")
    ax.set_title("Agricultural drone climbing while spraying")
    ax.legend(fontsize=8.5)
    save(fig, "plot_spray_drone.pdf")


# 6. Bernoulli: linear + quadratic drag while coasting --------------------------
def bernoulli():
    mm, c, k, v0 = 1.5, 0.5, 0.08, 15.0
    t = np.linspace(0, 12, 500)
    v_lin = v0 * np.exp(-c * t / mm)
    v_ber = 1.0 / ((1 / v0 + k / c) * np.exp(c * t / mm) - k / c)
    fig, ax = plt.subplots(figsize=(6.0, 3.3))
    ax.plot(t, v_lin, color=PAL[0], lw=2, ls="--", label="linear drag only")
    ax.plot(t, v_ber, color=PAL[3], lw=2.2, label="linear + quadratic drag (Bernoulli)")
    ax.set_xlabel("$t$ (s)")
    ax.set_ylabel("horizontal speed $v$ (m/s)")
    ax.set_title("Coasting deceleration after the pilot centres the stick")
    ax.legend(fontsize=8.5)
    save(fig, "plot_bernoulli.pdf")


# 7. Transient + steady-state decomposition ------------------------------------
def transient_steady():
    t = np.linspace(0, 15, 800)
    # y' + y = sin t, y(0)=2  ->  y = (sin t - cos t)/2 + (5/2) e^{-t}
    ys = 0.5 * (np.sin(t) - np.cos(t))
    yt = 2.5 * np.exp(-t)
    fig, ax = plt.subplots(figsize=(6.2, 3.3))
    ax.plot(t, ys + yt, color=PAL[0], lw=2.4, label="full solution $y(t)$")
    ax.plot(t, yt, color=PAL[2], lw=1.6, ls="--", label="transient $\\frac{5}{2}e^{-t}$")
    ax.plot(t, ys, color=PAL[1], lw=1.6, ls="-.", label="steady state $\\frac{1}{2}(\\sin t-\\cos t)$")
    ax.set_xlabel("$t$")
    ax.set_ylabel("$y$")
    ax.set_title("$y' + y = \\sin t,\\; y(0)=2$")
    ax.legend(fontsize=8.5)
    save(fig, "plot_transient_steady.pdf")


# 8. Heat map of v(t; c) ---------------------------------------------------------
def heatmap():
    t = np.linspace(0, 10, 300)
    cs = np.linspace(0.4, 2.5, 200)
    TT, CC = np.meshgrid(t, cs)
    V = F_net / CC * (1 - np.exp(-CC * TT / m))
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    im = ax.pcolormesh(TT, CC, V, shading="auto", cmap="viridis")
    cs_ = ax.contour(TT, CC, V, levels=[1, 2, 4, 6, 8, 10], colors="white", linewidths=0.8)
    ax.clabel(cs_, fmt="%g m/s", fontsize=7.5)
    fig.colorbar(im, ax=ax, label="$v$ (m/s)")
    ax.set_xlabel("$t$ (s)")
    ax.set_ylabel("drag coefficient $c$ (N s/m)")
    ax.set_title("Climb velocity $v(t;c)$ over the $(t,c)$ plane")
    ax.grid(False)
    save(fig, "plot_heatmap.pdf")


# 9. Euler vs exact (numerical cross-check) ---------------------------------------
def euler_check():
    c = 0.5
    a, b = F_net / m, c / m
    t = np.linspace(0, 10, 400)
    exact = a / b * (1 - np.exp(-b * t))
    fig, ax = plt.subplots(figsize=(6.0, 3.3))
    ax.plot(t, exact, color="k", lw=2.2, label="exact (integrating factor)")
    for k, h in enumerate([2.0, 1.0, 0.25]):
        n = int(10 / h)
        tt = np.linspace(0, n * h, n + 1)
        vv = np.zeros(n + 1)
        for i in range(n):
            vv[i + 1] = vv[i] + h * (a - b * vv[i])
        ax.plot(tt, vv, "o--", ms=3.5, lw=1.2, color=PAL[k + 1], label=f"Euler, $h={h}$ s")
    ax.set_xlabel("$t$ (s)")
    ax.set_ylabel("$v$ (m/s)")
    ax.set_title("Exact solution vs Euler's method")
    ax.legend(fontsize=8.5)
    save(fig, "plot_euler_check.pdf")


if __name__ == "__main__":
    for f in (direction_field, altitude_velocity, motor_rpm, esc_discharge, spray_drone,
              bernoulli, transient_steady, heatmap, euler_check):
        f()
    print("plots written to", OUT)
