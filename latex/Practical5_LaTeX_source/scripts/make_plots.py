"""All data plots for Practical 5 (vector PDF).  python3 make_plots.py ../figures"""
import sys
from pathlib import Path
import numpy as np
from scipy.linalg import expm
from style import *
from p5lib import *

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "../figures"); OUT.mkdir(exist_ok=True, parents=True)


def save(fig, name):
    fig.savefig(OUT / name); plt.close(fig); print("wrote", name)


def phase(ax, A, lim, ics, T=6.0, color=NAVY, eig_lines=True, density=21, xlabel="$x$", ylabel="$y$",
          ylim=None, title=None, backward=False):
    """Quiver field (normalised arrows coloured by speed) + trajectories + eigen-directions."""
    A = np.asarray(A, float)
    ylim = lim if ylim is None else ylim
    X, Y = np.meshgrid(np.linspace(-lim, lim, density), np.linspace(-ylim, ylim, density))
    U = A[0, 0] * X + A[0, 1] * Y; V = A[1, 0] * X + A[1, 1] * Y
    S = np.hypot(U / lim, V / ylim) + 1e-12
    Lq = 0.75 * 2 / (density - 1)
    ax.quiver(X, Y, U / lim / S * lim * Lq, V / ylim / S * ylim * Lq, np.log(S), cmap="Blues", alpha=0.75,
              angles="xy", scale_units="xy", scale=1, width=0.004, headwidth=3.5, clim=(np.log(S).min() - 1.5, np.log(S).max()))
    for x0 in ics:
        for sgn in ((1, -1) if backward else (1,)):
            tt, y = simulate(sgn * A, x0, (0, T), n=800)
            ax.plot(y[0], y[1], color=color, lw=1.5, alpha=0.9)
            if sgn == 1:
                k = min(80, len(tt) - 1)
                ax.annotate("", xy=(y[0][k + 1], y[1][k + 1]), xytext=(y[0][k], y[1][k]),
                            arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4))
        ax.plot(*x0, "o", color=ORANGE, ms=4, zorder=5)
    w, v = np.linalg.eig(A)
    if eig_lines and np.all(np.isreal(w)):
        for k in range(2):
            d = np.real(v[:, k]); d = d / np.max(np.abs(d / [lim, ylim]))
            ax.plot([-d[0], d[0]], [-d[1], d[1]], "--", color=RED if np.real(w[k]) > 0 else GREEN, lw=1.8,
                    label=f"$\\lambda={np.real(w[k]):.3g}$")
        ax.legend(loc="lower right", fontsize=8.5, framealpha=0.9)
    ax.set_xlim(-lim, lim); ax.set_ylim(-ylim, ylim)
    ax.axhline(0, color=GREY, lw=0.6); ax.axvline(0, color=GREY, lw=0.6)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    if title: ax.set_title(title)


def ring(n, r=1.0, ylim=None):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False) + 0.2
    return [(r * np.cos(q), (ylim or r) * np.sin(q)) for q in a]


# ---------------------------------------------------------------- prerequisites
def single_ode():
    t = np.linspace(0, 3, 300)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for a, c in [(-2, TEAL), (-1, NAVY), (0, GREY), (0.5, RED)]:
        ax[0].plot(t, np.exp(a * t), color=c, label=f"$a={a}$")
    ax[0].set_ylim(0, 3); ax[0].set_title("$x' = ax$, $x(0)=1$:  $x = e^{at}$"); ax[0].legend(); ax[0].set_xlabel("$t$")
    x = 2 + (0 - 2) * np.exp(-2 * t)
    ax[1].plot(t, x, color=ORANGE); ax[1].axhline(2, ls="--", color=GREY)
    ax[1].set_title("$x' = -2x + 4$, $x(0)=0$:  $x = 2(1-e^{-2t})$"); ax[1].set_xlabel("$t$")
    ax[1].text(1.6, 1.75, "steady state $x_{ss} = 2$", color=GREY)
    save(fig, "plot_single_ode.pdf")


def eigen_geometry():
    A = np.array([[2, 1], [1, 2]], float)
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    ang = np.linspace(0, 2 * np.pi, 400)
    C = np.vstack([np.cos(ang), np.sin(ang)]); E = A @ C
    ax.plot(*C, color=GREY, lw=1, ls=":"); ax.plot(*E, color=GREY, lw=1, ls="--")
    for v, col, lab in [((1, 1), GREEN, "eigenvector $(1,1)$: $Av = 3v$"),
                        ((1, -1), TEAL, "eigenvector $(1,-1)$: $Av = 1v$"),
                        ((1, 0), RED, "ordinary vector $(1,0)$: $Av = (2,1)$ turns")]:
        v = np.array(v, float) / np.linalg.norm(v); Av = A @ v
        ax.annotate("", xy=v, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=col, lw=2.2))
        ax.annotate("", xy=Av, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=col, lw=2.2, ls="--", alpha=0.7))
        ax.plot([], [], color=col, label=lab)
    ax.set_aspect("equal"); ax.set_xlim(-3.3, 3.3); ax.set_ylim(-3.3, 3.3)
    ax.legend(loc="lower right", fontsize=8.5); ax.set_title("$A=\\begin{pmatrix}2&1\\\\1&2\\end{pmatrix}$ acting on vectors" if False else "How $A=[[2,1],[1,2]]$ acts on vectors")
    ax.text(-3.1, 2.9, "solid: $v$    dashed: $Av$\ndotted circle maps to dashed ellipse", fontsize=8.5, color=GREY, va="top")
    save(fig, "plot_eigen_geometry.pdf")


# ---------------------------------------------------------------- methods
def w2_elimination():
    t = np.linspace(0, 1.2, 300)
    x = 3 * np.exp(2 * t) - 2 * np.exp(3 * t); y = 3 * np.exp(2 * t) - np.exp(3 * t)
    tn, yn = simulate([[4, -2], [1, 1]], [1, 2], (0, 1.2), n=25)
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.plot(t, x, color=NAVY, label="$x(t)=3e^{2t}-2e^{3t}$"); ax.plot(t, y, color=ORANGE, label="$y(t)=3e^{2t}-e^{3t}$")
    ax.plot(tn, yn[0], "o", color=NAVY, ms=4, mfc="white", label="solve_ivp"); ax.plot(tn, yn[1], "s", color=ORANGE, ms=4, mfc="white")
    ax.set_xlabel("$t$"); ax.legend(); ax.set_title("$x'=4x-2y$, $y'=x+y$, $x(0)=1$, $y(0)=2$")
    save(fig, "plot_w2.pdf")


def distinct_real():
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.8))
    phase(ax[0], [[4, -2], [1, 1]], 3, ring(12, 0.3), T=0.9, title="$A=[[4,-2],[1,1]]$: $\\lambda=2,3$ (unstable node)")
    phase(ax[1], A_MOTOR_SCALED, 3, ring(14, 3.0), T=3, title="scaled motor (homogeneous): $\\lambda=-5,-6$ (stable node)",
          xlabel="$i$", ylabel="$\\omega$")
    save(fig, "plot_distinct_real.pdf")


def complex_case():
    t = np.linspace(0, 4, 500)
    u = np.exp(-2 * t) * (2 * np.cos(2 * t) + np.sin(2 * t)); th = np.exp(-2 * t) * np.sin(2 * t) / 2
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].plot(t, u, color=NAVY, label="$u(t)$ (m/s)"); ax[0].plot(t, np.degrees(th), color=ORANGE, label="$\\theta(t)$ (deg)")
    ax[0].plot(t, 2.236 * np.exp(-2 * t), ":", color=GREY, label="envelope $\\sqrt{5}\\,e^{-2t}$")
    ax[0].set_xlabel("$t$ (s)"); ax[0].legend(); ax[0].set_title("speed-hold drone: gust response")
    phase(ax[1], A_LONG2, 2.4, ring(6, 2.2, 0.3) + [(2, 0)], T=4, ylim=0.3, eig_lines=False,
          xlabel="$u$ (m/s)", ylabel="$\\theta$ (rad)", title="phase plane: stable spiral, $\\lambda=-2\\pm2i$")
    save(fig, "plot_complex.pdf")


def repeated():
    A = alt_A(**ALT)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    t = np.linspace(0, 4, 400)
    ax[0].plot(t, (1 + 2 * t) * np.exp(-2 * t), color=NAVY, label="$z(t)=(1+2t)e^{-2t}$ (m)")
    ax[0].plot(t, -4 * t * np.exp(-2 * t), color=ORANGE, label="$w(t)=-4te^{-2t}$ (m/s)")
    ax[0].axhline(0, color=GREY, lw=0.6); ax[0].legend(); ax[0].set_xlabel("$t$ (s)")
    ax[0].set_title("altitude hold, repeated root $\\lambda=-2$")
    phase(ax[1], A, 2, ring(14, 2.0), T=5, xlabel="$z$ (m)", ylabel="$w$ (m/s)",
          title="improper (degenerate) node: one eigen-direction")
    save(fig, "plot_repeated.pdf")


GALLERY = [("Stable node", [[-3, 0.0], [0.0, -1]], 3.0),
           ("Unstable node", [[2, 1], [1, 2]], 0.4),
           ("Saddle point", [[1, 2], [2, 1]], 0.5),
           ("Stable spiral", [[-0.5, 2], [-2, -0.5]], 5.0),
           ("Unstable spiral", [[0.3, 2], [-2, 0.3]], 3.0),
           ("Centre", [[0, 2], [-2, 0]], 3.2)]


def gallery():
    fig, axs = plt.subplots(2, 3, figsize=(13, 8.6))
    for ax, (name, A, T) in zip(axs.flat, GALLERY):
        A = np.array(A, float); w = np.linalg.eigvals(A)
        ics = ring(12, 0.3 if name in ("Unstable node", "Unstable spiral") else 2.0)
        if name == "Saddle point":
            ics = [(2, -1.7), (-2, 1.7), (1.7, -2), (-1.7, 2), (2, -2.2), (-2, 2.2), (0.3, -0.35), (-0.3, 0.35),
                   (2, -1.9), (-2, 1.9)]
            T = 1.5
        if name == "Centre":
            ics = [(r, 0) for r in (0.5, 1.0, 1.5, 2.0)]
        phase(ax, A, 2.2, ics, T=T, xlabel="$x_1$", ylabel="$x_2$")
        ws = ", ".join(f"{z.real:.3g}" + (f"{z.imag:+.3g}i" if abs(z.imag) > 1e-9 else "") for z in w)
        ax.set_title(f"{name}\n$\\lambda$ = {ws};  tr = {np.trace(A):.3g}, det = {np.linalg.det(A):.3g}", fontsize=10.5)
    fig.tight_layout(); save(fig, "plot_phase_gallery.pdf")


def trace_det():
    fig, ax = plt.subplots(figsize=(8, 5.6))
    T = np.linspace(-6, 6, 400)
    ax.plot(T, T**2 / 4, color=NAVY, lw=2); ax.axhline(0, color="k", lw=1); ax.axvline(0, color="k", lw=1, ymin=0.25)
    ax.fill_between(T, -5, 0, color=RED, alpha=0.08)
    ax.fill_between(T[T < 0], 0, T[T < 0]**2 / 4, color=GREEN, alpha=0.10)
    ax.fill_between(T[T < 0], T[T < 0]**2 / 4, 15, color=TEAL, alpha=0.12)
    ax.fill_between(T[T > 0], 0, T[T > 0]**2 / 4, color=ORANGE, alpha=0.10)
    ax.fill_between(T[T > 0], T[T > 0]**2 / 4, 15, color=PURPLE, alpha=0.10)
    for x, y, s, c in [(0, -2.5, "SADDLES  (det < 0)", RED), (-4.9, 1.7, "stable\nnodes", GREEN),
                       (-3.0, 11.5, "stable spirals", TEAL), (3.9, 1.7, "unstable\nnodes", ORANGE),
                       (1.6, 11.5, "unstable spirals", PURPLE), (0.15, 12.5, "centres\n(tr = 0)", GREY)]:
        ax.text(x, y, s, color=c, fontsize=11, fontweight="bold", ha="left" if x >= 0 else "center")
    ax.text(-5.85, 13.2, "parabola $\\Delta = \\tau^2/4$\n(repeated roots)", color=NAVY, fontsize=10)
    pts = [("speed hold", -4, 8), ("altitude", -4, 4), ("sign error", -4, -2),
           ("lateral", -5.3, 6.405), ("Ex. 3.1", 5, 6), ("scaled motor (A/3)", -11 / 3, 30 / 9)]
    for lab, x, y in pts:
        ax.plot(x, y, "o", color=ORANGE, mec="k", ms=7, zorder=5)
        ax.annotate(lab, (x, y), xytext=(6, 4), textcoords="offset points", fontsize=8.5)
    ax.set_xlim(-6, 6); ax.set_ylim(-5, 15); ax.set_xlabel("trace  $\\tau = a+d$"); ax.set_ylabel("determinant  $\\Delta = ad-bc$")
    ax.set_title("Trace--determinant plane: one picture classifies every $2\\times2$ system")
    save(fig, "plot_trace_det.pdf")


# ---------------------------------------------------------------- applications
def motor():
    A, B = motor_AB(**MOTOR); V = MOTOR["V"]
    tau = lambda t: 0.02 if t >= 0.3 else 0.0
    t, y = simulate(A, [0, 0], (0, 0.6), B=B, u=lambda s: [V, tau(s)], n=6001, method="LSODA")
    fig, ax = plt.subplots(2, 1, figsize=(9, 6.2), sharex=True)
    ax[0].plot(t * 1000, y[0], color=RED); ax[0].set_ylabel("current $i$ (A)")
    ax[0].axvline(300, ls=":", color=GREY); ax[0].text(305, 30, "load torque 0.02 N m\napplied at 300 ms", color=GREY, fontsize=9)
    k = y[0][:3000].argmax(); ax[0].annotate(f"inrush peak {y[0][k]:.1f} A at {t[k]*1000:.1f} ms", (t[k] * 1000, y[0][k]),
                                             xytext=(70, -25), textcoords="offset points", arrowprops=dict(arrowstyle="->"))
    ax[1].plot(t * 1000, y[1] * 60 / (2 * np.pi), color=NAVY); ax[1].set_ylabel("speed (rpm)")
    ax[1].axhline(10392, ls="--", color=GREY, lw=1); ax[1].text(380, 10600, "no-load 10 392 rpm", color=GREY, fontsize=9)
    ax[1].set_xlabel("time (ms)")
    ax[0].set_title("Drone motor start-up at 11.1 V (illustrative 2212-class parameters), then a load step")
    save(fig, "plot_motor_response.pdf")
    # phase plane in deviation variables, scaled
    fig, ax = plt.subplots(figsize=(6.6, 5.2))
    xs = -np.linalg.solve(A, B @ np.array([V, 0]))
    I, W = np.meshgrid(np.linspace(-5, 55, 23), np.linspace(-100, 1200, 23))
    dI = A[0, 0] * (I - xs[0]) + A[0, 1] * (W - xs[1]); dW = A[1, 0] * (I - xs[0]) + A[1, 1] * (W - xs[1])
    S = np.hypot(dI / 60, dW / 1300) + 1e-12
    ax.quiver(I, W, dI / 60 / S, dW / 1300 / S, np.log(S), cmap="Blues", alpha=0.7, width=0.004)
    for x0 in [(0, 0), (40, 0), (0, 600), (50, 1150), (10, 1150), (0, 1150), (50, 300)]:
        tt, yy = simulate(A, x0, (0, 0.4), B=B, u=lambda s: [V, 0], n=4000, method="LSODA")
        ax.plot(yy[0], yy[1], color=NAVY, lw=1.6); ax.plot(*x0, "o", color=ORANGE, ms=5)
    ax.plot(*xs, "*", color=RED, ms=15, label=f"equilibrium ({xs[0]:.2f} A, {xs[1]:.0f} rad/s)")
    ax.set_xlabel("current $i$ (A)"); ax.set_ylabel("speed $\\omega$ (rad/s)"); ax.legend(loc="center right")
    ax.set_xlim(-5, 55); ax.set_ylim(-100, 1200); ax.set_title("Motor phase plane: fast current, slow speed")
    save(fig, "plot_motor_phase.pdf")


def motor_scaled():
    t = np.linspace(0, 1.5, 400)
    i = 1 / 3 + 8 * np.exp(-5 * t) - 25 / 3 * np.exp(-6 * t); w = 4 / 3 - 8 * np.exp(-5 * t) + 20 / 3 * np.exp(-6 * t)
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.plot(t, i, color=RED, label="$i(t)=\\frac{1}{3}+8e^{-5t}-\\frac{25}{3}e^{-6t}$")
    ax.plot(t, w, color=NAVY, label="$\\omega(t)=\\frac{4}{3}-8e^{-5t}+\\frac{20}{3}e^{-6t}$")
    ax.axhline(1 / 3, ls=":", color=RED); ax.axhline(4 / 3, ls=":", color=NAVY)
    ax.set_xlabel("$t$ (scaled time)"); ax.legend(); ax.set_title("Scaled motor switched on from rest")
    save(fig, "plot_motor_scaled.pdf")


def long2():
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    phase(ax[0], A_LONG2, 3, ring(10, 2.8, 0.3), T=4, ylim=0.3, eig_lines=False,
          xlabel="$u$ (m/s)", ylabel="$\\theta$ (rad)", title="correct gain $+0.5$: stable spiral")
    phase(ax[1], A_LONG2_SIGNERR, 3, [(2.5, -0.2), (-2.5, 0.2), (2.5, -0.3), (-2.5, 0.3), (1, -0.3), (-1, 0.3),
                                      (2.8, -0.25), (-2.8, 0.25), (0.3, 0.02), (-0.3, -0.02)],
          T=3, ylim=0.3, xlabel="$u$ (m/s)", ylabel="$\\theta$ (rad)", title="sign error $-0.5$: saddle (diverges)")
    save(fig, "plot_long2.pdf")


def long3():
    A = long3_A(**LONG3)
    t, y = simulate(A, [3, 0, 0], (0, 6), n=1200)
    t0, y0 = simulate(long3_A(-0.3, 6, 0.7, 0.0), [3, 0, 0], (0, 6), n=1200)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    ax[0].plot(t, y[0], color=NAVY, label="with speed feedback"); ax[0].plot(t0, y0[0], "--", color=GREY, label="attitude hold only")
    ax[0].set_title("forward speed $u$ (m/s)"); ax[0].legend()
    ax[1].plot(t, np.degrees(y[1]), color=ORANGE); ax[1].plot(t0, np.degrees(y0[1]), "--", color=GREY); ax[1].set_title("pitch $\\theta$ (deg)")
    ax[2].plot(t, np.degrees(y[2]), color=TEAL); ax[2].plot(t0, np.degrees(y0[2]), "--", color=GREY); ax[2].set_title("pitch rate $q$ (deg/s)")
    for a in ax: a.set_xlabel("$t$ (s)"); a.axhline(0, color=GREY, lw=0.6)
    fig.suptitle("Longitudinal 3-state model: 3 m/s headwind gust, $u(0)=3$", y=1.03)
    save(fig, "plot_long3.pdf")


def lateral():
    A = lat_A(**LAT)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    t, y = simulate(A, [2, 0], (0, 4), n=600)
    ax[0].plot(t, y[0], color=NAVY, label="sway $v$ (m/s)"); ax[0].plot(t, np.degrees(y[1]) / 10, color=ORANGE, label="roll $\\phi$ (deg/10)")
    ax[0].legend(); ax[0].set_xlabel("$t$ (s)"); ax[0].set_title("Lateral: sideways gust $v(0)=2$ m/s"); ax[0].axhline(0, color=GREY, lw=0.6)
    phase(ax[1], A, 2.5, ring(14, 2.5, 0.8), T=5, ylim=0.8, xlabel="$v$ (m/s)", ylabel="$\\phi$ (rad)",
          title="stable node, $\\lambda=-1.86, -3.44$")
    save(fig, "plot_lateral.pdf")


def altitude_family():
    fig, ax = plt.subplots(figsize=(8, 3.8))
    t = np.linspace(0, 5, 500)
    for kd, c in [(2.0, RED), (6.0, NAVY), (12.0, PURPLE)]:
        _, y = simulate(alt_A(1.5, 6.0, kd), [1, 0], (0, 5), n=500)
        lam = np.linalg.eigvals(alt_A(1.5, 6.0, kd))
        ax.plot(t, y[0], color=c, label=f"$k_d$ = {kd:g}:  $\\lambda$ = " + ", ".join(f"{z.real:.2f}{z.imag:+.2f}i" if abs(z.imag) > 1e-9 else f"{z.real:.2f}" for z in lam))
    ax.axhline(0, color=GREY, lw=0.6); ax.legend(); ax.set_xlabel("$t$ (s)"); ax.set_ylabel("altitude error $z$ (m)")
    ax.set_title("Altitude hold ($m=1.5$ kg, $k_p=6$): changing $k_d$ moves the eigenvalues")
    save(fig, "plot_altitude_family.pdf")


def forced():
    A = alt_A(**ALT)
    t, y = simulate(A, [0.5, 0], (0, 10), B=np.array([[0.0], [1.0]]), u=lambda s: [np.cos(2 * s)], n=1000)
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    ax.plot(t, y[0], color=NAVY, label="full solution $z(t)$")
    ax.plot(t, np.sin(2 * t) / 8, "--", color=ORANGE, label="particular $z_p=\\frac{1}{8}\\sin 2t$")
    ax.plot(t, y[0] - np.sin(2 * t) / 8, ":", color=GREY, label="transient $z-z_p$ (decays)")
    ax.legend(); ax.set_xlabel("$t$ (s)"); ax.set_ylabel("$z$ (m)")
    ax.set_title("Altitude hold with periodic gust $\\cos 2t$, $z(0)=0.5$")
    save(fig, "plot_forced.pdf")


def expm_check():
    A = np.array([[0, 1], [-2, -3]], float)
    t = np.linspace(0, 5, 101); x0 = np.array([1.0, 0.0])
    xa = np.array([expm(A * s) @ x0 for s in t]).T
    xe = np.vstack([2 * np.exp(-t) - np.exp(-2 * t), -2 * np.exp(-t) + 2 * np.exp(-2 * t)])
    _, xn = simulate(A, x0, (0, 5), n=101)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(t, xe[0], color=NAVY, label="$x_1$ exact"); ax[0].plot(t, xe[1], color=ORANGE, label="$x_2$ exact")
    ax[0].plot(t[::5], xa[0][::5], "o", mfc="white", color=NAVY, label="expm"); ax[0].plot(t[::5], xn[1][::5], "s", mfc="white", color=ORANGE, label="solve_ivp")
    ax[0].legend(); ax[0].set_xlabel("$t$"); ax[0].set_title("$X(t)=e^{At}X_0$, $A=[[0,1],[-2,-3]]$")
    ax[1].semilogy(t[1:], np.abs(xa - xe).max(0)[1:] + 1e-18, color=TEAL, label="|expm - exact|")
    ax[1].semilogy(t[1:], np.abs(xn - xe).max(0)[1:] + 1e-18, color=RED, label="|solve_ivp - exact|")
    ax[1].legend(); ax[1].set_xlabel("$t$"); ax[1].set_title("absolute error (log scale)")
    save(fig, "plot_expm_check.pdf")


if __name__ == "__main__":
    for f in (single_ode, eigen_geometry, w2_elimination, distinct_real, complex_case, repeated, gallery,
              trace_det, motor, motor_scaled, long2, long3, lateral, altitude_family, forced, expm_check):
        f()
