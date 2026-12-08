"""All data plots for Practical 6 (vector PDF, except the 3D surfaces which are rasterised).
python3 make_plots.py ../figures"""
import sys
from pathlib import Path
import numpy as np
from style import *
from p6lib import *
from matplotlib import cm as mcm

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "../figures"); OUT.mkdir(exist_ok=True, parents=True)
CMAP = "inferno"


def save(fig, name):
    fig.savefig(OUT / name); plt.close(fig); print("wrote", name)


def snapcolors(n):
    return plt.cm.inferno(np.linspace(0.15, 0.85, n))


# ---------------------------------------------------------------- prerequisites
def taylor_fd():
    f, d1, d2, x0 = np.sin, np.cos(1.0), -np.sin(1.0), 1.0
    h = np.logspace(-5, -0.3, 60)
    fwd = np.abs((f(x0 + h) - f(x0)) / h - d1)
    bwd = np.abs((f(x0) - f(x0 - h)) / h - d1)
    cen = np.abs((f(x0 + h) - f(x0 - h)) / (2 * h) - d1)
    sec = np.abs((f(x0 + h) - 2 * f(x0) + f(x0 - h)) / h ** 2 - d2)
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
    x = np.linspace(0.3, 1.7, 200); hh = 0.45
    ax[0].plot(x, f(x), color=NAVY, label="$f(x)=\\sin x$")
    for (xa, xb, c, lab) in [(x0, x0 + hh, ORANGE, "forward"), (x0 - hh, x0, GREEN, "backward"), (x0 - hh, x0 + hh, RED, "central")]:
        s = (f(xb) - f(xa)) / (xb - xa)
        ax[0].plot([xa - 0.15, xb + 0.15], [f(xa) - 0.15 * s, f(xb) + 0.15 * s], color=c, lw=1.6, label=f"{lab} secant")
        ax[0].plot([xa, xb], [f(xa), f(xb)], "o", color=c, ms=4)
    ax[0].plot(x, f(x0) + d1 * (x - x0), "--", color=GREY, lw=1.4, label="true tangent")
    ax[0].plot([x0], [f(x0)], "o", color=NAVY, ms=6); ax[0].set_xlabel("$x$"); ax[0].legend(fontsize=8.5, loc="lower right")
    ax[0].set_title("Secant slopes approximate $f'(1)$ ($h = 0.45$)")
    ax[1].loglog(h, fwd, color=ORANGE, label="forward  $O(h)$")
    ax[1].loglog(h, bwd, color=GREEN, ls="--", label="backward  $O(h)$")
    ax[1].loglog(h, cen, color=RED, label="central  $O(h^2)$")
    ax[1].loglog(h, sec, color=PURPLE, label="2nd-derivative central  $O(h^2)$")
    ax[1].loglog(h, 0.5 * h, ":", color=GREY, lw=1); ax[1].loglog(h, 0.15 * h ** 2, ":", color=GREY, lw=1)
    ax[1].set_xlabel("step $h$"); ax[1].set_ylabel("absolute error"); ax[1].legend(fontsize=8.5)
    ax[1].set_title("Error vs step size at $x = 1$"); ax[1].set_ylim(1e-12, 1)
    save(fig, "plot_taylor_fd.pdf")


def fourier_law():
    """Steady 1D conduction: linear profile, heat flux for several materials."""
    L = 0.2; x = np.linspace(0, L, 100)
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.6))
    ax[0].plot(1000 * x, 85 - 60 * x / L, color=RED)
    ax[0].fill_between(1000 * x, 25, 85 - 60 * x / L, color=ORANGE, alpha=0.12)
    for xm in (40, 100, 160):
        ax[0].annotate("", xy=(xm + 25, 89 - 60 * xm / 200 - 12), xytext=(xm, 89 - 60 * xm / 200 - 12),
                       arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2))
    ax[0].text(100, 74, "$q=-k\\,\\dfrac{dT}{dx}=k\\,\\dfrac{60\\ \\mathrm{K}}{0.2\\ \\mathrm{m}}$", color=NAVY, fontsize=11)
    ax[0].set_xlabel("$x$ [mm]"); ax[0].set_ylabel("$T$ [°C]"); ax[0].set_title("Steady conduction: straight-line profile")
    names = list(MATERIALS)
    q = [MATERIALS[n]["k"] * 60 / 0.2 for n in names]
    al = [diffusivity(**MATERIALS[n]) for n in names]
    short = ["Al 6061", "CFRP", "Cu", "SS 304", "G10"]
    ax[1].barh(short, np.array(q) / 1000, color=[SKY, GREY, ORANGE, PURPLE, GREEN])
    for i, (qq, a) in enumerate(zip(q, al)):
        ax[1].text(qq / 1000 * 1.05 + 0.3, i, f"$\\alpha$={a:.2e}", va="center", fontsize=8.5)
    ax[1].set_xlabel("heat flux $q$ [kW/m$^2$] for $\\Delta T = 60$ K over 0.2 m"); ax[1].set_xlim(0, 175)
    ax[1].set_title("Fourier's law for different arm materials"); ax[1].invert_yaxis()
    save(fig, "plot_fourier_law.pdf")


# ---------------------------------------------------------------- theory
def modes():
    L = 0.2; a = ALPHA_AL; x = np.linspace(0, L, 300); t = np.linspace(0, 120, 300)
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.6))
    for n, c in zip((1, 2, 3, 5), (NAVY, TEAL, ORANGE, RED)):
        ax[0].plot(1000 * x, np.sin(n * np.pi * x / L), color=c, label=f"$n={n}$")
        lam = a * (n * np.pi / L) ** 2
        ax[1].semilogy(t, np.exp(-lam * t), color=c, label=f"$n={n}$: $\\tau_n$ = {1/lam:.1f} s")
    ax[0].set_xlabel("$x$ [mm]"); ax[0].set_title("Spatial modes $\\sin(n\\pi x/L)$"); ax[0].legend(fontsize=8.5, ncol=2)
    ax[1].set_xlabel("$t$ [s]"); ax[1].set_title("Decay factor $e^{-\\alpha (n\\pi/L)^2 t}$ (aluminium, $L$ = 200 mm)")
    ax[1].set_ylim(1e-6, 1.5); ax[1].legend(fontsize=8.5)
    save(fig, "plot_modes.pdf")


def steady_states():
    L = 0.2; x = np.linspace(0, L, 200)
    _, m2, _, _ = tube_fin(**ARM_TUBE); m = np.sqrt(m2)
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.plot(1000 * x, 85 - 60 * x / L, color=NAVY, label="Dirichlet–Dirichlet: $u(L)=25$ (straight line)")
    ax.plot(1000 * x, np.full_like(x, 85.0), color=PURPLE, ls="--", label="Dirichlet–Neumann: insulated hub (uniform)")
    ax.plot(1000 * x, 25 + 60 * np.sinh(m * (L - x)) / np.sinh(m * L), color=ORANGE,
            label=f"with side convection, $mL$ = {m*L:.2f} (sinh profile)")
    ax.set_xlabel("$x$ [mm]"); ax.set_ylabel("steady $u(x)$ [°C]"); ax.set_ylim(15, 95); ax.legend(fontsize=8.8, loc="lower left")
    ax.set_title("Steady states of the motor arm for three boundary/loss models")
    save(fig, "plot_steady_states.pdf")


# ---------------------------------------------------------------- hand calculation
def hand5():
    r = 0.25; u = np.array([85, 25, 25, 25, 25.0])
    U = ftcs(u, r, 3, left=("D", 85.0), right=("D", 25.0))
    x = np.arange(5) * 50
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    w = 8
    for n, c in zip(range(4), snapcolors(4)):
        ax.bar(x + (n - 1.5) * w, U[n] - 20, w, bottom=20, color=c, label=f"$n={n}$  ($t$ = {9.05*n:.1f} s)")
    for i in range(5):
        for n in range(4):
            if i in (1, 2, 3):
                ax.text(x[i] + (n - 1.5) * w, U[n][i] + 1.2, f"{U[n][i]:.2f}".rstrip("0").rstrip("."), ha="center", fontsize=7, rotation=90)
    xe = np.linspace(0, 200, 200)
    ax.plot(xe, arm_exact(xe / 1000, 3 * 9.0538, **ARM), color=GREY, ls="--", lw=1.4, label="exact, $t$ = 27.2 s")
    ax.set_xticks(x); ax.set_xticklabels([f"$u_{i}$\n{xx} mm" for i, xx in enumerate(x)])
    ax.set_ylabel("$u_i^n$ [°C]"); ax.set_ylim(20, 92); ax.legend(fontsize=8.3, loc="upper right")
    ax.set_title("Worked Example W1: 5-node grid, $r = 0.25$, three FTCS steps")
    save(fig, "plot_hand5.pdf")


# ---------------------------------------------------------------- the arm (application 1)
def arm_plots():
    x, t, U, dt = simulate_arm(t_end=600.0, store_dt=dt_store())
    snaps = [0, 10, 30, 60, 120, 300, 600]
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    xe = np.linspace(0, 0.2, 300)
    for c, s in zip(snapcolors(len(snaps)), snaps):
        k = np.argmin(np.abs(t - s))
        ax.plot(1000 * x, U[k], "o", ms=3.2, color=c, mfc="white", mew=1.2)
        if s > 0:
            ax.plot(1000 * xe, arm_exact(xe, s, **ARM), color=c, lw=1.8, label=f"$t$ = {s} s")
    ax.plot([], [], "o", color=GREY, mfc="white", label="FTCS nodes")
    ax.set_xlabel("distance from motor $x$ [mm]"); ax.set_ylabel("$T(x,t)$ [°C]")
    ax.set_title(f"Aluminium arm: FTCS ($N$ = 41, $r$ = 0.4, $\\Delta t$ = {dt:.3f} s) vs exact series")
    ax.legend(ncol=2, fontsize=8.8); ax.set_ylim(20, 90)
    save(fig, "plot_arm_profiles.pdf")
    # heatmap
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    tt = t[t <= 400]; UU = U[: len(tt)]
    cs = ax.contourf(1000 * x, tt, UU, levels=np.linspace(25, 85, 25), cmap=CMAP)
    cl = ax.contour(1000 * x, tt, UU, levels=[30, 40, 50, 60, 70, 80], colors="white", linewidths=0.8)
    ax.clabel(cl, fmt="%d °C", fontsize=8)
    fig.colorbar(cs, ax=ax, label="$T$ [°C]", ticks=np.arange(25, 86, 10))
    ax.set_xlabel("$x$ [mm]"); ax.set_ylabel("time $t$ [s]"); ax.set_title("Space–time map of the arm temperature (isotherms in white)")
    save(fig, "plot_arm_heatmap.pdf")
    # surface
    fig = plt.figure(figsize=(8.0, 5.4)); ax = fig.add_subplot(projection="3d")
    sel = t <= 300; XX, TT = np.meshgrid(1000 * x, t[sel])
    ax.plot_surface(XX, TT, U[sel], cmap=CMAP, rstride=4, cstride=1, linewidth=0, antialiased=True, rasterized=True)
    ax.set_xlabel("$x$ [mm]", labelpad=6); ax.set_ylabel("$t$ [s]", labelpad=6); ax.set_zlabel("$T$ [°C]", labelpad=4)
    ax.view_init(elev=27, azim=-58); ax.set_title("Surface $T(x,t)$ of the aluminium arm", pad=-4)
    fig.savefig(OUT / "plot_arm_surface.pdf", dpi=250); plt.close(fig); print("wrote plot_arm_surface.pdf")
    # monitor points
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    for xm, c in zip((0.025, 0.05, 0.10, 0.15), (RED, ORANGE, PURPLE, NAVY)):
        i = int(round(xm / 0.005))
        ax.plot(t, U[:, i], color=c, label=f"$x$ = {xm*1000:.0f} mm (steady {85-300*xm:.0f} °C)")
        ax.axhline(85 - 300 * xm, color=c, ls=":", lw=1)
    ax.set_xlabel("$t$ [s]"); ax.set_ylabel("$T$ [°C]"); ax.set_xlim(0, 400); ax.legend(fontsize=8.5)
    ax.set_title("Temperature history at four points on the arm")
    save(fig, "plot_arm_history.pdf")


def dt_store():
    return 1.0


def instability():
    L = 0.2; N = 21; x = np.linspace(0, L, N)
    u0 = np.full(N, 25.0); u0[0] = 85.0
    fig, axs = plt.subplots(2, 2, figsize=(10.5, 6.6))
    t_target = 20.0
    for ax, r in zip(axs.ravel()[:3], (0.45, 0.50, 0.60)):
        dt = r * (x[1] - x[0]) ** 2 / ALPHA_AL
        n = int(round(t_target / dt))
        U = ftcs(u0, r, n, left=("D", 85.0), right=("D", 25.0))
        for c, k in zip(snapcolors(4), np.linspace(n // 4, n, 4).astype(int)):
            ax.plot(1000 * x, U[k], "o-", ms=3, color=c, lw=1.4, label=f"step {k} ($t$ = {k*dt:.1f} s)")
        ax.plot(1000 * x, arm_exact(x, n * dt, **ARM), "--", color=GREY, lw=1.2, label="exact")
        ax.set_title(f"$r$ = {r:.2f}" + ("  (stable)" if r < 0.5 else ("  (limit)" if r == 0.5 else "  (UNSTABLE)")),
                     color=GREEN if r <= 0.5 else RED)
        ax.set_xlabel("$x$ [mm]"); ax.set_ylabel("$u$ [°C]"); ax.legend(fontsize=7.3, loc="upper right")
        if r > 0.5:
            ax.set_ylim(-150, 250)
    ax = axs[1, 1]
    for r, c in zip((0.40, 0.50, 0.51, 0.55, 0.60, 1.0), (GREEN, TEAL, ORANGE, RED, PURPLE, "k")):
        U = ftcs(u0, r, 200, left=("D", 85.0), right=("D", 25.0))
        dev = np.max(np.abs(U - (85 - 60 * x / L)), axis=1)
        ax.semilogy(np.arange(U.shape[0]), dev, color=c, label=f"$r$ = {r}")
    ax.set_xlabel("time step $n$"); ax.set_ylabel("$\\max_i|u_i^n - u_{ss}|$"); ax.set_ylim(1e-3, 1e12)
    ax.set_title("Growth or decay of the deviation"); ax.legend(fontsize=7.8, ncol=2)
    fig.suptitle("FTCS on the arm ($N$ = 21, $\\Delta x$ = 10 mm): crossing $r = 1/2$", fontsize=12.5, color=NAVY)
    fig.tight_layout()
    save(fig, "plot_instability.pdf")
    # a classic "checkerboard" blow-up picture as a space-time map
    r = 0.6; n = 40
    U = ftcs(u0, r, n, left=("D", 85.0), right=("D", 25.0))
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    im = ax.imshow(np.clip(U, -100, 200), aspect="auto", origin="lower", cmap="RdBu_r", vmin=-100, vmax=200,
                   extent=[0, 200, -0.5, n + 0.5])
    fig.colorbar(im, ax=ax, label="$u$ [°C] (clipped)")
    ax.set_xlabel("$x$ [mm]"); ax.set_ylabel("step $n$"); ax.set_title("$r = 0.6$: the saw-tooth (checkerboard) mode grows by $|G|=1.4$ per step")
    save(fig, "plot_checkerboard.pdf")


def amplification_plot():
    th = np.linspace(0, np.pi, 300)
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
    for r, c in zip((0.25, 0.5, 0.6, 1.0), (GREEN, TEAL, RED, PURPLE)):
        ax[0].plot(th, amplification(th, r, 0.0), color=c, label=f"FTCS $r$ = {r}")
    ax[0].axhspan(-1, 1, color=GREEN, alpha=0.06); ax[0].axhline(-1, color=RED, ls="--", lw=1)
    ax[0].set_ylim(-3.2, 1.2); ax[0].set_xlabel("$\\theta = k\\Delta x$"); ax[0].set_ylabel("$G(\\theta)$")
    ax[0].set_title("FTCS: $G = 1 - 4r\\sin^2(\\theta/2)$"); ax[0].legend(fontsize=8.5)
    ax[0].set_xticks([0, np.pi / 2, np.pi]); ax[0].set_xticklabels(["0", "$\\pi/2$", "$\\pi$"])
    r = 2.0
    ax[1].plot(th, amplification(th, r, 1.0), color=NAVY, label="BTCS")
    ax[1].plot(th, amplification(th, r, 0.5), color=ORANGE, label="Crank–Nicolson")
    ax[1].plot(th, amplification(th, r, 0.0), color=RED, ls=":", label="FTCS")
    ax[1].plot(th, np.exp(-r * th ** 2), color=GREY, ls="--", label="exact $e^{-r\\theta^2}$")
    ax[1].axhline(-1, color=RED, ls="--", lw=1); ax[1].set_ylim(-3.2, 1.2)
    ax[1].set_xlabel("$\\theta = k\\Delta x$"); ax[1].set_title(f"Implicit schemes at $r$ = {r}: $|G| \\leq 1$ always")
    ax[1].legend(fontsize=8.5); ax[1].set_xticks([0, np.pi / 2, np.pi]); ax[1].set_xticklabels(["0", "$\\pi/2$", "$\\pi$"])
    save(fig, "plot_amplification.pdf")


def convergence():
    L = 0.2; t_end = 30.0
    Ns = np.array([11, 21, 41, 81, 161])
    res = {}
    for lab, r, th in [("FTCS $r=0.4$", 0.4, 0.0), ("FTCS $r=1/6$", 1 / 6, 0.0)]:
        e = []
        for N in Ns:
            x = np.linspace(0, L, N); dx = x[1] - x[0]; dt = r * dx ** 2 / ALPHA_AL
            n = int(round(t_end / dt)); dt = t_end / n; rr = ALPHA_AL * dt / dx ** 2
            u0 = np.full(N, 25.0); u0[0] = 85.0
            U = ftcs(u0, rr, n, left=("D", 85.0), right=("D", 25.0))
            e.append(np.max(np.abs(U[-1] - arm_exact(x, t_end, **ARM))))
        res[lab] = np.array(e)
    for lab, th in [("BTCS $\\Delta t \\propto \\Delta x$", 1.0), ("Crank–Nicolson $\\Delta t \\propto \\Delta x$", 0.5)]:
        e = []
        for N in Ns:
            x = np.linspace(0, L, N); dx = x[1] - x[0]; n = int((N - 1) * 1.5); dt = t_end / n
            rr = ALPHA_AL * dt / dx ** 2
            u0 = np.full(N, 25.0)
            U = theta_scheme(u0, rr, n, th, 85.0, 25.0)
            e.append(np.max(np.abs(U[-1] - arm_exact(x, t_end, **ARM))))
        res[lab] = np.array(e)
    dxs = 1000 * L / (Ns - 1)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for (lab, e), c, mk in zip(res.items(), (NAVY, GREEN, PURPLE, ORANGE), "osD^"):
        p = np.polyfit(np.log(dxs[1:]), np.log(e[1:]), 1)[0]
        ax.loglog(dxs, e, mk + "-", color=c, label=f"{lab}: slope {p:.2f}")
    ax.loglog(dxs, 0.02 * dxs ** 2, ":", color=GREY, label="reference slope 2")
    ax.set_xlabel("$\\Delta x$ [mm]"); ax.set_ylabel("max error at $t$ = 30 s [K]"); ax.legend(fontsize=8.5)
    ax.set_title("Grid-convergence study against the exact series")
    save(fig, "plot_convergence.pdf")
    return res, dxs


def schemes():
    L = 0.2; N = 41; x = np.linspace(0, L, N); dx = x[1] - x[0]
    t_end = 60.0
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9))
    xe = np.linspace(0, L, 300)
    for a, (r, title) in zip(ax, [(0.4, "small step"), (5.0, "large step")]):
        dt = r * dx ** 2 / ALPHA_AL; n = max(1, int(round(t_end / dt)))
        u0 = np.full(N, 25.0)
        for th, c, lab, mk in [(1.0, NAVY, "BTCS", "s"), (0.5, ORANGE, "Crank–Nicolson", "o")]:
            U = theta_scheme(u0, r, n, th, 85.0, 25.0)
            a.plot(1000 * x, U[-1], mk, ms=3.5, color=c, mfc="white", label=lab)
        if r <= 0.5:
            u1 = u0.copy(); u1[0] = 85
            U = ftcs(u1, r, n, left=("D", 85.0), right=("D", 25.0)); a.plot(1000 * x, U[-1], "^", ms=3.5, color=GREEN, label="FTCS")
        a.plot(1000 * xe, arm_exact(xe, t_end, **ARM), color=GREY, lw=1.6, label="exact")
        a.set_title(f"$t$ = 60 s, $r$ = {r} ({n} steps of {dt:.2f} s): {title}")
        a.set_xlabel("$x$ [mm]"); a.set_ylabel("$u$ [°C]"); a.legend(fontsize=8.5)
    save(fig, "plot_schemes.pdf")
    # Crank-Nicolson's oscillation for very large r at early time
    fig, ax = plt.subplots(figsize=(7.4, 3.5))
    r = 40.0; dt = r * dx ** 2 / ALPHA_AL
    u0 = np.full(N, 25.0)
    for th, c, lab in [(1.0, NAVY, "BTCS"), (0.5, ORANGE, "Crank–Nicolson")]:
        U = theta_scheme(u0, r, 1, th, 85.0, 25.0)
        ax.plot(1000 * x, U[-1], "o-", ms=3, color=c, lw=1.3, label=f"{lab}, one step")
    ax.plot(1000 * xe, arm_exact(xe, dt, **ARM), color=GREY, lw=1.6, label="exact")
    ax.set_title(f"One huge step ($r$ = {r:.0f}, $\\Delta t$ = {dt:.1f} s): CN is stable but oscillates")
    ax.set_xlabel("$x$ [mm]"); ax.set_ylabel("$u$ [°C]"); ax.legend(fontsize=8.5)
    save(fig, "plot_cn_oscillation.pdf")


def materials():
    L = 0.2; t = np.linspace(0, 1800, 600)
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
    lab = {"Aluminium 6061-T6": ("Al 6061", SKY), "Carbon-fibre laminate (axial)": ("CFRP", GREY), "Copper": ("Cu", ORANGE),
           "Stainless steel 304": ("SS 304", PURPLE)}
    for name, (s, c) in lab.items():
        a = diffusivity(**MATERIALS[name])
        ax[0].plot(t / 60, arm_exact(0.1, t, alpha=a), color=c, label=f"{s}: $\\alpha$ = {a:.2e}")
        xx = np.linspace(0, L, 200)
        ax[1].plot(1000 * xx, arm_exact(xx, 120.0, alpha=a), color=c, label=s)
    ax[0].axhline(55, color=GREY, ls=":", lw=1)
    ax[0].set_xlabel("$t$ [min]"); ax[0].set_ylabel("mid-arm $T(L/2,t)$ [°C]"); ax[0].legend(fontsize=8.3)
    ax[0].set_title("Mid-arm temperature: material matters")
    ax[1].set_xlabel("$x$ [mm]"); ax[1].set_ylabel("$T$ [°C]"); ax[1].legend(fontsize=8.5)
    ax[1].set_title("Profiles at $t$ = 120 s")
    save(fig, "plot_materials.pdf")


def arm_convection():
    beta, m2, Ac, P = tube_fin(**ARM_TUBE); m = np.sqrt(m2)
    L = 0.2; N = 41; r = 0.4; x = np.linspace(0, L, N); dx = x[1] - x[0]; dt = r * dx ** 2 / ALPHA_AL
    u0 = np.full(N, 25.0); u0[0] = 85.0
    n = int(round(600 / dt))
    every = int(round(1 / dt))
    U0 = ftcs(u0, r, n, left=("D", 85.0), right=("D", 25.0), store_every=every)
    U1 = ftcs(u0, r, n, left=("D", 85.0), right=("D", 25.0), beta_dt=beta * dt, u_inf=25.0, store_every=every)
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    xe = np.linspace(0, L, 300)
    for s, c in zip((30, 120, 600), snapcolors(3)):
        k = min(int(round(s / (every * dt))), U0.shape[0] - 1)
        ax.plot(1000 * x, U0[k], color=c, ls="--", lw=1.4)
        ax.plot(1000 * x, U1[k], color=c, lw=2.0, label=f"$t$ = {s} s")
    ax.plot(1000 * xe, 25 + 60 * np.sinh(m * (L - xe)) / np.sinh(m * L), ":", color="k", lw=1.5, label="steady fin solution")
    ax.plot([], [], "--", color=GREY, label="no convection (dashed)")
    ax.set_xlabel("$x$ [mm]"); ax.set_ylabel("$T$ [°C]"); ax.legend(fontsize=8.5)
    ax.set_title(f"Arm with prop-wash cooling ($h$ = 40 W/m$^2$K, $\\beta$ = {beta:.4f} s$^{{-1}}$, $mL$ = {m*L:.2f})")
    save(fig, "plot_arm_convection.pdf")


# ---------------------------------------------------------------- heatsink strip (application 2)
def heatsink():
    beta, m2 = fin_beta(**SINK); m = np.sqrt(m2); L = SINK["L"]
    N = 49; x = np.linspace(0, L, N); dx = x[1] - x[0]; r = 0.45; dt = r * dx ** 2 / ALPHA_AL
    u0 = np.full(N, 25.0); u0[0] = 55.0
    every = max(1, int(round(0.5 / dt))); n = int(round(300 / dt))
    U = ftcs(u0, r, n, left=("D", 55.0), right=("N", 0.0), beta_dt=beta * dt, u_inf=25.0, store_every=every)
    t = np.arange(U.shape[0]) * every * dt
    xe = np.linspace(0, L, 300); ss = 25 + 30 * np.cosh(m * (L - xe)) / np.cosh(m * L)
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9))
    for s, c in zip((5, 15, 30, 60, 120, 300), snapcolors(6)):
        k = np.argmin(np.abs(t - s)); ax[0].plot(1000 * x, U[k], color=c, label=f"$t$ = {s} s")
    ax[0].plot(1000 * xe, ss, ":", color="k", lw=1.6, label="steady: $\\cosh$ profile")
    ax[0].set_xlabel("$x$ from cell [mm]"); ax[0].set_ylabel("$T$ [°C]"); ax[0].legend(fontsize=8, ncol=2)
    ax[0].set_title("Heatsink strip: root 55 °C, insulated tip")
    ax[1].plot(t, U[:, 0 + N // 2], color=ORANGE, label="middle $x$ = 60 mm")
    ax[1].plot(t, U[:, -1], color=NAVY, label="tip $x$ = 120 mm")
    ax[1].axhline(25 + 30 / np.cosh(m * L), color=NAVY, ls=":", lw=1)
    ax[1].axhline(25 + 30 * np.cosh(m * L / 2) / np.cosh(m * L), color=ORANGE, ls=":", lw=1)
    ax[1].set_xlabel("$t$ [s]"); ax[1].set_ylabel("$T$ [°C]"); ax[1].legend(fontsize=8.5); ax[1].set_title("Approach to steady state")
    save(fig, "plot_sink_profiles.pdf")
    fig = plt.figure(figsize=(10.5, 4.0))
    ax = fig.add_subplot(1, 2, 1)
    sel = t <= 200
    cs = ax.contourf(1000 * x, t[sel], U[sel], levels=np.linspace(25, 55, 25), cmap=CMAP)
    cl = ax.contour(1000 * x, t[sel], U[sel], levels=[30, 35, 40, 45, 50], colors="white", linewidths=0.8)
    ax.clabel(cl, fmt="%d", fontsize=7.5); fig.colorbar(cs, ax=ax, label="$T$ [°C]", ticks=[25, 30, 35, 40, 45, 50, 55])
    ax.set_xlabel("$x$ [mm]"); ax.set_ylabel("$t$ [s]"); ax.set_title("Space–time map")
    ax = fig.add_subplot(1, 2, 2, projection="3d")
    XX, TT = np.meshgrid(1000 * x, t[sel])
    ax.plot_surface(XX, TT, U[sel], cmap=CMAP, rstride=3, cstride=1, linewidth=0, rasterized=True)
    ax.set_xlabel("$x$ [mm]"); ax.set_ylabel("$t$ [s]"); ax.set_zlabel("$T$ [°C]"); ax.view_init(26, -58)
    fig.savefig(OUT / "plot_sink_map.pdf", dpi=250); plt.close(fig); print("wrote plot_sink_map.pdf")
    # design curve: heat removed and efficiency vs strip length
    k, w, th, h = SINK["k"], SINK["w"], SINK["t"], SINK["h"]
    P, Ac = 2 * (w + th), w * th; M = np.sqrt(h * P * k * Ac) * 30
    Ls = np.linspace(0.01, 0.25, 200)
    q = M * np.tanh(m * Ls); eta = np.tanh(m * Ls) / (m * Ls)
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    ax.plot(1000 * Ls, q, color=NAVY, label="heat removed $q_f$ [W]"); ax.set_ylabel("$q_f$ [W]", color=NAVY)
    ax.axvline(120, color=GREY, ls=":", lw=1)
    a2 = ax.twinx(); a2.plot(1000 * Ls, eta, color=ORANGE, label="fin efficiency $\\eta_f$"); a2.set_ylabel("$\\eta_f$", color=ORANGE)
    a2.spines["right"].set_visible(True); a2.grid(False)
    ax.set_xlabel("strip length $L$ [mm]"); ax.set_title("Design: longer strips remove more heat, but less efficiently")
    save(fig, "plot_sink_design.pdf")


if __name__ == "__main__":
    taylor_fd(); fourier_law(); modes(); steady_states(); hand5(); arm_plots(); instability(); amplification_plot()
    res, dxs = convergence(); schemes(); materials(); arm_convection(); heatsink()
    for k, v in res.items():
        print(k, np.round(v, 6))
