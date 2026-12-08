"""All data plots for Practical 2 (vector PDF)."""
import sys
from pathlib import Path
import numpy as np
from style import *
import odelib as L
from scipy.integrate import solve_ivp

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "figures"); OUT.mkdir(exist_ok=True, parents=True)
COL = {"Euler": RED, "Heun": ORANGE, "RK4": TEAL}
MK = {"Euler": "s", "Heun": "^", "RK4": "o"}

# 1. three methods on y'=t+y with h=0.2
f = lambda t, y: t + y
tt = np.linspace(0, 2, 400)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].plot(tt, 2*np.exp(tt) - tt - 1, color=NAVY, label="exact $2e^t-t-1$")
for m in ["Euler", "Heun", "RK4"]:
    t, y = L.solve(f, 0, [1], 0.2, 10, m)
    ax[0].plot(t, y[:, 0], MK[m] + "--", color=COL[m], ms=5, lw=1.2, label=m)
    ax[1].semilogy(t[1:], np.abs(y[1:, 0] - (2*np.exp(t[1:]) - t[1:] - 1)), MK[m] + "-", color=COL[m], ms=5, label=m)
ax[0].set(xlabel="$t$", ylabel="$y$", title="(a) Solutions, $h=0.2$"); ax[0].legend()
ax[1].set(xlabel="$t$", ylabel="$|y_n-y(t_n)|$", title="(b) Global error (log scale)"); ax[1].legend()
fig.tight_layout(); fig.savefig(OUT / "plot_three_methods.pdf"); plt.close(fig)

# 2. vertical climb with quadratic drag: Euler vs RK4 vs exact, h = 1
c = L.Climb()
tt = np.linspace(0, 10, 500); ze, ve = c.exact(tt)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.9))
ax[0].plot(tt, ze, color=NAVY, label="exact")
ax[1].plot(tt, ve, color=NAVY, label="exact")
for m in ["Euler", "RK4"]:
    t, y = L.solve(c.f, 0, [0, 0], 1.0, 10, m)
    ax[0].plot(t, y[:, 0], MK[m] + "--", color=COL[m], ms=6, lw=1.2, label=f"{m}, $h=1$ s")
    ax[1].plot(t, y[:, 1], MK[m] + "--", color=COL[m], ms=6, lw=1.2, label=f"{m}, $h=1$ s")
ax[1].axhline(c.vT, color=GREY, ls=":", lw=1.2); ax[1].text(0.3, c.vT + 0.25, f"$v_T={c.vT:.2f}$ m/s", color=GREY)
ax[0].set(xlabel="$t$ (s)", ylabel="altitude $z$ (m)", title="(a) Position")
ax[1].set(xlabel="$t$ (s)", ylabel="velocity $v$ (m/s)", title="(b) Velocity", ylim=(0, 11.5))
for a in ax: a.legend(loc="upper left" if a is ax[0] else "lower right")
fig.tight_layout(); fig.savefig(OUT / "plot_climb_quadratic.pdf"); plt.close(fig)

# 3. step-size convergence of trajectories (altitude)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
for j, m in enumerate(["Euler", "RK4"]):
    ax[j].plot(tt, ze, color=NAVY, lw=2.4, label="exact")
    for h, ls, alpha in [(2.0, ":", 1), (1.0, "--", 1), (0.5, "-.", 1), (0.25, "-", 0.9)]:
        t, y = L.solve(c.f, 0, [0, 0], h, int(round(10 / h)), m)
        ax[j].plot(t, y[:, 0], ls, color=COL[m], alpha=alpha, lw=1.4, marker=".", label=f"$h={h}$ s")
    ax[j].set(xlabel="$t$ (s)", title=f"({'ab'[j]}) {m}: effect of step size")
    ax[j].legend(loc="upper left")
ax[0].set_ylabel("altitude $z$ (m)")
fig.tight_layout(); fig.savefig(OUT / "plot_stepsize_convergence.pdf"); plt.close(fig)

# 4. log-log error vs h
hs = np.array([2.0, 1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125])
err = {m: [] for m in ["Euler", "Heun", "RK4"]}
for h in hs:
    n = int(round(10 / h)); t, _ = np.arange(n + 1) * h, None
    for m in err:
        t, y = L.solve(c.f, 0, [0, 0], h, n, m)
        z, v = c.exact(t)
        err[m].append(np.max(np.abs(y[:, 0] - z)))
fig, ax = plt.subplots(figsize=(6.6, 4.6))
for m, p in [("Euler", 1), ("Heun", 2), ("RK4", 4)]:
    e = np.array(err[m]); ax.loglog(hs, e, MK[m] + "-", color=COL[m], ms=6, label=m)
    ref = e[3] * (hs / hs[3]) ** p
    ax.loglog(hs, ref, ":", color=COL[m], lw=1.1)
    ax.text(hs[0] * 1.08, ref[0], f"slope {p}", color=COL[m], va="center", fontsize=10)
ax.set(xlabel="step size $h$ (s)", ylabel="max altitude error over $[0,10]$ s (m)",
       title="Error vs step size (log–log)")
ax.set_xlim(hs[-1] / 1.4, hs[0] * 2.2); ax.legend(loc="lower right")
fig.tight_layout(); fig.savefig(OUT / "plot_loglog_error.pdf"); plt.close(fig)
np.save(OUT.parent / "scripts" / "err_table.npy", np.array([hs] + [err[m] for m in err]))

# 5. work-precision: error vs function evaluations
fig, ax = plt.subplots(figsize=(6.6, 4.4))
for m, s in [("Euler", 1), ("Heun", 2), ("RK4", 4)]:
    nfe = s * np.round(10 / hs)
    ax.loglog(nfe, err[m], MK[m] + "-", color=COL[m], ms=6, label=f"{m} ({s} eval/step)")
ax.set(xlabel="number of evaluations of $f$", ylabel="max altitude error (m)", title="Cost vs accuracy")
ax.legend(); fig.tight_layout(); fig.savefig(OUT / "plot_work_precision.pdf"); plt.close(fig)

# 6. stability regions
x = np.linspace(-4.5, 1.5, 700); yv = np.linspace(-3.5, 3.5, 700)
X, Y = np.meshgrid(x, yv); Z = X + 1j * Y
R = {"Euler": 1 + Z, "Heun": 1 + Z + Z**2 / 2, "RK4": 1 + Z + Z**2/2 + Z**3/6 + Z**4/24}
fig, ax = plt.subplots(figsize=(6.4, 5.2))
for m in ["RK4", "Heun", "Euler"]:
    ax.contourf(X, Y, np.abs(R[m]), levels=[0, 1], colors=[COL[m]], alpha=0.22)
    ax.contour(X, Y, np.abs(R[m]), levels=[1], colors=[COL[m]], linewidths=2)
    ax.plot([], [], color=COL[m], lw=6, alpha=0.5, label=m)
ax.axhline(0, color="k", lw=0.7); ax.axvline(0, color="k", lw=0.7)
for xv, m in [(-2.0, "Euler"), (-2.0, "Heun"), (-2.785, "RK4")]:
    ax.plot(xv, 0, "o", color=COL[m], ms=6, mec="k", mew=0.6)
ax.annotate("$-2.785$", (-2.785, 0), (-3.9, -1.1), arrowprops=dict(arrowstyle="->", color=TEAL), color=TEAL)
ax.annotate("$-2$", (-2, 0), (-1.6, -1.6), arrowprops=dict(arrowstyle="->", color=ORANGE), color=ORANGE)
ax.set(xlabel=r"Re$(h\lambda)$", ylabel=r"Im$(h\lambda)$", title=r"Absolute-stability regions $|R(h\lambda)|\leq 1$", aspect="equal")
ax.legend(loc="upper left"); ax.grid(alpha=0.2)
fig.tight_layout(); fig.savefig(OUT / "plot_stability_regions.pdf"); plt.close(fig)

# 7. instability demo: y' = -10 y with h = 0.25 / 0.29 / 0.3
lam = -10.0; fl = lambda t, y: lam * y
fig, ax = plt.subplots(1, 2, figsize=(10, 3.7))
tt2 = np.linspace(0, 3, 400)
for j, m in enumerate(["Euler", "RK4"]):
    ax[j].plot(tt2, np.exp(lam * tt2), color=NAVY, label="exact $e^{-10t}$")
    hs_demo = [0.05, 0.15, 0.21] if m == "Euler" else [0.1, 0.25, 0.29]
    for h, ls in zip(hs_demo, ["-", "--", ":"]):
        t, y = L.solve(fl, 0, [1], h, int(round(3 / h)), m)
        ax[j].plot(t, y[:, 0], ls, marker=".", color=COL[m], lw=1.3, label=f"$h={h}$ ($h\\lambda={h*lam:.2f}$)")
    ax[j].set(xlabel="$t$", ylabel="$y$", title=f"({'ab'[j]}) {m} on $y'=-10y$", ylim=(-2.5, 2.5)); ax[j].legend(fontsize=8.5, loc="upper right")
fig.tight_layout(); fig.savefig(OUT / "plot_instability.pdf"); plt.close(fig)

# 8. ramped thrust: RK4 vs solve_ivp (no closed form)
rp = L.Ramp()
t, y = L.solve(rp.f, 0, [0, 0], 0.1, 150, "RK4")
ref = solve_ivp(rp.f, (0, 15), [0, 0], method="DOP853", rtol=1e-11, atol=1e-12, dense_output=True)
yr = ref.sol(t).T
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
ax[0].plot(t, rp.thrust(t), color=GREEN); ax[0].axhline(rp.m * L.G, ls=":", color=GREY)
ax[0].text(9, rp.m*L.G - 0.9, "$mg$", color=GREY)
ax[0].set(xlabel="$t$ (s)", ylabel="$T(t)$ (N)", title="(a) Ramped thrust")
ax[1].plot(t, yr[:, 1], color=NAVY, lw=3, alpha=0.5, label="solve_ivp (DOP853)")
ax[1].plot(t, y[:, 1], "--", color=TEAL, label="RK4, $h=0.1$ s")
ax[1].set(xlabel="$t$ (s)", ylabel="$v$ (m/s)", title="(b) Climb velocity"); ax[1].legend()
ax[2].semilogy(t[1:], np.abs(y[1:, 0] - yr[1:, 0]) + 1e-16, color=TEAL, label="altitude")
ax[2].semilogy(t[1:], np.abs(y[1:, 1] - yr[1:, 1]) + 1e-16, color=ORANGE, label="velocity")
ax[2].set(xlabel="$t$ (s)", ylabel="|RK4 − reference|", title="(c) Difference"); ax[2].legend()
fig.tight_layout(); fig.savefig(OUT / "plot_ramp_thrust.pdf"); plt.close(fig)
print("ramp: v(15)=%.4f z(15)=%.4f ; ref v=%.6f z=%.6f" % (y[-1,1], y[-1,0], yr[-1,1], yr[-1,0]))
print("ramp: max diff z %.2e v %.2e" % (np.max(abs(y[:,0]-yr[:,0])), np.max(abs(y[:,1]-yr[:,1]))))

# 9. horizontal motion: acceleration phase + coast
co = L.Coast()
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
tt3 = np.linspace(0, 20, 400); xe, ue = co.exact(tt3)
ax[0].plot(tt3, ue, color=NAVY, label="exact $u_0/(1+bu_0t)$")
for m in ["Euler", "RK4"]:
    t, y = L.solve(co.f, 0, [0, co.u0], 2.0, 10, m)
    ax[0].plot(t, y[:, 1], MK[m] + "--", color=COL[m], ms=6, lw=1.2, label=f"{m}, $h=2$ s")
    ax[1].plot(t, y[:, 0], MK[m] + "--", color=COL[m], ms=6, lw=1.2, label=f"{m}, $h=2$ s")
ax[1].plot(tt3, xe, color=NAVY, label=r"exact $\ln(1+bu_0t)/b$")
ax[0].set(xlabel="$t$ (s)", ylabel="$u$ (m/s)", title="(a) Forward speed while coasting")
ax[1].set(xlabel="$t$ (s)", ylabel="$x$ (m)", title="(b) Distance travelled")
for a in ax: a.legend()
fig.tight_layout(); fig.savefig(OUT / "plot_horizontal_coast.pdf"); plt.close(fig)

# 10. motor failure fall
fa = L.Fall()
tt4 = np.linspace(0, 6, 400); zf, vf = fa.exact(tt4)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
t, y = L.solve(fa.f, 0, [0, 0], 0.5, 12, "RK4")
t2, y2 = L.solve(fa.f, 0, [0, 0], 0.5, 12, "Euler")
ax[0].plot(tt4, 100 + zf, color=NAVY, label="exact"); ax[0].plot(t, 100 + y[:, 0], "o--", color=TEAL, ms=5, lw=1, label="RK4, $h=0.5$ s")
ax[0].plot(t2, 100 + y2[:, 0], "s--", color=RED, ms=5, lw=1, label="Euler, $h=0.5$ s")
ax[0].plot(tt4, 100 - 0.5 * L.G * tt4**2, ":", color=GREY, label="no drag")
ax[0].set(xlabel="$t$ (s)", ylabel="height above ground (m)", title="(a) Falling from 100 m", ylim=(0, 105))
ax[1].plot(tt4, -vf, color=NAVY, label="exact"); ax[1].plot(t, -y[:, 1], "o--", color=TEAL, ms=5, lw=1, label="RK4")
ax[1].plot(t2, -y2[:, 1], "s--", color=RED, ms=5, lw=1, label="Euler")
ax[1].axhline(fa.vT, ls=":", color=GREY); ax[1].text(0.2, fa.vT + 0.4, f"$v_T={fa.vT:.2f}$ m/s", color=GREY)
ax[1].set(xlabel="$t$ (s)", ylabel="descent speed (m/s)", title="(b) Descent speed")
for a in ax: a.legend()
fig.tight_layout(); fig.savefig(OUT / "plot_motor_failure.pdf"); plt.close(fig)

# 11. 2D forward flight with pitch: tilted thrust, quadratic drag
m, k = 1.5, 0.05
def f2d(t, s, T=19.0, th=np.radians(20)):
    x, z, u, w = s; sp = np.hypot(u, w)
    return np.array([u, w, (T*np.sin(th) - k*sp*u)/m, (T*np.cos(th) - m*L.G - k*sp*w)/m])
t, s = L.solve(f2d, 0, [0, 0, 0, 0], 0.05, 400, "RK4")
ref = solve_ivp(f2d, (0, 20), [0, 0, 0, 0], rtol=1e-11, atol=1e-12, t_eval=t, method="DOP853")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].plot(ref.y[0], ref.y[1], color=NAVY, lw=3, alpha=0.45, label="solve_ivp reference")
ax[0].plot(s[:, 0], s[:, 1], "--", color=TEAL, label="RK4, $h=0.05$ s")
ax[0].set(xlabel="$x$ (m)", ylabel="$z$ (m)", title="(a) Flight path, pitch 20°"); ax[0].legend()
ax[1].plot(t, s[:, 2], color=ORANGE, label="$u$ (forward)"); ax[1].plot(t, s[:, 3], color=PURPLE, label="$w$ (vertical)")
ax[1].plot(t, np.hypot(s[:, 2], s[:, 3]), color=GREY, ls="--", label="speed")
ax[1].set(xlabel="$t$ (s)", ylabel="m/s", title="(b) Velocity components"); ax[1].legend()
fig.tight_layout(); fig.savefig(OUT / "plot_2d_flight.pdf"); plt.close(fig)
print("2D: final x=%.3f z=%.3f u=%.4f w=%.4f maxdiff=%.2e" % (*s[-1], np.max(np.abs(s - ref.y.T))))

# 12. linear drag warm-up check (links to Practical 1)
lc = L.LinearClimb()
fig, ax = plt.subplots(figsize=(6.6, 4))
tt5 = np.linspace(0, 10, 300); ax.plot(tt5, lc.exact(tt5), color=NAVY, label="exact (Practical 1)")
for m in ["Euler", "Heun", "RK4"]:
    t, y = L.solve(lc.fv, 0, [0], 1.0, 10, m)
    ax.plot(t, y[:, 0], MK[m] + "--", color=COL[m], ms=5, lw=1.1, label=f"{m}, $h=1$ s")
ax.set(xlabel="$t$ (s)", ylabel="$v$ (m/s)", title="Linear drag climb: numerical vs exact"); ax.legend()
fig.tight_layout(); fig.savefig(OUT / "plot_linear_drag.pdf"); plt.close(fig)

# 13. linear vs quadratic drag force curves
vv = np.linspace(0, 15, 200)
fig, ax = plt.subplots(figsize=(6.0, 3.6))
ax.plot(vv, 0.5 * vv, color=SKY, label="linear $cv$, $c=0.5$")
ax.plot(vv, 0.05 * vv**2, color=ORANGE, label="quadratic $kv^2$, $k=0.05$")
ax.set(xlabel="airspeed $v$ (m/s)", ylabel="drag force (N)", title="Linear vs quadratic drag"); ax.legend()
fig.tight_layout(); fig.savefig(OUT / "plot_drag_laws.pdf"); plt.close(fig)
print("done plots")

# 14. parameter study: thrust and drag coefficient
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
tt6 = np.linspace(0, 15, 300)
for T, col in [(17, SKY), (20, TEAL), (25, NAVY)]:
    cc = L.Climb(1.5, T, 0.05); t, y = L.solve(cc.f, 0, [0, 0], 0.25, 60, "RK4")
    ax[0].plot(t, y[:, 1], color=col, label=f"$T={T}$ N"); ax[0].axhline(cc.vT, color=col, ls=":", lw=1)
for k, col in [(0.025, ORANGE), (0.05, TEAL), (0.1, PURPLE)]:
    cc = L.Climb(1.5, 20, k); t, y = L.solve(cc.f, 0, [0, 0], 0.25, 60, "RK4")
    ax[1].plot(t, y[:, 1], color=col, label=f"$k={k}$ kg/m"); ax[1].axhline(cc.vT, color=col, ls=":", lw=1)
ax[0].set(xlabel="$t$ (s)", ylabel="$v$ (m/s)", title="(a) Effect of thrust ($k=0.05$)"); ax[0].legend()
ax[1].set(xlabel="$t$ (s)", ylabel="$v$ (m/s)", title="(b) Effect of drag ($T=20$ N)"); ax[1].legend()
fig.tight_layout(); fig.savefig(OUT / "plot_parameter_study.pdf"); plt.close(fig)
for T, k in [(17, .05), (20, .05), (25, .05), (20, .025), (20, .1)]:
    cc = L.Climb(1.5, T, k); print(f"PARAM T={T} k={k} a={cc.a:.4f} vT={cc.vT:.3f} w={cc.w:.4f} t90={np.arctanh(0.9)/cc.w:.3f} z10={cc.exact(10)[0]:.3f}")
