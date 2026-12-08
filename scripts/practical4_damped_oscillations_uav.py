#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Practical 4: Damped Oscillations
Underdamped, Critically Damped and Overdamped Systems & Application to UAV Stability Analysis

B.Sc. Drone Science, Semester IV (Minor-6: Practical)
BDSFP4P02: Differential Equations
Course Instructor: Amogh Ujwal Lanjewar

Standalone script generated from the companion notebook
  notebooks/Practical4_Damped_Oscillations_UAV.ipynb
The code follows the notebook cell by cell; the explanatory text cells are
reduced to section comments. Read the practical manual for the theory.

Run:  python practical4_damped_oscillations_uav.py
Needs: Python 3, NumPy, SciPy, SymPy, Matplotlib
       (pip install numpy scipy sympy matplotlib)
Each figure opens in its own window; close it to continue.
"""


# ==========================================================================
# 1. Theory Summary
# ==========================================================================

# ==========================================================================
# 2. Regime Classification Rules
# ==========================================================================

# ==========================================================================
# 3. Algorithm and Flowchart
# ==========================================================================
# ---------------------------------------------------------------------------------
# Set-up: import the libraries (all pre-installed on Google Colab)
# ---------------------------------------------------------------------------------
import numpy as np                       # arrays and maths
import matplotlib.pyplot as plt          # plotting
import sympy as sp                       # symbolic algebra (exact solutions)
from scipy.integrate import solve_ivp    # SciPy's adaptive ODE solver (for cross-checks)
from scipy.signal import find_peaks      # peak detection (logarithmic decrement)
from scipy.optimize import minimize_scalar  # 1-D minimisation (landing-gear design)

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "lines.linewidth": 2.0, "font.size": 11})
# one colour per regime, used in every plot of this notebook
COL = {"underdamped": "#c0392b", "critically damped": "#2e8b57", "overdamped": "#6c3483"}
print("NumPy", np.__version__, "| SymPy", sp.__version__)

# ---------------------------------------------------------------------------------
# Draw the classification flowchart (pure Matplotlib, no extra packages needed)
# ---------------------------------------------------------------------------------
from matplotlib.patches import FancyBboxPatch, Polygon

fig, ax = plt.subplots(figsize=(11, 8.6))
ax.set_xlim(0, 11); ax.set_ylim(0, 10); ax.axis("off")

def box(x, y, text, fc="white", ec="#0f7c8c", w=3.6, h=0.75, fs=10):
    # rounded rectangle centred at (x, y) with text inside
    ax.add_patch(FancyBboxPatch((x - w/2, y - h/2), w, h, boxstyle="round,pad=0.05",
                                fc=fc, ec=ec, lw=1.8))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs)

def diamond(x, y, text, w=2.6, h=1.1):
    # decision diamond centred at (x, y)
    ax.add_patch(Polygon([(x, y + h/2), (x + w/2, y), (x, y - h/2), (x - w/2, y)],
                         fc="#fdf2e9", ec="#e07a1f", lw=1.8))
    ax.text(x, y, text, ha="center", va="center", fontsize=10)

def arrow(p, q, label="", side="right"):
    # straight arrow from p to q with an optional label
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color="#12355b", lw=1.6))
    if label:
        mx, my = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2
        ax.text(mx + (0.12 if side == "right" else -0.12), my + 0.12, label, fontsize=10,
                ha="left" if side == "right" else "right")

box(5.5, 9.6, "Start", fc="#12355b", ec="#12355b", w=1.6, h=0.5); ax.texts[-1].set_color("white")
box(5.5, 8.8, "Input  m, c, k, x0, v0", fc="#eef4fa", ec="#12355b")
box(5.5, 7.9, r"$\omega_n=\sqrt{k/m},\ \ \zeta=c/(2\sqrt{km}),\ \ \Delta=c^2-4mk$", w=5.6)
diamond(5.5, 6.75, r"$\Delta<0$ ?  ($\zeta<1$)")
diamond(5.5, 5.1, r"$\Delta=0$ ?  ($\zeta=1$)")
box(1.9, 5.9, "UNDERDAMPED\n" + r"$\omega_d=\omega_n\sqrt{1-\zeta^2}$" + "\n" +
    r"$x=e^{-\zeta\omega_n t}[x_0\cos\omega_d t+\frac{v_0+\zeta\omega_n x_0}{\omega_d}\sin\omega_d t]$",
    fc="#fdedec", ec="#c0392b", w=3.7, h=1.35, fs=9)
box(9.1, 5.1, "OVERDAMPED\n" + r"$r_{1,2}=-\zeta\omega_n\pm\omega_n\sqrt{\zeta^2-1}$" + "\n" +
    r"$x=C_1e^{r_1t}+C_2e^{r_2t}$", fc="#f4ecf7", ec="#6c3483", w=3.6, h=1.35, fs=9)
box(5.5, 3.6, "CRITICALLY DAMPED\n" + r"$x=[x_0+(v_0+\omega_n x_0)t]\,e^{-\omega_n t}$",
    fc="#eafaf1", ec="#2e8b57", w=4.2, h=1.0, fs=9)
box(5.5, 2.4, "Evaluate x(t), v(t); energy; settling time", w=5.0)
box(5.5, 1.55, "Verify: RK4 / solve_ivp vs exact", w=4.2)
box(5.5, 0.75, "Plot x, v, envelope, phase portrait", fc="#eef4fa", ec="#12355b", w=4.6)
arrow((5.5, 9.35), (5.5, 9.18)); arrow((5.5, 8.42), (5.5, 8.28)); arrow((5.5, 7.52), (5.5, 7.3))
arrow((4.2, 6.75), (1.9, 6.6), "Yes", side="left")
arrow((5.5, 6.2), (5.5, 5.65), "No")
arrow((6.8, 5.1), (7.3, 5.1), "No (Δ>0)")
arrow((5.5, 4.55), (5.5, 4.1), "Yes")
arrow((1.9, 5.22), (3.0, 2.6)); arrow((9.1, 4.42), (8.0, 2.6)); arrow((5.5, 3.1), (5.5, 2.78))
arrow((5.5, 2.02), (5.5, 1.92)); arrow((5.5, 1.18), (5.5, 1.13))
ax.set_title("Flowchart: classify the damping regime from (m, c, k) and compute the solution",
             fontsize=12, color="#12355b")
plt.show()


# ==========================================================================
# 4. Helper Functions (used in every section)
# ==========================================================================
# ---------------------------------------------------------------------------------
# 4.1 Classification: (m, c, k) -> omega_n, zeta, discriminant, regime
# ---------------------------------------------------------------------------------
def classify(m, c, k, tol=1e-9):
    wn = np.sqrt(k / m)                  # natural angular frequency (rad/s)
    zeta = c / (2.0 * np.sqrt(k * m))    # damping ratio (dimensionless)
    disc = c**2 - 4.0 * m * k            # discriminant of m r^2 + c r + k = 0
    if abs(zeta - 1.0) < tol:            # treat "almost exactly 1" as critical
        regime = "critically damped"
    elif zeta < 1.0:
        regime = "underdamped"
    else:
        regime = "overdamped"
    return wn, zeta, disc, regime


# ---------------------------------------------------------------------------------
# 4.2 Closed-form solution x(t) and velocity v(t) for each regime
# ---------------------------------------------------------------------------------
def exact(t, wn, zeta, x0, v0):
    t = np.asarray(t, dtype=float)
    if abs(zeta - 1.0) < 1e-9:                        # ---- critically damped
        B = v0 + wn * x0                              # coefficient of t
        x = (x0 + B * t) * np.exp(-wn * t)
        v = (B - wn * (x0 + B * t)) * np.exp(-wn * t)
    elif zeta < 1.0:                                  # ---- underdamped
        wd = wn * np.sqrt(1.0 - zeta**2)              # damped frequency
        s = zeta * wn                                 # decay rate of the envelope
        B = (v0 + s * x0) / wd                        # sine coefficient (NOT v0/wd!)
        e = np.exp(-s * t)
        x = e * (x0 * np.cos(wd * t) + B * np.sin(wd * t))
        v = e * ((-s * x0 + wd * B) * np.cos(wd * t) + (-s * B - wd * x0) * np.sin(wd * t))
    else:                                             # ---- overdamped
        q = wn * np.sqrt(zeta**2 - 1.0)
        r1, r2 = -zeta * wn + q, -zeta * wn - q       # slow and fast roots
        C1 = (v0 - r2 * x0) / (r1 - r2)
        C2 = (r1 * x0 - v0) / (r1 - r2)
        x = C1 * np.exp(r1 * t) + C2 * np.exp(r2 * t)
        v = C1 * r1 * np.exp(r1 * t) + C2 * r2 * np.exp(r2 * t)
    return x, v


# ---------------------------------------------------------------------------------
# 4.3 First-order system and a hand-written RK4 solver (from Practical 2)
# ---------------------------------------------------------------------------------
def damped_rhs(t, y, wn, zeta):
    x, v = y                                          # state = (position, velocity)
    return np.array([v, -2.0 * zeta * wn * v - wn**2 * x])

def rk4(f, y0, t_end, h, *args):
    n = int(round(t_end / h))                         # number of steps
    t = np.linspace(0.0, n * h, n + 1)
    y = np.zeros((n + 1, len(y0))); y[0] = y0
    for i in range(n):
        k1 = f(t[i],         y[i],              *args)
        k2 = f(t[i] + h / 2, y[i] + h / 2 * k1, *args)
        k3 = f(t[i] + h / 2, y[i] + h / 2 * k2, *args)
        k4 = f(t[i] + h,     y[i] + h * k3,     *args)
        y[i + 1] = y[i] + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return t, y


# ---------------------------------------------------------------------------------
# 4.4 2 % settling time: last time |x| is outside the band, linearly interpolated
# ---------------------------------------------------------------------------------
def settling_time(t, x, x_ref, band=0.02):
    out = np.where(np.abs(x) > band * abs(x_ref))[0]
    if len(out) == 0:
        return 0.0
    i = out[-1]
    if i + 1 >= len(t):
        return np.nan                                 # never settled inside the window
    y0, y1 = abs(x[i]) - band * abs(x_ref), abs(x[i + 1]) - band * abs(x_ref)
    return t[i] + (t[i + 1] - t[i]) * y0 / (y0 - y1)

print("helper functions defined")


# ==========================================================================
# 5. Analytical Solutions with SymPy
# ==========================================================================
# ---------------------------------------------------------------------------------
# 5.1 Symbolic solution of all three regimes, verified by substitution
# ---------------------------------------------------------------------------------
t = sp.symbols("t", real=True)
x = sp.Function("x")
sym_solutions = {}
for c in (2, 6, 10):
    ode = sp.Eq(x(t).diff(t, 2) + c * x(t).diff(t) + 9 * x(t), 0)       # m = 1, k = 9
    roots = sp.roots(sp.Symbol("r")**2 + c * sp.Symbol("r") + 9)         # characteristic roots
    sol = sp.dsolve(ode, x(t), ics={x(0): 1, x(t).diff(t).subs(t, 0): 0})
    expr = sp.simplify(sol.rhs)
    # substitute back: residual of the ODE and both initial conditions must be 0
    residual = sp.simplify(expr.diff(t, 2) + c * expr.diff(t) + 9 * expr)
    ic_ok = sp.simplify(expr.subs(t, 0) - 1) == 0 and sp.simplify(expr.diff(t).subs(t, 0)) == 0
    _, z, disc, reg = classify(1, c, 9)
    print(f"c = {c:2d}  zeta = {z:.3f}  Delta = {disc:4.0f}  {reg:18s} roots {list(roots)}")
    print(f"        x(t) = {expr}")
    print(f"        residual = {residual},  initial conditions satisfied: {ic_ok}\n")
    assert residual == 0 and ic_ok
    sym_solutions[c] = expr

# ---------------------------------------------------------------------------------
# 5.2 Plot the three symbolic solutions together
# ---------------------------------------------------------------------------------
tt = np.linspace(0, 6, 600)
plt.figure(figsize=(9, 4))
for c, reg in [(2, "underdamped"), (6, "critically damped"), (10, "overdamped")]:
    f = sp.lambdify(t, sym_solutions[c], "numpy")            # turn SymPy expression into a function
    plt.plot(tt, f(tt), color=COL[reg], label=f"c = {c}: {reg}")
plt.axhline(0, color="grey", lw=0.8)
plt.xlabel("t (s)"); plt.ylabel("x(t)"); plt.legend()
plt.title("x'' + c x' + 9x = 0,  x(0)=1, x'(0)=0  (critical damping c_c = 6)")
plt.show()


# ==========================================================================
# 6. Drone Example: UAV Pitch Recovery after a 15° Wind Gust
# ==========================================================================
# ---------------------------------------------------------------------------------
# 6.1 Parameters, classification and key numbers for the three tunings
# ---------------------------------------------------------------------------------
J, k = 0.030, 1.08                       # pitch inertia (kg m^2) and attitude stiffness (N m/rad)
theta0 = np.radians(15.0)                # 15-degree gust, converted to radians!
rate0 = 0.0                              # released from rest
ZETAS = [0.2, 1.0, 2.0]                  # the three designs
t = np.linspace(0, 4, 4001)              # 4 s of simulation, 1 ms resolution

cases = []
print(f"{'zeta':>5} {'c (N m s/rad)':>14} {'regime':>18} {'roots (1/s)':>28} {'t_s 2% (s)':>11}")
for z_target in ZETAS:
    c = 2 * z_target * np.sqrt(k * J)                     # damping that gives this zeta
    wn, z, disc, reg = classify(J, c, k)
    th, q = exact(t, wn, z, theta0, rate0)                # angle (rad) and rate (rad/s)
    ts = settling_time(t, th, theta0)                     # 2 % settling time
    roots = np.roots([J, c, k])
    cases.append(dict(zeta=z, c=c, wn=wn, regime=reg, th=th, q=q, ts=ts))
    print(f"{z:5.1f} {c:14.3f} {reg:>18} {str(np.round(roots, 3)):>28} {ts:11.3f}")

wn = cases[0]["wn"]
zu = 0.2; wd = wn * np.sqrt(1 - zu**2)
print(f"\nomega_n = {wn:.3f} rad/s,  underdamped omega_d = {wd:.4f} rad/s, T_d = {2*np.pi/wd:.4f} s")
print(f"first nose-down extreme: {-15*np.exp(-np.pi*zu/np.sqrt(1-zu**2)):.3f} deg at t = {np.pi/wd:.4f} s")

# ---------------------------------------------------------------------------------
# 6.2 Pitch ANGLE vs time for the three regimes, with the decay envelope and 2 % band
# ---------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 4.8))
for cs in cases:
    ax.plot(t, np.degrees(cs["th"]), color=COL[cs["regime"]],
            label=f"{cs['regime']} (zeta = {cs['zeta']:g}),  t_s = {cs['ts']:.2f} s")
    ax.axvline(cs["ts"], color=COL[cs["regime"]], ls=":", lw=1)
# decay envelope of the underdamped case: +/- A exp(-zeta wn t), A = theta0 / sqrt(1 - zeta^2)
A = 15.0 / np.sqrt(1 - 0.2**2)
env = A * np.exp(-0.2 * wn * t)
ax.plot(t, env, "--", color=COL["underdamped"], lw=1.2, alpha=0.7, label="decay envelope")
ax.plot(t, -env, "--", color=COL["underdamped"], lw=1.2, alpha=0.7)
ax.axhspan(-0.3, 0.3, color="green", alpha=0.12, label="2 % band (±0.3°)")
ax.axhline(0, color="grey", lw=0.8)
ax.set_ylim(-10, 16); ax.set_xlabel("time t (s)"); ax.set_ylabel("pitch angle θ (deg)")
ax.set_title("UAV pitch recovery after a 15° gust"); ax.legend(fontsize=9)
plt.show()

# ---------------------------------------------------------------------------------
# 6.3 Pitch RATE (angular velocity) vs time
# ---------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 4))
for cs in cases:
    ax.plot(t, np.degrees(cs["q"]), color=COL[cs["regime"]], label=cs["regime"])
    i = np.argmax(np.abs(cs["q"]))                          # largest |rate|
    ax.plot(t[i], np.degrees(cs["q"][i]), "o", color=COL[cs["regime"]])
    print(f"{cs['regime']:>18}: peak |rate| = {np.degrees(abs(cs['q'][i])):6.2f} deg/s at t = {t[i]:.3f} s")
ax.axhline(0, color="grey", lw=0.8)
ax.set_xlabel("time t (s)"); ax.set_ylabel("pitch rate dθ/dt (deg/s)")
ax.set_title("Angular velocity during the recovery"); ax.legend()
plt.show()

# ---------------------------------------------------------------------------------
# 6.4 Decay envelope and logarithmic decrement of the underdamped case
# ---------------------------------------------------------------------------------
th_u = np.degrees(cases[0]["th"])
pk, _ = find_peaks(th_u)                                    # positive peaks after t = 0
tp = np.r_[0.0, t[pk]]; xp = np.r_[15.0, th_u[pk]]          # include the release point (a peak)
delta_meas = np.log(xp[0] / xp[1])                          # log decrement from first two peaks
zeta_meas = delta_meas / np.sqrt(4 * np.pi**2 + delta_meas**2)
print("peak times (s):", np.round(tp[:4], 4), " peak values (deg):", np.round(xp[:4], 4))
print(f"delta = ln(x1/x2) = {delta_meas:.4f}   (theory 2*pi*zeta/sqrt(1-zeta^2) = {2*np.pi*0.2/np.sqrt(0.96):.4f})")
print(f"zeta recovered    = {zeta_meas:.4f}   (true value 0.2)")
assert abs(zeta_meas - 0.2) < 1e-3

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(t, th_u, color=COL["underdamped"], label="θ(t), ζ = 0.2")
ax.plot(t, env, "--", color="grey", label=r"envelope $\pm A e^{-\zeta\omega_n t}$"); ax.plot(t, -env, "--", color="grey")
ax.plot(tp[:4], xp[:4], "ko", label="successive peaks")
ax.set_xlim(0, 4); ax.set_xlabel("time t (s)"); ax.set_ylabel("pitch θ (deg)")
ax.set_title(f"Decay envelope: δ = {delta_meas:.3f}, ζ = {zeta_meas:.3f}"); ax.legend()
plt.show()

# ---------------------------------------------------------------------------------
# 6.5 Phase portraits (rate vs angle): spiral vs nodes
# ---------------------------------------------------------------------------------
fig, axs = plt.subplots(1, 3, figsize=(14, 4.3))
TH, Q = np.meshgrid(np.linspace(-16, 16, 25), np.linspace(-75, 75, 25))   # grid in deg, deg/s
for ax, cs in zip(axs, cases):
    z = cs["zeta"]
    # flow field of the linear system, written in degrees (the equation is linear, so units scale)
    dTH, dQ = Q, -2 * z * wn * Q - wn**2 * TH
    ax.streamplot(TH, Q, dTH, dQ, color="#c8d1da", density=0.9, linewidth=0.8)
    tl = np.linspace(0, 8, 8001)
    th, q = exact(tl, wn, z, theta0, 0.0)
    ax.plot(np.degrees(th), np.degrees(q), color=COL[cs["regime"]], lw=2.4)
    ax.plot(15, 0, "ko"); ax.plot(0, 0, "k*", ms=12)
    ax.set_xlim(-16, 16); ax.set_ylim(-75, 75)
    ax.set_xlabel("θ (deg)"); ax.set_title(f"{cs['regime']}, ζ = {z:g}")
axs[0].set_ylabel("dθ/dt (deg/s)")
plt.suptitle("Phase portraits: stable spiral (ζ<1), degenerate node (ζ=1), node (ζ>1)")
plt.tight_layout(); plt.show()


# ==========================================================================
# 7. Verification: RK4 and solve_ivp against the Closed Form
# ==========================================================================
# ---------------------------------------------------------------------------------
# 7.1 RK4 (h = 0.01 s) and SciPy solve_ivp vs exact for the three pitch cases
# ---------------------------------------------------------------------------------
print(f"{'regime':>18} {'max|RK4-exact| (deg)':>22} {'max|solve_ivp-exact| (deg)':>28}")
for cs in cases:
    tr, yr = rk4(damped_rhs, [theta0, 0.0], 4.0, 0.01, wn, cs["zeta"])
    xe, _ = exact(tr, wn, cs["zeta"], theta0, 0.0)
    err_rk4 = np.degrees(np.max(np.abs(yr[:, 0] - xe)))
    sol = solve_ivp(damped_rhs, (0, 4), [theta0, 0.0], args=(wn, cs["zeta"]),
                    t_eval=tr, rtol=1e-10, atol=1e-12)
    err_ivp = np.degrees(np.max(np.abs(sol.y[0] - xe)))
    print(f"{cs['regime']:>18} {err_rk4:22.3e} {err_ivp:28.3e}")
    assert err_rk4 < 2e-5 and err_ivp < 1e-6
print("\nAll numerical solutions agree with the closed form.")

# ---------------------------------------------------------------------------------
# 7.2 Convergence of RK4: x'' + 0.4 x' + 4 x = 0, x0 = 1, v0 = 0 on [0, 5]
# ---------------------------------------------------------------------------------
errs = []
for h in (0.02, 0.01, 0.005):
    tr, yr = rk4(damped_rhs, [1.0, 0.0], 5.0, h, 2.0, 0.1)        # wn = 2, zeta = 0.1
    errs.append(np.max(np.abs(yr[:, 0] - exact(tr, 2.0, 0.1, 1.0, 0.0)[0])))
    print(f"h = {h:5.3f}   max error = {errs[-1]:.3e}   x(5) = {yr[-1,0]:.6f}")
print(f"error ratios: {errs[0]/errs[1]:.2f}, {errs[1]/errs[2]:.2f}   (fourth order -> about 16)")


# ==========================================================================
# 8. Energy Dissipation: $dE/dt = -c\dot\theta^2$
# ==========================================================================
# ---------------------------------------------------------------------------------
# 8.1 Energy budget of the three pitch recoveries
# ---------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 4))
for cs in cases:
    E = 0.5 * J * cs["q"]**2 + 0.5 * k * cs["th"]**2               # total mechanical energy (J)
    D = np.concatenate([[0], np.cumsum(0.5 * (cs["c"] * cs["q"][1:]**2 + cs["c"] * cs["q"][:-1]**2) * np.diff(t))])
    ax.plot(t, 1000 * E, color=COL[cs["regime"]], label=f"E(t), {cs['regime']}")
    balance = np.max(np.abs(E + D - E[0])) / E[0]                  # E + dissipated = E0 ?
    print(f"{cs['regime']:>18}: E0 = {1000*E[0]:.3f} mJ, E(4 s) = {1000*E[-1]:.5f} mJ, "
          f"energy never increases: {np.all(np.diff(E) <= 1e-15)}, balance error = {balance:.1e}")
ax.set_xlabel("time (s)"); ax.set_ylabel("energy (mJ)"); ax.legend()
ax.set_title("Mechanical energy is removed by the damper")
plt.show()


# ==========================================================================
# 9. Poles in the $s$-Plane
# ==========================================================================
# ---------------------------------------------------------------------------------
# 9.1 Pole locations
# ---------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.5, 5))
zz = np.linspace(0, 3, 600)
path = np.array([np.roots([1, 2 * z * wn, wn**2]) for z in zz])
ax.plot(path[:, 0].real, path[:, 0].imag, ".", ms=1.5, color="grey")
ax.plot(path[:, 1].real, path[:, 1].imag, ".", ms=1.5, color="grey")
for cs in cases:
    r = np.roots([J, cs["c"], k])
    ax.plot(r.real, r.imag, "x", ms=12, mew=3, color=COL[cs["regime"]], label=f"{cs['regime']}: {np.round(r, 2)}")
ax.axvline(0, color="k", lw=0.8); ax.axhline(0, color="k", lw=0.8)
ax.axvspan(-25, 0, color="green", alpha=0.05)
ax.set_xlim(-24, 2); ax.set_xlabel("Re s (1/s)"); ax.set_ylabel("Im s (rad/s)")
ax.set_title("Poles of the pitch axis (stable: left half-plane)"); ax.legend(fontsize=8, loc="lower left")
plt.show()


# ==========================================================================
# 10. Application: Landing-Gear Shock Absorber
# ==========================================================================
# ---------------------------------------------------------------------------------
# 10.1 Peak compression and peak force against the damping ratio
# ---------------------------------------------------------------------------------
mg, kg, v0g = 0.6, 6000.0, -1.5
wng = np.sqrt(kg / mg)
tg = np.linspace(0, 0.3, 30001)

def gear_peaks(z):
    xg, vg = exact(tg, wng, z, 0.0, v0g)
    cg = 2 * z * np.sqrt(kg * mg)
    return -xg.min(), np.max(-(kg * xg + cg * vg))      # compression (m), force (N)

for z in (0.0, 0.3, 0.5, 1.0, 2.0):
    xm, Fm = gear_peaks(z)
    print(f"zeta = {z:4.2f}   c = {2*z*np.sqrt(kg*mg):6.1f} N s/m   max compression = {1000*xm:6.2f} mm   peak force = {Fm:6.1f} N")
best = minimize_scalar(lambda z: gear_peaks(z)[1], bounds=(0.05, 1.5), method="bounded")
print(f"\nminimum peak force {gear_peaks(best.x)[1]:.1f} N at zeta = {best.x:.3f}")

zz = np.linspace(0.02, 2, 200); res = np.array([gear_peaks(z) for z in zz])
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for z, col in [(0.0, "grey"), (best.x, "#0f7c8c"), (1.0, "#2e8b57"), (2.0, "#6c3483")]:
    ax[0].plot(1000 * tg[:15000], -1000 * exact(tg, wng, z, 0, v0g)[0][:15000], color=col, label=f"ζ = {z:.3g}")
ax[0].set_xlabel("time (ms)"); ax[0].set_ylabel("compression (mm)"); ax[0].legend(); ax[0].set_title("Leg compression")
ax[1].plot(zz, res[:, 1], color="#12355b", label="peak force (N)")
ax[1].plot(zz, 1000 * res[:, 0] * 10, "--", color="#e07a1f", label="peak compression (mm) × 10")
ax[1].axvline(best.x, color="#0f7c8c", ls=":"); ax[1].set_xlabel("ζ"); ax[1].legend(); ax[1].set_title("Design trade-off")
plt.show()


# ==========================================================================
# 11. Application: Camera-Gimbal Damping Tuning
# ==========================================================================
# ---------------------------------------------------------------------------------
# 11.1 Gimbal response for several derivative gains
# ---------------------------------------------------------------------------------
Jg, Kp = 0.002, 0.5
wng2 = np.sqrt(Kp / Jg)
tg2 = np.linspace(0, 4.0, 40001)            # long enough for the lightly damped case to settle
plt.figure(figsize=(10, 4))
for z in (0.1, 0.4, 1 / np.sqrt(2), 1.0, 2.0):
    Kd = 2 * z * np.sqrt(Kp * Jg)                           # derivative gain for this zeta
    xg, _ = exact(tg2, wng2, z, 1.0, 0.0)
    ts = settling_time(tg2, xg, 1.0)
    plt.plot(tg2, xg, label=f"Kd = {1000*Kd:5.1f} mN m s/rad (ζ = {z:.3f}), t_s = {ts:.3f} s")
plt.axhspan(-0.02, 0.02, color="green", alpha=0.12); plt.axhline(0, color="grey", lw=0.8)
plt.xlim(0, 1.0); plt.xlabel("time (s)"); plt.ylabel("tilt error θ/θ0"); plt.legend(fontsize=8)
plt.title(f"Gimbal tuning (ω_n = {wng2:.2f} rad/s, critical Kd = {1000*2*np.sqrt(Kp*Jg):.1f} mN m s/rad)")
plt.show()


# ==========================================================================
# 12. Identifying $\zeta$ from a Decaying Record (synthetic data)
# ==========================================================================
# ---------------------------------------------------------------------------------
# 12.1 SYNTHETIC record + logarithmic decrement by straight-line fit
# ---------------------------------------------------------------------------------
rng = np.random.default_rng(4)                                 # fixed seed: reproducible "data"
wn_true, z_true = 2 * np.pi * 1.2, 0.06
ts_ = np.arange(0, 5, 0.005)
roll = exact(ts_, wn_true, z_true, 10.0, 0.0)[0] + rng.normal(0, 0.12, ts_.size)   # degrees
idx, _ = find_peaks(roll, distance=int(0.6 / (1.2 * 0.005)), height=0.8)
n = np.arange(len(idx)); slope, icpt = np.polyfit(n, np.log(roll[idx]), 1)
delta = -slope
zeta_est = delta / np.sqrt(4 * np.pi**2 + delta**2)
Td = np.mean(np.diff(ts_[idx])); wd_est = 2 * np.pi / Td; wn_est = wd_est / np.sqrt(1 - zeta_est**2)
print("peaks (deg):", np.round(roll[idx], 3))
print(f"delta = {delta:.4f}, zeta = {zeta_est:.4f} (true {z_true}),  wn = {wn_est:.3f} rad/s (true {wn_true:.3f})")
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(ts_, roll, lw=1, label="SYNTHETIC roll record"); ax[0].plot(ts_[idx], roll[idx], "ro", label="peaks")
ax[0].set_xlabel("time (s)"); ax[0].set_ylabel("roll (deg)"); ax[0].legend()
ax[1].plot(n, np.log(roll[idx]), "ro"); ax[1].plot(n, icpt + slope * n, label=f"slope = -δ = {slope:.4f}")
ax[1].set_xlabel("peak number n"); ax[1].set_ylabel("ln x_n"); ax[1].legend()
plt.show()


# ==========================================================================
# 13. Explore: Your Own Drone
# ==========================================================================
# ---------------------------------------------------------------------------------
# 13.1 Re-usable damped-oscillator study
# ---------------------------------------------------------------------------------
def damped_study(m, c, k, x0_deg=15.0, v0_deg=0.0, t_end=4.0, title="my drone"):
    wn, z, disc, reg = classify(m, c, k)
    tt = np.linspace(0, t_end, 4001)
    x, v = exact(tt, wn, z, np.radians(x0_deg), np.radians(v0_deg))
    print(f"{title}: omega_n = {wn:.3f} rad/s, zeta = {z:.3f}, Delta = {disc:.4g}, regime: {reg}")
    print(f"   critical damping c_c = {2*np.sqrt(k*m):.4f};  Q = {1/(2*z) if z > 0 else np.inf:.3f}")
    if z < 1:
        wd = wn * np.sqrt(1 - z**2)
        print(f"   omega_d = {wd:.3f} rad/s, overshoot = {100*np.exp(-np.pi*z/np.sqrt(1-z**2)):.1f} %, "
              f"log decrement = {2*np.pi*z/np.sqrt(1-z**2):.3f}")
    print(f"   2 % settling time = {settling_time(tt, x, np.radians(x0_deg)):.3f} s")
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    ax[0].plot(tt, np.degrees(x), color=COL.get(reg, "k")); ax[0].set_title("angle (deg)")
    if z < 1:
        A = np.degrees(np.hypot(np.radians(x0_deg), (np.radians(v0_deg) + z*wn*np.radians(x0_deg)) / (wn*np.sqrt(1-z**2))))
        ax[0].plot(tt, A * np.exp(-z * wn * tt), "--", color="grey"); ax[0].plot(tt, -A * np.exp(-z * wn * tt), "--", color="grey")
    ax[1].plot(tt, np.degrees(v), color=COL.get(reg, "k")); ax[1].set_title("rate (deg/s)")
    ax[2].plot(np.degrees(x), np.degrees(v), color=COL.get(reg, "k")); ax[2].set_title("phase portrait")
    for a in ax[:2]: a.set_xlabel("t (s)")
    ax[2].set_xlabel("angle (deg)"); plt.suptitle(title); plt.tight_layout(); plt.show()

# Example: mini-project drone (J = 0.045 kg m^2, k = 1.8 N m/rad) with c = 0.35 N m s/rad
damped_study(m=0.045, c=0.35, k=1.8, title="Mini-project: J = 0.045, k = 1.8, c = 0.35")


# ==========================================================================
# 14. Results and Conclusions
# ==========================================================================
