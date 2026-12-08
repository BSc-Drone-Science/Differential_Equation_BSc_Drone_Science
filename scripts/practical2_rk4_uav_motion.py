#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Practical 2: Solution using the Runge–Kutta Method (RK4)
Numerical Solution of Differential Equations & Motion of a UAV under Simple Forces

B.Sc. Drone Science, Semester IV (Minor-6: Practical)
BDSFP4P02: Differential Equations
Course Instructor: Amogh Ujwal Lanjewar

Standalone script generated from the companion notebook
  notebooks/Practical2_RK4_UAV_Motion.ipynb
The code follows the notebook cell by cell; the explanatory text cells are
reduced to section comments. Read the practical manual for the theory.

Run:  python practical2_rk4_uav_motion.py
Needs: Python 3, NumPy, SciPy, SymPy, Matplotlib
       (pip install numpy scipy sympy matplotlib)
Each figure opens in its own window; close it to continue.
"""


# ==========================================================================
# 1. Mathematical Formulation
# ==========================================================================

# ==========================================================================
# 2. Algorithm (RK4, fixed step)
# ==========================================================================

# ==========================================================================
# 4. Set-up
# ==========================================================================
import numpy as np                       # arrays and maths
import matplotlib.pyplot as plt          # plotting
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from scipy.integrate import solve_ivp    # professional ODE solver (used only for comparison)

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3,
                     "lines.linewidth": 2, "font.size": 11})
np.set_printoptions(precision=6, suppress=True)

g = 9.81      # gravitational acceleration (m/s^2)
COLORS = {"Euler": "#c0392b", "Heun": "#e07a1f", "RK4": "#0f7c8c", "exact": "#12355b"}
print("NumPy", np.__version__, "| ready")

# Draw the RK4 flowchart as a figure (purely illustrative).
fig, ax = plt.subplots(figsize=(8, 9)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 12)

def box(x, y, text, fc="white", ec="#0f7c8c", w=5.2, h=0.8, round_=True):
    style = "round,pad=0.05,rounding_size=0.3" if round_ else "square,pad=0.05"
    ax.add_patch(FancyBboxPatch((x - w/2, y - h/2), w, h, boxstyle=style, fc=fc, ec=ec, lw=1.8))
    ax.text(x, y, text, ha="center", va="center", fontsize=10.5,
            color="white" if fc == "#12355b" else "black")

def arrow(p, q):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=16, lw=1.6, color="#12355b"))

box(4, 11.4, "Start", fc="#12355b", ec="#12355b", w=2.4)
box(4, 10.2, r"Input $f(t,y)$, $t_0$, $y_0$, $h$, $N$", fc="#eef4fa", ec="#12355b")
box(4, 9.0, r"$n \leftarrow 0$;  store $(t_0, y_0)$")
ax.add_patch(plt.Polygon([[4, 8.35], [5.6, 7.8], [4, 7.25], [2.4, 7.8]], fc="#fdf0e3", ec="#e07a1f", lw=1.8))
ax.text(4, 7.8, r"$n < N$ ?", ha="center", va="center", fontsize=11)
box(4, 5.9, "$k_1 = f(t_n, y_n)$\n$k_2 = f(t_n+h/2,\\ y_n+hk_1/2)$\n$k_3 = f(t_n+h/2,\\ y_n+hk_2/2)$\n$k_4 = f(t_n+h,\\ y_n+hk_3)$",
    fc="#e7f3f4", h=2.0, w=5.6)
box(4, 3.9, "$y_{n+1} = y_n + \\frac{h}{6}(k_1+2k_2+2k_3+k_4)$\n$t_{n+1} = t_n + h$", h=1.2, w=5.6)
box(4, 2.5, r"store $(t_{n+1}, y_{n+1})$;  $n \leftarrow n+1$", w=5.6)
box(8.3, 7.8, "Output table\nand plots", fc="#eef4fa", ec="#12355b", w=2.6, h=1.0)
box(8.3, 6.3, "Stop", fc="#12355b", ec="#12355b", w=2.0)
for p, q in [((4, 11.0), (4, 10.6)), ((4, 9.8), (4, 9.4)), ((4, 8.6), (4, 8.35)), ((4, 7.25), (4, 6.9)),
             ((4, 4.9), (4, 4.5)), ((4, 3.3), (4, 2.9)), ((5.6, 7.8), (7.0, 7.8)), ((8.3, 7.3), (8.3, 6.7))]:
    arrow(p, q)
ax.plot([1.2, 0.6, 0.6], [2.5, 2.5, 7.8], color="#12355b", lw=1.6); arrow((0.6, 7.8), (2.4, 7.8))
ax.text(4.2, 7.05, "Yes", fontsize=10); ax.text(6.1, 7.95, "No", fontsize=10)
ax.set_title("Flowchart of the fixed-step RK4 algorithm", fontsize=13, color="#12355b")
plt.show()


# ==========================================================================
# 5. Implementing the methods from scratch
# ==========================================================================
def euler_step(f, t, y, h):
    # Euler: follow the slope at the START of the step for the whole step.
    return y + h * f(t, y)


def heun_step(f, t, y, h):
    # Heun / improved Euler (RK2): predictor-corrector.
    k1 = f(t, y)                     # slope at the start
    k2 = f(t + h, y + h * k1)        # slope at the Euler-predicted end point
    return y + h / 2 * (k1 + k2)     # average the two slopes


def rk4_step(f, t, y, h):
    # Classical fourth-order Runge-Kutta step.
    k1 = f(t,         y)                      # slope at the start of the interval
    k2 = f(t + h / 2, y + h / 2 * k1)         # slope at the midpoint, reached using k1
    k3 = f(t + h / 2, y + h / 2 * k2)         # slope at the midpoint, reached using k2
    k4 = f(t + h,     y + h * k3)             # slope at the end, reached using k3
    return y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)   # weighted average 1:2:2:1


def solve(step, f, t0, y0, h, n_steps):
    # Generic fixed-step driver: returns the time grid t and an array Y with one row per grid point.
    y = np.atleast_1d(np.asarray(y0, dtype=float))   # make sure the state is a float array
    t = t0 + h * np.arange(n_steps + 1)               # t_n = t0 + n h
    Y = np.empty((n_steps + 1, y.size))               # storage for all states
    Y[0] = y                                          # initial condition
    for n in range(n_steps):                          # the time-stepping loop
        Y[n + 1] = step(f, t[n], Y[n], h)
    return t, Y

STEPPERS = {"Euler": euler_step, "Heun": heun_step, "RK4": rk4_step}
print("Steppers defined:", list(STEPPERS))


# ==========================================================================
# 6. Hand-calculation check: $y' = t + y$, $y(0) = 1$, $h = 0.1$
# ==========================================================================
f_lin = lambda t, y: t + y                 # right-hand side f(t, y) = t + y
exact_lin = lambda t: 2 * np.exp(t) - t - 1

t, y, h = 0.0, 1.0, 0.1
print(f"{'n':>2} {'t_n':>5} {'y_n':>10} {'k1':>10} {'k2':>10} {'k3':>10} {'k4':>10} {'y_n+1':>10} {'exact':>10}")
for n in range(3):
    k1 = f_lin(t, y)
    k2 = f_lin(t + h/2, y + h/2 * k1)
    k3 = f_lin(t + h/2, y + h/2 * k2)
    k4 = f_lin(t + h,   y + h * k3)
    y_new = y + h/6 * (k1 + 2*k2 + 2*k3 + k4)
    print(f"{n:>2} {t:>5.1f} {y:>10.6f} {k1:>10.6f} {k2:>10.6f} {k3:>10.6f} {k4:>10.6f} {y_new:>10.6f} {exact_lin(t+h):>10.6f}")
    t, y = t + h, y_new

assert abs(y - 1.399717) < 1e-6, "RK4 result does not match the hand calculation"
print("\n[OK] Matches the hand calculation in the manual: y(0.3) ≈ 1.399717")


# ==========================================================================
# Euler vs Heun vs RK4 on the same problem
# ==========================================================================
tt = np.linspace(0, 2, 400)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(tt, exact_lin(tt), color=COLORS["exact"], label="exact")
for name, step in STEPPERS.items():
    t, Y = solve(step, f_lin, 0, 1, 0.2, 10)
    err = np.abs(Y[:, 0] - exact_lin(t))
    ax[0].plot(t, Y[:, 0], "o--", ms=4, lw=1.2, color=COLORS[name], label=name)
    ax[1].semilogy(t[1:], err[1:], "o-", ms=4, color=COLORS[name], label=name)
    print(f"{name:5s}: y(2) = {Y[-1,0]:.6f}   error = {err[-1]:.2e}")
print(f"exact: y(2) = {exact_lin(2):.6f}")
ax[0].set(xlabel="t", ylabel="y", title="Solutions, h = 0.2"); ax[0].legend()
ax[1].set(xlabel="t", ylabel="|error|", title="Global error (log scale)"); ax[1].legend()
plt.tight_layout(); plt.show()


# ==========================================================================
# 7. Drone model: vertical climb under gravity, thrust and quadratic drag
# ==========================================================================
# ---- standard drone parameters (SI units) ----
m = 1.5      # mass (kg)
T = 20.0     # constant thrust (N)
k = 0.05     # quadratic drag coefficient 0.5*rho*Cd*A (kg/m)

a = (T - m * g) / m      # net upward acceleration at zero speed (m/s^2)
b = k / m                # drag parameter (1/m)
vT = np.sqrt(a / b)      # terminal velocity (m/s)
w = np.sqrt(a * b)       # rate constant (1/s)
print(f"a = {a:.4f} m/s^2,  b = {b:.5f} 1/m,  terminal velocity vT = {vT:.3f} m/s,  omega = {w:.4f} 1/s")


def climb(t, s):
    # Right-hand side of the climb model. State s = [z, v]; returns [dz/dt, dv/dt].
    z, v = s
    return np.array([v, a - b * v * abs(v)])


def climb_exact(t):
    # Exact altitude and velocity for a climb that starts from rest.
    return np.log(np.cosh(w * t)) / b, vT * np.tanh(w * t)


# ==========================================================================
# 7.1 Position and velocity vs time: Euler vs RK4 vs exact ($h = 1$ s)
# ==========================================================================
h, t_end = 1.0, 10.0
N = int(round(t_end / h))
t, Y_eul = solve(euler_step, climb, 0, [0, 0], h, N)
t, Y_rk4 = solve(rk4_step,   climb, 0, [0, 0], h, N)
z_ex, v_ex = climb_exact(t)

print(f"{'t':>4} | {'z Euler':>9} {'z RK4':>9} {'z exact':>9} | {'v Euler':>8} {'v RK4':>8} {'v exact':>8}")
for i in range(N + 1):
    print(f"{t[i]:4.0f} | {Y_eul[i,0]:9.4f} {Y_rk4[i,0]:9.4f} {z_ex[i]:9.4f} | {Y_eul[i,1]:8.4f} {Y_rk4[i,1]:8.4f} {v_ex[i]:8.4f}")

tt = np.linspace(0, t_end, 400); zz, vv = climb_exact(tt)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(tt, zz, color=COLORS["exact"], label="exact")
ax[0].plot(t, Y_eul[:, 0], "s--", color=COLORS["Euler"], label="Euler")
ax[0].plot(t, Y_rk4[:, 0], "o--", color=COLORS["RK4"], label="RK4")
ax[0].set(xlabel="t (s)", ylabel="altitude z (m)", title="Position vs time (h = 1 s)"); ax[0].legend()
ax[1].plot(tt, vv, color=COLORS["exact"], label="exact")
ax[1].plot(t, Y_eul[:, 1], "s--", color=COLORS["Euler"], label="Euler")
ax[1].plot(t, Y_rk4[:, 1], "o--", color=COLORS["RK4"], label="RK4")
ax[1].axhline(vT, ls=":", color="grey", label=f"v_T = {vT:.2f} m/s")
ax[1].set(xlabel="t (s)", ylabel="velocity v (m/s)", title="Velocity vs time (h = 1 s)"); ax[1].legend()
plt.tight_layout(); plt.show()

print(f"\nAltitude error at t = 10 s:  Euler {abs(Y_eul[-1,0]-z_ex[-1]):.3f} m,  RK4 {abs(Y_rk4[-1,0]-z_ex[-1])*1000:.2f} mm")


# ==========================================================================
# 7.2 Comparison with scipy.integrate.solve_ivp
# ==========================================================================
sol = solve_ivp(climb, (0, t_end), [0, 0], method="RK45", rtol=1e-10, atol=1e-12, t_eval=t)
diff = np.max(np.abs(Y_rk4.T - sol.y))
print(f"solve_ivp used {sol.nfev} function evaluations")
print(f"max |our RK4 (h=1) - solve_ivp| = {diff:.2e}")
print(f"max |solve_ivp - exact|          = {np.max(np.abs(sol.y[0] - z_ex)):.2e}")

# A finer RK4 run agrees with solve_ivp to many digits:
t_f, Y_f = solve(rk4_step, climb, 0, [0, 0], 0.05, 200)
sol_f = solve_ivp(climb, (0, t_end), [0, 0], rtol=1e-11, atol=1e-12, t_eval=t_f)
print(f"max |our RK4 (h=0.05) - solve_ivp| = {np.max(np.abs(Y_f.T - sol_f.y)):.2e}")
assert np.max(np.abs(Y_f.T - sol_f.y)) < 1e-6


# ==========================================================================
# 8. Error convergence: error vs step size
# ==========================================================================
hs = np.array([2.0, 1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125])
errors = {}
for name, step in STEPPERS.items():
    e = []
    for h in hs:
        t, Y = solve(step, climb, 0, [0, 0], h, int(round(t_end / h)))
        e.append(np.max(np.abs(Y[:, 0] - climb_exact(t)[0])))
    errors[name] = np.array(e)

print(f"{'h':>8} | " + " | ".join(f"{n:>10} {'p':>5}" for n in STEPPERS))
for i, h in enumerate(hs):
    row = []
    for n in STEPPERS:
        p = "" if i == 0 else f"{np.log2(errors[n][i-1] / errors[n][i]):5.2f}"
        row.append(f"{errors[n][i]:10.3e} {p:>5}")
    print(f"{h:8.5f} | " + " | ".join(row))

fig, ax = plt.subplots(figsize=(7, 5))
for (name, e), p in zip(errors.items(), [1, 2, 4]):
    ax.loglog(hs, e, "o-", color=COLORS[name], label=f"{name}")
    ax.loglog(hs, e[3] * (hs / hs[3])**p, ":", color=COLORS[name], lw=1)   # reference slope
    ax.text(hs[0] * 1.1, e[3] * (hs[0] / hs[3])**p, f"slope {p}", color=COLORS[name])
ax.set(xlabel="step size h (s)", ylabel="max altitude error (m)", title="Error vs step size (log–log)")
ax.legend(); plt.show()

p_rk4 = np.log2(errors["RK4"][-2] / errors["RK4"][-1])
assert 3.8 < p_rk4 < 4.2, "RK4 should be fourth order"
print(f"[OK] Observed RK4 order on the finest grids: p = {p_rk4:.3f}")


# ==========================================================================
# 8.1 Convergence of the trajectories as $h$ is reduced
# ==========================================================================
fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for j, name in enumerate(["Euler", "RK4"]):
    ax[j].plot(tt, zz, color=COLORS["exact"], lw=3, label="exact")
    for h, ls in [(2.0, ":"), (1.0, "--"), (0.5, "-."), (0.25, "-")]:
        t, Y = solve(STEPPERS[name], climb, 0, [0, 0], h, int(round(t_end / h)))
        ax[j].plot(t, Y[:, 0], ls, marker=".", color=COLORS[name], lw=1.3, label=f"h = {h}")
    ax[j].set(xlabel="t (s)", title=f"{name}: effect of step size"); ax[j].legend()
ax[0].set_ylabel("altitude z (m)")
plt.tight_layout(); plt.show()


# ==========================================================================
# 9. More UAV scenarios
# ==========================================================================
def fall(t, s):
    z, v = s
    return np.array([v, -g - b * v * abs(v)])   # drag points up when v < 0

vT_fall = np.sqrt(g / b)
fall_exact = lambda t: (100 - np.log(np.cosh(g * t / vT_fall)) / b, -vT_fall * np.tanh(g * t / vT_fall))

t, Y = solve(rk4_step, fall, 0, [100, 0], 0.5, 12)
t2, Y2 = solve(euler_step, fall, 0, [100, 0], 0.5, 12)
tt6 = np.linspace(0, 6, 300); ze, ve = fall_exact(tt6)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(tt6, ze, color=COLORS["exact"], label="exact"); ax[0].plot(t, Y[:, 0], "o--", color=COLORS["RK4"], label="RK4")
ax[0].plot(t2, Y2[:, 0], "s--", color=COLORS["Euler"], label="Euler"); ax[0].plot(tt6, 100 - 0.5*g*tt6**2, ":", color="grey", label="no drag")
ax[0].set(xlabel="t (s)", ylabel="height (m)", ylim=(0, 105), title="Falling from 100 m (h = 0.5 s)"); ax[0].legend()
ax[1].plot(tt6, -ve, color=COLORS["exact"], label="exact"); ax[1].plot(t, -Y[:, 1], "o--", color=COLORS["RK4"], label="RK4")
ax[1].plot(t2, -Y2[:, 1], "s--", color=COLORS["Euler"], label="Euler"); ax[1].axhline(vT_fall, ls=":", color="grey")
ax[1].set(xlabel="t (s)", ylabel="falling speed (m/s)", title=f"Terminal speed {vT_fall:.2f} m/s"); ax[1].legend()
plt.tight_layout(); plt.show()

t_imp = vT_fall / g * np.arccosh(np.exp(100 * b))
print(f"Exact impact time {t_imp:.4f} s, impact speed {vT_fall*np.tanh(g*t_imp/vT_fall):.3f} m/s")


# ==========================================================================
# 9.2 Horizontal motion: coasting with the thrust off
# ==========================================================================
u0 = 12.0
def coast(t, s):
    x, u = s
    return np.array([u, -b * u * abs(u)])
coast_exact = lambda t: (np.log(1 + b*u0*t) / b, u0 / (1 + b*u0*t))

t, Yr = solve(rk4_step, coast, 0, [0, u0], 2.0, 10)
t, Ye = solve(euler_step, coast, 0, [0, u0], 2.0, 10)
tt20 = np.linspace(0, 20, 300); xe, ue = coast_exact(tt20)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(tt20, ue, color=COLORS["exact"], label="exact"); ax[0].plot(t, Yr[:, 1], "o--", color=COLORS["RK4"], label="RK4")
ax[0].plot(t, Ye[:, 1], "s--", color=COLORS["Euler"], label="Euler"); ax[0].set(xlabel="t (s)", ylabel="u (m/s)", title="Forward speed (h = 2 s)"); ax[0].legend()
ax[1].plot(tt20, xe, color=COLORS["exact"], label="exact"); ax[1].plot(t, Yr[:, 0], "o--", color=COLORS["RK4"], label="RK4")
ax[1].plot(t, Ye[:, 0], "s--", color=COLORS["Euler"], label="Euler"); ax[1].set(xlabel="t (s)", ylabel="x (m)", title="Distance travelled"); ax[1].legend()
plt.tight_layout(); plt.show()
print(f"u(20): Euler {Ye[-1,1]:.4f}, RK4 {Yr[-1,1]:.4f}, exact {coast_exact(20)[1]:.4f} m/s")


# ==========================================================================
# 9.3 Ramped (time-varying) thrust: no exact solution
# ==========================================================================
def thrust(t):
    return np.minimum(m * g + 1.0 * t, 25.0)       # ramp at 1 N/s, capped at 25 N

def ramp(t, s):
    z, v = s
    return np.array([v, (thrust(t) - m * g - k * v * abs(v)) / m])

t, Y = solve(rk4_step, ramp, 0, [0, 0], 0.1, 150)
ref = solve_ivp(ramp, (0, 15), [0, 0], method="DOP853", rtol=1e-11, atol=1e-12, t_eval=t)
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
ax[0].plot(t, thrust(t), color="#2e8b57"); ax[0].axhline(m*g, ls=":", color="grey"); ax[0].set(xlabel="t (s)", ylabel="T (N)", title="Thrust profile")
ax[1].plot(t, ref.y[1], color=COLORS["exact"], lw=4, alpha=0.4, label="solve_ivp"); ax[1].plot(t, Y[:, 1], "--", color=COLORS["RK4"], label="RK4 h=0.1")
ax[1].set(xlabel="t (s)", ylabel="v (m/s)", title="Velocity"); ax[1].legend()
ax[2].semilogy(t[1:], np.abs(Y[1:, 0] - ref.y[0, 1:]) + 1e-16, label="altitude")
ax[2].semilogy(t[1:], np.abs(Y[1:, 1] - ref.y[1, 1:]) + 1e-16, label="velocity")
ax[2].set(xlabel="t (s)", title="|RK4 − solve_ivp|"); ax[2].legend()
plt.tight_layout(); plt.show()
print(f"t = 15 s:  RK4 z = {Y[-1,0]:.4f} m, v = {Y[-1,1]:.4f} m/s   |   reference z = {ref.y[0,-1]:.4f}, v = {ref.y[1,-1]:.4f}")


# ==========================================================================
# 9.4 Two-dimensional pitched flight
# ==========================================================================
theta, T2 = np.radians(20), 19.0
def flight2d(t, s):
    x, z, u, w_ = s
    V = np.hypot(u, w_)                               # airspeed
    return np.array([u, w_,
                     (T2 * np.sin(theta) - k * V * u) / m,
                     (T2 * np.cos(theta) - m * g - k * V * w_) / m])

t, S = solve(rk4_step, flight2d, 0, [0, 0, 0, 0], 0.05, 400)
ref = solve_ivp(flight2d, (0, 20), [0, 0, 0, 0], method="DOP853", rtol=1e-11, atol=1e-12, t_eval=t)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(ref.y[0], ref.y[1], color=COLORS["exact"], lw=4, alpha=0.4, label="solve_ivp"); ax[0].plot(S[:, 0], S[:, 1], "--", color=COLORS["RK4"], label="RK4")
ax[0].set(xlabel="x (m)", ylabel="z (m)", title="Flight path"); ax[0].legend()
ax[1].plot(t, S[:, 2], label="u (forward)"); ax[1].plot(t, S[:, 3], label="w (vertical)"); ax[1].plot(t, np.hypot(S[:, 2], S[:, 3]), "--", label="speed")
ax[1].set(xlabel="t (s)", ylabel="m/s", title="Velocity components"); ax[1].legend()
plt.tight_layout(); plt.show()
print(f"max |RK4 - solve_ivp| = {np.max(np.abs(S - ref.y.T)):.1e};  final u = {S[-1,2]:.3f}, w = {S[-1,3]:.3f} m/s")


# ==========================================================================
# 10. Numerical stability
# ==========================================================================
lam = -10.0
f_test = lambda t, y: lam * y
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for j, (name, hlist) in enumerate([("Euler", [0.05, 0.15, 0.21]), ("RK4", [0.1, 0.25, 0.29])]):
    ax[j].plot(np.linspace(0, 3, 300), np.exp(lam*np.linspace(0, 3, 300)), color=COLORS["exact"], label="exact")
    for h, ls in zip(hlist, ["-", "--", ":"]):
        t, Y = solve(STEPPERS[name], f_test, 0, 1.0, h, int(round(3 / h)))
        ax[j].plot(t, Y[:, 0], ls, marker=".", color=COLORS[name], label=f"h={h} (hλ={h*lam:.2f})")
    ax[j].set(ylim=(-2.5, 2.5), xlabel="t", title=f"{name} on y' = -10y"); ax[j].legend(fontsize=8)
plt.tight_layout(); plt.show()

R = lambda x: 1 + x + x**2/2 + x**3/6 + x**4/24
from scipy.optimize import brentq
print("RK4 real stability boundary:", round(brentq(lambda x: R(x) - 1, -3, -2.5), 4))


# ==========================================================================
# 11. Result
# ==========================================================================
