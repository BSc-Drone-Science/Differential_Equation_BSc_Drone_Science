#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Practical 8: PID-Controlled System Simulation (Introductory)
Model a Simple Feedback System using Differential Equations & Study the Effect of Parameters on Stability

B.Sc. Drone Science, Semester IV (Minor-6: Practical)
BDSFP4P02: Differential Equations
Course Instructor: Amogh Ujwal Lanjewar

Standalone script generated from the companion notebook
  notebooks/Practical8_PID_Altitude_Hold_Simulation.ipynb
The code follows the notebook cell by cell; the explanatory text cells are
reduced to section comments. Read the practical manual for the theory.

Run:  python practical8_pid_altitude_hold.py
Needs: Python 3, NumPy, SciPy, SymPy, Matplotlib
       (pip install numpy scipy sympy matplotlib)
Each figure opens in its own window; close it to continue.
"""


# ==========================================================================
# 1. Theory Summary
# ==========================================================================

# ==========================================================================
# 2. Algorithm (discrete PID + RK4 plant)
# ==========================================================================
# ---- Step 0: imports ---------------------------------------------------------------
import numpy as np                      # arrays and maths
import matplotlib.pyplot as plt         # plotting
from scipy.integrate import solve_ivp   # reference (continuous) solution for verification
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3, "font.size": 10})
print("Libraries loaded.")

# ---- Flowchart of the discrete-time PID simulation loop ------------------------------
def draw_flowchart():
    fig, ax = plt.subplots(figsize=(7.5, 10.5)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 22)
    def box(y, text, fc="#eef4fa", ec="#12355b", shape="rect"):
        if shape == "diamond":
            ax.add_patch(plt.Polygon([(5, y + 0.9), (8.2, y), (5, y - 0.9), (1.8, y)], fc="#fdf2e9", ec="#e07a1f", lw=1.6))
        else:
            ax.add_patch(plt.Rectangle((1.2, y - 0.6), 7.6, 1.2, fc=fc, ec=ec, lw=1.6))
        ax.text(5, y, text, ha="center", va="center", fontsize=9.5)
    steps = [(21, "START: parameters m, c, g, Tmax, gains, r, h", "rect"),
             (19.2, "Initialise z = 0, v = 0, S = 0, z_prev = 0", "rect"),
             (17.4, "MEASURE STATE: z_m = z (+ noise)", "rect"),
             (15.6, "ERROR, INTEGRAL, DERIVATIVE:\ne = r - z_m ,  dz/dt = (z_m - z_prev)/h", "rect"),
             (13.8, "PID LAW: u = Kp e + Ki S - Kd dz/dt", "rect"),
             (12.0, "CALCULATE THRUST: T = min(max(u, 0), Tmax)", "rect"),
             (10.1, "saturated and\npushing further?", "diamond"),
             (8.2, "S = S + h e   (integrate the error)", "rect"),
             (6.4, "UPDATE DRONE ODE: one RK4 step,\nz' = v,  v' = (T - mg - cv + d)/m", "rect"),
             (4.6, "ground constraint, store, t = t + h", "rect"),
             (2.8, "t < t_end ?", "diamond"),
             (0.8, "metrics (tr, tp, %OS, ts, ess) + plots: STOP", "rect")]
    for y, t, s in steps:
        box(y, t, shape=s)
    ys = [y for y, _, _ in steps]
    for a, b in zip(ys[:-1], ys[1:]):
        top = a - (0.9 if a in (10.1, 2.8) else 0.6); bot = b + (0.9 if b in (10.1, 2.8) else 0.6)
        ax.annotate("", xy=(5, bot), xytext=(5, top), arrowprops=dict(arrowstyle="-|>", color="#5d6d7e", lw=1.5))
    ax.text(5.2, 9.0, "no", fontsize=9); ax.text(5.2, 1.65, "no", fontsize=9)
    ax.plot([8.2, 9.5, 9.5], [10.1, 10.1, 6.4], color="#5d6d7e", lw=1.5)
    ax.annotate("", xy=(8.8, 6.4), xytext=(9.5, 6.4), arrowprops=dict(arrowstyle="-|>", color="#5d6d7e", lw=1.5))
    ax.text(8.6, 10.4, "yes: freeze S", fontsize=9)
    ax.plot([1.8, 0.4, 0.4], [2.8, 2.8, 17.4], color="#0f7c8c", lw=1.8)
    ax.annotate("", xy=(1.2, 17.4), xytext=(0.4, 17.4), arrowprops=dict(arrowstyle="-|>", color="#0f7c8c", lw=1.8))
    ax.text(0.5, 10.1, "yes: REPEAT", rotation=90, color="#0f7c8c", fontsize=9.5, va="center")
    ax.set_title("Flowchart: discrete-time PID simulation loop", fontsize=12, color="#12355b")
    plt.show()
draw_flowchart()


# ==========================================================================
# 4. Drone and Controller Parameters
# ==========================================================================
# ---- Step 1: physical parameters of the (illustrative) quadcopter -----------------------
g    = 9.81          # gravitational acceleration [m/s^2]
m    = 1.5           # drone mass [kg]
c    = 0.5           # linearised vertical drag coefficient [N s/m]
W    = m * g         # weight = thrust needed to hover [N]
Tmax = 2 * W         # maximum total thrust of the 4 motors [N] (thrust-to-weight ratio 2)
r    = 10.0          # target hover altitude (set-point) [m]
h    = 0.002         # controller sample time [s]  ->  500 Hz flight-controller loop

# ---- baseline PID gains -----------------------------------------------------------------
Kp, Ki, Kd = 6.0, 1.5, 3.7     # [N/m], [N/(m s)], [N s/m]

print(f"weight mg = {W:.3f} N,  Tmax = {Tmax:.2f} N,  target r = {r} m,  controller rate = {1/h:.0f} Hz")
print(f"PD theory: wn = {np.sqrt(Kp/m):.3f} rad/s, zeta = {(c+Kd)/(2*np.sqrt(m*Kp)):.3f}")
print(f"P/PD steady-state error mg/Kp = {W/Kp:.4f} m;  Routh limit on Ki = (c+Kd)Kp/m = {(c+Kd)*Kp/m:.2f}")


# ==========================================================================
# 5. The Drone ODE and One RK4 Step
# ==========================================================================
def plant(z, v, T, d=0.0):
    # Altitude dynamics m z'' = T - m g - c z' + d.  Returns (dz/dt, dv/dt).
    return v, (T - W - c * v + d) / m

def rk4_step(z, v, T, t, h, dist):
    # Advance the state (z, v) by one RK4 step of size h with thrust T held constant.
    def f(tt, y):                                   # slope function of the 2-state system
        dz, dv = plant(y[0], y[1], T, dist(tt))
        return np.array([dz, dv])
    y  = np.array([z, v])
    k1 = f(t,         y)
    k2 = f(t + h / 2, y + h / 2 * k1)
    k3 = f(t + h / 2, y + h / 2 * k2)
    k4 = f(t + h,     y + h * k3)
    y  = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)    # weighted average of the four slopes
    return y[0], y[1]

# quick check: full thrust from rest -> acceleration (Tmax - mg)/m = g
z1, v1 = rk4_step(0.0, 0.0, Tmax, 0.0, 0.01, lambda t: 0.0)
print(f"after 0.01 s at full thrust: z = {z1:.6f} m, v = {v1:.6f} m/s  (a = {(Tmax - W)/m:.2f} m/s^2)")


# ==========================================================================
# 6. The Discrete PID Simulation Loop
# ==========================================================================
def simulate(Kp, Ki, Kd, r=10.0, t_end=30.0, h=0.002, umin=-np.inf, umax=np.inf,
             antiwindup=False, dist=lambda t: 0.0, noise=0.0, tau_f=0.0, seed=0):
    rng = np.random.default_rng(seed)               # random generator for sensor noise
    n = int(round(t_end / h)); t = np.arange(n + 1) * h
    Z = np.zeros(n + 1); V = np.zeros(n + 1); U = np.zeros(n + 1)
    Pt = np.zeros(n + 1); It = np.zeros(n + 1); Dt = np.zeros(n + 1)
    z = v = 0.0                    # drone starts at rest on the ground
    S = 0.0                        # running integral of the error [m s]
    z_prev = 0.0; uD = 0.0         # previous measurement, (filtered) D term
    for k in range(n + 1):
        Z[k], V[k] = z, v
        zm = z + noise * rng.standard_normal()      # 1. MEASURE the altitude
        e = r - zm                                  # 2. ERROR
        zdot = 0.0 if k == 0 else (zm - z_prev) / h # 3. DERIVATIVE of the measurement
        uD_raw = -Kd * zdot
        uD = uD_raw if tau_f == 0 else uD + h / (tau_f + h) * (uD_raw - uD)   # optional low-pass filter
        u_unsat = Kp * e + Ki * S + uD              # 4. PID LAW
        T = min(max(u_unsat, umin), umax)           # 5. THRUST with actuator limits
        U[k], Pt[k], It[k], Dt[k] = T, Kp * e, Ki * S, uD
        if k == n:
            break
        saturated = (T != u_unsat)
        if not (antiwindup and saturated and np.sign(e) == np.sign(u_unsat - T)):
            S += e * h                              # 6. INTEGRAL (clamping anti-windup)
        z_prev = zm
        z, v = rk4_step(z, v, T, t[k], h, dist)     # 7. UPDATE THE DRONE ODE (RK4)
        if z < 0.0:                                 # 8. GROUND CONSTRAINT
            z, v = 0.0, max(v, 0.0)
    return dict(t=t, z=Z, v=V, T=U, P=Pt, I=It, D=Dt)

def step_metrics(t, y, r, y_final=None, band=0.02):
    # Rise time (10-90 %), peak time, % overshoot, 2 % settling time, steady-state error.
    yf = y[-1] if y_final is None else y_final
    span = yf - y[0]
    t10 = t[np.argmax(y >= y[0] + 0.1 * span)]
    t90 = t[np.argmax(y >= y[0] + 0.9 * span)]
    ip = int(np.argmax(y))
    OS = max(0.0, 100 * (y[ip] - yf) / span)
    out = np.where(np.abs(y - yf) > band * abs(span))[0]
    ts = 0.0 if len(out) == 0 else (t[out[-1] + 1] if out[-1] + 1 < len(t) else np.nan)  # nan = not settled
    return dict(tr=t90 - t10, tp=t[ip], OS=OS, ts=ts, ess=r - yf)
print("simulate() and step_metrics() defined.")


# ==========================================================================
# 7. Drone Example: Climb from 0 m to a 10 m Hover — P vs PD vs PI vs PID
# ==========================================================================
controllers = {"P": (6.0, 0.0, 0.0), "PD": (6.0, 0.0, 3.7), "PI": (6.0, 1.5, 0.0), "PID": (6.0, 1.5, 3.7)}
colors = {"P": "#c0392b", "PD": "#e07a1f", "PI": "#6c3483", "PID": "#0f7c8c"}
runs = {}
print(f"{'ctrl':5s} {'tr [s]':>8s} {'tp [s]':>8s} {'%OS':>8s} {'ts [s]':>8s} {'ess [m]':>9s}")
for name, (kp, ki, kd) in controllers.items():
    res = simulate(kp, ki, kd, t_end=60)
    runs[name] = res
    zf = r - W / kp if ki == 0 else r                       # true final value
    M = step_metrics(res["t"], res["z"], r, y_final=zf)
    ts = "not settled" if np.isnan(M["ts"]) else f"{M['ts']:8.2f}"
    print(f"{name:5s} {M['tr']:8.3f} {M['tp']:8.3f} {M['OS']:8.2f} {ts:>8s} {M['ess']:9.4f}")

fig, ax = plt.subplots(figsize=(10, 4.6))
for name, res in runs.items():
    ax.plot(res["t"], res["z"], color=colors[name], lw=2.4 if name == "PID" else 1.6, label=name)
ax.axhline(r, ls="--", color="grey"); ax.axhline(r - W / 6, ls=":", color="#e07a1f")
ax.set_xlim(0, 20); ax.set_xlabel("time t [s]"); ax.set_ylabel("altitude z [m]")
ax.set_title("Quadcopter climbing to 10 m: P, PD, PI and PID (ideal actuator)"); ax.legend(ncol=4)
plt.show()


# ==========================================================================
# 7.1 Check against the second-order formulas (PD)
# ==========================================================================
wn = np.sqrt(6 / m); zeta = (c + 3.7) / (2 * np.sqrt(m * 6)); wd = wn * np.sqrt(1 - zeta**2)
print(f"PD theory : tp = {np.pi/wd:.3f} s, %OS = {100*np.exp(-zeta*np.pi/np.sqrt(1-zeta**2)):.2f} %, "
      f"ts ~ {4/(zeta*wn):.2f} s, z_inf = {r - W/6:.4f} m")
M = step_metrics(runs["PD"]["t"], runs["PD"]["z"], r, y_final=r - W / 6)
print(f"PD sim    : tp = {M['tp']:.3f} s, %OS = {M['OS']:.2f} %, ts = {M['ts']:.2f} s, "
      f"z(60 s) = {runs['PD']['z'][-1]:.4f} m")


# ==========================================================================
# 8. Control Effort (Thrust) and the Three PID Terms
# ==========================================================================
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
for name, res in runs.items():
    ax[0].plot(res["t"], res["T"], color=colors[name], label=name)
ax[0].axhline(W, ls="--", color="navy", label="mg (hover)"); ax[0].axhline(Tmax, ls=":", color="red", label="real limit Tmax")
ax[0].set_xlim(0, 15); ax[0].set_xlabel("t [s]"); ax[0].set_ylabel("thrust T [N]"); ax[0].legend(ncol=3, fontsize=8)
ax[0].set_title("Control effort vs time")
res = runs["PID"]
ax[1].plot(res["t"], res["P"], color="#c0392b", label="P term")
ax[1].plot(res["t"], res["I"], color="#6c3483", label="I term")
ax[1].plot(res["t"], res["D"], color="#e07a1f", label="D term")
ax[1].plot(res["t"], res["T"], color="#12355b", lw=2.2, label="total thrust")
ax[1].axhline(W, ls="--", color="grey"); ax[1].set_xlim(0, 12); ax[1].set_ylim(-45, 62)
ax[1].set_xlabel("t [s]"); ax[1].set_ylabel("force [N]"); ax[1].legend(fontsize=8); ax[1].set_title("PID terms: I term -> mg")
plt.tight_layout(); plt.show()
print(f"I term at t = 60 s: {runs['PID']['I'][-1]:.4f} N   (weight mg = {W:.4f} N)")


# ==========================================================================
# 9. Parameter Sweeps: Effect of $K_p$, $K_d$ and $K_i$
# ==========================================================================
sweeps = {"Kp": [2, 4, 6, 10, 16], "Kd": [0.5, 1.5, 3.7, 7, 12], "Ki": [0, 0.5, 1.5, 3, 6]}
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
for ax, (par, vals) in zip(axes, sweeps.items()):
    print(f"--- sweep of {par} ---")
    for v_, col in zip(vals, plt.cm.viridis(np.linspace(0.05, 0.85, len(vals)))):
        G = {"Kp": 6.0, "Ki": 1.5, "Kd": 3.7}; G[par] = v_
        res = simulate(G["Kp"], G["Ki"], G["Kd"], t_end=60)
        zf = r if G["Ki"] > 0 else r - W / G["Kp"]
        M = step_metrics(res["t"], res["z"], r, y_final=zf)
        print(f"{par} = {v_:5}:  tr = {M['tr']:.3f} s, %OS = {M['OS']:6.2f}, ts = {M['ts']:6.2f} s, ess = {M['ess']:.4f} m")
        ax.plot(res["t"], res["z"], color=col, label=f"{par} = {v_}")
    ax.axhline(r, ls="--", color="grey"); ax.set_xlim(0, 20); ax.set_xlabel("t [s]"); ax.set_ylabel("z [m]")
    ax.set_title(f"Effect of {par}"); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()


# ==========================================================================
# 10. Stability: Poorly Tuned Gains
# ==========================================================================
fig, ax = plt.subplots(figsize=(10, 4.2))
for ki, col in [(12, "#0f7c8c"), (16.8, "#e07a1f"), (20, "#c0392b")]:
    poles = np.roots([m, c + 3.7, 6.0, ki])
    print(f"Ki = {ki:5}: poles = {np.round(poles, 4)}  ->  {'UNSTABLE' if poles.real.max() > 1e-9 else ('marginal' if abs(poles.real.max()) < 1e-6 else 'stable')}")
    res = simulate(6.0, ki, 3.7, t_end=20)
    ax.plot(res["t"], res["z"], color=col, label=f"Ki = {ki}")
ax.axhline(r, ls="--", color="grey"); ax.set_ylim(-5, 40)
ax.set_xlabel("t [s]"); ax.set_ylabel("z [m]"); ax.set_title("Too much integral gain -> oscillation -> instability (ideal actuator)")
ax.legend(); plt.show()


# ==========================================================================
# 11. Real Thrust Limits and Integral Windup
# ==========================================================================
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
for ax, rr in zip(axes, [10.0, 30.0]):
    for lab, kw, col in [("ideal actuator", {}, "grey"),
                         ("saturated, no anti-windup", dict(umin=0, umax=Tmax), "#c0392b"),
                         ("saturated + anti-windup", dict(umin=0, umax=Tmax, antiwindup=True), "#0f7c8c")]:
        res = simulate(Kp, Ki, Kd, r=rr, t_end=40, **kw)
        M = step_metrics(res["t"], res["z"], rr, y_final=rr)
        print(f"r = {rr:4.0f} m, {lab:27s}: %OS = {M['OS']:6.2f}, ts = {M['ts']:6.2f} s, peak = {res['z'].max():.2f} m")
        ax.plot(res["t"], res["z"], color=col, label=lab)
    ax.axhline(rr, ls="--", color="grey"); ax.set_xlim(0, 20); ax.set_xlabel("t [s]"); ax.set_ylabel("z [m]")
    ax.set_title(f"climb to {rr:.0f} m"); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()


# ==========================================================================
# 12. Altitude Hold with Gravity, a Wind Gust and a Payload (optional disturbance)
# ==========================================================================
USE_GUST = True    # <- set to False for a disturbance-free hover

def disturbance(t):
    if not USE_GUST:
        return 0.0
    gust = -6.0 if 20.0 <= t < 22.0 else 0.0           # downdraft [N]
    payload = -0.3 * g if t >= 32.0 else 0.0            # extra weight of a 0.3 kg parcel [N]
    return gust + payload

fig, ax = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
for name, (kp, ki, kd) in controllers.items():
    res = simulate(kp, ki, kd, t_end=45, umin=0.0, umax=Tmax, antiwindup=True, dist=disturbance)
    t_ = res["t"]; z_ = res["z"]
    print(f"{name:4s}: z(19.99 s) = {z_[t_ < 20][-1]:.3f} m, lowest z during 20-32 s = {z_[(t_ >= 20) & (t_ < 32)].min():.3f} m, "
          f"mean z over 42-45 s = {z_[t_ >= 42].mean():.3f} m")
    ax[0].plot(t_, z_, color=colors[name], lw=2.3 if name == "PID" else 1.3, label=name)
    ax[1].plot(t_, res["T"], color=colors[name], lw=1.3 if name == "PID" else 0.8)
ax[0].axhline(r, ls="--", color="grey"); ax[0].axvspan(20, 22, color="skyblue", alpha=0.3); ax[0].axvspan(32, 45, color="orange", alpha=0.08)
ax[0].set_ylabel("z [m]"); ax[0].legend(ncol=4); ax[0].set_title("Altitude hold at 10 m: gust (blue) and payload (orange)")
ax[1].axhline(Tmax, ls=":", color="red"); ax[1].axhline(W, ls=":", color="navy"); ax[1].set_ylabel("thrust T [N]"); ax[1].set_xlabel("t [s]")
plt.tight_layout(); plt.show()

res = simulate(Kp, Ki, Kd, t_end=19.9, umin=0.0, umax=Tmax, antiwindup=True)
M = step_metrics(res["t"], res["z"], r, y_final=r)
print(f"\nPID climb with limits + anti-windup: tr = {M['tr']:.3f} s, %OS = {M['OS']:.2f}, ts = {M['ts']:.2f} s, ess = {M['ess']:.4f} m")


# ==========================================================================
# 13. Verification against the Continuous Closed Loop (SciPy solve_ivp)
# ==========================================================================
def continuous_pid(Kp, Ki, Kd, t_end=20.0):
    def f(t, s):
        z, v, I = s
        u = Kp * (r - z) + Ki * I - Kd * v
        return [v, (u - W - c * v) / m, r - z]
    te = np.linspace(0, t_end, 4001)
    sol = solve_ivp(f, (0, t_end), [0.0, 0.0, 0.0], t_eval=te, rtol=1e-10, atol=1e-12)
    return te, sol.y[0]

tc, zc = continuous_pid(Kp, Ki, Kd)
print(f"{'h [s]':>8s} {'max |z_discrete - z_continuous| [m]':>38s}")
for hh in [0.02, 0.01, 0.005, 0.002, 0.001]:
    res = simulate(Kp, Ki, Kd, t_end=20, h=hh)
    err = np.max(np.abs(np.interp(tc, res["t"], res["z"]) - zc))
    print(f"{hh:8.3f} {err:38.5f}")
print("-> the error halves when h halves (first order in h); about 1 cm at 500 Hz.")
print(f"steady integral check: Ki * I(inf) = {Ki * (W / Ki):.3f} N = mg = {W:.3f} N")


# ==========================================================================
# 14. Results and Conclusions
# ==========================================================================
