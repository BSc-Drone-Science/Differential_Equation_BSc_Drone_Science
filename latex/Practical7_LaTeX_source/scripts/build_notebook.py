"""Build the Colab notebook for Practical 7 (trajectory simulation of a drone) with nbformat."""
import sys
import nbformat as nbf

out = sys.argv[1] if len(sys.argv) > 1 else "Practical7_Drone_Trajectory_Simulation.ipynb"
nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

# =====================================================================================
md(r"""
# Practical 7: Trajectory Simulation of a Drone (Basic Model)
### Solve Motion Equations under Gravity and Thrust & Plot Trajectory and Velocity Profiles

| | |
|---|---|
| **Course** | B.Sc. Drone Science, Semester IV (Minor-6: Practical) |
| **Subject** | BDSFP4P02: Differential Equations |
| **Course Instructor** | Amogh Lanjewar |
| **Tools** | Python 3 · NumPy · SciPy · Matplotlib (all pre-installed on Google Colab) |

---

## Aim
1. To write Newton's second law for a multirotor drone flying in the vertical $x$–$z$ plane under **gravity**, **rotor thrust** tilted at a pitch angle $\theta$, and **aerodynamic drag**.
2. To formulate the motion as a **4-state first-order ODE system** $\mathbf{y} = [x, z, v_x, v_z]$.
3. To solve it numerically with a **from-scratch RK4** integrator (with a ground constraint $z \ge 0$) and check it with **SciPy `solve_ivp`** and exact solutions.
4. To simulate a complete **multi-phase delivery mission** (takeoff → climb → forward cruise → hover → descent → landing) and plot the **2D trajectory** ($z$ vs $x$), **altitude vs time** and the **velocity profiles** $v_x$, $v_z$ and $|\mathbf v|$.
5. To compare **vacuum vs drag** flight, the effect of the **thrust-to-weight ratio (TWR)**, and **wind**.

> **How to use this notebook:** run the cells from top to bottom with **Shift + Enter** (or *Runtime → Run all*). Read each text cell before the code cell below it. Every line of code is commented. Nothing needs to be installed.
>
> **About the numbers:** the drone is an **illustrative** 1.5 kg delivery quadcopter (drag area $C_DA = 0.05$ m², sea-level air $\rho = 1.225$ kg/m³, TWR = 2). These are representative example values, not measurements of a particular product.
""")

md(r"""
## 1. Theory Summary

### 1.1 Forces on a pitched multirotor
A multirotor moves forward by **tilting**. With the pitch angle $\theta$ measured **from the vertical** (positive = thrust leaning toward $+x$, nose down):

| Force | Horizontal ($x$) | Vertical ($z$, up) |
|---|---|---|
| Thrust $T$ (along rotor axis) | $T\sin\theta$ (propulsion) | $T\cos\theta$ (lift) |
| Weight $mg$ | $0$ | $-mg$ |
| Drag (opposes air-relative velocity $\mathbf v_{rel} = \mathbf v - \mathbf w$) | $-D_x$ | $-D_z$ |

Drag models: **quadratic** $\mathbf D = k\,|\mathbf v_{rel}|\,\mathbf v_{rel}$ with $k = \tfrac12\rho C_D A$; **linear** $\mathbf D = c\,\mathbf v_{rel}$; **vacuum** $\mathbf D = 0$.
Note $D_x = k|\mathbf v|v_x$, **not** $k v_x^2$: the drag magnitude depends on the total speed.

### 1.2 The 2D equations of motion (Newton's second law)
$$\frac{dx}{dt} = v_x,\qquad \frac{dz}{dt} = v_z,\qquad
m\frac{dv_x}{dt} = T\sin\theta - k|\mathbf v|v_x,\qquad
m\frac{dv_z}{dt} = T\cos\theta - mg - k|\mathbf v|v_z .$$

### 1.3 State-space (4-state first-order) form
$$\mathbf y = \begin{bmatrix}x\\ z\\ v_x\\ v_z\end{bmatrix},\qquad
\dot{\mathbf y} = \mathbf f(t,\mathbf y) = \begin{bmatrix} v_x\\ v_z\\ (T\sin\theta - D_x)/m\\ (T\cos\theta - mg - D_z)/m\end{bmatrix},\qquad \mathbf y(0) = \mathbf 0 .$$

### 1.4 Useful exact results (used to verify the code)
* **Hover:** $T = mg$. **Thrust-to-weight ratio:** $\mathrm{TWR} = T_{max}/(mg)$.
* **Vertical climb, quadratic drag, from rest:** $v_z = v_t\tanh(a_0t/v_t)$, $z = (v_t^2/a_0)\ln\cosh(a_0t/v_t)$, with $a_0 = T/m - g$, $v_t = \sqrt{(T-mg)/k}$.
* **Altitude hold at pitch $\theta$:** $T = mg/\cos\theta$. **Trim (cruise) speed:** $v^* = \sqrt{mg\tan\theta/k}$.
* **Maximum pitch / level speed:** $\theta_{max} = \arccos(1/\mathrm{TWR})$, $v_{max} = \sqrt{mg\sqrt{\mathrm{TWR}^2-1}/k}$.

### 1.5 Ground constraint
The ODE does not know about the ground. After every step: if $z < 0$ → set $z = 0$, $v_x = v_z = 0$ (touchdown). While resting on the pad with $T < mg$, the ground reaction cancels the downward acceleration.
""")

md(r"""
## 2. Flight-Phase Schedule of the Delivery Mission
The mission is an **open-loop, piecewise-constant** schedule of thrust $T$ and pitch $\theta$. "Alt. hold" means $T = mg/\cos\theta$, which keeps $v_z = 0$ exactly.

| # | Phase | Time [s] | Thrust | Pitch $\theta$ | Purpose |
|---|---|---|---|---|---|
| 1 | Takeoff climb | 0.0 – 3.9 | $1.30\,mg$ | 0° | vertical climb |
| 2 | Climb brake | 3.9 – 6.5 | $0.70\,mg$ | 0° | stop at ≈ 30 m |
| 3 | Accelerate | 6.5 – 9.2 | alt. hold | +25° | reach cruise speed |
| 4 | Cruise | 9.2 – 26.6 | alt. hold | +12° | transit at ≈ 10.1 m/s |
| 5 | Brake | 26.6 – 28.5 | alt. hold | −25° | stop over the target (200 m) |
| 6 | Hover | 28.5 – 33.5 | $1.00\,mg$ | 0° | drop the parcel |
| 7 | Descent | 33.5 – 40.1 | $0.90\,mg$ | 0° | descend |
| 8 | Flare | 40.1 – 43.8 | $1.10\,mg$ | 0° | slow the sink rate |
| 9 | Touchdown | 43.8 – end | $0.98\,mg$ | 0° | gentle contact |

All switch times are multiples of 0.1 s, so an RK4 step $h = 0.01$ s puts every switch exactly on the step grid.
""")

md(r"""
## 3. Algorithm (step by step)
1. **Input parameters:** $m$, $g$, drag constant $k = \tfrac12\rho C_DA$, $T_{max}$, wind $\mathbf w(t)$.
2. **Input the flight profile:** phase table $(t_{i-1}, t_i, T_i, \theta_i)$; check $0 \le T_i \le T_{max}$.
3. **Initialise:** $t = 0$, $\mathbf y = [0,0,0,0]$; choose $h$ dividing every switch time.
4. **Loop** over steps $n = 0, 1, \dots$:
   * (a) look up the phase at $t_n + h/2$ → $(T,\theta)$ (held constant over the step);
   * (b) **compute forces:** $T\sin\theta$, $T\cos\theta - mg$, drag from $\mathbf v_{rel}$ → accelerations;
   * (c) **integrate** one RK4 step: $\mathbf k_1 \dots \mathbf k_4$, $\mathbf y_{n+1} = \mathbf y_n + \tfrac h6(\mathbf k_1 + 2\mathbf k_2 + 2\mathbf k_3 + \mathbf k_4)$;
   * (d) **ground constraint:** if $z_{n+1} < 0$ → $z = 0$, $\mathbf v = 0$, record touchdown, stop (after $t > 1$ s).
5. **Post-process:** speed $|\mathbf v| = \sqrt{v_x^2+v_z^2}$, phase-end states, flight time, landing point.
6. **Verify:** exact solutions, `solve_ivp`, smaller $h$.
7. **Plot:** $z$ vs $x$; $z(t)$; $v_x, v_z, |\mathbf v|$ vs $t$; $T(t)$, $\theta(t)$.

## 4. Flowchart
```
            ┌──────────────────────────────────────────────┐
            │ START: m, g, k, Tmax, wind, flight profile   │
            └──────────────────────┬───────────────────────┘
                                   ▼
            ┌──────────────────────────────────────────────┐
            │ Initialise t = 0, y = [x, z, vx, vz] = 0, h  │
            └──────────────────────┬───────────────────────┘
          ┌───────────────────────►▼
          │ ┌──────────────────────────────────────────────┐
          │ │ Look up phase at t + h/2 → (T, θ)            │
          │ └──────────────────────┬───────────────────────┘
          │                        ▼
          │ ┌──────────────────────────────────────────────┐
          │ │ Compute forces: T sinθ, T cosθ − mg, drag    │
          │ └──────────────────────┬───────────────────────┘
          │                        ▼
          │ ┌──────────────────────────────────────────────┐
          │ │ Integrate ODE: one RK4 step, t ← t + h        │
          │ └──────────────────────┬───────────────────────┘
          │                        ▼
          │              ◇ z < 0 ? ◇ ── yes ──► z = 0, v = 0 (touchdown)
          │                        │ no                     │
          │                        ▼                        ▼
          └── no ──────── ◇ t ≥ t_end or landed ? ◇ ◄───────┘
                                   │ yes
                                   ▼
            ┌──────────────────────────────────────────────┐
            │ Verify (exact, solve_ivp) → Plot → END       │
            └──────────────────────────────────────────────┘
```
The next cell draws the same flowchart as a figure.
""")

code(r"""
# ---------------------------------------------------------------- set-up
import numpy as np                       # arrays and vectorised arithmetic
import matplotlib.pyplot as plt          # plotting
from matplotlib.patches import FancyBboxPatch, Polygon
from scipy.integrate import solve_ivp    # SciPy's adaptive ODE solver (for cross-checking)
import scipy

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})
np.set_printoptions(precision=4, suppress=True)
print("NumPy", np.__version__, "| SciPy", scipy.__version__, "- ready")
""")

code(r"""
# ---------------------------------------------------------------- flowchart drawn with Matplotlib
def draw_flowchart():
    fig, ax = plt.subplots(figsize=(8.5, 10.5)); ax.set_xlim(0, 10); ax.set_ylim(0, 13); ax.axis("off")
    def box(x, y, text, fc="#eef4fa", ec="#12355b", w=6.6, h=0.8, shape="rect"):
        if shape == "diamond":                                    # decision box
            ax.add_patch(Polygon([[x - w/2, y], [x, y + h/2], [x + w/2, y], [x, y - h/2]], fc="#fdf2e9", ec="#e07a1f", lw=1.8))
        else:                                                     # process / terminal box
            ax.add_patch(FancyBboxPatch((x - w/2, y - h/2), w, h,
                         boxstyle="round,pad=0.05,rounding_size=0.2" if shape == "term" else "square,pad=0.05",
                         fc=fc, ec=ec, lw=1.8))
        ax.text(x, y, text, ha="center", va="center", fontsize=9.5)
    def arr(p, q, txt=None):
        ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color="#5d6d7e", lw=1.5))
        if txt: ax.text((p[0] + q[0]) / 2 + 0.15, (p[1] + q[1]) / 2 + 0.05, txt, fontsize=8.5, color="#5d6d7e")
    box(5, 12.3, "START: m, g, k, T_max, wind, flight profile (phase table)", fc="#e7f5f6", ec="#0f7c8c", shape="term")
    box(5, 11.1, "Initialise t = 0,  y = [x, z, vx, vz] = 0,  step h")
    box(5, 9.9, "Look up phase at t + h/2  →  (T, θ)")
    box(5, 8.7, "Compute forces: T sinθ,  T cosθ − mg,  D = k|v_rel| v_rel")
    box(5, 7.5, "Integrate ODE: one RK4 step,  t ← t + h")
    box(5, 6.2, "z < 0 ?", w=2.8, h=1.0, shape="diamond")
    box(8.5, 6.2, "Ground constraint:\nz = 0, v = 0\n(touchdown)", fc="#eaf7ee", ec="#2e8b57", w=2.4, h=1.2)
    box(5, 4.8, "t ≥ t_end\nor landed ?", w=3.0, h=1.2, shape="diamond")
    box(5, 3.4, "Verify: exact solutions, solve_ivp, smaller h")
    box(5, 2.2, "Plot: z vs x,  z(t),  vx, vz, |v| vs t,  T(t), θ(t)")
    box(5, 1.0, "END: flight time, landing point, peak values", fc="#e7f5f6", ec="#0f7c8c", shape="term")
    for y0, y1, t in [(11.9, 11.5, None), (10.7, 10.3, None), (9.5, 9.1, None), (8.3, 7.9, None), (7.1, 6.7, None),
                      (5.7, 5.4, "no"), (4.2, 3.8, "yes"), (3.0, 2.6, None), (1.8, 1.4, None)]:
        arr((5, y0), (5, y1), t)
    arr((6.4, 6.2), (7.3, 6.2)); ax.text(6.6, 6.35, "yes", fontsize=8.5, color="#5d6d7e")
    ax.plot([8.5, 8.5], [5.6, 4.8], color="#5d6d7e", lw=1.5); arr((8.5, 4.8), (6.5, 4.8))
    ax.plot([3.5, 1.2, 1.2], [4.8, 4.8, 9.9], color="#5d6d7e", lw=1.5)
    arr((1.2, 9.9), (1.7, 9.9)); ax.text(0.3, 7.2, "no:\nnext\nstep", fontsize=8.5, color="#5d6d7e")
    ax.set_title("Flowchart of the numerical trajectory simulation loop", fontsize=12, color="#12355b")
    plt.show()

draw_flowchart()
""")

md(r"""
## 5. Drone Parameters
""")

code(r"""
# ---------------------------------------------------------------- parameters (illustrative example drone)
g   = 9.81            # gravitational acceleration [m/s^2]
rho = 1.225           # sea-level air density [kg/m^3]
m   = 1.5             # all-up mass of the quadcopter [kg]
CdA = 0.05            # drag area C_D * A [m^2]
k   = 0.5 * rho * CdA # quadratic-drag constant [kg/m]
c   = 0.25            # linear-drag coefficient [N s/m] (for comparison only)
W   = m * g           # weight [N]
TWR = 2.0             # thrust-to-weight ratio
Tmax = TWR * W        # maximum total thrust [N]

print(f"weight mg       = {W:.3f} N  (hover thrust, {W/4:.3f} N per motor)")
print(f"drag constant k = {k:.6f} kg/m")
print(f"max thrust      = {Tmax:.2f} N  (TWR = {TWR})")
print(f"max pitch for level flight = {np.degrees(np.arccos(1/TWR)):.1f} deg")
""")

md(r"""
## 6. The Flight Schedule and the Right-Hand Side $\mathbf f(t, \mathbf y)$
""")

code(r"""
# ---------------------------------------------------------------- flight schedule
# (name, t_start [s], t_end [s], thrust as a multiple of W (None = altitude hold), pitch [deg])
MISSION = [("Takeoff climb", 0.0,  3.9, 1.30,   0),
           ("Climb brake",   3.9,  6.5, 0.70,   0),
           ("Accelerate",    6.5,  9.2, None,  25),
           ("Cruise",        9.2, 26.6, None,  12),
           ("Brake",        26.6, 28.5, None, -25),
           ("Hover",        28.5, 33.5, 1.00,   0),
           ("Descent",      33.5, 40.1, 0.90,   0),
           ("Flare",        40.1, 43.8, 1.10,   0),
           ("Touchdown",    43.8, 60.0, 0.98,   0)]
COLORS = ["#2e8b57", "#7fb77e", "#e07a1f", "#0f7c8c", "#c0392b", "#6c3483", "#4a90d9", "#b7950b", "#12355b"]

def schedule(t, mission=MISSION):
    # return the commanded thrust T [N], pitch theta [rad] and phase index at time t
    for i, (name, t0, t1, tw, th_deg) in enumerate(mission):
        if t0 <= t < t1:
            break                                    # found the active phase (last phase continues after t_end)
    th = np.radians(th_deg)                          # degrees -> radians
    T = W / np.cos(th) if tw is None else tw * W     # altitude hold: T cos(theta) = mg
    assert 0.0 <= T <= Tmax, "commanded thrust outside the motor limits"
    return T, th, i

for name, t0, t1, tw, th in MISSION:                 # print the schedule in newtons
    T, _, _ = schedule(t0)
    print(f"{name:14s} {t0:5.1f}-{t1:5.1f} s   T = {T:6.3f} N ({T/W:.3f} mg)   theta = {th:+4d} deg")
""")

code(r"""
# ---------------------------------------------------------------- right-hand side of the 4-state ODE
def rhs(t, y, u, drag="quad", wind=(0.0, 0.0)):
    # dy/dt for y = [x, z, vx, vz]; u = (T, theta) is the command held during the step
    x, z, vx, vz = y
    T, th = u[0], u[1]
    ux, uz = vx - wind[0], vz - wind[1]              # air-relative velocity v_rel = v - w
    if drag == "quad":                               # quadratic drag D = k |v_rel| v_rel
        s = np.hypot(ux, uz); Dx, Dz = k * s * ux, k * s * uz
    elif drag == "linear":                           # linear drag D = c v_rel
        Dx, Dz = c * ux, c * uz
    else:                                            # vacuum: no drag
        Dx = Dz = 0.0
    ax = (T * np.sin(th) - Dx) / m                   # Newton's 2nd law, horizontal
    az = (T * np.cos(th) - m * g - Dz) / m           # Newton's 2nd law, vertical
    if z <= 0.0 and vz <= 0.0 and az < 0.0:          # resting on the ground: reaction force N = mg - T
        ax = az = 0.0
    return np.array([vx, vz, ax, az])

# quick test: hovering drone (T = mg, theta = 0) at 30 m should have zero derivative
print("f(hover) =", rhs(0.0, np.array([0, 30, 0, 0.0]), (W, 0.0)))
""")

md(r"""
## 7. The RK4 Integrator with the Ground Constraint
$$\mathbf k_1 = \mathbf f(t_n,\mathbf y_n),\quad \mathbf k_2 = \mathbf f(t_n+\tfrac h2,\mathbf y_n+\tfrac h2\mathbf k_1),\quad
\mathbf k_3 = \mathbf f(t_n+\tfrac h2,\mathbf y_n+\tfrac h2\mathbf k_2),\quad \mathbf k_4 = \mathbf f(t_n+h,\mathbf y_n+h\mathbf k_3)$$
$$\mathbf y_{n+1} = \mathbf y_n + \tfrac h6(\mathbf k_1 + 2\mathbf k_2 + 2\mathbf k_3 + \mathbf k_4)$$
""")

code(r"""
# ---------------------------------------------------------------- classical RK4 step and simulation loop
def rk4_step(f, t, y, h, u, **kw):
    k1 = f(t, y, u, **kw)                            # slope at the start
    k2 = f(t + h/2, y + h/2 * k1, u, **kw)           # slope at the midpoint (using k1)
    k3 = f(t + h/2, y + h/2 * k2, u, **kw)           # slope at the midpoint (using k2)
    k4 = f(t + h, y + h * k3, u, **kw)               # slope at the end
    return y + h/6 * (k1 + 2*k2 + 2*k3 + k4)         # weighted average

def simulate(ctrl, y0, t_end, h=0.01, stop_on_landing=True, verbose=True, **kw):
    # integrate dy/dt = f(t, y, ctrl(t)) with RK4; ctrl(t) returns (T, theta, ...)
    n = int(round(t_end / h))
    t = h * np.arange(n + 1)                         # time grid t_n = n h
    Y = np.zeros((n + 1, 4)); Y[0] = y0              # state history
    for i in range(n):
        u = ctrl(t[i] + h/2)[:2]                     # zero-order hold: command sampled at the step midpoint
        y = rk4_step(rhs, t[i], Y[i], h, u, **kw)    # one RK4 step
        if y[1] < 0.0:                               # ---- ground constraint z >= 0
            v_td = np.hypot(Y[i, 2], Y[i, 3])        # speed just before contact
            y[1:] = 0.0                              # z = 0, vx = vz = 0 (landing gear + friction)
            Y[i + 1] = y
            if stop_on_landing and t[i + 1] > 1.0:   # ignore the pad at t = 0
                if verbose:
                    print(f"touchdown at t = {t[i+1]:.2f} s, x = {y[0]:.2f} m, touchdown speed = {v_td:.2f} m/s")
                return t[:i + 2], Y[:i + 2]
        Y[i + 1] = y
    return t, Y
""")

md(r"""
## 8. Verification 1: 1D Vertical Climb against the Exact Solutions
Climb from rest with constant $T = 1.3\,mg$, $\theta = 0$. Exact results:
* vacuum: $z = \tfrac12 a_0 t^2$;  linear drag: $v_z = v_\infty(1-e^{-t/\tau})$, $v_\infty = (T-mg)/c$, $\tau = m/c$;
* quadratic drag: $v_z = v_t\tanh(a_0t/v_t)$, $z = (v_t^2/a_0)\ln\cosh(a_0t/v_t)$.
""")

code(r"""
# ---------------------------------------------------------------- vertical climb: RK4 vs exact
T = 1.3 * W; a0 = T/m - g                            # thrust and initial acceleration
ctrl = lambda t: (T, 0.0)                            # constant command
vt = np.sqrt((T - W) / k); vinf = (T - W) / c; tau = m / c
exact = {"none":   lambda t: (0.5*a0*t**2, a0*t),
         "linear": lambda t: (vinf*(t - tau*(1 - np.exp(-t/tau))), vinf*(1 - np.exp(-t/tau))),
         "quad":   lambda t: (vt**2/a0*np.log(np.cosh(a0*t/vt)), vt*np.tanh(a0*t/vt))}
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
for drag, col in [("none", "#12355b"), ("linear", "#e07a1f"), ("quad", "#c0392b")]:
    t, Y = simulate(ctrl, np.zeros(4), 12, h=0.01, stop_on_landing=False, drag=drag)
    ze, ve = exact[drag](t)
    i = int(round(3.9 / 0.01))                       # index of t = 3.9 s
    print(f"{drag:6s}: z(3.9) RK4 = {Y[i,1]:8.4f} m, exact = {ze[i]:8.4f} m | vz RK4 = {Y[i,3]:7.4f}, "
          f"exact = {ve[i]:7.4f} m/s | max |error z| = {np.abs(Y[:,1]-ze).max():.1e} m")
    axs[0].plot(t, Y[:, 3], color=col, label=f"{drag} (RK4)"); axs[0].plot(t[::100], ve[::100], "o", color=col, mfc="white")
    axs[1].plot(t, Y[:, 1], color=col, label=f"{drag} (RK4)"); axs[1].plot(t[::100], ze[::100], "o", color=col, mfc="white")
axs[0].axhline(vt, ls=":", color="#c0392b"); axs[0].set(xlabel="t [s]", ylabel="v_z [m/s]", ylim=(0, 30), title="Climb rate (circles = exact)")
axs[1].set(xlabel="t [s]", ylabel="z [m]", ylim=(0, 160), title="Altitude (circles = exact)")
axs[0].legend(); plt.tight_layout(); plt.show()
print(f"terminal climb rate (quadratic) v_t = {vt:.3f} m/s")
""")

md(r"""
## 9. Verification 2: Level Acceleration and the Trim Speed
From hover, pitch to $\theta$ with altitude-hold thrust $T = mg/\cos\theta$. Then $v_z \equiv 0$ and $v_x = v^*\tanh(g\tan\theta\,t/v^*)$, with trim speed $v^* = \sqrt{mg\tan\theta/k}$.
""")

code(r"""
# ---------------------------------------------------------------- constant pitch: approach to the trim speed
fig, ax = plt.subplots(figsize=(8, 4))
print(" theta | T* [N]  | v* formula | v(15 s) RK4 | max |error vx|")
for th_deg, col in zip([5, 10, 15, 20, 25], ["#2e8b57", "#0f7c8c", "#e07a1f", "#c0392b", "#6c3483"]):
    th = np.radians(th_deg); Tst = W / np.cos(th); vstar = np.sqrt(W * np.tan(th) / k)
    t, Y = simulate(lambda tt: (Tst, th), np.array([0, 30, 0, 0.0]), 15, stop_on_landing=False)
    vex = vstar * np.tanh(g * np.tan(th) * t / vstar)
    print(f"  {th_deg:3d}  | {Tst:6.3f}  |  {vstar:7.3f}   |  {Y[-1,2]:8.3f}   | {np.abs(Y[:,2]-vex).max():.1e}")
    ax.plot(t, Y[:, 2], color=col, label=f"θ = {th_deg}°"); ax.axhline(vstar, color=col, ls=":", lw=1)
ax.set(xlabel="t [s]", ylabel="v_x [m/s]", title="Level acceleration from hover (dotted = trim speed)"); ax.legend(ncol=2)
plt.show()
""")

md(r"""
## 10. Simulation of the Complete Multi-Phase Delivery Mission
Takeoff → climb brake → accelerate → cruise → brake → hover → descent → flare → touchdown, under gravity, thrust and quadratic drag.
""")

code(r"""
# ---------------------------------------------------------------- run the mission with RK4, h = 0.01 s
t, Y = simulate(schedule, np.zeros(4), MISSION[-1][2], h=0.01)
x, z, vx, vz = Y.T                                   # unpack the state history
speed = np.hypot(vx, vz)                             # speed |v|
TT = np.array([schedule(tt)[0] for tt in t])         # commanded thrust history
TH = np.array([np.degrees(schedule(tt)[1]) for tt in t])   # commanded pitch history [deg]

print("\nState at the end of each phase:")
print(" #  phase            t [s]    x [m]    z [m]   vx [m/s]  vz [m/s]")
for i, (name, t0, t1, tw, th) in enumerate(MISSION):
    j = min(int(round(t1 / 0.01)), len(t) - 1)       # index of the phase end (or touchdown)
    print(f" {i+1}  {name:14s} {t[j]:6.2f}  {x[j]:8.2f}  {z[j]:7.2f}  {vx[j]:8.3f}  {vz[j]:8.3f}")
print(f"\nflight time {t[-1]:.2f} s | landing point x = {x[-1]:.2f} m (target 200 m) | max altitude {z.max():.2f} m"
      f" | max speed {speed.max():.2f} m/s | max climb rate {vz.max():.2f} m/s | max sink rate {-vz.min():.2f} m/s")
""")

code(r"""
# ---------------------------------------------------------------- Plot 1: 2D trajectory z vs x, coloured by phase
fig, ax = plt.subplots(figsize=(11, 4.5))
for i, (name, t0, t1, _, _) in enumerate(MISSION):
    msk = (t >= t0 - 1e-9) & (t <= t1 + 1e-9)        # samples inside this phase
    if msk.sum() > 1:
        ax.plot(x[msk], z[msk], color=COLORS[i], lw=3, label=f"{i+1}. {name}")
for ts in np.arange(0, t[-1], 2.0):                  # dots every 2 s show the speed along the path
    j = int(round(ts / 0.01)); ax.plot(x[j], z[j], "k.", ms=5)
ax.plot(0, 0, "^", ms=10, color="#12355b"); ax.plot(200, 0, "v", ms=10, color="#e07a1f")
ax.set(xlabel="horizontal distance x [m]", ylabel="altitude z [m]", ylim=(-2, 36),
       title="2D flight path of the delivery quadcopter (dots every 2 s)")
ax.legend(ncol=3, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 0.08)); plt.show()
""")

code(r"""
# ---------------------------------------------------------------- Plot 2: altitude and distance vs time
def shade(ax):                                       # shade the flight phases
    for i, (name, t0, t1, _, _) in enumerate(MISSION):
        ax.axvspan(t0, min(t1, t[-1]), color=COLORS[i], alpha=0.10, lw=0)

fig, axs = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True)
for a in axs: shade(a)
axs[0].plot(t, z, color="#12355b"); axs[0].set(ylabel="altitude z [m]", title="Altitude and horizontal distance vs time")
axs[1].plot(t, x, color="#0f7c8c"); axs[1].set(xlabel="time t [s]", ylabel="distance x [m]")
plt.tight_layout(); plt.show()
""")

code(r"""
# ---------------------------------------------------------------- Plot 3: velocity profiles vx, vz, |v|
vstar12 = np.sqrt(W * np.tan(np.radians(12)) / k)    # cruise trim speed at 12 deg
fig, ax = plt.subplots(figsize=(11, 4.5)); shade(ax)
ax.plot(t, vx, color="#e07a1f", label="horizontal v_x")
ax.plot(t, vz, color="#0f7c8c", label="vertical v_z")
ax.plot(t, speed, "k--", lw=1.4, label="speed |v| = sqrt(v_x² + v_z²)")
ax.axhline(vstar12, color="#e07a1f", ls=":", lw=1); ax.text(14, vstar12 - 1, f"trim speed {vstar12:.2f} m/s", color="#e07a1f")
ax.set(xlabel="time t [s]", ylabel="velocity [m/s]", title="Velocity profiles of the mission"); ax.legend(loc="lower left", ncol=3)
plt.show()
""")

code(r"""
# ---------------------------------------------------------------- Plot 4: thrust and pitch schedule
fig, axs = plt.subplots(2, 1, figsize=(11, 5), sharex=True)
for a in axs: shade(a)
axs[0].plot(t, TT, color="#c0392b"); axs[0].axhline(W, color="grey", ls="--", lw=1)
axs[0].set(ylabel="thrust T [N]", title="Commanded thrust and pitch (piecewise constant)")
axs[1].plot(t, TH, color="#12355b"); axs[1].set(xlabel="time t [s]", ylabel="pitch θ [deg]")
plt.tight_layout(); plt.show()
""")

md(r"""
## 11. Verification 3: the Same Mission with SciPy `solve_ivp`
Integrate **phase by phase** with the adaptive RK45 method and a **terminal event** at $z = 0$ for touchdown. Each phase starts from the state at the end of the previous one.
""")

code(r"""
# ---------------------------------------------------------------- solve_ivp, phase by phase, touchdown event
def touchdown(tt, yy):                               # event function: altitude
    return yy[1]
touchdown.terminal = True                            # stop the integration when it fires
touchdown.direction = -1                             # only on a downward crossing

y = np.zeros(4); T_ivp, Y_ivp, segs = [], [], []
for name, t0, t1, tw, th in MISSION:
    u = schedule(t0 + 1e-9)[:2]                      # constant command in this phase
    sol = solve_ivp(lambda tt, yy: rhs(tt, yy, u), (t0, t1), y, method="RK45", rtol=1e-9, atol=1e-9,
                    max_step=0.05, dense_output=True, events=touchdown if t0 > 0 else None)
    T_ivp.append(sol.t); Y_ivp.append(sol.y.T); segs.append((t0, sol.t[-1], sol)); y = sol.y[:, -1]
    if sol.status == 1:                              # the touchdown event fired
        ytd = sol.y_events[0][0]
        print(f"solve_ivp touchdown: t = {sol.t_events[0][0]:.3f} s, x = {ytd[0]:.3f} m, speed = {np.hypot(ytd[2], ytd[3]):.3f} m/s")
        break
T_ivp = np.concatenate(T_ivp); Y_ivp = np.vstack(Y_ivp)
print(f"RK4 (h = 0.01 s)   : t = {t[-1]:.2f} s, x = {x[-1]:.3f} m")
err = 0.0                                            # compare on the RK4 time grid using solve_ivp's dense output
for t0, t1, sol in segs:
    msk = (t >= t0) & (t <= t1 - 0.02)
    err = max(err, np.abs(Y[msk, :2] - sol.sol(t[msk]).T[:, :2]).max())
print(f"max position difference RK4 vs solve_ivp along the flight = {err:.1e} m")
""")

md(r"""
## 12. Effect of the Step Size (and why switches must lie on the step grid)
""")

code(r"""
# ---------------------------------------------------------------- step-size study
i_ref = int(round(26.6 / 0.001)); _, Yr = simulate(schedule, np.zeros(4), 60, h=0.001, verbose=False)
print("   h [s]   x(26.6 s) [m]   z(26.6 s) [m]   error [m]   switch times on grid?")
for h in [0.5, 0.2, 0.1, 0.05, 0.01]:
    th_, Yh = simulate(schedule, np.zeros(4), 60, h=h, verbose=False)
    j = int(round(26.6 / h)); err = np.hypot(*(Yh[j, :2] - Yr[i_ref, :2]))
    on_grid = all(abs(round(p[1] / h) * h - p[1]) < 1e-9 for p in MISSION)
    print(f"  {h:5.2f}    {Yh[j,0]:10.4f}     {Yh[j,1]:10.4f}    {err:9.2e}    {on_grid}")
""")

md(r"""
## 13. Vacuum vs Drag-Affected Flight
Fly the **same schedule** with no drag, linear drag and quadratic drag.
""")

code(r"""
# ---------------------------------------------------------------- vacuum vs linear vs quadratic drag
fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
for drag, col, ls in [("none", "#12355b", "--"), ("linear", "#e07a1f", "-."), ("quad", "#c0392b", "-")]:
    td, Yd = simulate(schedule, np.zeros(4), 60, h=0.01, verbose=False, drag=drag)
    msk = td <= 28.5                                  # first 28.5 s (up to the end of braking)
    axs[0].plot(Yd[msk, 0], Yd[msk, 1], color=col, ls=ls, label=drag)
    axs[1].plot(td[msk], np.hypot(Yd[msk, 2], Yd[msk, 3]), color=col, ls=ls, label=drag)
    j = int(round(26.6 / 0.01))
    print(f"{drag:6s}: end of cruise x = {Yd[j,0]:7.1f} m, z = {Yd[j,1]:6.1f} m, speed = {np.hypot(*Yd[j,2:]):5.2f} m/s")
axs[0].set(xlabel="x [m]", ylabel="z [m]", title="Flight path, same schedule"); axs[0].legend()
axs[1].set(xlabel="t [s]", ylabel="speed [m/s]", title="Speed"); axs[1].legend()
plt.tight_layout(); plt.show()
""")

md(r"""
## 14. Effect of the Thrust-to-Weight Ratio (TWR)
""")

code(r"""
# ---------------------------------------------------------------- TWR: full-throttle climb and top speed
print(" TWR | theta_max [deg] | v_max level [m/s] | time to 30 m, drag [s] | vacuum [s]")
fig, ax = plt.subplots(figsize=(8, 4))
for twr in [1.2, 1.5, 2.0, 2.5, 3.0]:
    tt, Yt = simulate(lambda s: (twr * W, 0.0), np.zeros(4), 10, h=0.001, stop_on_landing=False)
    j = np.argmax(Yt[:, 1] >= 30.0)                   # first sample at or above 30 m
    vmax = np.sqrt(W * np.sqrt(twr**2 - 1) / k)
    print(f" {twr:3.1f} |     {np.degrees(np.arccos(1/twr)):6.2f}      |      {vmax:6.2f}       |"
          f"        {tt[j]:6.3f}          |   {np.sqrt(60/((twr-1)*g)):5.3f}")
    ax.plot(tt, Yt[:, 1], label=f"TWR = {twr}")
ax.axhline(30, color="grey", ls="--"); ax.set(xlabel="t [s]", ylabel="z [m]", ylim=(0, 60), xlim=(0, 8),
                                              title="Full-throttle vertical climb"); ax.legend(); plt.show()
""")

md(r"""
## 15. Wind Disturbances
With wind $\mathbf w$, drag acts on $\mathbf v_{rel} = \mathbf v - \mathbf w$. An open-loop schedule cannot correct for wind.
""")

code(r"""
# ---------------------------------------------------------------- steady wind and a vertical gust
def wind_sim(wfun):
    # same RK4 loop, but the wind may change with time
    h = 0.01; n = int(60 / h); y = np.zeros(4); ts = [0.0]; ys = [y.copy()]
    for i in range(n):
        tn = i * h; u = schedule(tn + h/2)[:2]
        y = rk4_step(rhs, tn, y, h, u, wind=wfun(tn + h/2))
        if y[1] < 0:
            y[1:] = 0.0; ts.append(tn + h); ys.append(y.copy())
            if tn > 1: break
        ts.append(tn + h); ys.append(y.copy())
    return np.array(ts), np.array(ys)

fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
for wx, col, lab in [(0.0, "k", "no wind"), (-5.0, "#c0392b", "5 m/s headwind"), (5.0, "#0f7c8c", "5 m/s tailwind")]:
    tw_, Yw = wind_sim(lambda s, wx=wx: (wx, 0.0))
    axs[0].plot(Yw[:, 0], Yw[:, 1], color=col, label=f"{lab}: lands at {Yw[-1,0]:.0f} m")
axs[0].axvline(200, color="#e07a1f", ls=":"); axs[0].set(xlabel="x [m]", ylabel="z [m]", title="Constant wind"); axs[0].legend(fontsize=8)
tg, Yg = wind_sim(lambda s: (0.0, 3.0 if 15 <= s < 18 else 0.0))
axs[1].plot(t, z, "k", label="calm"); axs[1].plot(tg, Yg[:, 1], color="#4a90d9", label="3 m/s updraft, 15-18 s")
axs[1].axvspan(15, 18, color="#4a90d9", alpha=0.15); axs[1].set(xlabel="t [s]", ylabel="z [m]", title="Vertical gust"); axs[1].legend()
plt.tight_layout(); plt.show()
th_w = np.degrees(np.arctan(k * 5**2 / W))
print(f"pitch needed to hover in place in a 5 m/s wind: {th_w:.2f} deg into the wind")
""")

md(r"""
## 16. Results and Conclusions
* The 4-state model $\mathbf y = [x, z, v_x, v_z]$ was integrated with a from-scratch **RK4** ($h = 0.01$ s) with a **ground constraint**. It reproduced the exact vertical-climb solutions (vacuum, linear and quadratic drag) to about $10^{-11}$ m and the level-acceleration $\tanh$ solution to about $10^{-11}$ m/s.
* **Delivery mission:** climb to **30.4 m** (peak climb rate **8.91 m/s**), cruise at the trim speed **10.11 m/s** ($\theta = 12°$, $T = 15.04$ N), brake over the 200 m target, hover 5 s, descend (peak sink rate **5.08 m/s**) and touch down at **t = 45.39 s, x = 202.90 m**, at **1.04 m/s**. The 2.9 m overshoot is the residual of an open-loop schedule.
* **`solve_ivp`** (RK45, phase by phase, touchdown event) gave the same touchdown: **t = 45.386 s, x = 202.900 m**.
* With switch times on the step grid the RK4 error falls as $h^4$; with a switch inside a step the error is metres.
* **Vacuum vs drag:** without drag the same schedule never cruises: the drone is at about 547 m and 49 m/s by the end of "cruise". Drag sets the cruise speed $v^* = \sqrt{mg\tan\theta/k}$.
* **TWR:** going from TWR 1.2 to 2 more than halves the time to reach 30 m (6.11 s → 2.73 s); top level speed rises from 17.9 to 28.8 m/s.
* **Wind:** a 5 m/s headwind/tailwind moves the open-loop landing point to about 19 m / 384 m: real drones need feedback control.

### Exercises
1. Change the cruise pitch to 18° (and the cruise duration so the drone still stops near 200 m). What is the new cruise speed and flight time?
2. Add a 0.4 kg payload ($m = 1.9$ kg) without changing the schedule. Where does the drone land? Re-tune the climb phases.
3. Replace the quadratic drag by linear drag and re-tune the schedule.
4. Add an altitude-hold feedback law $T = mg/\cos\theta + K_p(z_{ref} - z) - K_d v_z$ and repeat the gust experiment of Section 15.
""")

nb["cells"] = cells
nb["metadata"] = {
    "colab": {"provenance": [], "toc_visible": True, "name": "Practical7_Drone_Trajectory_Simulation.ipynb"},
    "kernelspec": {"name": "python3", "display_name": "Python 3"},
    "language_info": {"name": "python"},
}
nbf.write(nb, out)
print("notebook written:", out, "with", len(cells), "cells")
