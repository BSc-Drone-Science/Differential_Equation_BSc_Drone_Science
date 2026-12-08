"""Build the Colab notebook for Practical 3 (Simple Harmonic Motion) with nbformat."""
import sys
import nbformat as nbf

out = sys.argv[1] if len(sys.argv) > 1 else "Practical3_SHM_Drone_Vibrations.ipynb"
nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

# =====================================================================================
md(r"""
# Practical 3: Simple Harmonic Motion (SHM)
### Solve the Second-Order Differential Equation of SHM & Plot Displacement, Velocity and Acceleration vs Time

| | |
|---|---|
| **Course** | B.Sc. Drone Science, Semester IV (Minor-6: Practical) |
| **Subject** | BDSFP4P02: Differential Equations |
| **Course Instructor** | Amogh Lanjewar |
| **Tools** | Python 3 · NumPy · SciPy · SymPy · Matplotlib (all pre-installed on Google Colab) |

---

## Aim
1. To derive and solve the SHM equation $\ddot x + \omega_0^2 x = 0$ **analytically** (characteristic equation, SymPy `dsolve`).
2. To solve the same equation **numerically** with a hand-written **RK4** solver and with SciPy's `solve_ivp`, and to compare both with the exact solution.
3. To plot **displacement, velocity and acceleration vs time** on synchronised (stacked) axes, together with **energy vs time** and **phase-space** trajectories.
4. To model two drone systems: a **camera-gimbal vibration isolator** on elastomeric balls and a **slung payload** hanging beneath a cargo drone (small-angle pendulum), plus a resonance check of a **propeller arm**.

> **How to use this notebook:** run the cells from top to bottom with **Shift + Enter** (or *Runtime → Run all*). Read each text cell before the code cell below it. Every line of code is commented. Nothing needs to be installed.
""")

md(r"""
## 1. Theoretical Background

### 1.1 Where the equation comes from
A mass $m$ on a spring of stiffness $k$ feels the **restoring force** $F=-kx$ (Hooke's law). Newton's second law gives

$$m\ddot x = -kx \quad\Longrightarrow\quad \boxed{\ddot x + \omega_0^2\,x = 0,\qquad \omega_0=\sqrt{k/m}}$$

* **Vertical spring (camera gimbal):** gravity only shifts the equilibrium by the static sag $\delta_{st}=mg/k$; measured from equilibrium the equation is unchanged and $\omega_0=\sqrt{g/\delta_{st}}$.
* **Pendulum (slung load):** $\ddot\theta + (g/L)\sin\theta = 0$. For small angles $\sin\theta\approx\theta$, so $\ddot\theta+\omega_0^2\theta=0$ with $\omega_0=\sqrt{g/L}$.

### 1.2 Characteristic equation
Try $x=e^{rt}$: $\;(r^2+\omega_0^2)e^{rt}=0 \Rightarrow r^2+\omega_0^2=0 \Rightarrow r=\pm i\omega_0$ (complex-conjugate roots).
With **Euler's formula** $e^{\pm i\omega_0 t}=\cos\omega_0 t \pm i\sin\omega_0 t$, the real general solution is

$$x(t)=C_1\cos\omega_0 t + C_2\sin\omega_0 t = A\cos(\omega_0 t+\phi).$$

### 1.3 Initial value problem
With $x(0)=x_0$, $\dot x(0)=v_0$:

$$C_1=x_0,\quad C_2=\frac{v_0}{\omega_0},\qquad A=\sqrt{x_0^2+\left(\frac{v_0}{\omega_0}\right)^2},\qquad \phi=\operatorname{atan2}\!\left(-\frac{v_0}{\omega_0},\,x_0\right).$$

> ⚠️ Always use `np.arctan2` for the phase. Plain `arctan` loses the quadrant whenever $x_0<0$.

### 1.4 Velocity, acceleration and phase relationships
$$v(t)=-A\omega_0\sin(\omega_0t+\phi)=A\omega_0\cos\!\left(\omega_0t+\phi+\tfrac{\pi}{2}\right),\qquad a(t)=-A\omega_0^2\cos(\omega_0t+\phi)=-\omega_0^2x.$$

| quantity | amplitude | phase lead over $x$ |
|---|---|---|
| $x$ | $A$ | 0 |
| $v$ | $A\omega_0$ | $\pi/2$ (quarter period) |
| $a$ | $A\omega_0^2$ | $\pi$ (half period, opposite to $x$) |

### 1.5 Energy and phase space
$$K=\tfrac12 mv^2,\qquad U=\tfrac12 kx^2,\qquad E=K+U=\tfrac12 kA^2=\text{constant}.$$
Eliminating $t$: $\dfrac{x^2}{A^2}+\dfrac{v^2}{(A\omega_0)^2}=1$, an **ellipse** in the $(x,v)$ phase plane, traversed clockwise once per period $T=2\pi/\omega_0$.
""")

md(r"""
## 2. Algorithm

**Input:** $m$, $k$ (or $g$, $L$), $x_0$, $v_0$, end time $t_{end}$, step $h$.
**Output:** $x(t)$, $v(t)$, $a(t)$, energies, plots, numerical errors.

1. Compute $\omega_0=\sqrt{k/m}$, $f_0=\omega_0/2\pi$, $T=2\pi/\omega_0$.
2. **Analytical:** $A$, $\phi=\operatorname{atan2}(-v_0/\omega_0, x_0)$; $x=A\cos(\omega_0t+\phi)$; verify with SymPy `dsolve`.
3. **Numerical:** write the state $\mathbf y=(x,v)$ and $\mathbf y'=(v,\,-\omega_0^2x)$. Starting from $\mathbf y_0=(x_0,v_0)$, repeat the RK4 step
   $\mathbf k_1=\mathbf f(t_n,\mathbf y_n)$, $\mathbf k_2=\mathbf f(t_n+\tfrac h2,\mathbf y_n+\tfrac h2\mathbf k_1)$, $\mathbf k_3=\mathbf f(t_n+\tfrac h2,\mathbf y_n+\tfrac h2\mathbf k_2)$, $\mathbf k_4=\mathbf f(t_n+h,\mathbf y_n+h\mathbf k_3)$,
   $\mathbf y_{n+1}=\mathbf y_n+\tfrac h6(\mathbf k_1+2\mathbf k_2+2\mathbf k_3+\mathbf k_4)$ until $t_n\ge t_{end}$. Cross-check with `solve_ivp`.
4. Accelerations $a_n=-\omega_0^2x_n$.
5. Energies $K_n$, $U_n$, $E_n=K_n+U_n$.
6. Errors $\max|x_n-x(t_n)|$ and energy drift $\max|E_n-E_0|/E_0$.
7. Plot stacked $x,v,a$ vs $t$; $K,U,E$ vs $t$; $v$ vs $x$.
8. Interpret and stop.

## 3. Flowchart
```
            ┌───────────┐
            │   START   │
            └─────┬─────┘
                  ▼
   ┌─────────────────────────────────┐
   │ Input m, k, x0, v0, t_end, h    │
   └──────────────┬──────────────────┘
                  ▼
   ┌─────────────────────────────────┐
   │ ω0 = √(k/m),  T = 2π/ω0         │
   └──────────────┬──────────────────┘
                  ▼
   ┌─────────────────────────────────┐
   │ Analytical: A, φ = atan2(...)   │
   │ x = A cos(ω0 t + φ) (SymPy)     │
   └──────────────┬──────────────────┘
                  ▼
   ┌─────────────────────────────────┐
   │ n = 0,  y0 = (x0, v0)           │
   └──────────────┬──────────────────┘
                  ▼
           ◇ t_n < t_end ? ◇ ──No──► a = −ω0² x ; K, U, E ; errors
                  │ Yes                         │
                  ▼                             ▼
   ┌─────────────────────────────────┐   Plot x,v,a / energy / phase
   │ RK4 step: k1..k4, y_{n+1}       │          │
   │ store t_{n+1}, x_{n+1}, v_{n+1} │          ▼
   └──────────────┬──────────────────┘        STOP
                  └──── n = n + 1, back to ◇
```
(The same flowchart is drawn as a figure by the next code cell.)
""")

code(r"""
# ---------------------------------------------------------------------------------
# Set-up: import the libraries (all pre-installed on Google Colab)
# ---------------------------------------------------------------------------------
import numpy as np                       # arrays and maths
import sympy as sp                       # symbolic (analytical) mathematics
import matplotlib.pyplot as plt          # plotting
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch   # for the flowchart figure
from scipy.integrate import solve_ivp    # professional adaptive ODE solver
from scipy.special import ellipk         # complete elliptic integral K(m) for the exact pendulum period
import scipy, matplotlib, sys

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 10, "lines.linewidth": 2})
g = 9.81                                  # gravitational acceleration (m/s^2)
print("Python", sys.version.split()[0], "| NumPy", np.__version__, "| SciPy", scipy.__version__,
      "| SymPy", sp.__version__, "| Matplotlib", matplotlib.__version__)
""")

code(r"""
# ---------------------------------------------------------------------------------
# Draw the flowchart of the algorithm as a figure (pure Matplotlib, no extra packages)
# ---------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 9.5)); ax.set_xlim(0, 10); ax.set_ylim(0, 11); ax.axis("off")

def box(x, y, text, fc="white", ec="#0f7c8c", w=4.4, h=0.75, style="round,pad=0.05"):
    # a labelled box centred at (x, y)
    ax.add_patch(FancyBboxPatch((x - w/2, y - h/2), w, h, boxstyle=style, fc=fc, ec=ec, lw=1.6))
    ax.text(x, y, text, ha="center", va="center", fontsize=9.5)

def arrow(p, q, text=None):
    # an arrow from point p to point q, with an optional label
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=14, lw=1.4, color="#12355b"))
    if text: ax.text((p[0] + q[0]) / 2 + 0.12, (p[1] + q[1]) / 2 + 0.08, text, fontsize=9, color="#12355b")

box(3, 10.4, "START", fc="#12355b", ec="#12355b", w=2.2); ax.texts[-1].set_color("white")
box(3, 9.4, "Input m, k, x0, v0, t_end, h", fc="#eef4fa")
box(3, 8.4, "w0 = sqrt(k/m),  T = 2 pi / w0")
box(3, 7.3, "Analytical: A, phi = atan2(-v0/w0, x0)\nx = A cos(w0 t + phi)   (SymPy check)", fc="#eef4fa", h=0.95)
box(3, 6.2, "n = 0,  y0 = (x0, v0)")
box(3, 5.0, "t_n < t_end ?", fc="#fdebd0", ec="#e07a1f", w=3.0, style="round4,pad=0.1")
box(3, 3.6, "RK4 step on y' = (v, -w0^2 x)\nk1, k2, k3, k4 ;  y_{n+1}", fc="#e8f6f3", h=0.95)
box(3, 2.4, "store t_{n+1}, x_{n+1}, v_{n+1};  n = n + 1")
box(7.6, 5.0, "a_n = -w0^2 x_n\nK_n, U_n, E_n = K_n + U_n", w=3.6, h=0.95)
box(7.6, 6.5, "errors |x_n - x(t_n)|\nenergy drift |E_n - E_0| / E_0", w=3.6, h=0.95)
box(7.6, 8.0, "Plot x, v, a vs t ; K, U, E vs t ;\nphase portrait v vs x", fc="#eef4fa", w=3.6, h=0.95)
box(7.6, 9.4, "STOP", fc="#12355b", ec="#12355b", w=2.2); ax.texts[-1].set_color("white")
for (p, q) in [((3, 10.0), (3, 9.8)), ((3, 9.0), (3, 8.8)), ((3, 8.0), (3, 7.8)), ((3, 6.8), (3, 6.6)),
               ((3, 5.8), (3, 5.5)), ((3, 3.1), (3, 2.8)), ((7.6, 5.5), (7.6, 6.0)), ((7.6, 7.0), (7.6, 7.5)),
               ((7.6, 8.5), (7.6, 9.0))]:
    arrow(p, q)
arrow((3, 4.5), (3, 4.1), "Yes"); arrow((4.55, 5.0), (5.8, 5.0), "No")
ax.plot([0.8, 0.5, 0.5, 1.5], [2.4, 2.4, 5.0, 5.0], color="#12355b", lw=1.4)   # loop back to the decision
arrow((0.5, 5.0), (1.5, 5.0))
ax.set_title("Flowchart: SHM initial value problem, analytical + RK4, energy and phase plots", fontsize=11)
plt.show()
""")

# =====================================================================================
md(r"""
## 4. Analytical Solution with SymPy

We let SymPy solve $\ddot x+\omega_0^2x=0$ symbolically, first in general and then with initial conditions. Then we **verify** the amplitude–phase form by substituting it back into the ODE (the residual must simplify to 0).
""")

code(r"""
# ---------------------------------------------------------------------------------
# 4.1 General solution and characteristic roots
# ---------------------------------------------------------------------------------
t = sp.symbols("t", real=True)                          # time
w0, x0s, v0s = sp.symbols("omega_0 x_0 v_0", positive=True)  # symbolic parameters
r = sp.symbols("r")                                     # root of the characteristic equation
x = sp.Function("x")                                    # unknown function x(t)

ode = sp.Eq(x(t).diff(t, 2) + w0**2 * x(t), 0)          # the SHM equation
print("Characteristic equation r^2 + omega_0^2 = 0  ->  roots:", sp.solve(r**2 + w0**2, r))
general = sp.dsolve(ode, x(t))                          # general solution
print("General solution:", general)
""")

code(r"""
# ---------------------------------------------------------------------------------
# 4.2 Initial value problem x(0) = x0, x'(0) = v0
# ---------------------------------------------------------------------------------
ivp = sp.dsolve(ode, x(t), ics={x(0): x0s, x(t).diff(t).subs(t, 0): v0s})
x_sym = ivp.rhs                                          # x(t) as an expression
v_sym = sp.diff(x_sym, t)                                # velocity  v = dx/dt
a_sym = sp.diff(x_sym, t, 2)                             # acceleration a = d2x/dt2
print("x(t) =", x_sym)
print("v(t) =", sp.simplify(v_sym))
print("a(t) =", sp.simplify(a_sym))
print("Check a + omega_0^2 x =", sp.simplify(a_sym + w0**2 * x_sym))   # must be 0
""")

code(r"""
# ---------------------------------------------------------------------------------
# 4.3 Verify the amplitude-phase form A cos(w0 t + phi) symbolically
# ---------------------------------------------------------------------------------
A_s, phi_s = sp.symbols("A phi", real=True)
x_ap = A_s * sp.cos(w0 * t + phi_s)                      # amplitude-phase form
residual = sp.simplify(sp.diff(x_ap, t, 2) + w0**2 * x_ap)
print("Residual of A cos(w0 t + phi) in the ODE:", residual)       # 0 -> it is a solution
# Expand to compare with C1 cos + C2 sin: C1 = A cos(phi), C2 = -A sin(phi)
print("Expanded:", sp.expand(sp.expand_trig(x_ap)))

# Worked examples from the manual, checked by substitution
def check(w2, x0, v0, expr):
    res = sp.simplify(sp.diff(expr, t, 2) + w2 * expr)
    ic0 = sp.simplify(expr.subs(t, 0) - x0); ic1 = sp.simplify(sp.diff(expr, t).subs(t, 0) - v0)
    return "OK" if (res == 0 and ic0 == 0 and ic1 == 0) else "FAIL"

print("Ex 8.5  2cos(2t+pi/3)       :", check(4, 1, -2*sp.sqrt(3), 2*sp.cos(2*t + sp.pi/3)))
print("Ex 8.6  2sqrt2 cos(3t+3pi/4):", check(9, -2, -6, 2*sp.sqrt(2)*sp.cos(3*t + 3*sp.pi/4)))
""")

# =====================================================================================
md(r"""
## 5. Drone Example 1: Camera-Gimbal Vibration Isolator

A 3-axis gimbal with its camera ($m=0.50$ kg) hangs from the drone on **four elastomeric balls** of $k_1=1250$ N/m each. The balls act in parallel, so $k=4k_1=5000$ N/m. After a gust the plate is at $x_0=2$ mm (downward positive) moving at $v_0=0.30$ m/s. Damping is neglected (ideal SHM).
""")

code(r"""
# ---------------------------------------------------------------------------------
# 5.1 Parameters and exact (analytical) solution of the gimbal isolator
# ---------------------------------------------------------------------------------
m, k_ball, n_balls = 0.50, 1250.0, 4         # mass (kg), stiffness of one ball (N/m), number of balls
k = n_balls * k_ball                         # parallel springs add: k = 5000 N/m
w0 = np.sqrt(k / m)                          # natural angular frequency (rad/s)
f0, T = w0 / (2 * np.pi), 2 * np.pi / w0     # natural frequency (Hz) and period (s)
x0, v0 = 2.0e-3, 0.30                        # initial displacement (m) and velocity (m/s)

A = np.hypot(x0, v0 / w0)                    # amplitude  sqrt(x0^2 + (v0/w0)^2)
phi = np.arctan2(-v0 / w0, x0)               # phase with the correct quadrant
delta_st = m * g / k                         # static sag of the isolators (m)

def exact(tt):
    # exact displacement, velocity and acceleration at the times tt
    xx = A * np.cos(w0 * tt + phi)
    vv = -A * w0 * np.sin(w0 * tt + phi)
    aa = -w0**2 * xx
    return xx, vv, aa

print(f"k = {k:.0f} N/m, omega0 = {w0:.4f} rad/s, f0 = {f0:.4f} Hz, T = {T*1e3:.4f} ms")
print(f"static sag = {delta_st*1e3:.4f} mm  (check sqrt(g/sag) = {np.sqrt(g/delta_st):.4f} rad/s)")
print(f"A = {A*1e3:.4f} mm, phi = {phi:.5f} rad ({np.degrees(phi):.2f} deg)")
print(f"v_max = A w0 = {A*w0:.4f} m/s,  a_max = A w0^2 = {A*w0**2:.3f} m/s^2 = {A*w0**2/g:.2f} g")
print(f"Energy E = k A^2 / 2 = {0.5*k*A**2*1e3:.3f} mJ")
print(f"first peak at t = {-phi/w0*1e3:.3f} ms,  first zero crossing at t = {(np.pi/2 - phi)/w0*1e3:.3f} ms")
""")

code(r"""
# ---------------------------------------------------------------------------------
# 5.2 Numerical solution: RK4 written from scratch
# ---------------------------------------------------------------------------------
def shm_rhs(tt, y, w=None):
    # right-hand side of the first-order system y = [x, v]:  x' = v,  v' = -w^2 x
    w = w0 if w is None else w
    return np.array([y[1], -w**2 * y[0]])

def rk4(f, t0, y0, h, n):
    # classical fixed-step 4th-order Runge-Kutta; returns times (n+1,) and states (n+1, d)
    tt = t0 + h * np.arange(n + 1)
    Y = np.zeros((n + 1, len(y0))); Y[0] = y0
    for i in range(n):
        k1 = f(tt[i], Y[i])                          # slope at the start
        k2 = f(tt[i] + h / 2, Y[i] + h / 2 * k1)     # slope at the midpoint using k1
        k3 = f(tt[i] + h / 2, Y[i] + h / 2 * k2)     # slope at the midpoint using k2
        k4 = f(tt[i] + h, Y[i] + h * k3)             # slope at the end using k3
        Y[i + 1] = Y[i] + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)   # weighted average
    return tt, Y

h = 0.5e-3                                           # step 0.5 ms (about 125 steps per period)
n_steps = int(round(3 * T / h))                      # simulate three periods
t_num, Y = rk4(shm_rhs, 0.0, np.array([x0, v0]), h, n_steps)
x_num, v_num = Y[:, 0], Y[:, 1]
a_num = -w0**2 * x_num                               # acceleration from the ODE itself

x_ex, v_ex, a_ex = exact(t_num)
print(f"RK4 (h = {h*1e3} ms): max |x error| = {np.max(np.abs(x_num - x_ex)):.3e} m, "
      f"max |v error| = {np.max(np.abs(v_num - v_ex)):.3e} m/s")
""")

code(r"""
# ---------------------------------------------------------------------------------
# 5.3 Cross-check with SciPy's adaptive solver solve_ivp (Dormand-Prince 8(5,3))
# ---------------------------------------------------------------------------------
sol = solve_ivp(shm_rhs, (0, 3 * T), [x0, v0], method="DOP853",
                rtol=1e-10, atol=1e-13, dense_output=True)   # tight tolerances for mm-scale motion
x_sp, v_sp = sol.sol(t_num)                                     # evaluate on the RK4 grid
print("solve_ivp status:", sol.message, "| function evaluations:", sol.nfev)
print(f"max |x_scipy - x_exact| = {np.max(np.abs(x_sp - x_ex)):.3e} m")
print(f"max |x_rk4   - x_scipy| = {np.max(np.abs(x_num - x_sp)):.3e} m")

# A small observation table (compare with Observation Table 1 of the manual)
print("\n  t (ms)    x (mm)    v (m/s)   a (m/s^2)   K (mJ)   U (mJ)   E (mJ)")
for tm in [0, 5, 10, 15, 20, 25, 30, 40, 50]:
    i = int(round(tm * 1e-3 / h))
    K_i, U_i = 0.5 * m * v_num[i]**2 * 1e3, 0.5 * k * x_num[i]**2 * 1e3
    print(f"{tm:7.1f} {x_num[i]*1e3:9.4f} {v_num[i]:10.4f} {a_num[i]:10.3f} {K_i:8.3f} {U_i:8.3f} {K_i+U_i:8.3f}")
""")

code(r"""
# ---------------------------------------------------------------------------------
# 5.4 Stacked subplots: displacement, velocity and acceleration vs time (shared time axis)
# ---------------------------------------------------------------------------------
fig, axs = plt.subplots(3, 1, figsize=(9, 8.5), sharex=True)
t_ms = t_num * 1e3                                         # time in milliseconds for the axis
series = [(x_ex * 1e3, x_num * 1e3, "x (mm)", "tab:blue", A * 1e3),
          (v_ex, v_num, "v (m/s)", "tab:orange", A * w0),
          (a_ex, a_num, "a (m/s$^2$)", "tab:red", A * w0**2)]
for ax, (ye, yn, lab, c, amp) in zip(axs, series):
    ax.plot(t_ms, ye, color=c, label="exact")              # analytical curve
    ax.plot(t_ms[::8], yn[::8], "o", ms=3.5, mfc="white", mec="k", label="RK4")   # every 8th RK4 point
    ax.axhline(amp, ls="--", lw=0.8, color=c); ax.axhline(-amp, ls="--", lw=0.8, color=c)
    ax.axhline(0, color="k", lw=0.6); ax.set_ylabel(lab)
    for j in range(13):                                    # quarter-period guide lines
        ax.axvline(j * T / 4 * 1e3, color="grey", lw=0.5, ls=":")
axs[0].legend(loc="lower left", ncol=2)
axs[0].set_title(f"Gimbal isolator: f0 = {f0:.2f} Hz, A = {A*1e3:.3f} mm  "
                 "(velocity leads x by T/4, acceleration opposite to x)")
axs[-1].set_xlabel("time t (ms)")
plt.tight_layout(); plt.show()
""")

code(r"""
# ---------------------------------------------------------------------------------
# 5.5 Energy conservation: kinetic, potential and total energy vs time
# ---------------------------------------------------------------------------------
K = 0.5 * m * v_num**2                                     # kinetic energy (J)
U = 0.5 * k * x_num**2                                     # elastic potential energy (J)
E = K + U                                                  # total energy (J)
fig, ax = plt.subplots(figsize=(9, 3.8))
ax.plot(t_ms, K * 1e3, color="tab:orange", label="kinetic K = m v^2 / 2")
ax.plot(t_ms, U * 1e3, color="tab:purple", label="potential U = k x^2 / 2")
ax.plot(t_ms, E * 1e3, "--", color="navy", label="total E = K + U")
ax.set_xlabel("time t (ms)"); ax.set_ylabel("energy (mJ)"); ax.set_ylim(0, 40)
ax.legend(ncol=3, loc="upper center"); ax.set_title("Energy of the gimbal isolator")
plt.show()
print(f"E = {E[0]*1e3:.4f} mJ, relative energy drift of RK4 = {np.max(np.abs(E - E[0])) / E[0]:.2e}")
""")

code(r"""
# ---------------------------------------------------------------------------------
# 5.6 Phase-space trajectories (v vs x): one ellipse per energy level
# ---------------------------------------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
for amp_mm in [1, 2, 3, 4.5]:                              # other amplitudes for comparison
    th = np.linspace(0, 2 * np.pi, 300)
    axs[0].plot(amp_mm * np.cos(th), -amp_mm * 1e-3 * w0 * np.sin(th), lw=1.3, label=f"A = {amp_mm} mm")
axs[0].plot(x_num * 1e3, v_num, color="red", lw=2.5, label=f"our case, A = {A*1e3:.3f} mm")
axs[0].plot(x0 * 1e3, v0, "ko", label="start (x0, v0)")
axs[0].set_xlabel("x (mm)"); axs[0].set_ylabel("v (m/s)"); axs[0].legend(fontsize=8)
axs[0].set_title("Phase portrait (traversed clockwise)")
axs[1].plot(x_num / A, v_num / (A * w0), color="navy")     # scaled axes: a unit circle
axs[1].set_aspect("equal"); axs[1].set_xlabel("x / A"); axs[1].set_ylabel("v / (A w0)")
axs[1].set_title("Scaled axes: the ellipse becomes a circle")
plt.tight_layout(); plt.show()
print(f"Ellipse semi-axes: A = {A*1e3:.4f} mm and A*w0 = {A*w0:.4f} m/s")
""")

code(r"""
# ---------------------------------------------------------------------------------
# 5.7 Why the isolator works: undamped transmissibility TR = 1 / |1 - r^2|
# ---------------------------------------------------------------------------------
rpm = 6000                                                  # hover rotor speed
for name, f_exc in [("shaft rate 1P", rpm / 60), ("blade pass 2P", 2 * rpm / 60)]:
    r_ = f_exc / f0                                         # frequency ratio
    print(f"{name:14s}: {f_exc:6.1f} Hz, r = {r_:6.3f}, TR = {1/abs(1 - r_**2):.4f}")
rr = np.linspace(0, 6, 1000)
plt.figure(figsize=(8, 3.5))
plt.semilogy(rr, 1 / np.abs(1 - rr**2)); plt.axvline(np.sqrt(2), ls="--", color="red")
plt.axhline(1, color="k", lw=0.8); plt.ylim(1e-2, 1e2)
plt.xlabel("r = f_exc / f0"); plt.ylabel("TR"); plt.title("Isolation only for r > sqrt(2)")
plt.show()
""")

# =====================================================================================
md(r"""
## 6. Numerical Accuracy: Euler vs RK4 on an Oscillator

Euler's method multiplies the energy by $1+h^2\omega_0^2$ at **every** step, so its phase trajectory spirals outwards. RK4 loses only about $(h\omega_0)^6/72$ per step.
""")

code(r"""
# ---------------------------------------------------------------------------------
# 6.1 Euler vs RK4 on x'' + x = 0 with h = 0.1
# ---------------------------------------------------------------------------------
def euler(f, t0, y0, h, n):
    # forward Euler method for comparison
    tt = t0 + h * np.arange(n + 1); Y = np.zeros((n + 1, len(y0))); Y[0] = y0
    for i in range(n):
        Y[i + 1] = Y[i] + h * f(tt[i], Y[i])
    return tt, Y

unit = lambda tt, y: shm_rhs(tt, y, w=1.0)              # omega0 = 1
te, Ye = euler(unit, 0, np.array([1.0, 0.0]), 0.1, 300)
tr, Yr = rk4(unit, 0, np.array([1.0, 0.0]), 0.1, 300)
Ee, Er = Ye[:, 0]**2 + Ye[:, 1]**2, Yr[:, 0]**2 + Yr[:, 1]**2   # scaled energy x^2 + v^2

fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
axs[0].plot(Ye[:, 0], Ye[:, 1], color="red", lw=1, label="Euler")
axs[0].plot(Yr[:, 0], Yr[:, 1], color="navy", lw=2, label="RK4")
axs[0].set_aspect("equal"); axs[0].legend(); axs[0].set_xlabel("x"); axs[0].set_ylabel("v")
axs[0].set_title("Phase space (h = 0.1, 30 time units)")
axs[1].semilogy(te, Ee, color="red", label="Euler"); axs[1].semilogy(tr, Er, color="navy", label="RK4")
axs[1].set_xlabel("t"); axs[1].set_ylabel("E(t)/E(0)"); axs[1].legend(); axs[1].set_title("Energy drift")
plt.tight_layout(); plt.show()
print(f"after 100 steps: Euler E/E0 = {Ee[100]:.5f} (theory 1.01^100 = {1.01**100:.5f}), RK4 E/E0 = {Er[100]:.10f}")
""")

code(r"""
# ---------------------------------------------------------------------------------
# 6.2 Convergence study: maximum error vs step size (log-log)
# ---------------------------------------------------------------------------------
hs = np.array([0.4, 0.2, 0.1, 0.05, 0.025, 0.0125]); errE, errR = [], []
for hh in hs:
    nn = int(round(10 / hh))                              # integrate to t = 10
    tt, Y1 = euler(unit, 0, np.array([1.0, 0.0]), hh, nn); errE.append(np.max(np.abs(Y1[:, 0] - np.cos(tt))))
    tt, Y2 = rk4(unit, 0, np.array([1.0, 0.0]), hh, nn);   errR.append(np.max(np.abs(Y2[:, 0] - np.cos(tt))))
print("   h        Euler error     RK4 error     RK4 ratio")
for i, hh in enumerate(hs):
    ratio = "" if i == 0 else f"{errR[i-1]/errR[i]:8.2f}"
    print(f"{hh:7.4f}  {errE[i]:12.4e}  {errR[i]:12.4e}  {ratio}")
plt.figure(figsize=(6.5, 4))
plt.loglog(hs, errE, "s-", label="Euler (slope 1)"); plt.loglog(hs, errR, "o-", label="RK4 (slope 4)")
plt.xlabel("h"); plt.ylabel("max |x_n - cos t_n|"); plt.legend(); plt.title("Convergence"); plt.show()
""")

# =====================================================================================
md(r"""
## 7. Drone Example 2: Suspended Payload (Slung-Load Pendulum)

A cargo drone hovers with a $1.5$ kg parcel on a $L=2.0$ m cable. A gust displaces it to $\theta_0=8^\circ$ and it is released from rest.

* Exact model: $\ddot\theta + (g/L)\sin\theta = 0$ (nonlinear, solved numerically).
* Small-angle model: $\ddot\theta + \omega_0^2\theta = 0$, $\omega_0=\sqrt{g/L}$, solution $\theta=\theta_0\cos\omega_0 t$.
* Exact period: $T = 4\sqrt{L/g}\,K(\sin^2(\theta_0/2))$ (complete elliptic integral; SciPy's `ellipk` takes the parameter $m=k^2$).
""")

code(r"""
# ---------------------------------------------------------------------------------
# 7.1 Parameters, linear (SHM) solution and nonlinear numerical solution
# ---------------------------------------------------------------------------------
L, m_p = 2.0, 1.5                                       # cable length (m), payload mass (kg)
theta0 = np.radians(8.0)                                # release angle (rad)
wp = np.sqrt(g / L); Tp = 2 * np.pi / wp                # small-angle angular frequency and period

def pendulum_rhs(tt, y):
    # nonlinear pendulum: theta' = omega, omega' = -(g/L) sin(theta)
    return [y[1], -(g / L) * np.sin(y[0])]

tp = np.linspace(0, 3 * Tp, 1500)
th_lin = theta0 * np.cos(wp * tp)                       # linear SHM solution
om_lin = -theta0 * wp * np.sin(wp * tp)
al_lin = -wp**2 * th_lin
solp = solve_ivp(pendulum_rhs, (0, tp[-1]), [theta0, 0.0], t_eval=tp, rtol=1e-11, atol=1e-13)
th_nl, om_nl = solp.y
al_nl = -(g / L) * np.sin(th_nl)

T_exact = 4 * np.sqrt(L / g) * ellipk(np.sin(theta0 / 2)**2)
print(f"omega0 = {wp:.5f} rad/s, T0 = {Tp:.4f} s, f0 = {1/Tp:.4f} Hz")
print(f"exact nonlinear period = {T_exact:.4f} s  ({100*(T_exact/Tp - 1):.3f} % longer than T0)")
print(f"arc amplitude L*theta0 = {L*theta0:.4f} m, horizontal L*sin(theta0) = {L*np.sin(theta0):.4f} m")
print(f"max angular speed = {wp*theta0:.4f} rad/s, max payload speed = {L*wp*theta0:.4f} m/s")
print(f"swing energy m g L (1 - cos theta0) = {m_p*g*L*(1-np.cos(theta0)):.4f} J")
""")

code(r"""
# ---------------------------------------------------------------------------------
# 7.2 Stacked subplots: angle, angular velocity and angular acceleration vs time
# ---------------------------------------------------------------------------------
fig, axs = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
for ax, yl, yn, lab, c in zip(axs, [np.degrees(th_lin), om_lin, al_lin], [np.degrees(th_nl), om_nl, al_nl],
                              ["theta (deg)", "dtheta/dt (rad/s)", "d2theta/dt2 (rad/s^2)"],
                              ["tab:blue", "tab:orange", "tab:red"]):
    ax.plot(tp, yl, color=c, label="linear (SHM)")
    ax.plot(tp, yn, "k:", lw=1.6, label="nonlinear sin(theta)")
    ax.axhline(0, color="k", lw=0.6); ax.set_ylabel(lab)
axs[0].legend(ncol=2, loc="lower left"); axs[-1].set_xlabel("t (s)")
axs[0].set_title(f"Slung load: L = {L} m, theta0 = 8 deg, T0 = {Tp:.3f} s")
plt.tight_layout(); plt.show()
""")

code(r"""
# ---------------------------------------------------------------------------------
# 7.3 Payload energy and phase space
# ---------------------------------------------------------------------------------
Kp = 0.5 * m_p * (L * om_nl)**2                         # kinetic energy of the payload
Up = m_p * g * L * (1 - np.cos(th_nl))                  # gravitational potential energy
fig, axs = plt.subplots(1, 2, figsize=(11, 3.9))
axs[0].plot(tp, Kp, color="tab:orange", label="kinetic"); axs[0].plot(tp, Up, color="tab:purple", label="potential")
axs[0].plot(tp, Kp + Up, "--", color="navy", label="total"); axs[0].legend(ncol=3)
axs[0].set_xlabel("t (s)"); axs[0].set_ylabel("energy (J)"); axs[0].set_title("Payload energy")
axs[1].plot(np.degrees(th_nl), om_nl, color="teal"); axs[1].set_xlabel("theta (deg)")
axs[1].set_ylabel("dtheta/dt (rad/s)"); axs[1].set_title("Phase space (closed orbit)")
plt.tight_layout(); plt.show()
print(f"energy drift (nonlinear, solve_ivp) = {np.max(np.abs(Kp + Up - (Kp + Up)[0])) / (Kp + Up)[0]:.2e}")
""")

code(r"""
# ---------------------------------------------------------------------------------
# 7.4 Limits of the small-angle approximation: period vs release angle
# ---------------------------------------------------------------------------------
print("theta0   T0 (s)   T exact (s)   error of T0")
for d in [5, 8, 15, 30, 45]:
    Te = 4 * np.sqrt(L / g) * ellipk(np.sin(np.radians(d) / 2)**2)
    print(f"{d:5d}   {Tp:.4f}   {Te:.4f}       {100*(Te - Tp)/Tp:6.3f} %")
ang = np.linspace(0.001, np.radians(90), 300)
plt.figure(figsize=(7, 3.8))
plt.plot(np.degrees(ang), 4 * np.sqrt(L / g) * ellipk(np.sin(ang / 2)**2) / Tp, label="exact")
plt.plot(np.degrees(ang), 1 + ang**2 / 16, "--", label="1 + theta0^2/16")
plt.axvspan(0, 10, color="green", alpha=0.1); plt.axhline(1, color="k", lw=0.8)
plt.xlabel("release angle (deg)"); plt.ylabel("T / T0"); plt.legend(); plt.title("Small-angle validity")
plt.show()
""")

# =====================================================================================
md(r"""
## 8. Drone Example 3: Propeller-Arm Natural Frequency (Resonance Check)

The motor sits at the tip of a carbon-fibre tube (cantilever). Tip stiffness $k=3EI/L^3$, tube $I=\pi(D^4-d^4)/64$, tip mass $M$:
$$f_n=\frac{1}{2\pi}\sqrt{\frac{3EI}{ML^3}}.$$
A 2-blade rotor excites the arm at the shaft rate (1P = rpm/60) and the blade-pass rate (2P). The operating band is 4800–7200 rpm.
""")

code(r"""
# ---------------------------------------------------------------------------------
# 8.1 Arm natural frequency for several lengths, compared with rotor excitation bands
# ---------------------------------------------------------------------------------
E_mod, D, d_in, M = 70e9, 16e-3, 14e-3, 0.12            # Pa, m, m, kg
I = np.pi / 64 * (D**4 - d_in**4)                        # second moment of area (m^4)
def f_arm(L_arm):
    # natural frequency (Hz) of the lumped cantilever + tip-mass model
    return np.sqrt(3 * E_mod * I / (M * L_arm**3)) / (2 * np.pi)
band1 = np.array([4800, 7200]) / 60                      # 1P band (Hz)
band2 = 2 * band1                                        # 2P (blade-pass) band (Hz)
def status_of(fn, margin=0.15):
    # classify fn against both bands, demanding a 15 % separation margin
    for name, (lo, hi) in [("1P", band1), ("2P", band2)]:
        if lo <= fn <= hi:
            return f"RESONANCE RISK (inside {name} band {lo:.0f}-{hi:.0f} Hz)"
        if lo * (1 - margin) <= fn <= hi * (1 + margin):
            return f"TOO CLOSE (within 15 % of the {name} band)"
    return "safe (clear of both bands by more than 15 %)"
for L_arm in [0.25, 0.20, 0.16]:
    fn = f_arm(L_arm)
    status = status_of(fn)
    print(f"L = {L_arm:.2f} m: k = {3*E_mod*I/L_arm**3:8.0f} N/m, fn = {fn:6.2f} Hz -> {status}")

rpm_ax = np.linspace(0, 9000, 300)
plt.figure(figsize=(8, 4.3))
plt.plot(rpm_ax, rpm_ax / 60, label="1P"); plt.plot(rpm_ax, 2 * rpm_ax / 60, label="2P (blade pass)")
plt.axvspan(4800, 7200, color="green", alpha=0.1, label="operating band")
for L_arm, ls in [(0.25, "-"), (0.20, "--"), (0.16, ":")]:
    plt.axhline(f_arm(L_arm), ls=ls, color="k", lw=1.3, label=f"arm L={L_arm} m: {f_arm(L_arm):.1f} Hz")
plt.xlabel("rotor speed (rpm)"); plt.ylabel("frequency (Hz)"); plt.ylim(0, 320); plt.legend(fontsize=8)
plt.title("Resonance chart"); plt.show()
""")

# =====================================================================================
md(r"""
## 9. Explore: Your Own Design

Change the numbers in the next cell (your group's gimbal mass, ball stiffness and initial conditions) and re-run it. The function produces the three standard plots and prints the key results.
""")

code(r"""
# ---------------------------------------------------------------------------------
# 9.1 Re-usable SHM study: change the inputs and re-run
# ---------------------------------------------------------------------------------
def shm_study(m, k, x0, v0, periods=3, steps_per_period=100, f_exc=100.0, title="SHM study"):
    w = np.sqrt(k / m); Tn = 2 * np.pi / w; hh = Tn / steps_per_period
    tt, YY = rk4(lambda s, y: shm_rhs(s, y, w=w), 0.0, np.array([x0, v0]), hh, periods * steps_per_period)
    xx, vv = YY[:, 0], YY[:, 1]; aa = -w**2 * xx
    Amp = np.hypot(x0, v0 / w)
    fig, axs = plt.subplots(2, 2, figsize=(11, 6.5))
    axs[0, 0].plot(tt, xx * 1e3); axs[0, 0].set_ylabel("x (mm)")
    axs[0, 0].plot(tt, vv / w * 1e3, "--", lw=1, label="v / w0 (mm)"); axs[0, 0].legend()
    axs[1, 0].plot(tt, aa, color="tab:red"); axs[1, 0].set_ylabel("a (m/s^2)"); axs[1, 0].set_xlabel("t (s)")
    axs[0, 1].plot(tt, 0.5 * m * vv**2, label="K"); axs[0, 1].plot(tt, 0.5 * k * xx**2, label="U")
    axs[0, 1].plot(tt, 0.5 * m * vv**2 + 0.5 * k * xx**2, "--", label="E"); axs[0, 1].legend(); axs[0, 1].set_ylabel("J")
    axs[1, 1].plot(xx * 1e3, vv); axs[1, 1].set_xlabel("x (mm)"); axs[1, 1].set_ylabel("v (m/s)")
    fig.suptitle(title); plt.tight_layout(); plt.show()
    print(f"f0 = {w/2/np.pi:.3f} Hz, T = {Tn*1e3:.3f} ms, A = {Amp*1e3:.4f} mm, "
          f"v_max = {Amp*w:.4f} m/s, a_max = {Amp*w**2:.3f} m/s^2, TR at {f_exc:g} Hz = {1/abs(1-(f_exc/(w/2/np.pi))**2):.4f}")

# Example: the mini-project camera (0.65 kg) on 4 balls of 1500 N/m, kicked with 0.2 m/s from equilibrium
shm_study(m=0.65, k=4 * 1500.0, x0=0.0, v0=0.2, f_exc=120.0, title="Mini-project gimbal: m = 0.65 kg, k = 6000 N/m")
""")

md(r"""
## 10. Results and Conclusions

* The SHM equation $\ddot x+\omega_0^2x=0$ has characteristic roots $\pm i\omega_0$; SymPy confirms $x=x_0\cos\omega_0t+(v_0/\omega_0)\sin\omega_0t = A\cos(\omega_0t+\phi)$.
* For the **gimbal isolator** ($m=0.5$ kg, $k=5000$ N/m): $f_0=15.92$ Hz, $A=3.606$ mm, $v_{max}=0.361$ m/s, $a_{max}=36.1$ m/s², $E=32.5$ mJ (constant). RK4 with $h=0.5$ ms agrees with the exact solution to within 4 nm over three periods (about one part in a million of the amplitude).
* The stacked plots show **velocity leading displacement by $\pi/2$** and **acceleration in antiphase** with displacement; the phase portrait is a closed **ellipse**.
* **Euler's method** is unsuitable for oscillators (energy grows by $1+h^2\omega_0^2$ per step); **RK4** conserves energy to $\sim10^{-8}$ per step for $h\omega_0=0.1$ and converges with order 4.
* For the **slung load** ($L=2$ m, $8^\circ$): $T_0=2.837$ s; the small-angle model underestimates the period by only 0.12 %, but by 1.7 % at 30° and 4 % at 45°.
* The **propeller arm** of 0.25 m ($f_n=61.5$ Hz) is clear of the 1P band (80–120 Hz); shortening it to 0.20 m ($f_n=85.9$ Hz) would cause resonance in normal flight.

### Exercises
1. Change the gimbal to $m=0.8$ kg on four 1600 N/m balls. What are $f_0$ and the transmissibility at 100 Hz?
2. Put $x_0=-2$ mm, $v_0=-6\times10^{-3}\,\omega_0$ m/s into the gimbal cell and check that `np.arctan2` gives the correct phase while `np.arctan` does not.
3. Run the slung load at $\theta_0=45^\circ$ and measure how far the linear model is out of step after 5 periods.
4. Find all arm lengths between 0.15 m and 0.30 m whose $f_n$ lies at least 15 % away from both rotor bands.
""")

nb["cells"] = cells
nb["metadata"] = {
    "colab": {"provenance": [], "toc_visible": True,
              "name": "Practical3_SHM_Drone_Vibrations.ipynb"},
    "kernelspec": {"name": "python3", "display_name": "Python 3"},
    "language_info": {"name": "python"},
}
nbf.write(nb, out)
print("notebook written:", out, "with", len(cells), "cells")
